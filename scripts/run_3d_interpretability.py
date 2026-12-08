#!/usr/bin/env python3
"""Three-dimensional residue and sub-residue attribution analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "scripts" else _SCRIPT_DIR.parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache_torch"))

import numpy as np
from scipy import stats
import torch

if (ROOT / "prepare_data.py").exists():
    PKG_DIR = ROOT
    BUNDLE_DIR = ROOT
    OUT_DIR = ROOT / "results/interpretability_3d"
    PDB_DIR = ROOT / "data/interpretability_3d/pdbs"
    ATTR_PDB_DIR = OUT_DIR / "attributed_pdbs"
else:
    PKG_DIR = ROOT / "research/03_experiment_code/gpu_upload_package"
    BUNDLE_DIR = ROOT / "research/04_server_results/raw_logs_and_metrics/experiment_results_bundle"
    OUT_DIR = ROOT / "research/04_server_results/interpretability_3d"
    PDB_DIR = OUT_DIR / "pdbs"
    ATTR_PDB_DIR = OUT_DIR / "attributed_pdbs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PDB_DIR.mkdir(parents=True, exist_ok=True)
ATTR_PDB_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_DIR))
import prepare_data as pd_mod  # noqa: E402
import model as m_mod  # noqa: E402

PRIMARY_CKPT = BUNDLE_DIR / "checkpoints/best_per_model/best_wo_Debiased_Loss.pth"
DEBIASED_CKPT = BUNDLE_DIR / "checkpoints/best.pth"
PRIMARY_PREDS = BUNDLE_DIR / "results/runs/wo_Debiased_Loss_fold2_seed42/outer_test_predictions.csv"
DEBIASED_PREDS = BUNDLE_DIR / "results/runs/PeptiPhys3D_fold2_seed43/outer_test_predictions.csv"
PEPTITOX_PREDS = BUNDLE_DIR / "results/runs/PeptiTox_fold2_seed42/outer_test_predictions.csv"
NOPEAK_PREDS = BUNDLE_DIR / "results/runs/wo_MultiScale_Readout_fold2_seed42/outer_test_predictions.csv"
NPZ_PATH = PKG_DIR / "data/processed/baselines_seq_2d_3850.npz"

SHOWCASE_IDS = {
    "PEPTITOX_25318b752": ("U5-ctenitoxin-Pn1a (PnTx2-9)", "Phoneutria nigriventer", "Cys>=2"),
    "PEPTITOX_154b3dde0": ("Juruin", "Avicularia juruensis", "Cys>=2"),
    "PEPTITOX_bb969df74": ("BeTX (kappa-conotoxin BtX)", "Conus betulinus", "Cys>=2"),
    "PEPTITOX_125054ced": ("Cupiennin-1d", "Cupiennius salei", "Cys=0"),
    "PEPTITOX_71356d7a5": ("Pardaxin P5", "Pardachirus marmoratus", "Cys=0"),
}


def load_pred_map(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["peptide_id"]] = {
                "label": int(r["label"]),
                "cys_count": int(r["cys_count"]),
                "logit": float(r["logit"]),
                "prob": float(r["probability"]),
                "group_id": r["group_id"],
            }
    return out


def normalize_pdb_plddt_to_100(pdb_path: Path) -> None:
    """Meta ESMFold API writes pLDDT in [0, 1]; GPU ESMFold writes [0, 100]. Normalize to [0, 100]."""
    lines = pdb_path.read_text(encoding="utf-8").splitlines()
    bvals = []
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 66:
            try:
                bvals.append(float(ln[60:66].strip()))
            except ValueError:
                pass
    if not bvals or max(bvals) > 1.05:
        return
    new_lines = []
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 66:
            try:
                bv = float(ln[60:66].strip()) * 100.0
                ln = f"{ln[:60]}{bv:6.2f}{ln[66:]}"
            except ValueError:
                pass
        new_lines.append(ln)
    pdb_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def fetch_esmfold_pdb(pid: str, seq: str) -> Path:
    pdb_path = PDB_DIR / f"{pid}.pdb"
    if pdb_path.exists() and pdb_path.stat().st_size > 200:
        normalize_pdb_plddt_to_100(pdb_path)
        return pdb_path
    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                data=seq.encode("utf-8"),
                headers={"Content-Type": "text/plain", "User-Agent": "ToxSlot3D-Research/1.0"},
            )
            pdb_txt = urllib.request.urlopen(req, timeout=45).read().decode("utf-8")
            if "ATOM  " not in pdb_txt:
                raise ValueError(f"Invalid PDB response for {pid}: {pdb_txt[:120]}")
            pdb_path.write_text(pdb_txt, encoding="utf-8")
            normalize_pdb_plddt_to_100(pdb_path)
            time.sleep(0.25)
            return pdb_path
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch ESMFold PDB for {pid}: {last_err}")


def extract_esm2_embeddings(selected: List[Tuple[str, str]]) -> Dict[str, np.ndarray]:
    cache_path = OUT_DIR / "esm2_embeddings_fold2_30.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if all(pid in cached for pid, _ in selected):
            print(f"[CACHE] Loaded {len(selected)} ESM-2 (650M, layer 33) embeddings from {cache_path.name}")
            return cached

    import esm

    device = torch.device("cpu")
    print(f"[ESM-2] Loading esm2_t33_650M_UR50D on {device} (all 30 PDBs cached)...")
    esm_model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    esm_model.eval()
    batch_converter = alphabet.get_batch_converter()

    out: Dict[str, np.ndarray] = {}
    t0 = time.time()
    bs = 10
    for start in range(0, len(selected), bs):
        chunk = selected[start : start + bs]
        _, _, tokens = batch_converter(chunk)
        with torch.no_grad():
            res = esm_model(tokens, repr_layers=[33], return_contacts=False)
            reps = res["representations"][33]
        for row_i, (pid, seq) in enumerate(chunk):
            emb = reps[row_i, 1 : len(seq) + 1].detach().cpu().numpy().astype(np.float32)
            assert emb.shape == (len(seq), 1280), f"Bad ESM shape {emb.shape}"
            out[pid] = emb
        print(f"  [ESM-2] Encoded {min(start + bs, len(selected))}/{len(selected)} ({time.time()-t0:.1f}s)")
    torch.save(out, cache_path)
    print(f"[ESM-2] Extracted {len(out)} layer-33 embeddings in {time.time()-t0:.1f}s -> {cache_path.name}")
    del esm_model
    return out


def build_single_batch(
    idx_in_npz: int,
    seq: str,
    pdb_path: Path,
    esm_emb: np.ndarray,
    npz_data: Any,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    L = len(seq)
    slot_dict = pd_mod.parse_pdb_to_3slot_features(pdb_path, expected_sequence=seq)
    geom_dict = pd_mod.parse_pdb_geometry(pdb_path, expected_sequence=seq)

    aai_norm = np.asarray(npz_data["aaindex_norm"][idx_in_npz, :L], dtype=np.float32)
    aac_dpc = np.asarray(npz_data["aac_dpc"][idx_in_npz], dtype=np.float32)
    aai_sum = np.asarray(npz_data["aaindex_summary"][idx_in_npz], dtype=np.float32)
    res_mask = np.ones((L,), dtype=bool)

    batch: Dict[str, torch.Tensor] = {
        "group_coords": torch.from_numpy(slot_dict["group_coords"]).float().unsqueeze(0),
        "group_orient": torch.from_numpy(slot_dict["group_orient"]).float().unsqueeze(0),
        "group_scalars": torch.from_numpy(slot_dict["group_scalars"]).float().unsqueeze(0),
        "group_charge": torch.from_numpy(slot_dict["group_charge"]).float().unsqueeze(0),
        "group_hydro": torch.from_numpy(slot_dict["group_hydro"]).float().unsqueeze(0),
        "group_sasa": torch.from_numpy(slot_dict["group_sasa"]).float().unsqueeze(0),
        "group_plddt": torch.from_numpy(slot_dict["group_plddt"]).float().unsqueeze(0),
        "group_cys_mask": torch.from_numpy(slot_dict["group_cys_mask"]).float().unsqueeze(0),
        "group_valid_mask": torch.from_numpy(slot_dict["group_valid_mask"]).float().unsqueeze(0),
        "group_orient_valid": torch.from_numpy(slot_dict["group_orient_valid"]).float().unsqueeze(0),
        "dihedrals_sincos": torch.from_numpy(geom_dict["dihedrals_sincos"][:L]).float().unsqueeze(0),
        "residue_mask": torch.from_numpy(res_mask).bool().unsqueeze(0),
        "esm_emb": torch.from_numpy(esm_emb).float().unsqueeze(0),
        "aaindex_norm": torch.from_numpy(aai_norm).float().unsqueeze(0),
        "aac_dpc": torch.from_numpy(aac_dpc).float().unsqueeze(0),
        "aaindex_summary": torch.from_numpy(aai_sum).float().unsqueeze(0),
    }
    meta = {
        "slot_plddt": slot_dict["group_plddt"].tolist(),
        "slot_valid": slot_dict["group_valid_mask"].tolist(),
        "mean_plddt": float(slot_dict["group_plddt"][slot_dict["group_valid_mask"] > 0.5].mean() * 100.0),
    }
    return batch, meta


def load_frozen_model(ckpt_path: Path, model_id: str) -> torch.nn.Module:
    cfg = m_mod.get_peptiphys3d_variant_config(model_id, aaindex_dim=553)
    net = m_mod.PeptiPhys3D(cfg=cfg, classifier_hidden_dim=256)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        sd = state["state_dict"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        sd = state["model_state_dict"]
    else:
        sd = state
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


def mask_residues_batch(batch: Dict[str, torch.Tensor], drop_indices: List[int]) -> Dict[str, torch.Tensor]:
    if not drop_indices:
        return batch
    out = {k: v.clone() for k, v in batch.items()}
    for i in drop_indices:
        out["residue_mask"][0, i] = False
        out["group_valid_mask"][0, i, :] = 0.0
    return out


def analyze_single_peptide(
    net: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    seq: str,
) -> Dict[str, Any]:
    L = len(seq)
    captured: Dict[str, torch.Tensor] = {}

    def hook_pharm_in(mod, inp, out):
        captured["res_in"] = inp[0]
        captured["H_phys"] = out
        if inp[0].requires_grad:
            inp[0].retain_grad()

    h_handle = net.pharm_to_res.register_forward_hook(hook_pharm_in)
    try:
        net.zero_grad(set_to_none=True)
        b_grad = {k: v.clone() for k, v in batch.items()}
        b_grad["group_scalars"].requires_grad_(True)
        out = net(**b_grad, return_diagnostics=True)
        base_logit = float(out["logits"][0].item())
        base_prob = float(out["probs"][0].item())

        out["logits"][0].backward()
        res_in = captured["res_in"].detach()[0]
        res_in_grad = captured["res_in"].grad.detach()[0]
        H_phys = captured["H_phys"].detach()[0]
        H = out["residue_repr"].detach()[0]
        attn_last = out["attn_maps"].detach()[0, -1]
        phi_ss_dist = out["phi_ss_dist"].detach()[0]
    finally:
        h_handle.remove()

    slot_gxa_raw = np.zeros((L, 3), dtype=np.float64)
    slot_gxa_signed = np.zeros((L, 3), dtype=np.float64)
    for k in range(3):
        sl = slice(k * 96, (k + 1) * 96)
        prod = (res_in[:, sl] * res_in_grad[:, sl]).numpy()
        slot_gxa_raw[:, k] = np.abs(prod).sum(axis=-1)
        slot_gxa_signed[:, k] = prod.sum(axis=-1)
    slot_totals = slot_gxa_raw.sum(axis=0)
    slot_shares = slot_totals / max(slot_totals.sum(), 1e-12)

    slot_ablation_delta = {}
    for k, sname in enumerate(["BB", "Lnk", "Dist"]):
        def make_zero_slot_hook(k_idx: int):
            def _hook(mod, inp):
                x = inp[0].clone()
                x[:, :, k_idx * 96 : (k_idx + 1) * 96] = 0.0
                return (x,)
            return _hook
        hk = net.pharm_to_res.register_forward_pre_hook(make_zero_slot_hook(k))
        with torch.no_grad():
            ab_out = net(**batch, return_diagnostics=False)
        hk.remove()
        ab_logit = float(ab_out["logits"][0].item())
        slot_ablation_delta[sname] = {
            "delta_logit": base_logit - ab_logit,
            "abs_delta_logit": abs(base_logit - ab_logit),
        }

    argmax_H = H.argmax(dim=0).numpy()
    argmax_Hp = H_phys.argmax(dim=0).numpy()
    peak_counts_H = np.bincount(argmax_H, minlength=L).astype(np.float64)
    peak_counts_Hp = np.bincount(argmax_Hp, minlength=L).astype(np.float64)
    peak_share_H = peak_counts_H / 160.0
    peak_share_Hp = peak_counts_Hp / 160.0
    peak_share_total = (peak_counts_H + peak_counts_Hp) / 320.0

    loo_delta_logit = np.zeros(L, dtype=np.float64)
    loo_delta_prob = np.zeros(L, dtype=np.float64)
    with torch.no_grad():
        for i in range(L):
            b_occ = mask_residues_batch(batch, [i])
            o_occ = net(**b_occ, return_diagnostics=False)
            loo_delta_logit[i] = base_logit - float(o_occ["logits"][0].item())
            loo_delta_prob[i] = base_prob - float(o_occ["probs"][0].item())

    fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    order_loo = list(np.argsort(-loo_delta_logit))
    order_peak = list(np.argsort(-peak_share_total))
    order_bottom = list(np.argsort(loo_delta_logit))

    rng = np.random.default_rng(42 + L)
    rand_perms = [list(rng.permutation(L)) for _ in range(20)]

    curves = {
        "fracs": fracs,
        "top_loo_prob": [],
        "top_loo_logit": [],
        "top_peak_prob": [],
        "top_peak_logit": [],
        "bottom_loo_prob": [],
        "bottom_loo_logit": [],
        "random_prob": [],
        "random_logit": [],
    }
    with torch.no_grad():
        for fr in fracs:
            k_drop = int(round(fr * L))
            if k_drop == 0:
                for key_p, key_l in [
                    ("top_loo_prob", "top_loo_logit"),
                    ("top_peak_prob", "top_peak_logit"),
                    ("bottom_loo_prob", "bottom_loo_logit"),
                    ("random_prob", "random_logit"),
                ]:
                    curves[key_p].append(base_prob)
                    curves[key_l].append(base_logit)
                continue
            for order, key_p, key_l in [
                (order_loo, "top_loo_prob", "top_loo_logit"),
                (order_peak, "top_peak_prob", "top_peak_logit"),
                (order_bottom, "bottom_loo_prob", "bottom_loo_logit"),
            ]:
                o_d = net(**mask_residues_batch(batch, order[:k_drop]), return_diagnostics=False)
                curves[key_p].append(float(o_d["probs"][0].item()))
                curves[key_l].append(float(o_d["logits"][0].item()))
            rp_list, rl_list = [], []
            for perm in rand_perms:
                o_r = net(**mask_residues_batch(batch, perm[:k_drop]), return_diagnostics=False)
                rp_list.append(float(o_r["probs"][0].item()))
                rl_list.append(float(o_r["logits"][0].item()))
            curves["random_prob"].append(float(np.mean(rp_list)))
            curves["random_logit"].append(float(np.mean(rl_list)))

    disulfides = []
    coords_np = batch["group_coords"][0].numpy()
    valid_np = batch["group_valid_mask"][0].numpy()
    for i in range(L):
        if seq[i] != "C" or valid_np[i, 2] < 0.5:
            continue
        for j in range(i + 1, L):
            if seq[j] != "C" or valid_np[j, 2] < 0.5:
                continue
            dist_sg = float(np.linalg.norm(coords_np[i, 2] - coords_np[j, 2]))
            if dist_sg <= 3.0:
                disulfides.append({
                    "res_i": i + 1,
                    "res_j": j + 1,
                    "sg_dist_A": round(dist_sg, 3),
                    "phi_ss": round(float(phi_ss_dist[i, j].item()), 4),
                })

    attn_np = attn_last.numpy()
    top_contacts = []
    for i in range(L):
        for j in range(i + 3, L):
            if valid_np[i, 2] > 0.5 and valid_np[j, 2] > 0.5:
                d_ij = float(np.linalg.norm(coords_np[i, 2] - coords_np[j, 2]))
                if d_ij <= 10.0:
                    w_att = 0.5 * (float(attn_np[3 * i + 2, 3 * j + 2]) + float(attn_np[3 * j + 2, 3 * i + 2]))
                    top_contacts.append({
                        "res_i": i + 1,
                        "aa_i": seq[i],
                        "res_j": j + 1,
                        "aa_j": seq[j],
                        "dist_A": round(d_ij, 2),
                        "attn_weight": round(w_att, 4),
                    })
    top_contacts.sort(key=lambda x: -x["attn_weight"])

    rho_peak_loo = float(stats.spearmanr(peak_share_total, loo_delta_logit).statistic)
    return {
        "local_logit": base_logit,
        "local_prob": base_prob,
        "loo_delta_logit": [round(float(x), 5) for x in loo_delta_logit],
        "loo_delta_prob": [round(float(x), 5) for x in loo_delta_prob],
        "peak_share_H": [round(float(x), 5) for x in peak_share_H],
        "peak_share_Hp": [round(float(x), 5) for x in peak_share_Hp],
        "peak_share_total": [round(float(x), 5) for x in peak_share_total],
        "rho_peak_vs_loo": round(rho_peak_loo, 4),
        "slot_gxa_shares": {
            "BB": round(float(slot_shares[0]), 4),
            "Lnk": round(float(slot_shares[1]), 4),
            "Dist": round(float(slot_shares[2]), 4),
        },
        "slot_ablation": slot_ablation_delta,
        "deletion_curves": curves,
        "disulfides": disulfides,
        "top_tertiary_distal_contacts": top_contacts[:8],
    }


def write_bfactor_pdb(src_pdb: Path, dst_pdb: Path, scores: np.ndarray) -> None:
    """Writes per-residue normalized toxicophore attribution [0, 100] into PDB B-factor column."""
    pos = np.maximum(scores, 0.0)
    mx = float(pos.max()) if pos.max() > 1e-8 else 1.0
    bf = (pos / mx) * 100.0
    out_lines = []
    for line in src_pdb.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            res_num = int(line[22:26].strip())
            idx = res_num - 1
            val = float(bf[idx]) if 0 <= idx < len(bf) else 0.0
            new_line = f"{line[:60]}{val:6.2f}{line[66:]}"
            out_lines.append(new_line)
        else:
            out_lines.append(line)
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> None:
    print("=== ToxSlot3D 3D Sub-Residue Interpretability & Causal Faithfulness Audit ===")
    npz_data = np.load(NPZ_PATH, allow_pickle=False)
    pid_to_idx = {str(pid): idx for idx, pid in enumerate(npz_data["peptide_ids"])}
    pid_to_seq = {str(pid): str(seq) for pid, seq in zip(npz_data["peptide_ids"], npz_data["sequences"])}

    p_prim = load_pred_map(PRIMARY_PREDS)
    p_deb = load_pred_map(DEBIASED_PREDS)
    p_ptox = load_pred_map(PEPTITOX_PREDS)
    p_npk = load_pred_map(NOPEAK_PREDS)

    cys_high_pool = []
    cys_zero_pool = []
    for pid, r in p_prim.items():
        if r["label"] != 1:
            continue
        seq = pid_to_seq[pid]
        if r["cys_count"] >= 2 and r["prob"] >= 0.85:
            cys_high_pool.append((pid, seq, r["prob"]))
        elif r["cys_count"] == 0 and p_deb[pid]["prob"] >= 0.50:
            cys_zero_pool.append((pid, seq, p_deb[pid]["prob"]))

    cys_high_pool.sort(key=lambda x: -x[2])
    cys_zero_pool.sort(key=lambda x: -x[2])

    selected_cys_high: List[Tuple[str, str]] = []
    for prefix in ["PEPTITOX_25318b752", "PEPTITOX_154b3dde0", "PEPTITOX_bb969df74"]:
        match = [x for x in cys_high_pool if x[0].startswith(prefix)]
        if match:
            selected_cys_high.append((match[0][0], match[0][1]))
    for pid, seq, _ in cys_high_pool:
        if len(selected_cys_high) >= 15:
            break
        if all(pid != x[0] for x in selected_cys_high) and 22 <= len(seq) <= 42:
            selected_cys_high.append((pid, seq))

    selected_cys_zero: List[Tuple[str, str]] = []
    for prefix in ["PEPTITOX_125054ced", "PEPTITOX_71356d7a5"]:
        match = [x for x in cys_zero_pool if x[0].startswith(prefix)]
        if match:
            selected_cys_zero.append((match[0][0], match[0][1]))
    for pid, seq, _ in cys_zero_pool:
        if len(selected_cys_zero) >= 15:
            break
        if all(pid != x[0] for x in selected_cys_zero):
            selected_cys_zero.append((pid, seq))

    selected = selected_cys_high + selected_cys_zero
    print(f"Selected {len(selected)} unseen Fold-2 held-out toxic peptides ({len(selected_cys_high)} Cys>=2, {len(selected_cys_zero)} Cys=0)")

    pdb_paths: Dict[str, Path] = {}
    for k_i, (pid, seq) in enumerate(selected, 1):
        pdb_paths[pid] = fetch_esmfold_pdb(pid, seq)
        if k_i % 10 == 0 or k_i == len(selected):
            print(f"  [ESMFold] Ready {k_i}/{len(selected)} PDBs")

    esm_embs = extract_esm2_embeddings(selected)

    net_prim = load_frozen_model(PRIMARY_CKPT, "wo_Debiased_Loss")
    net_deb = load_frozen_model(DEBIASED_CKPT, "PeptiPhys3D")
    print("[CKPT] Strict-loaded Primary ToxSlot3D (gamma=0.00, Fold 2 Seed 42) & ToxSlot3D-Debiased (gamma=0.35, Fold 2 Seed 43)")

    records: List[Dict[str, Any]] = []
    prim_logit_diffs, prim_prob_diffs = [], []
    deb_logit_diffs, deb_prob_diffs = [], []

    for pid, seq in selected:
        idx = pid_to_idx[pid]
        batch, pdb_meta = build_single_batch(idx, seq, pdb_paths[pid], esm_embs[pid], npz_data)

        res_prim = analyze_single_peptide(net_prim, batch, seq)
        res_deb = analyze_single_peptide(net_deb, batch, seq)

        srv_p = p_prim[pid]
        srv_d = p_deb[pid]
        prim_logit_diffs.append(abs(res_prim["local_logit"] - srv_p["logit"]))
        prim_prob_diffs.append(abs(res_prim["local_prob"] - srv_p["prob"]))
        deb_logit_diffs.append(abs(res_deb["local_logit"] - srv_d["logit"]))
        deb_prob_diffs.append(abs(res_deb["local_prob"] - srv_d["prob"]))

        short_id = pid[:18]
        bio_name, organism, _ = SHOWCASE_IDS.get(short_id, ("", "", ""))
        stratum = "Cys>=2" if srv_p["cys_count"] >= 2 else "Cys=0"

        rec = {
            "peptide_id": pid,
            "short_id": short_id,
            "bio_name": bio_name,
            "organism": organism,
            "sequence": seq,
            "length": len(seq),
            "cys_count": srv_p["cys_count"],
            "stratum": stratum,
            "mean_plddt": round(pdb_meta["mean_plddt"], 2),
            "server_preds": {
                "ToxSlot3D_gamma000": {"logit": srv_p["logit"], "prob": srv_p["prob"]},
                "ToxSlot3D_Debiased_gamma035": {"logit": srv_d["logit"], "prob": srv_d["prob"]},
                "PeptiTox": {"logit": p_ptox[pid]["logit"], "prob": p_ptox[pid]["prob"]},
                "wo_MultiScale_Readout": {"logit": p_npk[pid]["logit"], "prob": p_npk[pid]["prob"]},
            },
            "parity_abs_diff": {
                "primary_logit": round(abs(res_prim["local_logit"] - srv_p["logit"]), 5),
                "primary_prob": round(abs(res_prim["local_prob"] - srv_p["prob"]), 5),
                "debiased_logit": round(abs(res_deb["local_logit"] - srv_d["logit"]), 5),
                "debiased_prob": round(abs(res_deb["local_prob"] - srv_d["prob"]), 5),
            },
            "primary_gamma000": res_prim,
            "debiased_gamma035": res_deb,
        }
        records.append(rec)

        if short_id in SHOWCASE_IDS:
            write_bfactor_pdb(
                pdb_paths[pid],
                ATTR_PDB_DIR / f"{short_id}_primary_loo.pdb",
                np.asarray(res_prim["loo_delta_logit"]),
            )
            write_bfactor_pdb(
                pdb_paths[pid],
                ATTR_PDB_DIR / f"{short_id}_debiased_loo.pdb",
                np.asarray(res_deb["loo_delta_logit"]),
            )
            write_bfactor_pdb(
                pdb_paths[pid],
                ATTR_PDB_DIR / f"{short_id}_primary_peak.pdb",
                np.asarray(res_prim["peak_share_total"]),
            )

    print(f"\n[PARITY CHECK vs LOCKED GPU SERVER outer_test_predictions.csv (n={len(records)})]")
    print(f"  Primary ToxSlot3D (gamma=0.00):    mean|Δprob|={np.mean(prim_prob_diffs):.5f}, max|Δprob|={np.max(prim_prob_diffs):.5f}, mean|Δlogit|={np.mean(prim_logit_diffs):.5f}")
    print(f"  ToxSlot3D-Debiased (gamma=0.35):   mean|Δprob|={np.mean(deb_prob_diffs):.5f}, max|Δprob|={np.max(deb_prob_diffs):.5f}, mean|Δlogit|={np.mean(deb_logit_diffs):.5f}")

    def summarize_cohort(sub_recs: List[Dict[str, Any]], model_key: str) -> Dict[str, Any]:
        fracs = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        agg: Dict[str, Any] = {"n": len(sub_recs), "fracs": fracs}
        for cname in ["top_loo_prob", "top_peak_prob", "random_prob", "bottom_loo_prob",
                      "top_loo_logit", "top_peak_logit", "random_logit", "bottom_loo_logit"]:
            mat = np.array([r[model_key]["deletion_curves"][cname] for r in sub_recs], dtype=np.float64)
            agg[cname + "_mean"] = [round(float(x), 4) for x in mat.mean(axis=0)]
            agg[cname + "_sem"] = [round(float(x), 4) for x in (mat.std(axis=0, ddof=1) / np.sqrt(len(sub_recs)))]

        auc_loo = np.array([np.trapezoid(r[model_key]["deletion_curves"]["top_loo_prob"], fracs) / 0.5 for r in sub_recs])
        auc_peak = np.array([np.trapezoid(r[model_key]["deletion_curves"]["top_peak_prob"], fracs) / 0.5 for r in sub_recs])
        auc_rand = np.array([np.trapezoid(r[model_key]["deletion_curves"]["random_prob"], fracs) / 0.5 for r in sub_recs])
        auc_bot = np.array([np.trapezoid(r[model_key]["deletion_curves"]["bottom_loo_prob"], fracs) / 0.5 for r in sub_recs])

        t_loo_vs_rand = stats.ttest_rel(auc_loo, auc_rand)
        w_loo_vs_rand = stats.wilcoxon(auc_loo, auc_rand)
        t_peak_vs_rand = stats.ttest_rel(auc_peak, auc_rand)
        w_peak_vs_rand = stats.wilcoxon(auc_peak, auc_rand)

        drop20_loo = np.array([r[model_key]["deletion_curves"]["top_loo_logit"][0] - r[model_key]["deletion_curves"]["top_loo_logit"][2] for r in sub_recs])
        drop20_peak = np.array([r[model_key]["deletion_curves"]["top_peak_logit"][0] - r[model_key]["deletion_curves"]["top_peak_logit"][2] for r in sub_recs])
        drop20_rand = np.array([r[model_key]["deletion_curves"]["random_logit"][0] - r[model_key]["deletion_curves"]["random_logit"][2] for r in sub_recs])
        drop30_loo = np.array([r[model_key]["deletion_curves"]["top_loo_logit"][0] - r[model_key]["deletion_curves"]["top_loo_logit"][3] for r in sub_recs])
        drop30_peak = np.array([r[model_key]["deletion_curves"]["top_peak_logit"][0] - r[model_key]["deletion_curves"]["top_peak_logit"][3] for r in sub_recs])
        drop30_rand = np.array([r[model_key]["deletion_curves"]["random_logit"][0] - r[model_key]["deletion_curves"]["random_logit"][3] for r in sub_recs])

        agg["deletion_auc"] = {
            "top_loo": {"mean": round(float(auc_loo.mean()), 4), "sd": round(float(auc_loo.std(ddof=1)), 4)},
            "top_peak": {"mean": round(float(auc_peak.mean()), 4), "sd": round(float(auc_peak.std(ddof=1)), 4)},
            "random": {"mean": round(float(auc_rand.mean()), 4), "sd": round(float(auc_rand.std(ddof=1)), 4)},
            "bottom_loo": {"mean": round(float(auc_bot.mean()), 4), "sd": round(float(auc_bot.std(ddof=1)), 4)},
            "p_ttest_loo_vs_rand": float(t_loo_vs_rand.pvalue),
            "p_wilcoxon_loo_vs_rand": float(w_loo_vs_rand.pvalue),
            "p_ttest_peak_vs_rand": float(t_peak_vs_rand.pvalue),
            "p_wilcoxon_peak_vs_rand": float(w_peak_vs_rand.pvalue),
        }
        agg["logit_drop_at_20pct"] = {
            "top_loo_mean": round(float(drop20_loo.mean()), 4),
            "top_peak_mean": round(float(drop20_peak.mean()), 4),
            "random_mean": round(float(drop20_rand.mean()), 4),
            "p_wilcoxon_loo_vs_rand": float(stats.wilcoxon(drop20_loo, drop20_rand).pvalue),
            "p_wilcoxon_peak_vs_rand": float(stats.wilcoxon(drop20_peak, drop20_rand).pvalue),
        }
        agg["logit_drop_at_30pct"] = {
            "top_loo_mean": round(float(drop30_loo.mean()), 4),
            "top_peak_mean": round(float(drop30_peak.mean()), 4),
            "random_mean": round(float(drop30_rand.mean()), 4),
            "p_wilcoxon_loo_vs_rand": float(stats.wilcoxon(drop30_loo, drop30_rand).pvalue),
            "p_wilcoxon_peak_vs_rand": float(stats.wilcoxon(drop30_peak, drop30_rand).pvalue),
        }

        for sname in ["BB", "Lnk", "Dist"]:
            gxa_vals = np.array([r[model_key]["slot_gxa_shares"][sname] for r in sub_recs])
            ab_vals = np.array([r[model_key]["slot_ablation"][sname]["abs_delta_logit"] for r in sub_recs])
            agg.setdefault("slot_gxa_summary", {})[sname] = {
                "mean": round(float(gxa_vals.mean()), 4),
                "sd": round(float(gxa_vals.std(ddof=1)), 4),
            }
            agg.setdefault("slot_ablation_abs_delta_logit", {})[sname] = {
                "mean": round(float(ab_vals.mean()), 4),
                "sd": round(float(ab_vals.std(ddof=1)), 4),
            }
        g_dist = np.array([r[model_key]["slot_gxa_shares"]["Dist"] for r in sub_recs])
        g_bb = np.array([r[model_key]["slot_gxa_shares"]["BB"] for r in sub_recs])
        g_lnk = np.array([r[model_key]["slot_gxa_shares"]["Lnk"] for r in sub_recs])
        agg["slot_gxa_p_dist_vs_bb"] = float(stats.wilcoxon(g_dist, g_bb).pvalue)
        agg["slot_gxa_p_dist_vs_lnk"] = float(stats.wilcoxon(g_dist, g_lnk).pvalue)

        rhos = np.array([r[model_key]["rho_peak_vs_loo"] for r in sub_recs])
        agg["peak_vs_loo_spearman_mean"] = round(float(rhos.mean()), 4)
        agg["peak_vs_loo_spearman_sd"] = round(float(rhos.std(ddof=1)), 4)
        return agg

    summary = {
        "cohort_n": len(records),
        "cys_high_n": len(selected_cys_high),
        "cys_zero_n": len(selected_cys_zero),
        "checkpoints": {
            "primary_gamma000": str(PRIMARY_CKPT.name),
            "primary_sha256": hashlib.sha256(PRIMARY_CKPT.read_bytes()).hexdigest(),
            "debiased_gamma035": str(DEBIASED_CKPT.name),
            "debiased_sha256": hashlib.sha256(DEBIASED_CKPT.read_bytes()).hexdigest(),
        },
        "parity": {
            "primary_mean_abs_prob_diff": round(float(np.mean(prim_prob_diffs)), 5),
            "primary_max_abs_prob_diff": round(float(np.max(prim_prob_diffs)), 5),
            "primary_mean_abs_logit_diff": round(float(np.mean(prim_logit_diffs)), 5),
            "debiased_mean_abs_prob_diff": round(float(np.mean(deb_prob_diffs)), 5),
            "debiased_max_abs_prob_diff": round(float(np.max(deb_prob_diffs)), 5),
            "debiased_mean_abs_logit_diff": round(float(np.mean(deb_logit_diffs)), 5),
        },
        "primary_all30": summarize_cohort(records, "primary_gamma000"),
        "primary_cys_high15": summarize_cohort([r for r in records if r["stratum"] == "Cys>=2"], "primary_gamma000"),
        "primary_cys_zero15": summarize_cohort([r for r in records if r["stratum"] == "Cys=0"], "primary_gamma000"),
        "debiased_all30": summarize_cohort(records, "debiased_gamma035"),
        "debiased_cys_high15": summarize_cohort([r for r in records if r["stratum"] == "Cys>=2"], "debiased_gamma035"),
        "debiased_cys_zero15": summarize_cohort([r for r in records if r["stratum"] == "Cys=0"], "debiased_gamma035"),
    }

    payload = {"summary": summary, "peptides": records}
    out_json = OUT_DIR / "interpretability_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_json}")

    print("\n=== AGGREGATE CAUSAL FAITHFULNESS & 3-SLOT SUMMARY (Primary ToxSlot3D, n=30) ===")
    pa = summary["primary_all30"]
    print("  Deletion AUC (lower=more faithful):", pa["deletion_auc"])
    print("  Logit drop @20%:", pa["logit_drop_at_20pct"])
    print("  Logit drop @30%:", pa["logit_drop_at_30pct"])
    print("  3-Slot GxA Shares (All 30):", pa["slot_gxa_summary"], "p(Dist vs BB)=", pa["slot_gxa_p_dist_vs_bb"], "p(Dist vs Lnk)=", pa["slot_gxa_p_dist_vs_lnk"])
    print("  3-Slot Ablation |Δlogit| (All 30):", pa["slot_ablation_abs_delta_logit"])
    print("  3-Slot GxA Shares (Cys>=2):", summary["primary_cys_high15"]["slot_gxa_summary"])
    print("  3-Slot GxA Shares (Cys=0): ", summary["primary_cys_zero15"]["slot_gxa_summary"])

    print("\n=== SHOWCASE FOLD-2 HELD-OUT PEPTIDES ===")
    for r in records:
        if r["short_id"] in SHOWCASE_IDS:
            mk = "debiased_gamma035" if r["short_id"] == "PEPTITOX_71356d7a5" else "primary_gamma000"
            loo = np.array(r[mk]["loo_delta_logit"])
            pk = np.array(r[mk]["peak_share_total"])
            top6 = np.argsort(-loo)[:6]
            top_str = ", ".join(f"{r['sequence'][i]}{i+1}(Δ={loo[i]:+.2f},pk={pk[i]*100:.1f}%)" for i in top6)
            print(f"  {r['short_id']} | {r['bio_name']} ({r['stratum']}, L={r['length']}, pLDDT={r['mean_plddt']:.1f})")
            print(f"    Server prob: ToxSlot3D={r['server_preds']['ToxSlot3D_gamma000']['prob']:.4f}, Debiased={r['server_preds']['ToxSlot3D_Debiased_gamma035']['prob']:.4f}, PeptiTox={r['server_preds']['PeptiTox']['prob']:.4f}, noPeak={r['server_preds']['wo_MultiScale_Readout']['prob']:.4f}")
            print(f"    Local parity Δprob: prim={r['parity_abs_diff']['primary_prob']:.5f}, deb={r['parity_abs_diff']['debiased_prob']:.5f}")
            print(f"    Disulfides: {r[mk]['disulfides']}")
            print(f"    Top-6 LOO hotspots ({mk}): {top_str}")


if __name__ == "__main__":
    main()
