#!/usr/bin/env python3
"""Evaluation metrics, statistical testing, and result aggregation."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import torch
from scipy import stats as sp_stats

from dataset import (
    UnifiedDataStore,
    build_fold_dataloaders,
    build_hemolysis32_dataloader,
    get_classical_arrays,
    get_data_store,
    move_batch_to_device,
)
from model import (
    ALL_MODEL_IDS,
    MODEL_SPECS,
    POTENTIAL_FLAGS,
    SUITE_MODELS,
    PeptiPhys3D,
    build_model,
    extract_learned_physics_parameters,
    load_classical_bundle,
    predict_classical_estimator,
    resolve_models_arg,
)
from train import (
    atomic_copy_file,
    atomic_write_csv,
    atomic_write_json,
    build_task_schedule,
    compute_binary_metrics,
    compute_hemolysis32_metrics,
    infer_neural_loader,
    is_run_completed_and_valid,
    now_iso,
    relpath_str,
    save_run_predictions_and_done,
    sha256_file,
    update_best_checkpoint_hierarchy,
)

PRIMARY_METRICS = [
    "MCC",
    "AUPRC",
    "AUROC",
    "F1",
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "BCE",
    "Brier",
]
PAIRED_TEST_METRICS = ["MCC", "AUPRC", "AUROC", "F1", "BCE", "Brier"]
LOWER_IS_BETTER = {"BCE", "Brier"}

KEY_MECHANISTIC_PAIRS: List[Tuple[str, str, str]] = [
    (
        "PeptiPhys3D",
        "wo_3D_Branch",
        "Full PeptiPhys3D vs standard un-inflated frozen ESM-2 sequence-only ablation (uniform d_cls=256)",
    ),
    (
        "PeptiPhys3D",
        "wo_SubResidue_Slots",
        "K=3 sub-residue pharmacophore slots vs pure K=1 backbone-only ablation (uniform d_cls=256)",
    ),
    (
        "PeptiPhys3D",
        "wo_Biophys_Potentials",
        "Four explicit analytical biophysical potentials & surface moments vs zeroed biophysical potential channels",
    ),
    (
        "PeptiPhys3D",
        "wo_PhysChem_Priors",
        "553-D AAindex1 slot conditioning & 474-D global biophysical composition branch vs ablated priors",
    ),
    (
        "PeptiPhys3D",
        "wo_3D_Coordinates",
        "Explicit 3D spatial contacts, RBFs, potentials, orientations & dihedrals vs geometry-neutral 3-slot topology",
    ),
    (
        "PeptiPhys3D",
        "wo_MultiScale_Readout",
        "Multi-scale Mean+Max+Pharmacophore-Peak readout vs masked-mean residue pooling only",
    ),
    (
        "PeptiPhys3D",
        "wo_Debiased_Loss",
        "Module 3 Disulfide-Debiased Minority-Stratum Risk Loss (gamma=0.35) vs unweighted BCE on identical scalar-invariant PeptiPhys3D architecture",
    ),
]


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _safe_mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return m, s


def _holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: float(x[1]))
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_raw) in enumerate(indexed):
        scaled = min(1.0, float(p_raw) * float(m - rank))
        running_max = max(running_max, scaled)
        adj[orig_idx] = running_max
    return adj


def _safe_paired_tests(ref_vals: Sequence[float], base_vals: Sequence[float]) -> Dict[str, Any]:
    r = np.asarray(ref_vals, dtype=np.float64)
    b = np.asarray(base_vals, dtype=np.float64)
    deltas = r - b
    k = int(len(deltas))
    d_mean, d_std = _safe_mean_std(deltas)

    if k < 2:
        return {
            "n_folds": k,
            "df": max(0, k - 1),
            "delta_mean": d_mean,
            "delta_std": 0.0,
            "ci95_low": d_mean,
            "ci95_high": d_mean,
            "t_stat": 0.0,
            "p_ttest": 1.0,
            "w_stat": 0.0,
            "p_wilcoxon": 1.0,
        }

    se = d_std / math.sqrt(k)
    t_crit = float(sp_stats.t.ppf(0.975, df=k - 1))
    ci_low = float(d_mean - t_crit * se)
    ci_high = float(d_mean + t_crit * se)

    if np.allclose(deltas, 0.0, atol=1e-15):
        t_stat, p_ttest = 0.0, 1.0
    elif d_std < 1e-15:
        t_stat = float(math.copysign(1e12, d_mean))
        p_ttest = 0.0
    else:
        t_res = sp_stats.ttest_rel(r, b, alternative="two-sided")
        t_stat = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        p_ttest = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    nz = deltas[np.abs(deltas) > 1e-15]
    if len(nz) == 0:
        w_stat, p_wilc = 0.0, 1.0
    else:
        try:
            w_res = sp_stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
            w_stat = float(w_res.statistic) if math.isfinite(float(w_res.statistic)) else 0.0
            p_wilc = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0
        except Exception:
            w_stat, p_wilc = 0.0, 1.0

    return {
        "n_folds": k,
        "df": k - 1,
        "delta_mean": d_mean,
        "delta_std": d_std,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "w_stat": w_stat,
        "p_wilcoxon": p_wilc,
    }


def _load_prediction_csv_bundle(
    csv_path: Path,
    store: Optional[UnifiedDataStore] = None,
    sensitivity_only: bool = False,
) -> Dict[str, Any]:
    rows = read_csv_dicts(csv_path)
    if sensitivity_only:
        rows = [r for r in rows if int(r.get("sensitivity_keep", "1")) == 1]

    pids = [r["peptide_id"] for r in rows]
    gids = [r.get("group_id", "") for r in rows]
    labels = [int(float(r["label"])) for r in rows]
    probs = [float(r["probability"]) for r in rows]
    has_logits = bool(rows) and all(str(r.get("logit", "")).strip() != "" for r in rows)
    logits = [float(r["logit"]) for r in rows] if has_logits else None

    cys_counts: List[int] = []
    for r in rows:
        if "cys_count" in r and str(r["cys_count"]).strip() != "":
            cys_counts.append(int(r["cys_count"]))
        elif store is not None and r["peptide_id"] in store.pid_to_index:
            idx = store.pid_to_index[r["peptide_id"]]
            cys_counts.append(int(str(store.seq2d["sequences"][idx]).count("C")))
        else:
            cys_counts.append(0)

    pid_map = {r["peptide_id"]: (int(float(r["label"])), float(r["probability"])) for r in rows}
    return {
        "peptide_ids": pids,
        "group_ids": gids,
        "cys_counts": cys_counts,
        "labels": labels,
        "probs": probs,
        "logits": logits,
        "pid_map": pid_map,
    }


def summarize_scope_runs(run_records: Dict[Tuple[int, int], Dict[str, Any]]) -> Dict[str, Any]:
    if not run_records:
        return {"completed_runs": 0, "run_level": {}, "fold_level": {}, "oof_pooled": {}}

    sorted_keys = sorted(run_records.keys())
    folds = sorted({f for f, _ in sorted_keys})
    seeds = sorted({s for _, s in sorted_keys})

    run_level: Dict[str, Any] = {}
    for m in PRIMARY_METRICS:
        vals = [float(run_records[k]["metrics"][m]) for k in sorted_keys]
        mean_v, std_v = _safe_mean_std(vals)
        run_level[m] = {"mean": mean_v, "std": std_v}

    per_fold_means: Dict[str, Dict[str, float]] = {}
    for f in folds:
        f_keys = [k for k in sorted_keys if k[0] == f]
        per_fold_means[str(f)] = {
            m: float(np.mean([float(run_records[k]["metrics"][m]) for k in f_keys]))
            for m in PRIMARY_METRICS
        }

    fold_level: Dict[str, Any] = {"per_fold": per_fold_means}
    for m in PRIMARY_METRICS:
        f_vals = [per_fold_means[str(f)][m] for f in folds]
        mean_v, std_v = _safe_mean_std(f_vals)
        fold_level[m] = {"mean": mean_v, "std": std_v}

    oof_by_seed: Dict[str, Any] = {}
    for s in seeds:
        s_keys = [k for k in sorted_keys if k[1] == s]
        all_y: List[int] = []
        all_p: List[float] = []
        all_z: List[float] = []
        has_all_z = True
        for k in s_keys:
            rec = run_records[k]
            all_y.extend(rec["labels"])
            all_p.extend(rec["probs"])
            if rec["logits"] is not None:
                all_z.extend(rec["logits"])
            else:
                has_all_z = False
        pooled_scores = compute_binary_metrics(all_y, all_p, all_z if has_all_z else None, threshold=0.5)
        oof_by_seed[str(s)] = pooled_scores

    oof_summary: Dict[str, Any] = {"by_seed": oof_by_seed}
    for m in PRIMARY_METRICS:
        s_vals = [float(oof_by_seed[str(s)][m]) for s in seeds]
        mean_v, std_v = _safe_mean_std(s_vals)
        oof_summary[m] = {"mean": mean_v, "std": std_v}

    return {
        "completed_runs": len(sorted_keys),
        "completed_folds": folds,
        "completed_seeds": seeds,
        "run_level": run_level,
        "fold_level": fold_level,
        "oof_pooled": oof_summary,
    }


def _recompute_missing_run_from_checkpoint(
    store: UnifiedDataStore,
    exp_ckpt_path: Path,
    run_dir: Path,
    pkg_root: Path,
    ckpt_dir: Path,
    mode: str,
    batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
) -> Optional[Dict[str, Any]]:
    if not exp_ckpt_path.is_file():
        return None
    saved = torch.load(exp_ckpt_path, map_location="cpu", weights_only=False)
    if saved.get("mode") != mode:
        return None

    model_id = str(saved["model_id"])
    is_neural = bool(saved["is_neural"])
    fold = int(saved["fold"])
    seed = int(saved["seed"])
    ckpt_sha = sha256_file(exp_ckpt_path)

    req_3slot = bool(MODEL_SPECS[model_id]["requires_server_3slot"])
    req_3d = bool(MODEL_SPECS[model_id]["requires_server_3d_esm"])
    store.ensure_hydrated(requires_3slot=req_3slot, requires_3d_esm=req_3d)

    if is_neural:
        aaindex_dim = int(store.seq2d["aaindex_norm"].shape[-1]) if store.seq2d is not None else 553
        _, val_loader, test_loader = build_fold_dataloaders(
            store=store,
            fold=fold,
            seed=seed,
            batch_size=batch_size,
            include_3slot=req_3slot,
            include_3d_esm=req_3d,
        )
        hemo_loader = build_hemolysis32_dataloader(
            store=store,
            batch_size=batch_size,
            include_3slot=req_3slot,
            include_3d_esm=req_3d,
        )
        net = build_model(model_id, aaindex_dim=aaindex_dim).to(device)
        net.load_state_dict(saved["state_dict"])
        net.eval()
        val_out = infer_neural_loader(net, val_loader, device)
        test_out = infer_neural_loader(net, test_loader, device)
        hemo_out = infer_neural_loader(net, hemo_loader, device) if hemo_loader is not None else None
        extra_meta = {
            "train_n": len(store.splits["folds"][str(fold)]["train"]),
            "val_n": int(len(val_out["labels"])),
            "trainable_parameters": int(saved.get("trainable_parameters", 0)),
            "debiased_loss_gamma": float(
                saved.get("config", {}).get(
                    "debiased_loss_gamma", MODEL_SPECS[model_id].get("debiased_loss_gamma", 0.0)
                )
            ),
            "debiased_stratum_weights": saved.get("config", {}).get("debiased_stratum_weights", None),
            "best_epoch": int(saved.get("best_epoch", 1)),
            "epochs_completed": int(saved.get("epochs_completed", 1)),
            "stop_reason": "CHECKPOINT_EVAL",
            "training_seconds": 0.0,
        }
        del net, val_loader, test_loader, hemo_loader
    else:
        bundle = load_classical_bundle(saved)
        f_info = store.splits["folds"][str(fold)]
        X_va, y_va, meta_va = get_classical_arrays(store, model_id, f_info["val"])
        X_te, y_te, meta_te = get_classical_arrays(store, model_id, f_info["test"])
        z_va, p_va = predict_classical_estimator(bundle, X_va)
        z_te, p_te = predict_classical_estimator(bundle, X_te)
        val_out = {
            "peptide_ids": [m["peptide_id"] for m in meta_va],
            "group_ids": [m["group_id"] for m in meta_va],
            "cys_counts": [int(m["cys_count"]) for m in meta_va],
            "labels": [int(v) for v in y_va.tolist()],
            "logits": z_va.tolist(),
            "probs": p_va.tolist(),
        }
        test_out = {
            "peptide_ids": [m["peptide_id"] for m in meta_te],
            "group_ids": [m["group_id"] for m in meta_te],
            "cys_counts": [int(m["cys_count"]) for m in meta_te],
            "labels": [int(v) for v in y_te.tolist()],
            "sensitivity_keep": [int(v) for v in f_info["test_sensitivity_keep_mask"]],
            "logits": z_te.tolist(),
            "probs": p_te.tolist(),
        }
        hemo_out = None
        if store.hemo_seq2d is not None and (not req_3d or store.has_hemo_3d_esm):
            n_h = len(store.hemo_seq2d["peptide_ids"])
            X_h, _, meta_h = get_classical_arrays(store, model_id, list(range(n_h)), is_hemolysis32=True)
            z_h, p_h = predict_classical_estimator(bundle, X_h)
            hemo_out = {
                "peptide_ids": [m["peptide_id"] for m in meta_h],
                "group_ids": [m["group_id"] for m in meta_h],
                "logits": z_h.tolist(),
                "probs": p_h.tolist(),
            }
        extra_meta = {
            "train_n": len(f_info["train"]),
            "val_n": int(len(val_out["labels"])),
            "trainable_parameters": 0,
            "best_epoch": 1,
            "epochs_completed": 1,
            "stop_reason": "CHECKPOINT_EVAL",
            "training_seconds": 0.0,
        }

    done_obj = save_run_predictions_and_done(
        run_dir=run_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        ckpt_sha=ckpt_sha,
        mode=mode,
        model_id=model_id,
        is_neural=is_neural,
        fold=fold,
        seed=seed,
        val_out=val_out,
        test_out=test_out,
        hemo_out=hemo_out,
        hemo_seq2d=store.hemo_seq2d if hemo_out is not None else None,
        extra_meta=extra_meta,
    )
    update_best_checkpoint_hierarchy(
        ckpt_dir=ckpt_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        model_id=model_id,
        fold=fold,
        seed=seed,
        val_loss=float(done_obj["best_val_loss"]),
        is_neural=is_neural,
        mode=mode,
    )
    del saved
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return done_obj


def compute_paired_model_comparison(
    ref_scope_runs: Dict[Tuple[int, int], Dict[str, Any]],
    comp_scope_runs: Dict[Tuple[int, int], Dict[str, Any]],
    is_neural_ref: bool,
    is_neural_comp: bool,
) -> Dict[str, Dict[str, Any]]:
    ref_folds = sorted({f for f, _ in ref_scope_runs.keys()})
    comp_folds = sorted({f for f, _ in comp_scope_runs.keys()})
    shared_folds = [f for f in ref_folds if f in comp_folds]
    if not shared_folds:
        return {}

    ref_fold_means: Dict[str, List[float]] = {m: [] for m in PAIRED_TEST_METRICS}
    comp_fold_means: Dict[str, List[float]] = {m: [] for m in PAIRED_TEST_METRICS}

    for f in shared_folds:
        r_seeds = sorted(s for fi, s in ref_scope_runs.keys() if fi == f)
        c_seeds = sorted(s for fi, s in comp_scope_runs.keys() if fi == f)
        if not r_seeds or not c_seeds:
            continue

        if is_neural_ref and is_neural_comp:
            paired_seeds = [s for s in r_seeds if s in c_seeds]
            if not paired_seeds:
                continue
            r_use, c_use = paired_seeds, paired_seeds
        else:
            r_use, c_use = r_seeds, c_seeds

        r0_map = ref_scope_runs[(f, r_use[0])]["pid_map"]
        c0_map = comp_scope_runs[(f, c_use[0])]["pid_map"]
        if set(r0_map.keys()) != set(c0_map.keys()):
            raise ValueError(f"Peptide cohort mismatch in paired comparison at fold={f}")
        for pid, (rlab, _) in r0_map.items():
            if rlab != c0_map[pid][0]:
                raise ValueError(f"Label mismatch for {pid} in paired comparison at fold={f}")

        for m in PAIRED_TEST_METRICS:
            ref_fold_means[m].append(
                float(np.mean([float(ref_scope_runs[(f, s)]["metrics"][m]) for s in r_use]))
            )
            comp_fold_means[m].append(
                float(np.mean([float(comp_scope_runs[(f, s)]["metrics"][m]) for s in c_use]))
            )

    out: Dict[str, Dict[str, Any]] = {}
    for m in PAIRED_TEST_METRICS:
        r_arr = ref_fold_means[m]
        c_arr = comp_fold_means[m]
        if not r_arr:
            continue
        stats_res = _safe_paired_tests(r_arr, c_arr)
        deltas = np.asarray(r_arr, dtype=np.float64) - np.asarray(c_arr, dtype=np.float64)
        wins = int(np.sum(deltas < -1e-12)) if m in LOWER_IS_BETTER else int(np.sum(deltas > 1e-12))
        out[m] = {
            "ref_fold_mean": float(np.mean(r_arr)),
            "comp_fold_mean": float(np.mean(c_arr)),
            **stats_res,
            "folds_ref_better": wins,
        }
    return out


def _spearman_fast(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    res = sp_stats.spearmanr(x, y)
    val = float(res.statistic)
    return val if math.isfinite(val) else 0.0


def bootstrap_hemolysis32_cluster(
    ens_probs: np.ndarray,
    hemo_seq2d: Dict[str, np.ndarray],
    ref_ens_probs: Optional[np.ndarray] = None,
    n_resamples: int = 2000,
    seed: int = 20261107,
) -> Dict[str, Any]:
    comps = [str(g) for g in hemo_seq2d["group_ids"].tolist()]
    uniq_comps = sorted(set(comps))
    comp_to_idx = [np.asarray([i for i, c in enumerate(comps) if c == uc], dtype=np.int64) for uc in uniq_comps]
    n_c = len(uniq_comps)

    endpoints = {
        "50uM": np.asarray(hemo_seq2d["hemolysis_50uM"], dtype=np.float64),
        "150uM": np.asarray(hemo_seq2d["hemolysis_150uM"], dtype=np.float64),
        "250uM": np.asarray(hemo_seq2d["hemolysis_250uM"], dtype=np.float64),
        "dose_AUC": np.asarray(hemo_seq2d["hemolysis_auc"], dtype=np.float64),
    }

    rng = np.random.default_rng(seed)
    draws_rho: Dict[str, List[float]] = {k: [] for k in endpoints}
    draws_delta: Dict[str, List[float]] = {k: [] for k in endpoints}

    for _ in range(n_resamples):
        picked = rng.integers(0, n_c, size=n_c)
        sample_idx = np.concatenate([comp_to_idx[j] for j in picked], axis=0)
        p_sub = ens_probs[sample_idx]
        r_sub = ref_ens_probs[sample_idx] if ref_ens_probs is not None else None
        for k, y_full in endpoints.items():
            y_sub = y_full[sample_idx]
            rho_m = _spearman_fast(p_sub, y_sub)
            draws_rho[k].append(rho_m)
            if r_sub is not None:
                rho_r = _spearman_fast(r_sub, y_sub)
                draws_delta[k].append(rho_r - rho_m)

    boot_out: Dict[str, Any] = {
        "n_clusters": n_c,
        "n_resamples": n_resamples,
        "seed": seed,
        "endpoints": {},
    }
    for k, y_full in endpoints.items():
        arr = np.asarray(draws_rho[k], dtype=np.float64)
        ep_dict: Dict[str, Any] = {
            "point_spearman_r": _spearman_fast(ens_probs, y_full),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }
        if ref_ens_probs is not None:
            d_arr = np.asarray(draws_delta[k], dtype=np.float64)
            pt_delta = _spearman_fast(ref_ens_probs, y_full) - ep_dict["point_spearman_r"]
            ep_dict["delta_rho_PeptiPhys3D_minus_model"] = float(pt_delta)
            ep_dict["delta_ci95_low"] = float(np.percentile(d_arr, 2.5))
            ep_dict["delta_ci95_high"] = float(np.percentile(d_arr, 97.5))
        boot_out["endpoints"][k] = ep_dict
    return boot_out


def _random_so3_and_translation(
    seed: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    d = torch.diagonal(r)
    ph = torch.where(d >= 0, torch.ones_like(d), -torch.ones_like(d))
    q = q * ph.unsqueeze(0)
    if float(torch.linalg.det(q).item()) < 0.0:
        q[:, 0] = -q[:, 0]
    t = torch.randn((3,), generator=gen, dtype=torch.float64) * 12.5
    return q.to(device=device, dtype=dtype), t.to(device=device, dtype=dtype)


def _apply_se3_to_batch(
    batch: Dict[str, Any],
    rot: torch.Tensor,
    trans: torch.Tensor,
) -> Dict[str, Any]:
    out = dict(batch)
    res_mask = batch["residue_mask"].bool()

    if "group_coords" in batch and "group_valid_mask" in batch:
        g_valid = (batch["group_valid_mask"].bool() & res_mask.unsqueeze(-1)).unsqueeze(-1)
        gc = batch["group_coords"].float()
        gc_tf = torch.matmul(gc, rot.T) + trans.view(1, 1, 1, 3)
        out["group_coords"] = torch.where(g_valid, gc_tf, torch.zeros_like(gc_tf))

    if "group_orient" in batch and "group_orient_valid" in batch and "group_valid_mask" in batch:
        o_valid = (
            batch["group_orient_valid"].bool()
            & batch["group_valid_mask"].bool().unsqueeze(-1)
            & res_mask.unsqueeze(-1).unsqueeze(-1)
        ).unsqueeze(-1)
        go = batch["group_orient"].float()
        go_tf = torch.matmul(go, rot.T)
        out["group_orient"] = torch.where(o_valid, go_tf, torch.zeros_like(go_tf))

    rm_xyz = res_mask.unsqueeze(-1)
    for ck in ("ca_coords", "n_coords", "c_coords", "o_coords", "cb_coords", "res_centroids"):
        if ck in batch:
            arr = batch[ck].float()
            arr_tf = torch.matmul(arr, rot.T) + trans.view(1, 1, 3)
            out[ck] = torch.where(rm_xyz, arr_tf, torch.zeros_like(arr_tf))

    out["recompute_geom"] = True
    return out


def _perturb_batch_e2(batch: Dict[str, Any], condition: str, rng_seed: int = 20261113) -> Dict[str, Any]:
    if condition == "baseline_clean":
        return batch
    out = dict(batch)
    gs = batch["group_scalars"].clone()
    if condition == "zero_orient":
        out["group_orient"] = torch.zeros_like(batch["group_orient"])
    elif condition == "zero_charge_hydro":
        out["group_charge"] = torch.zeros_like(batch["group_charge"])
        out["group_hydro"] = torch.zeros_like(batch["group_hydro"])
        gs[..., 3:6] = 0.0
        out["group_scalars"] = gs
    elif condition == "zero_exposure_sasa":
        out["group_sasa"] = torch.zeros_like(batch["group_sasa"])
        gs[..., 15] = 0.0
        out["group_scalars"] = gs
    elif condition == "zero_plddt_conf":
        out["group_plddt"] = torch.zeros_like(batch["group_plddt"])
        gs[..., 13] = 0.0
        out["group_scalars"] = gs
    elif condition == "scramble_inter_residue_coords":
        gc = batch["group_coords"].clone()
        res_mask = batch["residue_mask"].bool()
        gen = torch.Generator(device="cpu").manual_seed(int(rng_seed))
        for b in range(gc.shape[0]):
            L_i = int(res_mask[b].sum().item())
            if L_i > 1:
                perm = torch.randperm(L_i, generator=gen, device="cpu").to(gc.device)
                bb_orig = gc[b, :L_i, 0:1, :].clone()
                rel_slots = gc[b, :L_i, :, :] - bb_orig
                gc[b, :L_i, :, :] = bb_orig[perm] + rel_slots
        out["group_coords"] = gc
    else:
        raise ValueError(f"Unknown E2 perturbation condition: {condition}")
    return out


@torch.no_grad()
def run_e1_se3_invariance_audit(
    store: UnifiedDataStore,
    ckpt_dir: Path,
    mode: str,
    completed_ckpts_by_model: Dict[str, List[Tuple[int, int, Path]]],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    e1_models = [m for m in ALL_MODEL_IDS if MODEL_SPECS[m]["is_neural"] and m in completed_ckpts_by_model]
    if not e1_models:
        return {"status": "SKIPPED_NO_NEURAL_CHECKPOINTS", "models": {}}, []

    need_3slot = any(MODEL_SPECS[m]["requires_server_3slot"] for m in e1_models)
    need_3d = any(MODEL_SPECS[m]["requires_server_3d_esm"] for m in e1_models)
    try:
        store.ensure_hydrated(requires_3slot=need_3slot, requires_3d_esm=need_3d)
    except Exception as exc:
        return {"status": f"SKIPPED_UNHYDRATED: {exc}", "models": {}}, []

    _, _, test_loader = build_fold_dataloaders(
        store=store,
        fold=1,
        seed=42,
        batch_size=batch_size,
        include_3slot=need_3slot,
        include_3d_esm=need_3d,
    )
    first_batch = move_batch_to_device(next(iter(test_loader)), device)
    rot, trans = _random_so3_and_translation(seed=20261113, device=device, dtype=torch.float32)
    tf_batch = _apply_se3_to_batch(first_batch, rot, trans)
    det_r = float(torch.linalg.det(rot.double()).item())

    aaindex_dim = int(store.seq2d["aaindex_norm"].shape[-1]) if store.seq2d is not None else 553
    e1_dict: Dict[str, Any] = {}
    e1_rows: List[Dict[str, Any]] = []

    for mid in e1_models:
        pm_path = ckpt_dir / "best_per_model" / f"best_{mid}.pth"
        ckpt_path = pm_path if pm_path.is_file() else completed_ckpts_by_model[mid][0][2]
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if saved.get("mode") != mode:
            ckpt_path = completed_ckpts_by_model[mid][0][2]
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        net = build_model(mid, aaindex_dim=aaindex_dim).to(device)
        net.load_state_dict(saved["state_dict"])
        net.eval()

        b_clean = dict(first_batch)
        b_clean["recompute_geom"] = True
        out_orig = net(**b_clean)
        out_tf = net(**tf_batch)

        logit_diff = float((out_orig["logits"] - out_tf["logits"]).abs().max().item())
        prob_diff = float((out_orig["probs"] - out_tf["probs"]).abs().max().item())
        passed = bool(prob_diff < 1e-4)

        rec = {
            "section": "E1_SE3_Invariance",
            "model_id": mid,
            "condition": "SO3_rotation_plus_R3_translation",
            "det_R": round(det_r, 8),
            "max_abs_logit_diff": logit_diff,
            "max_abs_prob_diff": prob_diff,
            "invariant_pass_lt_1e4": passed,
            "MCC": 0.0,
            "AUPRC": 0.0,
            "AUROC": 0.0,
            "delta_MCC_vs_clean": 0.0,
        }
        e1_dict[mid] = rec
        e1_rows.append(rec)
        del net, saved

    return {"status": "PASS", "det_R": det_r, "models": e1_dict}, e1_rows


@torch.no_grad()
def run_e2_perturbations(
    store: UnifiedDataStore,
    completed_ckpts_by_model: Dict[str, List[Tuple[int, int, Path]]],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    targets = [m for m in ("PeptiPhys3D", "wo_Biophys_Potentials") if m in completed_ckpts_by_model]
    if not targets or not (store.has_3slot and store.has_3d_esm):
        return {"status": "SKIPPED_MISSING_PEPTIPHYS3D_OR_WO_BIOPHYS_POTENTIALS", "models": {}}, []

    conditions = [
        "baseline_clean",
        "zero_orient",
        "zero_charge_hydro",
        "zero_exposure_sasa",
        "zero_plddt_conf",
        "scramble_inter_residue_coords",
    ]
    _, _, test_loader = build_fold_dataloaders(
        store=store, fold=1, seed=42, batch_size=batch_size, include_3slot=True, include_3d_esm=True
    )
    aaindex_dim = int(store.seq2d["aaindex_norm"].shape[-1]) if store.seq2d is not None else 553

    e2_out: Dict[str, Any] = {}
    e2_rows: List[Dict[str, Any]] = []

    for mid in targets:
        f1_ckpts = [(f, s, p) for f, s, p in completed_ckpts_by_model[mid] if f == 1]
        if not f1_ckpts:
            f1_ckpts = [completed_ckpts_by_model[mid][0]]

        cond_metrics: Dict[str, List[Dict[str, float]]] = {c: [] for c in conditions}
        for fold_i, seed_i, ckpt_path in f1_ckpts:
            if fold_i != 1:
                _, _, cur_loader = build_fold_dataloaders(
                    store=store, fold=fold_i, seed=seed_i, batch_size=batch_size, include_3slot=True, include_3d_esm=True
                )
            else:
                cur_loader = test_loader

            saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            net = build_model(mid, aaindex_dim=aaindex_dim).to(device)
            net.load_state_dict(saved["state_dict"])
            net.eval()

            for cond in conditions:
                ys, ps, zs = [], [], []
                for b_idx, batch in enumerate(cur_loader):
                    xb = move_batch_to_device(batch, device)
                    xb_p = _perturb_batch_e2(xb, cond, rng_seed=20261113 + 97 * b_idx + seed_i)
                    out = net(**xb_p)
                    ys.extend([int(round(float(v))) for v in batch["label"].tolist()])
                    zs.extend(out["logits"].detach().float().cpu().tolist())
                    ps.extend(out["probs"].detach().float().cpu().tolist())
                m_sc = compute_binary_metrics(ys, ps, zs, threshold=0.5)
                cond_metrics[cond].append(m_sc)
            del net, saved

        clean_mcc = float(np.mean([m["MCC"] for m in cond_metrics["baseline_clean"]]))
        e2_out[mid] = {}
        for cond in conditions:
            mcc_m, mcc_s = _safe_mean_std([m["MCC"] for m in cond_metrics[cond]])
            ap_m, _ = _safe_mean_std([m["AUPRC"] for m in cond_metrics[cond]])
            auc_m, _ = _safe_mean_std([m["AUROC"] for m in cond_metrics[cond]])
            entry = {
                "n_seeds": len(cond_metrics[cond]),
                "MCC_mean": mcc_m,
                "MCC_std": mcc_s,
                "AUPRC_mean": ap_m,
                "AUROC_mean": auc_m,
                "delta_MCC_vs_clean": mcc_m - clean_mcc,
            }
            e2_out[mid][cond] = entry
            e2_rows.append(
                {
                    "section": "E2_Slot_Phys_Perturbation",
                    "model_id": mid,
                    "condition": cond,
                    "det_R": 1.0,
                    "max_abs_logit_diff": 0.0,
                    "max_abs_prob_diff": 0.0,
                    "invariant_pass_lt_1e4": True,
                    "MCC": round(mcc_m, 6),
                    "AUPRC": round(ap_m, 6),
                    "AUROC": round(auc_m, 6),
                    "delta_MCC_vs_clean": round(mcc_m - clean_mcc, 6),
                }
            )

    return {"status": "PASS", "models": e2_out}, e2_rows


@torch.no_grad()
def run_e3_potential_counterfactuals(
    store: UnifiedDataStore,
    completed_ckpts_by_model: Dict[str, List[Tuple[int, int, Path]]],
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if "PeptiPhys3D" not in completed_ckpts_by_model or not (store.has_3slot and store.has_3d_esm):
        return {
            "status": "SKIPPED_MISSING_PEPTIPHYS3D",
            "learned_parameters": {},
            "counterfactuals": {},
        }, []

    aaindex_dim = int(store.seq2d["aaindex_norm"].shape[-1]) if store.seq2d is not None else 553
    learned_list: List[Dict[str, Any]] = []
    for fold_i, seed_i, ckpt_path in completed_ckpts_by_model["PeptiPhys3D"]:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        lp = saved.get("learned_physics")
        if lp is None:
            net_tmp = build_model("PeptiPhys3D", aaindex_dim=aaindex_dim)
            net_tmp.load_state_dict(saved["state_dict"])
            lp = extract_learned_physics_parameters(net_tmp)
            del net_tmp
        learned_list.append({"fold": fold_i, "seed": seed_i, **lp})
        del saved

    kappa_m, kappa_s = _safe_mean_std([x["kappa_inv_A"] for x in learned_list])
    debye_m, debye_s = _safe_mean_std([x["debye_screening_length_A"] for x in learned_list])
    channel_weight_summary: Dict[str, Any] = {}
    for ch_key in ("elec_col0", "disulfide_col1", "orient_cols2_5", "hydro_col6", "rbf_cols7_22"):
        vals = [float(np.mean(x["attention_bias_first_layer_weight_norms"][ch_key])) for x in learned_list]
        cm, cs = _safe_mean_std(vals)
        channel_weight_summary[ch_key] = {"mean": cm, "std": cs}

    mask_configs: Dict[str, Optional[Dict[str, bool]]] = {
        "all_4_on": None,
        "no_elec": {"use_elec_potential": False},
        "no_disulfide": {"use_disulfide_potential": False},
        "no_orient": {"use_orient_potential": False},
        "no_hydro": {"use_hydro_potential": False},
        "no_all_4_potentials": {flag: False for flag in POTENTIAL_FLAGS},
    }

    f1_ckpts = [(f, s, p) for f, s, p in completed_ckpts_by_model["PeptiPhys3D"] if f == 1]
    if not f1_ckpts:
        f1_ckpts = [completed_ckpts_by_model["PeptiPhys3D"][0]]

    _, _, test_loader = build_fold_dataloaders(
        store=store, fold=f1_ckpts[0][0], seed=f1_ckpts[0][1], batch_size=batch_size, include_3slot=True, include_3d_esm=True
    )

    cf_scores: Dict[str, List[Dict[str, float]]] = {k: [] for k in mask_configs}
    for _, _, ckpt_path in f1_ckpts:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net = build_model("PeptiPhys3D", aaindex_dim=aaindex_dim).to(device)
        net.load_state_dict(saved["state_dict"])
        net.eval()

        for cname, ch_mask in mask_configs.items():
            ys, ps, zs = [], [], []
            for batch in test_loader:
                xb = move_batch_to_device(batch, device)
                out = net(**xb, potential_channel_mask=ch_mask)
                ys.extend([int(round(float(v))) for v in batch["label"].tolist()])
                zs.extend(out["logits"].detach().float().cpu().tolist())
                ps.extend(out["probs"].detach().float().cpu().tolist())
            cf_scores[cname].append(compute_binary_metrics(ys, ps, zs, threshold=0.5))
        del net, saved

    base_mcc = float(np.mean([m["MCC"] for m in cf_scores["all_4_on"]]))
    cf_out: Dict[str, Any] = {}
    e3_rows: List[Dict[str, Any]] = []
    for cname in mask_configs:
        mcc_m, mcc_s = _safe_mean_std([m["MCC"] for m in cf_scores[cname]])
        ap_m, _ = _safe_mean_std([m["AUPRC"] for m in cf_scores[cname]])
        auc_m, _ = _safe_mean_std([m["AUROC"] for m in cf_scores[cname]])
        cf_out[cname] = {
            "n_seeds": len(cf_scores[cname]),
            "MCC_mean": mcc_m,
            "MCC_std": mcc_s,
            "AUPRC_mean": ap_m,
            "AUROC_mean": auc_m,
            "delta_MCC_vs_all_4_on": mcc_m - base_mcc,
        }
        e3_rows.append(
            {
                "section": "E3_Explicit_Potential_Counterfactual",
                "model_id": "PeptiPhys3D",
                "condition": cname,
                "det_R": 1.0,
                "max_abs_logit_diff": 0.0,
                "max_abs_prob_diff": 0.0,
                "invariant_pass_lt_1e4": True,
                "MCC": round(mcc_m, 6),
                "AUPRC": round(ap_m, 6),
                "AUROC": round(auc_m, 6),
                "delta_MCC_vs_clean": round(mcc_m - base_mcc, 6),
            }
        )

    return (
        {
            "status": "PASS",
            "learned_parameters": {
                "n_checkpoints": len(learned_list),
                "kappa_inv_A_mean": kappa_m,
                "kappa_inv_A_std": kappa_s,
                "debye_screening_length_A_mean": debye_m,
                "debye_screening_length_A_std": debye_s,
                "channel_weight_norms": channel_weight_summary,
                "per_checkpoint": learned_list,
            },
            "counterfactuals": cf_out,
        },
        e3_rows,
    )


def run_e4_cysteine_stratification(
    all_scope_runs: Dict[str, Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    strata_defs = [
        ("Cys_eq_0", lambda c: c == 0),
        ("Cys_eq_1", lambda c: c == 1),
        ("Cys_ge_2", lambda c: c >= 2),
    ]
    e4_dict: Dict[str, Any] = {}
    e4_rows: List[Dict[str, Any]] = []

    for mid in ALL_MODEL_IDS:
        if mid not in all_scope_runs:
            continue
        e4_dict[mid] = {}
        for sc_name in ("outer_test_full", "cv_val"):
            run_records = all_scope_runs[mid].get(sc_name, {})
            if not run_records:
                continue
            seeds = sorted({s for _, s in run_records.keys()})
            e4_dict[mid][sc_name] = {}

            for st_name, pred_fn in strata_defs:
                seed_metrics: List[Dict[str, Any]] = []
                for s in seeds:
                    s_keys = sorted(k for k in run_records.keys() if k[1] == s)
                    ys, ps, zs = [], [], []
                    for k in s_keys:
                        rec = run_records[k]
                        logits = rec["logits"]
                        for idx, c_cnt in enumerate(rec["cys_counts"]):
                            if pred_fn(int(c_cnt)):
                                ys.append(int(rec["labels"][idx]))
                                ps.append(float(rec["probs"][idx]))
                                if logits is not None:
                                    zs.append(float(logits[idx]))
                    if ys:
                        seed_metrics.append(
                            compute_binary_metrics(ys, ps, zs if len(zs) == len(ys) else None, threshold=0.5)
                        )
                if not seed_metrics:
                    continue
                mcc_m, mcc_s = _safe_mean_std([m["MCC"] for m in seed_metrics])
                ap_m, ap_s = _safe_mean_std([m["AUPRC"] for m in seed_metrics])
                auc_m, auc_s = _safe_mean_std([m["AUROC"] for m in seed_metrics])
                f1_m, _ = _safe_mean_std([m["F1"] for m in seed_metrics])
                n_stratum = int(seed_metrics[0]["n"])
                pos_stratum = int(seed_metrics[0]["positives"])
                st_entry = {
                    "n_per_seed": n_stratum,
                    "positives_per_seed": pos_stratum,
                    "n_seeds": len(seed_metrics),
                    "MCC_mean": mcc_m,
                    "MCC_std": mcc_s,
                    "AUPRC_mean": ap_m,
                    "AUPRC_std": ap_s,
                    "AUROC_mean": auc_m,
                    "AUROC_std": auc_s,
                    "F1_mean": f1_m,
                }
                e4_dict[mid][sc_name][st_name] = st_entry
                e4_rows.append(
                    {
                        "model_id": mid,
                        "suite": MODEL_SPECS[mid]["suite"],
                        "scope": sc_name,
                        "cys_stratum": st_name,
                        "n_per_seed": n_stratum,
                        "positives_per_seed": pos_stratum,
                        "MCC_mean": round(mcc_m, 6),
                        "MCC_std": round(mcc_s, 6),
                        "AUPRC_mean": round(ap_m, 6),
                        "AUROC_mean": round(auc_m, 6),
                        "F1_mean": round(f1_m, 6),
                    }
                )
    return e4_dict, e4_rows


def package_results_bundle(pkg_root: Path) -> Dict[str, Any]:
    results_dir = pkg_root / "results"
    ckpt_dir = pkg_root / "checkpoints"
    best_pth = ckpt_dir / "best.pth"
    if not best_pth.is_file() or best_pth.stat().st_size == 0:
        raise FileNotFoundError(
            f"Cannot package results bundle: missing or empty {best_pth}. Run training first."
        )

    files_to_pack: List[Path] = []
    if results_dir.is_dir():
        for p in sorted(results_dir.rglob("*")):
            if p.is_file() and not p.name.startswith(".") and ".tmp." not in p.name:
                files_to_pack.append(p)

    for ck in (
        ckpt_dir / "best.pth",
        ckpt_dir / "best.meta.json",
        ckpt_dir / "best_peptitox_3850.pth",
    ):
        if ck.is_file():
            files_to_pack.append(ck)

    pm_dir = ckpt_dir / "best_per_model"
    if pm_dir.is_dir():
        for p in sorted(pm_dir.glob("*")):
            if p.is_file() and not p.name.startswith(".") and ".tmp." not in p.name:
                files_to_pack.append(p)

    exp_tar = pkg_root / "experiment_results_bundle.tar.gz"
    base_tar = pkg_root / "baselines_sota_results_bundle.tar.gz"
    tmp_tar = pkg_root / f"experiment_results_bundle.tar.gz.tmp.{os.getpid()}"

    with tarfile.open(tmp_tar, "w:gz") as tf:
        for p in files_to_pack:
            tf.add(p, arcname=relpath_str(p, pkg_root))
    os.replace(tmp_tar, exp_tar)
    atomic_copy_file(exp_tar, base_tar)

    digest = sha256_file(exp_tar)
    size_bytes = exp_tar.stat().st_size
    (pkg_root / "experiment_results_bundle.tar.gz.sha256").write_text(
        f"{digest}  experiment_results_bundle.tar.gz\n", encoding="utf-8"
    )
    (pkg_root / "baselines_sota_results_bundle.tar.gz.sha256").write_text(
        f"{digest}  baselines_sota_results_bundle.tar.gz\n", encoding="utf-8"
    )
    return {
        "primary_bundle": "experiment_results_bundle.tar.gz",
        "compat_bundle": "baselines_sota_results_bundle.tar.gz",
        "sha256": digest,
        "size_bytes": int(size_bytes),
        "archived_files_count": len(files_to_pack),
        "includes_best_pth": True,
    }


def _build_model_table_rows(
    model_ids: Sequence[str],
    models_summary: Dict[str, Dict[str, Any]],
    paired_vs_ref: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for mid in model_ids:
        if mid not in models_summary:
            continue
        ms = models_summary[mid]
        row: Dict[str, Any] = {
            "model_id": mid,
            "display_name": ms["display_name"],
            "suite": ms["suite"],
            "paradigm": ms["paradigm"],
            "is_neural": ms["is_neural"],
            "trainable_parameters": ms["trainable_parameters"],
            "completed_runs": ms["completed_runs"],
            "expected_runs": ms["expected_runs"],
        }
        for sc in ("outer_test_full", "outer_test_sensitivity", "cv_val"):
            sc_obj = ms["scopes"].get(sc, {})
            if not sc_obj or sc_obj.get("completed_runs", 0) == 0:
                continue
            for m in PRIMARY_METRICS:
                row[f"{sc}_{m}_mean"] = round(float(sc_obj["run_level"][m]["mean"]), 6)
                row[f"{sc}_{m}_std"] = round(float(sc_obj["run_level"][m]["std"]), 6)
                row[f"{sc}_{m}_fold_mean"] = round(float(sc_obj["fold_level"][m]["mean"]), 6)
                row[f"{sc}_{m}_fold_std"] = round(float(sc_obj["fold_level"][m]["std"]), 6)
                row[f"{sc}_{m}_oof_mean"] = round(float(sc_obj["oof_pooled"][m]["mean"]), 6)

        if mid == "PeptiPhys3D":
            row["delta_MCC_vs_PeptiPhys3D_outer_full"] = 0.0
            row["p_ttest_MCC_outer_full"] = 1.0
            row["p_holm_MCC_outer_full"] = 1.0
            row["p_wilcoxon_MCC_outer_full"] = 1.0
        else:
            p_mcc = paired_vs_ref.get(mid, {}).get("outer_test_full", {}).get("MCC", {})
            row["delta_MCC_vs_PeptiPhys3D_outer_full"] = round(float(p_mcc.get("delta_mean", 0.0)), 6)
            row["p_ttest_MCC_outer_full"] = round(float(p_mcc.get("p_ttest", 1.0)), 8)
            row["p_holm_MCC_outer_full"] = round(float(p_mcc.get("p_ttest_holm", 1.0)), 8)
            row["p_wilcoxon_MCC_outer_full"] = round(float(p_mcc.get("p_wilcoxon", 1.0)), 8)
        rows.append(row)
    return rows


def _compute_all_significance(
    all_scope_runs: Dict[str, Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    vs_ref: Dict[str, Dict[str, Any]] = {}
    key_pairs_out: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    has_ref = "PeptiPhys3D" in all_scope_runs and len(all_scope_runs["PeptiPhys3D"].get("outer_test_full", {})) > 0
    if has_ref:
        ref_runs = all_scope_runs["PeptiPhys3D"]
        for mid in ALL_MODEL_IDS:
            if mid == "PeptiPhys3D" or mid not in all_scope_runs:
                continue
            vs_ref[mid] = {}
            for sc in ("outer_test_full", "outer_test_sensitivity", "cv_val"):
                vs_ref[mid][sc] = compute_paired_model_comparison(
                    ref_scope_runs=ref_runs.get(sc, {}),
                    comp_scope_runs=all_scope_runs[mid].get(sc, {}),
                    is_neural_ref=True,
                    is_neural_comp=bool(MODEL_SPECS[mid]["is_neural"]),
                )

        for fam_name, fam_models in (
            ("ablations", [m for m in SUITE_MODELS["ablations"] if m in vs_ref]),
            ("baselines", [m for m in SUITE_MODELS["baselines"] if m in vs_ref]),
        ):
            for sc in ("outer_test_full", "outer_test_sensitivity", "cv_val"):
                for m_name in PAIRED_TEST_METRICS:
                    valid_ms = [m for m in fam_models if m_name in vs_ref[m].get(sc, {})]
                    if not valid_ms:
                        continue
                    t_adj = _holm_bonferroni([vs_ref[m][sc][m_name]["p_ttest"] for m in valid_ms])
                    w_adj = _holm_bonferroni([vs_ref[m][sc][m_name]["p_wilcoxon"] for m in valid_ms])
                    for idx, m in enumerate(valid_ms):
                        vs_ref[m][sc][m_name]["p_ttest_holm"] = t_adj[idx]
                        vs_ref[m][sc][m_name]["p_wilcoxon_holm"] = w_adj[idx]
                        vs_ref[m][sc][m_name]["holm_family"] = fam_name

        for mid, sc_map in vs_ref.items():
            for sc, m_map in sc_map.items():
                for m_name, st in m_map.items():
                    csv_rows.append(
                        {
                            "comparison_group": f"PeptiPhys3D_vs_{MODEL_SPECS[mid]['suite']}",
                            "scope": sc,
                            "ref_model": "PeptiPhys3D",
                            "comp_model": mid,
                            "comp_display_name": MODEL_SPECS[mid]["display_name"],
                            "metric": m_name,
                            "n_folds": st["n_folds"],
                            "df": st["df"],
                            "ref_fold_mean": round(st["ref_fold_mean"], 6),
                            "comp_fold_mean": round(st["comp_fold_mean"], 6),
                            "delta_mean": round(st["delta_mean"], 6),
                            "delta_std": round(st["delta_std"], 6),
                            "ci95_low": round(st["ci95_low"], 6),
                            "ci95_high": round(st["ci95_high"], 6),
                            "t_stat": round(st["t_stat"], 6),
                            "p_ttest": round(st["p_ttest"], 8),
                            "p_ttest_holm": round(float(st.get("p_ttest_holm", st["p_ttest"])), 8),
                            "w_stat": round(st["w_stat"], 6),
                            "p_wilcoxon": round(st["p_wilcoxon"], 8),
                            "p_wilcoxon_holm": round(float(st.get("p_wilcoxon_holm", st["p_wilcoxon"])), 8),
                            "folds_ref_better": st["folds_ref_better"],
                        }
                    )

    for m_a, m_b, desc in KEY_MECHANISTIC_PAIRS:
        if m_a not in all_scope_runs or m_b not in all_scope_runs:
            continue
        pair_key = f"{m_a}_vs_{m_b}"
        key_pairs_out[pair_key] = {"hypothesis": desc, "scopes": {}}
        for sc in ("outer_test_full", "outer_test_sensitivity", "cv_val"):
            comp_res = compute_paired_model_comparison(
                ref_scope_runs=all_scope_runs[m_a].get(sc, {}),
                comp_scope_runs=all_scope_runs[m_b].get(sc, {}),
                is_neural_ref=bool(MODEL_SPECS[m_a]["is_neural"]),
                is_neural_comp=bool(MODEL_SPECS[m_b]["is_neural"]),
            )
            key_pairs_out[pair_key]["scopes"][sc] = comp_res
            if m_a != "PeptiPhys3D":
                for m_name, st in comp_res.items():
                    csv_rows.append(
                        {
                            "comparison_group": "key_mechanistic_pair",
                            "scope": sc,
                            "ref_model": m_a,
                            "comp_model": m_b,
                            "comp_display_name": MODEL_SPECS[m_b]["display_name"],
                            "metric": m_name,
                            "n_folds": st["n_folds"],
                            "df": st["df"],
                            "ref_fold_mean": round(st["ref_fold_mean"], 6),
                            "comp_fold_mean": round(st["comp_fold_mean"], 6),
                            "delta_mean": round(st["delta_mean"], 6),
                            "delta_std": round(st["delta_std"], 6),
                            "ci95_low": round(st["ci95_low"], 6),
                            "ci95_high": round(st["ci95_high"], 6),
                            "t_stat": round(st["t_stat"], 6),
                            "p_ttest": round(st["p_ttest"], 8),
                            "p_ttest_holm": round(st["p_ttest"], 8),
                            "w_stat": round(st["w_stat"], 6),
                            "p_wilcoxon": round(st["p_wilcoxon"], 8),
                            "p_wilcoxon_holm": round(st["p_wilcoxon"], 8),
                            "folds_ref_better": st["folds_ref_better"],
                        }
                    )

    sig_payload = {
        "status": "COMPLETE_WITH_LIVE_PEPTIPHYS3D" if has_ref else "PARTIAL_NO_LIVE_PEPTIPHYS3D_YET",
        "unit_of_replication": "5 outer folds (fold-first paired seed means, df = K - 1)",
        "paired_vs_live_PeptiPhys3D": vs_ref,
        "key_mechanistic_pairs": key_pairs_out,
    }
    return sig_payload, csv_rows


def run_evaluation_and_aggregation(
    mode: str = "full",
    data_dir: Optional[Path] = None,
    models_filter: Optional[List[str]] = None,
    folds_filter: Optional[List[int]] = None,
    seeds_filter: Optional[List[int]] = None,
    batch_size: int = 16,
    device_str: str = "auto",
    recompute_predictions: bool = False,
    run_mechanistic: bool = True,
    verify: bool = True,
    package: bool = False,
) -> Dict[str, Any]:
    pkg_root = SCRIPT_DIR
    if data_dir is None:
        data_dir = pkg_root / ("data_dry_run" if mode == "dry-run" else "data")
    elif not data_dir.is_absolute():
        data_dir = (pkg_root / data_dir).resolve()

    device = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else torch.device(device_str)
    )
    store = get_data_store(data_dir=data_dir, requires_3slot=False, requires_3d_esm=False)

    ckpt_dir = pkg_root / "checkpoints"
    results_dir = pkg_root / "results"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    target_models = resolve_models_arg(models_filter) if models_filter else list(ALL_MODEL_IDS)
    expected_tasks = build_task_schedule(
        mode=mode,
        models_filter=target_models,
        folds_filter=folds_filter,
        seeds_filter=seeds_filter,
    )
    expected_by_model: Dict[str, List[Tuple[int, int]]] = {}
    for mid, f, s in expected_tasks:
        expected_by_model.setdefault(mid, []).append((f, s))

    scan_models = list(ALL_MODEL_IDS)
    completed_exp_ids: List[str] = []
    pending_exp_ids: List[str] = []
    detailed_run_rows: List[Dict[str, Any]] = []
    models_summary: Dict[str, Dict[str, Any]] = {}
    all_scope_runs: Dict[str, Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]] = {}
    completed_ckpts_by_model: Dict[str, List[Tuple[int, int, Path]]] = {}
    hemo_raw_by_model: Dict[str, Tuple[List[np.ndarray], List[Dict[str, Any]]]] = {}
    per_model_integrity: Dict[str, Dict[str, Any]] = {}

    for mid in scan_models:
        spec = MODEL_SPECS[mid]
        is_neural = bool(spec["is_neural"])
        if mid in expected_by_model:
            model_pairs = expected_by_model[mid]
        else:
            default_folds = [1] if mode == "dry-run" else [1, 2, 3, 4, 5]
            default_seeds = [42] if mode == "dry-run" else list(spec["seeds"])
            model_pairs = [(f, s) for f in default_folds for s in default_seeds]

        scope_runs: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {
            "cv_val": {},
            "outer_test_full": {},
            "outer_test_sensitivity": {},
        }
        hemo_probs_by_run: List[np.ndarray] = []
        hemo_run_metrics: List[Dict[str, Any]] = []
        trainable_params = int(spec.get("expected_trainable_parameters", 0))

        for fold, seed in model_pairs:
            exp_id = f"{mid}_fold{fold}_seed{seed}"
            run_dir = results_dir / "runs" / exp_id
            exp_ckpt_path = ckpt_dir / f"best_{exp_id}.pth"

            ok, done_obj = is_run_completed_and_valid(run_dir, exp_ckpt_path, expected_mode=mode)
            if (not ok or recompute_predictions) and exp_ckpt_path.is_file():
                re_done = _recompute_missing_run_from_checkpoint(
                    store=store,
                    exp_ckpt_path=exp_ckpt_path,
                    run_dir=run_dir,
                    pkg_root=pkg_root,
                    ckpt_dir=ckpt_dir,
                    mode=mode,
                    batch_size=batch_size,
                    device=device,
                )
                if re_done is not None:
                    ok, done_obj = True, re_done

            if not ok or done_obj is None:
                if mid in expected_by_model:
                    pending_exp_ids.append(exp_id)
                continue

            if mid in expected_by_model:
                completed_exp_ids.append(exp_id)
            completed_ckpts_by_model.setdefault(mid, []).append((fold, seed, exp_ckpt_path))
            update_best_checkpoint_hierarchy(
                ckpt_dir=ckpt_dir,
                pkg_root=pkg_root,
                exp_ckpt_path=exp_ckpt_path,
                model_id=mid,
                fold=fold,
                seed=seed,
                val_loss=float(done_obj["best_val_loss"]),
                is_neural=is_neural,
                mode=mode,
            )

            val_meta_json = json.loads((run_dir / "val_metrics.json").read_text(encoding="utf-8"))
            trainable_params = int(val_meta_json.get("trainable_parameters", trainable_params))

            val_b = _load_prediction_csv_bundle(run_dir / "val_predictions.csv", store=store, sensitivity_only=False)
            out_full_b = _load_prediction_csv_bundle(
                run_dir / "outer_test_predictions.csv", store=store, sensitivity_only=False
            )
            out_sens_b = _load_prediction_csv_bundle(
                run_dir / "outer_test_predictions.csv", store=store, sensitivity_only=True
            )

            val_m = compute_binary_metrics(val_b["labels"], val_b["probs"], val_b["logits"], threshold=0.5)
            out_full_m = compute_binary_metrics(
                out_full_b["labels"], out_full_b["probs"], out_full_b["logits"], threshold=0.5
            )
            out_sens_m = compute_binary_metrics(
                out_sens_b["labels"], out_sens_b["probs"], out_sens_b["logits"], threshold=0.5
            )

            scope_runs["cv_val"][(fold, seed)] = {"metrics": val_m, **val_b}
            scope_runs["outer_test_full"][(fold, seed)] = {"metrics": out_full_m, **out_full_b}
            scope_runs["outer_test_sensitivity"][(fold, seed)] = {"metrics": out_sens_m, **out_sens_b}

            for sc_name, sc_m in (
                ("cv_val", val_m),
                ("outer_test_full", out_full_m),
                ("outer_test_sensitivity", out_sens_m),
            ):
                detailed_run_rows.append(
                    {
                        "exp_id": exp_id,
                        "model_id": mid,
                        "suite": spec["suite"],
                        "paradigm": spec["paradigm"],
                        "is_neural": is_neural,
                        "fold": fold,
                        "seed": seed,
                        "scope": sc_name,
                        "n": sc_m["n"],
                        "positives": sc_m["positives"],
                        **{k: round(float(sc_m[k]), 6) for k in PRIMARY_METRICS},
                        "best_epoch": val_meta_json.get("best_epoch", 1),
                        "epochs_completed": val_meta_json.get("epochs_completed", 1),
                        "trainable_parameters": trainable_params,
                        "training_seconds": val_meta_json.get("training_seconds", 0.0),
                        "checkpoint_sha256": done_obj["checkpoint_sha256"],
                    }
                )

            hemo_csv = run_dir / "hemolysis32_predictions.csv"
            if hemo_csv.is_file() and store.hemo_seq2d is not None:
                h_rows = read_csv_dicts(hemo_csv)
                h_probs = np.asarray([float(r["probability"]) for r in h_rows], dtype=np.float64)
                hemo_probs_by_run.append(h_probs)
                hemo_run_metrics.append(compute_hemolysis32_metrics(h_probs, store.hemo_seq2d))

        if mid in expected_by_model:
            per_model_integrity[mid] = {
                "expected_runs": len(model_pairs),
                "completed_runs": len(scope_runs["cv_val"]),
                "status": "COMPLETE"
                if len(scope_runs["cv_val"]) == len(model_pairs)
                else ("PARTIAL" if len(scope_runs["cv_val"]) > 0 else "PENDING"),
            }

        if len(scope_runs["cv_val"]) == 0:
            continue

        all_scope_runs[mid] = scope_runs
        if hemo_probs_by_run:
            hemo_raw_by_model[mid] = (hemo_probs_by_run, hemo_run_metrics)

        models_summary[mid] = {
            "model_id": mid,
            "display_name": spec["display_name"],
            "suite": spec["suite"],
            "paradigm": spec["paradigm"],
            "is_neural": is_neural,
            "requires_server_3slot": bool(spec["requires_server_3slot"]),
            "requires_server_3d_esm": bool(spec["requires_server_3d_esm"]),
            "trainable_parameters": trainable_params,
            "expected_runs": len(model_pairs),
            "completed_runs": len(scope_runs["cv_val"]),
            "scopes": {
                sc: summarize_scope_runs(scope_runs[sc])
                for sc in ("cv_val", "outer_test_full", "outer_test_sensitivity")
            },
        }

    sig_payload, sig_csv_rows = _compute_all_significance(all_scope_runs)
    paired_vs_ref = sig_payload["paired_vs_live_PeptiPhys3D"]

    hemo_summary_dict: Dict[str, Any] = {}
    hemo_csv_rows: List[Dict[str, Any]] = []
    ref_hemo_ens = (
        np.mean(np.stack(hemo_raw_by_model["PeptiPhys3D"][0], axis=0), axis=0)
        if "PeptiPhys3D" in hemo_raw_by_model
        else None
    )
    if store.hemo_seq2d is not None:
        for mid in ALL_MODEL_IDS:
            if mid not in hemo_raw_by_model:
                continue
            probs_list, run_m_list = hemo_raw_by_model[mid]
            ens_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
            ens_m = compute_hemolysis32_metrics(ens_probs, store.hemo_seq2d)
            boot = bootstrap_hemolysis32_cluster(
                ens_probs=ens_probs,
                hemo_seq2d=store.hemo_seq2d,
                ref_ens_probs=ref_hemo_ens,
                n_resamples=2000,
                seed=20261107,
            )
            r150_mean, r150_std = _safe_mean_std([hm["spearman_r_150uM"] for hm in run_m_list])
            rauc_mean, rauc_std = _safe_mean_std([hm["spearman_r_dose_AUC"] for hm in run_m_list])
            b150 = boot["endpoints"]["150uM"]
            h_entry = {
                "model_id": mid,
                "display_name": MODEL_SPECS[mid]["display_name"],
                "suite": MODEL_SPECS[mid]["suite"],
                "paradigm": MODEL_SPECS[mid]["paradigm"],
                "n_runs": len(probs_list),
                "n_peptides": int(len(ens_probs)),
                "run_spearman_150uM_mean": r150_mean,
                "run_spearman_150uM_std": r150_std,
                "run_spearman_dose_AUC_mean": rauc_mean,
                "run_spearman_dose_AUC_std": rauc_std,
                "ensemble_spearman_50uM": ens_m["spearman_r_50uM"],
                "ensemble_spearman_150uM": ens_m["spearman_r_150uM"],
                "ensemble_spearman_150uM_ci95_low": b150["ci95_low"],
                "ensemble_spearman_150uM_ci95_high": b150["ci95_high"],
                "delta_spearman_150uM_PeptiPhys3D_minus_model": float(
                    b150.get("delta_rho_PeptiPhys3D_minus_model", 0.0)
                ),
                "ensemble_spearman_250uM": ens_m["spearman_r_250uM"],
                "ensemble_spearman_dose_AUC": ens_m["spearman_r_dose_AUC"],
                "bootstrap": boot,
            }
            hemo_summary_dict[mid] = h_entry
            hemo_csv_rows.append(
                {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in h_entry.items()
                    if k != "bootstrap"
                }
            )
    return _finalize_reports_and_tables(
        mode=mode,
        store=store,
        pkg_root=pkg_root,
        ckpt_dir=ckpt_dir,
        results_dir=results_dir,
        tables_dir=tables_dir,
        expected_tasks=expected_tasks,
        completed_exp_ids=completed_exp_ids,
        pending_exp_ids=pending_exp_ids,
        per_model_integrity=per_model_integrity,
        models_summary=models_summary,
        all_scope_runs=all_scope_runs,
        completed_ckpts_by_model=completed_ckpts_by_model,
        sig_payload=sig_payload,
        sig_csv_rows=sig_csv_rows,
        paired_vs_ref=paired_vs_ref,
        hemo_summary_dict=hemo_summary_dict,
        hemo_csv_rows=hemo_csv_rows,
        detailed_run_rows=detailed_run_rows,
        device=device,
        batch_size=batch_size,
        run_mechanistic=run_mechanistic,
        verify=verify,
        package=package,
    )


def _finalize_reports_and_tables(
    mode: str,
    store: UnifiedDataStore,
    pkg_root: Path,
    ckpt_dir: Path,
    results_dir: Path,
    tables_dir: Path,
    expected_tasks: List[Tuple[str, int, int]],
    completed_exp_ids: List[str],
    pending_exp_ids: List[str],
    per_model_integrity: Dict[str, Dict[str, Any]],
    models_summary: Dict[str, Dict[str, Any]],
    all_scope_runs: Dict[str, Dict[str, Dict[Tuple[int, int], Dict[str, Any]]]],
    completed_ckpts_by_model: Dict[str, List[Tuple[int, int, Path]]],
    sig_payload: Dict[str, Any],
    sig_csv_rows: List[Dict[str, Any]],
    paired_vs_ref: Dict[str, Dict[str, Any]],
    hemo_summary_dict: Dict[str, Any],
    hemo_csv_rows: List[Dict[str, Any]],
    detailed_run_rows: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int,
    run_mechanistic: bool,
    verify: bool,
    package: bool,
) -> Dict[str, Any]:
    if run_mechanistic and len(completed_ckpts_by_model) > 0:
        e1_res, e1_rows = run_e1_se3_invariance_audit(
            store=store,
            ckpt_dir=ckpt_dir,
            mode=mode,
            completed_ckpts_by_model=completed_ckpts_by_model,
            device=device,
            batch_size=batch_size,
        )
        e2_res, e2_rows = run_e2_perturbations(
            store=store,
            completed_ckpts_by_model=completed_ckpts_by_model,
            device=device,
            batch_size=batch_size,
        )
        e3_res, e3_rows = run_e3_potential_counterfactuals(
            store=store,
            completed_ckpts_by_model=completed_ckpts_by_model,
            device=device,
            batch_size=batch_size,
        )
        e4_res, e4_rows = run_e4_cysteine_stratification(all_scope_runs)
    else:
        e1_res, e1_rows = {"status": "SKIPPED", "models": {}}, []
        e2_res, e2_rows = {"status": "SKIPPED", "models": {}}, []
        e3_res, e3_rows = {"status": "SKIPPED", "learned_parameters": {}, "counterfactuals": {}}, []
        e4_res, e4_rows = {}, []

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mech_payload = {
        "schema_version": "peptiphys3d-1.0",
        "mode": mode,
        "generated_at": now_iso(),
        "E1_se3_invariance": e1_res,
        "E2_slot_and_physicochemical_perturbations": e2_res,
        "E3_four_channel_potential_counterfactuals": e3_res,
        "E4_cysteine_subcohort_stratification": e4_res,
    }
    atomic_write_json(results_dir / "mechanistic_interventions.json", mech_payload)

    t1_ids = ["PeptiPhys3D"] + list(SUITE_MODELS["baselines"])
    t2_ids = ["PeptiPhys3D"] + list(SUITE_MODELS["ablations"]) + ["Residue_GIN"]

    t1_rows = _build_model_table_rows(t1_ids, models_summary, paired_vs_ref)
    t2_rows = _build_model_table_rows(t2_ids, models_summary, paired_vs_ref)
    atomic_write_csv(
        tables_dir / "table1_main_baselines_sota.csv",
        t1_rows,
        fieldnames=list(t1_rows[0].keys()) if t1_rows else ["model_id", "display_name", "completed_runs"],
    )
    atomic_write_csv(
        tables_dir / "table2_ablations_summary.csv",
        t2_rows,
        fieldnames=list(t2_rows[0].keys()) if t2_rows else ["model_id", "display_name", "completed_runs"],
    )
    atomic_write_csv(
        tables_dir / "table3_paired_significance.csv",
        sig_csv_rows,
        fieldnames=list(sig_csv_rows[0].keys())
        if sig_csv_rows
        else [
            "comparison_group", "scope", "ref_model", "comp_model", "comp_display_name", "metric",
            "n_folds", "df", "ref_fold_mean", "comp_fold_mean", "delta_mean",
            "p_ttest", "p_ttest_holm", "p_wilcoxon", "p_wilcoxon_holm",
        ],
    )
    atomic_write_csv(
        tables_dir / "table4_hemolysis32_summary.csv",
        hemo_csv_rows,
        fieldnames=list(hemo_csv_rows[0].keys())
        if hemo_csv_rows
        else ["model_id", "display_name", "suite", "n_runs", "n_peptides", "ensemble_spearman_150uM"],
    )
    atomic_write_csv(
        tables_dir / "table5_cysteine_e4_stratification.csv",
        e4_rows,
        fieldnames=list(e4_rows[0].keys())
        if e4_rows
        else ["model_id", "suite", "scope", "cys_stratum", "n_per_seed", "MCC_mean"],
    )
    mech_csv_rows = e1_rows + e2_rows + e3_rows
    atomic_write_csv(
        tables_dir / "table6_mechanistic_e1_e3.csv",
        mech_csv_rows,
        fieldnames=list(mech_csv_rows[0].keys())
        if mech_csv_rows
        else [
            "section", "model_id", "condition", "det_R", "max_abs_logit_diff",
            "max_abs_prob_diff", "invariant_pass_lt_1e4", "MCC", "AUPRC", "AUROC", "delta_MCC_vs_clean",
        ],
    )
    atomic_write_csv(
        tables_dir / "table_all_runs_detailed.csv",
        detailed_run_rows,
        fieldnames=list(detailed_run_rows[0].keys())
        if detailed_run_rows
        else ["exp_id", "model_id", "suite", "fold", "seed", "scope", *PRIMARY_METRICS],
    )

    ablation_payload = {
        "schema_version": "peptiphys3d-1.0",
        "mode": mode,
        "generated_at": now_iso(),
        "models": {m: models_summary[m] for m in t2_ids if m in models_summary},
        "key_mechanistic_pairs": sig_payload["key_mechanistic_pairs"],
    }
    atomic_write_json(results_dir / "ablation_results.json", ablation_payload)
    atomic_write_json(results_dir / "significance_tests.json", {"mode": mode, "generated_at": now_iso(), **sig_payload})
    atomic_write_json(
        results_dir / "hemolysis32_summary.json",
        {"mode": mode, "generated_at": now_iso(), "models": hemo_summary_dict},
    )

    metrics_summary = {
        "schema_version": "peptiphys3d-1.0",
        "mode": mode,
        "generated_at": now_iso(),
        "statistical_policy": "live fold-first paired seed means across outer folds (df=4 in full mode); two-sided paired t-test, Wilcoxon signed-rank, and Holm-Bonferroni",
        "expected_runs": len(expected_tasks),
        "completed_runs": len(completed_exp_ids),
        "models": models_summary,
        "paired_comparisons_vs_live_PeptiPhys3D": paired_vs_ref,
        "key_mechanistic_pairs": sig_payload["key_mechanistic_pairs"],
        "hemolysis_32": hemo_summary_dict,
    }
    metrics_json_path = results_dir / "metrics_summary.json"
    atomic_write_json(metrics_json_path, metrics_summary)

    nan_inf_count = 0
    for jf in (
        "metrics_summary.json",
        "ablation_results.json",
        "significance_tests.json",
        "mechanistic_interventions.json",
        "hemolysis32_summary.json",
    ):
        txt = (results_dir / jf).read_text(encoding="utf-8")
        nan_inf_count += txt.count("NaN") + txt.count("Infinity")

    best_pth = ckpt_dir / "best.pth"
    best_exists = best_pth.is_file() and best_pth.stat().st_size > 0
    best_sha = sha256_file(best_pth) if best_exists else None

    status_str = (
        "COMPLETE"
        if (len(pending_exp_ids) == 0 and nan_inf_count == 0 and best_exists and len(completed_exp_ids) > 0)
        else ("PARTIAL" if len(completed_exp_ids) > 0 else "EMPTY")
    )
    if nan_inf_count > 0:
        status_str = "FAILED_NAN_INF"

    integrity_report: Dict[str, Any] = {
        "schema_version": "peptiphys3d-1.0",
        "mode": mode,
        "status": status_str,
        "expected_runs": len(expected_tasks),
        "completed_runs": len(completed_exp_ids),
        "pending_runs_count": len(pending_exp_ids),
        "pending_runs": pending_exp_ids,
        "per_model_status": per_model_integrity,
        "nan_inf_count": int(nan_inf_count),
        "best_pth_exists": bool(best_exists),
        "best_pth_sha256": best_sha,
        "server_3slot_hydrated": bool(store.has_3slot),
        "server_3d_esm_hydrated": bool(store.has_3d_esm),
        "hemolysis32_hydrated": bool(store.has_hemo_3slot and store.has_hemo_3d_esm),
        "tables_generated": [
            "results/tables/table1_main_baselines_sota.csv",
            "results/tables/table2_ablations_summary.csv",
            "results/tables/table3_paired_significance.csv",
            "results/tables/table4_hemolysis32_summary.csv",
            "results/tables/table5_cysteine_e4_stratification.csv",
            "results/tables/table6_mechanistic_e1_e3.csv",
            "results/tables/table_all_runs_detailed.csv",
        ],
        "timestamp": now_iso(),
    }
    atomic_write_json(results_dir / "integrity_report.json", integrity_report)

    if verify:
        if nan_inf_count > 0:
            raise ValueError(f"Integrity verification failed: {nan_inf_count} NaN/Inf values detected!")
        if not best_exists and len(completed_exp_ids) > 0:
            raise FileNotFoundError("Integrity verification failed: checkpoints/best.pth is missing!")

    if package:
        bundle_info = package_results_bundle(pkg_root)
        integrity_report["bundle"] = bundle_info
        atomic_write_json(results_dir / "integrity_report.json", integrity_report)

    return integrity_report


def _parse_models_cli(suite: str, models_raw: str) -> List[str]:
    if models_raw and models_raw.strip():
        return resolve_models_arg(models_raw)
    return list(SUITE_MODELS.get(suite.lower(), ALL_MODEL_IDS))


def _parse_int_list(raw: str) -> Optional[List[int]]:
    items = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return items if items else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate, Run E1-E4 & Package Unified 20-Model Suite Results")
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full")
    parser.add_argument("--suite", choices=["all", "core", "ablations", "baselines"], default="all")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--folds", type=str, default="")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--recompute-predictions", action="store_true")
    parser.add_argument("--skip-mechanistic", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mode = "dry-run" if args.dry_run else args.mode
    data_dir = Path(args.data_dir) if args.data_dir else None
    report = run_evaluation_and_aggregation(
        mode=mode,
        data_dir=data_dir,
        models_filter=_parse_models_cli(args.suite, args.models),
        folds_filter=_parse_int_list(args.folds),
        seeds_filter=_parse_int_list(args.seeds),
        batch_size=args.batch_size,
        device_str=args.device,
        recompute_predictions=args.recompute_predictions,
        run_mechanistic=not args.skip_mechanistic,
        verify=args.verify,
        package=args.package,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
