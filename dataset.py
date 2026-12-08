#!/usr/bin/env python3
"""PyTorch datasets, batch sampling, and dynamic collation utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

_ESM_EMB_CACHE: Dict[str, np.ndarray] = {}
_DATASTORE_CACHE: Dict[str, "UnifiedDataStore"] = {}

RBF_CENTERS_NP = np.linspace(0.0, 20.0, 16, dtype=np.float32)
RBF_WIDTH_FLOAT = float(20.0 / 15.0)

SLOT3_KEYS_AND_SHAPES: Dict[str, Tuple[int, ...]] = {
    "group_coords": (3, 3),
    "group_orient": (3, 2, 3),
    "group_scalars": (3, 16),
    "group_orient_valid": (3, 2),
    "group_charge": (3,),
    "group_hydro": (3,),
    "group_sasa": (3,),
    "group_plddt": (3,),
    "group_cys_mask": (3,),
    "group_valid_mask": (3,),
    "group_confidence_known": (3,),
}


def compute_rbf_16_np(dist: np.ndarray) -> np.ndarray:
    diff = (dist[..., None].astype(np.float32) - RBF_CENTERS_NP) / RBF_WIDTH_FLOAT
    return np.exp(-(diff * diff)).astype(np.float32)


def compute_rbf_16_torch(dist: torch.Tensor) -> torch.Tensor:
    centers = torch.linspace(0.0, 20.0, 16, device=dist.device, dtype=dist.dtype)
    diff = (dist.unsqueeze(-1) - centers) / RBF_WIDTH_FLOAT
    return torch.exp(-(diff * diff))


def _unit_vec_np(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(norm > eps, v / np.maximum(norm, eps), 0.0).astype(np.float32)


def _unit_vec_torch(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    return torch.where(norm > eps, v / torch.clamp(norm, min=eps), torch.zeros_like(v))


def precompute_peptide_3d_geometry_np(
    n_xyz: np.ndarray,
    ca_xyz: np.ndarray,
    c_xyz: np.ndarray,
    cb_xyz: np.ndarray,
    centroid_xyz: np.ndarray,
) -> Dict[str, np.ndarray]:
    L = int(ca_xyz.shape[0])
    idx = np.arange(L, dtype=np.int32)

    diff_ca = ca_xyz[None, :, :] - ca_xyz[:, None, :]
    dist_ca = np.linalg.norm(diff_ca, axis=-1).astype(np.float32)
    ca_rbf = compute_rbf_16_np(dist_ca)

    seq_adj = np.abs(idx[:, None] - idx[None, :]) == 1
    ca_edge_mask = (dist_ca <= 10.0) | seq_adj
    np.fill_diagonal(ca_edge_mask, False)

    diff_cent = centroid_xyz[None, :, :] - centroid_xyz[:, None, :]
    dist_cent = np.linalg.norm(diff_cent, axis=-1).astype(np.float32)
    toxgin_adj = (dist_cent < 8.0).astype(np.float32)

    fwd = np.zeros((L, 3), dtype=np.float32)
    bwd = np.zeros((L, 3), dtype=np.float32)
    if L > 1:
        fwd[:-1] = _unit_vec_np(ca_xyz[1:] - ca_xyz[:-1])
        bwd[1:] = _unit_vec_np(ca_xyz[:-1] - ca_xyz[1:])
    sc_vec = _unit_vec_np(cb_xyz - ca_xyz)
    n_vec = n_xyz - ca_xyz
    c_vec = c_xyz - ca_xyz
    normal_vec = _unit_vec_np(np.cross(n_vec, c_vec))
    gvp_node_vecs = np.stack([fwd, bwd, sc_vec, normal_vec], axis=1).astype(np.float32)

    edge_unit = _unit_vec_np(diff_ca)
    edge_unit = np.where(ca_edge_mask[:, :, None], edge_unit, 0.0).astype(np.float32)
    gvp_edge_unit = edge_unit[:, :, None, :]

    return {
        "ca_rbf": ca_rbf,
        "ca_edge_mask": ca_edge_mask,
        "toxgin_adj": toxgin_adj,
        "gvp_node_vecs": gvp_node_vecs,
        "gvp_edge_unit": gvp_edge_unit,
    }


def compute_batch_3d_geometry_torch(
    ca_coords: torch.Tensor,
    residue_mask: torch.Tensor,
    n_coords: Optional[torch.Tensor] = None,
    c_coords: Optional[torch.Tensor] = None,
    cb_coords: Optional[torch.Tensor] = None,
    res_centroids: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    B, L, _ = ca_coords.shape
    device = ca_coords.device
    dtype = ca_coords.dtype
    mask_b = residue_mask.bool()
    pair_valid = mask_b.unsqueeze(2) & mask_b.unsqueeze(1)
    diag = torch.eye(L, device=device, dtype=torch.bool).unsqueeze(0)

    diff_ca = ca_coords.unsqueeze(1) - ca_coords.unsqueeze(2)
    dist_ca = torch.linalg.norm(diff_ca, dim=-1)
    ca_rbf = compute_rbf_16_torch(dist_ca) * pair_valid.unsqueeze(-1).to(dtype)

    idx = torch.arange(L, device=device)
    seq_adj = (idx.unsqueeze(1) - idx.unsqueeze(0)).abs().eq(1).unsqueeze(0)
    ca_edge_mask = ((dist_ca <= 10.0) | seq_adj) & pair_valid & (~diag)

    out: Dict[str, torch.Tensor] = {
        "ca_rbf": ca_rbf,
        "ca_edge_mask": ca_edge_mask,
    }

    if res_centroids is not None:
        diff_cent = res_centroids.unsqueeze(1) - res_centroids.unsqueeze(2)
        dist_cent = torch.linalg.norm(diff_cent, dim=-1)
        out["toxgin_adj"] = ((dist_cent < 8.0) & pair_valid).to(dtype)

    if n_coords is not None and c_coords is not None and cb_coords is not None:
        lengths = mask_b.long().sum(dim=1)
        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

        fwd = torch.zeros((B, L, 3), device=device, dtype=dtype)
        bwd = torch.zeros((B, L, 3), device=device, dtype=dtype)
        if L > 1:
            fwd_raw = _unit_vec_torch(ca_coords[:, 1:, :] - ca_coords[:, :-1, :])
            valid_fwd = pos[:, :-1] < (lengths.unsqueeze(1) - 1)
            fwd[:, :-1, :] = fwd_raw * valid_fwd.unsqueeze(-1).to(dtype)

            bwd_raw = _unit_vec_torch(ca_coords[:, :-1, :] - ca_coords[:, 1:, :])
            valid_bwd = (pos[:, 1:] >= 1) & (pos[:, 1:] < lengths.unsqueeze(1))
            bwd[:, 1:, :] = bwd_raw * valid_bwd.unsqueeze(-1).to(dtype)

        sc_vec = _unit_vec_torch(cb_coords - ca_coords) * mask_b.unsqueeze(-1).to(dtype)
        normal_vec = _unit_vec_torch(
            torch.linalg.cross(n_coords - ca_coords, c_coords - ca_coords, dim=-1)
        ) * mask_b.unsqueeze(-1).to(dtype)

        gvp_node_vecs = torch.stack([fwd, bwd, sc_vec, normal_vec], dim=2)
        edge_unit = _unit_vec_torch(diff_ca) * ca_edge_mask.unsqueeze(-1).to(dtype)
        out["gvp_node_vecs"] = gvp_node_vecs
        out["gvp_edge_unit"] = edge_unit.unsqueeze(3)

    return out


def _resolve_esm_path(raw_path: str, data_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    cand = (data_dir.parent / raw_path).resolve()
    if cand.is_file():
        return cand
    cand2 = (data_dir / raw_path).resolve()
    if cand2.is_file():
        return cand2
    raise FileNotFoundError(f"Cannot locate per-residue ESM-2 embedding file: {raw_path}")


def _load_esm_embedding_cached(raw_path: str, expected_len: int, data_dir: Path) -> np.ndarray:
    arr = _ESM_EMB_CACHE.get(raw_path)
    if arr is None:
        resolved = _resolve_esm_path(raw_path, data_dir)
        key = str(resolved)
        arr = _ESM_EMB_CACHE.get(key)
        if arr is None:
            with np.load(resolved, allow_pickle=False) as z:
                k = "embedding" if "embedding" in z.files else z.files[0]
                arr = np.asarray(z[k], dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 1280:
                raise ValueError(f"Invalid ESM-2 shape {arr.shape} in {resolved}; expected (L, 1280)")
            arr.setflags(write=False)
            _ESM_EMB_CACHE[key] = arr
        _ESM_EMB_CACHE[raw_path] = arr
    if arr.shape[0] != expected_len:
        raise ValueError(f"ESM-2 length mismatch for {raw_path}: {arr.shape[0]} vs {expected_len}")
    return arr


class UnifiedDataStore:

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"

        manifest_path = self.processed_dir / "dataset_manifest.json"
        splits_path = self.processed_dir / "splits_3850.json"
        pt_path = self.processed_dir / "peptitox_3850.pt"
        seq2d_path = self.processed_dir / "baselines_seq_2d_3850.npz"

        for req in (manifest_path, splits_path, seq2d_path):
            if not req.is_file():
                raise FileNotFoundError(
                    f"Missing required processed file: {req}. "
                    f"Run `python prepare_data.py --mode full` (or `--mode dry-run --data-dir ./data_dry_run`)."
                )

        self.manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.splits: Dict[str, Any] = json.loads(splits_path.read_text(encoding="utf-8"))
        self.pt_payload: Dict[str, Any] = (
            torch.load(pt_path, map_location="cpu", weights_only=False) if pt_path.is_file() else {}
        )

        with np.load(seq2d_path, allow_pickle=False) as z:
            self.seq2d: Dict[str, np.ndarray] = {k: z[k] for k in z.files}

        self.num_peptides = int(len(self.seq2d["peptide_ids"]))
        self.peptide_ids: List[str] = [str(x) for x in self.seq2d["peptide_ids"].tolist()]
        self.sequences: List[str] = [str(x) for x in self.seq2d["sequences"].tolist()]
        self.group_ids: List[str] = [str(x) for x in self.seq2d["group_ids"].tolist()]
        self.labels: np.ndarray = self.seq2d["labels"].astype(np.int64)
        self.lengths: np.ndarray = self.seq2d["lengths"].astype(np.int64)
        self.cys_counts: np.ndarray = (
            self.seq2d["cys_counts"].astype(np.int64)
            if "cys_counts" in self.seq2d
            else np.asarray([seq.count("C") for seq in self.sequences], dtype=np.int64)
        )
        self.pid_to_index: Dict[str, int] = {pid: idx for idx, pid in enumerate(self.peptide_ids)}

        hemo_seq2d_path = self.processed_dir / "hemolysis32_seq_2d.npz"
        self.hemo_seq2d: Optional[Dict[str, np.ndarray]] = None
        self.hemo_records: List[Dict[str, Any]] = list(self.pt_payload.get("hemolysis32_records", []))
        if hemo_seq2d_path.is_file():
            with np.load(hemo_seq2d_path, allow_pickle=False) as z:
                self.hemo_seq2d = {k: z[k] for k in z.files}

        self.has_3slot = False
        self.slot3: Optional[Dict[str, np.ndarray]] = None
        self.has_hemo_3slot = False
        self.hemo_slot3: Optional[Dict[str, np.ndarray]] = None

        self.has_3d_esm = False
        self.struct3d: Optional[Dict[str, np.ndarray]] = None
        self.esm_mean: Optional[np.ndarray] = None
        self.esm_embs: Optional[List[np.ndarray]] = None
        self.geom_cache: Optional[List[Dict[str, np.ndarray]]] = None

        self.has_hemo_3d_esm = False
        self.hemo_struct3d: Optional[Dict[str, np.ndarray]] = None
        self.hemo_esm_mean: Optional[np.ndarray] = None
        self.hemo_esm_embs: Optional[List[np.ndarray]] = None
        self.hemo_geom_cache: Optional[List[Dict[str, np.ndarray]]] = None

        if bool(self.manifest.get("server_3slot_hydrated", False)):
            self._load_3slot_hydrated()
        if bool(self.manifest.get("server_3d_esm_hydrated", False)):
            self._load_3d_esm_hydrated()

    def _load_3slot_hydrated(self) -> None:
        if self.has_3slot:
            return
        slot3_path = self.processed_dir / "server_3slot_hydrated_3850.npz"
        if not slot3_path.is_file():
            return
        with np.load(slot3_path, allow_pickle=False) as z:
            slot3 = {k: z[k] for k in z.files}
        if list(map(str, slot3["peptide_ids"].tolist())) != self.peptide_ids:
            raise ValueError("Peptide ID alignment mismatch in server_3slot_hydrated_3850.npz")
        self.slot3 = slot3
        self.has_3slot = True

        hemo_slot3_path = self.processed_dir / "hemolysis32_3slot_hydrated.npz"
        if self.hemo_seq2d is not None and hemo_slot3_path.is_file():
            with np.load(hemo_slot3_path, allow_pickle=False) as z:
                self.hemo_slot3 = {k: z[k] for k in z.files}
            self.has_hemo_3slot = True

    def _load_3d_esm_hydrated(self) -> None:
        if self.has_3d_esm:
            return
        s3d_path = self.processed_dir / "server_3d_hydrated_3850.npz"
        esm_mean_path = self.processed_dir / "server_esm_mean_3850.npy"
        if not (s3d_path.is_file() and esm_mean_path.is_file()):
            return

        with np.load(s3d_path, allow_pickle=False) as z:
            s3d = {k: z[k] for k in z.files}
        if list(map(str, s3d["peptide_ids"].tolist())) != self.peptide_ids:
            raise ValueError("Peptide ID alignment mismatch in server_3d_hydrated_3850.npz")

        esm_mean = np.load(esm_mean_path, allow_pickle=False).astype(np.float32)
        esm_paths = [str(x) for x in s3d["esm_paths"].tolist()]

        esm_embs: List[np.ndarray] = []
        geom_list: List[Dict[str, np.ndarray]] = []
        for idx in range(self.num_peptides):
            L_i = int(self.lengths[idx])
            emb = _load_esm_embedding_cached(esm_paths[idx], L_i, self.data_dir)
            esm_embs.append(emb)
            geom_list.append(
                precompute_peptide_3d_geometry_np(
                    n_xyz=s3d["n_coords"][idx, :L_i],
                    ca_xyz=s3d["ca_coords"][idx, :L_i],
                    c_xyz=s3d["c_coords"][idx, :L_i],
                    cb_xyz=s3d["cb_coords"][idx, :L_i],
                    centroid_xyz=s3d["res_centroids"][idx, :L_i],
                )
            )

        self.struct3d = s3d
        self.esm_mean = esm_mean
        self.esm_embs = esm_embs
        self.geom_cache = geom_list
        self.has_3d_esm = True

        hemo_3d_path = self.processed_dir / "hemolysis32_3d_hydrated.npz"
        hemo_esm_path = self.processed_dir / "hemolysis32_esm_mean.npy"
        if self.hemo_seq2d is not None and hemo_3d_path.is_file() and hemo_esm_path.is_file():
            with np.load(hemo_3d_path, allow_pickle=False) as z:
                hs3d = {k: z[k] for k in z.files}
            h_esm_mean = np.load(hemo_esm_path, allow_pickle=False).astype(np.float32)
            h_paths = [str(x) for x in hs3d["esm_paths"].tolist()]
            h_lens = self.hemo_seq2d["lengths"].astype(np.int64)
            h_embs: List[np.ndarray] = []
            h_geoms: List[Dict[str, np.ndarray]] = []
            for idx in range(len(h_lens)):
                L_i = int(h_lens[idx])
                h_embs.append(_load_esm_embedding_cached(h_paths[idx], L_i, self.data_dir))
                h_geoms.append(
                    precompute_peptide_3d_geometry_np(
                        n_xyz=hs3d["n_coords"][idx, :L_i],
                        ca_xyz=hs3d["ca_coords"][idx, :L_i],
                        c_xyz=hs3d["c_coords"][idx, :L_i],
                        cb_xyz=hs3d["cb_coords"][idx, :L_i],
                        centroid_xyz=hs3d["res_centroids"][idx, :L_i],
                    )
                )
            self.hemo_struct3d = hs3d
            self.hemo_esm_mean = h_esm_mean
            self.hemo_esm_embs = h_embs
            self.hemo_geom_cache = h_geoms
            self.has_hemo_3d_esm = True

    def ensure_hydrated(
        self,
        requires_3slot: bool = False,
        requires_3d_esm: bool = False,
    ) -> None:
        if requires_3slot and not self.has_3slot:
            self._load_3slot_hydrated()
            if not self.has_3slot:
                raise RuntimeError(
                    f"Server 3-slot pharmacophore features are not hydrated in {self.processed_dir}. "
                    f"On the GPU server, run `python prepare_data.py --mode full` first; "
                    f"for local smoke tests, run `python prepare_data.py --mode dry-run --data-dir ./data_dry_run`."
                )
        if requires_3d_esm and not self.has_3d_esm:
            self._load_3d_esm_hydrated()
            if not self.has_3d_esm:
                raise RuntimeError(
                    f"Server 3D PDB & ESM-2 features are not hydrated in {self.processed_dir}. "
                    f"On the GPU server, run `python prepare_data.py --mode full` first; "
                    f"for local smoke tests, run `python prepare_data.py --mode dry-run --data-dir ./data_dry_run`."
                )


def get_data_store(
    data_dir: Path,
    requires_3slot: bool = False,
    requires_3d_esm: bool = False,
) -> UnifiedDataStore:
    key = str(Path(data_dir).resolve())
    store = _DATASTORE_CACHE.get(key)
    if store is None:
        store = UnifiedDataStore(Path(data_dir))
        _DATASTORE_CACHE[key] = store
    store.ensure_hydrated(requires_3slot=requires_3slot, requires_3d_esm=requires_3d_esm)
    return store


class UnifiedPeptideDataset(Dataset):

    def __init__(
        self,
        store: UnifiedDataStore,
        indices: Sequence[int],
        sensitivity_keep_mask: Optional[Sequence[int]] = None,
        include_3slot: bool = False,
        include_3d_esm: bool = False,
        is_hemolysis32: bool = False,
    ) -> None:
        self.store = store
        self.indices = [int(i) for i in indices]
        self.sensitivity_keep = (
            [int(v) for v in sensitivity_keep_mask]
            if sensitivity_keep_mask is not None
            else [1] * len(self.indices)
        )
        self.include_3slot = bool(include_3slot)
        self.include_3d_esm = bool(include_3d_esm)
        self.is_hemolysis32 = bool(is_hemolysis32)

        if not self.is_hemolysis32:
            store.ensure_hydrated(requires_3slot=self.include_3slot, requires_3d_esm=self.include_3d_esm)
        else:
            if self.include_3slot and not store.has_hemo_3slot:
                raise RuntimeError("Hemolysis-32 3-slot features are not hydrated.")
            if self.include_3d_esm and not store.has_hemo_3d_esm:
                raise RuntimeError("Hemolysis-32 3D/ESM features are not hydrated.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item_idx: int) -> Dict[str, Any]:
        raw_i = self.indices[item_idx]
        s2d = self.store.hemo_seq2d if self.is_hemolysis32 else self.store.seq2d
        assert s2d is not None

        L_i = int(s2d["lengths"][raw_i])
        seq = str(s2d["sequences"][raw_i])
        cys_cnt = int(s2d["cys_counts"][raw_i]) if "cys_counts" in s2d else int(seq.count("C"))

        rec: Dict[str, Any] = {
            "index": raw_i,
            "peptide_id": str(s2d["peptide_ids"][raw_i]),
            "sequence": seq,
            "group_id": str(s2d["group_ids"][raw_i]),
            "label": float(s2d["labels"][raw_i]),
            "length": L_i,
            "cys_count": cys_cnt,
            "sensitivity_keep": int(self.sensitivity_keep[item_idx]),
            "seq_tokens": s2d["seq_tokens"][raw_i, :L_i],
            "blosum62": s2d["blosum62"][raw_i, :L_i],
            "aaindex_norm": s2d["aaindex_norm"][raw_i, :L_i],
            "atse_node_feats": s2d["atse_node_feats"][raw_i, :L_i],
            "atse_bond_adj": s2d["atse_bond_adj"][raw_i, :L_i, :L_i],
            "aac_dpc": s2d["aac_dpc"][raw_i],
            "aaindex_summary": s2d["aaindex_summary"][raw_i],
            "fegs": s2d["fegs"][raw_i],
            "toxipep_input_ids": s2d["toxipep_input_ids"][raw_i],
            "toxipep_atom_features": s2d["toxipep_atom_features"][raw_i],
        }

        if self.include_3slot:
            slot3 = self.store.hemo_slot3 if self.is_hemolysis32 else self.store.slot3
            assert slot3 is not None
            for k in SLOT3_KEYS_AND_SHAPES:
                rec[k] = slot3[k][raw_i, :L_i]

        if self.include_3d_esm:
            s3d = self.store.hemo_struct3d if self.is_hemolysis32 else self.store.struct3d
            esm_mean = self.store.hemo_esm_mean if self.is_hemolysis32 else self.store.esm_mean
            esm_embs = self.store.hemo_esm_embs if self.is_hemolysis32 else self.store.esm_embs
            geoms = self.store.hemo_geom_cache if self.is_hemolysis32 else self.store.geom_cache
            assert s3d is not None and esm_mean is not None and esm_embs is not None and geoms is not None

            g = geoms[raw_i]
            rec.update(
                {
                    "esm_emb": esm_embs[raw_i],
                    "esm_mean": esm_mean[raw_i],
                    "ca_coords": s3d["ca_coords"][raw_i, :L_i],
                    "n_coords": s3d["n_coords"][raw_i, :L_i],
                    "c_coords": s3d["c_coords"][raw_i, :L_i],
                    "o_coords": s3d["o_coords"][raw_i, :L_i],
                    "cb_coords": s3d["cb_coords"][raw_i, :L_i],
                    "res_centroids": s3d["res_centroids"][raw_i, :L_i],
                    "dihedrals_sincos": s3d["dihedrals_sincos"][raw_i, :L_i],
                    "plddt": s3d["plddt"][raw_i, :L_i],
                    "ca_rbf": g["ca_rbf"],
                    "ca_edge_mask": g["ca_edge_mask"],
                    "toxgin_adj": g["toxgin_adj"],
                    "gvp_node_vecs": g["gvp_node_vecs"],
                    "gvp_edge_unit": g["gvp_edge_unit"],
                }
            )
        return rec


def collate_unified_batch(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    B = len(samples)
    lengths = [int(s["length"]) for s in samples]
    L_max = max(lengths)

    residue_mask = np.zeros((B, L_max), dtype=np.bool_)
    seq_tokens = np.zeros((B, L_max), dtype=np.int64)
    blosum62 = np.zeros((B, L_max, 20), dtype=np.float32)
    aaindex_dim = int(samples[0]["aaindex_norm"].shape[-1])
    aaindex_norm = np.zeros((B, L_max, aaindex_dim), dtype=np.float32)
    atse_node_feats = np.zeros((B, L_max, 32), dtype=np.float32)
    atse_bond_adj = np.zeros((B, L_max, L_max), dtype=np.float32)

    for b, s in enumerate(samples):
        L_i = lengths[b]
        residue_mask[b, :L_i] = True
        seq_tokens[b, :L_i] = s["seq_tokens"]
        blosum62[b, :L_i] = s["blosum62"]
        aaindex_norm[b, :L_i] = s["aaindex_norm"]
        atse_node_feats[b, :L_i] = s["atse_node_feats"]
        atse_bond_adj[b, :L_i, :L_i] = s["atse_bond_adj"]

    batch: Dict[str, Any] = {
        "peptide_id": [s["peptide_id"] for s in samples],
        "sequence": [s["sequence"] for s in samples],
        "group_id": [s["group_id"] for s in samples],
        "sensitivity_keep": [int(s["sensitivity_keep"]) for s in samples],
        "index": torch.tensor([int(s["index"]) for s in samples], dtype=torch.long),
        "label": torch.tensor([float(s["label"]) for s in samples], dtype=torch.float32),
        "length": torch.tensor(lengths, dtype=torch.long),
        "cys_count": torch.tensor([int(s["cys_count"]) for s in samples], dtype=torch.long),
        "residue_mask": torch.from_numpy(residue_mask),
        "seq_tokens": torch.from_numpy(seq_tokens),
        "blosum62": torch.from_numpy(blosum62),
        "aaindex_norm": torch.from_numpy(aaindex_norm),
        "atse_node_feats": torch.from_numpy(atse_node_feats),
        "atse_bond_adj": torch.from_numpy(atse_bond_adj),
        "aac_dpc": torch.from_numpy(np.stack([s["aac_dpc"] for s in samples], axis=0).astype(np.float32)),
        "aaindex_summary": torch.from_numpy(
            np.stack([s["aaindex_summary"] for s in samples], axis=0).astype(np.float32)
        ),
        "fegs": torch.from_numpy(np.stack([s["fegs"] for s in samples], axis=0).astype(np.float32)),
        "toxipep_input_ids": torch.from_numpy(
            np.stack([s["toxipep_input_ids"] for s in samples], axis=0).astype(np.int64)
        ),
        "toxipep_atom_features": torch.from_numpy(
            np.stack([s["toxipep_atom_features"] for s in samples], axis=0).astype(np.float32)
        ),
    }

    if "group_coords" in samples[0]:
        for k, tail_shape in SLOT3_KEYS_AND_SHAPES.items():
            arr = np.zeros((B, L_max, *tail_shape), dtype=np.float32)
            for b, s in enumerate(samples):
                L_i = lengths[b]
                arr[b, :L_i] = s[k]
            batch[k] = torch.from_numpy(arr)

    if "esm_emb" in samples[0]:
        esm_emb = np.zeros((B, L_max, 1280), dtype=np.float32)
        ca_coords = np.zeros((B, L_max, 3), dtype=np.float32)
        n_coords = np.zeros((B, L_max, 3), dtype=np.float32)
        c_coords = np.zeros((B, L_max, 3), dtype=np.float32)
        o_coords = np.zeros((B, L_max, 3), dtype=np.float32)
        cb_coords = np.zeros((B, L_max, 3), dtype=np.float32)
        res_centroids = np.zeros((B, L_max, 3), dtype=np.float32)
        dihedrals_sincos = np.zeros((B, L_max, 6), dtype=np.float32)
        plddt = np.zeros((B, L_max), dtype=np.float32)
        ca_rbf = np.zeros((B, L_max, L_max, 16), dtype=np.float32)
        ca_edge_mask = np.zeros((B, L_max, L_max), dtype=np.bool_)
        toxgin_adj = np.zeros((B, L_max, L_max), dtype=np.float32)
        gvp_node_vecs = np.zeros((B, L_max, 4, 3), dtype=np.float32)
        gvp_edge_unit = np.zeros((B, L_max, L_max, 1, 3), dtype=np.float32)

        for b, s in enumerate(samples):
            L_i = lengths[b]
            esm_emb[b, :L_i] = s["esm_emb"]
            ca_coords[b, :L_i] = s["ca_coords"]
            n_coords[b, :L_i] = s["n_coords"]
            c_coords[b, :L_i] = s["c_coords"]
            o_coords[b, :L_i] = s["o_coords"]
            cb_coords[b, :L_i] = s["cb_coords"]
            res_centroids[b, :L_i] = s["res_centroids"]
            dihedrals_sincos[b, :L_i] = s["dihedrals_sincos"]
            plddt[b, :L_i] = s["plddt"]
            ca_rbf[b, :L_i, :L_i] = s["ca_rbf"]
            ca_edge_mask[b, :L_i, :L_i] = s["ca_edge_mask"]
            toxgin_adj[b, :L_i, :L_i] = s["toxgin_adj"]
            gvp_node_vecs[b, :L_i] = s["gvp_node_vecs"]
            gvp_edge_unit[b, :L_i, :L_i] = s["gvp_edge_unit"]

        batch.update(
            {
                "esm_emb": torch.from_numpy(esm_emb),
                "esm_mean": torch.from_numpy(
                    np.stack([s["esm_mean"] for s in samples], axis=0).astype(np.float32)
                ),
                "ca_coords": torch.from_numpy(ca_coords),
                "n_coords": torch.from_numpy(n_coords),
                "c_coords": torch.from_numpy(c_coords),
                "o_coords": torch.from_numpy(o_coords),
                "cb_coords": torch.from_numpy(cb_coords),
                "res_centroids": torch.from_numpy(res_centroids),
                "dihedrals_sincos": torch.from_numpy(dihedrals_sincos),
                "plddt": torch.from_numpy(plddt),
                "ca_rbf": torch.from_numpy(ca_rbf),
                "ca_edge_mask": torch.from_numpy(ca_edge_mask),
                "toxgin_adj": torch.from_numpy(toxgin_adj),
                "gvp_node_vecs": torch.from_numpy(gvp_node_vecs),
                "gvp_edge_unit": torch.from_numpy(gvp_edge_unit),
            }
        )

    return batch


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


class NoSingletonBatchSampler(Sampler[List[int]]):

    def __init__(
        self,
        num_samples: int,
        batch_size: int = 16,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if batch_size < 2 and num_samples >= 2:
            raise ValueError("batch_size must be >= 2 to prevent singleton batches")
        self.num_samples = int(num_samples)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> List[List[int]]:
        if self.shuffle:
            rng = np.random.default_rng(self.seed + 1009 * self.epoch)
            order = rng.permutation(self.num_samples).tolist()
        else:
            order = list(range(self.num_samples))

        batches = [order[i : i + self.batch_size] for i in range(0, self.num_samples, self.batch_size)]
        if len(batches) >= 2 and len(batches[-1]) == 1:
            if len(batches[-2]) >= 3:
                moved = batches[-2].pop()
                batches[-1].insert(0, moved)
            else:
                tail = batches.pop()
                batches[-1].extend(tail)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        if self.num_samples <= 1:
            return 1
        n_full = math.ceil(self.num_samples / self.batch_size)
        if self.num_samples % self.batch_size == 1 and self.batch_size == 2 and n_full >= 2:
            return n_full - 1
        return n_full


def build_fold_dataloaders(
    store: UnifiedDataStore,
    fold: int,
    seed: int = 42,
    batch_size: int = 16,
    include_3slot: bool = False,
    include_3d_esm: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    f_key = str(fold)
    if f_key not in store.splits["folds"]:
        raise KeyError(f"Fold {fold} not found in splits_3850.json")
    f_info = store.splits["folds"][f_key]

    train_ds = UnifiedPeptideDataset(
        store=store,
        indices=f_info["train"],
        include_3slot=include_3slot,
        include_3d_esm=include_3d_esm,
    )
    val_ds = UnifiedPeptideDataset(
        store=store,
        indices=f_info["val"],
        include_3slot=include_3slot,
        include_3d_esm=include_3d_esm,
    )
    test_ds = UnifiedPeptideDataset(
        store=store,
        indices=f_info["test"],
        sensitivity_keep_mask=f_info["test_sensitivity_keep_mask"],
        include_3slot=include_3slot,
        include_3d_esm=include_3d_esm,
    )

    train_sampler = NoSingletonBatchSampler(
        num_samples=len(train_ds),
        batch_size=batch_size,
        shuffle=True,
        seed=seed + 17 * int(fold),
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=0,
        collate_fn=collate_unified_batch,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_unified_batch,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_unified_batch,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def build_hemolysis32_dataloader(
    store: UnifiedDataStore,
    batch_size: int = 16,
    include_3slot: bool = False,
    include_3d_esm: bool = False,
) -> Optional[DataLoader]:
    if store.hemo_seq2d is None:
        return None
    if include_3slot and not store.has_hemo_3slot:
        return None
    if include_3d_esm and not store.has_hemo_3d_esm:
        return None

    n_hemo = int(len(store.hemo_seq2d["peptide_ids"]))
    ds = UnifiedPeptideDataset(
        store=store,
        indices=list(range(n_hemo)),
        include_3slot=include_3slot,
        include_3d_esm=include_3d_esm,
        is_hemolysis32=True,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_unified_batch,
        pin_memory=torch.cuda.is_available(),
    )


def get_classical_arrays(
    store: UnifiedDataStore,
    model_id: str,
    indices: Sequence[int],
    is_hemolysis32: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    idx_arr = np.asarray(indices, dtype=np.int64)
    s2d = store.hemo_seq2d if is_hemolysis32 else store.seq2d
    assert s2d is not None

    if model_id == "AAC_DPC_ET":
        X = s2d["aac_dpc"][idx_arr].astype(np.float32)
    elif model_id == "AAC_DPC_RF":
        X = np.concatenate(
            [s2d["aac_dpc"][idx_arr], s2d["aaindex_summary"][idx_arr]],
            axis=-1,
        ).astype(np.float32)
    elif model_id == "ESM2_LR":
        if is_hemolysis32:
            if not store.has_hemo_3d_esm or store.hemo_esm_mean is None:
                raise RuntimeError("ESM2_LR on Hemolysis-32 requires hydrated hemolysis32_esm_mean.npy")
            X = store.hemo_esm_mean[idx_arr].astype(np.float32)
        else:
            store.ensure_hydrated(requires_3d_esm=True)
            assert store.esm_mean is not None
            X = store.esm_mean[idx_arr].astype(np.float32)
    else:
        raise ValueError(f"Unsupported classical model_id: {model_id}")

    y = s2d["labels"][idx_arr].astype(np.int64)
    cys_arr = (
        s2d["cys_counts"][idx_arr].astype(np.int64)
        if "cys_counts" in s2d
        else np.asarray([str(s2d["sequences"][i]).count("C") for i in idx_arr], dtype=np.int64)
    )
    meta = [
        {
            "peptide_id": str(s2d["peptide_ids"][i]),
            "sequence": str(s2d["sequences"][i]),
            "group_id": str(s2d["group_ids"][i]),
            "cys_count": int(cys_cnt),
        }
        for i, cys_cnt in zip(idx_arr.tolist(), cys_arr.tolist())
    ]
    return X, y, meta
