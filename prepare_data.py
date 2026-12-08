#!/usr/bin/env python3
"""Data preparation, feature extraction, and dataset split generation."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None

SCHEMA_VERSION = "peptiphys3d-v2"
EXPOSURE_METHOD = "inter_residue_valid_centroid_density_proxy_v2"
MAX_SEQ_LEN = 50
TOXIPEP_MAX_LEN = 51
ESM_MODEL_NAME = "esm2_t33_650M_UR50D"
ESM_DIM = 1280
DEFAULT_SERVER_PREFIX = "/home/zeng/peptiphys3d_lowresource_20261102"

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AA_ORDER)}

AA_SLOT_ATOMS: Dict[str, Tuple[List[str], List[str], List[str]]] = {
    "A": (["N", "CA", "C", "O"], [], ["CB"]),
    "R": (["N", "CA", "C", "O"], ["CB", "CG", "CD"], ["NE", "CZ", "NH1", "NH2"]),
    "N": (["N", "CA", "C", "O"], ["CB"], ["CG", "OD1", "ND2"]),
    "D": (["N", "CA", "C", "O"], ["CB"], ["CG", "OD1", "OD2"]),
    "C": (["N", "CA", "C", "O"], ["CB"], ["SG"]),
    "Q": (["N", "CA", "C", "O"], ["CB", "CG"], ["CD", "OE1", "NE2"]),
    "E": (["N", "CA", "C", "O"], ["CB", "CG"], ["CD", "OE1", "OE2"]),
    "G": (["N", "CA", "C", "O"], [], []),
    "H": (["N", "CA", "C", "O"], ["CB"], ["CG", "ND1", "CD2", "CE1", "NE2"]),
    "I": (["N", "CA", "C", "O"], ["CB", "CG2"], ["CG1", "CD1"]),
    "L": (["N", "CA", "C", "O"], ["CB"], ["CG", "CD1", "CD2"]),
    "K": (["N", "CA", "C", "O"], ["CB", "CG", "CD"], ["CE", "NZ"]),
    "M": (["N", "CA", "C", "O"], ["CB", "CG"], ["SD", "CE"]),
    "F": (["N", "CA", "C", "O"], ["CB"], ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"]),
    "P": (["N", "CA", "C", "O"], [], ["CB", "CG", "CD"]),
    "S": (["N", "CA", "C", "O"], ["CB"], ["OG"]),
    "T": (["N", "CA", "C", "O"], ["CB", "CG2"], ["OG1"]),
    "W": (["N", "CA", "C", "O"], ["CB"], ["CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"]),
    "Y": (["N", "CA", "C", "O"], ["CB"], ["CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"]),
    "V": (["N", "CA", "C", "O"], ["CB"], ["CG1", "CG2"]),
}

THREE_TO_ONE: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

DISTAL_PHARM_PROPS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    "A": (0.0,  0.62, 0.0, 0.0, 0.0, 0.0),
    "R": (1.0, -2.53, 3.0, 0.0, 0.0, 0.0),
    "N": (0.0, -0.78, 1.0, 1.0, 0.0, 0.0),
    "D": (-1.0, -0.90, 0.0, 2.0, 0.0, 0.0),
    "C": (0.0,  0.29, 1.0, 1.0, 0.0, 1.0),
    "Q": (0.0, -0.85, 1.0, 1.0, 0.0, 0.0),
    "E": (-1.0, -0.74, 0.0, 2.0, 0.0, 0.0),
    "G": (0.0,  0.48, 0.0, 0.0, 0.0, 0.0),
    "H": (0.1, -0.40, 1.0, 1.0, 1.0, 0.0),
    "I": (0.0,  1.38, 0.0, 0.0, 0.0, 0.0),
    "L": (0.0,  1.06, 0.0, 0.0, 0.0, 0.0),
    "K": (1.0, -1.50, 1.0, 0.0, 0.0, 0.0),
    "M": (0.0,  0.64, 0.0, 1.0, 0.0, 0.0),
    "F": (0.0,  1.19, 0.0, 0.0, 1.0, 0.0),
    "P": (0.0,  0.12, 0.0, 0.0, 0.0, 0.0),
    "S": (0.0, -0.18, 1.0, 1.0, 0.0, 0.0),
    "T": (0.0, -0.05, 1.0, 1.0, 0.0, 0.0),
    "W": (0.0,  0.81, 1.0, 0.0, 1.0, 0.0),
    "Y": (0.0,  0.26, 1.0, 1.0, 1.0, 0.0),
    "V": (0.0,  1.08, 0.0, 0.0, 0.0, 0.0),
}

FEATURE_SHAPES: Dict[str, Tuple[int, ...]] = {
    "group_coords": (3, 3),
    "group_orient": (3, 2, 3),
    "group_scalars": (3, 16),
    "group_orient_valid": (3, 2),
    **{
        f"group_{k}": (3,)
        for k in ("charge", "hydro", "sasa", "plddt", "cys_mask", "valid_mask", "confidence_known")
    },
}

BLOSUM62_MATRIX = np.array([
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],
], dtype=np.float32)

SUMMARY_20_AAINDEX_IDS = [
    "KYTJ820101", "EISD840101", "HOPT810101", "GRAR740102", "ZIMJ680104",
    "BIGC670101", "ZIMJ680102", "CHOP780201", "CHOP780202", "CHOP780203",
    "BHAR880101", "CHAM810101", "CHAM820101", "JANJ780101", "FAUJ880111",
    "FAUJ880112", "PONP800101", "RADA880108", "KRIW790103", "FASG760101",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _to_tensor(arr: np.ndarray, dtype: Optional[str] = None):
    if torch is not None:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        if dtype == "long":
            return t.long()
        if dtype == "bool":
            return t.bool()
        if dtype == "float":
            return t.float()
        return t
    return arr


def save_pt_payload(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    if torch is not None:
        torch.save(payload, tmp)
    else:
        with tmp.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_pt_payload(path: Path) -> dict:
    if torch is not None:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            pass
    with Path(path).open("rb") as f:
        return pickle.load(f)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _safe_unit(v, eps: float = 1e-10) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > eps else np.zeros_like(v)


def compute_plane_normal(points, anchor=None) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        return np.zeros(3)
    for j in range(1, len(points) - 1):
        for k in range(j + 1, len(points)):
            a, b = points[j] - points[0], points[k] - points[0]
            n = np.cross(a, b)
            if np.linalg.norm(n) > 1e-5 * max(np.linalg.norm(a) * np.linalg.norm(b), 1e-10):
                return _safe_unit(n)
    return np.zeros(3)


def approximate_residue_sasa(all_centroids: np.ndarray, valid_mask=None, probe_radius: float = 4.0) -> np.ndarray:
    L = len(all_centroids)
    if valid_mask is None:
        raise ValueError("valid_mask is required for exposure proxy")
    valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
    pts = np.where(valid[:, None], all_centroids.reshape(-1, 3), 0.0)
    dist = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
    residue = np.repeat(np.arange(L), 3)
    pairs = (residue[:, None] != residue[None, :]) & valid[:, None] & valid[None, :]
    exposure = np.exp(-0.25 * (pairs * np.exp(-((dist / probe_radius) ** 2))).sum(-1))
    return np.where(valid, exposure, 0.0).reshape(L, 3).astype(np.float32)


def extract_3slot_pharmacophore_from_residues(sequence: str, residue_atom_coords, residue_atom_plddt=None) -> dict:
    L = len(sequence)
    if not L or len(residue_atom_coords) != L or any(a not in AA_SLOT_ATOMS for a in sequence):
        raise ValueError("nonempty canonical sequence and exact atom-list length required")
    if residue_atom_plddt is not None and len(residue_atom_plddt) != L:
        raise ValueError("confidence length mismatch")
    shapes = {
        "group_coords": (L, 3, 3),
        "group_orient": (L, 3, 2, 3),
        "group_scalars": (L, 3, 16),
        "group_orient_valid": (L, 3, 2),
    }
    for name in ("charge", "hydro", "plddt", "cys_mask", "valid_mask", "confidence_known"):
        shapes["group_" + name] = (L, 3)
    out = {k: np.zeros(v, dtype=np.float32) for k, v in shapes.items()}
    for i, aa in enumerate(sequence):
        atoms = {k: np.asarray(v, dtype=np.float64) for k, v in residue_atom_coords[i].items()}
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in atoms.values()):
            raise ValueError("invalid atom coordinates")
        conf = residue_atom_plddt[i] if residue_atom_plddt is not None else {}
        if any(not np.isfinite(v) or not 0 <= v <= 100 for v in conf.values()):
            raise ValueError("pLDDT must be in [0,100]")
        if "CA" not in atoms:
            continue
        supported = set(sum(AA_SLOT_ATOMS[aa], [])) | {"OXT"}
        if set(atoms) - supported:
            raise ValueError("unsupported heavy atom names: " + str(sorted(set(atoms) - supported)))
        q, h, hbd, hba, arom, thiol = DISTAL_PHARM_PROPS[aa]
        for k, names in enumerate(AA_SLOT_ATOMS[aa]):
            names = names + (["OXT"] if k == 0 and "OXT" in atoms else [])
            if not names or any(n not in atoms for n in names):
                continue
            pts = np.stack([atoms[n] for n in names])
            center = pts.mean(0)
            out["group_valid_mask"][i, k] = 1
            out["group_coords"][i, k] = center
            known = all(n in conf for n in names)
            out["group_confidence_known"][i, k] = known
            confidence = np.mean([conf[n] for n in names]) / 100.0 if known else 0.0
            out["group_plddt"][i, k] = confidence
            if k == 0:
                axis = _safe_unit(atoms["O"] - atoms["C"])
                normal = compute_plane_normal([atoms[n] for n in ("N", "CA", "C")])
            else:
                anchor = atoms["CA"]
                if k == 2 and out["group_valid_mask"][i, 1]:
                    anchor = out["group_coords"][i, 1].astype(np.float64)
                axis = _safe_unit(center - anchor)
                normal = compute_plane_normal(pts)
            out["group_orient"][i, k] = np.stack([axis, normal])
            out["group_orient_valid"][i, k] = [np.linalg.norm(axis) > 0.5, np.linalg.norm(normal) > 0.5]
            charge = q if k == 2 else 0.0
            hydro = h if k == 2 else (-0.25 if k == 0 else 0.35)
            out["group_charge"][i, k] = charge
            out["group_hydro"][i, k] = hydro
            out["group_cys_mask"][i, k] = thiol if k == 2 else 0.0
            out["group_scalars"][i, k, :15] = [
                *[float(k == j) for j in range(3)],
                charge,
                abs(charge),
                hydro,
                hbd if k == 2 else float(k == 0 and aa != "P"),
                hba if k == 2 else float(k == 0),
                arom if k == 2 else 0.0,
                thiol if k == 2 else 0.0,
                np.sqrt(np.mean(np.sum((pts - center) ** 2, axis=-1))),
                np.linalg.norm(center - atoms["CA"]),
                len(pts) / 10.0,
                confidence,
                1.0,
            ]
    out["group_sasa"] = approximate_residue_sasa(out["group_coords"], out["group_valid_mask"])
    out["group_scalars"][..., 15] = out["group_sasa"]
    return out


def parse_pdb_to_3slot_features(pdb_path, expected_sequence: Optional[str] = None, chain_id: Optional[str] = None) -> dict:
    """Strict single-model/single-chain ESMFold PDB parser; B-factor is pLDDT in [0, 100]."""
    residues, confidence, aas = {}, {}, {}
    models = 0
    with open(pdb_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("MODEL "):
                models += 1
                if models > 1:
                    raise ValueError("multiple PDB models")
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            chain = line[21].strip()
            if chain_id is not None and chain != chain_id:
                continue
            name = line[12:16].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            if element in ("H", "D") or name.lstrip("0123456789").startswith(("H", "D")):
                continue
            aa = line[17:20].strip()
            if aa not in THREE_TO_ONE:
                raise ValueError("unsupported residue: " + aa)
            if line[16:17] not in (" ", ""):
                raise ValueError("alternate conformer requires explicit upstream resolution")
            key = (chain, int(line[22:26]), line[26].strip())
            if key not in residues:
                residues[key], confidence[key], aas[key] = {}, {}, THREE_TO_ONE[aa]
            if aas[key] != THREE_TO_ONE[aa] or name in residues[key]:
                raise ValueError("duplicate atom or inconsistent residue identity")
            if len(line) < 66 or not line[60:66].strip():
                raise ValueError("missing pLDDT/B-factor")
            if not line[54:60].strip() or float(line[54:60]) <= 0:
                raise ValueError("missing or zero occupancy")
            residues[key][name] = np.array([float(line[a : a + 8]) for a in (30, 38, 46)], dtype=np.float64)
            confidence[key][name] = float(line[60:66])
    if len({k[0] for k in residues}) != 1:
        raise ValueError("empty or multiple-chain PDB: specify one chain")
    seq = "".join(aas.values())
    if expected_sequence is not None and seq != expected_sequence:
        raise ValueError("PDB sequence/length differs from manifest; explicit residue map required")
    out = extract_3slot_pharmacophore_from_residues(seq, list(residues.values()), list(confidence.values()))
    out.update(
        sequence=seq,
        residue_keys=[list(k) for k in residues],
        schema_version=SCHEMA_VERSION,
        exposure_method=EXPOSURE_METHOD,
    )
    return out


def validate_features(f: Dict[str, np.ndarray], length: int, esm_dim: int = ESM_DIM) -> None:
    for name, tail in {**FEATURE_SHAPES, "esm_emb": (esm_dim,)}.items():
        x = f[name]
        if x.shape != (length,) + tail or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("feature shape/dtype/finiteness: " + name)
    valid = f["group_valid_mask"]
    for name in ("group_valid_mask", "group_orient_valid", "group_confidence_known", "group_cys_mask"):
        if not np.isin(f[name], [0, 1]).all():
            raise ValueError("nonbinary mask: " + name)
    for name in ("group_plddt", "group_sasa"):
        if np.any((f[name] < 0) | (f[name] > 1)):
            raise ValueError("out of range: " + name)
    for name in FEATURE_SHAPES:
        if np.any(f[name][valid == 0] != 0):
            raise ValueError("nonzero invalid slot: " + name)
    if not np.array_equal(f["group_scalars"][..., 14], valid) or not np.array_equal(
        f["group_scalars"][..., 15], f["group_sasa"]
    ):
        raise ValueError("scalar/mask/exposure inconsistency")
    norms = np.linalg.norm(f["group_orient"], axis=-1)
    if not np.allclose(norms, f["group_orient_valid"], atol=1e-5):
        raise ValueError("orientation validity mismatch")


def load_aaindex1_table(aaindex_csv: Path) -> Tuple[List[str], np.ndarray]:
    with aaindex_csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        descriptions: List[str] = []
        rows: List[List[float]] = []
        for r in reader:
            vals = []
            valid = True
            for aa in AA_ORDER:
                raw_v = r.get(aa, "")
                try:
                    fv = float(raw_v)
                except (TypeError, ValueError):
                    valid = False
                    break
                if not math.isfinite(fv):
                    valid = False
                    break
                vals.append(fv)
            if valid:
                descriptions.append(r["Description"].strip())
                rows.append(vals)
    mat = np.asarray(rows, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[1] != 20 or mat.shape[0] < 200:
        raise ValueError(f"Unexpected AAindex1 matrix shape: {mat.shape}")
    return descriptions, mat


def select_158_diverse_aaindex_indices(aaindex_mat: np.ndarray, n_select: int = 158) -> np.ndarray:
    mean = aaindex_mat.mean(axis=1, keepdims=True)
    std = aaindex_mat.std(axis=1, keepdims=True)
    normed = (aaindex_mat - mean) / np.maximum(std, 1e-8)
    corr_abs = np.abs((normed @ normed.T) / float(aaindex_mat.shape[1]))
    selected = [0]
    min_max_corr = corr_abs[0].copy()
    used = np.zeros(aaindex_mat.shape[0], dtype=bool)
    used[0] = True
    for _ in range(1, n_select):
        candidates = np.where(~used, min_max_corr, np.inf)
        nxt = int(np.argmin(candidates))
        selected.append(nxt)
        used[nxt] = True
        min_max_corr = np.maximum(min_max_corr, corr_abs[nxt])
    return np.asarray(selected, dtype=np.int64)


def precompute_fegs_tables(aaindex_mat_158: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_scales = aaindex_mat_158.shape[0]
    order = np.argsort(aaindex_mat_158, axis=1, kind="mergesort")
    ranks = np.empty_like(order)
    scale_idx = np.arange(n_scales)[:, None]
    ranks[scale_idx, order] = np.arange(20)[None, :]
    angles = (2.0 * math.pi * ranks.astype(np.float64)) / 20.0
    p_aa = np.stack([np.cos(angles), np.sin(angles), np.ones_like(angles)], axis=-1)
    p_dp = p_aa[:, :, None, :] + 0.25 * (p_aa[:, None, :, :] - p_aa[:, :, None, :])
    return p_aa, p_dp


def compute_fegs_578(sequence: str, p_aa: np.ndarray, p_dp: np.ndarray) -> np.ndarray:
    L = len(sequence)
    idxs = np.asarray([AA_TO_IDX[ch] for ch in sequence], dtype=np.int64)
    n_scales = p_aa.shape[0]
    step_aa = p_aa[:, idxs, :]
    drift = np.zeros_like(step_aa)
    if L > 1:
        dp_seq = p_dp[:, idxs[:-1], idxs[1:], :]
        cum_dp = np.cumsum(dp_seq, axis=1)
        denom = np.arange(1, L, dtype=np.float64)[None, :, None]
        drift[:, 1:, :] = cum_dp / denom
    increments = step_aa + drift
    pts = np.cumsum(increments, axis=1)

    if L == 1:
        g_feat = np.zeros(n_scales, dtype=np.float32)
    else:
        diff = pts[:, :, None, :] - pts[:, None, :, :]
        euclid = np.linalg.norm(diff, axis=-1)
        seg_len = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=-1)
        arc = np.concatenate([np.zeros((n_scales, 1), dtype=np.float64), np.cumsum(seg_len, axis=1)], axis=1)
        path_dist = np.abs(arc[:, :, None] - arc[:, None, :])
        eye = np.eye(L, dtype=bool)[None, :, :]
        quotient = np.where(eye | (path_dist <= 1e-12), 0.0, euclid / np.maximum(path_dist, 1e-12))
        eigvals = np.linalg.eigvalsh(quotient)
        g_feat = (eigvals[:, -1] / float(L)).astype(np.float32)

    aac = np.zeros(20, dtype=np.float32)
    for ix in idxs:
        aac[ix] += 1.0
    aac /= float(max(L, 1))

    dpc = np.zeros(400, dtype=np.float32)
    if L > 1:
        pair_idx = idxs[:-1] * 20 + idxs[1:]
        np.add.at(dpc, pair_idx, 1.0)
        dpc /= float(L - 1)

    out = np.concatenate([g_feat, aac, dpc], axis=0).astype(np.float32)
    if out.shape != (578,) or not np.isfinite(out).all():
        raise ValueError(f"Invalid FEGS vector generated for sequence length {L}")
    return out


def compute_aac_dpc_420(sequence: str) -> np.ndarray:
    L = len(sequence)
    vec = np.zeros(420, dtype=np.float32)
    if L == 0:
        return vec
    for ch in sequence:
        vec[AA_TO_IDX[ch]] += 1.0
    vec[:20] = (vec[:20] / float(L)) * 100.0
    if L > 1:
        for i in range(L - 1):
            vec[20 + AA_TO_IDX[sequence[i]] * 20 + AA_TO_IDX[sequence[i + 1]]] += 1.0
        vec[20:] = (vec[20:] / float(L - 1)) * 100.0
    return vec


def compute_per_peptide_minmax_aaindex(seq_idxs: np.ndarray, aaindex_mat_T: np.ndarray) -> np.ndarray:
    feats = aaindex_mat_T[seq_idxs]
    f_min = feats.min(axis=0, keepdims=True)
    f_max = feats.max(axis=0, keepdims=True)
    span = f_max - f_min
    normed = np.where(span > 1e-12, (feats - f_min) / np.where(span > 1e-12, span, 1.0), 0.0)
    return normed.astype(np.float16)


def extract_atse_rdkit_peptide_graph(sequence: str, max_len: int = MAX_SEQ_LEN) -> Tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    L = len(sequence)
    mol = Chem.MolFromSequence(sequence)
    if mol is None:
        raise ValueError(f"RDKit Chem.MolFromSequence failed for sequence of length {L}")

    AllChem.ComputeGasteigerCharges(mol)
    crippen = rdMolDescriptors._CalcCrippenContribs(mol)
    tpsa = rdMolDescriptors._CalcTPSAContribs(mol)
    asa = rdMolDescriptors._CalcLabuteASAContribs(mol)
    chiral_centers = {idx for idx, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True)}

    res_atoms: List[List[int]] = [[] for _ in range(L)]
    atom_to_res: Dict[int, int] = {}
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None:
            raise ValueError("Missing PDBResidueInfo in RDKit MolFromSequence atom")
        r_idx = int(info.GetResidueNumber()) - 1
        if 0 <= r_idx < L:
            a_idx = atom.GetIdx()
            res_atoms[r_idx].append(a_idx)
            atom_to_res[a_idx] = r_idx

    intra_rot_bonds = np.zeros(L, dtype=np.float32)
    bond_adj = np.zeros((max_len, max_len), dtype=np.uint8)
    for i in range(min(L, max_len)):
        bond_adj[i, i] = 1

    for bond in mol.GetBonds():
        u = atom_to_res.get(bond.GetBeginAtomIdx(), -1)
        v = atom_to_res.get(bond.GetEndAtomIdx(), -1)
        if u < 0 or v < 0:
            continue
        if u != v:
            if u < max_len and v < max_len:
                bond_adj[u, v] = 2
                bond_adj[v, u] = 2
        else:
            if (
                bond.GetBondType() == Chem.rdchem.BondType.SINGLE
                and not bond.IsInRing()
                and bond.GetBeginAtom().GetDegree() > 1
                and bond.GetEndAtom().GetDegree() > 1
            ):
                intra_rot_bonds[u] += 1.0

    cys_positions = [i for i, ch in enumerate(sequence[:max_len]) if ch == "C"]
    total_cys = len(cys_positions)
    if total_cys >= 2:
        for i_pos in cys_positions:
            for j_pos in cys_positions:
                if abs(i_pos - j_pos) >= 2 and bond_adj[i_pos, j_pos] == 0:
                    bond_adj[i_pos, j_pos] = 3

    node_feats = np.zeros((max_len, 32), dtype=np.float32)
    hyb_sp = Chem.rdchem.HybridizationType.SP
    hyb_sp2 = Chem.rdchem.HybridizationType.SP2
    hyb_sp3 = Chem.rdchem.HybridizationType.SP3

    for i in range(min(L, max_len)):
        a_indices = res_atoms[i]
        if not a_indices:
            continue
        n_a = float(len(a_indices))
        atoms = [mol.GetAtomWithIdx(ai) for ai in a_indices]

        cnt_c = sum(1.0 for a in atoms if a.GetSymbol() == "C")
        cnt_n = sum(1.0 for a in atoms if a.GetSymbol() == "N")
        cnt_o = sum(1.0 for a in atoms if a.GetSymbol() == "O")
        cnt_s = sum(1.0 for a in atoms if a.GetSymbol() == "S")
        mass_sum = sum(float(a.GetMass()) for a in atoms)

        frac_sp = sum(1.0 for a in atoms if a.GetHybridization() == hyb_sp) / n_a
        frac_sp2 = sum(1.0 for a in atoms if a.GetHybridization() == hyb_sp2) / n_a
        frac_sp3 = sum(1.0 for a in atoms if a.GetHybridization() == hyb_sp3) / n_a
        frac_arom = sum(1.0 for a in atoms if a.GetIsAromatic()) / n_a
        ring_cnt = sum(1.0 for a in atoms if a.IsInRingSize(5) or a.IsInRingSize(6))
        h_cnt = sum(float(a.GetTotalNumHs()) for a in atoms)
        f_chg = sum(float(a.GetFormalCharge()) for a in atoms)
        chiral_cnt = sum(1.0 for ai in a_indices if ai in chiral_centers)
        degrees = [float(a.GetDegree()) for a in atoms]
        valences = [float(a.GetTotalValence()) for a in atoms]

        g_charges = []
        for a in atoms:
            gv = float(a.GetDoubleProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
            if not math.isfinite(gv):
                gv = 0.0
            g_charges.append(float(np.clip(gv, -2.0, 2.0)))

        logp_vals = [float(crippen[ai][0]) for ai in a_indices]
        mr_vals = [float(crippen[ai][1]) for ai in a_indices]
        tpsa_sum = sum(float(tpsa[ai]) for ai in a_indices)
        asa_sum = sum(float(asa[0][ai]) for ai in a_indices)

        hbd_cnt = sum(1.0 for a in atoms if a.GetSymbol() in ("N", "O", "S") and a.GetTotalNumHs() > 0)
        hba_cnt = sum(1.0 for a in atoms if a.GetSymbol() in ("N", "O", "S") and a.GetFormalCharge() <= 0)

        term_flag = -1.0 if i == 0 else (1.0 if i == L - 1 else 0.0)
        ss_flag = (1.0 if total_cys >= 2 else 0.5) if sequence[i] == "C" else 0.0

        node_feats[i] = [
            cnt_c / 12.0,
            cnt_n / 5.0,
            cnt_o / 5.0,
            cnt_s / 2.0,
            n_a / 15.0,
            mass_sum / 200.0,
            frac_sp,
            frac_sp2,
            frac_sp3,
            frac_arom,
            ring_cnt / 10.0,
            h_cnt / 15.0,
            f_chg,
            chiral_cnt / 2.0,
            float(np.mean(degrees)) / 4.0,
            float(np.max(degrees)) / 4.0,
            float(np.mean(valences)) / 4.0,
            float(np.sum(g_charges)),
            float(np.mean(g_charges)),
            float(np.min(g_charges)),
            float(np.max(g_charges)),
            float(np.sum(logp_vals)) / 3.0,
            float(np.mean(logp_vals)),
            float(np.sum(mr_vals)) / 40.0,
            float(np.mean(mr_vals)) / 5.0,
            tpsa_sum / 100.0,
            asa_sum / 100.0,
            hbd_cnt / 4.0,
            hba_cnt / 4.0,
            intra_rot_bonds[i] / 6.0,
            term_flag,
            ss_flag,
        ]

    node_feats_f16 = node_feats.astype(np.float16)
    if not np.isfinite(node_feats_f16).all():
        raise ValueError("Non-finite ATSE RDKit node features encountered")
    return node_feats_f16, bond_adj


def _load_official_toxipep_helpers(toxipep_pkg_dir: Path):
    ds_path = toxipep_pkg_dir / "dataset.py"
    tree = ast.parse(ds_path.read_text(encoding="utf-8"), filename=str(ds_path))
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "Pep_residue2idx" for t in node.targets):
                selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in ("transform_Pep_to_index", "pad_sequence"):
            selected_nodes.append(node)
    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict = {}
    exec(compile(mod, str(ds_path), "exec"), ns)

    af_path = toxipep_pkg_dir / "atom_feature.py"
    spec = importlib.util.spec_from_file_location("_official_toxipep_atom_feature", af_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {af_path}")
    af_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(af_mod)

    return ns["Pep_residue2idx"], ns["transform_Pep_to_index"], ns["pad_sequence"], af_mod.convert_to_graph_channel


def build_seq_2d_bundle(
    records: List[dict],
    aaindex_descriptions: List[str],
    aaindex_mat: np.ndarray,
    toxipep_pkg_dir: Path,
    extra_arrays: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Computes 100% real sequence, AAindex1, BLOSUM62, 578-D FEGS, official ToxiPep & RDKit 2D features."""
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    Pep_residue2idx, transform_Pep_to_index, pad_sequence, convert_to_graph_channel = _load_official_toxipep_helpers(
        toxipep_pkg_dir
    )

    N = len(records)
    D_aa = aaindex_mat.shape[0]
    aaindex_mat_T = aaindex_mat.T.astype(np.float32)

    desc_to_row = {d: i for i, d in enumerate(aaindex_descriptions)}
    sum20_rows = np.asarray([desc_to_row[d] for d in SUMMARY_20_AAINDEX_IDS], dtype=np.int64)
    sum20_mat = aaindex_mat[sum20_rows]
    sum20_z = (sum20_mat - sum20_mat.mean(axis=1, keepdims=True)) / np.maximum(
        sum20_mat.std(axis=1, keepdims=True), 1e-8
    )
    sum20_z_T = sum20_z.T.astype(np.float32)

    fegs_158_idx = select_158_diverse_aaindex_indices(aaindex_mat, n_select=158)
    p_aa, p_dp = precompute_fegs_tables(aaindex_mat[fegs_158_idx])

    aa_toxipep_channel: Dict[str, np.ndarray] = {}
    for aa in AA_ORDER:
        aa_toxipep_channel[aa] = convert_to_graph_channel(aa, max_seq_len=1)[0]
    for test_rec in records[: min(5, N)]:
        direct = convert_to_graph_channel(test_rec["sequence"], max_seq_len=MAX_SEQ_LEN)
        stacked = np.zeros((MAX_SEQ_LEN, 15, 21), dtype=np.float32)
        for pos_i, ch in enumerate(test_rec["sequence"][:MAX_SEQ_LEN]):
            stacked[pos_i] = aa_toxipep_channel[ch]
        if not np.array_equal(direct, stacked):
            raise RuntimeError("Cached per-AA ToxiPep channel diverged from official convert_to_graph_channel")

    peptide_ids = np.asarray([r["peptide_id"] for r in records], dtype="<U80")
    sequences = np.asarray([r["sequence"] for r in records], dtype="<U50")
    labels = np.asarray([int(r.get("label", -1)) for r in records], dtype=np.int8)
    lengths = np.asarray([len(r["sequence"]) for r in records], dtype=np.int16)
    cys_counts = np.asarray([r["sequence"].count("C") for r in records], dtype=np.int16)
    group_ids = np.asarray([r.get("group_id", r.get("component", "")) for r in records], dtype="<U80")

    residue_mask = np.zeros((N, MAX_SEQ_LEN), dtype=np.bool_)
    seq_tokens = np.zeros((N, MAX_SEQ_LEN), dtype=np.int16)
    aac_dpc = np.zeros((N, 420), dtype=np.float32)
    aaindex_summary = np.zeros((N, 40), dtype=np.float32)
    blosum62 = np.zeros((N, MAX_SEQ_LEN, 20), dtype=np.float16)
    fegs = np.zeros((N, 578), dtype=np.float32)
    aaindex_norm = np.zeros((N, MAX_SEQ_LEN, D_aa), dtype=np.float16)
    toxipep_atom_features = np.zeros((N, MAX_SEQ_LEN, 15, 21), dtype=np.float16)
    atse_node_feats = np.zeros((N, MAX_SEQ_LEN, 32), dtype=np.float16)
    atse_bond_adj = np.zeros((N, MAX_SEQ_LEN, MAX_SEQ_LEN), dtype=np.uint8)

    seq_list = [r["sequence"] for r in records]
    toxipep_indexed = transform_Pep_to_index(seq_list, Pep_residue2idx)
    toxipep_input_ids = np.asarray(pad_sequence(toxipep_indexed, max_len=TOXIPEP_MAX_LEN), dtype=np.int16)

    for idx, seq in enumerate(seq_list):
        L = len(seq)
        if L < 1 or L > MAX_SEQ_LEN:
            raise ValueError(f"Sequence length {L} outside supported [1, {MAX_SEQ_LEN}]")
        aa_idxs = np.asarray([AA_TO_IDX[ch] for ch in seq], dtype=np.int64)
        residue_mask[idx, :L] = True
        seq_tokens[idx, :L] = (aa_idxs + 1).astype(np.int16)
        aac_dpc[idx] = compute_aac_dpc_420(seq)

        s20 = sum20_z_T[aa_idxs]
        aaindex_summary[idx, :20] = s20.mean(axis=0)
        aaindex_summary[idx, 20:] = s20.std(axis=0)

        blosum62[idx, :L] = BLOSUM62_MATRIX[aa_idxs].astype(np.float16)
        fegs[idx] = compute_fegs_578(seq, p_aa, p_dp)
        aaindex_norm[idx, :L] = compute_per_peptide_minmax_aaindex(aa_idxs, aaindex_mat_T)

        for pos_i, ch in enumerate(seq):
            toxipep_atom_features[idx, pos_i] = aa_toxipep_channel[ch].astype(np.float16)

        nf, adj = extract_atse_rdkit_peptide_graph(seq, max_len=MAX_SEQ_LEN)
        atse_node_feats[idx] = nf
        atse_bond_adj[idx] = adj

    payload: Dict[str, np.ndarray] = {
        "peptide_ids": peptide_ids,
        "sequences": sequences,
        "labels": labels,
        "lengths": lengths,
        "cys_counts": cys_counts,
        "group_ids": group_ids,
        "residue_mask": residue_mask,
        "seq_tokens": seq_tokens,
        "aac_dpc": aac_dpc,
        "aaindex_summary": aaindex_summary,
        "blosum62": blosum62,
        "fegs": fegs,
        "aaindex_norm": aaindex_norm,
        "toxipep_input_ids": toxipep_input_ids,
        "toxipep_atom_features": toxipep_atom_features,
        "atse_node_feats": atse_node_feats,
        "atse_bond_adj": atse_bond_adj,
    }
    if extra_arrays:
        payload.update(extra_arrays)
    return payload


def verify_seq_2d_npz(npz_path: Path, expected_n: int) -> Tuple[bool, int]:
    if not npz_path.is_file():
        return False, 0
    required_keys = (
        "peptide_ids",
        "sequences",
        "labels",
        "lengths",
        "cys_counts",
        "group_ids",
        "residue_mask",
        "seq_tokens",
        "aac_dpc",
        "aaindex_summary",
        "blosum62",
        "fegs",
        "aaindex_norm",
        "toxipep_input_ids",
        "toxipep_atom_features",
        "atse_node_feats",
        "atse_bond_adj",
    )
    try:
        with np.load(npz_path, allow_pickle=False) as z:
            for k in required_keys:
                if k not in z.files:
                    return False, 0
            if len(z["peptide_ids"]) != expected_n:
                return False, 0
            d_aa = int(z["aaindex_norm"].shape[-1])
            for fk in (
                "aac_dpc",
                "aaindex_summary",
                "blosum62",
                "fegs",
                "aaindex_norm",
                "toxipep_atom_features",
                "atse_node_feats",
            ):
                if not np.isfinite(z[fk]).all():
                    return False, 0
        return True, d_aa
    except Exception:
        return False, 0


def _dihedral_rad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1)
    if b1_norm <= 1e-10:
        return 0.0
    b1 = b1 / b1_norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) <= 1e-10 or np.linalg.norm(w) <= 1e-10:
        return 0.0
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return math.atan2(y, x)


def _virtual_cb(n_xyz: np.ndarray, ca_xyz: np.ndarray, c_xyz: np.ndarray) -> np.ndarray:
    """Jing et al. (ICLR 2021) tetrahedral virtual C-beta from backbone (N, CA, C)."""
    b = ca_xyz - n_xyz
    c = c_xyz - ca_xyz
    a = np.cross(b, c)
    return ca_xyz - 0.58273431 * a + 0.56802827 * b - 0.54067466 * c


def geometry_from_residue_atoms(
    sequence: str,
    residue_atoms: List[Dict[str, np.ndarray]],
    ca_plddts: List[float],
    max_len: int = MAX_SEQ_LEN,
) -> Dict[str, np.ndarray]:
    L = len(sequence)
    ca = np.zeros((max_len, 3), dtype=np.float32)
    n_arr = np.zeros((max_len, 3), dtype=np.float32)
    c_arr = np.zeros((max_len, 3), dtype=np.float32)
    o_arr = np.zeros((max_len, 3), dtype=np.float32)
    cb = np.zeros((max_len, 3), dtype=np.float32)
    cent = np.zeros((max_len, 3), dtype=np.float32)
    dih = np.zeros((max_len, 6), dtype=np.float32)
    plddt = np.zeros((max_len,), dtype=np.float32)

    for i in range(L):
        atoms = residue_atoms[i]
        for req in ("N", "CA", "C", "O"):
            if req not in atoms:
                raise ValueError(f"Missing backbone atom {req} at residue {i}")
        n_xyz = np.asarray(atoms["N"], dtype=np.float64)
        ca_xyz = np.asarray(atoms["CA"], dtype=np.float64)
        c_xyz = np.asarray(atoms["C"], dtype=np.float64)
        o_xyz = np.asarray(atoms["O"], dtype=np.float64)
        cb_xyz = np.asarray(atoms["CB"], dtype=np.float64) if "CB" in atoms else _virtual_cb(n_xyz, ca_xyz, c_xyz)
        all_pts = np.stack([np.asarray(v, dtype=np.float64) for v in atoms.values()], axis=0)

        n_arr[i] = n_xyz.astype(np.float32)
        ca[i] = ca_xyz.astype(np.float32)
        c_arr[i] = c_xyz.astype(np.float32)
        o_arr[i] = o_xyz.astype(np.float32)
        cb[i] = cb_xyz.astype(np.float32)
        cent[i] = all_pts.mean(axis=0).astype(np.float32)
        plddt[i] = float(ca_plddts[i])

    for i in range(L):
        if i >= 1:
            phi = _dihedral_rad(
                c_arr[i - 1].astype(np.float64),
                n_arr[i].astype(np.float64),
                ca[i].astype(np.float64),
                c_arr[i].astype(np.float64),
            )
            dih[i, 0] = math.sin(phi)
            dih[i, 1] = math.cos(phi)
        if i <= L - 2:
            psi = _dihedral_rad(
                n_arr[i].astype(np.float64),
                ca[i].astype(np.float64),
                c_arr[i].astype(np.float64),
                n_arr[i + 1].astype(np.float64),
            )
            omega = _dihedral_rad(
                ca[i].astype(np.float64),
                c_arr[i].astype(np.float64),
                n_arr[i + 1].astype(np.float64),
                ca[i + 1].astype(np.float64),
            )
            dih[i, 2] = math.sin(psi)
            dih[i, 3] = math.cos(psi)
            dih[i, 4] = math.sin(omega)
            dih[i, 5] = math.cos(omega)

    return {
        "ca_coords": ca,
        "n_coords": n_arr,
        "c_coords": c_arr,
        "o_coords": o_arr,
        "cb_coords": cb,
        "res_centroids": cent,
        "dihedrals_sincos": dih,
        "plddt": plddt,
    }


def parse_pdb_geometry(pdb_path: Path, expected_sequence: str) -> Dict[str, np.ndarray]:
    residues: Dict[Tuple[str, int, str], Dict[str, np.ndarray]] = {}
    ca_bfactor: Dict[Tuple[str, int, str], float] = {}
    aas: Dict[Tuple[str, int, str], str] = {}
    models = 0

    with Path(pdb_path).open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("MODEL "):
                models += 1
                if models > 1 and residues:
                    raise ValueError(f"Multiple PDB models in {pdb_path}")
                continue
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            altloc = line[16:17]
            if altloc not in (" ", ""):
                raise ValueError(f"Alternate conformer in {pdb_path}")
            name = line[12:16].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            if element in ("H", "D") or name.lstrip("0123456789").startswith(("H", "D")):
                continue
            resname = line[17:20].strip()
            if resname not in THREE_TO_ONE:
                raise ValueError(f"Unsupported residue {resname} in {pdb_path}")
            key = (line[21].strip(), int(line[22:26]), line[26].strip())
            if key not in residues:
                residues[key] = {}
                aas[key] = THREE_TO_ONE[resname]
            if name not in residues[key]:
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
                if not np.isfinite(xyz).all():
                    raise ValueError(f"Non-finite PDB coordinates in {pdb_path}")
                residues[key][name] = xyz
                if name == "CA":
                    bfac = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0
                    ca_bfactor[key] = bfac

    seq = "".join(aas.values())
    if seq != expected_sequence:
        raise ValueError(f"PDB sequence mismatch in {pdb_path}: expected len={len(expected_sequence)}, got len={len(seq)}")
    keys = list(residues.keys())
    return geometry_from_residue_atoms(
        expected_sequence,
        [residues[k] for k in keys],
        [ca_bfactor.get(k, 0.0) for k in keys],
        max_len=MAX_SEQ_LEN,
    )


def resolve_server_file(
    raw_path_str: str,
    peptide_id: str,
    kind: str,
    candidate_stage5_dirs: List[Path],
) -> Optional[Path]:
    if raw_path_str:
        direct = Path(raw_path_str)
        if direct.is_file():
            return direct

    rel_suffix = ""
    if raw_path_str.startswith(DEFAULT_SERVER_PREFIX + "/"):
        rel_suffix = raw_path_str[len(DEFAULT_SERVER_PREFIX) + 1 :]

    for s5_dir in candidate_stage5_dirs:
        if not s5_dir:
            continue
        base_root = s5_dir.parent if s5_dir.name == "stage5_full_20261103" else s5_dir
        if rel_suffix:
            relocated = base_root / rel_suffix
            if relocated.is_file():
                return relocated
        if kind == "esm":
            for cand in (
                s5_dir / "esm2" / f"{peptide_id}.npz",
                base_root / "stage5_full_20261103" / "esm2" / f"{peptide_id}.npz",
            ):
                if cand.is_file():
                    return cand
        elif kind == "pdb":
            for cand in (
                s5_dir / "samples" / peptide_id / "pdb" / f"{peptide_id}.pdb",
                s5_dir / "pdb" / f"{peptide_id}.pdb",
                base_root / "stage5_full_20261103" / "samples" / peptide_id / "pdb" / f"{peptide_id}.pdb",
            ):
                if cand.is_file():
                    return cand
        elif kind == "three_slot":
            for cand in (
                s5_dir / "samples" / peptide_id / "three_slot" / f"{peptide_id}.npz",
                s5_dir / "three_slot" / f"{peptide_id}.npz",
                base_root / "stage5_full_20261103" / "samples" / peptide_id / "three_slot" / f"{peptide_id}.npz",
            ):
                if cand.is_file():
                    return cand
    return None


def load_and_verify_esm_npz(
    esm_path: Path,
    expected_pid: str,
    expected_seq: str,
    expected_file_sha256: str = "",
) -> np.ndarray:
    if expected_file_sha256:
        actual_sha = sha256_file(esm_path)
        if actual_sha != expected_file_sha256:
            raise ValueError(
                f"ESM-2 file SHA-256 mismatch for {expected_pid} at {esm_path}: "
                f"expected {expected_file_sha256}, got {actual_sha}"
            )
    with np.load(esm_path, allow_pickle=False) as z:
        emb = z["embedding"].copy()
        pid = str(z["peptide_id"])
        seq = str(z["sequence"])
        model_name = str(z["esm_model"])
        meta = json.loads(str(z["metadata"]))
    if pid != expected_pid or seq != expected_seq:
        raise ValueError(f"ESM-2 identity mismatch for {expected_pid} in {esm_path}")
    if model_name != ESM_MODEL_NAME:
        raise ValueError(f"Unexpected ESM model {model_name} in {esm_path}")
    if meta.get("layer") != 33 or not meta.get("BOS_EOS_excluded"):
        raise ValueError(f"Invalid ESM-2 layer/BOS_EOS metadata in {esm_path}")
    if emb.shape != (len(expected_seq), ESM_DIM) or emb.dtype != np.float32 or not np.isfinite(emb).all():
        raise ValueError(
            f"Invalid ESM-2 embedding tensor shape/dtype/finiteness in {esm_path}: {emb.shape}, {emb.dtype}"
        )
    emb_sha = hashlib.sha256(emb.tobytes()).hexdigest()
    if "embedding_sha256" in meta and emb_sha != meta["embedding_sha256"]:
        raise ValueError(f"Internal embedding_sha256 mismatch for {expected_pid} in {esm_path}")
    return emb


def _verify_existing_hydrated_bundle(
    three_slot_npz: Path,
    three_d_npz: Path,
    esm_mean_npy: Path,
    expected_n: int,
) -> bool:
    if not (three_slot_npz.is_file() and three_d_npz.is_file() and esm_mean_npy.is_file()):
        return False
    try:
        esm_mean = np.load(esm_mean_npy, allow_pickle=False)
        if esm_mean.shape != (expected_n, ESM_DIM) or esm_mean.dtype != np.float32 or not np.isfinite(esm_mean).all():
            return False
        with np.load(three_slot_npz, allow_pickle=False) as zs:
            if len(zs["peptide_ids"]) != expected_n:
                return False
            for k, tail in FEATURE_SHAPES.items():
                arr = zs[k]
                if arr.shape != (expected_n, MAX_SEQ_LEN) + tail or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    return False
        with np.load(three_d_npz, allow_pickle=False) as zd:
            esm_paths = [str(p) for p in zd["esm_paths"]]
            if len(esm_paths) != expected_n or not all(Path(p).is_file() for p in esm_paths):
                return False
            if zd["ca_coords"].shape != (expected_n, MAX_SEQ_LEN, 3) or not np.isfinite(zd["ca_coords"]).all():
                return False
        return True
    except Exception:
        return False


def hydrate_cohort_server_bundle(
    pin_rows: List[dict],
    three_slot_npz: Path,
    three_d_npz: Path,
    esm_mean_npy: Path,
    candidate_stage5_dirs: List[Path],
    allow_local_placeholder: bool,
    cohort_label: str,
    force_recompute: bool = False,
) -> bool:
    N = len(pin_rows)
    if not force_recompute and _verify_existing_hydrated_bundle(three_slot_npz, three_d_npz, esm_mean_npy, N):
        print(
            f"[RESUME-SKIP] Verified {three_slot_npz.name}, {three_d_npz.name}, and {esm_mean_npy.name} (N={N}).",
            flush=True,
        )
        return True

    first = pin_rows[0]
    first_esm = resolve_server_file(first["esm_path"], first["peptide_id"], "esm", candidate_stage5_dirs)
    first_pdb = resolve_server_file(first["pdb_path"], first["peptide_id"], "pdb", candidate_stage5_dirs)

    if first_esm is None or first_pdb is None:
        if allow_local_placeholder:
            print(
                f"[LOCAL-STAGING] Server cache for {cohort_label} (N={N}) not mounted locally; "
                "--allow-local-placeholder enabled, deferring 3-slot/3D/ESM-2 hydration to offline GPU server.",
                flush=True,
            )
            return False
        raise FileNotFoundError(
            f"CRITICAL: Real server ESM-2 / ESMFold PDB cache not found for {cohort_label} (N={N})! "
            f"Checked {first['esm_path']} and candidate dirs {[str(d) for d in candidate_stage5_dirs]}. "
            "On the GPU server, ensure /home/zeng/peptiphys3d_lowresource_20261102/ is accessible "
            "or pass --server-stage5-dir / set PEPTIPHYS3D_STAGE5_DIR."
        )

    slot_arrays: Dict[str, np.ndarray] = {
        name: np.zeros((N, MAX_SEQ_LEN) + tail, dtype=np.float32) for name, tail in FEATURE_SHAPES.items()
    }
    ca_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    n_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    c_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    o_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    cb_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    res_centroids = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    dihedrals_sincos = np.zeros((N, MAX_SEQ_LEN, 6), dtype=np.float32)
    plddt = np.zeros((N, MAX_SEQ_LEN), dtype=np.float32)
    esm_mean = np.zeros((N, ESM_DIM), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int16)

    peptide_ids: List[str] = []
    resolved_esm_paths: List[str] = []
    resolved_pdb_paths: List[str] = []

    print(
        f"[HYDRATE] Verifying SHA-256 and hydrating 3-slot pharmacophores + 3D geometry + ESM-2 for {cohort_label} (N={N})...",
        flush=True,
    )
    for idx, r in enumerate(pin_rows):
        pid = r["peptide_id"]
        seq = r["sequence"]
        L = len(seq)
        if L < 1 or L > MAX_SEQ_LEN:
            raise ValueError(f"Sequence length {L} for {pid} outside [1, {MAX_SEQ_LEN}]")

        esm_p = resolve_server_file(r["esm_path"], pid, "esm", candidate_stage5_dirs)
        pdb_p = resolve_server_file(r["pdb_path"], pid, "pdb", candidate_stage5_dirs)
        if esm_p is None or pdb_p is None:
            raise FileNotFoundError(
                f"Missing server cache file for {cohort_label} #{idx} ({pid}): esm={esm_p}, pdb={pdb_p}"
            )

        if r.get("pdb_sha256"):
            actual_pdb_sha = sha256_file(pdb_p)
            if actual_pdb_sha != r["pdb_sha256"]:
                raise ValueError(
                    f"PDB SHA-256 mismatch for {pid} at {pdb_p}: expected {r['pdb_sha256']}, got {actual_pdb_sha}"
                )

        three_slot_p = resolve_server_file(r.get("three_slot_path", ""), pid, "three_slot", candidate_stage5_dirs)
        if three_slot_p is not None and r.get("three_slot_sha256"):
            actual_ts_sha = sha256_file(three_slot_p)
            if actual_ts_sha != r["three_slot_sha256"]:
                raise ValueError(
                    f"three_slot SHA-256 mismatch for {pid} at {three_slot_p}: "
                    f"expected {r['three_slot_sha256']}, got {actual_ts_sha}"
                )

        emb = load_and_verify_esm_npz(
            esm_p,
            expected_pid=pid,
            expected_seq=seq,
            expected_file_sha256=r.get("esm_sha256", ""),
        )
        slot_unpadded = parse_pdb_to_3slot_features(pdb_p, expected_sequence=seq)
        check_bundle = {k: slot_unpadded[k] for k in FEATURE_SHAPES}
        check_bundle["esm_emb"] = emb
        validate_features(check_bundle, L, ESM_DIM)

        geom = parse_pdb_geometry(pdb_p, expected_sequence=seq)

        for k in FEATURE_SHAPES:
            slot_arrays[k][idx, :L] = slot_unpadded[k]
        ca_coords[idx] = geom["ca_coords"]
        n_coords[idx] = geom["n_coords"]
        c_coords[idx] = geom["c_coords"]
        o_coords[idx] = geom["o_coords"]
        cb_coords[idx] = geom["cb_coords"]
        res_centroids[idx] = geom["res_centroids"]
        dihedrals_sincos[idx] = geom["dihedrals_sincos"]
        plddt[idx] = geom["plddt"]
        esm_mean[idx] = emb.mean(axis=0, dtype=np.float64).astype(np.float32)
        lengths[idx] = L

        peptide_ids.append(pid)
        resolved_esm_paths.append(str(esm_p.resolve()))
        resolved_pdb_paths.append(str(pdb_p.resolve()))

    np.savez_compressed(
        three_slot_npz,
        peptide_ids=np.asarray(peptide_ids, dtype="<U80"),
        lengths=lengths,
        schema_version=np.asarray(SCHEMA_VERSION),
        exposure_method=np.asarray(EXPOSURE_METHOD),
        **slot_arrays,
    )
    np.savez_compressed(
        three_d_npz,
        peptide_ids=np.asarray(peptide_ids, dtype="<U80"),
        lengths=lengths,
        ca_coords=ca_coords,
        n_coords=n_coords,
        c_coords=c_coords,
        o_coords=o_coords,
        cb_coords=cb_coords,
        res_centroids=res_centroids,
        dihedrals_sincos=dihedrals_sincos,
        plddt=plddt,
        esm_paths=np.asarray(resolved_esm_paths, dtype="<U260"),
        pdb_paths=np.asarray(resolved_pdb_paths, dtype="<U260"),
    )
    np.save(esm_mean_npy, esm_mean)
    print(f"[HYDRATE] Completed 100% SHA-256 & validate_features hydration for {cohort_label} (N={N}).", flush=True)
    return True


def build_splits_json(cohort_rows: List[dict], split_rows: List[dict], outer_rows: List[dict]) -> dict:
    if len(cohort_rows) != 3850:
        raise ValueError(f"Expected 3850 cohort rows, got {len(cohort_rows)}")
    if len(split_rows) != 19250:
        raise ValueError(f"Expected 19250 split_manifest_3850 rows, got {len(split_rows)}")
    if len(outer_rows) != 3850:
        raise ValueError(f"Expected 3850 outer_test_manifest rows, got {len(outer_rows)}")

    pid_to_idx = {r["peptide_id"]: i for i, r in enumerate(cohort_rows)}
    outer_sens_map: Dict[Tuple[int, str], int] = {}
    for r in outer_rows:
        outer_sens_map[(int(r["outer_fold"]), r["peptide_id"])] = int(r["sensitivity_keep"])

    folds_out: Dict[str, dict] = {}
    total_val = 0
    total_test = 0
    total_test_sens = 0

    for fold_num in range(1, 6):
        f_str = str(fold_num)
        f_rows = [r for r in split_rows if int(r["outer_fold"]) == fold_num]
        if len(f_rows) != 3850:
            raise ValueError(f"Fold {f_str} has {len(f_rows)} split rows instead of 3850")
        role_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
        role_groups: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

        for r in f_rows:
            pid = r["peptide_id"]
            idx = pid_to_idx[pid]
            if cohort_rows[idx]["sequence"] != r["sequence"] or int(cohort_rows[idx]["label"]) != int(r["label"]):
                raise ValueError(f"Cohort vs split manifest mismatch for {pid} in fold {f_str}")
            role = r["role"]
            role_indices[role].append(idx)
            role_groups[role].add(r["group_id"])

        for r1, r2 in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = role_groups[r1] & role_groups[r2]
            if overlap:
                raise ValueError(f"Homology group leakage in fold {f_str} between {r1} and {r2}: {len(overlap)} groups")

        train_sorted = sorted(role_indices["train"])
        val_sorted = sorted(role_indices["val"])
        test_sorted = sorted(role_indices["test"])
        sens_mask = [outer_sens_map[(fold_num, cohort_rows[idx]["peptide_id"])] for idx in test_sorted]
        sens_indices = [idx for idx, keep in zip(test_sorted, sens_mask) if keep == 1]

        total_val += len(val_sorted)
        total_test += len(test_sorted)
        total_test_sens += len(sens_indices)

        folds_out[f_str] = {
            "train": train_sorted,
            "val": val_sorted,
            "test": test_sorted,
            "test_sensitivity": sens_indices,
            "test_sensitivity_keep_mask": sens_mask,
            "counts": {
                "train": len(train_sorted),
                "val": len(val_sorted),
                "test": len(test_sorted),
                "test_sensitivity": len(sens_indices),
            },
        }

    if total_val != 3082 or total_test != 3850 or total_test_sens != 3774:
        raise ValueError(
            f"Unexpected split totals: val={total_val} (expected 3082), "
            f"test={total_test} (expected 3850), test_sens={total_test_sens} (expected 3774)"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "total_peptides": 3850,
        "split_manifest_rows": 19250,
        "val_total_per_seed": total_val,
        "outer_test_full_n": total_test,
        "outer_test_sensitivity_n": total_test_sens,
        "folds": folds_out,
    }


def _format_hemolysis_records(hemo_records: List[dict]) -> List[dict]:
    out = []
    for r in hemo_records:
        m50 = float(r["measurements"]["50"])
        m150 = float(r["measurements"]["150"])
        m250 = float(r["measurements"]["250"])
        dose_auc = (0.5 * (m50 + m150) * 100.0 + 0.5 * (m150 + m250) * 100.0) / 200.0
        out.append({
            "peptide_id": r["peptide_id"],
            "sequence": r["sequence"],
            "component": r["component"],
            "measurements": {"50": m50, "150": m150, "250": m250},
            "dose_auc": float(dose_auc),
        })
    return out


def prepare_full_mode(
    data_dir: Path,
    script_dir: Path,
    server_stage5_dir: str = "",
    allow_local_placeholder: bool = False,
    force_recompute: bool = False,
) -> dict:
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    cohort_csv = raw_dir / "cohort_3850.csv"
    split_csv = raw_dir / "split_manifest_3850.csv"
    outer_csv = raw_dir / "outer_test_manifest.csv"
    hemo_json = raw_dir / "hemolysis32.json"
    aaindex_csv = raw_dir / "aaindex1.csv"
    pins_csv = raw_dir / "server_cache_pins_3850.csv"
    hemo_pins_json = raw_dir / "hemolysis32_server_pins.json"

    for req in (cohort_csv, split_csv, outer_csv, hemo_json, aaindex_csv, pins_csv, hemo_pins_json):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required raw benchmark file: {req}")

    cohort_rows = read_csv_rows(cohort_csv)
    split_rows = read_csv_rows(split_csv)
    outer_rows = read_csv_rows(outer_csv)
    hemo_records = json.loads(hemo_json.read_text(encoding="utf-8"))
    pin_rows = read_csv_rows(pins_csv)
    hemo_pins = json.loads(hemo_pins_json.read_text(encoding="utf-8"))

    if len(cohort_rows) != 3850 or len(pin_rows) != 3850:
        raise ValueError(f"Expected 3850 cohort/pin rows, got {len(cohort_rows)} / {len(pin_rows)}")
    if len(hemo_records) != 32 or len(hemo_pins) != 32:
        raise ValueError(f"Expected 32 Hemolysis-32 rows/pins, got {len(hemo_records)} / {len(hemo_pins)}")
    if [r["peptide_id"] for r in cohort_rows] != [r["peptide_id"] for r in pin_rows]:
        raise ValueError("cohort_3850.csv and server_cache_pins_3850.csv peptide ordering mismatch")
    if [r["peptide_id"] for r in hemo_records] != [r["peptide_id"] for r in hemo_pins]:
        raise ValueError("hemolysis32.json and hemolysis32_server_pins.json peptide ordering mismatch")

    seq_2d_npz = proc_dir / "baselines_seq_2d_3850.npz"
    hemo_seq_2d_npz = proc_dir / "hemolysis32_seq_2d.npz"
    toxipep_pkg_dir = script_dir / "official_toxipep"

    ok_main, d_aa = verify_seq_2d_npz(seq_2d_npz, expected_n=3850)
    if ok_main and not force_recompute:
        print(
            f"[RESUME-SKIP] Verified baselines_seq_2d_3850.npz (N=3850, D_aaindex={d_aa}) — reusing pre-staged features.",
            flush=True,
        )
    else:
        print(
            "[EXTRACT] Computing 100% untruncated sequence, AAindex1, 578-D FEGS & RDKit 2D features for N=3850...",
            flush=True,
        )
        aa_desc, aa_mat = load_aaindex1_table(aaindex_csv)
        d_aa = int(aa_mat.shape[0])
        main_bundle = build_seq_2d_bundle(cohort_rows, aa_desc, aa_mat, toxipep_pkg_dir)
        np.savez_compressed(seq_2d_npz, **main_bundle)
        ok_main, _ = verify_seq_2d_npz(seq_2d_npz, expected_n=3850)
        if not ok_main:
            raise RuntimeError("Post-save verification failed for baselines_seq_2d_3850.npz")

    ok_hemo, _ = verify_seq_2d_npz(hemo_seq_2d_npz, expected_n=32)
    if ok_hemo and not force_recompute:
        print("[RESUME-SKIP] Verified hemolysis32_seq_2d.npz (N=32) — reusing pre-staged features.", flush=True)
    else:
        print(
            "[EXTRACT] Computing sequence, AAindex1, 578-D FEGS & RDKit 2D features for Hemolysis-32 (N=32)...",
            flush=True,
        )
        aa_desc, aa_mat = load_aaindex1_table(aaindex_csv)
        h50 = np.asarray([float(r["measurements"]["50"]) for r in hemo_records], dtype=np.float32)
        h150 = np.asarray([float(r["measurements"]["150"]) for r in hemo_records], dtype=np.float32)
        h250 = np.asarray([float(r["measurements"]["250"]) for r in hemo_records], dtype=np.float32)
        h_auc = (0.5 * (h50 + h150) * 100.0 + 0.5 * (h150 + h250) * 100.0) / 200.0
        hemo_bundle = build_seq_2d_bundle(
            hemo_records,
            aa_desc,
            aa_mat,
            toxipep_pkg_dir,
            extra_arrays={
                "hemolysis_50uM": h50,
                "hemolysis_150uM": h150,
                "hemolysis_250uM": h250,
                "hemolysis_auc": h_auc.astype(np.float32),
            },
        )
        np.savez_compressed(hemo_seq_2d_npz, **hemo_bundle)
        ok_hemo, _ = verify_seq_2d_npz(hemo_seq_2d_npz, expected_n=32)
        if not ok_hemo:
            raise RuntimeError("Post-save verification failed for hemolysis32_seq_2d.npz")

    splits_payload = build_splits_json(cohort_rows, split_rows, outer_rows)
    splits_path = proc_dir / "splits_3850.json"
    atomic_write_json(splits_path, splits_payload)

    env_stage5 = os.environ.get("PEPTIPHYS3D_STAGE5_DIR", "") or os.environ.get("PEPTIPHYS3D_SERVER_ROOT", "")
    candidate_dirs: List[Path] = []
    for raw_cand in (
        server_stage5_dir,
        env_stage5,
        f"{DEFAULT_SERVER_PREFIX}/stage5_full_20261103",
        str((script_dir / "../stage5_full_20261103").resolve()),
        str((script_dir / "../../stage5_full_20261103").resolve()),
    ):
        if raw_cand:
            candidate_dirs.append(Path(raw_cand))

    main_3slot_npz = proc_dir / "server_3slot_hydrated_3850.npz"
    main_3d_npz = proc_dir / "server_3d_hydrated_3850.npz"
    main_esm_mean_npy = proc_dir / "server_esm_mean_3850.npy"

    main_hydrated_ok = hydrate_cohort_server_bundle(
        pin_rows=pin_rows,
        three_slot_npz=main_3slot_npz,
        three_d_npz=main_3d_npz,
        esm_mean_npy=main_esm_mean_npy,
        candidate_stage5_dirs=candidate_dirs,
        allow_local_placeholder=allow_local_placeholder,
        cohort_label="peptitox_3850",
        force_recompute=force_recompute,
    )

    hemo_3slot_npz = proc_dir / "hemolysis32_3slot_hydrated.npz"
    hemo_3d_npz = proc_dir / "hemolysis32_3d_hydrated.npz"
    hemo_esm_mean_npy = proc_dir / "hemolysis32_esm_mean.npy"

    hemo_hydrated_ok = hydrate_cohort_server_bundle(
        pin_rows=hemo_pins,
        three_slot_npz=hemo_3slot_npz,
        three_d_npz=hemo_3d_npz,
        esm_mean_npy=hemo_esm_mean_npy,
        candidate_stage5_dirs=candidate_dirs,
        allow_local_placeholder=allow_local_placeholder,
        cohort_label="hemolysis_32",
        force_recompute=force_recompute,
    )

    with np.load(seq_2d_npz, allow_pickle=False) as zm:
        labels_np = zm["labels"].astype(np.int64)
        lengths_np = zm["lengths"].astype(np.int64)
        cys_np = zm["cys_counts"].astype(np.int64)
        seq_tokens_np = zm["seq_tokens"].astype(np.int64)
        res_mask_np = zm["residue_mask"].astype(bool)

    toxic_pos = int((labels_np == 1).sum())
    nontoxic_neg = int((labels_np == 0).sum())

    files_entry = {
        "pt_file": "peptitox_3850.pt",
        "seq_2d_npz": "baselines_seq_2d_3850.npz",
        "hemolysis32_seq_2d_npz": "hemolysis32_seq_2d.npz",
        "splits_json": "splits_3850.json",
        "server_3slot_hydrated_npz": "server_3slot_hydrated_3850.npz" if main_hydrated_ok else None,
        "server_3d_hydrated_npz": "server_3d_hydrated_3850.npz" if main_hydrated_ok else None,
        "server_esm_mean_npy": "server_esm_mean_3850.npy" if main_hydrated_ok else None,
        "hemolysis32_3slot_hydrated_npz": "hemolysis32_3slot_hydrated.npz" if hemo_hydrated_ok else None,
        "hemolysis32_3d_hydrated_npz": "hemolysis32_3d_hydrated.npz" if hemo_hydrated_ok else None,
        "hemolysis32_esm_mean_npy": "hemolysis32_esm_mean.npy" if hemo_hydrated_ok else None,
    }

    pt_path = proc_dir / "peptitox_3850.pt"
    pt_payload = {
        "schema_version": SCHEMA_VERSION,
        "exposure_method": EXPOSURE_METHOD,
        "mode": "full",
        "total_peptides": 3850,
        "toxic_positive": toxic_pos,
        "nontoxic_negative": nontoxic_neg,
        "max_seq_len": MAX_SEQ_LEN,
        "aaindex_dim": d_aa,
        "esm_model": ESM_MODEL_NAME,
        "esm_dim": ESM_DIM,
        "peptide_ids": [r["peptide_id"] for r in cohort_rows],
        "sequences": [r["sequence"] for r in cohort_rows],
        "group_ids": [r["group_id"] for r in cohort_rows],
        "labels": _to_tensor(labels_np, "long"),
        "lengths": _to_tensor(lengths_np, "long"),
        "cys_counts": _to_tensor(cys_np, "long"),
        "seq_tokens": _to_tensor(seq_tokens_np, "long"),
        "residue_mask": _to_tensor(res_mask_np, "bool"),
        "splits": splits_payload,
        "hemolysis32_records": _format_hemolysis_records(hemo_records),
        "seq_2d_ready": True,
        "server_3d_esm_hydrated": bool(main_hydrated_ok),
        "server_3slot_hydrated": bool(main_hydrated_ok),
        "hemolysis32_3d_esm_hydrated": bool(hemo_hydrated_ok),
        "hemolysis32_3slot_hydrated": bool(hemo_hydrated_ok),
        "files": files_entry,
    }
    save_pt_payload(pt_payload, pt_path)

    artifact_hashes = {
        "peptitox_3850.pt": sha256_file(pt_path),
        "baselines_seq_2d_3850.npz": sha256_file(seq_2d_npz),
        "hemolysis32_seq_2d.npz": sha256_file(hemo_seq_2d_npz),
        "splits_3850.json": sha256_file(splits_path),
    }
    if main_hydrated_ok:
        artifact_hashes["server_3slot_hydrated_3850.npz"] = sha256_file(main_3slot_npz)
        artifact_hashes["server_3d_hydrated_3850.npz"] = sha256_file(main_3d_npz)
        artifact_hashes["server_esm_mean_3850.npy"] = sha256_file(main_esm_mean_npy)
    if hemo_hydrated_ok:
        artifact_hashes["hemolysis32_3slot_hydrated.npz"] = sha256_file(hemo_3slot_npz)
        artifact_hashes["hemolysis32_3d_hydrated.npz"] = sha256_file(hemo_3d_npz)
        artifact_hashes["hemolysis32_esm_mean.npy"] = sha256_file(hemo_esm_mean_npy)

    manifest = {
        "mode": "full",
        "schema_version": SCHEMA_VERSION,
        "exposure_method": EXPOSURE_METHOD,
        "total_peptides": 3850,
        "toxic_positive": toxic_pos,
        "nontoxic_negative": nontoxic_neg,
        "hemolysis32_peptides": 32,
        "split_manifest_rows": 19250,
        "outer_folds": [1, 2, 3, 4, 5],
        "max_seq_len": MAX_SEQ_LEN,
        "aaindex_dim": d_aa,
        "esm_model": ESM_MODEL_NAME,
        "esm_dim": ESM_DIM,
        "seq_2d_ready": True,
        "server_3d_esm_hydrated": bool(main_hydrated_ok),
        "server_3slot_hydrated": bool(main_hydrated_ok),
        "hemolysis32_3d_esm_hydrated": bool(hemo_hydrated_ok),
        "hemolysis32_3slot_hydrated": bool(hemo_hydrated_ok),
        "files": files_entry,
        "artifact_sha256": artifact_hashes,
        "datasets": [
            {
                "dataset_name": "peptitox_3850",
                "file": "peptitox_3850.pt",
                "tensor_compounds": 3850,
                "tensor_proteins": 3850,
                "tensor_interactions": 3850,
                "table1_compounds": 3850,
                "table1_proteins": 3850,
                "table1_active": toxic_pos,
                "table1_inactive": nontoxic_neg,
                "folds": 5,
                "max_length": MAX_SEQ_LEN,
                "hemolysis_diagnostic_peptides": 32,
            }
        ],
    }
    atomic_write_json(proc_dir / "dataset_manifest.json", manifest)
    return manifest


def build_synthetic_full_heavy_atoms(
    sequence: str,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, float]], List[float]]:
    turn_rad = math.radians(100.0)
    residue_coords: List[Dict[str, np.ndarray]] = []
    residue_plddts: List[Dict[str, float]] = []
    ca_plddts: List[float] = []

    for i, aa in enumerate(sequence):
        theta = i * turn_rad
        e1 = np.array([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
        e2 = np.array([-math.sin(theta), math.cos(theta), 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ca = np.array([2.3 * math.cos(theta), 2.3 * math.sin(theta), 1.5 * i], dtype=np.float64)

        n_pos = ca - 0.92 * e2 - 0.52 * e3 + 0.18 * e1
        c_pos = ca + 0.94 * e2 + 0.55 * e3 + 0.14 * e1
        o_pos = c_pos + 0.35 * e1 + 0.25 * e2 + 1.15 * e3

        atoms: Dict[str, np.ndarray] = {"N": n_pos, "CA": ca, "C": c_pos, "O": o_pos}
        base_conf = 84.0 - 0.12 * (i % 15)
        confs: Dict[str, float] = {
            "N": base_conf,
            "CA": base_conf + 1.5,
            "C": base_conf + 0.8,
            "O": base_conf - 0.5,
        }

        sidechain_names = AA_SLOT_ATOMS[aa][1] + AA_SLOT_ATOMS[aa][2]
        for m, name in enumerate(sidechain_names):
            r_dist = 1.52 + 0.85 * m
            ang = 0.65 * (m + 1)
            atoms[name] = (
                ca
                + r_dist * e1
                + (0.55 * math.sin(ang)) * e2
                + (0.55 * math.cos(ang) - 0.35) * e3
            )
            confs[name] = max(72.0, base_conf - 1.5 * (m + 1))

        residue_coords.append(atoms)
        residue_plddts.append(confs)
        ca_plddts.append(confs["CA"])

    return residue_coords, residue_plddts, ca_plddts


def _build_dry_run_seq_2d_pure_numpy(
    records: List[dict],
    d_aa: int = 553,
    seed: int = 20261113,
) -> Dict[str, np.ndarray]:
    N = len(records)
    rng = np.random.default_rng(seed)
    peptide_ids = np.asarray([r["peptide_id"] for r in records], dtype="<U80")
    sequences = np.asarray([r["sequence"] for r in records], dtype="<U50")
    labels = np.asarray([int(r.get("label", -1)) for r in records], dtype=np.int8)
    lengths = np.asarray([len(r["sequence"]) for r in records], dtype=np.int16)
    cys_counts = np.asarray([r["sequence"].count("C") for r in records], dtype=np.int16)
    group_ids = np.asarray([r.get("group_id", r.get("component", "")) for r in records], dtype="<U80")

    residue_mask = np.zeros((N, MAX_SEQ_LEN), dtype=np.bool_)
    seq_tokens = np.zeros((N, MAX_SEQ_LEN), dtype=np.int16)
    aac_dpc = np.zeros((N, 420), dtype=np.float32)
    aaindex_summary = rng.normal(0.0, 1.0, size=(N, 40)).astype(np.float32)
    blosum62 = np.zeros((N, MAX_SEQ_LEN, 20), dtype=np.float16)
    fegs = rng.uniform(0.05, 0.95, size=(N, 578)).astype(np.float32)
    aaindex_norm = np.zeros((N, MAX_SEQ_LEN, d_aa), dtype=np.float16)
    toxipep_input_ids = np.zeros((N, TOXIPEP_MAX_LEN), dtype=np.int16)
    toxipep_atom_features = np.zeros((N, MAX_SEQ_LEN, 15, 21), dtype=np.float16)
    atse_node_feats = np.zeros((N, MAX_SEQ_LEN, 32), dtype=np.float16)
    atse_bond_adj = np.zeros((N, MAX_SEQ_LEN, MAX_SEQ_LEN), dtype=np.uint8)

    for idx, r in enumerate(records):
        seq = r["sequence"]
        L = len(seq)
        aa_idxs = np.asarray([AA_TO_IDX[ch] for ch in seq], dtype=np.int64)
        sig = 0.25 if int(r.get("label", 0)) == 1 else -0.25
        residue_mask[idx, :L] = True
        seq_tokens[idx, :L] = (aa_idxs + 1).astype(np.int16)
        aac_dpc[idx] = compute_aac_dpc_420(seq)
        blosum62[idx, :L] = BLOSUM62_MATRIX[aa_idxs].astype(np.float16)
        aaindex_norm[idx, :L] = np.clip(rng.uniform(0.0, 1.0, size=(L, d_aa)) + 0.1 * sig, 0.0, 1.0).astype(np.float16)
        toxipep_input_ids[idx, 0] = 1
        toxipep_input_ids[idx, 1 : L + 1] = (aa_idxs + 3).astype(np.int16)
        toxipep_atom_features[idx, :L] = np.clip(rng.uniform(0.0, 0.6, size=(L, 15, 21)) + 0.05 * sig, 0.0, 1.0).astype(
            np.float16
        )
        atse_node_feats[idx, :L] = (rng.normal(0.0, 0.5, size=(L, 32)) + sig).astype(np.float16)
        cys_pos = [pos for pos, ch in enumerate(seq) if ch == "C"]
        for i in range(L):
            atse_bond_adj[idx, i, i] = 1
            if i + 1 < L:
                atse_bond_adj[idx, i, i + 1] = 2
                atse_bond_adj[idx, i + 1, i] = 2
        if len(cys_pos) >= 2:
            for p1 in cys_pos:
                for p2 in cys_pos:
                    if abs(p1 - p2) >= 2 and atse_bond_adj[idx, p1, p2] == 0:
                        atse_bond_adj[idx, p1, p2] = 3

    return {
        "peptide_ids": peptide_ids,
        "sequences": sequences,
        "labels": labels,
        "lengths": lengths,
        "cys_counts": cys_counts,
        "group_ids": group_ids,
        "residue_mask": residue_mask,
        "seq_tokens": seq_tokens,
        "aac_dpc": aac_dpc,
        "aaindex_summary": aaindex_summary,
        "blosum62": blosum62,
        "fegs": fegs,
        "aaindex_norm": aaindex_norm,
        "toxipep_input_ids": toxipep_input_ids,
        "toxipep_atom_features": toxipep_atom_features,
        "atse_node_feats": atse_node_feats,
        "atse_bond_adj": atse_bond_adj,
    }


def _populate_synthetic_3slot_and_3d(
    records: List[dict],
    esm_dir: Path,
    three_slot_npz: Path,
    three_d_npz: Path,
    esm_mean_npy: Path,
    seed_base: int,
) -> None:
    N = len(records)
    slot_arrays: Dict[str, np.ndarray] = {
        name: np.zeros((N, MAX_SEQ_LEN) + tail, dtype=np.float32) for name, tail in FEATURE_SHAPES.items()
    }
    ca_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    n_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    c_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    o_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    cb_coords = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    res_centroids = np.zeros((N, MAX_SEQ_LEN, 3), dtype=np.float32)
    dihedrals_sincos = np.zeros((N, MAX_SEQ_LEN, 6), dtype=np.float32)
    plddt = np.zeros((N, MAX_SEQ_LEN), dtype=np.float32)
    esm_mean = np.zeros((N, ESM_DIM), dtype=np.float32)
    lengths = np.zeros((N,), dtype=np.int16)
    esm_paths: List[str] = []

    for idx, r in enumerate(records):
        pid = r["peptide_id"]
        seq = r["sequence"]
        L = len(seq)
        res_coords, res_plddt, ca_plddt = build_synthetic_full_heavy_atoms(seq)
        slot_unpadded = extract_3slot_pharmacophore_from_residues(seq, res_coords, res_plddt)
        geom = geometry_from_residue_atoms(seq, res_coords, ca_plddt, max_len=MAX_SEQ_LEN)

        rng = np.random.default_rng(seed_base + idx)
        signal = 0.25 if int(r.get("label", idx % 2)) == 1 else -0.25
        emb = (rng.normal(0.0, 0.5, size=(L, ESM_DIM)) + signal).astype(np.float32)

        check_bundle = {k: slot_unpadded[k] for k in FEATURE_SHAPES}
        check_bundle["esm_emb"] = emb
        validate_features(check_bundle, L, ESM_DIM)

        for k in FEATURE_SHAPES:
            slot_arrays[k][idx, :L] = slot_unpadded[k]
        ca_coords[idx] = geom["ca_coords"]
        n_coords[idx] = geom["n_coords"]
        c_coords[idx] = geom["c_coords"]
        o_coords[idx] = geom["o_coords"]
        cb_coords[idx] = geom["cb_coords"]
        res_centroids[idx] = geom["res_centroids"]
        dihedrals_sincos[idx] = geom["dihedrals_sincos"]
        plddt[idx] = geom["plddt"]
        esm_mean[idx] = emb.mean(axis=0, dtype=np.float64).astype(np.float32)
        lengths[idx] = L

        emb_sha = hashlib.sha256(emb.tobytes()).hexdigest()
        meta = {
            "dataset_kind": "synthetic_dry_run",
            "model": ESM_MODEL_NAME,
            "layer": 33,
            "BOS_EOS_excluded": True,
            "positions_1based": list(range(1, L + 1)),
            "embedding_sha256": emb_sha,
        }
        ep = esm_dir / f"{pid}.npz"
        np.savez_compressed(
            ep,
            embedding=emb,
            peptide_id=pid,
            sequence=seq,
            esm_model=ESM_MODEL_NAME,
            metadata=json.dumps(meta),
        )
        esm_paths.append(str(ep.resolve()))

    np.savez_compressed(
        three_slot_npz,
        peptide_ids=np.asarray([r["peptide_id"] for r in records], dtype="<U80"),
        lengths=lengths,
        schema_version=np.asarray(SCHEMA_VERSION),
        exposure_method=np.asarray(EXPOSURE_METHOD),
        **slot_arrays,
    )
    np.savez_compressed(
        three_d_npz,
        peptide_ids=np.asarray([r["peptide_id"] for r in records], dtype="<U80"),
        lengths=lengths,
        ca_coords=ca_coords,
        n_coords=n_coords,
        c_coords=c_coords,
        o_coords=o_coords,
        cb_coords=cb_coords,
        res_centroids=res_centroids,
        dihedrals_sincos=dihedrals_sincos,
        plddt=plddt,
        esm_paths=np.asarray(esm_paths, dtype="<U260"),
        pdb_paths=np.asarray(["" for _ in range(N)], dtype="<U260"),
    )
    np.save(esm_mean_npy, esm_mean)


def prepare_dry_run_mode(data_dir: Path, script_dir: Path) -> dict:
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    esm_dir = proc_dir / "esm2"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    esm_dir.mkdir(parents=True, exist_ok=True)

    cys_pos_seqs = [
        "YCSDDSQPCSHFYDCCKWSCNNGYCP",
        "DANSFCQLPAVVGRCRGRFPRYYYN",
        "PCFCGKTVGIYWFALYSCPGGYGYT",
        "QWCQPGYAYNPVLGICTITLSRIEH",
        "DDCRPEAAYCEYNEQCCIDKCCQAS",
        "TCSRPGHRCRLDFHCCGVMCCQGNR",
        "SDGRNAASDAKAFPRIAPIVRDECC",
        "DCQDSGVVCGFPKPEPHCCSGWCLF",
        "SSLHCGDDPWCPTGCCENEDCDIGC",
        "ACKKLFKKILKYLAGPACKKLFKKC",
    ]
    cys_neg_seqs = [
        "ACGSGAGSGSGCAGSGAGSGSGCAA",
        "TCNSPKVGLDSDAELVRCAGGSTVA",
        "GCTVAACNSPKVGLDSDAELVRCGA",
        "SCGGLMKIGAKLLPSVIGLFKKKCA",
        "VCSLIPHAINAVSALVHHFCGGSAA",
        "MCGFGVLKPAMQGYPGLVLPRCGAA",
        "LCGIGKFLHSAKKFGKAFVGEIMCA",
        "ICGDFFRKSKEKIGKEFKRIVQRCA",
        "NCGAAALRQIWARKFLPVPWLLCGA",
        "QCGASLLPSIFVPLVGLVFPAVACA",
    ]
    nocys_pos_seqs = [
        "NWRKILGKIAKVAAGLLGSMLAGYQV",
        "DNWWPKPPHQGPRPPRPRPKP",
        "GIGKFLHSAKKFGKAFVGEIMNS",
        "LLGDFFRKSKEKIGKEFKRIVQRIK",
        "FLGGLMKIGAKLLPSVIGLFKKKQ",
        "KKLFKKILKYLAGPAKKLFKKILKY",
        "KWKLFKKIEKVGQNIRDGIIKAGPA",
        "RWRWRWFKFLHSAKKFGKAFVGEIM",
        "KLAKLAKKLAKLAKGIGKFLHSAKK",
        "GLFDIIKKIAESFGLFDIIKKIAES",
    ]
    nocys_neg_seqs = [
        "TRRFDDVLDEVKGFFEVH",
        "MAASLLPSIFVPLVGLVFPAVAMAS",
        "FLSLIPHAINAVSALVHHF",
        "ARTGFGVLKPAMQGYPGLVLPR",
        "KDWEHLKDWEHLKDWEHLKDEL",
        "SGSGSGAVAVVGQATQIAKSGSGSA",
        "DADADAEAEAELKLKLKAGAGAGAA",
        "QTQTQTPAPAPVSVSVSLGLGLGAA",
        "ELELELNTNTNVHVHVHPGPGPGAA",
        "HMHMHMYAYAYSTSTSTGFGFGFAA",
    ]

    dry_records: List[dict] = []
    for g in range(10):
        quad = [
            (cys_pos_seqs[g], 1),
            (cys_neg_seqs[g], 0),
            (nocys_pos_seqs[g], 1),
            (nocys_neg_seqs[g], 0),
        ]
        for sub_i, (seq, lbl) in enumerate(quad):
            idx = g * 4 + sub_i
            dry_records.append({
                "peptide_id": f"DRY_PEPTIDE_{idx:03d}",
                "sequence": seq,
                "label": lbl,
                "group_id": f"DRY_GROUP_{g:02d}",
            })

    hemo_dry_records: List[dict] = []
    for i in range(10):
        seq = (nocys_pos_seqs[i][:24] if i % 2 == 0 else nocys_neg_seqs[i][:22])
        m50 = float(10.0 + 7.5 * i)
        m150 = float(22.0 + 8.0 * i)
        m250 = float(34.0 + 8.2 * i)
        hemo_dry_records.append({
            "peptide_id": f"DRY_HEMO_{i:02d}",
            "sequence": seq,
            "label": -1,
            "component": f"DRY_LEV08_COMP_{i // 2:02d}",
            "measurements": {"50": m50, "150": m150, "250": m250},
        })

    d_aa = 553
    main_seq_2d = _build_dry_run_seq_2d_pure_numpy(dry_records, d_aa=d_aa, seed=20261113)
    hemo_seq_2d = _build_dry_run_seq_2d_pure_numpy(hemo_dry_records, d_aa=d_aa, seed=20261114)
    h50 = np.asarray([r["measurements"]["50"] for r in hemo_dry_records], dtype=np.float32)
    h150 = np.asarray([r["measurements"]["150"] for r in hemo_dry_records], dtype=np.float32)
    h250 = np.asarray([r["measurements"]["250"] for r in hemo_dry_records], dtype=np.float32)
    h_auc = (0.5 * (h50 + h150) * 100.0 + 0.5 * (h150 + h250) * 100.0) / 200.0
    hemo_seq_2d["hemolysis_50uM"] = h50
    hemo_seq_2d["hemolysis_150uM"] = h150
    hemo_seq_2d["hemolysis_250uM"] = h250
    hemo_seq_2d["hemolysis_auc"] = h_auc.astype(np.float32)

    seq_2d_npz = proc_dir / "baselines_seq_2d_3850.npz"
    hemo_seq_2d_npz = proc_dir / "hemolysis32_seq_2d.npz"
    np.savez_compressed(seq_2d_npz, **main_seq_2d)
    np.savez_compressed(hemo_seq_2d_npz, **hemo_seq_2d)

    main_3slot_npz = proc_dir / "server_3slot_hydrated_3850.npz"
    main_3d_npz = proc_dir / "server_3d_hydrated_3850.npz"
    main_esm_mean_npy = proc_dir / "server_esm_mean_3850.npy"
    _populate_synthetic_3slot_and_3d(
        dry_records, esm_dir, main_3slot_npz, main_3d_npz, main_esm_mean_npy, seed_base=1000
    )

    hemo_3slot_npz = proc_dir / "hemolysis32_3slot_hydrated.npz"
    hemo_3d_npz = proc_dir / "hemolysis32_3d_hydrated.npz"
    hemo_esm_mean_npy = proc_dir / "hemolysis32_esm_mean.npy"
    _populate_synthetic_3slot_and_3d(
        hemo_dry_records, esm_dir, hemo_3slot_npz, hemo_3d_npz, hemo_esm_mean_npy, seed_base=2000
    )

    N = len(dry_records)
    folds_out: Dict[str, dict] = {}
    for fold_num in range(1, 6):
        test_groups = {((fold_num - 1) * 2) % 10, ((fold_num - 1) * 2 + 1) % 10}
        val_groups = {(fold_num * 2) % 10, (fold_num * 2 + 1) % 10}
        train_idx, val_idx, test_idx = [], [], []
        for idx in range(N):
            g = idx // 4
            if g in test_groups:
                test_idx.append(idx)
            elif g in val_groups:
                val_idx.append(idx)
            else:
                train_idx.append(idx)
        sens_mask = [0 if (fold_num == 1 and k == 0) else 1 for k in range(len(test_idx))]
        sens_idx = [ix for ix, kp in zip(test_idx, sens_mask) if kp == 1]
        folds_out[str(fold_num)] = {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
            "test_sensitivity": sens_idx,
            "test_sensitivity_keep_mask": sens_mask,
            "counts": {
                "train": len(train_idx),
                "val": len(val_idx),
                "test": len(test_idx),
                "test_sensitivity": len(sens_idx),
            },
        }

    splits_payload = {
        "schema_version": SCHEMA_VERSION,
        "total_peptides": N,
        "split_manifest_rows": N * 5,
        "val_total_per_seed": sum(len(folds_out[str(f)]["val"]) for f in range(1, 6)),
        "outer_test_full_n": sum(len(folds_out[str(f)]["test"]) for f in range(1, 6)),
        "outer_test_sensitivity_n": sum(len(folds_out[str(f)]["test_sensitivity"]) for f in range(1, 6)),
        "folds": folds_out,
    }
    splits_path = proc_dir / "splits_3850.json"
    atomic_write_json(splits_path, splits_payload)
    atomic_write_json(raw_dir / "hemolysis32.json", hemo_dry_records)

    files_entry = {
        "pt_file": "peptitox_3850.pt",
        "seq_2d_npz": "baselines_seq_2d_3850.npz",
        "hemolysis32_seq_2d_npz": "hemolysis32_seq_2d.npz",
        "splits_json": "splits_3850.json",
        "server_3slot_hydrated_npz": "server_3slot_hydrated_3850.npz",
        "server_3d_hydrated_npz": "server_3d_hydrated_3850.npz",
        "server_esm_mean_npy": "server_esm_mean_3850.npy",
        "hemolysis32_3slot_hydrated_npz": "hemolysis32_3slot_hydrated.npz",
        "hemolysis32_3d_hydrated_npz": "hemolysis32_3d_hydrated.npz",
        "hemolysis32_esm_mean_npy": "hemolysis32_esm_mean.npy",
    }

    pt_path = proc_dir / "peptitox_3850.pt"
    pt_payload = {
        "schema_version": SCHEMA_VERSION,
        "exposure_method": EXPOSURE_METHOD,
        "mode": "dry-run",
        "total_peptides": N,
        "toxic_positive": N // 2,
        "nontoxic_negative": N // 2,
        "max_seq_len": MAX_SEQ_LEN,
        "aaindex_dim": d_aa,
        "esm_model": ESM_MODEL_NAME,
        "esm_dim": ESM_DIM,
        "peptide_ids": [r["peptide_id"] for r in dry_records],
        "sequences": [r["sequence"] for r in dry_records],
        "group_ids": [r["group_id"] for r in dry_records],
        "labels": _to_tensor(main_seq_2d["labels"].astype(np.int64), "long"),
        "lengths": _to_tensor(main_seq_2d["lengths"].astype(np.int64), "long"),
        "cys_counts": _to_tensor(main_seq_2d["cys_counts"].astype(np.int64), "long"),
        "seq_tokens": _to_tensor(main_seq_2d["seq_tokens"].astype(np.int64), "long"),
        "residue_mask": _to_tensor(main_seq_2d["residue_mask"].astype(bool), "bool"),
        "splits": splits_payload,
        "hemolysis32_records": _format_hemolysis_records(hemo_dry_records),
        "seq_2d_ready": True,
        "server_3d_esm_hydrated": True,
        "server_3slot_hydrated": True,
        "hemolysis32_3d_esm_hydrated": True,
        "hemolysis32_3slot_hydrated": True,
        "files": files_entry,
    }
    save_pt_payload(pt_payload, pt_path)

    manifest = {
        "mode": "dry-run",
        "schema_version": SCHEMA_VERSION,
        "exposure_method": EXPOSURE_METHOD,
        "total_peptides": N,
        "toxic_positive": N // 2,
        "nontoxic_negative": N // 2,
        "hemolysis32_peptides": len(hemo_dry_records),
        "outer_folds": [1, 2, 3, 4, 5],
        "max_seq_len": MAX_SEQ_LEN,
        "aaindex_dim": d_aa,
        "esm_model": ESM_MODEL_NAME,
        "esm_dim": ESM_DIM,
        "seq_2d_ready": True,
        "server_3d_esm_hydrated": True,
        "server_3slot_hydrated": True,
        "hemolysis32_3d_esm_hydrated": True,
        "hemolysis32_3slot_hydrated": True,
        "files": files_entry,
        "datasets": [
            {
                "dataset_name": "peptitox_3850",
                "file": "peptitox_3850.pt",
                "tensor_compounds": N,
                "tensor_proteins": N,
                "tensor_interactions": N,
                "table1_compounds": N,
                "table1_proteins": N,
                "table1_active": N // 2,
                "table1_inactive": N // 2,
                "folds": 5,
                "max_length": MAX_SEQ_LEN,
                "hemolysis_diagnostic_peptides": len(hemo_dry_records),
            }
        ],
    }
    atomic_write_json(proc_dir / "dataset_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified PeptiPhys3D + 12 Baselines/SOTA Data Preparation & Server 3-Slot/3D/ESM Hydration"
    )
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full", help="Dataset preparation mode")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Root data directory (defaults to ./data in full mode or ./data_dry_run in dry-run mode)",
    )
    parser.add_argument(
        "--server-stage5-dir",
        type=str,
        default="",
        help="Optional server stage5_full_20261103 directory override (or PEPTIPHYS3D_STAGE5_DIR)",
    )
    parser.add_argument(
        "--allow-local-placeholder",
        action="store_true",
        help="Allow local Mac pre-staging of full seq/2D + .pt metadata when server ESM-2/PDB cache is not mounted",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Force recomputation of pre-staged .npz/.npy/.pt files instead of resume-skipping",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    if args.data_dir:
        data_dir = Path(args.data_dir)
        if not data_dir.is_absolute():
            data_dir = (script_dir / data_dir).resolve()
    else:
        data_dir = script_dir / ("data" if args.mode == "full" else "data_dry_run")

    t0 = time.perf_counter()
    if args.mode == "full":
        manifest = prepare_full_mode(
            data_dir=data_dir,
            script_dir=script_dir,
            server_stage5_dir=args.server_stage5_dir,
            allow_local_placeholder=args.allow_local_placeholder,
            force_recompute=args.force_recompute,
        )
    else:
        manifest = prepare_dry_run_mode(data_dir=data_dir, script_dir=script_dir)

    manifest["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
