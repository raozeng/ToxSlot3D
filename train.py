#!/usr/bin/env python3
"""Training, validation, early stopping, and multi-fold inference routines."""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics as sk_metrics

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
    SUITE_MODELS,
    build_model,
    count_trainable_parameters,
    extract_learned_physics_parameters,
    fit_classical_estimator,
    PeptiPhys3D,
    predict_classical_estimator,
    resolve_models_arg,
    serialize_classical_bundle,
)

DEFAULT_EPOCHS = 100
DRY_RUN_EPOCHS = 2


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def relpath_str(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return path.name


def atomic_write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or (list(rows[0].keys()) if rows else [])
    if not fields:
        raise ValueError(f"Cannot write empty CSV without fieldnames: {path}")
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_disulfide_debiased_stratum_weights(
    train_labels: np.ndarray,
    train_cys_counts: np.ndarray,
    gamma: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    y = (np.asarray(train_labels, dtype=np.float64) > 0.5).astype(np.float64)
    strata = np.clip(np.asarray(train_cys_counts, dtype=np.int64), 0, 2)
    gamma_f = float(gamma)

    if gamma_f <= 0.0 or len(y) == 0:
        ones = torch.ones((2, 3), dtype=torch.float32)
        return ones, {
            "gamma": gamma_f,
            "mean_raw_weight": 1.0,
            "p_train_cys0": 0.5,
            "p_train_cys1": 0.5,
            "p_train_cys2p": 0.5,
            "w_pos_cys0": 1.0,
            "w_neg_cys0": 1.0,
            "w_pos_cys1": 1.0,
            "w_neg_cys1": 1.0,
            "w_pos_cys2p": 1.0,
            "w_neg_cys2p": 1.0,
        }

    p_vals = np.full(3, 0.5, dtype=np.float64)
    w_pos_raw = np.ones(3, dtype=np.float64)
    w_neg_raw = np.ones(3, dtype=np.float64)

    for s in (0, 1, 2):
        mask_s = strata == s
        if np.any(mask_s):
            p_raw = float(np.mean(y[mask_s]))
            p_s = float(np.clip(p_raw, 1e-3, 1.0 - 1e-3))
            p_vals[s] = p_raw
            if p_s < 0.5:
                w_pos_raw[s] = ((1.0 - p_s) / p_s) ** gamma_f
            else:
                w_pos_raw[s] = 1.0
        else:
            p_vals[s] = 0.5
            w_pos_raw[s] = 1.0

    sample_w_raw = np.where(y > 0.5, w_pos_raw[strata], w_neg_raw[strata])
    mean_w = float(np.mean(sample_w_raw))
    w_pos = w_pos_raw / mean_w
    w_neg = w_neg_raw / mean_w

    weights_table = torch.tensor([w_neg.tolist(), w_pos.tolist()], dtype=torch.float32)
    weights_meta: Dict[str, float] = {
        "gamma": gamma_f,
        "mean_raw_weight": mean_w,
        "p_train_cys0": float(p_vals[0]),
        "p_train_cys1": float(p_vals[1]),
        "p_train_cys2p": float(p_vals[2]),
        "w_pos_cys0": float(w_pos[0]),
        "w_neg_cys0": float(w_neg[0]),
        "w_pos_cys1": float(w_pos[1]),
        "w_neg_cys1": float(w_neg[1]),
        "w_pos_cys2p": float(w_pos[2]),
        "w_neg_cys2p": float(w_neg[2]),
    }
    return weights_table, weights_meta


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    y_logit: Optional[Sequence[float]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError(f"Invalid metric inputs: y={y.shape}, p={p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite predicted probabilities encountered")

    pred = p >= threshold
    tn, fp, fn, tp = sk_metrics.confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2

    if y_logit is not None:
        z = np.asarray(y_logit, dtype=np.float64)
        if not np.isfinite(z).all():
            raise ValueError("Non-finite logits encountered")
        bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
    else:
        p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
        bce = float(sk_metrics.log_loss(y, p_clip, labels=[0, 1]))

    auprc = float(sk_metrics.average_precision_score(y, p)) if both else 0.0
    auroc = float(sk_metrics.roc_auc_score(y, p)) if both else 0.5
    mcc = float(sk_metrics.matthews_corrcoef(y, pred)) if both else 0.0
    f1 = float(sk_metrics.f1_score(y, pred, zero_division=0))
    acc = float(sk_metrics.accuracy_score(y, pred))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    brier = float(sk_metrics.brier_score_loss(y, p))

    return {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "threshold": float(threshold),
        "MCC": mcc,
        "AUPRC": auprc,
        "AP": auprc,
        "AUROC": auroc,
        "F1": f1,
        "Accuracy": acc,
        "Sensitivity": sens,
        "Specificity": spec,
        "BCE": bce,
        "Brier": brier,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def compute_hemolysis32_metrics(probs: Sequence[float], hemo_seq2d: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Computes quantitative Spearman/Pearson correlations against human RBC hemolysis."""
    from scipy.stats import pearsonr, spearmanr

    p = np.asarray(probs, dtype=np.float64)
    out: Dict[str, Any] = {"n": int(len(p)), "prob_mean": float(np.mean(p)), "prob_std": float(np.std(p))}
    for key, col in (
        ("50uM", "hemolysis_50uM"),
        ("150uM", "hemolysis_150uM"),
        ("250uM", "hemolysis_250uM"),
        ("dose_AUC", "hemolysis_auc"),
    ):
        if col not in hemo_seq2d:
            continue
        target = np.asarray(hemo_seq2d[col], dtype=np.float64)
        if np.std(p) < 1e-12 or np.std(target) < 1e-12:
            rho, p_rho = 0.0, 1.0
            r_lin, p_lin = 0.0, 1.0
        else:
            sr = spearmanr(p, target)
            pr = pearsonr(p, target)
            rho = float(sr.statistic) if math.isfinite(float(sr.statistic)) else 0.0
            p_rho = float(sr.pvalue) if math.isfinite(float(sr.pvalue)) else 1.0
            r_lin = float(pr.statistic) if math.isfinite(float(pr.statistic)) else 0.0
            p_lin = float(pr.pvalue) if math.isfinite(float(pr.pvalue)) else 1.0
        out[f"spearman_r_{key}"] = rho
        out[f"spearman_p_{key}"] = p_rho
        out[f"pearson_r_{key}"] = r_lin
        out[f"pearson_p_{key}"] = p_lin
    return out


@torch.no_grad()
def infer_neural_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    model.eval()
    pids: List[str] = []
    gids: List[str] = []
    cys_counts: List[int] = []
    labels: List[int] = []
    sens_keep: List[int] = []
    logits_all: List[float] = []
    probs_all: List[float] = []

    for batch in loader:
        x = move_batch_to_device(batch, device)
        out = model(**x)
        z = out["logits"].detach().float().cpu().numpy()
        p = out["probs"].detach().float().cpu().numpy()
        if not (np.isfinite(z).all() and np.isfinite(p).all()):
            raise FloatingPointError("Non-finite predictions during neural inference")

        pids.extend(batch["peptide_id"])
        gids.extend(batch["group_id"])
        cys_counts.extend([int(v) for v in batch["cys_count"].tolist()])
        labels.extend([int(round(float(v))) for v in batch["label"].tolist()])
        sens_keep.extend([int(v) for v in batch["sensitivity_keep"]])
        logits_all.extend([float(v) for v in z.tolist()])
        probs_all.extend([float(v) for v in p.tolist()])

    return {
        "peptide_ids": pids,
        "group_ids": gids,
        "cys_counts": cys_counts,
        "labels": labels,
        "sensitivity_keep": sens_keep,
        "logits": logits_all,
        "probs": probs_all,
    }


def _global_ckpt_priority(model_id: str, is_neural: bool, val_loss: float) -> Tuple[int, float]:
    tier = 2 if model_id == "PeptiPhys3D" else (1 if is_neural else 0)
    return (tier, -float(val_loss))


def update_best_checkpoint_hierarchy(
    ckpt_dir: Path,
    pkg_root: Path,
    exp_ckpt_path: Path,
    model_id: str,
    fold: int,
    seed: int,
    val_loss: float,
    is_neural: bool,
    mode: str,
) -> None:
    per_model_dir = ckpt_dir / "best_per_model"
    per_model_dir.mkdir(parents=True, exist_ok=True)

    pm_ckpt = per_model_dir / f"best_{model_id}.pth"
    pm_meta = per_model_dir / f"best_{model_id}.meta.json"
    replace_pm = False
    if not pm_ckpt.is_file() or not pm_meta.is_file():
        replace_pm = True
    else:
        try:
            prev = json.loads(pm_meta.read_text(encoding="utf-8"))
            if prev.get("mode") != mode:
                replace_pm = True
            elif float(val_loss) < float(prev.get("best_val_loss", float("inf"))):
                replace_pm = True
        except Exception:
            replace_pm = True

    if replace_pm:
        atomic_copy_file(exp_ckpt_path, pm_ckpt)
        atomic_write_json(
            pm_meta,
            {
                "mode": mode,
                "model_id": model_id,
                "is_neural": bool(is_neural),
                "fold": int(fold),
                "seed": int(seed),
                "best_val_loss": float(val_loss),
                "source_checkpoint": relpath_str(exp_ckpt_path, pkg_root),
                "sha256": sha256_file(pm_ckpt),
                "updated_at": now_iso(),
            },
        )

    global_ckpt = ckpt_dir / "best.pth"
    global_ds_ckpt = ckpt_dir / "best_peptitox_3850.pth"
    global_meta = ckpt_dir / "best.meta.json"
    replace_global = False
    if not global_ckpt.is_file() or not global_ds_ckpt.is_file() or not global_meta.is_file():
        replace_global = True
    else:
        try:
            existing = json.loads(global_meta.read_text(encoding="utf-8"))
            if existing.get("mode") != mode:
                replace_global = True
            else:
                prev_prio = _global_ckpt_priority(
                    str(existing.get("model_id", "")),
                    bool(existing.get("is_neural", False)),
                    float(existing.get("best_val_loss", float("inf"))),
                )
                cand_prio = _global_ckpt_priority(model_id, is_neural, val_loss)
                if cand_prio > prev_prio:
                    replace_global = True
        except Exception:
            replace_global = True

    if replace_global:
        atomic_copy_file(exp_ckpt_path, global_ckpt)
        atomic_copy_file(exp_ckpt_path, global_ds_ckpt)
        atomic_write_json(
            global_meta,
            {
                "mode": mode,
                "model_id": model_id,
                "is_neural": bool(is_neural),
                "fold": int(fold),
                "seed": int(seed),
                "best_val_loss": float(val_loss),
                "source_checkpoint": relpath_str(exp_ckpt_path, pkg_root),
                "sha256": sha256_file(global_ckpt),
                "updated_at": now_iso(),
            },
        )


def is_run_completed_and_valid(
    run_dir: Path,
    exp_ckpt_path: Path,
    expected_mode: str,
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    done_path = run_dir / "DONE.json"
    val_csv = run_dir / "val_predictions.csv"
    test_csv = run_dir / "outer_test_predictions.csv"
    val_json = run_dir / "val_metrics.json"
    test_json = run_dir / "outer_test_metrics.json"

    if not all(p.is_file() for p in (done_path, exp_ckpt_path, val_csv, test_csv, val_json, test_json)):
        return False, None
    try:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "PASS" or done.get("mode") != expected_mode:
            return False, None
        if sha256_file(exp_ckpt_path) != done.get("checkpoint_sha256"):
            return False, None
        if sha256_file(val_csv) != done.get("val_predictions_sha256"):
            return False, None
        if sha256_file(test_csv) != done.get("outer_test_predictions_sha256"):
            return False, None
        return True, done
    except Exception:
        return False, None


def save_run_predictions_and_done(
    run_dir: Path,
    pkg_root: Path,
    exp_ckpt_path: Path,
    ckpt_sha: str,
    mode: str,
    model_id: str,
    is_neural: bool,
    fold: int,
    seed: int,
    val_out: Dict[str, Any],
    test_out: Dict[str, Any],
    hemo_out: Optional[Dict[str, Any]],
    hemo_seq2d: Optional[Dict[str, np.ndarray]],
    extra_meta: Dict[str, Any],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)

    val_rows = [
        {
            "model": model_id,
            "fold": fold,
            "seed": seed,
            "peptide_id": pid,
            "group_id": gid,
            "cys_count": int(cys_c),
            "label": int(lbl),
            "logit": f"{z:.10g}",
            "probability": f"{p:.10g}",
            "threshold": threshold,
            "scope": "cv_val",
            "checkpoint_sha256": ckpt_sha,
        }
        for pid, gid, cys_c, lbl, z, p in zip(
            val_out["peptide_ids"],
            val_out["group_ids"],
            val_out["cys_counts"],
            val_out["labels"],
            val_out["logits"],
            val_out["probs"],
        )
    ]
    val_csv = run_dir / "val_predictions.csv"
    atomic_write_csv(val_csv, val_rows)

    val_scores = compute_binary_metrics(val_out["labels"], val_out["probs"], val_out["logits"], threshold=threshold)
    val_payload = {
        "mode": mode,
        "model_id": model_id,
        "is_neural": bool(is_neural),
        "fold": int(fold),
        "seed": int(seed),
        **extra_meta,
        **val_scores,
        "checkpoint_relpath": relpath_str(exp_ckpt_path, pkg_root),
        "checkpoint_sha256": ckpt_sha,
        "timestamp": now_iso(),
    }
    atomic_write_json(run_dir / "val_metrics.json", val_payload)

    test_rows = [
        {
            "model": model_id,
            "fold": fold,
            "seed": seed,
            "peptide_id": pid,
            "group_id": gid,
            "cys_count": int(cys_c),
            "role": "outer_test",
            "label": int(lbl),
            "logit": f"{z:.10g}",
            "probability": f"{p:.10g}",
            "threshold": threshold,
            "sensitivity_keep": int(sk),
            "checkpoint_sha256": ckpt_sha,
        }
        for pid, gid, cys_c, lbl, z, p, sk in zip(
            test_out["peptide_ids"],
            test_out["group_ids"],
            test_out["cys_counts"],
            test_out["labels"],
            test_out["logits"],
            test_out["probs"],
            test_out["sensitivity_keep"],
        )
    ]
    test_csv = run_dir / "outer_test_predictions.csv"
    atomic_write_csv(test_csv, test_rows)

    full_scores = compute_binary_metrics(test_out["labels"], test_out["probs"], test_out["logits"], threshold=threshold)
    sens_idx = [i for i, k in enumerate(test_out["sensitivity_keep"]) if int(k) == 1]
    sens_scores = compute_binary_metrics(
        [test_out["labels"][i] for i in sens_idx],
        [test_out["probs"][i] for i in sens_idx],
        [test_out["logits"][i] for i in sens_idx],
        threshold=threshold,
    )
    outer_payload = {
        "mode": mode,
        "model_id": model_id,
        "is_neural": bool(is_neural),
        "fold": int(fold),
        "seed": int(seed),
        "full": full_scores,
        "sensitivity": sens_scores,
        "checkpoint_relpath": relpath_str(exp_ckpt_path, pkg_root),
        "checkpoint_sha256": ckpt_sha,
        "timestamp": now_iso(),
    }
    atomic_write_json(run_dir / "outer_test_metrics.json", outer_payload)

    hemo_sha: Optional[str] = None
    if hemo_out is not None and hemo_seq2d is not None:
        h50 = hemo_seq2d["hemolysis_50uM"]
        h150 = hemo_seq2d["hemolysis_150uM"]
        h250 = hemo_seq2d["hemolysis_250uM"]
        hauc = hemo_seq2d["hemolysis_auc"]
        hemo_rows = [
            {
                "model": model_id,
                "fold": fold,
                "seed": seed,
                "peptide_id": pid,
                "component": gid,
                "logit": f"{z:.10g}",
                "probability": f"{p:.10g}",
                "hemolysis_50uM": float(h50[idx]),
                "hemolysis_150uM": float(h150[idx]),
                "hemolysis_250uM": float(h250[idx]),
                "hemolysis_auc": float(hauc[idx]),
                "checkpoint_sha256": ckpt_sha,
            }
            for idx, (pid, gid, z, p) in enumerate(
                zip(hemo_out["peptide_ids"], hemo_out["group_ids"], hemo_out["logits"], hemo_out["probs"])
            )
        ]
        hemo_csv = run_dir / "hemolysis32_predictions.csv"
        atomic_write_csv(hemo_csv, hemo_rows)
        hemo_sha = sha256_file(hemo_csv)
        hemo_metrics = compute_hemolysis32_metrics(hemo_out["probs"], hemo_seq2d)
        atomic_write_json(run_dir / "hemolysis32_metrics.json", hemo_metrics)

    done_obj = {
        "status": "PASS",
        "mode": mode,
        "exp_id": f"{model_id}_fold{fold}_seed{seed}",
        "model_id": model_id,
        "is_neural": bool(is_neural),
        "fold": int(fold),
        "seed": int(seed),
        "debiased_loss_gamma": float(
            extra_meta.get("debiased_loss_gamma", MODEL_SPECS[model_id].get("debiased_loss_gamma", 0.0))
        ),
        "debiased_stratum_weights": extra_meta.get("debiased_stratum_weights", None),
        "best_val_loss": float(val_scores["BCE"]),
        "val_MCC": float(val_scores["MCC"]),
        "outer_test_full_MCC": float(full_scores["MCC"]),
        "outer_test_sensitivity_MCC": float(sens_scores["MCC"]),
        "checkpoint_relpath": relpath_str(exp_ckpt_path, pkg_root),
        "checkpoint_sha256": ckpt_sha,
        "val_predictions_sha256": sha256_file(val_csv),
        "outer_test_predictions_sha256": sha256_file(test_csv),
        "hemolysis32_predictions_sha256": hemo_sha,
        "timestamp": now_iso(),
    }
    atomic_write_json(run_dir / "DONE.json", done_obj)
    return done_obj


def train_single_classical_run(
    store: UnifiedDataStore,
    model_id: str,
    fold: int,
    seed: int,
    mode: str,
    pkg_root: Path,
    ckpt_dir: Path,
    results_dir: Path,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    exp_id = f"{model_id}_fold{fold}_seed{seed}"
    run_dir = results_dir / "runs" / exp_id
    exp_ckpt_path = ckpt_dir / f"best_{exp_id}.pth"

    t0 = time.perf_counter()
    seed_everything(seed)
    f_info = store.splits["folds"][str(fold)]

    X_tr, y_tr, _ = get_classical_arrays(store, model_id, f_info["train"])
    X_va, y_va, meta_va = get_classical_arrays(store, model_id, f_info["val"])
    X_te, y_te, meta_te = get_classical_arrays(store, model_id, f_info["test"])

    bundle = fit_classical_estimator(model_id, X_tr, y_tr, seed=seed)
    fit_seconds = time.perf_counter() - t0

    z_va, p_va = predict_classical_estimator(bundle, X_va)
    z_te, p_te = predict_classical_estimator(bundle, X_te)
    val_bce = compute_binary_metrics(y_va, p_va, z_va, threshold=threshold)["BCE"]

    hemo_out: Optional[Dict[str, Any]] = None
    can_hemo = store.hemo_seq2d is not None and (
        not MODEL_SPECS[model_id]["requires_server_3d_esm"] or store.has_hemo_3d_esm
    )
    if can_hemo:
        assert store.hemo_seq2d is not None
        n_h = len(store.hemo_seq2d["peptide_ids"])
        X_h, _, meta_h = get_classical_arrays(store, model_id, list(range(n_h)), is_hemolysis32=True)
        z_h, p_h = predict_classical_estimator(bundle, X_h)
        hemo_out = {
            "peptide_ids": [m["peptide_id"] for m in meta_h],
            "group_ids": [m["group_id"] for m in meta_h],
            "logits": z_h.tolist(),
            "probs": p_h.tolist(),
        }

    raw_bytes = serialize_classical_bundle(bundle)
    ckpt_payload = {
        "model_id": model_id,
        "is_neural": False,
        "mode": mode,
        "fold": int(fold),
        "seed": int(seed),
        "best_epoch": 1,
        "best_val_loss": float(val_bce),
        "trainable_parameters": 0,
        "classical_bundle_bytes": raw_bytes,
        "estimator_bytes": raw_bytes,
        "timestamp": now_iso(),
    }
    atomic_torch_save(ckpt_payload, exp_ckpt_path)
    ckpt_sha = sha256_file(exp_ckpt_path)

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

    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(
        run_dir / "history.csv",
        [
            {
                "epoch": 1,
                "train_loss": 0.0,
                "train_bce": 0.0,
                "train_kl": 0.0,
                "val_loss": float(val_bce),
                "grad_norm_before_clip_max": 0.0,
                "lr": 0.0,
                "seconds": round(fit_seconds, 4),
            }
        ],
    )

    done_obj = save_run_predictions_and_done(
        run_dir=run_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        ckpt_sha=ckpt_sha,
        mode=mode,
        model_id=model_id,
        is_neural=False,
        fold=fold,
        seed=seed,
        val_out=val_out,
        test_out=test_out,
        hemo_out=hemo_out,
        hemo_seq2d=store.hemo_seq2d if hemo_out is not None else None,
        extra_meta={
            "train_n": int(len(y_tr)),
            "val_n": int(len(y_va)),
            "trainable_parameters": 0,
            "best_epoch": 1,
            "epochs_completed": 1,
            "stop_reason": "CLASSICAL_EXACT_FIT",
            "training_seconds": round(fit_seconds, 4),
        },
        threshold=threshold,
    )
    update_best_checkpoint_hierarchy(
        ckpt_dir=ckpt_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        model_id=model_id,
        fold=fold,
        seed=seed,
        val_loss=float(val_bce),
        is_neural=False,
        mode=mode,
    )
    return done_obj


def train_single_neural_run(
    store: UnifiedDataStore,
    model_id: str,
    fold: int,
    seed: int,
    mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    lr_gamma: float,
    patience: int,
    min_delta: float,
    grad_clip: float,
    kl_beta: float,
    device: torch.device,
    pkg_root: Path,
    ckpt_dir: Path,
    results_dir: Path,
    force_rerun: bool = False,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    exp_id = f"{model_id}_fold{fold}_seed{seed}"
    run_dir = results_dir / "runs" / exp_id
    exp_ckpt_path = ckpt_dir / f"best_{exp_id}.pth"
    resume_ckpt_path = ckpt_dir / f"last_resume_{exp_id}.pt"

    req_3slot = bool(MODEL_SPECS[model_id]["requires_server_3slot"])
    req_3d = bool(MODEL_SPECS[model_id]["requires_server_3d_esm"])
    aaindex_dim = int(store.seq2d["aaindex_norm"].shape[-1]) if store.seq2d is not None else 553

    seed_everything(seed)
    train_loader, val_loader, test_loader = build_fold_dataloaders(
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

    model = build_model(model_id, aaindex_dim=aaindex_dim).to(device)
    n_params = count_trainable_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_gamma)
    criterion = nn.BCEWithLogitsLoss()

    debiased_gamma = float(MODEL_SPECS[model_id].get("debiased_loss_gamma", 0.0))
    debiased_stratum_weights: Optional[Dict[str, float]] = None
    w_neg_t: Optional[torch.Tensor] = None
    w_pos_t: Optional[torch.Tensor] = None
    criterion_none: Optional[nn.BCEWithLogitsLoss] = None
    if debiased_gamma > 0.0:
        train_indices = np.asarray(store.splits["folds"][str(fold)]["train"], dtype=np.int64)
        assert store.seq2d is not None
        train_labels_np = store.seq2d["labels"][train_indices].astype(np.int64)
        train_cys_np = (
            store.seq2d["cys_counts"][train_indices].astype(np.int64)
            if "cys_counts" in store.seq2d
            else np.asarray([str(store.seq2d["sequences"][i]).count("C") for i in train_indices], dtype=np.int64)
        )
        stratum_weights_t, debiased_stratum_weights = compute_disulfide_debiased_stratum_weights(
            train_labels=train_labels_np,
            train_cys_counts=train_cys_np,
            gamma=debiased_gamma,
        )
        w_neg_t = stratum_weights_t[0].to(device)
        w_pos_t = stratum_weights_t[1].to(device)
        criterion_none = nn.BCEWithLogitsLoss(reduction="none")

    start_epoch = 1
    best_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    stale = 0
    history: List[Dict[str, Any]] = []
    elapsed_prior = 0.0

    if not force_rerun and resume_ckpt_path.is_file():
        try:
            saved_res = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
            if saved_res.get("mode") == mode and saved_res.get("exp_id") == exp_id:
                model.load_state_dict(saved_res["model_state"])
                optimizer.load_state_dict(saved_res["optimizer_state"])
                scheduler.load_state_dict(saved_res["scheduler_state"])
                start_epoch = int(saved_res["epoch"]) + 1
                best_loss = float(saved_res["best_loss"])
                best_epoch = int(saved_res["best_epoch"])
                best_state = saved_res["best_state"]
                stale = int(saved_res["stale"])
                history = list(saved_res.get("history", []))
                elapsed_prior = float(saved_res.get("elapsed_seconds", 0.0))
                print(
                    f"[EPOCH-RESUME] Resuming {exp_id} from epoch {start_epoch}/{epochs} "
                    f"(best_val_loss={best_loss:.6f} at epoch {best_epoch}).",
                    flush=True,
                )
        except Exception as exc:
            print(f"[WARN] Ignoring corrupted rolling checkpoint {resume_ckpt_path.name}: {exc}", flush=True)

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_run_start = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        if stale >= patience:
            break
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        t_ep = time.perf_counter()
        model.train()
        total_loss_sum = 0.0
        total_bce_sum = 0.0
        total_kl_sum = 0.0
        n_seen = 0
        max_grad = 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            x = move_batch_to_device(batch, device)
            labels = batch["label"].to(device, non_blocking=True)

            out = model(**x)
            logits = out["logits"]
            if debiased_gamma > 0.0:
                assert criterion_none is not None and w_pos_t is not None and w_neg_t is not None
                s_idx = batch["cys_count"].to(device, non_blocking=True).clamp(0, 2)
                w_sample = torch.where(labels > 0.5, w_pos_t[s_idx], w_neg_t[s_idx])
                raw_bce = criterion_none(logits, labels)
                bce_loss = (raw_bce * w_sample).mean()
            else:
                bce_loss = criterion(logits, labels)
            if "kl_loss" in out:
                kl_val = out["kl_loss"]
                loss = bce_loss + kl_beta * kl_val
            else:
                kl_val = logits.new_zeros(())
                loss = bce_loss

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {exp_id} at epoch {epoch}")

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            max_grad = max(max_grad, float(grad_norm))
            optimizer.step()

            bs = int(labels.shape[0])
            total_loss_sum += float(loss.item()) * bs
            total_bce_sum += float(bce_loss.item()) * bs
            total_kl_sum += float(kl_val.item()) * bs
            n_seen += bs

        model.eval()
        val_bce_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                x = move_batch_to_device(batch, device)
                labels = batch["label"].to(device, non_blocking=True)
                logits = model(**x)["logits"]
                vloss = criterion(logits, labels)
                if not torch.isfinite(vloss):
                    raise FloatingPointError(f"Non-finite validation loss in {exp_id} at epoch {epoch}")
                bs = int(labels.shape[0])
                val_bce_sum += float(vloss.item()) * bs
                val_n += bs

        if n_seen == 0 or val_n == 0:
            raise RuntimeError(f"Empty dataloader encountered in {exp_id} (train={n_seen}, val={val_n})")

        val_loss = val_bce_sum / float(val_n)
        ep_sec = time.perf_counter() - t_ep
        row = {
            "epoch": int(epoch),
            "train_loss": round(total_loss_sum / float(n_seen), 8),
            "train_bce": round(total_bce_sum / float(n_seen), 8),
            "train_kl": round(total_kl_sum / float(n_seen), 8),
            "val_loss": round(val_loss, 8),
            "grad_norm_before_clip_max": round(max_grad, 6),
            "lr": cur_lr,
            "seconds": round(ep_sec, 4),
        }
        history.append(row)

        if val_loss < best_loss - min_delta:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        scheduler.step()

        total_elapsed = elapsed_prior + (time.perf_counter() - t_run_start)
        atomic_torch_save(
            {
                "mode": mode,
                "exp_id": exp_id,
                "epoch": int(epoch),
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_loss": float(best_loss),
                "best_epoch": int(best_epoch),
                "best_state": best_state,
                "stale": int(stale),
                "history": history,
                "elapsed_seconds": float(total_elapsed),
            },
            resume_ckpt_path,
        )

        if stale >= patience:
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = max(1, len(history))

    model.load_state_dict(best_state)
    model.eval()
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.synchronize(device)
    total_train_seconds = elapsed_prior + (time.perf_counter() - t_run_start)

    learned_phys = extract_learned_physics_parameters(model) if isinstance(model, PeptiPhys3D) else None
    config_dict = {
        "model_id": model_id,
        "fold": int(fold),
        "seed": int(seed),
        "mode": mode,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "lr_gamma": float(lr_gamma),
        "patience": int(patience),
        "min_delta": float(min_delta),
        "grad_clip": float(grad_clip),
        "kl_beta": float(kl_beta) if model_id == "ToxIBTL" else 0.0,
        "debiased_loss_gamma": float(debiased_gamma),
        "debiased_stratum_weights": debiased_stratum_weights,
        "aaindex_dim": aaindex_dim,
        "threshold": float(threshold),
    }
    ckpt_payload = {
        "model_id": model_id,
        "is_neural": True,
        "mode": mode,
        "fold": int(fold),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "epochs_completed": int(len(history)),
        "best_val_loss": float(best_loss),
        "trainable_parameters": int(n_params),
        "config": config_dict,
        "learned_physics": learned_phys,
        "state_dict": best_state,
        "timestamp": now_iso(),
    }
    atomic_torch_save(ckpt_payload, exp_ckpt_path)
    ckpt_sha = sha256_file(exp_ckpt_path)

    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(run_dir / "history.csv", history)
    if learned_phys is not None:
        atomic_write_json(run_dir / "learned_physics.json", learned_phys)

    val_out = infer_neural_loader(model, val_loader, device)
    test_out = infer_neural_loader(model, test_loader, device)
    hemo_out = infer_neural_loader(model, hemo_loader, device) if hemo_loader is not None else None

    peak_vram = (
        int(torch.cuda.max_memory_allocated(device))
        if (torch.cuda.is_available() and device.type == "cuda")
        else 0
    )
    stop_reason = "EARLY_STOPPING" if len(history) < epochs else "MAX_EPOCHS"
    done_obj = save_run_predictions_and_done(
        run_dir=run_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        ckpt_sha=ckpt_sha,
        mode=mode,
        model_id=model_id,
        is_neural=True,
        fold=fold,
        seed=seed,
        val_out=val_out,
        test_out=test_out,
        hemo_out=hemo_out,
        hemo_seq2d=store.hemo_seq2d if hemo_out is not None else None,
        extra_meta={
            "train_n": int(len(train_loader.dataset)),
            "val_n": int(len(val_loader.dataset)),
            "trainable_parameters": int(n_params),
            "debiased_loss_gamma": float(debiased_gamma),
            "debiased_stratum_weights": debiased_stratum_weights,
            "best_epoch": int(best_epoch),
            "epochs_completed": int(len(history)),
            "stop_reason": stop_reason,
            "training_seconds": round(total_train_seconds, 4),
            "peak_cuda_allocated_bytes": peak_vram,
        },
        threshold=threshold,
    )

    update_best_checkpoint_hierarchy(
        ckpt_dir=ckpt_dir,
        pkg_root=pkg_root,
        exp_ckpt_path=exp_ckpt_path,
        model_id=model_id,
        fold=fold,
        seed=seed,
        val_loss=float(done_obj["best_val_loss"]),
        is_neural=True,
        mode=mode,
    )

    if resume_ckpt_path.is_file():
        resume_ckpt_path.unlink()

    del model, optimizer, scheduler, best_state, ckpt_payload, train_loader, val_loader, test_loader, hemo_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return done_obj


def build_task_schedule(
    mode: str,
    models_filter: Optional[List[str]] = None,
    folds_filter: Optional[List[int]] = None,
    seeds_filter: Optional[List[int]] = None,
) -> List[Tuple[str, int, int]]:
    selected_models = resolve_models_arg(models_filter) if models_filter else list(ALL_MODEL_IDS)
    folds = folds_filter if folds_filter else ([1] if mode == "dry-run" else [1, 2, 3, 4, 5])

    tasks: List[Tuple[str, int, int]] = []
    for mid in selected_models:
        spec = MODEL_SPECS[mid]
        if seeds_filter:
            seeds = seeds_filter if spec["is_neural"] else [seeds_filter[0]]
        elif mode == "dry-run":
            seeds = [42]
        else:
            seeds = list(spec["seeds"])
        for f in folds:
            for s in seeds:
                tasks.append((mid, int(f), int(s)))
    return tasks


def run_training_suite(
    mode: str = "full",
    data_dir: Optional[Path] = None,
    models_filter: Optional[List[str]] = None,
    folds_filter: Optional[List[int]] = None,
    seeds_filter: Optional[List[int]] = None,
    epochs_override: Optional[int] = None,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-3,
    lr_gamma: float = 0.95,
    patience: int = 15,
    min_delta: float = 1e-6,
    grad_clip: float = 1.0,
    kl_beta: float = 1e-3,
    device_str: str = "auto",
    force_rerun: bool = False,
) -> Dict[str, Any]:
    pkg_root = SCRIPT_DIR
    if data_dir is None:
        data_dir = pkg_root / ("data_dry_run" if mode == "dry-run" else "data")
    elif not data_dir.is_absolute():
        data_dir = (pkg_root / data_dir).resolve()

    default_cfg = {
        "epochs": 2 if mode == "dry-run" else 100,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "lr_gamma": float(lr_gamma),
        "patience": int(patience),
        "min_delta": float(min_delta),
        "grad_clip": float(grad_clip),
    }
    epochs = int(epochs_override) if (epochs_override is not None and epochs_override > 0) else default_cfg["epochs"]

    if device_str == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    torch.set_num_threads(min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "2")))))

    tasks = build_task_schedule(
        mode=mode,
        models_filter=models_filter,
        folds_filter=folds_filter,
        seeds_filter=seeds_filter,
    )
    any_3slot_needed = any(bool(MODEL_SPECS[mid]["requires_server_3slot"]) for mid, _, _ in tasks)
    any_3d_needed = any(bool(MODEL_SPECS[mid]["requires_server_3d_esm"]) for mid, _, _ in tasks)
    store = get_data_store(
        data_dir=data_dir,
        requires_3slot=any_3slot_needed,
        requires_3d_esm=any_3d_needed,
    )

    ckpt_dir = pkg_root / "checkpoints"
    results_dir = pkg_root / "results"
    logs_dir = results_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    progress_path = logs_dir / "progress_status.json"

    t_suite = time.perf_counter()
    completed_ids: List[str] = []
    skipped_ids: List[str] = []

    print(
        f"[TRAIN-SUITE] mode={mode} | device={device} | total_tasks={len(tasks)} | "
        f"epochs={epochs} | batch_size={batch_size} | lr={lr}",
        flush=True,
    )

    for idx, (mid, fold, seed) in enumerate(tasks, start=1):
        exp_id = f"{mid}_fold{fold}_seed{seed}"
        run_dir = results_dir / "runs" / exp_id
        exp_ckpt_path = ckpt_dir / f"best_{exp_id}.pth"
        is_neural = bool(MODEL_SPECS[mid]["is_neural"])

        atomic_write_json(
            progress_path,
            {
                "status": "RUNNING",
                "mode": mode,
                "device": str(device),
                "current_task_index": idx,
                "total_tasks": len(tasks),
                "current_exp_id": exp_id,
                "completed_count": len(completed_ids),
                "resumed_skipped_count": len(skipped_ids),
                "elapsed_seconds": round(time.perf_counter() - t_suite, 2),
                "updated_at": now_iso(),
            },
        )

        if not force_rerun:
            ok, prev_done = is_run_completed_and_valid(run_dir, exp_ckpt_path, expected_mode=mode)
            if ok and prev_done is not None:
                update_best_checkpoint_hierarchy(
                    ckpt_dir=ckpt_dir,
                    pkg_root=pkg_root,
                    exp_ckpt_path=exp_ckpt_path,
                    model_id=mid,
                    fold=fold,
                    seed=seed,
                    val_loss=float(prev_done["best_val_loss"]),
                    is_neural=is_neural,
                    mode=mode,
                )
                completed_ids.append(exp_id)
                skipped_ids.append(exp_id)
                print(
                    f"[RESUME-SKIP] ({idx}/{len(tasks)}) {exp_id} verified "
                    f"(val_BCE={prev_done['best_val_loss']:.4f}, val_MCC={prev_done['val_MCC']:.4f})",
                    flush=True,
                )
                continue

        t_task = time.perf_counter()
        if is_neural:
            done_obj = train_single_neural_run(
                store=store,
                model_id=mid,
                fold=fold,
                seed=seed,
                mode=mode,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                lr_gamma=lr_gamma,
                patience=patience,
                min_delta=min_delta,
                grad_clip=grad_clip,
                kl_beta=kl_beta,
                device=device,
                pkg_root=pkg_root,
                ckpt_dir=ckpt_dir,
                results_dir=results_dir,
                force_rerun=force_rerun,
            )
        else:
            done_obj = train_single_classical_run(
                store=store,
                model_id=mid,
                fold=fold,
                seed=seed,
                mode=mode,
                pkg_root=pkg_root,
                ckpt_dir=ckpt_dir,
                results_dir=results_dir,
            )

        completed_ids.append(exp_id)
        dt = time.perf_counter() - t_task
        print(
            f"[DONE] ({idx}/{len(tasks)}) {exp_id:24s} | val_BCE={done_obj['best_val_loss']:.4f} | "
            f"val_MCC={done_obj['val_MCC']:.4f} | test_MCC={done_obj['outer_test_full_MCC']:.4f} | {dt:.1f}s",
            flush=True,
        )

    final_progress = {
        "status": "COMPLETED",
        "mode": mode,
        "device": str(device),
        "total_tasks": len(tasks),
        "completed_count": len(completed_ids),
        "resumed_skipped_count": len(skipped_ids),
        "best_pth_exists": (ckpt_dir / "best.pth").is_file(),
        "elapsed_seconds": round(time.perf_counter() - t_suite, 2),
        "updated_at": now_iso(),
    }
    atomic_write_json(progress_path, final_progress)
    return final_progress


def _parse_models_cli(suite: str, models_raw: str) -> List[str]:
    if models_raw and models_raw.strip():
        return resolve_models_arg(models_raw)
    return list(SUITE_MODELS.get(suite.lower(), ALL_MODEL_IDS))


def _parse_int_list(raw: str) -> Optional[List[int]]:
    items = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return items if items else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PeptiPhys3D Unified 20-Model Suite")
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full")
    parser.add_argument("--suite", choices=["all", "core", "ablations", "baselines"], default="all")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--models", type=str, default="", help="Comma-separated model IDs/aliases or suite keyword")
    parser.add_argument("--folds", type=str, default="", help="Comma-separated fold numbers (default 1..5 in full, 1 in dry-run)")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated random seeds")
    parser.add_argument("--epochs", type=int, default=0, help="Max epochs (defaults to 100 in full, 2 in dry-run)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=1e-3)
    parser.add_argument("--lr_gamma", "--lr-gamma", dest="lr_gamma", type=float, default=0.95)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()

    mode = "dry-run" if args.dry_run else args.mode
    data_dir = Path(args.data_dir) if args.data_dir else None
    models_filter = _parse_models_cli(args.suite, args.models)
    summary = run_training_suite(
        mode=mode,
        data_dir=data_dir,
        models_filter=models_filter,
        folds_filter=_parse_int_list(args.folds),
        seeds_filter=_parse_int_list(args.seeds),
        epochs_override=args.epochs if args.epochs > 0 else None,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_gamma=args.lr_gamma,
        patience=args.patience,
        device_str=args.device,
        force_rerun=args.force_rerun,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
