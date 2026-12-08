#!/usr/bin/env python3
"""Command-line entrypoint for preprocessing, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) in sys.path:
    sys.path.remove(str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from model import ALL_MODEL_IDS, MODEL_SPECS, SUITE_MODELS, resolve_models_arg
from test import run_evaluation_and_aggregation
from train import build_task_schedule, is_run_completed_and_valid, run_training_suite


def _parse_models_cli(suite: str, models_raw: str) -> List[str]:
    if models_raw and models_raw.strip():
        return resolve_models_arg(models_raw)
    return list(SUITE_MODELS.get(suite.lower(), ALL_MODEL_IDS))


def _parse_int_list(raw: str) -> Optional[List[int]]:
    items = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return items if items else None


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_suite_status(pkg_root: Path, data_mode: str = "full", suite: str = "all") -> Dict[str, Any]:
    logs_dir = pkg_root / "results" / "logs"
    ckpt_dir = pkg_root / "checkpoints"
    runs_dir = pkg_root / "results" / "runs"

    pid_file = logs_dir / "runner.pid"
    daemon_pid = None
    daemon_alive = False
    if pid_file.is_file():
        try:
            daemon_pid = int(pid_file.read_text(encoding="utf-8").strip())
            daemon_alive = _is_pid_running(daemon_pid)
        except Exception:
            daemon_pid = None

    progress_file = logs_dir / "progress_status.json"
    progress: Dict[str, Any] = {}
    if progress_file.is_file():
        try:
            progress = json.loads(progress_file.read_text(encoding="utf-8"))
        except Exception:
            progress = {}

    selected_models = list(SUITE_MODELS.get(suite.lower(), ALL_MODEL_IDS))
    tasks = build_task_schedule(mode=data_mode, models_filter=selected_models)
    completed = 0
    per_model: Dict[str, str] = {}
    for mid in selected_models:
        m_tasks = [(f, s) for m, f, s in tasks if m == mid]
        m_done = 0
        for f, s in m_tasks:
            exp_id = f"{mid}_fold{f}_seed{s}"
            ok, _ = is_run_completed_and_valid(
                runs_dir / exp_id, ckpt_dir / f"best_{exp_id}.pth", expected_mode=data_mode
            )
            if ok:
                m_done += 1
                completed += 1
        per_model[mid] = f"{m_done}/{len(m_tasks)}"

    return {
        "mode": data_mode,
        "suite": suite,
        "daemon_pid": daemon_pid,
        "daemon_running": daemon_alive,
        "completed_runs": completed,
        "expected_runs": len(tasks),
        "completion_pct": round(100.0 * completed / max(1, len(tasks)), 2),
        "best_pth_exists": (ckpt_dir / "best.pth").is_file(),
        "results_bundle_exists": (pkg_root / "experiment_results_bundle.tar.gz").is_file(),
        "latest_progress": progress,
        "per_model_progress": per_model,
    }


def ensure_prepared_data(
    pkg_root: Path,
    data_mode: str,
    data_dir: Path,
    server_stage5_dir: str = "",
    allow_local_placeholder: bool = False,
    any_3slot_needed: bool = True,
    any_3d_needed: bool = True,
) -> None:
    manifest_path = data_dir / "processed" / "dataset_manifest.json"
    need_run = not manifest_path.is_file()
    if not need_run:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("mode") != data_mode:
                need_run = True
            elif data_mode == "full":
                if any_3slot_needed and not manifest.get("server_3slot_hydrated", False):
                    need_run = True
                if any_3d_needed and not manifest.get("server_3d_esm_hydrated", False):
                    need_run = True
        except Exception:
            need_run = True

    if need_run:
        cmd = [
            sys.executable,
            str(pkg_root / "prepare_data.py"),
            "--mode",
            data_mode,
            "--data-dir",
            str(data_dir),
        ]
        if server_stage5_dir:
            cmd.extend(["--server-stage5-dir", server_stage5_dir])
        if allow_local_placeholder:
            cmd.append("--allow-local-placeholder")
        subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified CLI for the 20-Model PeptiPhys3D Suite")
    parser.add_argument(
        "--mode",
        choices=["full", "dry-run", "train", "test", "both", "aggregate", "status", "verify", "package"],
        default="both",
        help="Execution workflow mode",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "core", "ablations", "baselines"],
        default="all",
        help="Model suite selector (default: all = 20 models / 270 full runs)",
    )
    parser.add_argument("--data-dir", type=str, default="", help="Dataset root directory (./data or ./data_dry_run)")
    parser.add_argument("--models", type=str, default="", help="Comma-separated model IDs/aliases or suite keyword")
    parser.add_argument("--folds", type=str, default="", help="Comma-separated fold numbers (1..5)")
    parser.add_argument("--seeds", type=str, default="", help="Comma-separated random seeds")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs (default 100 in full mode, 2 in dry-run)")
    parser.add_argument("--batch_size", "--batch-size", dest="batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", "--weight-decay", dest="weight_decay", type=float, default=1e-3)
    parser.add_argument("--lr_gamma", "--lr-gamma", dest="lr_gamma", type=float, default=0.95)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--server-stage5-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Run isolated 20-model smoke test using ./data_dry_run")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore DONE.json checkpoints and retrain")
    parser.add_argument("--status", action="store_true", help="Print live completion status and exit")
    parser.add_argument("--verify", action="store_true", help="Verify integrity & zero NaN/Inf")
    parser.add_argument("--package", action="store_true", help="Package results + best.pth into .tar.gz archives")
    parser.add_argument("--allow-local-placeholder", action="store_true")
    args = parser.parse_args()

    is_dry = bool(args.dry_run or args.mode == "dry-run")
    data_mode = "dry-run" if is_dry else "full"

    if args.data_dir:
        data_dir = Path(args.data_dir)
        if not data_dir.is_absolute():
            data_dir = (SCRIPT_DIR / data_dir).resolve()
    else:
        data_dir = SCRIPT_DIR / ("data_dry_run" if is_dry else "data")

    if args.status or args.mode == "status":
        st = get_suite_status(SCRIPT_DIR, data_mode=data_mode, suite=args.suite)
        print(json.dumps(st, indent=2))
        return

    models_filter = _parse_models_cli(args.suite, args.models)
    folds_filter = _parse_int_list(args.folds)
    seeds_filter = _parse_int_list(args.seeds)

    epochs_explicit = any(a == "--epochs" or a.startswith("--epochs=") for a in sys.argv[1:])
    epochs_val = int(args.epochs) if epochs_explicit else (2 if is_dry else 100)

    do_train = args.mode in ("full", "dry-run", "train", "both") and args.mode not in ("verify", "package", "aggregate")
    do_test = (
        args.mode in ("full", "dry-run", "test", "both", "aggregate", "verify", "package")
        or args.verify
        or args.package
    )
    do_verify = bool(args.verify or args.mode in ("verify", "full", "dry-run", "both", "aggregate"))
    do_package = bool(args.package or args.mode == "package")

    any_3slot = any(bool(MODEL_SPECS[m]["requires_server_3slot"]) for m in models_filter)
    any_3d = any(bool(MODEL_SPECS[m]["requires_server_3d_esm"]) for m in models_filter)

    if do_train:
        ensure_prepared_data(
            pkg_root=SCRIPT_DIR,
            data_mode=data_mode,
            data_dir=data_dir,
            server_stage5_dir=args.server_stage5_dir,
            allow_local_placeholder=args.allow_local_placeholder,
            any_3slot_needed=any_3slot,
            any_3d_needed=any_3d,
        )
        run_training_suite(
            mode=data_mode,
            data_dir=data_dir,
            models_filter=models_filter,
            folds_filter=folds_filter,
            seeds_filter=seeds_filter,
            epochs_override=epochs_val,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            lr_gamma=args.lr_gamma,
            patience=args.patience,
            device_str=args.device,
            force_rerun=args.force_rerun,
        )

    if do_test:
        report = run_evaluation_and_aggregation(
            mode=data_mode,
            data_dir=data_dir,
            models_filter=models_filter,
            folds_filter=folds_filter,
            seeds_filter=seeds_filter,
            batch_size=args.batch_size,
            device_str=args.device,
            verify=do_verify,
            package=do_package,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
