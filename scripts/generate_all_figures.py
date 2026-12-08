#!/usr/bin/env python3
"""Script for generating figures and summary tables from saved results."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_peptiphys3d_v3_cache")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import (
    LinearSegmentedColormap,
    TwoSlopeNorm,
    hsv_to_rgb,
    rgb_to_hsv,
    to_rgba,
)
from matplotlib.container import BarContainer
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Arc,
    Circle,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
    Wedge,
)
from matplotlib.path import Path as MplPath
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy import stats


_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "scripts" else _SCRIPT_DIR.parents[1]
if (ROOT / "results" / "locked_facts.json").exists():
    LOCKED_FACTS_PATH = ROOT / "results" / "locked_facts.json"
else:
    LOCKED_FACTS_PATH = ROOT / "research" / "04_server_results" / "locked_facts.json"
RUNS_DIR = ROOT / "research" / "04_server_results" / "raw_logs_and_metrics" / "experiment_results_bundle" / "results" / "runs"
OUT_FIG_DIR = ROOT / "research" / "04_server_results" / "figures"
MANUSCRIPT_FIG_DIR = ROOT / "research" / "05_manuscript"
EXPECTED_MASTER_SHA = "1709504c7531ba20d4a64dc4aecae1960db62e0429c0889b3e9d3df9a6b68893"

PRIMARY_KEY = "wo_Debiased_Loss"
DEBIASED_KEY = "PeptiPhys3D"


MORANDI_PALETTE: Dict[str, str] = {
    "prism": "#BC6E80",
    "prism_dark": "#914153",
    "prism_mid": "#DCA6B3",
    "prism_light": "#F2E2E6",
    "destin": "#4E769E",
    "destin_dark": "#2E4D72",
    "destin_mid": "#9DB7D0",
    "destin_light": "#DFECF3",
    "graphban": "#43877E",
    "graphban_dark": "#2D6B64",
    "graphban_mid": "#94C2BC",
    "graphban_light": "#D6ECE8",
    "drugban": "#7862A8",
    "drugban_dark": "#5E468A",
    "drugban_mid": "#B4A6D3",
    "drugban_light": "#E5E0F5",
    "graphsformer": "#C28B4E",
    "amber_dark": "#9D6833",
    "amber_mid": "#E2C29D",
    "amber_light": "#F4EBD7",
    "fusiondti": "#5186A8",
    "pocketdta": "#76A89D",
    "other_base": "#9AA6B5",
    "mod1_bg": "#F4F8FC",
    "mod1_sub": "#DFECF3",
    "mod1_border": "#2E4D72",
    "mod2_bg": "#F2FAF8",
    "mod2_sub": "#D6ECE8",
    "mod2_border": "#2D6B64",
    "mod3_bg": "#F6F4FC",
    "mod3_sub": "#E5E0F5",
    "mod3_border": "#5E468A",
    "ochre_bg": "#FAF5EA",
    "ochre_sub": "#F4EBD7",
    "ochre_border": "#9D6833",
    "terra_bg": "#FAF3F5",
    "terra_border": "#914153",
    "slate_dark": "#2B3542",
    "slate_mid": "#526071",
    "slate_light": "#E8EEF4",
}

REF_DIV_ROSE_TEAL_CMAP = LinearSegmentedColormap.from_list(
    "ref_div_rose_teal",
    ["#914153", "#BC6E80", "#E4BCC6", "#FBFBFD", "#B8DAD4", "#43877E", "#2D6B64"],
    N=256,
)


def apply_morandi_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "axes.titlesize": 13.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.4,
        "axes.labelweight": "bold",
        "axes.edgecolor": MORANDI_PALETTE["slate_dark"],
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.4,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.30,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    })


apply_morandi_rcparams()


def clamp_morandi_rgba(color, max_sat: float = 0.68, sat_scale: float = 0.90):
    if color is None or (isinstance(color, str) and color.lower() == "none"):
        return color
    try:
        r, g, b, a = to_rgba(color)
    except Exception:
        return color
    if a == 0.0:
        return (r, g, b, a)
    h, s, v = rgb_to_hsv(np.array([r, g, b], dtype=float))
    if s > max_sat:
        s = min(s * sat_scale, max_sat)
    rgb = hsv_to_rgb(np.array([h, np.clip(s, 0.0, max_sat), np.clip(v, 0.0, 1.0)]))
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a))


def style_borderless_legend(leg, max_sat: float = 0.68) -> None:
    if leg is None:
        return
    handles = getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))
    for handle in handles:
        if isinstance(handle, Rectangle):
            handle.set_edgecolor("none")
            handle.set_linewidth(0.0)
            handle.set_facecolor(clamp_morandi_rgba(handle.get_facecolor(), max_sat=max_sat))


def enforce_borderless_morandi(
    fig: plt.Figure,
    max_sat: float = 0.68,
    maximize_titles: bool = True,
) -> Dict[str, float]:
    bar_rects = set()
    for ax in fig.axes:
        for container in ax.containers:
            if isinstance(container, BarContainer):
                for patch in container.patches:
                    patch.set_edgecolor("none")
                    patch.set_linewidth(0.0)
                    bar_rects.add(patch)

        for p in ax.patches:
            fc = p.get_facecolor()
            if fc is not None and len(fc) == 4 and fc[3] > 0.0:
                p.set_facecolor(clamp_morandi_rgba(fc, max_sat=max_sat))
            if p not in bar_rects:
                ec = p.get_edgecolor()
                if ec is not None and len(ec) == 4 and ec[3] > 0.0:
                    p.set_edgecolor(clamp_morandi_rgba(ec, max_sat=max_sat))

        for ln in ax.lines:
            ln.set_color(clamp_morandi_rgba(ln.get_color(), max_sat=max_sat))

        for col in ax.collections:
            fcs = col.get_facecolor()
            if fcs is not None and len(fcs) > 0:
                col.set_facecolor([clamp_morandi_rgba(c, max_sat=max_sat) for c in fcs])
            ecs = col.get_edgecolor()
            if ecs is not None and len(ecs) > 0:
                col.set_edgecolor([clamp_morandi_rgba(c, max_sat=max_sat) for c in ecs])

        for img in ax.images:
            cmap = img.get_cmap()
            lut = cmap(np.linspace(0.0, 1.0, 256))
            lut_clamped = np.array([clamp_morandi_rgba(c, max_sat=max_sat) for c in lut])
            img.set_cmap(LinearSegmentedColormap.from_list(f"{cmap.name}_ref", lut_clamped, N=256))

        for txt in ax.texts + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]:
            if txt is not None:
                txt.set_color(clamp_morandi_rgba(txt.get_color(), max_sat=max_sat))
                bb = txt.get_bbox_patch()
                if bb is not None:
                    bb.set_facecolor(clamp_morandi_rgba(bb.get_facecolor(), max_sat=max_sat))
                    bb.set_edgecolor(clamp_morandi_rgba(bb.get_edgecolor(), max_sat=max_sat))

    all_legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    for leg in all_legends:
        style_borderless_legend(leg, max_sat=max_sat)

    applied_sizes: Dict[str, float] = {}
    if maximize_titles:
        groups: Dict[str, List[plt.Axes]] = {}
        for ax in fig.axes:
            t_str = ax.get_title(loc="left") or ax.get_title(loc="center")
            if not t_str or not t_str.strip():
                continue
            s = t_str.strip()
            if re.match(r"^A[1-4]\s+", s):
                groups.setdefault("subgrid", []).append(ax)
            elif re.match(r"^[A-F]\s+", s):
                groups.setdefault("main", []).append(ax)

        for gname, ax_list in groups.items():
            final_fs = 10.0 if gname == "subgrid" else 11.0
            pad_val = 6.0 if gname == "subgrid" else 7.5
            applied_sizes[gname] = final_fs
            for ax in ax_list:
                loc = "left" if ax.get_title(loc="left") else "center"
                t_str = ax.get_title(loc=loc)
                ax.set_title(
                    t_str,
                    loc=loc,
                    fontsize=final_fs,
                    fontweight="bold",
                    color=MORANDI_PALETTE["slate_dark"],
                    pad=pad_val,
                )
        fig.canvas.draw()
    return applied_sizes


def save_dual_format(
    fig: plt.Figure,
    stem: str,
    dpi: int = 300,
    tight: bool = True,
    maximize_titles: bool = True,
) -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    sizes = enforce_borderless_morandi(fig, max_sat=0.68, maximize_titles=maximize_titles)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_FIG_DIR / f"{stem}.pdf"
    png_path = OUT_FIG_DIR / f"{stem}.png"
    save_kw = {"bbox_inches": "tight", "pad_inches": 0.01} if tight else {"bbox_inches": None, "pad_inches": 0.0}
    rc_ctx = {"savefig.bbox": "tight"} if tight else {"savefig.bbox": "standard"}
    with plt.rc_context(rc_ctx):
        fig.savefig(pdf_path, format="pdf", facecolor="white", **save_kw)
        fig.savefig(png_path, format="png", dpi=dpi, facecolor="white", **save_kw)
    plt.close(fig)
    import matplotlib.image as mpimg
    im = mpimg.imread(png_path)
    h, w = im.shape[0], im.shape[1]
    print(f"[SAVED] {stem}.pdf & .png | px={w}x{h} (H/W={h/w:.3f}) | dpi={dpi} | title_fs={sizes}")


DISPLAY_NAME: Dict[str, str] = {
    "wo_Debiased_Loss": "ToxSlot3D",
    "PeptiPhys3D": "ToxSlot3D-Debiased",
    "wo_3D_Branch": "w/o 3D Branch",
    "wo_SubResidue_Slots": "w/o Sub-Residue Slots",
    "wo_Biophys_Potentials": "w/o Biophysical Potentials",
    "wo_PhysChem_Priors": "w/o Physicochemical Priors",
    "wo_3D_Coordinates": "w/o 3D Coordinates",
    "wo_MultiScale_Readout": "w/o Multi-Scale Readout",
    "PeptiTox": "PeptiTox",
    "EGNN_PLM": "EGNN-PLM",
    "ToxGIN": "ToxGIN",
    "Residue_GIN": "Residue-GIN",
    "GVP_PLM": "GVP-PLM",
    "ESM2_LR": "ESM2-LR",
    "AAC_DPC_ET": "AAC+DPC ET",
    "AAC_DPC_RF": "AAC+DPC RF",
    "CAPTP": "CAPTP",
    "ToxIBTL": "ToxIBTL",
    "ATSE": "ATSE",
    "ToxiPep": "ToxiPep",
}

SHORT_PLOT_NAME: Dict[str, str] = {
    "wo_Debiased_Loss": "ToxSlot3D",
    "PeptiPhys3D": "ToxSlot3D-Deb.",
    "wo_3D_Branch": "w/o 3D Branch",
    "wo_SubResidue_Slots": "w/o Sub-Res. Slots",
    "wo_Biophys_Potentials": "w/o Biophys. Pot.",
    "wo_PhysChem_Priors": "w/o Physicochem. Priors",
    "wo_3D_Coordinates": "w/o 3D Coords",
    "wo_MultiScale_Readout": "w/o Multi-Scale",
    "PeptiTox": "PeptiTox",
    "EGNN_PLM": "EGNN-PLM",
    "ToxGIN": "ToxGIN",
    "Residue_GIN": "Residue-GIN",
    "GVP_PLM": "GVP-PLM",
    "ESM2_LR": "ESM2-LR",
    "AAC_DPC_ET": "AAC+DPC ET",
    "AAC_DPC_RF": "AAC+DPC RF",
    "CAPTP": "CAPTP",
    "ToxIBTL": "ToxIBTL",
    "ATSE": "ATSE",
    "ToxiPep": "ToxiPep",
}

GAMMA_VAL: Dict[str, str] = {
    "wo_Debiased_Loss": "0.00",
    "wo_3D_Branch": "0.00",
    "PeptiPhys3D": "0.35",
    "wo_SubResidue_Slots": "0.35",
    "wo_Biophys_Potentials": "0.35",
    "wo_PhysChem_Priors": "0.35",
    "wo_3D_Coordinates": "0.35",
    "wo_MultiScale_Readout": "0.35",
}

PARADIGM_META: Dict[str, Tuple[str, str, str, str, str]] = {
    "wo_Debiased_Loss": ("Proposed Framework", "Proposed", MORANDI_PALETTE["prism"], MORANDI_PALETTE["prism_mid"], MORANDI_PALETTE["prism_dark"]),
    "PeptiPhys3D": ("Debiased Extension", "Extension", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "PeptiTox": ("3D + PLM SOTA", "3D+PLM", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "EGNN_PLM": ("3D + PLM SOTA", "3D+PLM", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "ToxGIN": ("3D + PLM SOTA", "3D+PLM", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "Residue_GIN": ("3D + PLM SOTA", "3D+PLM", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "GVP_PLM": ("3D + PLM SOTA", "3D+PLM", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "ESM2_LR": ("Classical ML", "Classical", MORANDI_PALETTE["graphsformer"], MORANDI_PALETTE["amber_mid"], MORANDI_PALETTE["amber_dark"]),
    "AAC_DPC_ET": ("Classical ML", "Classical", MORANDI_PALETTE["graphsformer"], MORANDI_PALETTE["amber_mid"], MORANDI_PALETTE["amber_dark"]),
    "AAC_DPC_RF": ("Classical ML", "Classical", MORANDI_PALETTE["graphsformer"], MORANDI_PALETTE["amber_mid"], MORANDI_PALETTE["amber_dark"]),
    "CAPTP": ("1D Sequence DL", "1D Seq.", MORANDI_PALETTE["graphban"], MORANDI_PALETTE["graphban_mid"], MORANDI_PALETTE["graphban_dark"]),
    "ToxIBTL": ("1D Sequence DL", "1D Seq.", MORANDI_PALETTE["graphban"], MORANDI_PALETTE["graphban_mid"], MORANDI_PALETTE["graphban_dark"]),
    "ATSE": ("2D Chemical / Hybrid", "2D Chem.", MORANDI_PALETTE["drugban"], MORANDI_PALETTE["drugban_mid"], MORANDI_PALETTE["drugban_dark"]),
    "ToxiPep": ("2D Chemical / Hybrid", "2D Chem.", MORANDI_PALETTE["drugban"], MORANDI_PALETTE["drugban_mid"], MORANDI_PALETTE["drugban_dark"]),
    "wo_PhysChem_Priors": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["drugban"], MORANDI_PALETTE["drugban_mid"], MORANDI_PALETTE["drugban_dark"]),
    "wo_Biophys_Potentials": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["graphsformer"], MORANDI_PALETTE["amber_mid"], MORANDI_PALETTE["amber_dark"]),
    "wo_3D_Branch": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["graphban"], MORANDI_PALETTE["graphban_mid"], MORANDI_PALETTE["graphban_dark"]),
    "wo_3D_Coordinates": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["drugban"], MORANDI_PALETTE["drugban_mid"], MORANDI_PALETTE["drugban_dark"]),
    "wo_SubResidue_Slots": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["destin"], MORANDI_PALETTE["destin_mid"], MORANDI_PALETTE["destin_dark"]),
    "wo_MultiScale_Readout": ("Controlled Ablation", "Ablation", MORANDI_PALETTE["amber_dark"], MORANDI_PALETTE["amber_mid"], MORANDI_PALETTE["amber_dark"]),
}

MAIN_PLOT_ORDER: List[str] = [
    PRIMARY_KEY,
    "PeptiTox",
    "EGNN_PLM",
    "ToxGIN",
    "Residue_GIN",
    "GVP_PLM",
    "ESM2_LR",
    "AAC_DPC_ET",
    "AAC_DPC_RF",
    "CAPTP",
    "ToxIBTL",
    "ATSE",
    "ToxiPep",
]

TABLE1_ORDER: List[str] = [
    "AAC_DPC_RF",
    "AAC_DPC_ET",
    "ESM2_LR",
    "ToxIBTL",
    "CAPTP",
    "ToxiPep",
    "ATSE",
    "GVP_PLM",
    "Residue_GIN",
    "ToxGIN",
    "EGNN_PLM",
    "PeptiTox",
    PRIMARY_KEY,
]

ABLATION_PLOT_ORDER: List[str] = [
    PRIMARY_KEY,
    "wo_PhysChem_Priors",
    "wo_Biophys_Potentials",
    DEBIASED_KEY,
    "wo_3D_Branch",
    "wo_3D_Coordinates",
    "wo_SubResidue_Slots",
    "wo_MultiScale_Readout",
]

TABLE2_ORDER: List[str] = [
    "wo_3D_Branch",
    "wo_SubResidue_Slots",
    "wo_Biophys_Potentials",
    "wo_PhysChem_Priors",
    "wo_3D_Coordinates",
    "wo_MultiScale_Readout",
    DEBIASED_KEY,
    PRIMARY_KEY,
]

ALL20_TABLE_ORDER: List[str] = [
    "AAC_DPC_RF",
    "AAC_DPC_ET",
    "ESM2_LR",
    "ToxIBTL",
    "CAPTP",
    "ToxiPep",
    "ATSE",
    "GVP_PLM",
    "Residue_GIN",
    "ToxGIN",
    "EGNN_PLM",
    "PeptiTox",
    "wo_3D_Branch",
    "wo_SubResidue_Slots",
    "wo_Biophys_Potentials",
    "wo_PhysChem_Priors",
    "wo_3D_Coordinates",
    "wo_MultiScale_Readout",
    DEBIASED_KEY,
    PRIMARY_KEY,
]


def compute_paired_holm_table(
    models: Dict,
    ref_key: str,
    cmp_keys: Sequence[str],
    scope: str = "outer_test_full",
    metric: str = "MCC",
) -> Dict[str, Dict[str, float]]:
    ref_pf = models[ref_key]["scopes"][scope]["fold_level"]["per_fold"]
    fold_keys = sorted(ref_pf.keys())
    rv = np.array([float(ref_pf[k][metric]) for k in fold_keys], dtype=float)
    tcrit = float(stats.t.ppf(0.975, df=len(rv) - 1))

    out: Dict[str, Dict[str, float]] = {}
    p_raw_list: List[float] = []
    for ck in cmp_keys:
        cmp_pf = models[ck]["scopes"][scope]["fold_level"]["per_fold"]
        cv = np.array([float(cmp_pf[k][metric]) for k in fold_keys], dtype=float)
        diff = cv - rv
        mean_d = float(np.mean(diff))
        se_d = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
        _, p_val = stats.ttest_rel(cv, rv)
        p_val_f = float(p_val)
        p_raw_list.append(p_val_f)
        out[ck] = {
            "delta_var_minus_ref": mean_d,
            "ci95_low": mean_d - tcrit * se_d,
            "ci95_high": mean_d + tcrit * se_d,
            "p_ttest": p_val_f,
            "folds_ref_better": int(np.sum(rv > cv)),
        }

    m = len(cmp_keys)
    order = np.argsort(p_raw_list)
    running = 0.0
    for rank, idx in enumerate(order):
        val = p_raw_list[idx] * (m - rank)
        running = max(running, val)
        out[cmp_keys[idx]]["p_ttest_holm"] = float(min(1.0, running))
    return out


def load_primary_learned_physics() -> Dict[str, float]:
    lp_paths = sorted(RUNS_DIR.glob(f"{PRIMARY_KEY}_fold*_seed*/learned_physics.json"))
    if len(lp_paths) != 15:
        raise FileNotFoundError(f"Expected 15 learned_physics.json files for {PRIMARY_KEY}, found {len(lp_paths)}")
    kappas = []
    debyes = []
    for p in lp_paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        kappas.append(float(d["kappa_inv_A"]))
        debyes.append(float(d["debye_screening_length_A"]))
    return {
        "kappa_inv_A_mean": float(np.mean(kappas)),
        "kappa_inv_A_std": float(np.std(kappas, ddof=1)),
        "debye_screening_length_A_mean": float(np.mean(debyes)),
        "debye_screening_length_A_std": float(np.std(debyes, ddof=1)),
    }


def _resolve_locked_json(md: Dict, filename: str) -> Dict:
    for k, v in md.items():
        if k == filename or k.endswith(f"/{filename}"):
            return v
    raise KeyError(f"Could not find locked JSON '{filename}' inside locked_facts.json")


def load_locked_bundle() -> Dict[str, Dict]:
    raw = json.loads(LOCKED_FACTS_PATH.read_text(encoding="utf-8"))
    master_sha = raw.get("master_sha256", "")
    if master_sha != EXPECTED_MASTER_SHA:
        raise ValueError(f"Master SHA-256 mismatch: got {master_sha}, expected {EXPECTED_MASTER_SHA}")
    md = raw["metrics_data"]
    return {
        "metrics_summary": _resolve_locked_json(md, "metrics_summary.json"),
        "significance_tests": _resolve_locked_json(md, "significance_tests.json"),
        "mechanistic": _resolve_locked_json(md, "mechanistic_interventions.json"),
        "hemolysis32": _resolve_locked_json(md, "hemolysis32_summary.json"),
        "primary_physics": load_primary_learned_physics(),
    }


def style_clean_axes(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MORANDI_PALETTE["slate_dark"])
    ax.spines["bottom"].set_color(MORANDI_PALETTE["slate_dark"])
    ax.tick_params(colors=MORANDI_PALETTE["slate_dark"], width=0.85, length=3.2)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.48, color="#C8D3DF", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)


def _draw_rounded_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.0,
    radius: float = 0.7,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_stage_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    bg_color: str,
    header_color: str,
    zorder: int = 1,
) -> None:
    _draw_rounded_card(ax, x, y, w, h, facecolor=bg_color, edgecolor=header_color, lw=1.25, radius=0.9, zorder=zorder)
    header_h = 2.65
    _draw_rounded_card(
        ax,
        x + 0.35,
        y + h - header_h - 0.35,
        w - 0.70,
        header_h,
        facecolor=header_color,
        edgecolor="none",
        lw=0.0,
        radius=0.65,
        zorder=zorder + 1,
    )
    ax.text(
        x + w * 0.5,
        y + h - 0.35 - header_h * 0.5,
        title,
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color="#FFFFFF",
        zorder=zorder + 2,
    )


def _draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str,
    lw: float = 1.4,
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 6,
    head_len: float = 4.6,
    head_w: float = 2.8,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=f"-|>,head_length={head_len},head_width={head_w}",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_fig1_model_architecture() -> None:
    W, H_FIG = 8.60, 5.41
    fig = plt.figure(figsize=(W, H_FIG))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 86.0)
    ax.set_ylim(0.0, 54.1)
    ax.axis("off")

    INK = "#1E293B"
    SLATE = "#475569"
    MUTED = "#64748B"
    RULE = "#CBD5E1"
    PANEL_BG = "#FAFBFD"
    PANEL_BD = "#CFD8E3"

    OXF = "#2B4C7E"
    OXF_MID = "#4E769E"
    OXF_TINT = "#EAF1F8"

    SAGE = "#2D6B64"
    SAGE_TINT = "#E6F3F0"

    IRIS = "#5E468A"
    IRIS_TINT = "#EFEBF7"

    BRG = "#914153"
    BRG_MID = "#B86B7D"
    BRG_TINT = "#F9ECEF"

    BRZ = "#9D6833"
    BRZ_TINT = "#F8EFE4"

    oxf_cmap = LinearSegmentedColormap.from_list(
        "acad_oxf", ["#F4F7FB", "#D2E0EE", "#8FA8C2", "#4E769E", "#2B4C7E"], N=256
    )
    fused_cmap = LinearSegmentedColormap.from_list(
        "acad_fused", ["#F4F7FB", "#C7D6E6", "#6D88A8", "#2B4C7E", "#914153"], N=256
    )

    panels = [
        (2.6,  28.6, 39.2, 21.4, "a", "Multimodal Inputs",         OXF,  "#F2F6FB"),
        (44.2, 28.6, 39.2, 21.4, "b", "3-Slot Geometric Graph",    SAGE, "#F1F8F6"),
        (2.6,  4.2,  39.2, 21.4, "c", "Scalar Edge-GATv2",         IRIS, "#F5F2FA"),
        (44.2, 4.2,  39.2, 21.4, "d", "Gated Fusion & Readout",    BRG,  "#FBF3F5"),
    ]
    for px, py, pw, ph, plet, ptit, pacc, pwash in panels:
        _draw_rounded_card(ax, px, py, pw, ph, PANEL_BG, PANEL_BD, lw=0.68, radius=0.35, zorder=1)
        ax.add_patch(Rectangle((px + 0.15, py + ph - 3.05), pw - 0.30, 2.75, facecolor=pwash, edgecolor="none", linewidth=0, zorder=1))
        ax.add_patch(Rectangle((px + 0.35, py + ph - 0.32), pw - 0.70, 0.32, facecolor=pacc, edgecolor="none", linewidth=0, zorder=2))
        ax.plot([px + 0.25, px + pw - 0.25], [py + ph - 3.05, py + ph - 3.05], color=PANEL_BD, lw=0.45, zorder=2)
        _draw_rounded_card(ax, px + 0.85, py + ph - 2.48, 1.95, 1.80, pacc, "none", lw=0.0, radius=0.22, zorder=3)
        ax.text(px + 1.82, py + ph - 1.56, plet, ha="center", va="center", fontsize=10.2, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(px + 3.45, py + ph - 1.56, ptit, ha="left", va="center", fontsize=9.8, fontweight="bold", color=INK, zorder=4)

    _draw_arrow(ax, (41.9, 38.8), (44.1, 38.8), INK, lw=1.35, head_len=3.8, head_w=2.2, zorder=7)

    ax.plot([63.8, 63.8, 22.2], [28.6, 27.1, 27.1], color=INK, lw=1.35, solid_joinstyle="round", zorder=6)
    _draw_arrow(ax, (22.2, 27.1), (22.2, 25.65), INK, lw=1.35, head_len=3.8, head_w=2.2, zorder=8)
    ax.text(
        43.0, 27.1, "  3L Slots · 26-D Biophysical Graph  ",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=9,
    )

    ax.plot([41.8, 43.3], [17.45, 17.45], color=INK, lw=1.30, zorder=6)
    _draw_rounded_card(ax, 43.05, 16.25, 4.65, 2.40, "#FFFFFF", PANEL_BD, lw=0.55, radius=0.18, zorder=6)
    for idx, scol in enumerate([OXF, SAGE, BRG, IRIS]):
        ax.add_patch(Rectangle((43.40 + idx * 1.00, 16.58), 0.88, 1.74, facecolor=scol, edgecolor="none", linewidth=0, zorder=7))
    ax.text(
        45.4, 15.05, "292→160", ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none"), zorder=8,
    )
    _draw_arrow(ax, (47.75, 17.45), (50.15, 17.45), INK, lw=1.30, head_len=3.4, head_w=2.0, zorder=7)

    y_top = 52.15
    x_right = 84.85
    ax.plot(
        [12.2, 12.2, x_right, x_right, 61.4],
        [50.0, y_top, y_top, 21.85, 21.85],
        color=OXF, lw=1.30, solid_joinstyle="round", zorder=6,
    )
    _draw_arrow(ax, (61.4, 21.85), (61.4, 19.15), OXF, lw=1.30, head_len=3.6, head_w=2.1, zorder=8)
    ax.text(
        48.5, y_top, "  ESM-2 Residual Stream (L×160)  ",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=OXF,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=9,
    )

    x_left = 1.15
    y_bot = 1.95
    ax.plot(
        [2.6, x_left, x_left, 59.65],
        [31.1, 31.1, y_bot, y_bot],
        color=BRG, lw=1.25, ls="-.", solid_joinstyle="round", zorder=6,
    )
    _draw_arrow(ax, (59.65, y_bot), (59.65, 7.25), BRG, lw=1.25, ls="-.", head_len=3.6, head_w=2.1, zorder=8)
    ax.plot([34.5, 34.5], [4.2, y_bot], color=IRIS, lw=1.15, ls="-.", zorder=6)
    ax.scatter([34.5], [y_bot], s=18, color=IRIS, zorder=7)
    ax.text(
        18.2, y_bot, "  Global Priors (474 → 64)  ",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=BRG,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none"),
        zorder=9,
    )
    ax.text(
        45.2, y_bot, "  Mean/Max(b)  ",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=IRIS,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none"),
        zorder=9,
    )

    ax.plot([21.8, 21.8], [29.8, 46.2], color=RULE, lw=0.75, ls=":", zorder=2)

    aa_seq = ["C", "K", "W", "R", "G", "C"]
    tx0, tw = 4.0, 2.75
    for idx, res in enumerate(aa_seq):
        rx = tx0 + idx * tw
        is_cys = (res == "C")
        fc = BRG_TINT if is_cys else "#F1F5F9"
        tc = BRG if is_cys else INK
        ec = BRG if is_cys else "#94A3B8"
        _draw_rounded_card(ax, rx, 43.4, tw - 0.14, 2.25, fc, ec, lw=0.65, radius=0.14, zorder=4)
        ax.text(rx + (tw - 0.14) * 0.5, 44.52, res, ha="center", va="center", fontsize=9.2, fontweight="bold", color=tc, zorder=5)

    _draw_arrow(ax, (7.7, 43.3), (7.7, 41.25), SLATE, lw=1.15, head_len=3.2, head_w=1.9, zorder=5)

    for k in (2, 1, 0):
        off = k * 0.45
        fc = "#FFFFFF" if k == 0 else ("#F1F5F9" if k == 1 else "#E6EEF6")
        ec = OXF if k == 0 else "#94A3B8"
        lw_p = 0.90 if k == 0 else 0.65
        _draw_rounded_card(ax, 4.0 + off, 35.9 + off, 6.9, 3.85, fc, ec, lw=lw_p, radius=0.20, zorder=4 + (2 - k))
    ax.text(7.45, 37.82, "ESM-2", ha="center", va="center", fontsize=9.3, fontweight="bold", color=OXF, zorder=8)
    ax.text(7.65, 34.25, "Frozen", ha="center", va="center", fontsize=8.9, style="italic", color=SLATE, zorder=6)

    _draw_arrow(ax, (12.0, 38.1), (13.6, 38.1), SLATE, lw=1.15, head_len=3.2, head_w=1.9, zorder=6)

    feat_vals = np.array([
        [0.88, 0.28, 0.62, 0.18, 0.45],
        [0.24, 0.92, 0.38, 0.72, 0.22],
        [0.58, 0.32, 0.86, 0.44, 0.68],
        [0.16, 0.74, 0.30, 0.90, 0.36],
        [0.42, 0.20, 0.64, 0.34, 0.84],
    ])
    mx0, my0, cw, ch = 13.85, 35.55, 1.38, 1.06
    for r in range(5):
        for c in range(5):
            fc = oxf_cmap(0.08 + 0.88 * feat_vals[r, c])
            ax.add_patch(Rectangle((mx0 + c * cw, my0 + (4 - r) * ch), cw - 0.08, ch - 0.08, facecolor=fc, edgecolor="none", linewidth=0, zorder=5))
    ax.text(17.3, 34.25, "L×160", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK, zorder=6)

    spec_h = [1.20, 2.05, 0.90, 2.35, 1.55, 1.90, 1.35, 1.75]
    ax.plot([3.9, 12.6], [29.85, 29.85], color=SLATE, lw=0.8, zorder=4)
    for idx, sh in enumerate(spec_h):
        sc = OXF_MID if idx % 2 == 1 else "#94A3B8"
        ax.add_patch(Rectangle((4.15 + idx * 1.03, 29.85), 0.72, sh, facecolor=sc, edgecolor="none", linewidth=0, zorder=5))
    ax.text(17.0, 31.0, "AAi + AAC", ha="center", va="center", fontsize=9.0, fontweight="bold", color=SLATE, zorder=6)

    verts = [
        (23.5, 36.8),
        (25.1, 43.2), (29.2, 43.2), (30.7, 39.0),
        (32.0, 35.2), (35.8, 35.3), (37.1, 39.9),
        (37.9, 42.6), (39.8, 41.8), (40.4, 38.2),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 9
    ribbon_path = MplPath(verts, codes)
    shadow_verts = [(vx + 0.35, vy - 0.45) for vx, vy in verts]
    ax.add_patch(PathPatch(MplPath(shadow_verts, codes), facecolor="none", edgecolor="#94A3B8", lw=3.8, alpha=0.22, capstyle="round", zorder=2))
    ax.add_patch(PathPatch(ribbon_path, facecolor="none", edgecolor="#C7D9EC", lw=9.6, alpha=0.45, capstyle="round", zorder=3))
    ax.add_patch(PathPatch(ribbon_path, facecolor="none", edgecolor="#9AB8D8", lw=5.8, alpha=0.42, capstyle="round", zorder=3))
    ax.add_patch(PathPatch(ribbon_path, facecolor="none", edgecolor=OXF, lw=3.2, capstyle="round", zorder=4))
    ax.add_patch(PathPatch(ribbon_path, facecolor="none", edgecolor="#E6EFF8", lw=0.85, alpha=0.92, capstyle="round", zorder=5))

    sc_stubs = [
        ((24.8, 40.0), (23.6, 41.6), SAGE),
        ((30.6, 38.5), (29.2, 36.4), IRIS),
        ((34.1, 36.3), (34.1, 38.5), BRG),
        ((39.5, 41.1), (40.6, 42.5), OXF_MID),
    ]
    for (x1, y1), (x2, y2), scol in sc_stubs:
        ax.plot([x1, x2], [y1, y2], color=SLATE, lw=0.95, zorder=5)
        ax.scatter([x2], [y2], s=30, color=scol, edgecolors="#FFFFFF", linewidths=0.65, zorder=6)

    cys1, cys2 = (27.3, 41.7), (36.8, 40.0)
    ss_path = MplPath([cys1, (30.5, 44.7), (34.0, 44.0), cys2], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(PathPatch(ss_path, facecolor="none", edgecolor=BRZ, lw=1.40, ls="--", zorder=6))
    ax.scatter([cys1[0], cys2[0]], [cys1[1], cys2[1]], s=54, color=BRZ, edgecolors="#FFFFFF", linewidths=0.8, zorder=7)
    ax.text(32.1, 44.7, "S–S", ha="center", va="center", fontsize=9.1, fontweight="bold", color=BRZ, zorder=8)

    ax.text(27.6, 31.15, "ESMFold 3D", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=6)
    for k_bar, c_bar in enumerate(["#DAE6F3", "#ADC5DF", "#7B9EC4", "#4E769E", "#2B4C7E"]):
        ax.add_patch(Rectangle((34.2 + k_bar * 1.18, 31.95), 1.12, 0.85, facecolor=c_bar, edgecolor="none", linewidth=0, zorder=5))
    ax.text(37.1, 30.75, "pLDDT", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OXF, zorder=6)

    ax.plot([63.0, 63.0], [32.7, 46.2], color=RULE, lw=0.75, ls=":", zorder=2)

    slots = [
        ("BB",   (48.2, 38.6), OXF_TINT,  OXF,  [(-1.2, 0.8), (-0.7, -1.0), (0.9, -0.7), (0.6, 1.0)]),
        ("Lnk",  (53.6, 42.1), SAGE_TINT, SAGE, [(-1.0, -0.5), (0.8, 0.8), (0.9, -0.7)]),
        ("Dist", (59.0, 38.6), BRG_TINT,  BRG,  [(-0.9, 0.7), (1.0, 0.6), (0.8, -0.9), (-0.6, -0.9)]),
    ]
    ax.plot([48.2, 53.6, 59.0], [38.6, 42.1, 38.6], color=SLATE, lw=1.4, zorder=4)
    for slbl, (sx, sy), sbg, sfill, atoms in slots:
        ax.add_patch(Circle((sx, sy), radius=2.45, facecolor=sbg, edgecolor=sfill, lw=0.68, ls="--", alpha=0.92, zorder=3))
        for ax_o, ay_o in atoms:
            ax.plot([sx, sx + ax_o], [sy, sy + ay_o], color="#94A3B8", lw=0.65, zorder=4)
            ax.scatter([sx + ax_o], [sy + ay_o], s=11, color=SLATE, zorder=5)
        ax.scatter([sx], [sy], s=70, color=sfill, edgecolors="#FFFFFF", linewidths=0.85, zorder=6)

    u_vec = np.array([2.9, 2.0])
    u_hat = u_vec / np.linalg.norm(u_vec)
    v_hat = np.array([-u_hat[1], u_hat[0]])
    p_org = np.array([59.0, 38.6])
    _draw_arrow(ax, tuple(p_org), tuple(p_org + 3.45 * u_hat), INK, lw=1.05, head_len=3.1, head_w=1.75, zorder=8)
    _draw_arrow(ax, tuple(p_org), tuple(p_org + 3.45 * v_hat), INK, lw=1.05, head_len=3.1, head_w=1.75, zorder=8)
    sq_a = p_org + 0.82 * u_hat
    sq_b = sq_a + 0.82 * v_hat
    sq_c = p_org + 0.82 * v_hat
    ax.plot([sq_a[0], sq_b[0], sq_c[0]], [sq_a[1], sq_b[1], sq_c[1]], color=SLATE, lw=0.7, zorder=7)
    ax.text(60.1, 44.3, "SO(3)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=8)

    ax.text(48.2, 34.85, "BB", ha="center", va="center", fontsize=9.1, fontweight="bold", color=OXF, zorder=6)
    ax.text(53.6, 45.65, "Lnk", ha="center", va="center", fontsize=9.1, fontweight="bold", color=SAGE, zorder=6)
    ax.text(59.0, 34.85, "Dist", ha="center", va="center", fontsize=9.1, fontweight="bold", color=BRG, zorder=6)
    ax.text(53.6, 32.85, "3L Slots · 54→96", ha="center", va="center", fontsize=8.9, fontweight="bold", color=INK, zorder=6)

    ax.add_patch(Ellipse((68.9, 39.4), width=10.2, height=7.8, facecolor="#F3F7FB", edgecolor=RULE, lw=0.75, ls="--", zorder=2))
    r_i = [(64.8, 38.4, OXF), (66.5, 41.5, SAGE), (68.0, 39.4, BRG)]
    r_j = [(73.0, 38.2, OXF), (71.4, 41.6, SAGE), (69.8, 36.8, BRG)]
    ax.plot([p[0] for p in r_i], [p[1] for p in r_i], color="#94A3B8", lw=0.95, zorder=4)
    ax.plot([p[0] for p in r_j], [p[1] for p in r_j], color="#94A3B8", lw=0.95, zorder=4)
    edge_curves = [
        (r_i[1][:2], r_j[1][:2], 0.28,  OXF,   "-",  1.25),
        (r_i[2][:2], r_j[1][:2], -0.22, BRZ,   "--", 1.25),
        (r_i[2][:2], r_j[2][:2], 0.25,  SAGE,  ":",  1.45),
        (r_i[0][:2], r_j[2][:2], 0.24,  MUTED, "-",  1.15),
    ]
    for p_a, p_b, rad, ecol, els, elw in edge_curves:
        ax.add_patch(FancyArrowPatch(
            p_a, p_b, arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
            color=ecol, lw=elw, ls=els, zorder=5,
        ))
    for px, py, pc in r_i + r_j:
        ax.scatter([px], [py], s=38, color=pc, edgecolors="#FFFFFF", linewidths=0.7, zorder=6)
    ax.text(68.9, 44.85, "≤10 Å Graph", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=7)

    rbf_x0, rbf_x1, rbf_y0, rbf_y1 = 75.0, 82.4, 36.7, 42.5
    ax.plot([rbf_x0, rbf_x1], [rbf_y0, rbf_y0], color=SLATE, lw=0.85, zorder=5)
    ax.plot([rbf_x0, rbf_x0], [rbf_y0, rbf_y1], color=SLATE, lw=0.85, zorder=5)
    rbf_x = np.linspace(rbf_x0 + 0.15, rbf_x1 - 0.15, 160)
    rbf_mus = [76.0, 77.1, 78.2, 79.3, 80.4, 81.5]
    rbf_tones = ["#2B4C7E", "#3E628E", "#52789E", "#698EB0", "#82A2BF", "#9CB6CE"]
    for mu, rc in zip(rbf_mus, rbf_tones):
        ry = rbf_y0 + 4.9 * np.exp(-0.5 * ((rbf_x - mu) / 0.70) ** 2)
        ax.fill_between(rbf_x, rbf_y0, ry, color=rc, alpha=0.13, zorder=3)
        ax.plot(rbf_x, ry, color=rc, lw=1.15, zorder=5)
    ax.text(78.7, 43.9, "16 RBF", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OXF, zorder=6)
    ax.text(77.9, 34.7, "26-D · pLDDT", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE, zorder=6)

    b_pills = [
        (46.0, 8.2, OXF_TINT,  OXF,   "Elec"),
        (55.4, 7.6, BRZ_TINT,  BRZ,   "S–S"),
        (64.2, 8.6, SAGE_TINT, SAGE,  "Hydro"),
        (74.0, 8.4, "#EEF2F6", SLATE, "Orient"),
    ]
    for kx, kw, kbg, kc, klbl in b_pills:
        _draw_rounded_card(ax, kx, 29.4, kw, 1.95, kbg, "none", lw=0.0, radius=0.30, zorder=4)
        ax.scatter([kx + 1.15], [30.38], s=24, color=kc, zorder=6)
        ax.text(kx + 2.05, 30.38, klbl, ha="left", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=6)

    ax.plot([22.5, 22.5], [5.4, 21.8], color=RULE, lw=0.75, ls=":", zorder=2)

    for k in (2, 1, 0):
        ox, oy = k * 0.78, k * 0.70
        fc = "#FFFFFF" if k == 0 else ("#F4F7FB" if k == 1 else "#EAEFF5")
        ec = SLATE if k == 0 else "#94A3B8"
        _draw_rounded_card(ax, 9.7 + ox, 9.1 + oy, 10.6, 8.7, fc, ec, lw=0.80 if k == 0 else 0.65, radius=0.20, zorder=3 + (2 - k))

    attn_mat = np.array([
        [0.94, 0.56, 0.14, 0.08, 0.22, 0.10],
        [0.52, 0.90, 0.60, 0.14, 0.10, 0.16],
        [0.14, 0.58, 0.96, 0.48, 0.18, 0.08],
        [0.08, 0.16, 0.50, 0.92, 0.62, 0.20],
        [0.24, 0.10, 0.18, 0.58, 0.88, 0.54],
        [0.12, 0.18, 0.10, 0.22, 0.52, 0.90],
    ])
    ax0, ay0, acw, ach = 10.30, 9.65, 1.56, 1.26
    for r in range(6):
        for c in range(6):
            fc = oxf_cmap(0.06 + 0.90 * attn_mat[r, c])
            ax.add_patch(Rectangle((ax0 + c * acw, ay0 + (5 - r) * ach), acw - 0.07, ach - 0.07, facecolor=fc, edgecolor="none", linewidth=0, zorder=6))

    for idx, bcol in enumerate([OXF, BRZ, SAGE, MUTED]):
        ax.add_patch(Rectangle((4.5, 10.2 + idx * 1.72), 1.65, 1.48, facecolor=bcol, edgecolor="none", linewidth=0, zorder=6))
    ax.text(5.32, 18.85, "+Bias", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=7)
    _draw_arrow(ax, (6.45, 13.6), (9.45, 13.6), SLATE, lw=1.2, rad=-0.10, head_len=3.4, head_w=2.0, zorder=7)
    ax.text(12.8, 6.25, "4H × 3 Layers (96)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=7)

    wx, wy, wr = 29.3, 14.0, 3.95
    ax.add_patch(Circle((wx, wy), radius=wr, facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.80, zorder=3))
    ax.plot([wx - wr + 0.25, wx + wr - 0.25], [wy, wy], color=RULE, lw=0.65, ls=":", zorder=4)
    ax.plot([wx, wx], [wy - wr + 0.25, wy + wr - 0.25], color=RULE, lw=0.65, ls=":", zorder=4)
    ax.add_patch(Arc((wx, wy), 2 * wr, 2 * wr, angle=0, theta1=72, theta2=222, color=BRG, lw=2.3, zorder=5))
    ax.add_patch(Arc((wx, wy), 2 * wr, 2 * wr, angle=0, theta1=228, theta2=424, color=OXF, lw=2.3, zorder=5))
    ax.scatter([wx], [wy], s=18, color=INK, zorder=7)

    _draw_arrow(ax, (wx, wy), (wx - 3.25, wy + 2.75), BRG, lw=1.55, head_len=3.7, head_w=2.1, zorder=8)
    _draw_arrow(ax, (wx, wy), (wx + 3.35, wy + 2.35), OXF, lw=1.55, head_len=3.7, head_w=2.1, zorder=8)
    ax.add_patch(Arc((wx, wy), 2.8, 2.8, angle=0, theta1=36, theta2=138, color=SLATE, lw=0.95, ls="--", zorder=7))
    ax.text(wx + 0.05, wy + 2.2, "θ", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK, zorder=8)
    ax.text(25.5, 19.45, "μ (hy)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BRG, zorder=8)
    ax.text(33.2, 19.45, "E (el)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OXF, zorder=8)

    rx, ry = 38.2, 14.9
    ax.add_patch(Arc((rx, ry), 4.6, 4.6, angle=0, theta1=32, theta2=312, color=IRIS, lw=1.10, zorder=6))
    _draw_arrow(ax, (rx + 1.55, ry + 1.55), (rx + 2.10, ry + 0.70), IRIS, lw=1.0, head_len=2.9, head_w=1.7, zorder=7)
    _draw_arrow(ax, (rx, ry), (rx + 1.60, ry), SLATE, lw=0.90, head_len=2.4, head_w=1.4, zorder=7)
    _draw_arrow(ax, (rx, ry), (rx, ry + 1.60), SLATE, lw=0.90, head_len=2.4, head_w=1.4, zorder=7)
    _draw_arrow(ax, (rx, ry), (rx - 1.10, ry - 1.00), SLATE, lw=0.90, head_len=2.4, head_w=1.4, zorder=7)
    ax.text(rx, 10.75, "SE(3)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=IRIS, zorder=7)

    ax.text(32.0, 6.25, "Surface Moments (4-D)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=7)

    gx, gy = 51.8, 17.45
    sx, sy = 61.4, 17.45
    ax.add_patch(Circle((gx, gy), radius=1.55, facecolor="#FFFFFF", edgecolor=INK, lw=0.95, zorder=6))
    ax.text(gx, gy, "⊙", ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK, zorder=7)

    ax.text(gx, 21.60, "pLDDT", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OXF, zorder=7)
    ax.add_patch(Rectangle((gx - 2.4, 20.30), 4.8, 0.56, facecolor="#E2E8F0", edgecolor="none", linewidth=0, zorder=5))
    ax.add_patch(Rectangle((gx - 2.4, 20.30), 3.35, 0.56, facecolor=OXF, edgecolor="none", linewidth=0, zorder=6))
    ax.plot([gx + 0.95, gx + 0.95], [20.12, 21.05], color=INK, lw=1.0, zorder=7)
    _draw_arrow(ax, (gx, 20.12), (gx, gy + 1.65), SLATE, lw=1.05, head_len=2.9, head_w=1.7, zorder=6)

    _draw_arrow(ax, (gx + 1.65, gy), (sx - 1.65, sy), INK, lw=1.2, head_len=3.3, head_w=1.9, zorder=6)
    ax.add_patch(Circle((sx, sy), radius=1.55, facecolor="#FFFFFF", edgecolor=INK, lw=0.95, zorder=6))
    ax.text(sx, sy, "+", ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK, zorder=7)

    _draw_arrow(ax, (sx + 1.65, sy), (68.05, sy), INK, lw=1.2, head_len=3.3, head_w=1.9, zorder=6)
    hx0, hy0, hcw, hch = 68.35, 15.50, 1.24, 0.80
    h_vals = np.array([
        [0.30, 0.82, 0.50, 0.22, 0.65],
        [0.74, 0.38, 0.92, 0.56, 0.28],
        [0.24, 0.68, 0.42, 0.88, 0.52],
        [0.58, 0.26, 0.78, 0.36, 0.94],
        [0.34, 0.62, 0.28, 0.72, 0.46],
    ])
    for r in range(5):
        for c in range(5):
            fc = fused_cmap(0.08 + 0.88 * h_vals[r, c])
            ax.add_patch(Rectangle((hx0 + c * hcw, hy0 + (4 - r) * hch), hcw - 0.07, hch - 0.07, facecolor=fc, edgecolor="none", linewidth=0, zorder=5))
    ax.text(78.8, 17.45, "H (160)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=INK, zorder=6)

    ax.plot([45.4, 82.2], [14.55, 14.55], color=RULE, lw=0.75, ls=":", zorder=2)
    ax.plot([71.4, 71.4, 53.6], [15.40, 14.55, 14.55], color=SLATE, lw=1.15, solid_joinstyle="round", zorder=6)
    _draw_arrow(ax, (53.6, 14.55), (53.6, 13.55), SLATE, lw=1.15, head_len=3.1, head_w=1.8, zorder=7)

    pk_vals = [0.65, 1.05, 0.80, 3.00, 0.95, 0.58, 1.05, 0.78, 0.90, 3.40, 1.15, 0.72, 0.88, 0.64]
    px0, pbw, pgap = 45.7, 0.70, 0.43
    pbase = 10.45
    ax.plot([45.4, 61.5], [pbase, pbase], color=SLATE, lw=0.85, zorder=4)
    for idx, pv in enumerate(pk_vals):
        is_pk = idx in (3, 9)
        col = BRG if is_pk else "#94A3B8"
        bx = px0 + idx * (pbw + pgap)
        ax.add_patch(Rectangle((bx, pbase), pbw, pv, facecolor=col, edgecolor="none", linewidth=0, zorder=5))
        if is_pk:
            ax.scatter([bx + pbw * 0.5], [pbase + pv + 0.14], s=20, color=BRG, zorder=6)
    ax.text(53.5, 12.30, "Peaks", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BRG, zorder=7)

    _draw_arrow(ax, (53.5, 10.35), (53.5, 9.45), SLATE, lw=1.05, head_len=2.9, head_w=1.7, zorder=6)

    seg_specs = [
        (45.25, 4.00, MUTED,   "Mean"),
        (49.40, 3.80, OXF_MID, "Max"),
        (53.35, 3.95, OXF,     "Peak"),
        (57.45, 4.25, BRG,     "Comp"),
    ]
    for sx_s, sw_s, sc_s, slbl_s in seg_specs:
        ax.add_patch(Rectangle((sx_s, 7.35), sw_s, 2.02, facecolor=sc_s, edgecolor="none", linewidth=0, zorder=6))
        ax.text(sx_s + sw_s * 0.5, 8.36, slbl_s, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#FFFFFF", zorder=7)
    ax.text(51.8, 5.75, "448-D Multi-Scale", ha="center", va="center", fontsize=8.9, fontweight="bold", color=INK, zorder=7)

    ax.plot([61.80, 62.75, 62.75], [8.36, 8.36, 11.0], color=SLATE, lw=1.2, solid_joinstyle="round", zorder=6)
    _draw_arrow(ax, (62.75, 11.0), (63.85, 11.0), SLATE, lw=1.2, head_len=3.2, head_w=1.85, zorder=7)

    funnel = Polygon(
        [(64.0, 12.85), (71.0, 11.85), (71.0, 10.15), (64.0, 9.15)],
        closed=True, facecolor=OXF_TINT, edgecolor=OXF, lw=0.95, zorder=5,
    )
    ax.add_patch(funnel)
    ax.plot([66.3, 66.3], [9.52, 12.48], color="#B7CAE0", lw=0.75, zorder=5)
    ax.plot([68.7, 68.7], [9.85, 12.15], color="#B7CAE0", lw=0.75, zorder=5)
    ax.text(67.35, 11.00, "256→1", ha="center", va="center", fontsize=8.9, fontweight="bold", color=OXF, zorder=6)
    ax.text(67.5, 13.70, "718K Params", ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE, zorder=6)
    _draw_arrow(ax, (71.15, 11.00), (72.90, 11.00), SLATE, lw=1.2, head_len=3.2, head_w=1.85, zorder=6)

    sx0, sx1, sy0, sy1 = 73.25, 81.85, 9.45, 13.05
    ax.plot([sx0, sx1], [sy0, sy0], color=SLATE, lw=0.85, zorder=4)
    ax.plot([sx0, sx0], [sy0, sy1], color=SLATE, lw=0.85, zorder=4)
    ax.plot([sx0, sx1], [0.5 * (sy0 + sy1), 0.5 * (sy0 + sy1)], color=RULE, lw=0.75, ls=":", zorder=4)
    for tx in (75.3, 77.5, 79.7):
        ax.plot([tx, tx], [sy0, sy0 - 0.25], color=SLATE, lw=0.7, zorder=4)
    sig_t = np.linspace(-4.5, 4.5, 90)
    sig_x = sx0 + 0.15 + (sig_t + 4.5) / 9.0 * (sx1 - sx0 - 0.30)
    sig_y = sy0 + (1.0 / (1.0 + np.exp(-sig_t))) * (sy1 - sy0)
    ax.plot(sig_x, sig_y, color=BRG, lw=1.65, zorder=6)
    dot_x = sx0 + 0.15 + (2.0 + 4.5) / 9.0 * (sx1 - sx0 - 0.30)
    dot_y = sy0 + (1.0 / (1.0 + math.exp(-2.0))) * (sy1 - sy0)
    ax.scatter([dot_x], [dot_y], s=36, color=BRG, edgecolors="#FFFFFF", linewidths=0.8, zorder=7)
    ax.text(74.9, 12.50, "ŷ", ha="center", va="center", fontsize=10.2, fontweight="bold", color=BRG, zorder=7)

    _draw_arrow(ax, (77.5, 9.25), (77.5, 8.05), SLATE, lw=1.1, head_len=2.9, head_w=1.75, zorder=6)

    _draw_rounded_card(ax, 63.7, 5.05, 8.55, 2.80, OXF, "none", lw=0.0, radius=0.25, zorder=5)
    ax.text(67.98, 6.45, "BCE (γ=0)", ha="center", va="center", fontsize=8.9, fontweight="bold", color="#FFFFFF", zorder=6)

    _draw_rounded_card(ax, 72.85, 5.05, 9.55, 2.80, "#FFFFFF", BRG, lw=0.90, radius=0.25, zorder=5)
    ax.text(77.62, 6.45, "Opt. γ=0.35", ha="center", va="center", fontsize=8.9, fontweight="bold", color=BRG, zorder=6)

    save_dual_format(fig, "fig1_model_architecture", dpi=300, tight=False, maximize_titles=False)


def draw_fig_toc(bundle: Dict[str, Dict]) -> None:
    models = bundle["metrics_summary"]["models"]
    e4 = bundle["mechanistic"]["E4_cysteine_subcohort_stratification"]

    pp_mcc = models[PRIMARY_KEY]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["mean"]
    pt_mcc = models["PeptiTox"]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["mean"]
    deb_c0 = e4[DEBIASED_KEY]["outer_test_full"]["Cys_eq_0"]["MCC_mean"]

    fig = plt.figure(figsize=(8.25 / 2.54, 4.45 / 2.54), dpi=600)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 82.5)
    ax.set_ylim(0.0, 44.5)
    ax.axis("off")

    OXF = "#2B4C7E"
    OXF_MID = "#4F759B"
    OXF_TINT = "#EEF3F9"
    BRG = "#914153"
    BRG_MID = "#B56274"
    BRG_TINT = "#FBF2F4"
    SAGE = "#2D6B64"
    SAGE_TINT = "#EDF6F4"
    BRZ = "#9D6833"
    INK = "#1E293B"
    SLATE = "#475569"
    MUTED = "#64748B"
    CARD_BG = "#F8FAFC"
    RULE = "#CBD5E1"

    oxf_cmap = LinearSegmentedColormap.from_list(
        "toc_oxf", ["#F8FAFC", "#DAE5F2", "#9AB5D2", "#557CA4", "#2B4C7E"], N=256
    )

    ax.add_patch(Rectangle((0.0, 0.0), 82.5, 44.5, facecolor="#FFFFFF", edgecolor="none", zorder=0))

    ax.text(
        1.5, 41.8, "ToxSlot3D",
        ha="left", va="center", fontsize=7.2, fontweight="bold", color=OXF, zorder=6,
    )

    cy, ch = 1.6, 36.2
    c1x, c1w = 1.4, 24.4
    c2x, c2w = 28.0, 26.2
    c3x, c3w = 56.4, 24.7

    panels = [
        (c1x, c1w, OXF,  CARD_BG,   "1  3D → 3-Slot"),
        (c2x, c2w, SAGE, CARD_BG,   "2  Scalar GATv2"),
        (c3x, c3w, BRG,  "#FDF9FA", "3  Peaks & Risk"),
    ]
    for px, pw, acc, pbg, ptitle in panels:
        _draw_rounded_card(ax, px, cy, pw, ch, pbg, "#DCE3EC", lw=0.65, radius=0.9, zorder=1)
        ax.plot([px + 0.5, px + pw - 0.5], [cy + ch, cy + ch], color=acc, lw=1.75, solid_capstyle="butt", zorder=3)
        ax.text(px + pw * 0.5, cy + ch - 2.3, ptitle, ha="center", va="center", fontsize=5.6, fontweight="bold", color=INK, zorder=5)

    skip_y = 39.75
    gutter_x = 55.3
    ax.plot([16.5, 16.5, gutter_x, gutter_x, 67.3], [cy + ch, skip_y, skip_y, 33.95, 33.95],
            color=OXF, lw=1.0, solid_joinstyle="round", zorder=6)
    _draw_arrow(ax, (67.3, 33.95), (67.3, 32.85), OXF, lw=1.0, head_len=2.1, head_w=1.3, zorder=7)
    ax.text(
        45.0, 41.9, "ESM-2 Residual Stream",
        ha="center", va="center", fontsize=5.2, fontweight="bold", color=OXF,
        bbox=dict(boxstyle="round,pad=0.16", facecolor=OXF_TINT, edgecolor="none"), zorder=7,
    )

    ax.plot([c1x + 1.2, c1x + c1w - 1.2], [20.4, 20.4], color=RULE, lw=0.55, ls=":", zorder=2)

    _draw_rounded_card(ax, c1x + 1.0, 29.8, 7.2, 3.4, "#FFFFFF", OXF, lw=0.65, radius=0.45, zorder=4)
    ax.text(c1x + 4.6, 31.5, "ESM-2", ha="center", va="center", fontsize=4.8, fontweight="bold", color=OXF, zorder=5)
    em_vals = [[0.85, 0.35, 0.60], [0.30, 0.90, 0.45], [0.65, 0.40, 0.80]]
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((c1x + 2.1 + c * 1.70, 23.6 + (2 - r) * 1.65), 1.50, 1.45,
                                   facecolor=oxf_cmap(em_vals[r][c]), edgecolor="none", linewidth=0, zorder=4))
    ax.text(c1x + 4.6, 21.8, "Frozen", ha="center", va="center", fontsize=4.6, style="italic", color=SLATE, zorder=5)

    verts = [
        (11.4, 25.4),
        (12.6, 31.1), (15.7, 30.9), (16.9, 27.1),
        (17.9, 23.8), (21.0, 23.9), (22.1, 28.2),
        (22.8, 30.6), (24.1, 29.9), (24.6, 26.6),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 9
    r_path = MplPath(verts, codes)
    ax.add_patch(PathPatch(r_path, facecolor="none", edgecolor="#C7D9EC", lw=5.6, alpha=0.52, capstyle="round", zorder=3))
    ax.add_patch(PathPatch(r_path, facecolor="none", edgecolor=OXF, lw=2.0, capstyle="round", zorder=4))
    ax.add_patch(PathPatch(r_path, facecolor="none", edgecolor="#E6EFF8", lw=0.55, alpha=0.90, capstyle="round", zorder=5))

    for (x1, y1), (x2, y2), sc in [
        ((12.3, 28.0), (11.3, 29.4), SAGE),
        ((16.9, 26.7), (15.8, 24.8), MUTED),
        ((19.6, 24.7), (19.7, 26.8), BRG),
        ((23.9, 29.1), (24.7, 30.4), OXF_MID),
    ]:
        ax.plot([x1, x2], [y1, y2], color=SLATE, lw=0.6, zorder=5)
        ax.scatter([x2], [y2], s=13, color=sc, edgecolors="#FFFFFF", linewidths=0.45, zorder=6)

    c1, c2 = (14.3, 29.7), (21.9, 28.2)
    ss_p = MplPath([c1, (16.9, 32.5), (19.7, 31.9), c2], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(PathPatch(ss_p, facecolor="none", edgecolor=BRZ, lw=1.0, ls="--", zorder=6))
    ax.scatter([c1[0], c2[0]], [c1[1], c2[1]], s=22, color=BRZ, edgecolors="#FFFFFF", linewidths=0.55, zorder=7)
    ax.text(18.2, 32.7, "S–S", ha="center", va="center", fontsize=4.9, fontweight="bold", color=BRZ, zorder=8)
    ax.text(18.2, 21.8, "ESMFold 3D", ha="center", va="center", fontsize=4.8, fontweight="bold", color=OXF, zorder=6)

    slots = [
        ("BB",   (5.8, 11.4),  OXF_TINT,  OXF,  [(-1.1, 0.75), (-0.65, -0.95), (0.85, -0.65), (0.55, 0.95)]),
        ("Lnk",  (12.4, 15.6), SAGE_TINT, SAGE, [(-0.95, -0.45), (0.75, 0.75), (0.85, -0.65)]),
        ("Dist", (18.9, 11.4), BRG_TINT,  BRG,  [(-0.85, 0.65), (0.95, 0.55), (0.75, -0.85), (-0.55, -0.85)]),
    ]
    ax.plot([5.8, 12.4, 18.9], [11.4, 15.6, 11.4], color=SLATE, lw=1.1, zorder=4)
    for slbl, (sx, sy), sbg, sfill, atoms in slots:
        ax.add_patch(Circle((sx, sy), radius=2.5, facecolor=sbg, edgecolor=sfill, lw=0.6, ls="--", alpha=0.92, zorder=3))
        for ax_o, ay_o in atoms:
            ax.plot([sx, sx + ax_o], [sy, sy + ay_o], color="#94A3B8", lw=0.5, zorder=4)
            ax.scatter([sx + ax_o], [sy + ay_o], s=5.5, color=SLATE, zorder=5)
        ax.scatter([sx], [sy], s=34, color=sfill, edgecolors="#FFFFFF", linewidths=0.65, zorder=6)

    u_hat = np.array([2.9, 2.0]) / math.hypot(2.9, 2.0)
    v_hat = np.array([-u_hat[1], u_hat[0]])
    p_org = np.array([18.9, 11.4])
    _draw_arrow(ax, tuple(p_org), tuple(p_org + 3.8 * u_hat), INK, lw=0.85, head_len=2.2, head_w=1.3, zorder=8)
    _draw_arrow(ax, tuple(p_org), tuple(p_org + 3.8 * v_hat), INK, lw=0.85, head_len=2.2, head_w=1.3, zorder=8)
    sq_a = p_org + 0.85 * u_hat
    sq_b = sq_a + 0.85 * v_hat
    sq_c = p_org + 0.85 * v_hat
    ax.plot([sq_a[0], sq_b[0], sq_c[0]], [sq_a[1], sq_b[1], sq_c[1]], color=SLATE, lw=0.5, zorder=7)
    ax.text(20.6, 17.8, "SO(3)", ha="center", va="center", fontsize=5.0, fontweight="bold", color=INK, zorder=8)

    ax.text(5.8, 7.1, "BB", ha="center", va="center", fontsize=5.2, fontweight="bold", color=OXF, zorder=6)
    ax.text(12.4, 11.4, "Lnk", ha="center", va="center", fontsize=5.2, fontweight="bold", color=SAGE, zorder=6)
    ax.text(18.9, 7.1, "Dist", ha="center", va="center", fontsize=5.2, fontweight="bold", color=BRG, zorder=6)
    ax.text(13.6, 3.8, "3L Slots · 26-D", ha="center", va="center", fontsize=4.9, fontweight="bold", color=SLATE, zorder=6)

    ax.plot([c2x + 1.1, c2x + c2w - 1.1], [17.4, 17.4], color=RULE, lw=0.55, ls=":", zorder=2)

    for k in (2, 1, 0):
        ox, oy = k * 0.55, k * 0.50
        fc = "#FFFFFF" if k == 0 else ("#F4F7FB" if k == 1 else "#EAEFF5")
        ec = SLATE if k == 0 else "#94A3B8"
        _draw_rounded_card(ax, 33.1 + ox, 21.8 + oy, 8.2, 7.9, fc, ec, lw=0.65 if k == 0 else 0.5, radius=0.25, zorder=3 + (2 - k))

    amat = np.array([
        [0.95, 0.55, 0.14, 0.20, 0.10],
        [0.50, 0.90, 0.58, 0.14, 0.16],
        [0.14, 0.56, 0.96, 0.50, 0.18],
        [0.22, 0.14, 0.52, 0.92, 0.56],
        [0.10, 0.18, 0.16, 0.54, 0.90],
    ])
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((33.6 + c * 1.44, 22.25 + (4 - r) * 1.38), 1.34, 1.28,
                                   facecolor=oxf_cmap(0.06 + 0.90 * amat[r, c]), edgecolor="none", linewidth=0, zorder=6))

    for idx, bcol in enumerate([OXF, BRZ, SAGE, MUTED]):
        ax.add_patch(Rectangle((29.5, 22.5 + idx * 1.66), 1.35, 1.42, facecolor=bcol, edgecolor="none", linewidth=0, zorder=6))
    ax.text(30.2, 31.1, "+Bias", ha="center", va="center", fontsize=4.5, fontweight="bold", color=INK, zorder=7)
    _draw_arrow(ax, (31.05, 25.8), (32.9, 25.8), SLATE, lw=0.8, head_len=2.1, head_w=1.2, zorder=7)
    ax.text(35.8, 19.3, "4H × 3L", ha="center", va="center", fontsize=4.7, fontweight="bold", color=INK, zorder=7)

    wx, wy, wr = 48.2, 26.2, 4.05
    ax.add_patch(Circle((wx, wy), radius=wr, facecolor="#FFFFFF", edgecolor="#94A3B8", lw=0.65, zorder=3))
    ax.plot([wx - wr + 0.25, wx + wr - 0.25], [wy, wy], color=RULE, lw=0.5, ls=":", zorder=4)
    ax.plot([wx, wx], [wy - wr + 0.25, wy + wr - 0.25], color=RULE, lw=0.5, ls=":", zorder=4)
    ax.add_patch(Arc((wx, wy), 2 * wr, 2 * wr, angle=0, theta1=72, theta2=222, color=BRG, lw=1.75, zorder=5))
    ax.add_patch(Arc((wx, wy), 2 * wr, 2 * wr, angle=0, theta1=228, theta2=424, color=OXF, lw=1.75, zorder=5))
    ax.scatter([wx], [wy], s=10, color=INK, zorder=7)
    _draw_arrow(ax, (wx, wy), (wx - 3.2, wy + 2.6), BRG, lw=1.1, head_len=2.5, head_w=1.4, zorder=8)
    _draw_arrow(ax, (wx, wy), (wx + 3.3, wy + 2.2), OXF, lw=1.1, head_len=2.5, head_w=1.4, zorder=8)
    ax.add_patch(Arc((wx, wy), 2.7, 2.7, angle=0, theta1=36, theta2=138, color=SLATE, lw=0.7, ls="--", zorder=7))
    ax.text(wx + 0.05, wy + 2.2, "θ", ha="center", va="center", fontsize=5.1, fontweight="bold", color=INK, zorder=8)
    ax.text(44.4, 31.2, "μ", ha="center", va="center", fontsize=5.3, fontweight="bold", color=BRG, zorder=8)
    ax.text(51.9, 31.2, "E", ha="center", va="center", fontsize=5.3, fontweight="bold", color=OXF, zorder=8)
    ax.text(48.2, 19.3, "SE(3) 4-D", ha="center", va="center", fontsize=4.7, fontweight="bold", color=INK, zorder=7)

    rx0, rx1, ry0, ry1 = 29.6, 39.4, 8.3, 14.0
    ax.plot([rx0, rx1], [ry0, ry0], color=SLATE, lw=0.7, zorder=5)
    ax.plot([rx0, rx0], [ry0, ry1], color=SLATE, lw=0.7, zorder=5)
    rbf_x = np.linspace(rx0 + 0.2, rx1 - 0.2, 120)
    for mu, rc in zip([30.7, 32.15, 33.6, 35.05, 36.5, 37.95], ["#2B4C7E", "#426690", "#5980A4", "#7296B7", "#8DACC8", "#A9C2D9"]):
        ry = ry0 + 4.7 * np.exp(-0.5 * ((rbf_x - mu) / 0.80) ** 2)
        ax.fill_between(rbf_x, ry0, ry, color=rc, alpha=0.14, zorder=3)
        ax.plot(rbf_x, ry, color=rc, lw=0.9, zorder=5)
    ax.text(34.5, 15.5, "16 RBF", ha="center", va="center", fontsize=4.7, fontweight="bold", color=OXF, zorder=6)

    gx0, gy0 = 42.3, 11.1
    ax.text(47.6, 15.5, "pLDDT Gate", ha="center", va="center", fontsize=4.7, fontweight="bold", color=OXF, zorder=6)
    ax.add_patch(Rectangle((gx0, gy0), 10.4, 1.55, facecolor="#E2E8F0", edgecolor="none", linewidth=0, zorder=4))
    ax.add_patch(Rectangle((gx0, gy0), 7.2, 1.55, facecolor=OXF, edgecolor="none", linewidth=0, zorder=5))
    ax.plot([gx0 + 7.2, gx0 + 7.2], [gy0 - 0.5, gy0 + 2.05], color=INK, lw=0.95, zorder=6)
    ax.text(47.6, 8.9, "0.25 + 0.75 cᵤcᵥ", ha="center", va="center", fontsize=4.4, color=SLATE, zorder=6)

    for kx, kc, klbl in [(29.1, OXF, "Elec"), (35.1, BRZ, "S–S"), (40.5, SAGE, "Hydro"), (47.3, MUTED, "Orient")]:
        ax.scatter([kx], [4.1], s=11, color=kc, zorder=6)
        ax.text(kx + 0.72, 4.1, klbl, ha="left", va="center", fontsize=4.25, fontweight="bold", color=INK, zorder=6)

    ax.plot([c3x + 1.1, c3x + c3w - 1.1], [15.3, 15.3], color=RULE, lw=0.55, ls=":", zorder=2)

    g_cx, s_cx, cir_y = 60.5, 67.3, 30.85
    ax.add_patch(Circle((g_cx, cir_y), radius=1.65, facecolor="#FFFFFF", edgecolor=INK, lw=0.75, zorder=6))
    ax.text(g_cx, cir_y, "⊙", ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK, zorder=7)
    _draw_arrow(ax, (g_cx + 1.75, cir_y), (s_cx - 1.75, cir_y), INK, lw=0.85, head_len=2.1, head_w=1.25, zorder=6)
    ax.add_patch(Circle((s_cx, cir_y), radius=1.65, facecolor="#FFFFFF", edgecolor=INK, lw=0.75, zorder=6))
    ax.text(s_cx, cir_y, "+", ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK, zorder=7)
    _draw_arrow(ax, (s_cx + 1.75, cir_y), (72.2, cir_y), INK, lw=0.85, head_len=2.1, head_w=1.25, zorder=6)
    for r in range(3):
        for c in range(3):
            col = BRG_MID if (r + c) % 2 == 0 else OXF_MID
            ax.add_patch(Rectangle((72.5 + c * 1.3, 29.05 + (2 - r) * 1.25), 1.15, 1.10, facecolor=col, edgecolor="none", linewidth=0, zorder=5))
    ax.text(78.5, cir_y, "H", ha="center", va="center", fontsize=5.4, fontweight="bold", color=INK, zorder=6)

    pk_vals = [0.95, 1.45, 1.15, 5.1, 1.35, 0.95, 1.65, 1.15, 5.8, 1.45, 1.05]
    px0, pbw, pgap, pbase = 57.6, 0.72, 0.34, 18.8
    ax.plot([57.3, 69.3], [pbase, pbase], color=SLATE, lw=0.7, zorder=4)
    for idx, pv in enumerate(pk_vals):
        is_pk = idx in (3, 8)
        col = BRG if is_pk else "#94A3B8"
        bx = px0 + idx * (pbw + pgap)
        ax.add_patch(Rectangle((bx, pbase), pbw, pv, facecolor=col, edgecolor="none", linewidth=0, zorder=5))
        if is_pk:
            ax.scatter([bx + pbw * 0.5], [pbase + pv + 0.35], s=10, color=BRG, zorder=6)
    ax.text(63.3, 26.6, "Peaks", ha="center", va="center", fontsize=5.0, fontweight="bold", color=BRG, zorder=7)
    ax.text(63.3, 17.0, "448-D", ha="center", va="center", fontsize=4.65, fontweight="bold", color=SLATE, zorder=7)

    _draw_arrow(ax, (69.5, 22.0), (71.0, 22.0), SLATE, lw=0.8, head_len=2.1, head_w=1.2, zorder=6)
    sx0, sx1, sy0, sy1 = 71.3, 79.8, 18.8, 25.4
    ax.plot([sx0, sx1], [sy0, sy0], color=SLATE, lw=0.7, zorder=4)
    ax.plot([sx0, sx0], [sy0, sy1], color=SLATE, lw=0.7, zorder=4)
    ax.plot([sx0, sx1], [0.5 * (sy0 + sy1), 0.5 * (sy0 + sy1)], color=RULE, lw=0.55, ls=":", zorder=4)
    st = np.linspace(-4.2, 4.2, 70)
    sx_c = sx0 + 0.2 + (st + 4.2) / 8.4 * (sx1 - sx0 - 0.4)
    sy_c = sy0 + (1.0 / (1.0 + np.exp(-st))) * (sy1 - sy0)
    ax.plot(sx_c, sy_c, color=BRG, lw=1.35, zorder=6)
    dx = sx0 + 0.2 + (2.0 + 4.2) / 8.4 * (sx1 - sx0 - 0.4)
    dy = sy0 + (1.0 / (1.0 + math.exp(-2.0))) * (sy1 - sy0)
    ax.scatter([dx], [dy], s=17, color=BRG, edgecolors="#FFFFFF", linewidths=0.55, zorder=7)
    ax.text(73.1, 24.4, "ŷ", ha="center", va="center", fontsize=6.2, fontweight="bold", color=BRG, zorder=7)
    ax.text(75.6, 17.0, "718K", ha="center", va="center", fontsize=4.65, fontweight="bold", color=SLATE, zorder=7)

    bx0, bw_max = 57.6, 22.2
    ax.add_patch(Rectangle((bx0, 11.2), bw_max * 0.54, 2.85, facecolor=BRG, edgecolor="none", linewidth=0, zorder=4))
    ax.text(bx0 + 0.65, 12.62, "ToxSlot3D", ha="left", va="center", fontsize=4.65, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(bx0 + bw_max * 0.54 + 0.65, 12.62, f"{pp_mcc:.3f}", ha="left", va="center", fontsize=5.0, fontweight="bold", color=BRG, zorder=5)

    ax.add_patch(Rectangle((bx0, 7.65), bw_max * 0.44, 2.85, facecolor=OXF_MID, edgecolor="none", linewidth=0, zorder=4))
    ax.text(bx0 + 0.65, 9.07, "PeptiTox", ha="left", va="center", fontsize=4.65, fontweight="bold", color="#FFFFFF", zorder=5)
    ax.text(bx0 + bw_max * 0.44 + 0.65, 9.07, f"{pt_mcc:.3f}", ha="left", va="center", fontsize=5.0, fontweight="bold", color=OXF, zorder=5)
    ax.text(79.9, 10.85, "MCC", ha="right", va="center", fontsize=4.5, fontweight="bold", color=SLATE, zorder=5)

    _draw_rounded_card(ax, 57.6, 2.9, 6.2, 3.55, OXF, "none", lw=0.0, radius=0.45, zorder=4)
    ax.text(60.7, 4.68, "γ=0", ha="center", va="center", fontsize=4.4, fontweight="bold", color="#FFFFFF", zorder=5)
    _draw_rounded_card(ax, 64.4, 2.9, 15.6, 3.55, "#FFFFFF", BRG, lw=0.75, radius=0.45, zorder=4)
    ax.text(72.2, 4.68, f"γ=.35 · Cys0 {deb_c0:.3f}", ha="center", va="center", fontsize=4.2, fontweight="bold", color=BRG, zorder=5)

    _draw_arrow(ax, (c1x + c1w + 0.15, 20.4), (c2x - 0.15, 20.4), OXF, lw=1.2, head_len=3.0, head_w=1.8, zorder=7)
    _draw_arrow(ax, (c2x + c2w + 0.15, 30.85), (g_cx - 1.8, 30.85), SAGE, lw=1.2, head_len=3.0, head_w=1.8, zorder=7)

    save_dual_format(fig, "fig_toc", dpi=600, tight=False, maximize_titles=False)


def _sig_star(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def draw_fig2_main_comparison(bundle: Dict[str, Dict]) -> None:
    P = MORANDI_PALETTE
    models = bundle["metrics_summary"]["models"]
    ext_keys = [m for m in MAIN_PLOT_ORDER if m != PRIMARY_KEY]
    sig_vs = compute_paired_holm_table(models, PRIMARY_KEY, ext_keys, scope="outer_test_full", metric="MCC")

    fig = plt.figure(figsize=(8.85, 3.72))
    axA = fig.add_axes([0.135, 0.315, 0.370, 0.595])
    axB = fig.add_axes([0.600, 0.315, 0.385, 0.595])

    y_pos = np.arange(len(MAIN_PLOT_ORDER))
    bar_h = 0.38
    cv_m, cv_s, te_m, te_s, c_prim, c_light, labels = [], [], [], [], [], [], []
    for mid in MAIN_PLOT_ORDER:
        cv = models[mid]["scopes"]["cv_val"]["fold_level"]["MCC"]
        te = models[mid]["scopes"]["outer_test_full"]["fold_level"]["MCC"]
        cv_m.append(cv["mean"])
        cv_s.append(cv["std"])
        te_m.append(te["mean"])
        te_s.append(te["std"])
        _, _, cp, cl, _ = PARADIGM_META[mid]
        c_prim.append(cp)
        c_light.append(cl)
        labels.append(DISPLAY_NAME[mid])

    err_kw = dict(elinewidth=0.75, ecolor="#425061", capthick=0.75, capsize=1.5)
    axA.barh(
        y_pos - bar_h * 0.50, cv_m, height=bar_h, xerr=cv_s,
        color=c_light, edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )
    axA.barh(
        y_pos + bar_h * 0.50, te_m, height=bar_h, xerr=te_s,
        color=c_prim, edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )

    for idx, (mid, tm, ts) in enumerate(zip(MAIN_PLOT_ORDER, te_m, te_s)):
        txt_col = P["prism_dark"] if mid == PRIMARY_KEY else P["slate_dark"]
        fw = "bold" if mid in {PRIMARY_KEY, "PeptiTox"} else "normal"
        tag = ""
        if mid != PRIMARY_KEY:
            st = _sig_star(float(sig_vs[mid]["p_ttest"]))
            tag = f" ({st})" if st == "ns" else f" {st}"
        axA.text(
            tm + ts + 0.005, idx + bar_h * 0.45, f"{tm:.4f}{tag}",
            va="center", ha="left", fontsize=8.6, fontweight=fw, color=txt_col,
        )

    for div_y in [0.5, 5.5, 8.5, 10.5]:
        axA.axhline(div_y, color="#D5DDE6", linestyle=":", linewidth=0.85, zorder=1)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(labels, fontsize=8.8)
    axA.invert_yaxis()
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(P["prism_dark"])
    axA.set_xlim(0.66, 0.972)
    axA.set_xticks([0.70, 0.78, 0.86, 0.94])
    axA.set_xlabel("MCC (Mean ± SD, 5 Folds)", fontsize=9.2)
    axA.set_title("A  Benchmark MCC", loc="left")
    style_clean_axes(axA, grid_axis="x")

    leg_A = [
        Rectangle((0, 0), 1, 1, facecolor=P["prism"], edgecolor="none", linewidth=0, label="Ours (#1)"),
        Rectangle((0, 0), 1, 1, facecolor=P["destin"], edgecolor="none", linewidth=0, label="3D+PLM"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphsformer"], edgecolor="none", linewidth=0, label="Classical"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphban"], edgecolor="none", linewidth=0, label="1D Seq."),
        Rectangle((0, 0), 1, 1, facecolor=P["drugban"], edgecolor="none", linewidth=0, label="2D Chem."),
        Rectangle((0, 0), 1, 1, facecolor="#B9C4D0", edgecolor="none", linewidth=0, label="CV / Test"),
    ]
    axA.legend(
        handles=leg_A, loc="upper center", bbox_to_anchor=(0.45, -0.215),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.55, handlelength=0.95, columnspacing=0.65, handletextpad=0.4,
    )

    neural_ids = [m for m in MAIN_PLOT_ORDER if int(models[m].get("trainable_parameters", 0) or 0) > 0]
    params_k = {m: float(models[m]["trainable_parameters"]) / 1000.0 for m in neural_ids}
    auroc_m = {m: float(models[m]["scopes"]["outer_test_full"]["fold_level"]["AUROC"]["mean"]) for m in neural_ids}
    bce_m = {m: float(models[m]["scopes"]["outer_test_full"]["fold_level"]["BCE"]["mean"]) for m in neural_ids}

    frontier_ids = ["Residue_GIN", "EGNN_PLM", PRIMARY_KEY]
    axB.plot(
        [params_k[m] for m in frontier_ids],
        [auroc_m[m] for m in frontier_ids],
        color=P["prism_dark"], linestyle="--", linewidth=1.35, alpha=0.85, zorder=2,
    )

    def _bce_to_size(b: float) -> float:
        return max(42.0, 44.0 / max(b, 0.18) - 52.0)

    for mid in neural_ids:
        _, _, cp, _, _ = PARADIGM_META[mid]
        sz = _bce_to_size(bce_m[mid])
        if mid == PRIMARY_KEY:
            axB.scatter(
                [params_k[mid]], [auroc_m[mid]], s=235, marker="*",
                color=P["prism"], edgecolors=P["prism_dark"], linewidths=0.95, zorder=7,
            )
        else:
            axB.scatter(
                [params_k[mid]], [auroc_m[mid]], s=sz, marker="o",
                color=cp, edgecolors="#FFFFFF", linewidths=0.8, zorder=5,
            )

    ann_specs = {
        PRIMARY_KEY: (1060.0, 0.9804, "left", "center", "ToxSlot3D (718K)"),
        "PeptiTox": (1680.0, 0.9736, "left", "center", "PeptiTox (1.48M)"),
        "EGNN_PLM": (510.0, 0.9752, "right", "center", "EGNN-PLM"),
        "Residue_GIN": (415.0, 0.9592, "center", "center", "Residue-GIN"),
        "GVP_PLM": (1180.0, 0.9665, "left", "center", "GVP-PLM"),
        "ToxGIN": (3450.0, 0.9595, "center", "center", "ToxGIN"),
        "ToxIBTL": (635.0, 0.9522, "right", "center", "ToxIBTL"),
        "CAPTP": (1820.0, 0.9548, "left", "center", "CAPTP"),
        "ATSE": (1480.0, 0.9445, "left", "center", "ATSE"),
        "ToxiPep": (2720.0, 0.9295, "center", "center", "ToxiPep (2.72M)"),
    }
    for mid, (tx, ty, ha, va, txt) in ann_specs.items():
        _, _, _, _, cd = PARADIGM_META[mid]
        fw = "bold" if mid in {PRIMARY_KEY, "PeptiTox"} else "normal"
        axB.annotate(
            txt,
            xy=(params_k[mid], auroc_m[mid]),
            xytext=(tx, ty),
            fontsize=8.6, fontweight=fw, color=cd, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color="#9AA6B5", lw=0.75),
            zorder=8,
        )

    axB.set_xscale("log")
    axB.set_xlim(240.0, 5600.0)
    axB.set_xticks([300, 500, 1000, 2000, 3500])
    axB.set_xticklabels(["300K", "500K", "1M", "2M", "3.5M"])
    axB.xaxis.set_minor_formatter(NullFormatter())
    axB.set_ylim(0.916, 0.985)
    axB.set_yticks([0.92, 0.94, 0.96, 0.98])
    axB.set_xlabel("Trainable Parameters (Log Scale)", fontsize=9.2)
    axB.set_ylabel("Held-Out AUROC", fontsize=9.2)
    axB.set_title("B  AUROC & Efficiency", loc="left")
    style_clean_axes(axB, grid_axis="both")

    leg_B = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=P["prism"], markeredgecolor=P["prism_dark"], markersize=9.5, label=f"Ours ({bce_m[PRIMARY_KEY]:.3f})"),
        Line2D([0], [0], color=P["prism_dark"], ls="--", lw=1.35, label="Pareto"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=P["destin"], markeredgecolor="#FFFFFF", markersize=math.sqrt(_bce_to_size(0.24)), label="BCE 0.24"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=P["graphban"], markeredgecolor="#FFFFFF", markersize=math.sqrt(_bce_to_size(0.30)), label="BCE 0.30"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=P["drugban"], markeredgecolor="#FFFFFF", markersize=math.sqrt(_bce_to_size(0.40)), label="BCE 0.40"),
    ]
    axB.legend(
        handles=leg_B, loc="upper center", bbox_to_anchor=(0.48, -0.215),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.55, handlelength=1.1, columnspacing=0.6, handletextpad=0.35,
    )

    fig.text(
        0.52, 0.008,
        "* raw p<0.05, ** p<0.01, *** p<0.001, ns p≥0.05 (paired t, df=4; Holm in Table 1)  |  Panel B: larger circle = lower BCE",
        ha="center", va="bottom", fontsize=8.55, style="italic", color=P["slate_mid"],
    )

    save_dual_format(fig, "fig2_main_comparison")


def draw_fig3_ablation_study(bundle: Dict[str, Dict]) -> None:
    P = MORANDI_PALETTE
    models = bundle["metrics_summary"]["models"]
    ab_contrasts = ABLATION_PLOT_ORDER[1:]
    sig_ot = compute_paired_holm_table(models, PRIMARY_KEY, ab_contrasts, scope="outer_test_full", metric="MCC")
    sig_cv = compute_paired_holm_table(models, PRIMARY_KEY, ab_contrasts, scope="cv_val", metric="MCC")

    fig = plt.figure(figsize=(8.95, 3.28))
    axA = fig.add_axes([0.205, 0.245, 0.225, 0.645])
    axB = fig.add_axes([0.625, 0.245, 0.168, 0.645])
    axB_ann = fig.add_axes([0.798, 0.245, 0.195, 0.645])

    y_pos = np.arange(len(ABLATION_PLOT_ORDER))
    bar_h = 0.37
    cv_m = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["mean"] for m in ABLATION_PLOT_ORDER]
    cv_s = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["std"] for m in ABLATION_PLOT_ORDER]
    te_m = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["mean"] for m in ABLATION_PLOT_ORDER]
    te_s = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["std"] for m in ABLATION_PLOT_ORDER]
    c_te = [PARADIGM_META[m][2] for m in ABLATION_PLOT_ORDER]
    c_cv = [PARADIGM_META[m][3] for m in ABLATION_PLOT_ORDER]

    err_kw = dict(elinewidth=0.78, ecolor="#425061", capthick=0.78, capsize=1.6)
    axA.barh(
        y_pos - bar_h * 0.50, cv_m, height=bar_h, xerr=cv_s,
        color=c_cv, edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )
    axA.barh(
        y_pos + bar_h * 0.50, te_m, height=bar_h, xerr=te_s,
        color=c_te, edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )

    for idx, (mid, tm, ts) in enumerate(zip(ABLATION_PLOT_ORDER, te_m, te_s)):
        fw = "bold" if mid in {PRIMARY_KEY, DEBIASED_KEY, "wo_MultiScale_Readout"} else "normal"
        col = (
            P["prism_dark"] if mid == PRIMARY_KEY else
            P["destin_dark"] if mid == DEBIASED_KEY else
            P["amber_dark"] if mid == "wo_MultiScale_Readout" else
            P["slate_dark"]
        )
        axA.text(tm + ts + 0.003, idx + bar_h * 0.45, f"{tm:.4f}", va="center", ha="left", fontsize=8.8, fontweight=fw, color=col)

    axA.axhline(0.5, color="#D5DDE6", linestyle=":", linewidth=0.9, zorder=1)

    def _ab_ylabel(mid: str) -> str:
        pk = f"{int(models[mid]['trainable_parameters'])/1000:.0f}K"
        if mid == PRIMARY_KEY:
            return f"ToxSlot3D ({pk}, γ=0)"
        if mid == DEBIASED_KEY:
            return f"ToxSlot3D-Deb. ({pk}, γ=.35)"
        if mid == "wo_3D_Branch":
            return f"w/o 3D Branch ({pk}, γ=0)"
        return f"{SHORT_PLOT_NAME[mid]} ({pk})"

    axA.set_yticks(y_pos)
    axA.set_yticklabels([_ab_ylabel(m) for m in ABLATION_PLOT_ORDER], fontsize=8.8)
    axA.invert_yaxis()
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(P["prism_dark"])
    axA.set_xlim(0.78, 0.930)
    axA.set_xticks([0.80, 0.84, 0.88])
    axA.tick_params(axis="x", labelsize=8.85)
    axA.set_xlabel("MCC (Mean ± SD, 5 Folds)", fontsize=9.2)
    axA.set_title("A  Ablation MCC", loc="left")
    style_clean_axes(axA, grid_axis="x")

    leg_A = [
        Rectangle((0, 0), 1, 1, facecolor=P["prism"], edgecolor="none", linewidth=0, label="Ours (γ=0)"),
        Rectangle((0, 0), 1, 1, facecolor=P["destin"], edgecolor="none", linewidth=0, label="Debias / Slot"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphban"], edgecolor="none", linewidth=0, label="Seq. (γ=0)"),
        Rectangle((0, 0), 1, 1, facecolor=P["drugban"], edgecolor="none", linewidth=0, label="Priors / Coords"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphsformer"], edgecolor="none", linewidth=0, label="Pot. / Readout"),
        Rectangle((0, 0), 1, 1, facecolor="#B9C4D0", edgecolor="none", linewidth=0, label="Top: CV / Bot: Test"),
    ]
    axA.legend(
        handles=leg_A, loc="upper center", bbox_to_anchor=(0.30, -0.22),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.8, handlelength=0.95, columnspacing=0.6, handletextpad=0.35,
    )

    y_c = np.arange(len(ab_contrasts))
    axB.axvline(0.0, color=P["slate_dark"], linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)
    axB_ann.axis("off")
    axB_ann.set_xlim(0.0, 1.08)
    axB_ann.set_ylim(len(ab_contrasts) - 0.5, -0.5)
    axB_ann.scatter([1.07], [0.0], alpha=0.0, s=1)

    for idx, mid in enumerate(ab_contrasts):
        ot = sig_ot[mid]
        cv = sig_cv[mid]

        d_ot = float(ot["delta_var_minus_ref"])
        lo_ot = float(ot["ci95_low"])
        hi_ot = float(ot["ci95_high"])
        p_ot = float(ot["p_ttest"])
        ref_better = int(ot["folds_ref_better"])

        d_cv = float(cv["delta_var_minus_ref"])
        lo_cv = float(cv["ci95_low"])
        hi_cv = float(cv["ci95_high"])

        off = 0.17
        axB.errorbar(
            d_cv, idx - off,
            xerr=[[max(0.0, d_cv - lo_cv)], [max(0.0, hi_cv - d_cv)]],
            fmt="o", color=P["destin_dark"], markerfacecolor=P["destin"],
            markersize=5.2, elinewidth=1.2, capsize=2.2, capthick=1.0, zorder=4,
        )
        is_sig = p_ot < 0.05
        m_col = P["amber_dark"] if is_sig else P["prism_dark"]
        m_fill = P["graphsformer"] if is_sig else P["prism"]
        axB.errorbar(
            d_ot, idx + off,
            xerr=[[max(0.0, d_ot - lo_ot)], [max(0.0, hi_ot - d_ot)]],
            fmt="s", color=m_col, markerfacecolor=m_fill,
            markersize=5.5, elinewidth=1.3, capsize=2.3, capthick=1.05, zorder=5,
        )

        star = "*" if is_sig else ""
        note = f"{d_ot:+.4f}{star} (p={p_ot:.3f}, {ref_better}/5)"
        axB_ann.text(
            0.02, idx, note, va="center", ha="left",
            fontsize=8.8,
            fontweight="bold" if is_sig else "normal",
            color=m_col if is_sig else P["slate_dark"],
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="#FAF5EA" if is_sig else "#F8FAFC",
                edgecolor="#DCE2E8", lw=0.6,
            ),
        )

    axB.set_yticks(y_c)
    axB.set_yticklabels([SHORT_PLOT_NAME[m] for m in ab_contrasts], fontsize=8.8)
    axB.set_ylim(len(ab_contrasts) - 0.5, -0.5)
    axB.set_xlim(-0.068, 0.015)
    axB.set_xticks([-0.06, -0.03, 0.00])
    axB.set_xticklabels(["-0.06", "-0.03", "0.00"])
    axB.tick_params(axis="x", labelsize=8.85)
    axB.set_xlabel("ΔMCC (Var. − Ours, 95% CI)", fontsize=9.1)
    axB.set_title("B  Fold ΔMCC", loc="left")
    style_clean_axes(axB, grid_axis="x")

    leg_B = [
        Line2D([0], [0], marker="o", color=P["destin_dark"], markerfacecolor=P["destin"], markersize=5.4, lw=1.2, label="5-Fold CV"),
        Line2D([0], [0], marker="s", color=P["prism_dark"], markerfacecolor=P["prism"], markersize=5.4, lw=1.3, label="Test (ns)"),
        Line2D([0], [0], marker="s", color=P["amber_dark"], markerfacecolor=P["graphsformer"], markersize=5.4, lw=1.3, label="Drop (raw p<0.05)"),
        Line2D([0], [0], color="none", label="5 struct. abl.: γ=0.35"),
    ]
    axB.legend(
        handles=leg_B, loc="upper center", bbox_to_anchor=(0.82, -0.22),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.8, handlelength=1.1, columnspacing=0.6, handletextpad=0.35,
    )

    save_dual_format(fig, "fig3_ablation_study")


def draw_fig4_cysteine_stratification(bundle: Dict[str, Dict]) -> None:
    P = MORANDI_PALETTE
    e4 = bundle["mechanistic"]["E4_cysteine_subcohort_stratification"]

    sel_models = [
        PRIMARY_KEY,
        DEBIASED_KEY,
        "wo_3D_Branch",
        "wo_MultiScale_Readout",
        "ESM2_LR",
        "PeptiTox",
        "Residue_GIN",
        "EGNN_PLM",
        "ToxGIN",
        "AAC_DPC_ET",
        "CAPTP",
        "ToxiPep",
    ]
    sel_labels = [
        "ToxSlot3D (γ=0)" if m == PRIMARY_KEY else
        "ToxSlot3D-Deb. (γ=.35)" if m == DEBIASED_KEY else
        SHORT_PLOT_NAME[m]
        for m in sel_models
    ]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(8.65, 3.42),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08},
    )

    y_pos = np.arange(len(sel_models))
    bh = 0.27
    c0_m = [e4[m]["outer_test_full"]["Cys_eq_0"]["MCC_mean"] for m in sel_models]
    c0_s = [e4[m]["outer_test_full"]["Cys_eq_0"]["MCC_std"] for m in sel_models]
    c1_m = [e4[m]["outer_test_full"]["Cys_eq_1"]["MCC_mean"] for m in sel_models]
    c1_s = [e4[m]["outer_test_full"]["Cys_eq_1"]["MCC_std"] for m in sel_models]
    c2_m = [e4[m]["outer_test_full"]["Cys_ge_2"]["MCC_mean"] for m in sel_models]
    c2_s = [e4[m]["outer_test_full"]["Cys_ge_2"]["MCC_std"] for m in sel_models]

    axA.axhspan(-0.48, 0.48, color=P["terra_bg"], zorder=0)
    axB.axhspan(-0.48, 0.48, color=P["terra_bg"], zorder=0)
    axA.axhspan(0.52, 1.48, color=P["mod1_bg"], zorder=0)
    axB.axhspan(0.52, 1.48, color=P["mod1_bg"], zorder=0)

    err_kw = dict(elinewidth=0.72, ecolor="#425061", capthick=0.72, capsize=1.35)
    axA.axvline(0.0, color=P["slate_mid"], linestyle="-", linewidth=0.7, zorder=1)
    axA.barh(
        y_pos - bh, c0_m, height=bh * 0.90, xerr=c0_s,
        color=P["graphsformer"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )
    axA.barh(
        y_pos, c1_m, height=bh * 0.90, xerr=c1_s,
        color=P["graphban"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )
    axA.barh(
        y_pos + bh, c2_m, height=bh * 0.90, xerr=c2_s,
        color=P["destin"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )

    for idx, (mid, m0, s0, m2, s2) in enumerate(zip(sel_models, c0_m, c0_s, c2_m, c2_s)):
        fw = "bold" if mid in {PRIMARY_KEY, DEBIASED_KEY, "PeptiTox"} else "normal"
        x0_pos = max(m0 + s0, 0.0) + (0.024 if m0 < 0 else 0.015)
        c0_txt = P["prism_dark"] if mid == DEBIASED_KEY else P["amber_dark"]
        c2_txt = P["prism_dark"] if mid == PRIMARY_KEY else P["destin_dark"]
        axA.text(x0_pos, idx - bh, f"{m0:.3f}", va="center", ha="left", fontsize=8.55, fontweight=fw, color=c0_txt)
        axA.text(m2 + s2 + 0.015, idx + bh, f"{m2:.3f}", va="center", ha="left", fontsize=8.55, fontweight=fw, color=c2_txt)

    axA.axhline(3.5, color="#D5DDE6", linestyle=":", linewidth=0.9, zorder=1)
    axA.set_yticks(y_pos)
    axA.set_yticklabels(sel_labels, fontsize=8.7)
    axA.invert_yaxis()
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(P["prism_dark"])
    axA.get_yticklabels()[1].set_fontweight("bold")
    axA.get_yticklabels()[1].set_color(P["destin_dark"])
    axA.set_xlim(-0.04, 1.03)
    axA.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axA.set_xlabel("Held-Out Stratified MCC (3 Seeds)", fontsize=9.2)
    axA.set_title("A  Cys-Stratified MCC", loc="left")
    style_clean_axes(axA, grid_axis="x")

    auc0_m = [e4[m]["outer_test_full"]["Cys_eq_0"]["AUROC_mean"] for m in sel_models]
    auc0_s = [e4[m]["outer_test_full"]["Cys_eq_0"]["AUROC_std"] for m in sel_models]
    auc2_m = [e4[m]["outer_test_full"]["Cys_ge_2"]["AUROC_mean"] for m in sel_models]
    auc2_s = [e4[m]["outer_test_full"]["Cys_ge_2"]["AUROC_std"] for m in sel_models]

    bh_b = 0.36
    axB.barh(
        y_pos - bh_b * 0.50, auc0_m, height=bh_b, xerr=auc0_s,
        color=P["graphsformer"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )
    axB.barh(
        y_pos + bh_b * 0.50, auc2_m, height=bh_b, xerr=auc2_s,
        color=P["destin"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3,
    )

    for idx, (mid, r0, r2) in enumerate(zip(sel_models, auc0_m, auc2_m)):
        gap = r2 - r0
        fw = "bold" if mid in {PRIMARY_KEY, DEBIASED_KEY, "ToxiPep"} else "normal"
        axB.text(
            0.985, idx, f"Δ={gap:+.3f}",
            va="center", ha="left", fontsize=8.55, fontweight=fw,
            color=P["prism_dark"] if mid == PRIMARY_KEY else (P["destin_dark"] if mid == DEBIASED_KEY else P["slate_dark"]),
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="#FAF3F5" if mid == PRIMARY_KEY else ("#F0F5FA" if mid == DEBIASED_KEY else "#F8FAFC"),
                edgecolor="#DCE2E8", lw=0.55,
            ),
        )

    axB.axhline(3.5, color="#D5DDE6", linestyle=":", linewidth=0.9, zorder=1)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([])
    axB.invert_yaxis()
    axB.set_xlim(0.62, 1.11)
    axB.set_xticks([0.65, 0.75, 0.85, 0.95])
    axB.set_xlabel("Held-Out AUROC & Gap (Cys≥2 − 0)", fontsize=9.2)
    axB.set_title("B  AUROC Stratum Gap", loc="left")
    style_clean_axes(axB, grid_axis="x")

    leg_all = [
        Rectangle((0, 0), 1, 1, facecolor=P["graphsformer"], edgecolor="none", linewidth=0, label="Cys=0 (n=1,330)"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphban"], edgecolor="none", linewidth=0, label="Cys=1 (n=300)"),
        Rectangle((0, 0), 1, 1, facecolor=P["destin"], edgecolor="none", linewidth=0, label="Cys≥2 (n=2,220)"),
        Rectangle((0, 0), 1, 1, facecolor=P["prism_light"], edgecolor="none", linewidth=0, label="Bands: Ours γ=0 / γ=.35 (12/20; Table 3)"),
    ]
    fig.legend(
        handles=leg_all, loc="upper center", bbox_to_anchor=(0.54, -0.02),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.55, handlelength=0.95, columnspacing=0.75, handletextpad=0.35,
    )

    save_dual_format(fig, "fig4_cysteine_stratification")


def draw_fig5_mechanistic_diagnostics(bundle: Dict[str, Dict]) -> None:
    P = MORANDI_PALETTE
    mech = bundle["mechanistic"]
    e1 = mech["E1_se3_invariance"]["models"]
    e2 = mech["E2_slot_and_physicochemical_perturbations"]["models"]
    e3 = mech["E3_four_channel_potential_counterfactuals"]
    p_phys = bundle["primary_physics"]

    fig = plt.figure(figsize=(8.85, 3.34))
    axA = fig.add_axes([0.145, 0.255, 0.205, 0.635])
    axB = fig.add_axes([0.465, 0.255, 0.195, 0.635])
    axC = fig.add_axes([0.745, 0.255, 0.235, 0.635])

    e1_models = [
        (PRIMARY_KEY, "ToxSlot3D"),
        (DEBIASED_KEY, "ToxSlot3D-Deb."),
        ("wo_SubResidue_Slots", "w/o Slots"),
        ("wo_Biophys_Potentials", "w/o Potentials"),
        ("wo_PhysChem_Priors", "w/o Priors"),
        ("wo_MultiScale_Readout", "w/o Readout"),
        ("PeptiTox", "PeptiTox"),
        ("GVP_PLM", "GVP-PLM"),
        ("EGNN_PLM", "EGNN-PLM"),
    ]
    y_a = np.arange(len(e1_models))
    diffs_p = [float(e1[m]["max_abs_prob_diff"]) for m, _ in e1_models]
    neg_log = [-math.log10(max(d, 1e-12)) for d in diffs_p]
    cols_a = [
        P["prism"] if m == PRIMARY_KEY else (
            P["drugban"] if m == DEBIASED_KEY else (
                P["destin"] if m in {"PeptiTox", "EGNN_PLM", "GVP_PLM"} else P["graphban"]
            )
        )
        for m, _ in e1_models
    ]

    axA.barh(y_a, neg_log, height=0.60, color=cols_a, edgecolor="none", linewidth=0, zorder=3)
    axA.axvline(4.0, color=P["prism_dark"], linestyle="--", linewidth=1.2, zorder=4)
    axA.text(4.25, 8.70, "10⁻⁴", ha="left", va="center", fontsize=8.7, fontweight="bold", color=P["prism_dark"])

    for idx, (val, d) in enumerate(zip(neg_log, diffs_p)):
        fw = "bold" if idx in {0, 1, 6} else "normal"
        col = P["prism_dark"] if idx == 0 else (P["drugban_dark"] if idx == 1 else (P["destin_dark"] if idx == 6 else P["slate_dark"]))
        axA.text(val + 0.22, idx, f"{d:.1e}", va="center", ha="left", fontsize=8.7, fontweight=fw, color=col)

    axA.set_yticks(y_a)
    axA.set_yticklabels([lbl for _, lbl in e1_models], fontsize=8.7)
    axA.set_ylim(9.2, -0.6)
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(P["prism_dark"])
    axA.get_yticklabels()[1].set_fontweight("bold")
    axA.get_yticklabels()[1].set_color(P["drugban_dark"])
    axA.set_xlim(0.0, 12.6)
    axA.set_xticks([0, 4, 8])
    axA.tick_params(axis="x", labelsize=8.75)
    axA.set_xlabel("−log₁₀(max |Δprob|)", fontsize=9.0)
    axA.set_title("A  SE(3) Symmetry", loc="left")
    style_clean_axes(axA, grid_axis="x")

    y_bot_box = -0.355
    tA = axA.text(
        0.50, y_bot_box,
        "17/17 PASS (<10⁻⁴)\n8 others = 0.00 prob",
        transform=axA.transAxes, ha="center", va="center", linespacing=1.32,
        fontsize=8.65, fontweight="bold", color=P["prism_dark"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FAF3F5", edgecolor=P["prism_dark"], lw=0.7),
    )

    pert_keys = [
        ("zero_plddt_conf", "No pLDDT\nGate"),
        ("zero_orient", "No Local\nFrames"),
        ("zero_exposure_sasa", "No Exposure\nProxy"),
        ("zero_charge_hydro", "No Charge/\nHydro."),
        ("scramble_inter_residue_coords", "Scrambled\nCoords"),
    ]
    y_b = np.arange(len(pert_keys))
    bh_b = 0.36
    d_pp = [float(e2[DEBIASED_KEY][k]["delta_MCC_vs_clean"]) for k, _ in pert_keys]
    d_wbp = [float(e2["wo_Biophys_Potentials"][k]["delta_MCC_vs_clean"]) for k, _ in pert_keys]

    axB.axvline(0.0, color=P["slate_dark"], linestyle="-", linewidth=0.95, zorder=2)
    axB.barh(y_b - bh_b * 0.52, d_pp, height=bh_b, color=P["prism"], edgecolor="none", linewidth=0, zorder=3)
    axB.barh(y_b + bh_b * 0.52, d_wbp, height=bh_b, color=P["graphsformer"], edgecolor="none", linewidth=0, zorder=3)

    for idx, (vp, vw) in enumerate(zip(d_pp, d_wbp)):
        if vp < -0.004:
            axB.text(vp - 0.0005, idx - bh_b * 0.52, f"{vp:+.4f}", va="center", ha="right", fontsize=8.7, fontweight="bold", color=P["prism_dark"])
        else:
            axB.text(max(vp, 0.0) + 0.0007, idx - bh_b * 0.52, f"{vp:+.4f}", va="center", ha="left", fontsize=8.7, fontweight="bold", color=P["prism_dark"])
        if vw < -0.0005:
            axB.text(vw - 0.0005, idx + bh_b * 0.52, f"{vw:+.4f}", va="center", ha="right", fontsize=8.7, color=P["amber_dark"])
        else:
            axB.text(max(vw, 0.0) + 0.0007, idx + bh_b * 0.52, f"{vw:+.4f}", va="center", ha="left", fontsize=8.7, color=P["amber_dark"])

    axB.set_yticks(y_b)
    axB.set_yticklabels([lbl for _, lbl in pert_keys], fontsize=8.7)
    axB.invert_yaxis()
    axB.set_xlim(-0.0275, 0.0118)
    axB.set_xticks([-0.02, -0.01, 0.00])
    axB.set_xticklabels(["-0.02", "-0.01", "0.00"])
    axB.tick_params(axis="x", labelsize=8.75)
    axB.set_xlabel("Fold-1 ΔMCC (γ=0.35)", fontsize=9.0)
    axB.set_title("B  Inference Probes", loc="left")
    style_clean_axes(axB, grid_axis="x")

    leg_B = [
        Rectangle((0, 0), 1, 1, facecolor=P["prism"], edgecolor="none", linewidth=0, label="Debiased (γ=0.35)"),
        Rectangle((0, 0), 1, 1, facecolor=P["graphsformer"], edgecolor="none", linewidth=0, label="w/o Potentials (γ=0.35)"),
    ]
    legB_obj = axB.legend(
        handles=leg_B, loc="center", bbox_to_anchor=(0.48, y_bot_box),
        ncol=1, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.65, borderaxespad=0.0, borderpad=0.45, labelspacing=0.36,
    )

    lp = e3["learned_parameters"]
    wn = lp["channel_weight_norms"]
    cf = e3["counterfactuals"]
    c_items = [
        ("rbf_cols7_22", "16-Bin\nRBF", 16, "Core"),
        ("orient_cols2_5", "Orient\n(4-ch)", 4, f"Δ{cf['no_orient']['delta_MCC_vs_all_4_on']:+.4f}"),
        ("elec_col0", "Elec\n(1-ch)", 1, f"Δ{cf['no_elec']['delta_MCC_vs_all_4_on']:+.4f}"),
        ("hydro_col6", "Hydro\n(1-ch)", 1, f"Δ{cf['no_hydro']['delta_MCC_vs_all_4_on']:+.4f}"),
        ("disulfide_col1", "S–S\n(1-ch)", 1, f"Δ{cf['no_disulfide']['delta_MCC_vs_all_4_on']:+.4f}"),
    ]
    y_c = np.arange(len(c_items))
    bh_c = 0.36
    raw_m = [float(wn[k]["mean"]) for k, _, _, _ in c_items]
    raw_s = [float(wn[k]["std"]) for k, _, _, _ in c_items]
    rms_m = [float(wn[k]["mean"]) / math.sqrt(dc) for k, _, dc, _ in c_items]
    rms_s = [float(wn[k]["std"]) / math.sqrt(dc) for k, _, dc, _ in c_items]

    err_kw = dict(elinewidth=0.75, ecolor="#425061", capthick=0.75, capsize=1.5)
    axC.barh(y_c - bh_c * 0.50, raw_m, height=bh_c, xerr=raw_s, color=P["destin_mid"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3)
    axC.barh(y_c + bh_c * 0.50, rms_m, height=bh_c, xerr=rms_s, color=P["prism"], edgecolor="none", linewidth=0, error_kw=err_kw, zorder=3)

    for idx, (rm, rs, pm, ps, (_, _, dc, cf_lbl)) in enumerate(zip(raw_m, raw_s, rms_m, rms_s, c_items)):
        if dc > 1:
            axC.text(rm + rs + 0.03, idx - 0.23, f"{rm:.2f}", va="center", ha="left", fontsize=8.65, color=P["destin_dark"])
            axC.text(pm + ps + 0.03, idx + 0.24, f"{pm:.2f} ({cf_lbl})", va="center", ha="left", fontsize=8.65, fontweight="bold", color=P["prism_dark"])
        else:
            axC.text(max(rm + rs, pm + ps) + 0.03, idx, f"{pm:.2f} ({cf_lbl})", va="center", ha="left", fontsize=8.65, fontweight="bold", color=P["prism_dark"])

    debye_prim = float(p_phys["debye_screening_length_A_mean"])
    debye_deb = float(lp["debye_screening_length_A_mean"])
    d_no4 = float(cf["no_all_4_potentials"]["delta_MCC_vs_all_4_on"])

    axC.set_yticks(y_c)
    axC.set_yticklabels([lbl for _, lbl, _, _ in c_items], fontsize=8.7)
    axC.set_ylim(4.65, -1.45)
    axC.set_xlim(0.0, 1.50)
    axC.set_xticks([0.0, 0.4, 0.8, 1.2])
    axC.tick_params(axis="x", labelsize=8.75)
    axC.set_xlabel("Attn Bias Norm (γ=0.35, 15-Run)", fontsize=8.95)
    axC.set_title("C  Attention Norms", loc="left")
    style_clean_axes(axC, grid_axis="x")

    leg_C = [
        Rectangle((0, 0), 1, 1, facecolor=P["destin_mid"], edgecolor="none", linewidth=0, label="Raw L₂"),
        Rectangle((0, 0), 1, 1, facecolor=P["prism"], edgecolor="none", linewidth=0, label="L₂/√d"),
    ]
    axC.legend(
        handles=leg_C, loc="upper center", bbox_to_anchor=(0.48, 0.995),
        ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.65, handlelength=0.9, columnspacing=0.55, handletextpad=0.35, borderpad=0.28,
    )
    tC = axC.text(
        0.42, y_bot_box,
        f"λD={debye_prim:.3f}Å (γ=0) / {debye_deb:.3f}Å (γ=.35)\nAll 4 Off Δ={d_no4:+.4f} (γ=.35)",
        transform=axC.transAxes, ha="center", va="center", linespacing=1.32,
        fontsize=8.65, fontweight="bold", color=P["amber_dark"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FAF5EA", edgecolor=P["amber_dark"], lw=0.7),
    )

    save_dual_format(fig, "fig5_mechanistic_diagnostics")


def draw_fig6_hemolysis_transfer(bundle: Dict[str, Dict]) -> None:
    P = MORANDI_PALETTE
    h32 = bundle["hemolysis32"]["models"]

    sel_models = [
        PRIMARY_KEY,
        DEBIASED_KEY,
        "wo_3D_Branch",
        "wo_Biophys_Potentials",
        "wo_MultiScale_Readout",
        "PeptiTox",
        "EGNN_PLM",
        "ToxGIN",
        "ESM2_LR",
        "CAPTP",
        "ToxiPep",
        "AAC_DPC_RF",
    ]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(8.65, 3.42),
        gridspec_kw={"width_ratios": [1.08, 1.02], "wspace": 0.08},
    )

    y_a = np.arange(len(sel_models))
    axA.axvline(0.0, color=P["slate_dark"], linestyle="--", linewidth=1.0, zorder=1)
    ab_set = {"wo_3D_Branch", "wo_Biophys_Potentials", "wo_MultiScale_Readout"}

    for idx, mid in enumerate(sel_models):
        ep = h32[mid]["bootstrap"]["endpoints"]["150uM"]
        pt = float(ep["point_spearman_r"])
        lo = float(ep["ci95_low"])
        hi = float(ep["ci95_high"])

        if mid == PRIMARY_KEY:
            c_fill, c_edge, mk, ms = P["prism"], P["prism_dark"], "D", 6.0
        elif mid == DEBIASED_KEY:
            c_fill, c_edge, mk, ms = P["destin"], P["destin_dark"], "D", 5.6
        elif mid in ab_set:
            c_fill, c_edge, mk, ms = P["graphban"], P["graphban_dark"], "s", 5.4
        else:
            _, _, c_fill, _, c_edge = PARADIGM_META[mid]
            mk, ms = "o", 5.3

        axA.errorbar(
            pt, idx, xerr=[[pt - lo], [hi - pt]],
            fmt=mk, color=c_edge, markerfacecolor=c_fill,
            markersize=ms, elinewidth=1.25, capsize=2.2, capthick=1.0, zorder=4,
        )
        axA.text(
            0.96, idx, f"{pt:+.3f}",
            va="center", ha="right", fontsize=8.55,
            fontweight="bold" if mid in {PRIMARY_KEY, DEBIASED_KEY, "ToxiPep", "AAC_DPC_RF"} else "normal",
            color=P["prism_dark"] if mid == PRIMARY_KEY else (P["destin_dark"] if mid == DEBIASED_KEY else P["slate_dark"]),
        )

    axA.axhline(4.5, color="#D5DDE6", linestyle=":", linewidth=0.9, zorder=1)
    axA.set_yticks(y_a)
    axA.set_yticklabels([SHORT_PLOT_NAME[m] for m in sel_models], fontsize=8.75)
    axA.invert_yaxis()
    axA.get_yticklabels()[0].set_fontweight("bold")
    axA.get_yticklabels()[0].set_color(P["prism_dark"])
    axA.get_yticklabels()[1].set_fontweight("bold")
    axA.get_yticklabels()[1].set_color(P["destin_dark"])
    axA.set_xlim(-0.88, 1.00)
    axA.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    axA.set_xlabel("Spearman ρ at 150 µM (95% Cluster CI)", fontsize=9.1)
    axA.set_title("A  Hemolysis-32 (150 µM)", loc="left")
    style_clean_axes(axA, grid_axis="x")

    ep_keys = ["50uM", "150uM", "250uM", "dose_AUC"]
    ep_labels = ["50 µM", "150 µM", "250 µM", "AUC"]
    mat = np.zeros((len(sel_models), len(ep_keys)), dtype=float)
    for r, mid in enumerate(sel_models):
        eps = h32[mid]["bootstrap"]["endpoints"]
        for c, ek in enumerate(ep_keys):
            mat[r, c] = float(eps[ek]["point_spearman_r"])

    div_norm = TwoSlopeNorm(vmin=-0.65, vcenter=0.0, vmax=0.65)
    im = axB.imshow(mat, cmap=REF_DIV_ROSE_TEAL_CMAP, norm=div_norm, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_col = "#FFFFFF" if abs(val) >= 0.40 else P["slate_dark"]
            fw = "bold" if r in {0, 1} else "normal"
            axB.text(c, r, f"{val:+.3f}", ha="center", va="center", fontsize=8.55, fontweight=fw, color=txt_col)

    axB.set_xticks(np.arange(len(ep_labels)))
    axB.set_xticklabels(ep_labels, fontsize=8.75, fontweight="bold")
    axB.set_yticks(np.arange(len(sel_models)))
    axB.set_yticklabels([])
    axB.set_title("B  Multi-Dose Spearman ρ", loc="left")
    for sp in axB.spines.values():
        sp.set_edgecolor(P["slate_mid"])
        sp.set_linewidth(0.8)

    cbar = fig.colorbar(im, ax=axB, fraction=0.052, pad=0.03)
    cbar.set_ticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    cbar.set_label("Spearman ρ (0 = White)", fontsize=8.9, fontweight="bold", color=P["slate_dark"])
    cbar.ax.tick_params(labelsize=8.55, colors=P["slate_dark"])

    leg_A = [
        Line2D([0], [0], marker="D", color=P["prism_dark"], markerfacecolor=P["prism"], markersize=5.8, lw=1.2, label="Ours (γ=0 / .35)"),
        Line2D([0], [0], marker="s", color=P["graphban_dark"], markerfacecolor=P["graphban"], markersize=5.4, lw=1.2, label="Ablations"),
        Line2D([0], [0], marker="o", color=P["destin_dark"], markerfacecolor=P["destin"], markersize=5.4, lw=1.2, label="Baselines (18/20 neg., 20/20 CIs span 0; full Table 4)"),
    ]
    fig.legend(
        handles=leg_A, loc="upper center", bbox_to_anchor=(0.54, -0.02),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#DCE2E8",
        fontsize=8.55, handlelength=1.1, columnspacing=0.7, handletextpad=0.35,
    )

    save_dual_format(fig, "fig6_hemolysis_transfer")


def _fmt_params(n: int) -> str:
    if not n or n <= 0:
        return "--"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    return f"{n:,}"


def _rank_format(
    values: Sequence[float],
    idx: int,
    lower_better: bool = False,
    stds: Optional[Sequence[float]] = None,
    fmt: str = ".4f",
) -> str:
    arr = np.array(values, dtype=float)
    order = np.argsort(arr) if lower_better else np.argsort(-arr)
    best_i = int(order[0])
    second_i = int(order[1]) if len(order) > 1 else -1
    val_num = f"{arr[idx]:{fmt}}"
    is_signed = fmt.startswith("+") or arr[idx] < 0
    if stds is not None:
        if arr[idx] < 0:
            val_str = f"${arr[idx]:{fmt}} \\pm {stds[idx]:.4f}$"
        else:
            val_str = f"{arr[idx]:{fmt}} $\\pm$ {stds[idx]:.4f}"
    else:
        val_str = f"${val_num}$" if is_signed else val_num
    if idx == best_i:
        if val_str.startswith("$") and val_str.endswith("$"):
            return f"$\\mathbf{{{val_str[1:-1]}}}$"
        return f"\\textbf{{{val_str}}}"
    if idx == second_i:
        return f"\\underline{{{val_str}}}"
    return val_str


def _tex_escape(s: str) -> str:
    return s.replace("&", "\\&")


def _fmt_pval(p: float) -> str:
    if p < 0.00005:
        return "<0.0001"
    return f"{p:.4f}"


def _compact_variant_tex(mid: str, bold_ours: bool = False, include_gamma: bool = False) -> str:
    if mid == PRIMARY_KEY:
        if include_gamma:
            return "\\textbf{\\shortstack[l]{ToxSlot3D\\\\($\\gamma=0.00$)}}" if bold_ours else "\\shortstack[l]{ToxSlot3D\\\\($\\gamma=0.00$)}"
        return "\\textbf{ToxSlot3D}" if bold_ours else "ToxSlot3D"
    if mid == DEBIASED_KEY:
        if include_gamma:
            return "\\shortstack[l]{ToxSlot3D-Debiased\\\\($\\gamma=0.35$)}"
        return "\\shortstack[l]{ToxSlot3D-\\\\Debiased}"
    wrap_map = {
        "wo_PhysChem_Priors": "\\shortstack[l]{w/o Physicochemical\\\\Priors}",
        "wo_Biophys_Potentials": "\\shortstack[l]{w/o Biophysical\\\\Potentials}",
        "wo_MultiScale_Readout": "\\shortstack[l]{w/o Multi-Scale\\\\Readout}",
        "wo_SubResidue_Slots": "\\shortstack[l]{w/o Sub-Residue\\\\Slots}",
    }
    if mid in wrap_map:
        return wrap_map[mid]
    return _tex_escape(DISPLAY_NAME[mid])


def generate_latex_tables(bundle: Dict[str, Dict]) -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stale_tex in ("table3_cysteine_e4.tex", "table4_mechanistic_hemolysis.tex"):
        p_stale = OUT_FIG_DIR / stale_tex
        if p_stale.exists():
            p_stale.unlink()

    models = bundle["metrics_summary"]["models"]
    e4 = bundle["mechanistic"]["E4_cysteine_subcohort_stratification"]
    h32 = bundle["hemolysis32"]["models"]

    t1_ids = TABLE1_ORDER
    ext_ids = [m for m in t1_ids if m != PRIMARY_KEY]
    sig_t1 = compute_paired_holm_table(models, PRIMARY_KEY, ext_ids, scope="outer_test_full", metric="MCC")

    te_mcc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["mean"] for m in t1_ids]
    te_mcc_s = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["std"] for m in t1_ids]
    te_auprc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["AUPRC"]["mean"] for m in t1_ids]
    te_auroc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["AUROC"]["mean"] for m in t1_ids]
    te_f1 = [models[m]["scopes"]["outer_test_full"]["fold_level"]["F1"]["mean"] for m in t1_ids]
    te_acc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["Accuracy"]["mean"] for m in t1_ids]
    te_bce = [models[m]["scopes"]["outer_test_full"]["fold_level"]["BCE"]["mean"] for m in t1_ids]
    te_brier = [models[m]["scopes"]["outer_test_full"]["fold_level"]["Brier"]["mean"] for m in t1_ids]
    cv_mcc = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["mean"] for m in t1_ids]
    cv_mcc_s = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["std"] for m in t1_ids]

    t1_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Multi-paradigm peptide toxicity benchmark comparison across homology-grouped folds. Metrics report fold-level mean $\\pm$ SD with paired two-sided $t$-test $p$-values and Holm--Bonferroni adjusted $p_{\\mathrm{Holm}}$ comparing held-out MCC against ToxSlot3D. Best values per column are in \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:main_sota}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\renewcommand{\\arraystretch}{1.18}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}llcccccccccc@{}}",
        "\\toprule",
        "Model & Paradigm & Params & \\shortstack{Held-Out\\\\MCC} & AUPRC & AUROC & F1 & ACC & \\shortstack{BCE\\\\$\\downarrow$} & \\shortstack{Brier\\\\$\\downarrow$} & \\shortstack{5-Fold\\\\CV MCC} & \\shortstack{$p$ / $p_{\\mathrm{Holm}}$\\\\vs. Ours} \\\\",
        "\\midrule",
    ]
    prev_par = None
    for idx, mid in enumerate(t1_ids):
        par_short = PARADIGM_META[mid][1]
        if prev_par is not None and par_short != prev_par:
            t1_lines.append("\\midrule")
        prev_par = par_short
        name = "\\textbf{ToxSlot3D}" if mid == PRIMARY_KEY else _tex_escape(DISPLAY_NAME[mid])
        p_str = _fmt_params(int(models[mid].get("trainable_parameters", 0) or 0))
        if mid == PRIMARY_KEY:
            pv_str = "--"
        else:
            s_rec = sig_t1[mid]
            pv_str = f"${_fmt_pval(float(s_rec['p_ttest']))}$/${_fmt_pval(float(s_rec['p_ttest_holm']))}$"
        row = " & ".join([
            name,
            par_short,
            p_str,
            _rank_format(te_mcc, idx, lower_better=False, stds=te_mcc_s),
            _rank_format(te_auprc, idx, lower_better=False),
            _rank_format(te_auroc, idx, lower_better=False),
            _rank_format(te_f1, idx, lower_better=False),
            _rank_format(te_acc, idx, lower_better=False),
            _rank_format(te_bce, idx, lower_better=True),
            _rank_format(te_brier, idx, lower_better=True),
            _rank_format(cv_mcc, idx, lower_better=False, stds=cv_mcc_s),
            pv_str,
        ])
        t1_lines.append(f"{row} \\\\")
    t1_lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    (OUT_FIG_DIR / "table1_main_sota.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    t2_ids = TABLE2_ORDER
    abl_cmp_ids = [m for m in t2_ids if m != PRIMARY_KEY]
    sig_t2 = compute_paired_holm_table(models, PRIMARY_KEY, abl_cmp_ids, scope="outer_test_full", metric="MCC")

    a_te = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["mean"] for m in t2_ids]
    a_te_s = [models[m]["scopes"]["outer_test_full"]["fold_level"]["MCC"]["std"] for m in t2_ids]
    a_auprc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["AUPRC"]["mean"] for m in t2_ids]
    a_auroc = [models[m]["scopes"]["outer_test_full"]["fold_level"]["AUROC"]["mean"] for m in t2_ids]
    a_bce = [models[m]["scopes"]["outer_test_full"]["fold_level"]["BCE"]["mean"] for m in t2_ids]
    a_brier = [models[m]["scopes"]["outer_test_full"]["fold_level"]["Brier"]["mean"] for m in t2_ids]
    a_cv = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["mean"] for m in t2_ids]
    a_cv_s = [models[m]["scopes"]["cv_val"]["fold_level"]["MCC"]["std"] for m in t2_ids]

    t2_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Controlled ablation study comparing standardized architectural and risk-weighted variants against primary ToxSlot3D across homology-grouped folds (fold-level mean $\\pm$ SD). $\\Delta$MCC reports the fold-paired difference relative to ToxSlot3D with paired $t$-test $p$, Holm--Bonferroni $p_{\\mathrm{Holm}}$, and fold wins. Best values per column are in \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:ablation}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.9pt}",
        "\\renewcommand{\\arraystretch}{1.18}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lcccccccccccc@{}}",
        "\\toprule",
        "Variant & $\\gamma$ & Params & \\shortstack{Held-Out\\\\MCC} & \\shortstack{$\\Delta$MCC\\\\vs. Ours} & AUPRC & AUROC & \\shortstack{BCE\\\\$\\downarrow$} & \\shortstack{Brier\\\\$\\downarrow$} & \\shortstack{5-Fold\\\\CV MCC} & \\shortstack{Raw\\\\$p$} & \\shortstack{Holm\\\\$p_{\\mathrm{Holm}}$} & Wins \\\\",
        "\\midrule",
    ]
    for idx, mid in enumerate(t2_ids):
        if mid == PRIMARY_KEY:
            t2_lines.append("\\midrule")
        v_name = _compact_variant_tex(mid, bold_ours=True, include_gamma=False)
        g_str = GAMMA_VAL[mid]
        p_str = _fmt_params(int(models[mid].get("trainable_parameters", 0) or 0))
        if mid == PRIMARY_KEY:
            d_str, pv_str, ph_str, w_str = "--", "--", "--", "--"
        else:
            ot_sig = sig_t2[mid]
            d_str = f"${float(ot_sig['delta_var_minus_ref']):+.4f}$"
            pv_str = f"${_fmt_pval(float(ot_sig['p_ttest']))}$"
            ph_str = f"${_fmt_pval(float(ot_sig['p_ttest_holm']))}$"
            w_str = f"{int(ot_sig['folds_ref_better'])}/5"
        row = " & ".join([
            v_name,
            g_str,
            p_str,
            _rank_format(a_te, idx, lower_better=False, stds=a_te_s),
            d_str,
            _rank_format(a_auprc, idx, lower_better=False),
            _rank_format(a_auroc, idx, lower_better=False),
            _rank_format(a_bce, idx, lower_better=True),
            _rank_format(a_brier, idx, lower_better=True),
            _rank_format(a_cv, idx, lower_better=False, stds=a_cv_s),
            pv_str,
            ph_str,
            w_str,
        ])
        t2_lines.append(f"{row} \\\\")
    t2_lines.extend([
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    (OUT_FIG_DIR / "table2_ablation.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    t3_ids = ALL20_TABLE_ORDER
    c0_mcc = [e4[m]["outer_test_full"]["Cys_eq_0"]["MCC_mean"] for m in t3_ids]
    c0_mcc_s = [e4[m]["outer_test_full"]["Cys_eq_0"]["MCC_std"] for m in t3_ids]
    c0_auc = [e4[m]["outer_test_full"]["Cys_eq_0"]["AUROC_mean"] for m in t3_ids]
    c1_mcc = [e4[m]["outer_test_full"]["Cys_eq_1"]["MCC_mean"] for m in t3_ids]
    c2_mcc = [e4[m]["outer_test_full"]["Cys_ge_2"]["MCC_mean"] for m in t3_ids]
    c2_mcc_s = [e4[m]["outer_test_full"]["Cys_ge_2"]["MCC_std"] for m in t3_ids]
    c2_auc = [e4[m]["outer_test_full"]["Cys_ge_2"]["AUROC_mean"] for m in t3_ids]
    d_auc = [c2 - c0 for c2, c0 in zip(c2_auc, c0_auc)]

    t3_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Cysteine-stratified held-out generalization across cysteine-free, single-cysteine, and disulfide-rich peptide subsets (mean $\\pm$ SD across random seeds). Both ToxSlot3D configurations appear below the lower horizontal rule. Best values per column are in \\textbf{bold} and second-best are \\underline{underlined}.}",
        "\\label{tab:cysteine_stratified}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\renewcommand{\\arraystretch}{1.15}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        "Model & \\shortstack{Cys = 0\\\\MCC} & \\shortstack{Cys = 0\\\\AUROC} & \\shortstack{Cys = 1\\\\MCC} & \\shortstack{Cys $\\ge$ 2\\\\MCC} & \\shortstack{Cys $\\ge$ 2\\\\AUROC} & \\shortstack{$\\Delta$AUROC $\\downarrow$\\\\(Cys $\\ge$ 2 $-$ 0)} \\\\",
        "\\midrule",
    ]
    for idx, mid in enumerate(t3_ids):
        if idx in (12, 18):
            t3_lines.append("\\midrule")
        if mid == PRIMARY_KEY:
            name = "\\textbf{\\shortstack[l]{ToxSlot3D\\\\($\\gamma=0.00$)}}"
        elif mid == DEBIASED_KEY:
            name = "\\shortstack[l]{ToxSlot3D-Debiased\\\\($\\gamma=0.35$)}"
        else:
            name = _tex_escape(DISPLAY_NAME[mid])
        row = " & ".join([
            name,
            _rank_format(c0_mcc, idx, lower_better=False, stds=c0_mcc_s),
            _rank_format(c0_auc, idx, lower_better=False),
            _rank_format(c1_mcc, idx, lower_better=False),
            _rank_format(c2_mcc, idx, lower_better=False, stds=c2_mcc_s),
            _rank_format(c2_auc, idx, lower_better=False),
            _rank_format(d_auc, idx, lower_better=True, fmt="+.4f"),
        ])
        t3_lines.append(f"{row} \\\\")
    t3_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (OUT_FIG_DIR / "table3_cysteine_stratified.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    t4_ids = ALL20_TABLE_ORDER
    t4_lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Zero-shot cross-endpoint transfer evaluation on the external Hemolysis-32 panel across test concentrations and dose-response AUC. Run-level entries report mean $\\pm$ SD Spearman $\\rho$ across trained models, and ensemble entries report Spearman $\\rho$ of mean predicted probabilities with sequence-cluster bootstrap confidence intervals.}",
        "\\label{tab:hemolysis_transfer}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\renewcommand{\\arraystretch}{1.15}",
        "\\begin{tabular}{@{}llcccccc@{}}",
        "\\toprule",
        "Model & Group & \\shortstack{Run $\\rho$\\\\($150\\,\\mu\\mathrm{M}$)} & \\shortstack{Ens. $\\rho$\\\\($50\\,\\mu\\mathrm{M}$)} & \\shortstack{Ens. $\\rho$\\\\($150\\,\\mu\\mathrm{M}$)} & \\shortstack{$150\\,\\mu\\mathrm{M}$\\\\95\\% Cluster CI} & \\shortstack{Ens. $\\rho$\\\\($250\\,\\mu\\mathrm{M}$)} & \\shortstack{Ens. $\\rho$\\\\(Dose-AUC)} \\\\",
        "\\midrule",
    ]
    for idx, mid in enumerate(t4_ids):
        if idx in (12, 18):
            t4_lines.append("\\midrule")
        name = _compact_variant_tex(mid, bold_ours=True, include_gamma=False)
        grp = PARADIGM_META[mid][1]
        rec = h32[mid]
        run_m = float(rec["run_spearman_150uM_mean"])
        run_s = float(rec["run_spearman_150uM_std"])
        ep = rec["bootstrap"]["endpoints"]
        r50 = float(ep["50uM"]["point_spearman_r"])
        r150 = float(ep["150uM"]["point_spearman_r"])
        lo150 = float(ep["150uM"]["ci95_low"])
        hi150 = float(ep["150uM"]["ci95_high"])
        r250 = float(ep["250uM"]["point_spearman_r"])
        rauc = float(ep["dose_AUC"]["point_spearman_r"])
        row = " & ".join([
            name,
            grp,
            f"${run_m:+.4f} \\pm {run_s:.4f}$",
            f"${r50:+.4f}$",
            f"${r150:+.4f}$",
            f"$[{lo150:+.3f},\\,{hi150:+.3f}]$",
            f"${r250:+.4f}$",
            f"${rauc:+.4f}$",
        ])
        t4_lines.append(f"{row} \\\\")
    t4_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (OUT_FIG_DIR / "table4_hemolysis_transfer.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
    print("[SAVED] table1_main_sota.tex, table2_ablation.tex, table3_cysteine_stratified.tex, table4_hemolysis_transfer.tex")


def draw_fig7_pymol_3d_interpretability() -> None:
    interp_dir = ROOT / "research/04_server_results/interpretability_3d"
    interp_data = json.loads((interp_dir / "interpretability_results.json").read_text(encoding="utf-8"))
    manifest = json.loads((interp_dir / "pymol_outputs/pymol_render_manifest.json").read_text(encoding="utf-8"))
    renders = {r["name"]: r for r in manifest["renders"]}

    rec_cup = [r for r in interp_data["peptides"] if r["short_id"] == "PEPTITOX_125054ced"][0]
    rec_pard = [r for r in interp_data["peptides"] if r["short_id"] == "PEPTITOX_71356d7a5"][0]

    im_pn1a = np.asarray(Image.open(renders["U5-ctenitoxin-Pn1a"]["clean_png"]).convert("RGB"))
    im_btx = np.asarray(Image.open(renders["kappa-Conotoxin BtX"]["clean_png"]).convert("RGB"))
    im_cup = np.asarray(Image.open(renders["Cupiennin-1d"]["clean_png"]).convert("RGB"))
    im_pard = np.asarray(Image.open(renders["Pardaxin P5"]["clean_png"]).convert("RGB"))

    pts_pn1a = renders["U5-ctenitoxin-Pn1a"]["norm_pts"]
    pts_btx = renders["kappa-Conotoxin BtX"]["norm_pts"]
    pts_cup = renders["Cupiennin-1d"]["norm_pts"]
    pts_pard = renders["Pardaxin P5"]["norm_pts"]

    fig = plt.figure(figsize=(8.80, 6.45))
    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[1.00, 1.12, 0.145],
        width_ratios=[1.00, 1.00],
        hspace=0.19,
        wspace=0.185,
        left=0.056, right=0.988, top=0.945, bottom=0.032,
    )

    rose_deep = MORANDI_PALETTE["prism_dark"]
    rose_mid = MORANDI_PALETTE["prism"]
    blue_mid = MORANDI_PALETTE["destin"]
    amber_deep = MORANDI_PALETTE["amber_dark"]
    teal_deep = MORANDI_PALETTE["graphban_dark"]
    slate_dark = MORANDI_PALETTE["slate_dark"]

    def _style_3d_ax(ax, title: str) -> None:
        ax.set_facecolor("#FFFFFF")
        for sp in ax.spines.values():
            sp.set_color("#D5DCE4")
            sp.set_linewidth(0.7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, loc="left", fontweight="bold")

    axA = fig.add_subplot(gs[0, 0])
    _style_3d_ax(axA, "A  ICK Neurotoxin: U5-ctenitoxin-Pn1a (Cys = 6)")

    h1, w1 = im_pn1a.shape[:2]
    ar1 = w1 / float(h1)
    img_w_a = 0.64
    img_h_a = img_w_a * (3.85 / 2.38) / ar1
    x0_a, y0_a = 0.47 - 0.5 * img_w_a, 0.45 - 0.5 * img_h_a
    x1_a, y1_a = x0_a + img_w_a, y0_a + img_h_a
    axA.imshow(im_pn1a, extent=[x0_a, x1_a, y0_a, y1_a], aspect="auto", interpolation="lanczos", zorder=1)

    def map_a(key: str) -> Tuple[float, float]:
        nx, ny = pts_pn1a[key]
        return (x0_a + nx * (x1_a - x0_a), y1_a - ny * (y1_a - y0_a))

    callouts_a = [
        ("E13", "Glu13 (+0.08)", (0.98, 0.80), rose_deep, "right"),
        ("SS_9_21", "Cys9–21 (2.34 Å)\nCys9 (+0.25)", (0.02, 0.72), amber_deep, "left"),
        ("SS_15_30", "Cys15–30 (1.86 Å)\nCys15 (+0.19)", (0.98, 0.61), amber_deep, "right"),
        ("K18", "Lys18–Trp32\n(GATv2, 6.87 Å)", (0.98, 0.37), teal_deep, "right"),
        ("SS_3_16", "Cys3–16 (2.97 Å)\nCys16 (+0.16)", (0.98, 0.13), amber_deep, "right"),
        ("K7", "Lys7 (+0.13)", (0.02, 0.30), rose_deep, "left"),
        ("F6", "Phe6 (+0.09)", (0.02, 0.10), rose_deep, "left"),
    ]
    for key, label, (tx, ty), col, ha in callouts_a:
        px, py = map_a(key)
        axA.annotate(
            label, xy=(px, py), xytext=(tx, ty),
            fontsize=8.7, fontweight="bold" if col == rose_deep else "normal",
            color=col, ha=ha, va="center", linespacing=1.06,
            arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=col, lw=0.85, shrinkA=2, shrinkB=3),
            zorder=4,
        )
    axA.text(
        0.50, 0.968,
        "ToxSlot3D 0.949  |  PeptiTox 0.840  |  pLDDT 80.3",
        fontsize=8.7, fontweight="bold", color=slate_dark, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F5F7FA", edgecolor="#D5DCE4", lw=0.6),
        zorder=5,
    )

    axB = fig.add_subplot(gs[0, 1])
    _style_3d_ax(axB, "B  BK-Channel Opener: κ-BtX (Cys = 8)")

    h2, w2 = im_btx.shape[:2]
    ar2 = w2 / float(h2)
    img_w_b = 0.62
    img_h_b = img_w_b * (3.85 / 2.38) / ar2
    x0_b, y0_b = 0.47 - 0.5 * img_w_b, 0.45 - 0.5 * img_h_b
    x1_b, y1_b = x0_b + img_w_b, y0_b + img_h_b
    axB.imshow(im_btx, extent=[x0_b, x1_b, y0_b, y1_b], aspect="auto", interpolation="lanczos", zorder=1)

    def map_b(key: str) -> Tuple[float, float]:
        nx, ny = pts_btx[key]
        return (x0_b + nx * (x1_b - x0_b), y1_b - ny * (y1_b - y0_b))

    callouts_b = [
        ("SS_1_15", "Cys1–15 (2.05 Å)\nCys15 (+0.20)", (0.98, 0.78), amber_deep, "right"),
        ("T6", "Gly5 (+0.23)\nThr6 (+0.16)", (0.98, 0.55), rose_deep, "right"),
        ("R2", "Arg2 (+0.24)", (0.98, 0.34), rose_deep, "right"),
        ("E9", "Glu9 (+0.10)", (0.98, 0.13), rose_deep, "right"),
        ("SS_14_24", "Cys14–24 (2.08 Å)", (0.02, 0.80), amber_deep, "left"),
        ("SS_20_28", "Cys20–28 (1.34 Å*)", (0.02, 0.65), amber_deep, "left"),
        ("GAT_W21_P31", "Trp21–Pro31\n(GATv2, 7.39 Å)", (0.02, 0.22), teal_deep, "left"),
        ("SS_8_19", "Cys8–19 (2.40 Å*)", (0.44, 0.08), amber_deep, "center"),
    ]
    for key, label, (tx, ty), col, ha in callouts_b:
        px, py = map_b(key)
        axB.annotate(
            label, xy=(px, py), xytext=(tx, ty),
            fontsize=8.7, fontweight="bold" if col == rose_deep else "normal",
            color=col, ha=ha, va="center", linespacing=1.06,
            arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=col, lw=0.85, shrinkA=2, shrinkB=3),
            zorder=4,
        )
    axB.text(
        0.50, 0.968,
        "ToxSlot3D 0.998  |  PeptiTox 0.994  |  pLDDT 77.3",
        fontsize=8.7, fontweight="bold", color=slate_dark, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F5F7FA", edgecolor="#D5DCE4", lw=0.6),
        zorder=5,
    )

    gsC = gs[1, 0].subgridspec(2, 1, height_ratios=[1.58, 0.66], hspace=0.09)
    axC_top = fig.add_subplot(gsC[0, 0])
    _style_3d_ax(axC_top, "C  Helical Cytolysin: Cupiennin-1d (Cys = 0)")

    h3, w3 = im_cup.shape[:2]
    ar3 = w3 / float(h3)
    img_w_c = 0.86
    img_h_c = img_w_c * (3.85 / 1.80) / ar3
    x0_c, y0_c = 0.50 - 0.5 * img_w_c, 0.43 - 0.5 * img_h_c
    x1_c, y1_c = x0_c + img_w_c, y0_c + img_h_c
    axC_top.imshow(im_cup, extent=[x0_c, x1_c, y0_c, y1_c], aspect="auto", interpolation="lanczos", zorder=1)

    def map_c(key: str) -> Tuple[float, float]:
        nx, ny = pts_cup[key]
        return (x0_c + nx * (x1_c - x0_c), y1_c - ny * (y1_c - y0_c))

    callouts_c = [
        ("F2", "Phe2–Leu5\n(GATv2, 7.18 Å)", (0.02, 0.76), teal_deep, "left"),
        ("K7", "Gly3 (+0.18)\nLys7 (+0.14)", (0.34, 0.76), rose_deep, "left"),
        ("K32", "Lys32–Glu35\n(GATv2, 4.39 Å)", (0.98, 0.76), teal_deep, "right"),
        ("K12", "Lys12 (+0.05)", (0.04, 0.11), rose_deep, "left"),
        ("K15", "Lys15 (+0.13)", (0.50, 0.11), rose_deep, "left"),
    ]
    for key, label, (tx, ty), col, ha in callouts_c:
        px, py = map_c(key)
        axC_top.annotate(
            label, xy=(px, py), xytext=(tx, ty),
            fontsize=8.7, fontweight="bold" if col == rose_deep else "normal",
            color=col, ha=ha, va="center", linespacing=1.06,
            arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=col, lw=0.85, shrinkA=2, shrinkB=3),
            zorder=4,
        )
    axC_top.text(
        0.50, 0.968,
        "ToxSlot3D .661 | Deb. .855 | w/o Read. .272 | pLDDT 88.0",
        fontsize=8.55, fontweight="bold", color=slate_dark, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.17", facecolor="#F5F7FA", edgecolor="#D5DCE4", lw=0.6),
        zorder=5,
    )

    axC_bot = fig.add_subplot(gsC[1, 0])
    loo_cup = np.asarray(rec_cup["primary_gamma000"]["loo_delta_logit"])
    seq_cup = rec_cup["sequence"]
    xs_c = np.arange(1, len(seq_cup) + 1)
    bar_cols_c = [rose_deep if v >= 0.08 else (rose_mid if v > 0.0 else blue_mid) for v in loo_cup]
    axC_bot.bar(xs_c, loo_cup, width=0.72, color=bar_cols_c, edgecolor="none", linewidth=0, zorder=3)
    axC_bot.axhline(0.0, color=MORANDI_PALETTE["slate_mid"], lw=0.7, zorder=2)
    axC_bot.set_xlim(0.3, len(seq_cup) + 1.2)
    axC_bot.set_ylim(-0.27, 0.26)
    axC_bot.set_ylabel("LOO Δlogit", fontsize=8.8, labelpad=2)
    axC_bot.set_xticks([1, 5, 10, 15, 20, 25, 30, 35])
    axC_bot.set_xticklabels([f"{seq_cup[i-1]}{i}" for i in [1, 5, 10, 15, 20, 25, 30, 35]], fontsize=8.65)
    axC_bot.tick_params(axis="y", labelsize=8.65)
    axC_bot.grid(axis="y", color="#E5E9F0", lw=0.5, zorder=1)
    axC_bot.spines["top"].set_visible(False)
    axC_bot.spines["right"].set_visible(False)
    for r_idx, lbl in [(3, "G3"), (7, "K7"), (15, "K15"), (32, "K32"), (35, "E35")]:
        if r_idx == 32:
            ha_lbl, x_lbl = "right", 32.35
        elif r_idx == 35:
            ha_lbl, x_lbl = "center", 35.0
        else:
            ha_lbl, x_lbl = "center", r_idx
        axC_bot.text(x_lbl, loo_cup[r_idx - 1] + 0.014, lbl, fontsize=8.65, fontweight="bold",
                     color=rose_deep, ha=ha_lbl, va="bottom")

    gsD = gs[1, 1].subgridspec(2, 1, height_ratios=[1.58, 0.66], hspace=0.09)
    axD_top = fig.add_subplot(gsD[0, 0])
    _style_3d_ax(axD_top, "D  Pore-Forming Helix: Pardaxin P5 (Cys = 0)")

    h4, w4 = im_pard.shape[:2]
    ar4 = w4 / float(h4)
    img_w_d = 0.72
    img_h_d = img_w_d * (3.75 / 1.80) / ar4
    x0_d, y0_d = 0.49 - 0.5 * img_w_d, 0.39 - 0.5 * img_h_d
    x1_d, y1_d = x0_d + img_w_d, y0_d + img_h_d
    axD_top.imshow(im_pard, extent=[x0_d, x1_d, y0_d, y1_d], aspect="auto", interpolation="lanczos", zorder=1)

    def map_d(key: str) -> Tuple[float, float]:
        nx, ny = pts_pard[key]
        return (x0_d + nx * (x1_d - x0_d), y1_d - ny * (y1_d - y0_d))

    callouts_d = [
        ("GAT_F3_I6", "Phe3–Ile6\n(GATv2, 5.09 Å)", (0.02, 0.77), teal_deep, "left"),
        ("F15", "Phe15 (+0.14)", (0.45, 0.77), rose_deep, "center"),
        ("E33", "Glu33 (+0.38)\nC-Term Peak", (0.98, 0.77), rose_deep, "right"),
        ("P13", "Pro13 Hinge\n(121.7°)", (0.02, 0.13), slate_dark, "left"),
        ("K16", "Lys16 (+0.16)\nThr17 (+0.10)", (0.58, 0.13), rose_deep, "left"),
    ]
    for key, label, (tx, ty), col, ha in callouts_d:
        px, py = map_d(key)
        axD_top.annotate(
            label, xy=(px, py), xytext=(tx, ty),
            fontsize=8.7, fontweight="bold" if col == rose_deep else "normal",
            color=col, ha=ha, va="center", linespacing=1.06,
            arrowprops=dict(arrowstyle="-|>,head_length=0.34,head_width=0.17", color=col, lw=0.85, shrinkA=2, shrinkB=3),
            zorder=4,
        )
    axD_top.text(
        0.50, 0.968,
        "Deb. .593 | ToxSlot3D .267 | PeptiTox .315 | pLDDT 79.8",
        fontsize=8.55, fontweight="bold", color=slate_dark, ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.17", facecolor="#F5F7FA", edgecolor="#D5DCE4", lw=0.6),
        zorder=5,
    )

    axD_bot = fig.add_subplot(gsD[1, 0])
    loo_pard = np.asarray(rec_pard["debiased_gamma035"]["loo_delta_logit"])
    seq_pard = rec_pard["sequence"]
    xs_d = np.arange(1, len(seq_pard) + 1)
    bar_cols_d = [rose_deep if v >= 0.09 else (rose_mid if v > 0.0 else blue_mid) for v in loo_pard]
    axD_bot.bar(xs_d, loo_pard, width=0.72, color=bar_cols_d, edgecolor="none", linewidth=0, zorder=3)
    axD_bot.axhline(0.0, color=MORANDI_PALETTE["slate_mid"], lw=0.7, zorder=2)
    axD_bot.set_xlim(0.3, len(seq_pard) + 0.9)
    axD_bot.set_ylim(-0.34, 0.53)
    axD_bot.set_yticks([-0.25, 0.00, 0.25])
    axD_bot.set_ylabel("Deb. Δlogit", fontsize=8.8, labelpad=2)
    axD_bot.set_xticks([1, 5, 10, 15, 20, 25, 30, 33])
    axD_bot.set_xticklabels([f"{seq_pard[i-1]}{i}" for i in [1, 5, 10, 15, 20, 25, 30, 33]], fontsize=8.65)
    axD_bot.tick_params(axis="y", labelsize=8.65)
    axD_bot.grid(axis="y", color="#E5E9F0", lw=0.5, zorder=1)
    axD_bot.spines["top"].set_visible(False)
    axD_bot.spines["right"].set_visible(False)
    axD_bot.plot([0.55, 1.45], [-0.255, -0.225], color="#FFFFFF", lw=1.8, zorder=4)
    axD_bot.plot([0.55, 1.45], [-0.295, -0.265], color="#FFFFFF", lw=1.8, zorder=4)
    axD_bot.text(1.65, -0.275, "−1.01", fontsize=8.65, fontweight="bold",
                 color=MORANDI_PALETTE["destin_dark"], ha="left", va="center", zorder=5)
    axD_bot.text(16.0, float(loo_pard[15]) + 0.025, "F15–K16–T17", fontsize=8.65, fontweight="bold",
                 color=rose_deep, ha="center", va="bottom")
    axD_bot.text(33.35, float(loo_pard[32]) + 0.020, "E33", fontsize=8.65, fontweight="bold",
                 color=rose_deep, ha="right", va="bottom")

    axLeg = fig.add_subplot(gs[2, :])
    axLeg.set_axis_off()
    axLeg.set_xlim(0.0, 1.0)
    axLeg.set_ylim(0.0, 1.0)

    cmap_pymol = LinearSegmentedColormap.from_list("pymol_acad", ["#A8BDD4", "#D9A8B5", "#914153"])
    cb_ax = fig.add_axes([0.210, 0.044, 0.180, 0.021])
    sm = plt.cm.ScalarMappable(cmap=cmap_pymol, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, cax=cb_ax, orientation="horizontal")
    cb.set_ticks([0, 50, 100])
    cb.set_ticklabels(["0 (Low)", "50", "100 (Peak)"], fontsize=8.65)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor("#9AA6B2")
    axLeg.text(0.002, 0.50, "PyMOL Norm.\nLOO+ (0–100):", fontsize=8.65,
               fontweight="bold", color=slate_dark, va="center", ha="left")

    legend_items = [
        (0.455, rose_deep, "solid", "Hotspot Sticks (Distal)"),
        (0.680, amber_deep, "dashed", "Disulfide (SG–SG)"),
        (0.865, teal_deep, "dashed", "GATv2 Contact"),
    ]
    for lx, col, ls, txt in legend_items:
        axLeg.plot([lx - 0.025, lx - 0.005], [0.50, 0.50], color=col, lw=2.2, linestyle=ls)
        axLeg.text(lx, 0.50, txt, fontsize=8.7, color=slate_dark, va="center", ha="left")

    save_dual_format(fig, "fig7_pymol_3d_interpretability")


def draw_fig8_causal_faithfulness_slots() -> None:
    interp_dir = ROOT / "research/04_server_results/interpretability_3d"
    interp_data = json.loads((interp_dir / "interpretability_results.json").read_text(encoding="utf-8"))
    s = interp_data["summary"]
    pa = s["primary_all30"]
    ph = s["primary_cys_high15"]
    pz = s["primary_cys_zero15"]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(8.80, 3.68),
        gridspec_kw={"width_ratios": [1.06, 1.02], "wspace": 0.27, "left": 0.075, "right": 0.985, "top": 0.875, "bottom": 0.155},
    )

    rose_deep = MORANDI_PALETTE["prism_dark"]
    blue_deep = MORANDI_PALETTE["destin_dark"]
    blue_mid = MORANDI_PALETTE["destin"]
    amber_deep = MORANDI_PALETTE["amber_dark"]
    amber_fill = MORANDI_PALETTE["graphsformer"]
    teal_deep = MORANDI_PALETTE["graphban_dark"]

    fracs_pct = [int(round(f * 100)) for f in pa["fracs"]]
    curves = [
        ("top_loo_logit", "Top-LOO (0.731)", rose_deep, "-", "o"),
        ("random_logit", "Random 20× (0.819)", blue_deep, "--", "s"),
        ("top_peak_logit", "Peak-Argmax (0.841)", amber_deep, ":", "^"),
        ("bottom_loo_logit", "Bottom-LOO (0.895)", teal_deep, "-.", "D"),
    ]
    for key, label, col, ls, mk in curves:
        ym = np.asarray(pa[key + "_mean"])
        ye = np.asarray(pa[key + "_sem"])
        axA.plot(fracs_pct, ym, color=col, linestyle=ls, marker=mk, markersize=4.8, lw=2.0, label=label, zorder=4)
        if key in ("top_loo_logit", "random_logit"):
            axA.fill_between(fracs_pct, ym - ye, ym + ye, color=col, alpha=0.14, edgecolor="none", zorder=2)

    y_rand_30 = pa["random_logit_mean"][3]
    y_loo_30 = pa["top_loo_logit_mean"][3]
    axA.annotate(
        "", xy=(30, y_loo_30 + 0.05), xytext=(30, y_rand_30 - 0.05),
        arrowprops=dict(arrowstyle="<->", color=rose_deep, lw=1.2),
        zorder=5,
    )
    axA.text(
        31.6, 0.5 * (y_loo_30 + y_rand_30) - 0.04,
        "-1.30 vs. -0.15 logit\nWilcoxon p = 1.9e-9",
        fontsize=8.7, fontweight="bold", color=rose_deep, va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FDF5F7", edgecolor="#DFB9C3", lw=0.6),
    )

    axA.set_title("A  Causal Deletion Faithfulness (n = 30)", loc="left", fontweight="bold")
    axA.set_xlabel("Fraction of Masked Residues (%)", fontsize=9.4)
    axA.set_ylabel("Mean Predicted Toxicity Logit (± SEM)", fontsize=9.4)
    axA.set_xticks(fracs_pct)
    axA.set_xlim(-2, 52)
    axA.set_ylim(0.85, 5.95)
    axA.set_yticks([1.0, 2.0, 3.0, 4.0, 5.0])
    axA.grid(color="#E6EAF0", lw=0.6, zorder=1)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.legend(
        loc="upper center", bbox_to_anchor=(0.515, 0.995), ncol=2,
        title="Deletion Strategy (Prob. AUC)", title_fontsize=8.6,
        fontsize=8.6, frameon=True, facecolor="#FFFFFF", edgecolor="#D5DCE4",
        columnspacing=0.75, handlelength=1.45, handletextpad=0.4, borderpad=0.35,
    )

    groups = ["All Toxins\n(n = 30)", "Disulfide-Rich\n(Cys ≥ 2, n = 15)", "Cysteine-Free\n(Cys = 0, n = 15)"]
    cohorts = [pa, ph, pz]
    slots = [
        ("BB", "BB (k = 0)", blue_mid),
        ("Lnk", "Lnk (k = 1)", amber_fill),
        ("Dist", "Dist (k = 2)", rose_deep),
    ]
    x = np.arange(len(groups))
    w = 0.245
    for idx_s, (sk, slbl, scol) in enumerate(slots):
        vals = [c["slot_ablation_abs_delta_logit"][sk]["mean"] for c in cohorts]
        errs = [c["slot_ablation_abs_delta_logit"][sk]["sd"] / np.sqrt(c["n"]) for c in cohorts]
        xpos = x + (idx_s - 1) * w
        axB.bar(
            xpos, vals, width=w * 0.90, color=scol,
            edgecolor="none", linewidth=0, label=slbl, zorder=3,
        )
        axB.errorbar(
            xpos, vals, yerr=errs, fmt="none",
            ecolor=MORANDI_PALETTE["slate_dark"], elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4,
        )
        for xi, vi, ei in zip(xpos, vals, errs):
            axB.text(
                xi, vi + ei + 0.004, f"{vi:.3f}",
                fontsize=8.65, fontweight="bold" if sk == "Dist" else "normal",
                color=rose_deep if sk == "Dist" else MORANDI_PALETTE["slate_dark"],
                ha="center", va="bottom",
            )

    axB.set_title("B  Sub-Residue 3-Slot Causal Ablation", loc="left", fontweight="bold")
    axB.set_xticks(x)
    axB.set_xticklabels(groups, fontsize=8.8)
    axB.set_ylabel("Mean Slot-Zeroing |Δlogit| (± SEM)", fontsize=9.4)
    axB.set_ylim(0.0, 0.245)
    axB.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    axB.grid(axis="y", color="#E6EAF0", lw=0.6, zorder=1)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.legend(
        loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=3,
        fontsize=8.65, frameon=True, facecolor="#FFFFFF", edgecolor="#D5DCE4",
        columnspacing=0.9, handlelength=1.2, handletextpad=0.45,
    )

    axB.text(
        0.515, 0.848,
        "Grad×Act (n=30): BB 40.0% | Dist 32.2% | Lnk 27.8%\nDist > Lnk (Wilcoxon p = 4.7e-8)",
        transform=axB.transAxes, fontsize=8.6, color=MORANDI_PALETTE["slate_dark"],
        ha="center", va="top", linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F5F7FA", edgecolor="#D5DCE4", lw=0.6),
    )

    save_dual_format(fig, "fig8_causal_faithfulness_slots")


def sync_manuscript_figures() -> None:
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stale in MANUSCRIPT_FIG_DIR.iterdir():
        if stale.is_file() and stale.suffix.lower() in {".pdf", ".png"}:
            stale.unlink()
    expected_stems = [
        "fig1_model_architecture",
        "fig2_main_comparison",
        "fig3_ablation_study",
        "fig4_cysteine_stratification",
        "fig5_mechanistic_diagnostics",
        "fig6_hemolysis_transfer",
        "fig7_pymol_3d_interpretability",
        "fig8_causal_faithfulness_slots",
        "fig_toc",
    ]
    copied = 0
    for stem in expected_stems:
        for ext in (".pdf", ".png"):
            src = OUT_FIG_DIR / f"{stem}{ext}"
            if src.exists():
                shutil.copy2(src, MANUSCRIPT_FIG_DIR / src.name)
                copied += 1
    print(f"[SYNCED] Copied {copied} flat root-level figure files (.pdf/.png ONLY) alongside main.tex in {MANUSCRIPT_FIG_DIR}")


def main() -> None:
    apply_morandi_rcparams()
    bundle = load_locked_bundle()
    draw_fig1_model_architecture()
    draw_fig_toc(bundle)
    draw_fig2_main_comparison(bundle)
    draw_fig3_ablation_study(bundle)
    draw_fig4_cysteine_stratification(bundle)
    draw_fig5_mechanistic_diagnostics(bundle)
    draw_fig6_hemolysis_transfer(bundle)
    draw_fig7_pymol_3d_interpretability()
    draw_fig8_causal_faithfulness_slots()
    generate_latex_tables(bundle)
    sync_manuscript_figures()


if __name__ == "__main__":
    main()
