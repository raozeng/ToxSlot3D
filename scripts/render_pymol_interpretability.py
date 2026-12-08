# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#     "pymol-open-source-whl",
#     "pillow",
# ]
# ///
"""Headless PyMOL rendering for 3D structure visualization."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["PYOPENGL_PLATFORM"] = "osmesa"

import numpy as np
from PIL import Image
import pymol

pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()

from pymol import cmd

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent if _SCRIPT_DIR.name == "scripts" else _SCRIPT_DIR.parents[1]
if (ROOT / "results/interpretability_3d/attributed_pdbs").exists():
    ATTR_DIR = ROOT / "results/interpretability_3d/attributed_pdbs"
    OUT_DIR = ROOT / "results/interpretability_3d/pymol_sessions"
else:
    ATTR_DIR = ROOT / "research/04_server_results/interpretability_3d/attributed_pdbs"
    OUT_DIR = ROOT / "research/04_server_results/interpretability_3d/pymol_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def setup_academic_style() -> None:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("ray_shadows", 1)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.05)
    cmd.set("ray_trace_color", "0x36414E")
    cmd.set("ambient", 0.44)
    cmd.set("direct", 0.56)
    cmd.set("specular", 0.22)
    cmd.set("shininess", 24.0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("cartoon_oval_width", 0.30)
    cmd.set("cartoon_loop_radius", 0.24)
    cmd.set("stick_radius", 0.22)
    cmd.set("dash_radius", 0.10)
    cmd.set("dash_gap", 0.26)
    cmd.set("dash_length", 0.30)
    cmd.set("dash_round_ends", 1)
    cmd.set("surface_quality", 2)
    cmd.set("transparency_mode", 2)

    cmd.set_color("acad_slate", [0.66, 0.74, 0.83])
    cmd.set_color("acad_mid", [0.85, 0.66, 0.71])
    cmd.set_color("acad_berry", [0.569, 0.255, 0.325])
    cmd.set_color("acad_navy", [0.180, 0.302, 0.447])
    cmd.set_color("acad_amber", [0.760, 0.545, 0.305])
    cmd.set_color("acad_teal", [0.176, 0.420, 0.392])
    cmd.set_color("acad_surf", [0.94, 0.95, 0.98])


def project_atoms_orthoscopic(
    selections: Dict[str, str],
    width: int,
    height: int,
    fov_deg: float = 20.0,
) -> Dict[str, Tuple[float, float]]:
    """Exact PyMOL orthoscopic world->image pixel projection from cmd.get_view()."""
    v = cmd.get_view()
    R = np.array(v[0:9], dtype=np.float64).reshape(3, 3)
    cam_pos = np.array(v[9:12], dtype=np.float64)
    origin = np.array(v[12:15], dtype=np.float64)
    half_h = abs(cam_pos[2]) * np.tan(np.deg2rad(fov_deg * 0.5))
    half_w = half_h * (float(width) / float(height))

    out: Dict[str, Tuple[float, float]] = {}
    for key, sel in selections.items():
        coords = cmd.get_coords(sel, 1)
        if coords is None or len(coords) == 0:
            continue
        pt = np.mean(coords, axis=0)
        p_cam = R.T @ (pt - origin) + cam_pos
        u = (p_cam[0] / half_w) * 0.5 + 0.5
        v_img = 0.5 - (p_cam[1] / half_h) * 0.5
        out[key] = (float(u * width), float(v_img * height))
    return out


def autocrop_and_remap(
    png_path: Path,
    cropped_path: Path,
    pts: Dict[str, Tuple[float, float]],
    pad: int = 36,
) -> Tuple[Tuple[int, int], Dict[str, Tuple[float, float]]]:
    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im)
    non_white = np.any(arr < 250, axis=-1)
    ys, xs = np.where(non_white)
    H, W = arr.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + pad + 1)
    im.crop((x0, y0, x1, y1)).save(cropped_path)
    cw, ch = x1 - x0, y1 - y0
    remapped = {k: (round((px - x0) / cw, 4), round((py - y0) / ch, 4)) for k, (px, py) in pts.items()}
    return (cw, ch), remapped


def render_u5_ctenitoxin() -> dict:
    setup_academic_style()
    pdb_path = ATTR_DIR / "PEPTITOX_25318b752_primary_loo.pdb"
    cmd.load(str(pdb_path), "pn1a")
    n_atoms = cmd.count_atoms("pn1a")
    assert n_atoms > 0
    if cmd.count_atoms("pn1a and name CA") == n_atoms:
        cmd.set("cartoon_trace_atoms", 1)

    cmd.hide("everything", "pn1a")
    cmd.show("cartoon", "pn1a")
    cmd.spectrum("b", "acad_slate acad_mid acad_berry", "pn1a", minimum=0.0, maximum=100.0)

    cmd.show("surface", "pn1a")
    cmd.set("surface_color", "acad_surf", "pn1a")
    cmd.set("transparency", 0.80, "pn1a")

    cmd.select("cys_knot", "pn1a and resi 3+9+15+16+21+30 and (sidechain or name CA)")
    cmd.show("sticks", "cys_knot")
    cmd.color("acad_amber", "pn1a and resi 3+9+15+16+21+30 and name SG")
    dists = {}
    for (r1, r2) in [(3, 16), (9, 21), (15, 30)]:
        d = cmd.distance(f"ss_{r1}_{r2}", f"pn1a and resi {r1} and name SG", f"pn1a and resi {r2} and name SG")
        dists[f"C{r1}-C{r2}"] = round(float(d), 2)
    cmd.color("acad_amber", "ss_*")
    cmd.hide("labels", "ss_*")

    cmd.select("hotspots", "pn1a and resi 6+7+13 and (sidechain or name CA)")
    cmd.show("sticks", "hotspots")
    cmd.color("acad_berry", "hotspots and elem C")
    cmd.color("acad_navy", "hotspots and elem N")
    cmd.color("acad_berry", "hotspots and elem O")

    cmd.select("gat_pair", "pn1a and resi 18+32 and (sidechain or name CA)")
    cmd.show("sticks", "gat_pair")
    cmd.color("acad_teal", "gat_pair and elem C")
    cmd.color("acad_navy", "gat_pair and elem N")
    d_gat = cmd.distance("gat_k18_w32", "pn1a and resi 18 and name NZ", "pn1a and resi 32 and name CH2")
    dists["K18-W32_atom"] = round(float(d_gat), 2)
    cmd.color("acad_teal", "gat_k18_w32")
    cmd.hide("labels", "gat_k18_w32")

    cmd.orient("pn1a")
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom("pn1a", buffer=1.6)

    W, H = 1800, 1260
    raw_png = OUT_DIR / "pn1a_3d_raw.png"
    crop_png = OUT_DIR / "pn1a_3d_clean.png"
    pse_path = OUT_DIR / "u5_ctenitoxin_pn1a.pse"
    cmd.png(str(raw_png), width=W, height=H, dpi=300, ray=1)
    cmd.save(str(pse_path))

    fov = float(cmd.get("field_of_view"))
    pts = project_atoms_orthoscopic(
        {
            "F6": "pn1a and resi 6 and name CZ",
            "K7": "pn1a and resi 7 and name NZ",
            "C9": "pn1a and resi 9 and name SG",
            "E13": "pn1a and resi 13 and name CD",
            "C15": "pn1a and resi 15 and name SG",
            "C16": "pn1a and resi 16 and name SG",
            "K18": "pn1a and resi 18 and name NZ",
            "C21": "pn1a and resi 21 and name SG",
            "C30": "pn1a and resi 30 and name SG",
            "W32": "pn1a and resi 32 and name CH2",
            "SS_3_16": "pn1a and (resi 3 or resi 16) and name SG",
            "SS_9_21": "pn1a and (resi 9 or resi 21) and name SG",
            "SS_15_30": "pn1a and (resi 15 or resi 30) and name SG",
        },
        W,
        H,
        fov_deg=fov,
    )
    (cw, ch), norm_pts = autocrop_and_remap(raw_png, crop_png, pts, pad=45)
    print(f"[PyMOL] U5-ctenitoxin-Pn1a cropped={cw}x{ch}, dists={dists}")
    return {"name": "U5-ctenitoxin-Pn1a", "n_atoms": n_atoms, "clean_png": str(crop_png), "pse": str(pse_path), "size": [cw, ch], "norm_pts": norm_pts, "dists": dists}


def render_cupiennin_1d() -> dict:
    setup_academic_style()
    pdb_path = ATTR_DIR / "PEPTITOX_125054ced_primary_loo.pdb"
    cmd.load(str(pdb_path), "cup1d")
    n_atoms = cmd.count_atoms("cup1d")
    assert n_atoms > 0
    if cmd.count_atoms("cup1d and name CA") == n_atoms:
        cmd.set("cartoon_trace_atoms", 1)

    cmd.hide("everything", "cup1d")
    cmd.show("cartoon", "cup1d")
    cmd.spectrum("b", "acad_slate acad_mid acad_berry", "cup1d", minimum=0.0, maximum=100.0)

    cmd.show("surface", "cup1d")
    cmd.set("surface_color", "acad_surf", "cup1d")
    cmd.set("transparency", 0.80, "cup1d")

    cmd.select("hot_cup", "cup1d and resi 3+7+12+15+32+35 and (sidechain or name CA)")
    cmd.show("sticks", "hot_cup")
    cmd.color("acad_berry", "hot_cup and elem C")
    cmd.color("acad_navy", "hot_cup and elem N")
    cmd.color("acad_berry", "hot_cup and elem O")

    cmd.select("hyd_ridge", "cup1d and resi 2+5 and (sidechain or name CA)")
    cmd.show("sticks", "hyd_ridge")
    cmd.color("acad_teal", "hyd_ridge and elem C")

    dists = {}
    d1 = cmd.distance("gat_f2_l5", "cup1d and resi 2 and name CZ", "cup1d and resi 5 and name CD1")
    d2 = cmd.distance("gat_k32_e35", "cup1d and resi 32 and name NZ", "cup1d and resi 35 and name OE1")
    dists["F2-L5_atom"] = round(float(d1), 2)
    dists["K32-E35_atom"] = round(float(d2), 2)
    cmd.color("acad_teal", "gat_*")
    cmd.hide("labels", "gat_*")

    cmd.orient("cup1d")
    cmd.turn("x", -20)
    cmd.turn("z", -4)
    cmd.zoom("cup1d", buffer=1.8)

    W, H = 1800, 1000
    raw_png = OUT_DIR / "cup1d_3d_raw.png"
    crop_png = OUT_DIR / "cup1d_3d_clean.png"
    pse_path = OUT_DIR / "cupiennin_1d.pse"
    cmd.png(str(raw_png), width=W, height=H, dpi=300, ray=1)
    cmd.save(str(pse_path))

    fov = float(cmd.get("field_of_view"))
    pts = project_atoms_orthoscopic(
        {
            "F2": "cup1d and resi 2 and name CZ",
            "G3": "cup1d and resi 3 and name CA",
            "L5": "cup1d and resi 5 and name CD1",
            "K7": "cup1d and resi 7 and name NZ",
            "K12": "cup1d and resi 12 and name NZ",
            "K15": "cup1d and resi 15 and name NZ",
            "K32": "cup1d and resi 32 and name NZ",
            "E35": "cup1d and resi 35 and name OE1",
        },
        W,
        H,
        fov_deg=fov,
    )
    (cw, ch), norm_pts = autocrop_and_remap(raw_png, crop_png, pts, pad=45)
    print(f"[PyMOL] Cupiennin-1d cropped={cw}x{ch}, dists={dists}")
    return {"name": "Cupiennin-1d", "n_atoms": n_atoms, "clean_png": str(crop_png), "pse": str(pse_path), "size": [cw, ch], "norm_pts": norm_pts, "dists": dists}


def render_kappa_conotoxin_btx() -> dict:
    setup_academic_style()
    pdb_path = ATTR_DIR / "PEPTITOX_bb969df74_primary_loo.pdb"
    cmd.load(str(pdb_path), "btx")
    n_atoms = cmd.count_atoms("btx")
    assert n_atoms > 0
    if cmd.count_atoms("btx and name CA") == n_atoms:
        cmd.set("cartoon_trace_atoms", 1)

    cmd.hide("everything", "btx")
    cmd.show("cartoon", "btx")
    cmd.spectrum("b", "acad_slate acad_mid acad_berry", "btx", minimum=0.0, maximum=100.0)

    cmd.show("surface", "btx")
    cmd.set("surface_color", "acad_surf", "btx")
    cmd.set("transparency", 0.80, "btx")

    cmd.select("cys_btx", "btx and resi 1+8+14+15+19+20+24+28 and (sidechain or name CA)")
    cmd.show("sticks", "cys_btx")
    cmd.color("acad_amber", "btx and resi 1+8+14+15+19+20+24+28 and name SG")
    dists = {}
    for (r1, r2) in [(1, 15), (8, 19), (14, 24), (20, 28)]:
        d = cmd.distance(f"ss_{r1}_{r2}", f"btx and resi {r1} and name SG", f"btx and resi {r2} and name SG")
        dists[f"C{r1}-C{r2}"] = round(float(d), 2)
    cmd.color("acad_amber", "ss_*")
    cmd.hide("labels", "ss_*")

    cmd.select("hot_btx", "btx and resi 2+6+9 and (sidechain or name CA)")
    cmd.show("sticks", "hot_btx")
    cmd.color("acad_berry", "hot_btx and elem C")
    cmd.color("acad_navy", "hot_btx and elem N")
    cmd.color("acad_berry", "hot_btx and elem O")

    cmd.select("gat_btx", "btx and resi 21+31 and (sidechain or name CA)")
    cmd.show("sticks", "gat_btx")
    cmd.color("acad_teal", "gat_btx and elem C")
    cmd.color("acad_navy", "gat_btx and elem N")
    d_gat = cmd.distance("gat_w21_p31", "btx and resi 21 and name CZ2", "btx and resi 31 and name CD")
    dists["W21-P31_atom"] = round(float(d_gat), 2)
    cmd.color("acad_teal", "gat_w21_p31")
    cmd.hide("labels", "gat_w21_p31")

    cmd.orient("btx")
    cmd.turn("y", -20)
    cmd.turn("x", 18)
    cmd.zoom("btx", buffer=1.6)

    W, H = 1800, 1260
    raw_png = OUT_DIR / "btx_3d_raw.png"
    crop_png = OUT_DIR / "btx_3d_clean.png"
    pse_path = OUT_DIR / "kappa_conotoxin_btx.pse"
    cmd.png(str(raw_png), width=W, height=H, dpi=300, ray=1)
    cmd.save(str(pse_path))

    fov = float(cmd.get("field_of_view"))
    pts = project_atoms_orthoscopic(
        {
            "R2": "btx and resi 2 and name CZ",
            "G5": "btx and resi 5 and name CA",
            "T6": "btx and resi 6 and name OG1",
            "E9": "btx and resi 9 and name CD",
            "C15": "btx and resi 15 and name SG",
            "W21": "btx and resi 21 and name CZ2",
            "P31": "btx and resi 31 and name CD",
            "SS_1_15": "btx and (resi 1 or resi 15) and name SG",
            "SS_8_19": "btx and (resi 8 or resi 19) and name SG",
            "SS_14_24": "btx and (resi 14 or resi 24) and name SG",
            "SS_20_28": "btx and (resi 20 or resi 28) and name SG",
            "GAT_W21_P31": "btx and ((resi 21 and name CZ2) or (resi 31 and name CD))",
        },
        W,
        H,
        fov_deg=fov,
    )
    (cw, ch), norm_pts = autocrop_and_remap(raw_png, crop_png, pts, pad=45)
    print(f"[PyMOL] kappa-Conotoxin BtX cropped={cw}x{ch}, dists={dists}")
    return {"name": "kappa-Conotoxin BtX", "n_atoms": n_atoms, "clean_png": str(crop_png), "pse": str(pse_path), "size": [cw, ch], "norm_pts": norm_pts, "dists": dists}


def render_pardaxin_p5() -> dict:
    setup_academic_style()
    pdb_path = ATTR_DIR / "PEPTITOX_71356d7a5_debiased_loo.pdb"
    cmd.load(str(pdb_path), "pard")
    n_atoms = cmd.count_atoms("pard")
    assert n_atoms > 0
    if cmd.count_atoms("pard and name CA") == n_atoms:
        cmd.set("cartoon_trace_atoms", 1)

    cmd.hide("everything", "pard")
    cmd.show("cartoon", "pard")
    cmd.spectrum("b", "acad_slate acad_mid acad_berry", "pard", minimum=0.0, maximum=100.0)

    cmd.show("surface", "pard")
    cmd.set("surface_color", "acad_surf", "pard")
    cmd.set("transparency", 0.80, "pard")

    cmd.select("hot_pard", "pard and resi 15+16+17+33 and (sidechain or name CA)")
    cmd.show("sticks", "hot_pard")
    cmd.color("acad_berry", "hot_pard and elem C")
    cmd.color("acad_navy", "hot_pard and elem N")
    cmd.color("acad_berry", "hot_pard and elem O")

    cmd.set_color("acad_charcoal", [0.24, 0.30, 0.38])
    cmd.select("hinge_pard", "pard and resi 13 and (sidechain or name CA)")
    cmd.show("sticks", "hinge_pard")
    cmd.color("acad_charcoal", "hinge_pard and elem C")
    cmd.color("acad_navy", "hinge_pard and elem N")

    cmd.select("gat_pard", "pard and resi 3+6 and (sidechain or name CA)")
    cmd.show("sticks", "gat_pard")
    cmd.color("acad_teal", "gat_pard and elem C")
    cmd.color("acad_navy", "gat_pard and elem N")
    dists = {}
    d_gat = cmd.distance("gat_f3_i6", "pard and resi 3 and name CD1", "pard and resi 6 and name CD1")
    dists["F3-I6_atom"] = round(float(d_gat), 2)
    cmd.color("acad_teal", "gat_f3_i6")
    cmd.hide("labels", "gat_f3_i6")

    cmd.orient("pard")
    cmd.turn("x", 20)
    cmd.turn("z", 8)
    cmd.zoom("pard", buffer=1.7)

    W, H = 1800, 1100
    raw_png = OUT_DIR / "pardaxin_3d_raw.png"
    crop_png = OUT_DIR / "pardaxin_3d_clean.png"
    pse_path = OUT_DIR / "pardaxin_p5.pse"
    cmd.png(str(raw_png), width=W, height=H, dpi=300, ray=1)
    cmd.save(str(pse_path))

    fov = float(cmd.get("field_of_view"))
    pts = project_atoms_orthoscopic(
        {
            "F3": "pard and resi 3 and name CD1",
            "I6": "pard and resi 6 and name CD1",
            "P7": "pard and resi 7 and name CG",
            "P13": "pard and resi 13 and name CG",
            "F15": "pard and resi 15 and name CZ",
            "K16": "pard and resi 16 and name NZ",
            "T17": "pard and resi 17 and name OG1",
            "E33": "pard and resi 33 and name OE1",
            "GAT_F3_I6": "pard and ((resi 3 and name CD1) or (resi 6 and name CD1))",
        },
        W,
        H,
        fov_deg=fov,
    )
    (cw, ch), norm_pts = autocrop_and_remap(raw_png, crop_png, pts, pad=45)
    print(f"[PyMOL] Pardaxin P5 cropped={cw}x{ch}, dists={dists}")
    return {"name": "Pardaxin P5", "n_atoms": n_atoms, "clean_png": str(crop_png), "pse": str(pse_path), "size": [cw, ch], "norm_pts": norm_pts, "dists": dists}


def main() -> None:
    meta1 = render_u5_ctenitoxin()
    meta2 = render_kappa_conotoxin_btx()
    meta3 = render_cupiennin_1d()
    meta4 = render_pardaxin_p5()
    (OUT_DIR / "pymol_render_manifest.json").write_text(
        json.dumps({"renders": [meta1, meta2, meta3, meta4]}, indent=2),
        encoding="utf-8",
    )
    print("[PyMOL] All 4 ray-traced renders & .pse sessions saved cleanly!")
    cmd.quit()


if __name__ == "__main__":
    main()
