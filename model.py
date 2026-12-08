#!/usr/bin/env python3
"""Model architectures, ablation variants, and baseline implementations."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import io
import math
import pickle
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dataset import compute_batch_3d_geometry_torch, compute_rbf_16_torch

SUITE_MODELS: Dict[str, List[str]] = {
    "core": ["PeptiPhys3D"],
    "ablations": [
        "wo_3D_Branch",
        "wo_SubResidue_Slots",
        "wo_Biophys_Potentials",
        "wo_PhysChem_Priors",
        "wo_3D_Coordinates",
        "wo_MultiScale_Readout",
        "wo_Debiased_Loss",
    ],
    "baselines": [
        "AAC_DPC_ET",
        "AAC_DPC_RF",
        "ESM2_LR",
        "ToxIBTL",
        "CAPTP",
        "ATSE",
        "ToxiPep",
        "Residue_GIN",
        "ToxGIN",
        "PeptiTox",
        "GVP_PLM",
        "EGNN_PLM",
    ],
}
SUITE_MODELS["all"] = SUITE_MODELS["core"] + SUITE_MODELS["ablations"] + SUITE_MODELS["baselines"]
ABLATION_MODELS: List[str] = list(SUITE_MODELS["ablations"])
ALL_MODEL_IDS: List[str] = list(SUITE_MODELS["all"])

MODEL_ALIASES: Dict[str, str] = {
    "ET": "AAC_DPC_ET",
    "RF": "AAC_DPC_RF",
    "LR": "ESM2_LR",
    "rGIN": "Residue_GIN",
    "RGIN": "Residue_GIN",
}

POTENTIAL_FLAGS: Tuple[str, ...] = (
    "use_elec_potential",
    "use_disulfide_potential",
    "use_orient_potential",
    "use_hydro_potential",
)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "PeptiPhys3D": {
        "display_name": "PeptiPhys3D",
        "suite": "core",
        "paradigm": "0_core_pharmacophore_3d_plm",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 717938,
        "debiased_loss_gamma": 0.35,
    },
    "wo_3D_Branch": {
        "display_name": "w/o 3D Branch",
        "suite": "ablations",
        "paradigm": "0_ablation_sequence_plm",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 287713,
        "debiased_loss_gamma": 0.0,
    },
    "wo_SubResidue_Slots": {
        "display_name": "w/o Sub-Residue Slots",
        "suite": "ablations",
        "paradigm": "0_ablation_k1_granularity",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 687218,
        "debiased_loss_gamma": 0.35,
    },
    "wo_Biophys_Potentials": {
        "display_name": "w/o Biophysical Potentials",
        "suite": "ablations",
        "paradigm": "0_ablation_biophysical_potentials",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 717938,
        "debiased_loss_gamma": 0.35,
    },
    "wo_PhysChem_Priors": {
        "display_name": "w/o PhysChem & Comp Priors",
        "suite": "ablations",
        "paradigm": "0_ablation_physchem_priors",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 649214,
        "debiased_loss_gamma": 0.35,
    },
    "wo_3D_Coordinates": {
        "display_name": "w/o 3D Coordinates",
        "suite": "ablations",
        "paradigm": "0_ablation_geometry_neutral",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 717938,
        "debiased_loss_gamma": 0.35,
    },
    "wo_MultiScale_Readout": {
        "display_name": "w/o Multi-Scale Readout",
        "suite": "ablations",
        "paradigm": "0_ablation_multiscale_readout",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 650162,
        "debiased_loss_gamma": 0.35,
    },
    "wo_Debiased_Loss": {
        "display_name": "w/o Disulfide-Debiased Loss",
        "suite": "ablations",
        "paradigm": "0_ablation_debiased_loss",
        "is_neural": True,
        "requires_server_3slot": True,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 717938,
        "debiased_loss_gamma": 0.0,
    },
    "AAC_DPC_ET": {
        "display_name": "ExtraTrees on 420-D AAC+DPC (ToxinPred 3.0 Classical Baseline)",
        "suite": "baselines",
        "paradigm": "1_classical_ml",
        "is_neural": False,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42],
        "expected_trainable_parameters": 0,
        "debiased_loss_gamma": 0.0,
    },
    "AAC_DPC_RF": {
        "display_name": "RandomForest on 460-D AAC+DPC+AAindex20 (ToxinPred Paradigm Baseline)",
        "suite": "baselines",
        "paradigm": "1_classical_ml",
        "is_neural": False,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42],
        "expected_trainable_parameters": 0,
        "debiased_loss_gamma": 0.0,
    },
    "ESM2_LR": {
        "display_name": "L2 Logistic Regression on 1280-D Frozen ESM-2 Mean Embeddings",
        "suite": "baselines",
        "paradigm": "1_classical_ml",
        "is_neural": False,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42],
        "expected_trainable_parameters": 0,
        "debiased_loss_gamma": 0.0,
    },
    "ToxIBTL": {
        "display_name": "ToxIBTL (BLOSUM62 BiGRU + 578-D FEGS + Information Bottleneck)",
        "suite": "baselines",
        "paradigm": "2_sequence_1d_dl",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 842625,
        "debiased_loss_gamma": 0.0,
    },
    "CAPTP": {
        "display_name": "CAPTP (1D Conv + Transformer Encoder + Cross-Attention Pooling)",
        "suite": "baselines",
        "paradigm": "2_sequence_1d_dl",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 1410594,
        "debiased_loss_gamma": 0.0,
    },
    "ATSE": {
        "display_name": "ATSE (Evolutionary BiLSTM-CNN + Molecular Bond-Graph GAT + Cross-Attention)",
        "suite": "baselines",
        "paradigm": "3_chemical_2d_multimodal_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 1203689,
        "debiased_loss_gamma": 0.0,
    },
    "ToxiPep": {
        "display_name": "ToxiPep Official Dual-Branch (BiGRU-Transformer + 2D Atom-Graph CNN)",
        "suite": "baselines",
        "paradigm": "3_chemical_2d_multimodal_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": False,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 2722626,
        "debiased_loss_gamma": 0.0,
    },
    "Residue_GIN": {
        "display_name": "Residue_GIN (Parameter-Matched C-alpha 10A + Sequential RBF GIN on ESM-2)",
        "suite": "baselines",
        "paradigm": "4_geometric_3d_plm_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 391806,
        "debiased_loss_gamma": 0.0,
    },
    "ToxGIN": {
        "display_name": "ToxGIN (ESM-2 + 553-D AAindex1 + 8A Centroid GIN + 5-Scale JK)",
        "suite": "baselines",
        "paradigm": "4_geometric_3d_plm_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 3460353,
        "debiased_loss_gamma": 0.0,
    },
    "PeptiTox": {
        "display_name": "PeptiTox (Official 5-Atom TransformerConv + EdgeMLP + Context + MeanPool, JCIM 2025)",
        "suite": "baselines",
        "paradigm": "4_geometric_3d_plm_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 1475969,
        "debiased_loss_gamma": 0.0,
    },
    "GVP_PLM": {
        "display_name": "GVP_PLM (SE(3)-Equivariant Scalar-Vector GVP-GNN + Frozen ESM-2)",
        "suite": "baselines",
        "paradigm": "4_geometric_3d_plm_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 842820,
        "debiased_loss_gamma": 0.0,
    },
    "EGNN_PLM": {
        "display_name": "EGNN_PLM (E(3)-Equivariant Coordinate-Updating GNN + Frozen ESM-2)",
        "suite": "baselines",
        "paradigm": "4_geometric_3d_plm_sota",
        "is_neural": True,
        "requires_server_3slot": False,
        "requires_server_3d_esm": True,
        "seeds": [42, 43, 44],
        "expected_trainable_parameters": 698497,
        "debiased_loss_gamma": 0.0,
    },
}


def canonical_model_id(name: str) -> str:
    clean = name.strip()
    if clean in MODEL_SPECS:
        return clean
    if clean in MODEL_ALIASES:
        return MODEL_ALIASES[clean]
    upper_map = {k.upper(): k for k in MODEL_SPECS}
    if clean.upper() in upper_map:
        return upper_map[clean.upper()]
    if clean.upper() in MODEL_ALIASES:
        return MODEL_ALIASES[clean.upper()]
    raise KeyError(
        f"Unknown model identifier '{name}'. Valid IDs: {ALL_MODEL_IDS}, suites: {list(SUITE_MODELS.keys())}"
    )


def resolve_models_arg(raw_models: Optional[Sequence[str] | str]) -> List[str]:
    if raw_models is None:
        return list(ALL_MODEL_IDS)
    if isinstance(raw_models, str):
        tokens = [t.strip() for t in raw_models.split(",") if t.strip()]
    else:
        tokens = []
        for item in raw_models:
            tokens.extend([t.strip() for t in str(item).split(",") if t.strip()])
    if not tokens:
        return list(ALL_MODEL_IDS)

    resolved: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in SUITE_MODELS:
            for mid in SUITE_MODELS[low]:
                if mid not in resolved:
                    resolved.append(mid)
        else:
            mid = canonical_model_id(tok)
            if mid not in resolved:
                resolved.append(mid)
    return resolved


@dataclass
class PeptiPhys3DConfig:
    distance_only: bool = False
    esm_dim: int = 1280
    aaindex_dim: int = 553
    aaindex_proj_dim: int = 32
    comp_in_dim: int = 474
    comp_proj_dim: int = 64
    scalar_in_dim: int = 16
    dihedral_dim: int = 6
    pharm_dim: int = 96
    residue_dim: int = 160
    num_layers: int = 3
    num_heads: int = 4
    num_rbf: int = 16
    contact_cutoff: float = 10.0
    dropout: float = 0.1
    esm_dropout: float = 0.15
    classifier_dropout: float = 0.25
    pharm_peak_dim: int = 64
    use_3slot_hierarchy: bool = True
    use_dihedrals: bool = True
    use_sparse_slot_graph: bool = True
    use_equivariant_vectors: bool = False
    use_multiscale_pool: bool = True
    use_physchem_priors: bool = True
    use_elec_potential: bool = True
    use_disulfide_potential: bool = True
    use_orient_potential: bool = True
    use_hydro_potential: bool = True
    use_confidence_gate: bool = True
    use_esm2_fusion: bool = True

    def __post_init__(self) -> None:
        if any(
            getattr(self, k) < 1
            for k in (
                "esm_dim",
                "aaindex_dim",
                "aaindex_proj_dim",
                "comp_in_dim",
                "comp_proj_dim",
                "pharm_dim",
                "residue_dim",
                "num_layers",
                "num_heads",
                "num_rbf",
                "pharm_peak_dim",
            )
        ):
            raise ValueError("Model dimensions and layer counts must be positive")
        if (
            self.scalar_in_dim != 16
            or self.dihedral_dim != 6
            or self.pharm_dim % self.num_heads != 0
            or not (0.0 <= self.dropout < 1.0)
            or not (0.0 <= self.esm_dropout < 1.0)
            or not (0.0 <= self.classifier_dropout < 1.0)
            or self.contact_cutoff <= 0.0
        ):
            raise ValueError("Invalid scalar/dihedral dimension, head division, dropout, or contact_cutoff")


def get_peptiphys3d_variant_config(variant: str, aaindex_dim: int = 553) -> PeptiPhys3DConfig:
    v = canonical_model_id(variant)
    if v in ("PeptiPhys3D", "wo_Debiased_Loss"):
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=True,
            use_dihedrals=True,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=True,
            use_physchem_priors=True,
            use_confidence_gate=True,
            use_elec_potential=True,
            use_disulfide_potential=True,
            use_orient_potential=True,
            use_hydro_potential=True,
            use_esm2_fusion=True,
        )
    if v == "wo_SubResidue_Slots":
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=False,
            use_dihedrals=True,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=True,
            use_physchem_priors=True,
            use_confidence_gate=True,
            use_elec_potential=True,
            use_disulfide_potential=True,
            use_orient_potential=True,
            use_hydro_potential=True,
            use_esm2_fusion=True,
        )
    if v == "wo_Biophys_Potentials":
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=True,
            use_dihedrals=True,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=True,
            use_physchem_priors=True,
            use_confidence_gate=True,
            use_elec_potential=False,
            use_disulfide_potential=False,
            use_orient_potential=False,
            use_hydro_potential=False,
            use_esm2_fusion=True,
        )
    if v == "wo_PhysChem_Priors":
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=True,
            use_dihedrals=True,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=True,
            use_physchem_priors=False,
            use_confidence_gate=True,
            use_elec_potential=True,
            use_disulfide_potential=True,
            use_orient_potential=True,
            use_hydro_potential=True,
            use_esm2_fusion=True,
        )
    if v == "wo_3D_Coordinates":
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=True,
            use_dihedrals=False,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=True,
            use_physchem_priors=True,
            use_confidence_gate=True,
            use_elec_potential=False,
            use_disulfide_potential=False,
            use_orient_potential=False,
            use_hydro_potential=False,
            use_esm2_fusion=True,
        )
    if v == "wo_MultiScale_Readout":
        return PeptiPhys3DConfig(
            aaindex_dim=aaindex_dim,
            distance_only=False,
            use_3slot_hierarchy=True,
            use_dihedrals=True,
            use_sparse_slot_graph=True,
            use_equivariant_vectors=False,
            use_multiscale_pool=False,
            use_physchem_priors=True,
            use_confidence_gate=True,
            use_elec_potential=True,
            use_disulfide_potential=True,
            use_orient_potential=True,
            use_hydro_potential=True,
            use_esm2_fusion=True,
        )
    raise ValueError(f"Variant {variant} does not use PeptiPhys3DConfig")


class GaussianRBF(nn.Module):
    def __init__(self, num_rbf: int = 16, d_min: float = 0.0, d_max: float = 20.0) -> None:
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_rbf)
        widths = torch.full((num_rbf,), (d_max - d_min) / num_rbf)
        self.register_buffer("centers", centers)
        self.register_buffer("widths", widths)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers
        return torch.exp(-0.5 * (diff / self.widths) ** 2)


class BiophysicalPotentialAttentionBlock(nn.Module):

    def __init__(self, cfg: PeptiPhys3DConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d = cfg.pharm_dim
        self.h = cfg.num_heads
        self.d_k = self.d // self.h
        self.edge_dim = 1 + 1 + 4 + 1 + cfg.num_rbf + 3

        self.w_l = nn.Linear(self.d, self.d, bias=False)
        self.w_r = nn.Linear(self.d, self.d, bias=False)
        self.w_e = nn.Linear(self.edge_dim, self.d, bias=False)
        self.v_proj = nn.Linear(self.d, self.d, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(1, 1, 1, self.h, self.d_k))
        nn.init.xavier_uniform_(self.attn_vec)

        self.potential_to_heads = nn.Sequential(
            nn.Linear(self.edge_dim, self.h * 4),
            nn.GELU(),
            nn.Linear(self.h * 4, self.h),
        )
        self.out_proj = nn.Linear(self.d, self.d)
        self.norm1 = nn.LayerNorm(self.d)

        if cfg.use_equivariant_vectors:
            self.vec_mix: Optional[nn.Linear] = nn.Linear(2, 2, bias=False)
            self.scalar_to_vec_gate: Optional[nn.Linear] = nn.Linear(self.d, 2)
            self.radial_force_mlp: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(self.d + self.edge_dim, self.d // 2),
                nn.GELU(),
                nn.Linear(self.d // 2, 2),
            )
            self.vec_to_scalar: Optional[nn.Linear] = nn.Linear(3, self.d)
        else:
            self.vec_mix = None
            self.scalar_to_vec_gate = None
            self.radial_force_mlp = None
            self.vec_to_scalar = None

        self.ffn = nn.Sequential(
            nn.Linear(self.d, self.d * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(self.d * 2, self.d),
        )
        self.norm2 = nn.LayerNorm(self.d)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        S: torch.Tensor,
        V: torch.Tensor,
        r_hat: torch.Tensor,
        edge_in: torch.Tensor,
        slot_edges: torch.Tensor,
        slot_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = S.shape

        ql = self.w_l(S).view(B, N, self.h, self.d_k)
        kr = self.w_r(S).view(B, N, self.h, self.d_k)
        ee = self.w_e(edge_in).view(B, N, N, self.h, self.d_k)
        val = self.v_proj(S).view(B, N, self.h, self.d_k)

        act = F.leaky_relu(ql[:, :, None, :, :] + kr[:, None, :, :, :] + ee, negative_slope=0.2)
        scores = (act * self.attn_vec).sum(dim=-1) + self.potential_to_heads(edge_in)
        scores = scores.masked_fill(~slot_edges.unsqueeze(-1), -1e9)
        has_edge = slot_edges.any(dim=2, keepdim=True).unsqueeze(-1)
        alpha = torch.where(has_edge, torch.softmax(scores, dim=2), torch.zeros_like(scores))
        alpha = alpha * slot_mask.unsqueeze(2).unsqueeze(-1)
        alpha_drop = self.dropout(alpha)

        msg = torch.einsum("buvh,bvhd->buhd", alpha_drop, val).reshape(B, N, self.d)
        edge_val = torch.einsum("buvh,buvhd->buhd", alpha_drop, ee).reshape(B, N, self.d)
        agg = self.out_proj(msg + edge_val)
        S = self.norm1(S + self.dropout(agg)) * slot_mask.unsqueeze(-1)

        attn_mean = alpha.mean(dim=-1)
        if self.cfg.use_equivariant_vectors:
            assert self.vec_mix is not None and self.scalar_to_vec_gate is not None
            assert self.radial_force_mlp is not None and self.vec_to_scalar is not None
            V_mixed = self.vec_mix(V.transpose(-1, -2)).transpose(-1, -2)
            v_gate = torch.sigmoid(self.scalar_to_vec_gate(S)).unsqueeze(-1)
            V_agg = torch.einsum("buv,bvkc->bukc", attn_mean, v_gate * V_mixed)

            lin0 = self.radial_force_mlp[0]
            neighbor = F.linear(S, lin0.weight[:, : self.d], lin0.bias).unsqueeze(1)
            pair = F.linear(edge_in, lin0.weight[:, self.d :], None)
            radial_coef = torch.tanh(self.radial_force_mlp[2](F.gelu(neighbor + pair)))
            radial_weights = attn_mean.unsqueeze(-1) * radial_coef
            radial_vec = torch.einsum("buvk,buvc->bukc", radial_weights, r_hat)

            V = (V + 0.5 * V_agg + 0.5 * radial_vec) * slot_mask.unsqueeze(-1).unsqueeze(-1)

            v_norm = torch.sqrt(torch.sum(V * V, dim=-1) + 1e-8)
            v_dot = torch.sum(V[:, :, 0, :] * V[:, :, 1, :], dim=-1, keepdim=True)
            v_cos = v_dot / (v_norm[:, :, 0:1] * v_norm[:, :, 1:2] + 1e-6)
            v_inv = torch.cat([torch.log1p(v_norm), v_cos], dim=-1) * slot_mask.unsqueeze(-1)

            S = (S + self.dropout(self.vec_to_scalar(v_inv))) * slot_mask.unsqueeze(-1)
        else:
            V = torch.zeros_like(V)

        S = self.norm2(S + self.dropout(self.ffn(S))) * slot_mask.unsqueeze(-1)
        return S, V, attn_mean


class PeptiPhys3D(nn.Module):

    def __init__(self, cfg: Optional[PeptiPhys3DConfig] = None, classifier_hidden_dim: int = 256) -> None:
        super().__init__()
        self.cfg = cfg or get_peptiphys3d_variant_config("PeptiPhys3D")
        d_p = self.cfg.pharm_dim
        d_r = self.cfg.residue_dim

        self.rbf = GaussianRBF(num_rbf=self.cfg.num_rbf, d_min=0.0, d_max=20.0)
        if self.cfg.use_physchem_priors:
            self.aaindex_proj: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(self.cfg.aaindex_dim, self.cfg.aaindex_proj_dim),
                nn.LayerNorm(self.cfg.aaindex_proj_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            slot_in_dim = self.cfg.scalar_in_dim + self.cfg.dihedral_dim + self.cfg.aaindex_proj_dim
        else:
            self.aaindex_proj = None
            slot_in_dim = self.cfg.scalar_in_dim + self.cfg.dihedral_dim
        self.slot_in_dim = slot_in_dim

        self.scalar_proj = nn.Sequential(
            nn.Linear(slot_in_dim, d_p),
            nn.LayerNorm(d_p),
        )
        self.raw_kappa = nn.Parameter(torch.tensor(0.15))
        self.blocks = nn.ModuleList(
            [BiophysicalPotentialAttentionBlock(self.cfg) for _ in range(self.cfg.num_layers)]
        )

        self.num_slots = 3 if self.cfg.use_3slot_hierarchy else 1
        self.vec_inv_dim = 3 if self.cfg.use_equivariant_vectors else 0
        agg_in_dim = self.num_slots * (d_p + self.vec_inv_dim) + 4
        self.pharm_to_res = nn.Sequential(
            nn.Linear(agg_in_dim, d_r),
            nn.LayerNorm(d_r),
        )

        if self.cfg.use_esm2_fusion:
            self.esm_proj = nn.Sequential(
                nn.Linear(self.cfg.esm_dim, d_r),
                nn.LayerNorm(d_r),
            )
            self.esm_drop = nn.Dropout(self.cfg.esm_dropout)
            self.fusion_gate = nn.Linear(d_r * 2 + 4, d_r)
            nn.init.normal_(self.fusion_gate.weight, std=0.02)
            nn.init.zeros_(self.fusion_gate.bias)
            self.fuse_norm = nn.LayerNorm(d_r)

        if self.cfg.use_multiscale_pool:
            self.pharm_peak_proj: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(d_r, self.cfg.pharm_peak_dim),
                nn.LayerNorm(self.cfg.pharm_peak_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            cls_in_dim = d_r * 2 + self.cfg.pharm_peak_dim
        else:
            self.pharm_peak_proj = None
            cls_in_dim = d_r

        if self.cfg.use_physchem_priors:
            self.comp_proj: Optional[nn.Sequential] = nn.Sequential(
                nn.LayerNorm(self.cfg.comp_in_dim),
                nn.Dropout(0.30),
                nn.Linear(self.cfg.comp_in_dim, self.cfg.comp_proj_dim),
                nn.LayerNorm(self.cfg.comp_proj_dim),
                nn.GELU(),
                nn.Dropout(0.30),
            )
            cls_in_dim += self.cfg.comp_proj_dim
        else:
            self.comp_proj = None

        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.cfg.classifier_dropout),
            nn.Linear(classifier_hidden_dim, 1),
        )

    def _active_channel_flag(
        self,
        flag_name: str,
        override_mask: Optional[Dict[str, bool]] = None,
    ) -> bool:
        if self.cfg.distance_only:
            return False
        if override_mask is not None and flag_name in override_mask:
            return bool(override_mask[flag_name])
        return bool(getattr(self.cfg, flag_name))

    def _compute_four_channel_potentials(
        self,
        coords: torch.Tensor,
        orient: torch.Tensor,
        charge: torch.Tensor,
        hydro: torch.Tensor,
        sasa: torch.Tensor,
        cys_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        override_mask: Optional[Dict[str, bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = coords.shape
        K = self.num_slots
        L = N // K

        diff = coords.unsqueeze(2) - coords.unsqueeze(1)
        dist = torch.norm(diff, dim=-1)
        r_hat = -diff / (dist.unsqueeze(-1) + 1e-7)

        res_idx = torch.arange(L, device=coords.device).repeat_interleave(K)
        res_diff = (res_idx.unsqueeze(0) - res_idx.unsqueeze(1)).abs()
        same_res = (res_diff == 0).unsqueeze(0)
        seq_adj = (res_diff == 1).unsqueeze(0)
        diff_res_mask = (res_diff > 0).to(coords.dtype).unsqueeze(0)

        kappa = F.softplus(self.raw_kappa)
        q_prod = charge.unsqueeze(2) * charge.unsqueeze(1)
        phi_elec = (q_prod / (dist + 1.5)) * torch.exp(-kappa * dist)
        if not self._active_channel_flag("use_elec_potential", override_mask):
            phi_elec = torch.zeros_like(phi_elec)

        cys_pair = (cys_mask.unsqueeze(2) * cys_mask.unsqueeze(1)) * diff_res_mask
        phi_ss = cys_pair * torch.exp(-0.5 * ((dist - 2.05) / 0.45) ** 2)
        if not self._active_channel_flag("use_disulfide_potential", override_mask):
            phi_ss = torch.zeros_like(phi_ss)

        u_axis = orient[:, :, 0, :]
        u_norm = orient[:, :, 1, :]
        axis_dot = torch.einsum("buc,bvc->buv", u_axis, u_axis)
        norm_dot = torch.einsum("buc,bvc->buv", u_norm, u_norm)
        u_r_dot = torch.einsum("buc,buvc->buv", u_axis, r_hat)
        v_r_dot = torch.einsum("bvc,buvc->buv", u_axis, r_hat)
        spatial_decay_o = torch.exp(-0.5 * (dist / 6.0) ** 2)
        phi_orient = torch.stack([axis_dot, norm_dot, u_r_dot, v_r_dot], dim=-1) * spatial_decay_o.unsqueeze(-1)
        if not self._active_channel_flag("use_orient_potential", override_mask):
            phi_orient = torch.zeros_like(phi_orient)

        surf_hydro = sasa * hydro
        phi_hydro = (surf_hydro.unsqueeze(2) * surf_hydro.unsqueeze(1)) * torch.exp(-0.5 * (dist / 5.0) ** 2)
        if not self._active_channel_flag("use_hydro_potential", override_mask):
            phi_hydro = torch.zeros_like(phi_hydro)

        rbf_feat = self.rbf(dist)
        tertiary_contact = (res_diff >= 2).unsqueeze(0) & (dist <= self.cfg.contact_cutoff)
        topo_feat = torch.stack(
            [
                same_res.expand(B, N, N).to(coords.dtype),
                seq_adj.expand(B, N, N).to(coords.dtype),
                tertiary_contact.to(coords.dtype),
            ],
            dim=-1,
        )
        phys_potentials = torch.cat(
            [
                phi_elec.unsqueeze(-1),
                phi_ss.unsqueeze(-1),
                phi_orient,
                phi_hydro.unsqueeze(-1),
                rbf_feat,
                topo_feat,
            ],
            dim=-1,
        )

        valid_bool = slot_mask > 0.5
        pair_valid = valid_bool.unsqueeze(2) & valid_bool.unsqueeze(1)
        diag = torch.eye(N, device=coords.device, dtype=torch.bool).unsqueeze(0)
        if self.cfg.use_sparse_slot_graph:
            slot_edges = pair_valid & (~diag) & (same_res | seq_adj | (dist <= self.cfg.contact_cutoff))
        else:
            slot_edges = pair_valid
        isolated = valid_bool & (~slot_edges.any(dim=-1))
        slot_edges = slot_edges | (diag & isolated.unsqueeze(-1))

        local_edge = (same_res | seq_adj).expand(B, N, N).to(coords.dtype)
        return phys_potentials, r_hat, phi_ss, slot_edges, local_edge

    def forward(
        self,
        group_coords: torch.Tensor,
        group_orient: torch.Tensor,
        group_scalars: torch.Tensor,
        group_charge: torch.Tensor,
        group_hydro: torch.Tensor,
        group_sasa: torch.Tensor,
        group_plddt: torch.Tensor,
        group_cys_mask: torch.Tensor,
        residue_mask: torch.Tensor,
        esm_emb: Optional[torch.Tensor] = None,
        group_valid_mask: Optional[torch.Tensor] = None,
        dihedrals_sincos: Optional[torch.Tensor] = None,
        group_orient_valid: Optional[torch.Tensor] = None,
        aaindex_norm: Optional[torch.Tensor] = None,
        aac_dpc: Optional[torch.Tensor] = None,
        aaindex_summary: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        potential_channel_mask: Optional[Dict[str, bool]] = None,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        B, L, _, _ = group_coords.shape
        if group_valid_mask is None:
            raise ValueError("group_valid_mask is mandatory")
        res_bool = residue_mask.bool()
        res_float = res_bool.to(group_coords.dtype)
        mask = group_valid_mask.bool() & res_bool.unsqueeze(-1)

        def clean(x: torch.Tensor, trailing: Tuple[int, ...]) -> torch.Tensor:
            if x.shape != (B, L, 3) + trailing:
                raise ValueError(f"Feature shape mismatch: got {x.shape}, expected {(B, L, 3) + trailing}")
            m = mask.reshape(B, L, 3, *([1] * len(trailing)))
            x_clean = torch.where(m, x, torch.zeros_like(x))
            return x_clean[:, :, : self.num_slots]

        group_coords = clean(group_coords, (3,))
        group_orient = clean(group_orient, (2, 3))
        if group_orient_valid is not None:
            ov = group_orient_valid.bool()[:, :, : self.num_slots] & mask[:, :, : self.num_slots].unsqueeze(-1)
            group_orient = torch.where(ov.unsqueeze(-1), group_orient, torch.zeros_like(group_orient))

        group_scalars = clean(group_scalars, (self.cfg.scalar_in_dim,))
        group_charge = clean(group_charge, ())
        group_hydro = clean(group_hydro, ())
        group_sasa = clean(group_sasa, ())
        group_plddt = clean(group_plddt, ())
        group_cys_mask = clean(group_cys_mask, ())

        if self.cfg.use_esm2_fusion and esm_emb is None:
            raise ValueError("ESM fusion requires aligned esm_emb")
        if esm_emb is not None:
            esm_emb = torch.where(res_bool.unsqueeze(-1), esm_emb, torch.zeros_like(esm_emb))

        if self.cfg.distance_only:
            group_orient = torch.zeros_like(group_orient)
            group_scalars = torch.cat(
                [group_scalars[..., :3], torch.zeros_like(group_scalars[..., 3:])],
                dim=-1,
            )

        K = self.num_slots
        slot_mask_bool = mask[:, :, :K]
        if dihedrals_sincos is None or (not self.cfg.use_dihedrals) or self.cfg.distance_only:
            dih_res = group_coords.new_zeros((B, L, self.cfg.dihedral_dim))
        else:
            dih_res = torch.where(
                res_bool.unsqueeze(-1),
                dihedrals_sincos.to(group_coords.dtype),
                group_coords.new_zeros((B, L, self.cfg.dihedral_dim)),
            )
        dih_slot = dih_res.unsqueeze(2).expand(B, L, K, self.cfg.dihedral_dim)
        dih_slot = torch.where(slot_mask_bool.unsqueeze(-1), dih_slot, torch.zeros_like(dih_slot))

        if self.cfg.use_physchem_priors:
            assert self.aaindex_proj is not None
            if aaindex_norm is None:
                aa_in = group_coords.new_zeros((B, L, self.cfg.aaindex_dim))
            else:
                aa_in = torch.where(
                    res_bool.unsqueeze(-1),
                    aaindex_norm.to(group_coords.dtype),
                    group_coords.new_zeros((B, L, self.cfg.aaindex_dim)),
                )
            aa_feat = self.aaindex_proj(aa_in) * res_float.unsqueeze(-1)
            aa_slot = aa_feat.unsqueeze(2).expand(B, L, K, self.cfg.aaindex_proj_dim)
            aa_slot = torch.where(slot_mask_bool.unsqueeze(-1), aa_slot, torch.zeros_like(aa_slot))
            slot_scalars_in = torch.cat([group_scalars, dih_slot, aa_slot], dim=-1)
        else:
            slot_scalars_in = torch.cat([group_scalars, dih_slot], dim=-1)

        slot_mask = slot_mask_bool.reshape(B, L * K).to(group_coords.dtype)
        coords_flat = group_coords.reshape(B, L * K, 3)
        orient_flat = group_orient.reshape(B, L * K, 2, 3)
        scalars_flat = slot_scalars_in.reshape(B, L * K, self.slot_in_dim)
        charge_flat = group_charge.reshape(B, L * K)
        hydro_flat = group_hydro.reshape(B, L * K)
        sasa_flat = group_sasa.reshape(B, L * K)
        plddt_flat = group_plddt.reshape(B, L * K)
        cys_flat = group_cys_mask.reshape(B, L * K)

        S = self.scalar_proj(scalars_flat) * slot_mask.unsqueeze(-1)
        V = orient_flat * slot_mask.unsqueeze(-1).unsqueeze(-1)

        phys_potentials, r_hat, phi_ss, slot_edges, local_edge = self._compute_four_channel_potentials(
            coords_flat,
            orient_flat,
            charge_flat,
            hydro_flat,
            sasa_flat,
            cys_flat,
            slot_mask,
            override_mask=potential_channel_mask,
        )
        pair_slot_mask = slot_mask.unsqueeze(2) * slot_mask.unsqueeze(1)
        phys_potentials = phys_potentials * pair_slot_mask.unsqueeze(-1)
        phi_ss = phi_ss * pair_slot_mask

        conf_weight = plddt_flat.unsqueeze(2) * plddt_flat.unsqueeze(1)
        if self.cfg.use_confidence_gate and not self.cfg.distance_only:
            edge_conf = local_edge + (1.0 - local_edge) * (0.25 + 0.75 * conf_weight)
            edge_in = phys_potentials * edge_conf.unsqueeze(-1)
        else:
            edge_in = phys_potentials

        attn_maps = []
        for block in self.blocks:
            S, V, attn_mean = block(S, V, r_hat, edge_in, slot_edges, slot_mask)
            if return_diagnostics:
                attn_maps.append(attn_mean)

        if self.vec_inv_dim > 0:
            v_norm_f = torch.sqrt(torch.sum(V * V, dim=-1) + 1e-8)
            v_dot_f = torch.sum(V[:, :, 0, :] * V[:, :, 1, :], dim=-1, keepdim=True)
            v_cos_f = v_dot_f / (v_norm_f[:, :, 0:1] * v_norm_f[:, :, 1:2] + 1e-6)
            v_inv_res: Optional[torch.Tensor] = (
                torch.cat([torch.log1p(v_norm_f), v_cos_f], dim=-1) * slot_mask.unsqueeze(-1)
            ).reshape(B, L, K * 3)
        else:
            v_inv_res = None

        need_surface_inv = (
            K == 3
            and (not self.cfg.distance_only)
            and (
                self._active_channel_flag("use_elec_potential", potential_channel_mask)
                or self._active_channel_flag("use_disulfide_potential", potential_channel_mask)
                or self._active_channel_flag("use_hydro_potential", potential_channel_mask)
            )
        )
        if not need_surface_inv:
            b_i = torch.zeros((B, L, 4), device=S.device, dtype=S.dtype)
            phi_ss_dist = torch.zeros((B, L, L), device=S.device, dtype=S.dtype)
        else:
            x_bb = group_coords[:, :, 0, :]
            x_dist = group_coords[:, :, 2, :]
            diff_res = x_dist.unsqueeze(1) - x_bb.unsqueeze(2)
            dist_res = torch.norm(diff_res, dim=-1)
            u_res = diff_res / (dist_res.unsqueeze(-1) + 1e-7)
            pair_res_mask = (mask[:, :, 0].unsqueeze(2) & mask[:, :, 2].unsqueeze(1)).unsqueeze(-1)

            a_j = group_sasa[:, :, 2]
            h_j = group_hydro[:, :, 2]
            q_j = group_charge[:, :, 2]

            w_hydro = (a_j * h_j).unsqueeze(1) * torch.exp(-0.5 * (dist_res / 6.0) ** 2)
            mu_hydro = torch.sum(w_hydro.unsqueeze(-1) * u_res * pair_res_mask, dim=2)

            kappa = F.softplus(self.raw_kappa)
            w_elec = (q_j.unsqueeze(1) / ((dist_res + 1.5) ** 2)) * torch.exp(-kappa * dist_res)
            E_elec = torch.sum(w_elec.unsqueeze(-1) * u_res * pair_res_mask, dim=2)

            mu_norm = torch.norm(mu_hydro, dim=-1)
            E_norm = torch.norm(E_elec, dim=-1)
            cos_theta = torch.sum(mu_hydro * E_elec, dim=-1) / (mu_norm * E_norm + 1e-7)

            phi_ss_dist = phi_ss[:, 2::3, 2::3]
            max_ss_per_res = phi_ss_dist.max(dim=-1).values

            if not self._active_channel_flag("use_hydro_potential", potential_channel_mask):
                mu_norm = torch.zeros_like(mu_norm)
                cos_theta = torch.zeros_like(cos_theta)
            if not self._active_channel_flag("use_elec_potential", potential_channel_mask):
                E_norm = torch.zeros_like(E_norm)
                cos_theta = torch.zeros_like(cos_theta)

            b_i = (
                torch.stack([torch.log1p(mu_norm), torch.log1p(E_norm), cos_theta, max_ss_per_res], dim=-1)
                * res_float.unsqueeze(-1)
            )

        S_res = S.reshape(B, L, K * self.cfg.pharm_dim)
        res_in = torch.cat([S_res, v_inv_res, b_i], dim=-1) if v_inv_res is not None else torch.cat([S_res, b_i], dim=-1)
        H_phys = self.pharm_to_res(res_in)
        H_phys = H_phys * slot_mask_bool.any(-1).unsqueeze(-1).to(H_phys.dtype)

        if self.cfg.use_esm2_fusion and esm_emb is not None:
            E_proj = self.esm_proj(esm_emb.float().detach()) * res_float.unsqueeze(-1)
            E_reg = self.esm_drop(E_proj)
            slot_f = mask[:, :, :K].to(group_plddt.dtype)
            if self.cfg.use_confidence_gate and not self.cfg.distance_only:
                c_res = (group_plddt * slot_f).sum(dim=-1) / slot_f.sum(dim=-1).clamp_min(1.0)
            else:
                c_res = res_float
            c_res = c_res.to(H_phys.dtype)
            alpha = c_res.unsqueeze(-1) * torch.tanh(self.fusion_gate(torch.cat([E_reg, H_phys, b_i], dim=-1)))
            H = self.fuse_norm(E_reg + alpha * H_phys) * res_float.unsqueeze(-1)
        else:
            H = H_phys * res_float.unsqueeze(-1)

        parts: List[torch.Tensor]
        if self.cfg.use_multiscale_pool:
            assert self.pharm_peak_proj is not None
            z_mean = _masked_mean_pool(H, res_bool)
            z_max = _masked_max_pool(H, res_bool)
            z_pharm = self.pharm_peak_proj(_masked_max_pool(H_phys, res_bool))
            parts = [z_mean, z_max, z_pharm]
        else:
            parts = [_masked_mean_pool(H, res_bool)]

        if self.cfg.use_physchem_priors:
            assert self.comp_proj is not None
            aac_t = (
                torch.log1p(aac_dpc.to(H.dtype).clamp_min(0.0))
                if aac_dpc is not None
                else H.new_zeros((B, 420))
            )
            aai_sum_t = (
                aaindex_summary.to(H.dtype)
                if aaindex_summary is not None
                else H.new_zeros((B, 40))
            )
            b_mean = _masked_mean_pool(b_i, res_bool)
            b_max = _masked_max_pool(b_i, res_bool)
            res_cnt = res_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            dm_bool = slot_mask_bool[:, :, -1]
            dm = dm_bool.to(H.dtype)
            q_d = group_charge[:, :, -1] * dm
            surf_h = (group_sasa[:, :, -1] * group_hydro[:, :, -1]) * dm
            arom_d = group_scalars[:, :, -1, 8] * dm
            surf_q_abs = (group_sasa[:, :, -1] * group_charge[:, :, -1].abs()) * dm
            has_dm = dm_bool.any(dim=1, keepdim=True)
            surf_h_max = torch.where(
                has_dm,
                surf_h.masked_fill(~dm_bool, -1e9).max(dim=1, keepdim=True).values.clamp(min=-10.0, max=10.0),
                H.new_zeros((B, 1)),
            )
            bio_stats = torch.cat(
                [
                    q_d.sum(dim=1, keepdim=True) / res_cnt,
                    q_d.abs().sum(dim=1, keepdim=True) / res_cnt,
                    surf_h.sum(dim=1, keepdim=True) / res_cnt,
                    surf_h_max,
                    arom_d.sum(dim=1, keepdim=True) / res_cnt,
                    surf_q_abs.sum(dim=1, keepdim=True) / res_cnt,
                ],
                dim=-1,
            )
            comp_raw = torch.cat([aac_t, aai_sum_t, b_mean, b_max, bio_stats], dim=-1)
            z_comp = self.comp_proj(comp_raw)
            parts.append(z_comp)

        z = torch.cat(parts, dim=-1)
        logits = self.classifier(z).squeeze(-1)
        probs = torch.sigmoid(logits)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "probs": probs,
            "residue_repr": H,
            "biophys_invariants": b_i,
        }
        if return_diagnostics:
            out["slot_scalars"] = S
            out["slot_vectors"] = V
            out["slot_mask"] = slot_mask
            out["potentials"] = phys_potentials
            out["attn_maps"] = torch.stack(attn_maps, dim=1)
            out["phi_ss_dist"] = phi_ss_dist
        return out


class GeometryNeutralPeptiPhys3D(PeptiPhys3D):

    def __init__(self, aaindex_dim: int = 553) -> None:
        super().__init__(
            cfg=get_peptiphys3d_variant_config("wo_3D_Coordinates", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )

    def _compute_four_channel_potentials(
        self,
        coords: torch.Tensor,
        orient: torch.Tensor,
        charge: torch.Tensor,
        hydro: torch.Tensor,
        sasa: torch.Tensor,
        cys_mask: torch.Tensor,
        slot_mask: torch.Tensor,
        override_mask: Optional[Dict[str, bool]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = coords.shape
        K = self.num_slots
        L = N // K

        res_idx = torch.arange(L, device=coords.device).repeat_interleave(K)
        res_diff = (res_idx.unsqueeze(0) - res_idx.unsqueeze(1)).abs()
        same_res = (res_diff == 0).unsqueeze(0)
        seq_adj = (res_diff == 1).unsqueeze(0)

        valid_bool = slot_mask > 0.5
        pair_valid = valid_bool.unsqueeze(2) & valid_bool.unsqueeze(1)
        diag = torch.eye(N, device=coords.device, dtype=torch.bool).unsqueeze(0)

        zeros_geom = coords.new_zeros((B, N, N, 7 + self.cfg.num_rbf))
        topo_feat = torch.stack(
            [
                same_res.expand(B, N, N).to(coords.dtype),
                seq_adj.expand(B, N, N).to(coords.dtype),
                coords.new_zeros((B, N, N)),
            ],
            dim=-1,
        )
        phys_potentials = torch.cat([zeros_geom, topo_feat], dim=-1)

        slot_edges = pair_valid & (~diag) & (same_res | seq_adj)
        isolated = valid_bool & (~slot_edges.any(dim=-1))
        slot_edges = slot_edges | (diag & isolated.unsqueeze(-1))
        local_edge = (same_res | seq_adj).expand(B, N, N).to(coords.dtype)

        return (
            phys_potentials,
            coords.new_zeros((B, N, N, 3)),
            coords.new_zeros((B, N, N)),
            slot_edges,
            local_edge,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        if len(args) >= 2:
            args_list = list(args)
            args_list[1] = torch.zeros_like(args_list[1])
            args = tuple(args_list)
        elif "group_orient" in kwargs and kwargs["group_orient"] is not None:
            kwargs["group_orient"] = torch.zeros_like(kwargs["group_orient"])
        kwargs["dihedrals_sincos"] = None
        return super().forward(*args, **kwargs)


class FrozenESMHead(nn.Module):

    def __init__(
        self,
        esm_dim: int = 1280,
        residue_dim: int = 160,
        hidden_dim: int = 256,
        esm_dropout: float = 0.15,
        dropout: float = 0.25,
        use_multiscale_pool: bool = True,
    ) -> None:
        super().__init__()
        self.use_multiscale_pool = bool(use_multiscale_pool)
        self.proj = nn.Sequential(nn.Linear(esm_dim, residue_dim), nn.LayerNorm(residue_dim))
        self.esm_drop = nn.Dropout(esm_dropout)
        cls_in_dim = residue_dim * 2 if self.use_multiscale_pool else residue_dim
        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        esm_emb: torch.Tensor,
        residue_mask: torch.Tensor,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        res_bool = residue_mask.bool()
        res_float = res_bool.to(esm_emb.dtype)
        esm_clean = torch.where(res_bool.unsqueeze(-1), esm_emb.float(), torch.zeros_like(esm_emb.float())).detach()
        h = self.proj(esm_clean) * res_float.unsqueeze(-1)
        h = self.esm_drop(h) * res_float.unsqueeze(-1)
        if self.use_multiscale_pool:
            z_mean = _masked_mean_pool(h, res_bool)
            z_max = _masked_max_pool(h, res_bool)
            pooled = torch.cat([z_mean, z_max], dim=-1)
        else:
            pooled = _masked_mean_pool(h, res_bool)
        logits = self.classifier(pooled).squeeze(-1)
        return {"logits": logits, "probs": torch.sigmoid(logits)}


def extract_learned_physics_parameters(model: PeptiPhys3D) -> Dict[str, Any]:
    raw_k = float(model.raw_kappa.detach().cpu().item())
    kappa = float(F.softplus(model.raw_kappa.detach().cpu()).item())
    lambda_deb = float(1.0 / max(kappa, 1e-8))

    layer_channel_l2: Dict[str, List[float]] = {
        "elec_col0": [],
        "disulfide_col1": [],
        "orient_cols2_5": [],
        "hydro_col6": [],
        "rbf_cols7_22": [],
    }
    for blk in model.blocks:
        w = blk.potential_to_heads[0].weight.detach().cpu()
        layer_channel_l2["elec_col0"].append(float(torch.norm(w[:, 0:1]).item()))
        layer_channel_l2["disulfide_col1"].append(float(torch.norm(w[:, 1:2]).item()))
        layer_channel_l2["orient_cols2_5"].append(float(torch.norm(w[:, 2:6]).item()))
        layer_channel_l2["hydro_col6"].append(float(torch.norm(w[:, 6:7]).item()))
        layer_channel_l2["rbf_cols7_22"].append(float(torch.norm(w[:, 7:23]).item()))

    fusion_gate_bias_mean = (
        float(model.fusion_gate.bias.detach().cpu().mean().item())
        if hasattr(model, "fusion_gate") and model.fusion_gate.bias is not None
        else 0.0
    )
    return {
        "raw_kappa": raw_k,
        "kappa_inv_A": kappa,
        "debye_screening_length_A": lambda_deb,
        "fixed_r_ss0_A": 2.05,
        "fixed_sigma_ss_A": 0.45,
        "fixed_sigma_orient_A": 6.0,
        "fixed_sigma_hydro_A": 5.0,
        "fusion_gate_bias_mean": fusion_gate_bias_mean,
        "attention_bias_first_layer_weight_norms": layer_channel_l2,
    }


def fit_classical_estimator(
    model_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    mid = canonical_model_id(model_id)
    if mid == "AAC_DPC_ET":
        scaler = None
        clf = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            random_state=int(seed),
            n_jobs=2,
        )
        clf.fit(X_train, y_train)
    elif mid == "AAC_DPC_RF":
        scaler = None
        clf = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            random_state=int(seed),
            n_jobs=2,
        )
        clf.fit(X_train, y_train)
    elif mid == "ESM2_LR":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        clf = LogisticRegression(
            C=1.0,
            max_iter=5000,
            tol=1e-5,
            solver="lbfgs",
            random_state=int(seed),
        )
        clf.fit(X_scaled, y_train)
    else:
        raise ValueError(f"Unknown classical model_id: {model_id}")

    return {
        "model_id": mid,
        "scaler": scaler,
        "clf": clf,
        "prob_clip_eps": 1e-6,
    }


def predict_classical_estimator(bundle: Dict[str, Any], X_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mid = canonical_model_id(str(bundle["model_id"]))
    scaler = bundle["scaler"]
    clf = bundle["clf"]
    eps = float(bundle.get("prob_clip_eps", 1e-6))

    X_in = scaler.transform(X_eval) if scaler is not None else X_eval
    probs = np.asarray(clf.predict_proba(X_in)[:, 1], dtype=np.float64)
    if mid == "ESM2_LR":
        logits = np.asarray(clf.decision_function(X_in), dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    else:
        p_clip = np.clip(probs, eps, 1.0 - eps)
        logits = np.log(p_clip / (1.0 - p_clip))
    return logits, probs


def serialize_classical_bundle(bundle: Dict[str, Any]) -> bytes:
    return pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL)


def deserialize_classical_bundle(raw_bytes: bytes) -> Dict[str, Any]:
    return pickle.loads(raw_bytes)


from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.unsqueeze(-1).float()
    return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)


def _masked_max_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = x.masked_fill(~mask.unsqueeze(-1), -1e9)
    return masked.max(dim=1).values


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, length: int) -> torch.Tensor:
        return self.pe[:, :length, :]


class ToxIBTLModel(nn.Module):

    def __init__(self, ib_dim: int = 128) -> None:
        super().__init__()
        self.bigru = nn.GRU(
            input_size=20,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.conv3 = nn.Conv1d(20, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(20, 64, kernel_size=5, padding=2)
        self.seq_norm = nn.LayerNorm(384)

        self.fegs_mlp = nn.Sequential(
            nn.Linear(578, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

        joint_dim = 384 * 2 + 128
        self.ib_mu = nn.Linear(joint_dim, ib_dim)
        self.ib_logvar = nn.Linear(joint_dim, ib_dim)

        self.classifier = nn.Sequential(
            nn.Linear(ib_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        blosum62: torch.Tensor,
        fegs: torch.Tensor,
        residue_mask: torch.Tensor,
        length: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_f = mask.unsqueeze(-1).float()
        B, L, _ = blosum62.shape
        x_seq = blosum62.float() * mask_f

        len_tensor = length if length is not None else lengths
        lengths_cpu = len_tensor.clamp_min(1).cpu() if len_tensor is not None else mask.sum(dim=1).clamp_min(1).cpu()

        packed = pack_padded_sequence(x_seq, lengths_cpu, batch_first=True, enforce_sorted=False)
        gru_packed, _ = self.bigru(packed)
        h_gru, _ = pad_packed_sequence(gru_packed, batch_first=True, total_length=L)
        h_gru = h_gru * mask_f

        x_conv_in = x_seq.transpose(1, 2)
        c3 = F.relu(self.conv3(x_conv_in)).transpose(1, 2) * mask_f
        c5 = F.relu(self.conv5(x_conv_in)).transpose(1, 2) * mask_f

        h_seq = self.seq_norm(torch.cat([h_gru, c3, c5], dim=-1)) * mask_f
        seq_repr = torch.cat([_masked_mean_pool(h_seq, mask), _masked_max_pool(h_seq, mask)], dim=-1)

        fegs_repr = self.fegs_mlp(fegs.float())
        joint = torch.cat([seq_repr, fegs_repr], dim=-1)

        mu = self.ib_mu(joint)
        logvar = torch.clamp(self.ib_logvar(joint), min=-10.0, max=4.0)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu

        kl_loss = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1))
        logits = self.classifier(z).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid(), "kl_loss": kl_loss}


class ConvModBlock(nn.Module):
    def __init__(self, d_model: int = 192, dropout: float = 0.1) -> None:
        super().__init__()
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.dw7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model)
        self.ctx_proj = nn.Linear(d_model * 3, d_model)
        self.val_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()
        x = x * mask_f
        xt = x.transpose(1, 2)
        c3 = self.dw3(xt).transpose(1, 2) * mask_f
        c5 = self.dw5(xt).transpose(1, 2) * mask_f
        c7 = self.dw7(xt).transpose(1, 2) * mask_f
        ctx = self.ctx_proj(F.gelu(torch.cat([c3, c5, c7], dim=-1))) * mask_f
        val = self.val_proj(x) * mask_f
        mod = self.out_proj(ctx * val) * mask_f
        x = self.norm1(x + self.drop(mod)) * mask_f
        x = self.norm2(x + self.drop(self.ffn(x))) * mask_f
        return x


class MaskedSelfAttnBlock(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()
        attn_out, _ = self.mha(x, x, x, key_padding_mask=~mask, need_weights=False)
        x = self.norm1(x + self.drop(attn_out)) * mask_f
        x = self.norm2(x + self.drop(self.ffn(x))) * mask_f
        return x


class CAPTPModel(nn.Module):

    def __init__(self, aaindex_dim: int = 553, d_model: int = 192) -> None:
        super().__init__()
        half = d_model // 2
        self.tok_emb = nn.Embedding(21, half, padding_idx=0)
        self.aa_proj = nn.Linear(aaindex_dim, half)
        self.in_proj = nn.Linear(d_model, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=128)

        self.conv_mods = nn.ModuleList([ConvModBlock(d_model=d_model, dropout=0.1) for _ in range(2)])
        self.attn_layers = nn.ModuleList(
            [MaskedSelfAttnBlock(d_model=d_model, n_heads=4, dropout=0.1) for _ in range(2)]
        )

        self.attn_pool = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        seq_tokens: torch.Tensor,
        aaindex_norm: torch.Tensor,
        residue_mask: torch.Tensor,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_f = mask.unsqueeze(-1).float()
        L = seq_tokens.shape[1]

        e_tok = self.tok_emb(seq_tokens.long())
        e_aa = self.aa_proj(aaindex_norm.float())
        h = self.in_proj(torch.cat([e_tok, e_aa], dim=-1)) + self.pos_enc(L)
        h = self.in_norm(h) * mask_f

        for cblock in self.conv_mods:
            h = cblock(h, mask)
        for ablock in self.attn_layers:
            h = ablock(h, mask)

        attn_logits = self.attn_pool(h).squeeze(-1).masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        h_att = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)
        h_mean = _masked_mean_pool(h, mask)

        logits = self.classifier(torch.cat([h_att, h_mean], dim=-1)).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


class ATSEGraphLayer(nn.Module):
    def __init__(self, hidden_dim: int = 192, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        self.q_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_emb = nn.Embedding(4, n_heads, padding_idx=0)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, bond_adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = h.shape
        mask_f = mask.unsqueeze(-1).float()
        valid_pair = (bond_adj > 0) & mask.unsqueeze(1) & mask.unsqueeze(2)

        q = self.q_lin(h).view(B, L, self.n_heads, self.head_dim)
        k = self.k_lin(h).view(B, L, self.n_heads, self.head_dim)
        v = self.v_lin(h).view(B, L, self.n_heads, self.head_dim)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.einsum("bihd,bjhd->bijh", q, k) * scale + self.edge_emb(bond_adj.long().clamp(0, 3))
        scores = scores.masked_fill(~valid_pair.unsqueeze(-1), -1e9)
        has_edge = valid_pair.any(dim=2, keepdim=True).unsqueeze(-1)
        attn = torch.where(has_edge, torch.softmax(scores, dim=2), torch.zeros_like(scores))
        attn = self.drop(attn)

        agg = torch.einsum("bijh,bjhd->bihd", attn, v).reshape(B, L, self.hidden_dim)
        return self.norm(h + self.drop(F.relu(self.out_lin(agg)))) * mask_f


class ATSEModel(nn.Module):

    def __init__(self, aaindex_dim: int = 553, d_model: int = 192) -> None:
        super().__init__()
        self.aa_proj = nn.Linear(aaindex_dim, 108)
        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.seq_conv3 = nn.Conv1d(128, d_model // 2, kernel_size=3, padding=1)
        self.seq_conv5 = nn.Conv1d(128, d_model // 2, kernel_size=5, padding=2)
        self.seq_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )

        self.mol_in = nn.Sequential(
            nn.Linear(32, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
        )
        self.mol_layers = nn.ModuleList(
            [ATSEGraphLayer(hidden_dim=d_model, n_heads=4, dropout=0.1) for _ in range(3)]
        )

        self.cross_s2m = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.cross_m2s = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
        self.norm_s = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.1)

        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        blosum62: torch.Tensor,
        aaindex_norm: torch.Tensor,
        atse_node_feats: torch.Tensor,
        atse_bond_adj: torch.Tensor,
        residue_mask: torch.Tensor,
        length: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_f = mask.unsqueeze(-1).float()
        B, L, _ = blosum62.shape

        x_evo = torch.cat([blosum62.float(), self.aa_proj(aaindex_norm.float())], dim=-1) * mask_f
        len_tensor = length if length is not None else lengths
        lengths_cpu = len_tensor.clamp_min(1).cpu() if len_tensor is not None else mask.sum(dim=1).clamp_min(1).cpu()

        packed = pack_padded_sequence(x_evo, lengths_cpu, batch_first=True, enforce_sorted=False)
        lstm_out, _ = pad_packed_sequence(self.bilstm(packed)[0], batch_first=True, total_length=L)
        lstm_out = lstm_out * mask_f

        x_evo_t = x_evo.transpose(1, 2)
        c3 = F.relu(self.seq_conv3(x_evo_t)).transpose(1, 2) * mask_f
        c5 = F.relu(self.seq_conv5(x_evo_t)).transpose(1, 2) * mask_f
        h_seq = self.seq_fuse(torch.cat([lstm_out, c3, c5], dim=-1)) * mask_f

        h_mol = self.mol_in(atse_node_feats.float()) * mask_f
        for glayer in self.mol_layers:
            h_mol = glayer(h_mol, atse_bond_adj, mask)

        s2m, _ = self.cross_s2m(h_seq, h_mol, h_mol, key_padding_mask=~mask, need_weights=False)
        m2s, _ = self.cross_m2s(h_mol, h_seq, h_seq, key_padding_mask=~mask, need_weights=False)
        h_seq_f = self.norm_s(h_seq + self.drop(s2m)) * mask_f
        h_mol_f = self.norm_m(h_mol + self.drop(m2s)) * mask_f

        pooled = torch.cat([_masked_mean_pool(h_seq_f, mask), _masked_mean_pool(h_mol_f, mask)], dim=-1)
        logits = self.classifier(pooled).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


class DeterministicGlobalMaxPool1d(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.max(x, dim=-1, keepdim=True).values


def _import_official_toxipep_model_cls():
    cached = sys.modules.get("_official_toxipep_model")
    if cached is not None and hasattr(cached, "ToxiPep_Model"):
        return cached.ToxiPep_Model

    pkg_root = Path(__file__).resolve().parent
    src_path = pkg_root / "official_toxipep" / "model.py"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing official ToxiPep module at {src_path}")

    spec = importlib.util.spec_from_file_location("_official_toxipep_model", str(src_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {src_path}")
    mod = importlib.util.module_from_spec(spec)

    had_key = "pandas" in sys.modules
    prev_val = sys.modules.get("pandas")
    injected_stub = False
    if prev_val is None:
        sys.modules.pop("pandas", None)
        if had_key:
            sys.modules["pandas"] = types.ModuleType("pandas")
            injected_stub = True
        else:
            try:
                import pandas  # noqa: F401
            except Exception:
                for k in [k for k in sys.modules if k == "pandas" or k.startswith("pandas.")]:
                    sys.modules.pop(k, None)
                sys.modules["pandas"] = types.ModuleType("pandas")
                injected_stub = True
    try:
        spec.loader.exec_module(mod)
    finally:
        if injected_stub:
            if had_key:
                sys.modules["pandas"] = prev_val
            else:
                sys.modules.pop("pandas", None)

    sys.modules["_official_toxipep_model"] = mod
    return mod.ToxiPep_Model


class ToxiPepWrapper(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        ToxiPep_Model = _import_official_toxipep_model_cls()
        self.official = ToxiPep_Model(
            23,
            256,
            512,
            2,
            4,
            50,
            structural_config=dict(
                embedding_dim=21,
                max_seq_len=50,
                filter_num=64,
                filter_sizes=[(3, 3), (5, 5), (7, 7), (9, 9)],
            ),
        )
        self.official.peptide_model.pool = DeterministicGlobalMaxPool1d()

    def forward(
        self,
        toxipep_input_ids: torch.Tensor,
        toxipep_atom_features: torch.Tensor,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        input_ids = toxipep_input_ids.long()
        atom_features = toxipep_atom_features.float()
        outputs = self.official(input_ids, atom_features, input_ids.device)
        logits = outputs[:, 1] - outputs[:, 0]
        return {"logits": logits, "probs": logits.sigmoid()}


def resolve_model_id(name: str) -> str:
    return canonical_model_id(name)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def fit_predict_classical(
    model_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    eval_splits: Dict[str, np.ndarray],
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    bundle = fit_classical_estimator(model_id, X_train, y_train, seed=seed)
    preds = {k: predict_classical_estimator(bundle, X_ev) for k, X_ev in eval_splits.items()}
    return bundle, preds


def load_classical_bundle(source: bytes | str | Path | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(source, dict):
        if "classical_bundle_bytes" in source:
            return deserialize_classical_bundle(bytes(source["classical_bundle_bytes"]))
        if "clf" in source and "model_id" in source:
            return source
        raise KeyError("Dict does not contain 'classical_bundle_bytes' or ('clf', 'model_id')")
    if isinstance(source, (bytes, bytearray)):
        return deserialize_classical_bundle(bytes(source))
    path = Path(source)
    if path.suffix in {".pt", ".pth"}:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        return load_classical_bundle(ckpt)
    return deserialize_classical_bundle(path.read_bytes())


class DistanceGINBlock(nn.Module):
    def __init__(self, hidden: int = 160) -> None:
        super().__init__()
        self.edge_gate = nn.Linear(16, hidden)
        self.eps = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)

    def forward(self, h: torch.Tensor, rbf: torch.Tensor, edges: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        gates = self.edge_gate(rbf).sigmoid() * edges.unsqueeze(-1)
        neighbors = (gates * h.unsqueeze(1)).sum(dim=2)
        update = self.mlp((1.0 + self.eps) * h + neighbors)
        return self.norm(h + self.dropout(update)) * mask.unsqueeze(-1)


class ResidueDistanceGIN(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(1280, 160), nn.LayerNorm(160))
        self.blocks = nn.ModuleList([DistanceGINBlock(hidden=160) for _ in range(3)])
        self.classifier = nn.Sequential(
            nn.Linear(160, 141),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(141, 1),
        )

    def forward(
        self,
        esm_emb: torch.Tensor,
        residue_mask: torch.Tensor,
        ca_rbf: Optional[torch.Tensor] = None,
        edge_rbf: Optional[torch.Tensor] = None,
        ca_edge_mask: Optional[torch.Tensor] = None,
        ca_coords: Optional[torch.Tensor] = None,
        recompute_geom: bool = False,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        if not mask.any(dim=-1).all():
            raise ValueError("Empty peptide encountered in ResidueDistanceGIN")
        rbf_in = ca_rbf if ca_rbf is not None else edge_rbf
        if (recompute_geom and ca_coords is not None) or rbf_in is None or ca_edge_mask is None:
            if ca_coords is None:
                raise ValueError("ResidueDistanceGIN requires either (ca_rbf, ca_edge_mask) or ca_coords")
            geom = compute_batch_3d_geometry_torch(ca_coords=ca_coords.float(), residue_mask=mask)
            rbf_in = geom["ca_rbf"]
            ca_edge_mask = geom["ca_edge_mask"]

        h = self.proj(torch.where(mask.unsqueeze(-1), esm_emb.float(), 0.0).detach())
        h = h * mask.unsqueeze(-1)
        edges = ca_edge_mask.bool() & mask.unsqueeze(1) & mask.unsqueeze(2)
        for block in self.blocks:
            h = block(h, rbf_in.float(), edges, mask)
        pooled = h.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        logits = self.classifier(pooled).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


class ValidNodeBatchNorm1d(nn.Module):

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        valid = x[mask]
        if valid.shape[0] > 1 or not self.training:
            out[mask] = self.bn(valid)
        else:
            out[mask] = valid
        return out


class PurePyTorchToxGINLayer(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.lin1 = nn.Linear(dim, dim, bias=False)
        self.bn1 = ValidNodeBatchNorm1d(dim)
        self.act1 = nn.LeakyReLU()
        self.lin2 = nn.Linear(dim, dim, bias=False)
        self.bn_out = ValidNodeBatchNorm1d(dim)
        self.act_out = nn.LeakyReLU()

    def forward(self, h: torch.Tensor, adj_f: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).float()
        agg = (h + torch.bmm(adj_f, h)) * mask_f
        z = self.lin1(agg)
        z = self.act1(self.bn1(z, mask))
        z = self.lin2(z)
        out = self.act_out(self.bn_out(z, mask)) * mask_f
        return out


class ToxGINModel(nn.Module):

    def __init__(self, aaindex_dim: int = 553, hidden_dim: int = 256, dropout: float = 0.5) -> None:
        super().__init__()
        in_dim = 1280 + aaindex_dim
        self.comp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(),
        )
        self.layers = nn.ModuleList([PurePyTorchToxGINLayer(dim=hidden_dim) for _ in range(4)])
        jk_dim = hidden_dim * 5
        self.readout_norm = nn.LayerNorm(jk_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(jk_dim, jk_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(jk_dim, 512),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        esm_emb: torch.Tensor,
        aaindex_norm: torch.Tensor,
        residue_mask: torch.Tensor,
        toxgin_adj: Optional[torch.Tensor] = None,
        res_centroids: Optional[torch.Tensor] = None,
        ca_coords: Optional[torch.Tensor] = None,
        recompute_geom: bool = False,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_f = mask.unsqueeze(-1).float()
        if (recompute_geom and res_centroids is not None and ca_coords is not None) or toxgin_adj is None:
            if res_centroids is None:
                raise ValueError("ToxGINModel requires either toxgin_adj or res_centroids")
            ca_ref = ca_coords.float() if ca_coords is not None else res_centroids.float()
            geom = compute_batch_3d_geometry_torch(
                ca_coords=ca_ref,
                residue_mask=mask,
                res_centroids=res_centroids.float(),
            )
            toxgin_adj = geom["toxgin_adj"]

        valid_adj = ((toxgin_adj > 0.5) & mask.unsqueeze(1) & mask.unsqueeze(2)).float()
        x_in = torch.cat(
            [torch.where(mask.unsqueeze(-1), esm_emb.float(), 0.0).detach(), aaindex_norm.float()],
            dim=-1,
        ) * mask_f

        h = self.comp(x_in) * mask_f
        hs = [h]
        for layer in self.layers:
            h = layer(h, valid_adj, mask)
            hs.append(h)

        h_jk = torch.cat(hs, dim=-1) * mask_f
        hg = self.readout_norm(h_jk.sum(dim=1))
        logits = self.classifier(hg).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


def _peptitox_rbf(d: torch.Tensor, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16) -> torch.Tensor:
    d_mu = torch.linspace(d_min, d_max, d_count, device=d.device, dtype=d.dtype).view(1, -1)
    d_sigma = (d_max - d_min) / float(d_count)
    return torch.exp(-((d.unsqueeze(-1) - d_mu) / d_sigma) ** 2)


def _peptitox_positional_embeddings(edge_index: torch.Tensor, num_embeddings: int = 16, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    d = (edge_index[0] - edge_index[1]).to(dtype=dtype)
    freq = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=dtype, device=edge_index.device)
        * -(math.log(10000.0) / float(num_embeddings))
    )
    angles = d.unsqueeze(-1) * freq
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def _peptitox_get_angle_single(x_pep: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    L = int(x_pep.shape[0])
    if L < 2:
        return x_pep.new_zeros((L, 12))
    bb = x_pep[:, :3].reshape(3 * L, 3)
    dX = bb[1:] - bb[:-1]
    U = F.normalize(dX, dim=-1, eps=eps)
    u_2 = U[:-2]
    u_1 = U[1:-1]
    u_0 = U[2:]

    n_2 = F.normalize(torch.cross(u_2, u_1, dim=-1), dim=-1, eps=eps)
    n_1 = F.normalize(torch.cross(u_1, u_0, dim=-1), dim=-1, eps=eps)

    cosD = torch.sum(n_2 * n_1, dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    D = torch.sign(torch.sum(u_2 * n_1, dim=-1)) * torch.acos(cosD)
    D = F.pad(D, (1, 2)).reshape(L, 3)
    dihedral = torch.cat([torch.cos(D), torch.sin(D)], dim=1)

    cosA = torch.sum(u_2 * u_1, dim=-1).clamp(-1.0 + eps, 1.0 - eps)
    A = torch.acos(cosA)
    A = F.pad(A, (1, 2)).reshape(L, 3)
    bond_angles = torch.cat((torch.cos(A), torch.sin(A)), dim=1)
    return torch.cat((dihedral, bond_angles), dim=1)


def _peptitox_quaternions(R: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Rxx, Ryy, Rzz = diag.unbind(-1)
    magnitudes = 0.5 * torch.sqrt(
        F.relu(
            1.0
            + torch.stack(
                [
                    Rxx - Ryy - Rzz,
                    -Rxx + Ryy - Rzz,
                    -Rxx - Ryy + Rzz,
                ],
                dim=-1,
            )
        )
    )
    signs = torch.sign(
        torch.stack(
            [
                R[:, 2, 1] - R[:, 1, 2],
                R[:, 0, 2] - R[:, 2, 0],
                R[:, 1, 0] - R[:, 0, 1],
            ],
            dim=-1,
        )
    )
    xyz = signs * magnitudes
    w = 0.5 * torch.sqrt(F.relu(1.0 + diag.sum(-1, keepdim=True)))
    Q = torch.cat((xyz, w), dim=-1)
    return F.normalize(Q, dim=-1, eps=eps)


@torch.no_grad()
def _peptitox_get_geo_feat(
    X_flat: torch.Tensor,
    edge_index: torch.Tensor,
    seg_lengths: List[int],
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_dtype = X_flat.dtype
    X = X_flat.to(dtype=torch.float64)
    src, dst = edge_index[0], edge_index[1]

    pos_embeddings = _peptitox_positional_embeddings(edge_index, num_embeddings=16, dtype=torch.float64)

    angle_chunks: List[torch.Tensor] = []
    offset = 0
    for L_b in seg_lengths:
        angle_chunks.append(_peptitox_get_angle_single(X[offset : offset + L_b], eps=eps))
        offset += L_b
    node_angles = torch.cat(angle_chunks, dim=0)

    atoms = {
        "N": X[:, 0],
        "Ca": X[:, 1],
        "C": X[:, 2],
        "O": X[:, 3],
        "R": X[:, 4],
    }
    node_pairs = (
        ("Ca", "N"),
        ("Ca", "C"),
        ("Ca", "O"),
        ("N", "C"),
        ("N", "O"),
        ("O", "C"),
        ("R", "N"),
        ("R", "Ca"),
        ("R", "C"),
        ("R", "O"),
    )
    node_dist = torch.cat(
        [_peptitox_rbf((atoms[a1] - atoms[a2]).norm(dim=-1)) for a1, a2 in node_pairs],
        dim=-1,
    )

    atom_order = ("N", "Ca", "C", "O", "R")
    edge_dist = torch.cat(
        [
            _peptitox_rbf((atoms[a1][src] - atoms[a2][dst]).norm(dim=-1))
            for a1 in atom_order
            for a2 in atom_order
        ],
        dim=-1,
    )

    X_N, X_Ca, X_C = atoms["N"], atoms["Ca"], atoms["C"]
    u = F.normalize(X_Ca - X_N, dim=-1, eps=eps)
    v = F.normalize(X_C - X_Ca, dim=-1, eps=eps)
    b = F.normalize(u - v, dim=-1, eps=eps)
    n = F.normalize(torch.cross(u, v, dim=-1), dim=-1, eps=eps)
    local_frame = torch.stack([b, n, torch.cross(b, n, dim=-1)], dim=-1)

    t_node = F.normalize(X[:, [0, 2, 3, 4]] - X_Ca.unsqueeze(1), dim=-1, eps=eps)
    node_direction = torch.matmul(t_node, local_frame).reshape(X.shape[0], -1)

    t_ji = F.normalize(X[src] - X_Ca[dst].unsqueeze(1), dim=-1, eps=eps)
    edge_dir_ji = torch.matmul(t_ji, local_frame[dst]).reshape(src.shape[0], -1)
    t_ij = F.normalize(X[dst] - X_Ca[src].unsqueeze(1), dim=-1, eps=eps)
    edge_dir_ij = torch.matmul(t_ij, local_frame[src]).reshape(src.shape[0], -1)
    edge_direction = torch.cat([edge_dir_ji, edge_dir_ij], dim=-1)

    r_mat = torch.matmul(local_frame[dst].transpose(-1, -2), local_frame[src])
    edge_orientation = _peptitox_quaternions(r_mat, eps=eps)

    geo_node_feat = torch.cat([node_angles, node_dist, node_direction], dim=-1).to(dtype=orig_dtype)
    geo_edge_feat = torch.cat([pos_embeddings, edge_orientation, edge_dist, edge_direction], dim=-1).to(dtype=orig_dtype)
    return geo_node_feat, geo_edge_feat


class _PeptiToxTransformerConv(nn.Module):

    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 32,
        heads: int = 4,
        edge_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = float(dropout)
        self.scale = math.sqrt(float(out_channels))

        self.lin_key = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_query = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_value = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        H, C = self.heads, self.out_channels
        src, dst = edge_index[0], edge_index[1]
        E = int(src.shape[0])

        query = self.lin_query(x).view(M, H, C)
        key = self.lin_key(x).view(M, H, C)
        value = self.lin_value(x).view(M, H, C)
        edge_e = self.lin_edge(edge_attr).view(E, H, C)

        q_i = query[dst]
        k_j = key[src] + edge_e
        scores = (q_i * k_j).sum(dim=-1) / self.scale

        max_per_dst = scores.new_zeros((M, H))
        max_per_dst.scatter_reduce_(
            0,
            dst.unsqueeze(-1).expand(E, H),
            scores.detach(),
            reduce="amax",
            include_self=False,
        )
        exp_s = torch.exp(scores - max_per_dst[dst])
        denom = scores.new_zeros((M, H))
        denom.index_add_(0, dst, exp_s)
        alpha = exp_s / denom[dst].clamp_min(1e-12)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        msg = (value[src] + edge_e) * alpha.unsqueeze(-1)
        out = x.new_zeros((M, H, C))
        out.index_add_(0, dst, msg)
        return out.reshape(M, H * C)


class _PeptiToxEdgeMLP(nn.Module):
    def __init__(self, num_hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(num_hidden)
        self.W11 = nn.Linear(3 * num_hidden, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V: torch.Tensor, edge_index: torch.Tensor, h_E: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        h_EV = torch.cat([h_V[src], h_E, h_V[dst]], dim=-1)
        h_msg = self.W12(self.act(self.W11(h_EV)))
        out = h_E + self.dropout(h_msg)
        return self.norm(out) if out.shape[0] > 1 else out


class _PeptiToxContext(nn.Module):
    def __init__(self, num_hidden: int = 128) -> None:
        super().__init__()
        self.V_MLP_g = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.ReLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.Sigmoid(),
        )

    def forward(self, h_V: torch.Tensor, batch_id: torch.Tensor, num_graphs: int) -> torch.Tensor:
        sums = h_V.new_zeros((num_graphs, h_V.shape[-1]))
        sums.index_add_(0, batch_id, h_V)
        cnts = h_V.new_zeros((num_graphs, 1))
        cnts.index_add_(0, batch_id, h_V.new_ones((h_V.shape[0], 1)))
        c_V = sums / cnts.clamp_min(1.0)
        return h_V * self.V_MLP_g(c_V[batch_id])


class _PeptiToxGNNLayer(nn.Module):
    def __init__(self, num_hidden: int = 128, dropout: float = 0.2, num_heads: int = 4) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden) for _ in range(2)])
        self.attention = _PeptiToxTransformerConv(
            in_channels=num_hidden,
            out_channels=num_hidden // num_heads,
            heads=num_heads,
            edge_dim=num_hidden,
            dropout=dropout,
        )
        self.PositionWiseFeedForward = nn.Sequential(
            nn.Linear(num_hidden, num_hidden * 4),
            nn.ReLU(),
            nn.Linear(num_hidden * 4, num_hidden),
        )
        self.edge_update = _PeptiToxEdgeMLP(num_hidden=num_hidden, dropout=dropout)
        self.context = _PeptiToxContext(num_hidden=num_hidden)

    def forward(
        self,
        h_V: torch.Tensor,
        edge_index: torch.Tensor,
        h_E: torch.Tensor,
        batch_id: torch.Tensor,
        num_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dh = self.attention(h_V, edge_index, h_E)
        h_V = self.norm[0](h_V + self.dropout(dh))
        dh = self.PositionWiseFeedForward(h_V)
        h_V = self.norm[1](h_V + self.dropout(dh))
        h_E = self.edge_update(h_V, edge_index, h_E)
        h_V = self.context(h_V, batch_id, num_graphs)
        return h_V, h_E


class _PeptiToxGraphEncoder(nn.Module):
    def __init__(
        self,
        node_in_dim: int = 1464,
        edge_in_dim: int = 450,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_embedding = nn.Linear(node_in_dim, hidden_dim, bias=True)
        self.edge_embedding = nn.Linear(edge_in_dim, hidden_dim, bias=True)
        self.norm_nodes = nn.BatchNorm1d(hidden_dim)
        self.norm_edges = nn.BatchNorm1d(hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.layers = nn.ModuleList(
            [_PeptiToxGNNLayer(num_hidden=hidden_dim, dropout=drop_rate, num_heads=num_heads) for _ in range(num_layers)]
        )

    def forward(
        self,
        h_V: torch.Tensor,
        edge_index: torch.Tensor,
        h_E: torch.Tensor,
        batch_id: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        hv_emb = self.node_embedding(h_V)
        hv_norm = self.norm_nodes(hv_emb) if hv_emb.shape[0] > 1 else hv_emb
        h_V = self.W_v(hv_norm)

        he_emb = self.edge_embedding(h_E)
        he_norm = self.norm_edges(he_emb) if he_emb.shape[0] > 1 else he_emb
        h_E = self.W_e(he_norm)

        for layer in self.layers:
            h_V, h_E = layer(h_V, edge_index, h_E, batch_id, num_graphs)
        return h_V


class PeptiToxModel(nn.Module):

    def __init__(
        self,
        node_input_dim: int = 1464,
        edge_input_dim: int = 450,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        augment_eps: float = 0.1,
        dropout: float = 0.2,
        radius: float = 15.0,
    ) -> None:
        super().__init__()
        self.augment_eps = float(augment_eps)
        self.radius = float(radius)
        self.Graph_encoder = _PeptiToxGraphEncoder(
            node_in_dim=node_input_dim,
            edge_in_dim=edge_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            drop_rate=dropout,
        )
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    @staticmethod
    def _build_radius_graph(X_ca_flat: torch.Tensor, seg_lengths: List[int], radius: float) -> torch.Tensor:
        src_parts: List[torch.Tensor] = []
        dst_parts: List[torch.Tensor] = []
        offset = 0
        ca64 = X_ca_flat.to(dtype=torch.float64)
        for L_b in seg_lengths:
            ca_b = ca64[offset : offset + L_b]
            dist = torch.cdist(ca_b, ca_b, p=2.0)
            s_loc, d_loc = torch.nonzero(dist <= radius, as_tuple=True)
            src_parts.append(s_loc + offset)
            dst_parts.append(d_loc + offset)
            offset += L_b
        return torch.stack([torch.cat(src_parts, dim=0), torch.cat(dst_parts, dim=0)], dim=0)

    def forward(
        self,
        esm_emb: torch.Tensor,
        n_coords: torch.Tensor,
        ca_coords: torch.Tensor,
        c_coords: torch.Tensor,
        cb_coords: torch.Tensor,
        residue_mask: torch.Tensor,
        o_coords: Optional[torch.Tensor] = None,
        recompute_geom: bool = False,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        del recompute_geom
        mask = residue_mask.bool()
        B = int(mask.shape[0])
        device = esm_emb.device
        o_xyz = o_coords.float() if o_coords is not None else c_coords.float()
        X_5atom = torch.stack(
            [n_coords.float(), ca_coords.float(), c_coords.float(), o_xyz, cb_coords.float()],
            dim=-2,
        )

        seg_lengths = [int(mask[b].sum().item()) for b in range(B)]
        X_chunks: List[torch.Tensor] = []
        esm_chunks: List[torch.Tensor] = []
        batch_id_chunks: List[torch.Tensor] = []
        esm_det = esm_emb.float().detach()
        for b, L_b in enumerate(seg_lengths):
            m_b = mask[b]
            X_chunks.append(X_5atom[b, m_b])
            esm_chunks.append(esm_det[b, m_b])
            batch_id_chunks.append(torch.full((L_b,), b, dtype=torch.long, device=device))

        X_flat = torch.cat(X_chunks, dim=0)
        h_V = torch.cat(esm_chunks, dim=0)
        batch_id = torch.cat(batch_id_chunks, dim=0)

        edge_index = self._build_radius_graph(X_flat[:, 1], seg_lengths, radius=self.radius)

        if self.training and self.augment_eps > 0.0:
            X_flat = X_flat + self.augment_eps * torch.randn_like(X_flat)
            h_V = h_V + self.augment_eps * torch.randn_like(h_V)

        h_V_geo, h_E = _peptitox_get_geo_feat(X_flat, edge_index, seg_lengths)
        h_V = torch.cat([h_V, h_V_geo], dim=-1)

        h_V = self.Graph_encoder(h_V, edge_index, h_E, batch_id, num_graphs=B)

        graph_sum = h_V.new_zeros((B, h_V.shape[-1]))
        graph_sum.index_add_(0, batch_id, h_V)
        graph_cnt = h_V.new_zeros((B, 1))
        graph_cnt.index_add_(0, batch_id, h_V.new_ones((h_V.shape[0], 1)))
        graph_emb = graph_sum / graph_cnt.clamp_min(1.0)

        logits = self.classifier(graph_emb).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


class GVP(nn.Module):
    """Authentic SE(3)-equivariant Geometric Vector Perceptron (Jing et al., ICLR 2021)."""

    def __init__(
        self,
        in_dims: Tuple[int, int],
        out_dims: Tuple[int, int],
        scalar_act=F.silu,
        vector_gate: bool = True,
    ) -> None:
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.scalar_act = scalar_act
        self.vector_gate = vector_gate

        if self.vi > 0:
            self.vh = max(self.vi, self.vo, 4)
            self.wh = nn.Linear(self.vi, self.vh, bias=False)
            self.ws = nn.Linear(self.si + self.vh, self.so)
            if self.vo > 0:
                self.wu = nn.Linear(self.vh, self.vo, bias=False)
                if self.vector_gate:
                    self.wg = nn.Linear(self.so, self.vo)
        else:
            self.ws = nn.Linear(self.si, self.so)
            if self.vo > 0:
                raise ValueError("Cannot generate nonzero output vectors from zero input vectors equivariantly")

    def forward(self, s: torch.Tensor, v: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.vi > 0:
            assert v is not None
            vh = self.wh(v.transpose(-1, -2)).transpose(-1, -2)
            v_norms = torch.sqrt(torch.sum(vh * vh, dim=-1) + 1e-8)
            s_out = self.ws(torch.cat([s, v_norms], dim=-1))
        else:
            s_out = self.ws(s)

        if self.scalar_act is not None:
            s_out = self.scalar_act(s_out)

        if self.vo > 0:
            vu = self.wu(vh.transpose(-1, -2)).transpose(-1, -2)
            if self.vector_gate:
                gate = torch.sigmoid(self.wg(s_out)).unsqueeze(-1)
                v_out = gate * vu
            else:
                v_out = vu
            return s_out, v_out
        return s_out, None


class GVPLayerNorm(nn.Module):
    def __init__(self, s_dim: int, v_dim: int) -> None:
        super().__init__()
        self.s_norm = nn.LayerNorm(s_dim)
        self.v_scale = nn.Parameter(torch.ones(v_dim))

    def forward(self, s: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s_out = self.s_norm(s)
        rms = torch.sqrt(torch.mean(torch.sum(v * v, dim=-1), dim=-1, keepdim=True) + 1e-8).unsqueeze(-1)
        v_out = (v / rms) * self.v_scale.view(*([1] * (v.ndim - 2)), -1, 1)
        return s_out, v_out


class GVPConvLayer(nn.Module):
    def __init__(
        self,
        s_dim: int = 160,
        v_dim: int = 8,
        edge_s_dim: int = 16,
        edge_v_dim: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        msg_in = (2 * s_dim + edge_s_dim, 2 * v_dim + edge_v_dim)
        self.msg_gvp1 = GVP(msg_in, (s_dim, v_dim), scalar_act=F.silu)
        self.msg_gvp2 = GVP((s_dim, v_dim), (s_dim, v_dim), scalar_act=None)

        self.norm1 = GVPLayerNorm(s_dim, v_dim)
        self.ff_gvp1 = GVP((s_dim, v_dim), (s_dim * 2, v_dim * 2), scalar_act=F.silu)
        self.ff_gvp2 = GVP((s_dim * 2, v_dim * 2), (s_dim, v_dim), scalar_act=None)
        self.norm2 = GVPLayerNorm(s_dim, v_dim)
        self.s_drop = nn.Dropout(dropout)

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        edge_s: torch.Tensor,
        edge_v: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = s.shape
        mask_s = mask.unsqueeze(-1).float()
        mask_v = mask_s.unsqueeze(-1)

        si = s[:, :, None, :].expand(B, L, L, -1)
        sj = s[:, None, :, :].expand(B, L, L, -1)
        vi = v[:, :, None, :, :].expand(B, L, L, -1, 3)
        vj = v[:, None, :, :, :].expand(B, L, L, -1, 3)

        m_s = torch.cat([si, sj, edge_s], dim=-1)
        m_v = torch.cat([vi, vj, edge_v], dim=-2)
        m_s, m_v = self.msg_gvp1(m_s, m_v)
        m_s, m_v = self.msg_gvp2(m_s, m_v)
        assert m_v is not None

        edge_f = edges.unsqueeze(-1).float()
        deg = edge_f.sum(dim=2).clamp_min(1.0)
        agg_s = (m_s * edge_f).sum(dim=2) / deg
        agg_v = (m_v * edge_f.unsqueeze(-1)).sum(dim=2) / deg.unsqueeze(-1)

        s, v = self.norm1(s + self.s_drop(agg_s), v + agg_v)
        s, v = s * mask_s, v * mask_v

        ds, dv = self.ff_gvp1(s, v)
        ds, dv = self.ff_gvp2(ds, dv)
        assert dv is not None
        s, v = self.norm2(s + self.s_drop(ds), v + dv)
        return s * mask_s, v * mask_v


class GVPPLMModel(nn.Module):

    def __init__(self, s_dim: int = 160, v_dim: int = 8) -> None:
        super().__init__()
        self.s_in = nn.Sequential(
            nn.Linear(1287, s_dim),
            nn.LayerNorm(s_dim),
        )
        self.v_in = nn.Linear(4, v_dim, bias=False)
        self.layers = nn.ModuleList(
            [GVPConvLayer(s_dim=s_dim, v_dim=v_dim, edge_s_dim=16, edge_v_dim=1, dropout=0.1) for _ in range(3)]
        )
        self.classifier = nn.Sequential(
            nn.Linear(s_dim, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        esm_emb: torch.Tensor,
        ca_coords: torch.Tensor,
        dihedrals_sincos: torch.Tensor,
        plddt: torch.Tensor,
        residue_mask: torch.Tensor,
        gvp_node_vecs: Optional[torch.Tensor] = None,
        ca_rbf: Optional[torch.Tensor] = None,
        edge_rbf: Optional[torch.Tensor] = None,
        ca_edge_mask: Optional[torch.Tensor] = None,
        n_coords: Optional[torch.Tensor] = None,
        c_coords: Optional[torch.Tensor] = None,
        cb_coords: Optional[torch.Tensor] = None,
        recompute_geom: bool = False,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_s = mask.unsqueeze(-1).float()
        mask_v = mask_s.unsqueeze(-1)

        rbf_in = ca_rbf if ca_rbf is not None else edge_rbf
        if (
            (recompute_geom and n_coords is not None and c_coords is not None and cb_coords is not None)
            or gvp_node_vecs is None
            or rbf_in is None
            or ca_edge_mask is None
        ):
            if n_coords is None or c_coords is None or cb_coords is None:
                raise ValueError("GVPPLMModel requires either precomputed gvp_node_vecs/ca_rbf or (n,ca,c,cb)_coords")
            geom = compute_batch_3d_geometry_torch(
                ca_coords=ca_coords.float(),
                residue_mask=mask,
                n_coords=n_coords.float(),
                c_coords=c_coords.float(),
                cb_coords=cb_coords.float(),
            )
            rbf_in = geom["ca_rbf"]
            ca_edge_mask = geom["ca_edge_mask"]
            gvp_node_vecs = geom["gvp_node_vecs"]

        edges = ca_edge_mask.bool() & mask.unsqueeze(1) & mask.unsqueeze(2)
        s_raw = torch.cat(
            [
                torch.where(mask.unsqueeze(-1), esm_emb.float(), 0.0).detach(),
                dihedrals_sincos.float(),
                (plddt.float() / 100.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        s = self.s_in(s_raw) * mask_s
        v = self.v_in(gvp_node_vecs.float().transpose(-1, -2)).transpose(-1, -2) * mask_v

        rel = ca_coords.float()[:, None, :, :] - ca_coords.float()[:, :, None, :]
        rel_norm = torch.sqrt(torch.sum(rel * rel, dim=-1, keepdim=True) + 1e-8)
        edge_v = torch.where(edges.unsqueeze(-1), rel / rel_norm, torch.zeros_like(rel)).unsqueeze(-2)

        for layer in self.layers:
            s, v = layer(s, v, rbf_in.float(), edge_v, edges, mask)

        pooled = _masked_mean_pool(s, mask)
        logits = self.classifier(pooled).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


class EGNNLayer(nn.Module):
    """E(3)-equivariant coordinate & scalar update block (Satorras et al., ICML 2021)."""

    def __init__(self, hidden: int = 160, dropout: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("rbf_centers", torch.linspace(0.0, 20.0, 16, dtype=torch.float32), persistent=False)
        self.rbf_width = 20.0 / 15.0

        edge_in_dim = hidden * 2 + 1 + 16
        self.mlp_e = nn.Sequential(
            nn.Linear(edge_in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.lin_x = nn.Linear(hidden, 1, bias=False)
        nn.init.uniform_(self.lin_x.weight, -0.01, 0.01)

        self.mlp_h = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edges: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = h.shape
        mask_f = mask.unsqueeze(-1).float()
        edge_f = edges.unsqueeze(-1).float()

        rel_x = x[:, :, None, :] - x[:, None, :, :]
        dist_sq = torch.sum(rel_x * rel_x, dim=-1, keepdim=True)
        dist = torch.sqrt(dist_sq + 1e-8)
        rbf = torch.exp(-((dist - self.rbf_centers) / self.rbf_width) ** 2)

        hi = h[:, :, None, :].expand(B, L, L, -1)
        hj = h[:, None, :, :].expand(B, L, L, -1)
        m_ij = self.mlp_e(torch.cat([hi, hj, torch.log1p(dist_sq), rbf], dim=-1)) * edge_f

        coord_weight = torch.tanh(self.lin_x(m_ij)) * edge_f
        coord_trans = (rel_x / (dist + 1.0)) * coord_weight
        deg = edge_f.sum(dim=2).clamp_min(1.0)
        x_next = (x + coord_trans.sum(dim=2) / deg) * mask_f

        agg_m = m_ij.sum(dim=2)
        h_next = self.norm(h + self.drop(self.mlp_h(torch.cat([h, agg_m], dim=-1)))) * mask_f
        return h_next, x_next


class EGNNPLMModel(nn.Module):

    def __init__(self, hidden: int = 160) -> None:
        super().__init__()
        self.node_in = nn.Sequential(
            nn.Linear(1281, hidden),
            nn.LayerNorm(hidden),
        )
        self.layers = nn.ModuleList([EGNNLayer(hidden=hidden, dropout=0.1) for _ in range(3)])
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        esm_emb: torch.Tensor,
        ca_coords: torch.Tensor,
        plddt: torch.Tensor,
        residue_mask: torch.Tensor,
        ca_edge_mask: Optional[torch.Tensor] = None,
        recompute_geom: bool = False,
        **_unused: Any,
    ) -> Dict[str, torch.Tensor]:
        mask = residue_mask.bool()
        mask_f = mask.unsqueeze(-1).float()
        if recompute_geom or ca_edge_mask is None:
            geom = compute_batch_3d_geometry_torch(ca_coords=ca_coords.float(), residue_mask=mask)
            ca_edge_mask = geom["ca_edge_mask"]
        edges = ca_edge_mask.bool() & mask.unsqueeze(1) & mask.unsqueeze(2)

        h_raw = torch.cat(
            [
                torch.where(mask.unsqueeze(-1), esm_emb.float(), 0.0).detach(),
                (plddt.float() / 100.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        h = self.node_in(h_raw) * mask_f
        x = ca_coords.float().clone() * mask_f

        for layer in self.layers:
            h, x = layer(h, x, edges, mask)

        pooled = _masked_mean_pool(h, mask)
        logits = self.classifier(pooled).squeeze(-1)
        return {"logits": logits, "probs": logits.sigmoid()}


Residue_GIN = ResidueDistanceGIN
ToxGIN = ToxGINModel
PeptiTox = PeptiToxModel
GVP_PLM = GVPPLMModel
EGNN_PLM = EGNNPLMModel


def build_model(model_id: str, aaindex_dim: int = 553) -> nn.Module:
    """Instantiates any of the 17 neural models by canonical ID or alias and verifies parameter count."""
    mid = canonical_model_id(model_id)
    spec = MODEL_SPECS[mid]
    if not spec["is_neural"]:
        raise ValueError(f"Model '{mid}' is a classical ML estimator; use `fit_classical_estimator` instead.")

    if mid == "PeptiPhys3D":
        model: nn.Module = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("PeptiPhys3D", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "wo_3D_Branch":
        model = FrozenESMHead(
            esm_dim=1280,
            residue_dim=160,
            hidden_dim=256,
            esm_dropout=0.15,
            dropout=0.25,
            use_multiscale_pool=True,
        )
    elif mid == "wo_SubResidue_Slots":
        model = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("wo_SubResidue_Slots", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "wo_Biophys_Potentials":
        model = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("wo_Biophys_Potentials", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "wo_PhysChem_Priors":
        model = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("wo_PhysChem_Priors", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "wo_3D_Coordinates":
        model = GeometryNeutralPeptiPhys3D(aaindex_dim=aaindex_dim)
    elif mid == "wo_MultiScale_Readout":
        model = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("wo_MultiScale_Readout", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "wo_Debiased_Loss":
        model = PeptiPhys3D(
            cfg=get_peptiphys3d_variant_config("wo_Debiased_Loss", aaindex_dim=aaindex_dim),
            classifier_hidden_dim=256,
        )
    elif mid == "ToxIBTL":
        model = ToxIBTLModel(ib_dim=128)
    elif mid == "CAPTP":
        model = CAPTPModel(aaindex_dim=aaindex_dim, d_model=192)
    elif mid == "ATSE":
        model = ATSEModel(aaindex_dim=aaindex_dim, d_model=192)
    elif mid == "ToxiPep":
        model = ToxiPepWrapper()
    elif mid == "Residue_GIN":
        model = ResidueDistanceGIN()
    elif mid == "ToxGIN":
        model = ToxGINModel(aaindex_dim=aaindex_dim, hidden_dim=256, dropout=0.5)
    elif mid == "PeptiTox":
        model = PeptiToxModel(
            node_input_dim=1464,
            edge_input_dim=450,
            hidden_dim=128,
            num_layers=4,
            num_heads=4,
            augment_eps=0.1,
            dropout=0.2,
            radius=15.0,
        )
    elif mid == "GVP_PLM":
        model = GVPPLMModel(s_dim=160, v_dim=8)
    elif mid == "EGNN_PLM":
        model = EGNNPLMModel(hidden=160)
    else:
        raise ValueError(f"Unhandled neural model_id: {mid}")

    expected_params = int(spec["expected_trainable_parameters"])
    actual_params = count_trainable_parameters(model)
    if expected_params > 0 and actual_params != expected_params:
        raise AssertionError(
            f"Trainable parameter mismatch for {mid}: expected {expected_params:,}, got {actual_params:,}"
        )
    return model


def run_model_self_check() -> Dict[str, Any]:
    import json

    torch.manual_seed(42)
    np.random.seed(42)

    plan_candidates = [
        Path(__file__).resolve().parent / "experiment_plan.json",
        Path(__file__).resolve().parent.parent / "experiment_plan.json",
    ]
    plan_params: Dict[str, int] = {}
    for p in plan_candidates:
        if p.is_file():
            plan_obj = json.loads(p.read_text(encoding="utf-8"))
            for m_entry in plan_obj.get("models", []):
                tp = m_entry.get("trainable_parameters")
                if isinstance(tp, int):
                    plan_params[str(m_entry["model_id"])] = tp
            break

    B, L = 4, 18
    lengths = torch.tensor([18, 15, 13, 16], dtype=torch.long)
    pos = torch.arange(L).unsqueeze(0)
    residue_mask = pos < lengths.unsqueeze(1)
    group_valid_mask = residue_mask.unsqueeze(-1).expand(B, L, 3).clone()
    group_valid_mask[:, 0, 1] = False
    group_orient_valid = (torch.rand(B, L, 3, 2) > 0.25) & group_valid_mask.unsqueeze(-1)
    ca_coords = torch.randn(B, L, 3) * 4.0
    n_coords = ca_coords + 0.3 * torch.randn(B, L, 3)
    c_coords = ca_coords + 0.3 * torch.randn(B, L, 3)
    o_coords = c_coords + 0.25 * torch.randn(B, L, 3)
    cb_coords = ca_coords + 0.5 * torch.randn(B, L, 3)
    cb_coords[:, 0] = ca_coords[:, 0]
    res_centroids = ca_coords + 0.4 * torch.randn(B, L, 3)
    geom = compute_batch_3d_geometry_torch(
        ca_coords=ca_coords,
        residue_mask=residue_mask,
        n_coords=n_coords,
        c_coords=c_coords,
        cb_coords=cb_coords,
        res_centroids=res_centroids,
    )

    raw_group_orient = F.normalize(torch.randn(B, L, 3, 2, 3), dim=-1)
    raw_group_orient = torch.where(group_orient_valid.unsqueeze(-1), raw_group_orient, torch.zeros_like(raw_group_orient))
    synth_batch: Dict[str, Any] = {
        "length": lengths,
        "residue_mask": residue_mask,
        "seq_tokens": torch.randint(1, 21, (B, L)) * residue_mask.long(),
        "blosum62": torch.randn(B, L, 20),
        "aaindex_norm": torch.rand(B, L, 553),
        "aac_dpc": torch.rand(B, 420),
        "aaindex_summary": torch.randn(B, 40),
        "atse_node_feats": torch.randn(B, L, 32),
        "atse_bond_adj": (torch.rand(B, L, L) > 0.7).float(),
        "fegs": torch.randn(B, 578),
        "toxipep_input_ids": torch.randint(0, 22, (B, 51)),
        "toxipep_atom_features": torch.randn(B, 50, 15, 21),
        "group_coords": torch.randn(B, L, 3, 3) * 4.0,
        "group_orient": raw_group_orient,
        "group_orient_valid": group_orient_valid,
        "group_scalars": torch.randn(B, L, 3, 16),
        "group_charge": torch.randn(B, L, 3),
        "group_hydro": torch.randn(B, L, 3),
        "group_sasa": torch.rand(B, L, 3),
        "group_plddt": torch.rand(B, L, 3),
        "group_cys_mask": (torch.rand(B, L, 3) > 0.85).float(),
        "group_valid_mask": group_valid_mask,
        "esm_emb": torch.randn(B, L, 1280),
        "ca_coords": ca_coords,
        "n_coords": n_coords,
        "c_coords": c_coords,
        "o_coords": o_coords,
        "cb_coords": cb_coords,
        "res_centroids": res_centroids,
        "dihedrals_sincos": torch.randn(B, L, 6),
        "plddt": 70.0 + 20.0 * torch.rand(B, L),
        "ca_rbf": geom["ca_rbf"],
        "ca_edge_mask": geom["ca_edge_mask"],
        "toxgin_adj": geom["toxgin_adj"],
        "gvp_node_vecs": geom["gvp_node_vecs"],
    }

    gen = torch.Generator(device="cpu").manual_seed(20261123)
    mat = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    diag_r = torch.diagonal(r)
    q = q * torch.where(diag_r >= 0, torch.ones_like(diag_r), -torch.ones_like(diag_r)).unsqueeze(0)
    if float(torch.linalg.det(q).item()) < 0.0:
        q[:, 0] = -q[:, 0]
    rot = q.to(dtype=torch.float32)
    trans = (torch.randn((3,), generator=gen, dtype=torch.float64) * 12.5).to(dtype=torch.float32)
    det_r = float(torch.linalg.det(q).item())

    tf_batch = dict(synth_batch)
    g_valid_3 = (group_valid_mask & residue_mask.unsqueeze(-1)).unsqueeze(-1)
    tf_batch["group_coords"] = torch.where(
        g_valid_3,
        torch.matmul(synth_batch["group_coords"], rot.T) + trans.view(1, 1, 1, 3),
        torch.zeros_like(synth_batch["group_coords"]),
    )
    o_valid_3 = (group_orient_valid & group_valid_mask.unsqueeze(-1) & residue_mask.unsqueeze(-1).unsqueeze(-1)).unsqueeze(-1)
    tf_batch["group_orient"] = torch.where(
        o_valid_3,
        torch.matmul(synth_batch["group_orient"], rot.T),
        torch.zeros_like(synth_batch["group_orient"]),
    )
    rm_xyz = residue_mask.unsqueeze(-1)
    for ck in ("ca_coords", "n_coords", "c_coords", "o_coords", "cb_coords", "res_centroids"):
        tf_batch[ck] = torch.where(
            rm_xyz,
            torch.matmul(synth_batch[ck], rot.T) + trans.view(1, 1, 3),
            torch.zeros_like(synth_batch[ck]),
        )
    tf_batch["recompute_geom"] = True

    se3_check_models = {
        "PeptiPhys3D",
        "wo_SubResidue_Slots",
        "wo_Biophys_Potentials",
        "wo_PhysChem_Priors",
        "wo_3D_Coordinates",
        "wo_MultiScale_Readout",
        "wo_Debiased_Loss",
        "PeptiTox",
    }
    report: Dict[str, Any] = {"models": {}, "total_models": len(ALL_MODEL_IDS), "se3_det_R": round(det_r, 8)}
    for mid in ALL_MODEL_IDS:
        spec = MODEL_SPECS[mid]
        if spec["is_neural"]:
            m = build_model(mid, aaindex_dim=553)
            n_p = count_trainable_parameters(m)
            if mid in plan_params and n_p != plan_params[mid]:
                raise AssertionError(
                    f"experiment_plan.json mismatch for {mid}: plan={plan_params[mid]}, actual={n_p}"
                )

            m.train()
            m.zero_grad(set_to_none=True)
            out_tr = m(**synth_batch)
            loss = F.binary_cross_entropy_with_logits(
                out_tr["logits"], torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=out_tr["logits"].dtype)
            )
            if "kl_loss" in out_tr:
                loss = loss + 1e-3 * out_tr["kl_loss"]
            assert torch.isfinite(loss), f"Non-finite training loss for {mid}"
            loss.backward()
            for pname, p in m.named_parameters():
                if p.requires_grad and p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {mid}.{pname}"

            grad_3d_norms: Optional[Dict[str, float]] = None
            if mid == "PeptiPhys3D" and isinstance(m, PeptiPhys3D):
                g_aa = (
                    float(m.aaindex_proj[0].weight.grad.norm().item())
                    if (m.aaindex_proj is not None and m.aaindex_proj[0].weight.grad is not None)
                    else 0.0
                )
                g_cp = (
                    float(m.comp_proj[2].weight.grad.norm().item())
                    if (m.comp_proj is not None and m.comp_proj[2].weight.grad is not None)
                    else 0.0
                )
                g_sp = float(m.scalar_proj[0].weight.grad.norm().item()) if m.scalar_proj[0].weight.grad is not None else 0.0
                g_we = float(m.blocks[0].w_e.weight.grad.norm().item()) if m.blocks[0].w_e.weight.grad is not None else 0.0
                g_ph = (
                    float(m.blocks[0].potential_to_heads[0].weight.grad.norm().item())
                    if m.blocks[0].potential_to_heads[0].weight.grad is not None
                    else 0.0
                )
                g_fg = float(m.fusion_gate.weight.grad.norm().item()) if m.fusion_gate.weight.grad is not None else 0.0
                raw_norms: Dict[str, float] = {
                    "aaindex_proj.0": g_aa,
                    "comp_proj.2": g_cp,
                    "scalar_proj.0": g_sp,
                    "blocks.0.w_e": g_we,
                    "blocks.0.potential_to_heads.0": g_ph,
                    "fusion_gate": g_fg,
                }
                if m.cfg.use_equivariant_vectors:
                    g_rf = (
                        float(m.blocks[0].radial_force_mlp[0].weight.grad.norm().item())
                        if (m.blocks[0].radial_force_mlp is not None and m.blocks[0].radial_force_mlp[0].weight.grad is not None)
                        else 0.0
                    )
                    raw_norms["blocks.0.radial_force_mlp.0"] = g_rf
                assert min(raw_norms.values()) > 1e-6, (
                    f"Gradient starvation detected in PeptiPhys3D: {raw_norms}"
                )
                grad_3d_norms = {k: round(v, 6) for k, v in raw_norms.items()}

            m.eval()
            with torch.no_grad():
                out = m(**synth_batch)
            logits = out["logits"]
            probs = out["probs"]
            assert logits.shape == (B,) and probs.shape == (B,), f"Bad shape for {mid}: {logits.shape}"
            assert torch.isfinite(logits).all() and torch.isfinite(probs).all(), f"Non-finite output for {mid}"

            entry: Dict[str, Any] = {
                "is_neural": True,
                "trainable_parameters": n_p,
                "suite": spec["suite"],
                "grad_finite": True,
                "status": "PASS",
            }
            if grad_3d_norms is not None:
                entry["grad_3d_norms"] = grad_3d_norms
            if mid in se3_check_models:
                with torch.no_grad():
                    out_tf = m(**tf_batch)
                max_prob_diff = float((out["probs"] - out_tf["probs"]).abs().max().item())
                max_logit_diff = float((out["logits"] - out_tf["logits"]).abs().max().item())
                assert max_prob_diff < 1e-4, (
                    f"SE(3) invariance check failed for {mid}: max_abs_prob_diff={max_prob_diff:.3e}"
                )
                entry["se3_max_abs_logit_diff"] = max_logit_diff
                entry["se3_max_abs_prob_diff"] = max_prob_diff
                entry["se3_pass"] = True
                if isinstance(m, PeptiPhys3D):
                    lp = extract_learned_physics_parameters(m)
                    assert len(lp["attention_bias_first_layer_weight_norms"]["rbf_cols7_22"]) == m.cfg.num_layers
                if mid == "PeptiPhys3D" and isinstance(m, PeptiPhys3D):
                    with torch.no_grad():
                        out_cf_all = m(
                            **synth_batch,
                            potential_channel_mask={flag: False for flag in POTENTIAL_FLAGS},
                        )
                    cf_diff = float((out["probs"] - out_cf_all["probs"]).abs().max().item())
                    assert cf_diff > 1e-6, (
                        f"E3 counterfactual sensitivity check failed on PeptiPhys3D: max_abs_prob_diff={cf_diff:.3e}"
                    )
                    entry["e3_cf_all_off_max_abs_prob_diff"] = round(cf_diff, 6)
                    entry["e3_cf_pass"] = True
            report["models"][mid] = entry
        else:
            dim = 420 if mid == "AAC_DPC_ET" else (460 if mid == "AAC_DPC_RF" else 1280)
            X_tr = np.random.randn(24, dim).astype(np.float32)
            y_tr = np.array([0, 1] * 12, dtype=np.int64)
            bundle = fit_classical_estimator(mid, X_tr, y_tr, seed=42)
            raw = serialize_classical_bundle(bundle)
            loaded = load_classical_bundle(raw)
            logits_np, probs_np = predict_classical_estimator(loaded, X_tr[:4])
            assert logits_np.shape == (4,) and np.all(np.isfinite(logits_np)) and np.all(np.isfinite(probs_np))
            report["models"][mid] = {
                "is_neural": False,
                "input_dim": dim,
                "suite": spec["suite"],
                "status": "PASS",
            }

    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="PeptiPhys3D Unified 20-Model Architecture Registry")
    parser.add_argument("--self-check", action="store_true", help="Instantiate and verify all 20 models")
    parser.add_argument("--list-only", action="store_true", help="Only print registered model IDs")
    args = parser.parse_args()
    if args.list_only and not args.self_check:
        print(f"Registered {len(ALL_MODEL_IDS)} canonical models: {ALL_MODEL_IDS}")
    else:
        res = run_model_self_check()
        print(json.dumps(res, indent=2))
