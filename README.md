# ToxSlot3D

**Official code, local benchmark datasets, trained PyTorch weights (`.pth`), locked experimental results, and interactive PyMOL sessions for:**

> **ToxSlot3D: Sub-Residue Pharmacophore Geometric Learning and Multi-Scale Toxicophore Readout for Peptide Toxicity Prediction**  
> Junyao Wu†, Rongjie Liu†, Yu Zhou, Rao Zeng\*, and Fang Fang\*  
> *(†Equal contribution; \*Corresponding authors: `rao.zeng@hainnu.edu.cn`, `fangf.0110@gmail.com`)*

## Model Architecture

![ToxSlot3D Architecture](assets/fig1_model_architecture.png)

**ToxSlot3D** (`717,938` trainable parameters) is a compact scalar SE(3)-invariant architecture combining deterministic three-slot sub-residue pharmacophore partitioning (backbone, proximal aliphatic linker, and distal functional group), four explicit analytical biophysical potentials, confidence-gated residual ESM-2 modulation, and a 448-dimensional multi-scale toxicophore peak readout under unweighted binary cross-entropy ($\gamma = 0.00$). An optional training-fold disulfide-debiased extension (**ToxSlot3D-Debiased**, $\gamma = 0.35$, identical architecture) improves sensitivity and calibration on cysteine-free linear scaffolds.

## Repository Structure

```text
ToxSlot3D/
├── prepare_data.py              # Dataset preprocessing, K=3 slot construction & split generation
├── dataset.py                   # PyTorch Dataset / DataLoader with complete-group validity masking
├── model.py                     # ToxSlot3D, 7 standardized ablations & 12 external baselines
├── train.py                     # Multi-fold, multi-seed end-to-end training & early stopping
├── test.py                      # Evaluation, calibration, SE(3) invariance & mechanistic probes
├── run.py                       # Unified CLI orchestrator
├── run_all.sh                   # End-to-end shell entrypoint (dry-run / start / package)
├── requirements.txt             # Python dependencies
├── experiment_plan.json         # Full 20-model, 270-run benchmark configuration
├── official_toxipep/            # Reference dual-branch atomic-graph baseline implementation
├── scripts/
│   ├── run_3d_interpretability.py       # Leave-one-residue-out causal deletion & slot attribution
│   ├── render_pymol_interpretability.py # Ray-traced PyMOL 3D visualization & PSE export
│   └── generate_all_figures.py          # Publication figure & table generation script
├── assets/
│   ├── fig1_model_architecture.png      # Model architecture overview (PNG)
│   └── fig1_model_architecture.pdf      # Model architecture overview (vector PDF)
├── data/
│   ├── raw/                     # Curated splits, 14 QC exclusions, Hemolysis-32, AAindex1 & 3-slot partition JSON
│   ├── processed/               # Pre-built tensor caches (peptitox_3850.pt, baselines_seq_2d_3850.npz, splits)
│   └── interpretability_3d/     # 30 unseen Fold-2 ESMFold PDBs & ESM-2 embeddings for 3D causal audits
├── checkpoints/                 # 22 GPU-trained .pth checkpoints (ToxSlot3D + all baselines & ablations)
│   ├── best.pth                 # Default saved checkpoint (ToxSlot3D-Debiased, gamma=0.35)
│   ├── best_peptitox_3850.pth   # Dataset-tagged checkpoint mirror
│   └── best_per_model/          # All 20 benchmarked model weights (.pth) + metadata (.meta.json)
├── results/
│   ├── locked_facts.json        # SHA-256 locked master metrics across all 20 models / 270 runs
│   ├── metrics_summary.json     # Aggregated fold-level metrics
│   ├── ablation_results.json    # Standardized 7-variant ablation comparisons
│   ├── significance_tests.json  # Paired fold-level t-tests & Holm–Bonferroni corrections
│   ├── hemolysis32_summary.json # Zero-shot Hemolysis-32 transfer & cluster-bootstrap CIs
│   ├── mechanistic_interventions.json # SE(3) invariance & inference-time perturbation probes
│   ├── tables/                  # CSV summary tables across all experiments
│   ├── logs/                    # GPU training logs
│   ├── runs/                    # Per-fold, per-seed validation/test predictions & histories (270 runs)
│   └── interpretability_3d/     # Causal deletion JSON, attributed PDBs & 4 interactive PyMOL .pse sessions
└── MANIFEST_SHA256.json         # Verifiable SHA-256 checksums for all .pth weights & datasets
```

## Pre-Trained Model Checkpoints (`checkpoints/`)

All 20 benchmarked models trained across the homology-isolated 5-fold benchmark are included in `checkpoints/best_per_model/` (verified in `MANIFEST_SHA256.json`):

| Paper Model Name | Checkpoint Path | Objective ($\gamma$) | SHA-256 Prefix |
| :--- | :--- | :---: | :--- |
| **ToxSlot3D (Primary)** | `checkpoints/best_per_model/best_wo_Debiased_Loss.pth` | `0.00` (Unweighted BCE) | `a2d5a5217fd4e9a9` |
| **ToxSlot3D-Debiased (Extension)** | `checkpoints/best.pth` (`best_per_model/best_PeptiPhys3D.pth`) | `0.35` (Disulfide-Debiased) | `c8995ced5ecc3e66` |
| All 12 External Baselines & 6 Other Ablations | `checkpoints/best_per_model/best_*.pth` | See `experiment_plan.json` | See `MANIFEST_SHA256.json` |

## Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/raozeng/ToxSlot3D.git
cd ToxSlot3D
pip install -r requirements.txt
```

### 2. Local Smoke Test & Full Reproduction

```bash
# Fast local dry-run verification (uses an isolated temporary directory)
bash run_all.sh dry-run

# Full 5-fold, 3-seed training and evaluation on GPU (uses bundled local data/)
bash run_all.sh start
```

### 3. Three-Dimensional Interpretability & Interactive PyMOL Sessions

Four interactive PyMOL session files (`.pse`) mapping leave-one-residue-out causal toxicophore scores and top distal-slot GATv2 contacts onto unseen Fold-2 toxins are ready to open directly in PyMOL (`>= 3.0`):

- `results/interpretability_3d/pymol_sessions/u5_ctenitoxin_pn1a.pse`
- `results/interpretability_3d/pymol_sessions/kappa_conotoxin_btx.pse`
- `results/interpretability_3d/pymol_sessions/cupiennin_1d.pse`
- `results/interpretability_3d/pymol_sessions/pardaxin_p5.pse`

To re-run the 30-peptide causal deletion and post-GATv2 slot-attribution audit:

```bash
python3 scripts/run_3d_interpretability.py
```

## License

This project is released under the [MIT License](LICENSE).
