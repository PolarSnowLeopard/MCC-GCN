# MCC-GCN

**Multi-Component Crystal Graph Convolutional Network** — An interpretable graph learning framework for multicomponent crystal classification and discovery.

This repository provides the open-source algorithm reference implementation accompanying our paper published in *Journal of Controlled Release* (2026):

> **MCC-GCN: An interpretable graph learning framework for multicomponent crystal classification and discovery**  
> Yuehua Deng, Fanyu Zhao, Xinliang Zhou, Minqi Fu, Stephanie Chow, Zhi Wei, Qingsong Wen, Shing Fung Chow  
> *Journal of Controlled Release*, 2026. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0168365926010679) | DOI: `10.1016/j.jconrel.2026.115663`

MCC-GCN extends cocrystal prediction from binary classification to **four-class crystal form prediction** (negative, salt, cocrystal, solvate) with transfer learning and atomic-level graph representations.

## Scope of This Repository

This repository is a **code-only algorithm release** containing the core molecular-pair featurization, data curation/splitting, pre-training, fine-tuning, bidirectional evaluation, and inference pipeline:

- **Pure RDKit pipeline**: Data curation, graph featurization, training, fine-tuning, and inference run directly from SMILES/SDF inputs without requiring a CCDC license.
- **Leakage-resistant data workflow**: Deduplicates unordered physical pairs (`A-B` and `B-A` share one canonical `pair_key`), drops label-conflicting pairs, and performs stratified physical-pair splitting prior to bidirectional augmentation.
- **Data & weights**: Raw CSD crystal structures are subject to CCDC licensing and are not redistributed here; newly determined crystal structures from the paper are deposited at CCDC (see the Data Availability section of the published article). No pre-packaged datasets or checkpoints are bundled — train and fine-tune models on your own curated datasets using the workflow below.

## System Requirements

- **Operating system:** Linux (tested on Ubuntu 22.04), macOS, or Windows with WSL
- **Python:** 3.9+
- **Hardware:** CPU is sufficient for small-scale fine-tuning and inference; an NVIDIA CUDA GPU is recommended for large-scale pre-training
- **Dependencies:** PyTorch, PyTorch Geometric, RDKit, scikit-learn, NumPy, SciPy, pandas (see `requirements.txt`)

## Installation

```bash
conda create -n mcc-gcn python=3.10 -y
conda activate mcc-gcn

# PyTorch (choose CPU or your CUDA version)
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
# or for CUDA:
# conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# PyTorch Geometric
pip install torch-geometric

# RDKit (and optional OpenBabel)
conda install -c conda-forge rdkit openbabel -y

# Install MCC-GCN
git clone https://github.com/PolarSnowLeopard/MCC-GCN.git
cd MCC-GCN
pip install -e .
```

## Workflow

Prepare molecular-pair CSV files with columns `smiles1,smiles2,label` (`0`=negative, `1`=salt, `2`=cocrystal, `3`=solvate; optional `tag` column).

### 1. Data Curation & Feature Preparation

```bash
# Pre-training set: curate, split by physical pair, and apply bidirectional augmentation
python scripts/prepare_data.py \
    --input path/to/pretrain_pairs.csv \
    --output-dir data/prepared \
    --prefix pretrain \
    --val-fraction 0.1 \
    --augment

# Fine-tuning set (single augmented NPZ; finetune.py creates an internal pair-grouped validation split)
python scripts/prepare_data.py \
    --input path/to/finetune_pairs.csv \
    --output-dir data/prepared \
    --prefix finetune \
    --augment

# Held-out test set (exports directional A-B and B-A NPZs for bidirectional evaluation)
python scripts/prepare_data.py \
    --input path/to/test_pairs.csv \
    --output-dir data/prepared \
    --prefix test \
    --mode eval
```

### 2. Pre-training

```bash
python scripts/train.py \
    --data data/prepared/pretrain_train.npz \
    --val-data data/prepared/pretrain_val.npz \
    --holdout-data data/prepared/test_ab.npz \
    --epochs 400 \
    --batch-size 64 \
    --undersample \
    --save-dir outputs/pretrain
```

If `--val-data` is omitted, `scripts/train.py` automatically performs a stratified split grouped by `pair_key` so bidirectional pairs stay in the same split.

### 3. Fine-tuning

```bash
python scripts/finetune.py \
    --data data/prepared/finetune.npz \
    --pretrained outputs/pretrain/best_model.pth \
    --holdout-data data/prepared/test_ab.npz \
    --epochs 50 \
    --batch-size 16 \
    --save-dir outputs/finetune
```

- When `--val-data` is omitted, `scripts/finetune.py` creates an internal pair-grouped validation split from `--data` for learning-rate scheduling and checkpoint selection.
- Passing `--holdout-data` checks for exact `pair_key` overlap against the held-out test set before training starts.
- Frozen backbone BatchNorm layers remain in evaluation mode during fine-tuning so their running statistics are not modified.
- Default class weights are uniform (`1,1,1,1`) and can be customized via `--class-weights`.

### 4. Evaluation (Bidirectional Averaging)

```bash
python scripts/evaluate.py \
    --model outputs/finetune/best_FT_model.pth \
    --test-data-1 data/prepared/test_ab.npz \
    --test-data-2 data/prepared/test_ba.npz \
    --output outputs/prediction_results.csv
```

`scripts/evaluate.py` verifies that both directional test files match in length, `pair_key`, and ground-truth label before averaging `A-B` and `B-A` softmax probabilities.

### 5. Single-Pair Prediction (SMILES / CAS / SDF)

```bash
python scripts/predict.py \
    --smiles "CN1C=NC2=C1C(=O)N(C(=O)N2C)C" "OC(=O)CC(=O)O" \
    --model outputs/finetune/best_FT_model.pth

# From CAS numbers (requires internet access for CIRpy/PubChem lookup)
python scripts/predict.py \
    --cas "58-08-2" "141-82-2" \
    --model outputs/finetune/best_FT_model.pth

# From SDF files
python scripts/predict.py \
    --sdf mol1.sdf mol2.sdf \
    --model outputs/finetune/best_FT_model.pth
```

## Model Architecture

MCC-GCN operates on the combined covalent molecular graph of each molecular pair (with padded zero nodes trimmed before graph convolution):

```
Input (34-dim atom features, covalent bond connectivity)
  → GCNConv(34, 256) + BN + ReLU
  → GCNConv(256, 256) + BN + ReLU
  → GCNConv(256, 128) + BN + ReLU
  → Global Mean Pooling
  → FC(128, 128) + BN + ReLU + Dropout(0.208)
  → FC(128, 64) + BN + ReLU + Dropout(0.208)
  → FC(64, num_classes) → Softmax
```

- **Default four-class labels:** `0` = Negative, `1` = Salt, `2` = Cocrystal, `3` = Solvate
- **Bidirectional averaging:** During evaluation and prediction, each molecular pair is scored in both input orders (`A-B` and `B-A`) and the softmax probabilities are averaged.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```
MCC-GCN/
├── mcc_gcn/                    # Core algorithm package
│   ├── featurize/              # Atom, bond, coformer, and molecular-pair graph featurization
│   ├── data/                   # GraphDataset, GraphDataLoader, pair-grouped splitting & undersampling
│   ├── models/                 # GCNNet architecture, training/evaluation loops, metrics
│   └── utils.py                # Seeding, SMILES/CAS helpers, NPZ resolution
├── scripts/
│   ├── prepare_data.py         # CSV curation, pair-level splitting, and RDKit NPZ feature generation
│   ├── train.py                # Pre-training with pair-grouped validation and optional undersampling
│   ├── finetune.py             # Transfer-learning fine-tuning with holdout overlap checks
│   ├── evaluate.py             # Bidirectional test evaluation with pair/label alignment checks
│   └── predict.py              # Single-pair prediction (SMILES / CAS / SDF)
├── tests/                      # Unit tests for splitting, loading, and model invariants
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Implementation Notes

- This release is a clean, pure-RDKit algorithm reference implementation designed for transparent training, fine-tuning, and evaluation on user-supplied molecular-pair datasets.
- Pair isolation is enforced via canonical SMILES `pair_key` matching (with atom-map numbers cleared); users working with salt/protonation variants should standardize input SMILES prior to curation.
- The four-class `GCNNet` architecture matches the paper's main model (134,340 total parameters; 25,412 trainable parameters when unfreezing the 3 dense layers). Passing `--num-classes 2` adapts the output layer of this architecture rather than switching to a separate smaller binary-only network.

## Acknowledgements

Portions of the molecular-pair graph featurization modules in `mcc_gcn/featurize/` are adapted from [CCGNet](https://github.com/Saoge123/ccgnet) (MIT License, Copyright (c) 2020 Saoge123).

## Citation

If you find this work useful, please cite:

```bibtex
@article{deng2026mccgcn,
  title={MCC-GCN: An interpretable graph learning framework for multicomponent crystal classification and discovery},
  author={Deng, Yuehua and Zhao, Fanyu and Zhou, Xinliang and Fu, Minqi and Chow, Stephanie and Wei, Zhi and Wen, Qingsong and Chow, Shing Fung},
  journal={Journal of Controlled Release},
  year={2026},
  doi={10.1016/j.jconrel.2026.115663}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
