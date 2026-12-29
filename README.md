# LegalSem-HML: Legal Semantic and Structural-Entropy Learning for Privacy Clause Identification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25711966.svg)](https://doi.org/10.5281/zenodo.25711966)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **LegalSem-HML**:

> **LegalSem-HML: Legal Semantic and Structural-Entropy Learning for Privacy Clause Identification**  
> Yuan-Yang Xing  
> Cybersecurity and Law (Dual Degree Program), School of Cyber Science and Engineering, Southeast University, Nanjing, China

## Overview

**LegalSem-HML** is an end-to-end Hierarchical Multi-Label Text Classification (HMTC) framework tailored for fine-grained regulatory compliance auditing of privacy policies under modern data protection statutes (GDPR, CCPA/CPRA, PIPL). The architecture operates through four coupled stages:

1. **Structure-Preserving Policy Clause Segmentation (`ClauseSeg`, `legalsem_hml/clause_seg.py`)**: Parses commercial privacy policies into `[SECTION]`, `[CLAUSE]`, `[SUB-CLAUSE]`, and `[ENUM-ITEM]` hierarchies, propagates parent headings and introductory predicates to bulleted data items, and merges semantically coherent micro-sentences ($\tau_{\text{seg}} = 0.72$, $B_{\max} = 256$).
2. **Dual-Channel Legal Semantic Knowledge Graph Grounding (`LSKG`, `legalsem_hml/lskg.py`)**: Extracts typed spans (`ENTITY`, `ACTION`, `LEGAL-DATA`, `IDENTIFIER`) and five statutory relations (`COLLECT`, `SUBSUME`, `PURPOSE`, `COREF`, `SHARE`), computes multi-relational embeddings via a 2-layer R-GCN (Eq. 2), and applies gated residual fusion to both clause tokens and taxonomy prototypes (Eqs. 3–5).
3. **Structural-Entropy Hierarchy Encoding (`SEHE` & `SE-GCN`, `legalsem_hml/sehe.py`)**: Combines statutory tree edges ($\gamma_{\text{tax}} = 0.65$) with training-split pruned positive PMI ($\delta_0 = 0.15$) into a weighted label graph $G$ (Eq. 6), compresses $G$ into a height-$K$ ($K=3$) structural-entropy-minimal coding tree $T^*$ (Eqs. 7–8), and performs bottom-up / top-down volume-weighted message passing (Eqs. 9–10).
4. **Cross-Attention & Zero-Overhead Local-Global Hierarchical Adversarial Alignment (`LGHA`, `legalsem_hml/lgha.py`, `legalsem_hml/losses.py`)**: Combines `CrossAtt` token-salience gating (Eqs. 11–12), `Hier-FC` decoding (Eq. 13), Asymmetric Multi-Label Loss ($\gamma_+=1, \gamma_-=3, \eta=0.05$, Eq. 17), Hierarchical Path-Consistency Regularization ($\lambda_{\text{path}}=0.10$, Eq. 18), and training-only oracle local sub-tree adversarial alignment via `Local SE-GCN` and spectral-normalized $D_{\text{hier}}$ (Eqs. 14–16, 19). Both `Local SE-GCN` and $D_{\text{hier}}$ are detached after training (`model.detach_training_modules()`, Algorithm 1 Line 21) for zero deployment latency overhead.

## Repository Structure

```text
LegalSem-HML/
├── configs/
│   ├── opp115.yaml              # OPP-115 config (116 labels, 75/15/25 policies)
│   ├── app350.yaml              # APP-350 config (66 labels, 215/35/100 policies)
│   └── goppc150.yaml            # GoPPC-150 config (96 GDPR labels, 90/20/40 policies)
├── legalsem_hml/
│   ├── config.py                # LegalSemConfig & Table 4 ablation switches (Variants 1-9)
│   ├── clause_seg.py            # ClauseSeg structure-preserving segmentation (Sec. 3.3.1)
│   ├── lskg.py                  # LSKG pipeline, LegalRGCN (Eq. 2), DualChannelGatedFusion (Eqs. 3-5)
│   ├── sehe.py                  # WeightedLabelGraph (Eq. 6), CodingTree (Eqs. 7-8), SEGCN (Eqs. 9-10)
│   ├── lgha.py                  # CrossAtt (Eqs. 11-12), Hier-FC (Eq. 13-14), D_hier (Eqs. 15-16)
│   ├── losses.py                # Asymmetric Multi-Label Loss (Eq. 17) & Path Loss (Eq. 18-19)
│   ├── model.py                 # End-to-end LegalSemHML & detach_training_modules()
│   ├── metrics.py               # Micro-F1, Macro-F1, Hierarchical Consistency (HC), mAP, L1-L3/Head-Tail
│   └── data.py                  # Strict document-level splitting, JSONL loaders, synthetic demo corpus
├── scripts/
│   └── run_ablations.sh         # Run full model + Table 4 Ablation Variants (1)-(9)
├── tests/
│   └── test_legalsem_hml.py     # Pytest suite covering all modules & zero-overhead detachment
├── train.py                     # Algorithm 1 alternating minimax training & evaluation CLI
├── evaluate.py                  # Deployed checkpoint evaluation, latency, & CrossAtt export
├── requirements.txt
├── pyproject.toml
├── CITATION.cff
└── LICENSE                      # MIT License
```

## Installation

Python 3.10+ and PyTorch 2.3+ (CUDA recommended for full Legal-BERT runs) are required.

```bash
git clone https://github.com/Yuanyangx/LegalSem-HML.git
cd LegalSem-HML
pip install -r requirements.txt
# Optional: install spaCy transformer model for full dependency parsing
# pip install spacy && python -m spacy download en_core_web_trf
```

## Quick Verification (Offline Synthetic Demo)

To verify the full end-to-end pipeline (Stage 1 `ClauseSeg`/`LSKG`/`SEHE` coding tree, Stage 2 minimax `LGHA` training, and Stage 3 zero-overhead detachment & evaluation) without downloading external checkpoints or datasets:

```bash
# 1. Run unit and integration test suite
pytest -v

# 2. Run end-to-end synthetic GDPR-style demo
python train.py --demo --epochs 3 --output-dir outputs/demo

# 3. Evaluate the detached deployment checkpoint and export CrossAtt weights
python evaluate.py --checkpoint outputs/demo/legalsem_hml_deploy.pt --demo \
    --export-interpretability outputs/demo/crossatt_interpretability.json
```

## Public Benchmark Datasets

All three benchmark corpora used in our experiments are publicly available from their original authors:

| Benchmark | Policies (Tr/Va/Te) | Segments | Nodes ($L$) | Levels (L1/L2/L3) | Official Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OPP-115** | 75 / 15 / 25 | 3,792 | 116 | 10 / 32 / 74 | https://usableprivacy.org/data |
| **APP-350** | 215 / 35 / 100 | 12,640 | 66 | 6 / 18 / 42 | https://usableprivacy.org/data |
| **GoPPC-150** | 90 / 20 / 40 | 6,418 | 96 | 11 / 31 / 54 | https://github.com/tp-sh/GDPR_privacy_policies |

Place each preprocessed dataset under `data/<dataset_name>/` with the following **strict document-level split** schema (verified automatically by `load_jsonl_benchmark` so zero policy segments overlap across splits):

```text
data/goppc150/
├── taxonomy.json   # {"label_names": [...], "label_descriptions": [...], "label_levels": [...], "tax_edges": [[p, c], ...]}
├── train.jsonl     # {"policy_id": "...", "segment_idx": 0, "text": "...", "labels": [0, 1, ...]}
├── val.jsonl
└── test.jsonl
```

## Training, Evaluation, and Ablation Experiments

```bash
# Train LegalSem-HML on GoPPC-150 with nlpaueb/legal-bert-base-uncased
python train.py --config configs/goppc150.yaml --data-dir data/goppc150 --output-dir outputs/goppc150

# Train on OPP-115 or APP-350
python train.py --config configs/opp115.yaml --data-dir data/opp115 --output-dir outputs/opp115
python train.py --config configs/app350.yaml --data-dir data/app350 --output-dir outputs/app350

# Run a specific Table 4 ablation variant (1..9), e.g., Variant (7) w/o LGHA:
python train.py --config configs/goppc150.yaml --data-dir data/goppc150 --ablation 7 --output-dir outputs/goppc150_abl7

# Or run the full ablation sweep:
bash scripts/run_ablations.sh goppc150 data/goppc150
```

## Citation

If you find this code or paper useful, please cite:

```bibtex
@article{xing2026legalsemhml,
  title   = {LegalSem-HML: Legal Semantic and Structural-Entropy Learning for Privacy Clause Identification},
  author  = {Xing, Yuan-Yang},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
