"""Configuration schema and default hyperparameters for LegalSem-HML (Section 4.2.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class LegalSemConfig:
    """Hyperparameters and ablation switches for LegalSem-HML."""

    # Dataset & taxonomy metadata
    dataset_name: str = "goppc150"
    num_labels: int = 96
    level_counts: tuple[int, int, int] = (11, 31, 54)
    split_counts: tuple[int, int, int] = (90, 20, 40)  # train / val / test policies

    # Backbone encoder (Section 4.2.2)
    backbone_name: str = "nlpaueb/legal-bert-base-uncased"
    use_lightweight_encoder: bool = False  # Offline lightweight encoder for --demo / unit tests
    vocab_size: int = 30522
    hidden_dim: int = 768
    num_encoder_layers: int = 12
    dropout: float = 0.1

    # Stage 1: ClauseSeg & LSKG (Section 3.3 & 4.2.2)
    max_clause_len: int = 256  # B_max
    tau_seg: float = 0.72
    num_rgcn_layers: int = 2  # T_kg
    num_relations: int = 5  # COLLECT, SUBSUME, PURPOSE, COREF, SHARE
    spacy_model: str = "en_core_web_trf"

    # Stage 2: SEHE & SE-GCN (Section 3.4 & 4.2.2)
    gamma_tax: float = 0.65
    delta_0: float = 0.15
    coding_tree_height: int = 3  # K

    # Stage 3: LGHA & Joint Loss (Section 3.5, 3.6 & 4.2.2)
    lambda_loc: float = 0.50
    lambda_adv: float = 0.10
    lambda_path: float = 0.10
    asl_gamma_pos: float = 1.0
    asl_gamma_neg: float = 3.0
    asl_margin: float = 0.05  # eta

    # Optimization (Section 4.2.2)
    lr_backbone: float = 2e-5
    lr_modules: float = 1e-4
    lr_discriminator: float = 5e-5
    weight_decay: float = 1e-2
    batch_size: int = 32
    warmup_ratio: float = 0.10
    max_epochs: int = 20
    patience: int = 5
    threshold: float = 0.50
    seed: int = 42

    # Ablation switches corresponding to Table 4 Variants (1)-(9)
    use_clause_seg: bool = True  # Variant (1)
    use_clause_kg: bool = True  # Variants (2), (3)
    use_label_kg: bool = True  # Variants (2), (4)
    use_coref_subsume: bool = True  # Variant (5)
    use_sehe: bool = True  # Variant (6)
    use_lgha: bool = True  # Variant (7)
    use_crossatt: bool = True  # Variant (8)
    use_path_loss: bool = True  # Variant (9)

    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LegalSemConfig":
        """Load configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "level_counts" in known:
            known["level_counts"] = tuple(known["level_counts"])
        if "split_counts" in known:
            known["split_counts"] = tuple(known["split_counts"])
        extra = {k: v for k, v in raw.items() if k not in cls.__dataclass_fields__}
        return cls(**known, extra=extra)

    def to_yaml(self, path: str | Path) -> None:
        """Persist configuration to a YAML file."""
        data = asdict(self)
        data["level_counts"] = list(self.level_counts)
        data["split_counts"] = list(self.split_counts)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    def apply_ablation(self, variant: Optional[int]) -> "LegalSemConfig":
        """Apply one of the 9 Table 4 ablation variants in-place."""
        if variant is None:
            return self
        if variant == 1:
            self.use_clause_seg = False
        elif variant == 2:
            self.use_clause_kg = False
            self.use_label_kg = False
        elif variant == 3:
            self.use_clause_kg = False
        elif variant == 4:
            self.use_label_kg = False
        elif variant == 5:
            self.use_coref_subsume = False
        elif variant == 6:
            self.use_sehe = False
        elif variant == 7:
            self.use_lgha = False
            self.lambda_loc = 0.0
            self.lambda_adv = 0.0
        elif variant == 8:
            self.use_crossatt = False
        elif variant == 9:
            self.use_path_loss = False
            self.lambda_path = 0.0
        else:
            raise ValueError(f"Unknown ablation variant {variant}; expected 1..9.")
        return self
