"""HMTC Evaluation Metrics: Micro-F1, Macro-F1, Hierarchical Consistency (HC), and mAP (Section 4.2.1)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


def compute_hierarchical_consistency(
    y_pred: np.ndarray,
    tax_edges: Sequence[Tuple[int, int]],
) -> float:
    """Compute exact Hierarchical Consistency (HC) without post-hoc clipping.

    Returns percentage [0, 100] of predicted label sets satisfying full ancestral
    closure: for every (parent, child) in E_tax, y_pred[:, child] == 1 => y_pred[:, parent] == 1.
    """
    n_samples = y_pred.shape[0]
    if n_samples == 0:
        return 0.0
    if not tax_edges:
        return 100.0

    parents = np.array([p for p, _ in tax_edges], dtype=np.int64)
    children = np.array([c for _, c in tax_edges], dtype=np.int64)
    violations = (y_pred[:, children] == 1) & (y_pred[:, parents] == 0)
    consistent = ~np.any(violations, axis=1)
    return float(100.0 * consistent.mean())


def compute_hmtc_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tax_edges: Sequence[Tuple[int, int]],
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute Micro-F1, Macro-F1, Hierarchical Consistency (HC), and mAP (in %)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int32)

    mi_f1 = 100.0 * float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    ma_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    hc = compute_hierarchical_consistency(y_pred, tax_edges)

    # Mean Average Precision across labels with at least one positive test instance
    aps = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            aps.append(float(average_precision_score(y_true[:, j], y_prob[:, j])))
    m_ap = 100.0 * (float(np.mean(aps)) if aps else 0.0)

    return {
        "micro_f1": mi_f1,
        "macro_f1": ma_f1,
        "hc": hc,
        "map": m_ap,
    }


def compute_stratified_macro_f1(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_levels: Sequence[int],
    train_label_counts: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute stratified Macro-F1 across hierarchy depths (L1-L3) and support regimes (Table 3)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = (np.asarray(y_prob) >= threshold).astype(np.int32)
    per_label_f1 = 100.0 * f1_score(y_true, y_pred, average=None, zero_division=0)
    levels = np.asarray(label_levels, dtype=np.int32)
    counts = np.asarray(train_label_counts, dtype=np.int64)

    out: Dict[str, float] = {}
    for lvl in (1, 2, 3):
        mask = levels == lvl
        out[f"L{lvl}_macro_f1"] = float(per_label_f1[mask].mean()) if mask.any() else 0.0

    head_mask = counts > 200
    mod_mask = (counts >= 30) & (counts <= 200)
    tail_mask = counts < 30

    out["head_macro_f1"] = float(per_label_f1[head_mask].mean()) if head_mask.any() else 0.0
    out["moderate_macro_f1"] = float(per_label_f1[mod_mask].mean()) if mod_mask.any() else 0.0
    out["tail_macro_f1"] = float(per_label_f1[tail_mask].mean()) if tail_mask.any() else 0.0
    return out
