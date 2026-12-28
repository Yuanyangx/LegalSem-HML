"""LegalSem-HML: Legal Semantic and Structural-Entropy Learning for Privacy Clause Identification."""

from .config import LegalSemConfig
from .clause_seg import ClauseSegment, ClauseSeg
from .lskg import (
    RELATION_TYPES,
    ENTITY_TYPES,
    LSKGGraph,
    LSKGPipeline,
    LegalRGCN,
    DualChannelGatedFusion,
)
from .sehe import (
    CodingTree,
    CodingTreeNode,
    WeightedLabelGraph,
    StructuralEntropyCodingTree,
    SEGCN,
    RawDAGGCN,
)
from .lgha import CrossAttBlock, HierFCHead, HierarchicalDiscriminator
from .losses import AsymmetricMultiLabelLoss, HierarchicalPathConsistencyLoss, LegalSemLoss
from .model import LegalSemHML
from .metrics import compute_hmtc_metrics, compute_stratified_macro_f1

__version__ = "1.0.0"

__all__ = [
    "LegalSemConfig",
    "ClauseSegment",
    "ClauseSeg",
    "RELATION_TYPES",
    "ENTITY_TYPES",
    "LSKGGraph",
    "LSKGPipeline",
    "LegalRGCN",
    "DualChannelGatedFusion",
    "CodingTree",
    "CodingTreeNode",
    "WeightedLabelGraph",
    "StructuralEntropyCodingTree",
    "SEGCN",
    "RawDAGGCN",
    "CrossAttBlock",
    "HierFCHead",
    "HierarchicalDiscriminator",
    "AsymmetricMultiLabelLoss",
    "HierarchicalPathConsistencyLoss",
    "LegalSemLoss",
    "LegalSemHML",
    "compute_hmtc_metrics",
    "compute_stratified_macro_f1",
]
