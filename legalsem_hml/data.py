"""Dataset loading, strict document-level splitting, collation, and synthetic demo generator."""

from __future__ import annotations

import json
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .clause_seg import ClauseSeg
from .lskg import LSKGGraph, LSKGPipeline
from .sehe import CodingTree


@dataclass
class ClauseExample:
    """Single segmented clause example with multi-label targets and LSKG graph."""

    policy_id: str
    segment_idx: int
    text: str
    labels: np.ndarray  # (L,) binary float32
    lskg: Optional[LSKGGraph] = None


@dataclass
class TaxonomyBundle:
    """Regulatory taxonomy metadata for a privacy policy benchmark."""

    label_names: List[str]
    label_descriptions: List[str]
    label_levels: List[int]  # 1, 2, or 3
    tax_edges: List[Tuple[int, int]]  # (parent_idx, child_idx)

    @property
    def num_labels(self) -> int:
        return len(self.label_names)


def enforce_ancestral_closure(labels: np.ndarray, tax_edges: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Ensure upward hierarchical closure: child=1 => all ancestors=1."""
    closed = labels.copy()
    changed = True
    while changed:
        changed = False
        for p, c in tax_edges:
            mask = (closed[..., c] == 1) & (closed[..., p] == 0)
            if np.any(mask):
                closed[..., p] = np.maximum(closed[..., p], closed[..., c])
                changed = True
    return closed


def strict_document_level_split(
    examples: Sequence[ClauseExample],
    train_ratio: float = 0.60,
    val_ratio: float = 0.133,
    seed: int = 42,
) -> Tuple[List[ClauseExample], List[ClauseExample], List[ClauseExample]]:
    """Split clauses strictly by policy_id so zero test policy segments leak into training."""
    policy_ids = sorted({ex.policy_id for ex in examples})
    rng = random.Random(seed)
    rng.shuffle(policy_ids)

    n = len(policy_ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train_pids = set(policy_ids[:n_train])
    val_pids = set(policy_ids[n_train : n_train + n_val])
    test_pids = set(policy_ids[n_train + n_val :])

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    train_ex = [ex for ex in examples if ex.policy_id in train_pids]
    val_ex = [ex for ex in examples if ex.policy_id in val_pids]
    test_ex = [ex for ex in examples if ex.policy_id in test_pids]
    return train_ex, val_ex, test_ex


class SimpleHashTokenizer:
    """Zero-download deterministic word tokenizer for offline --demo / unit testing."""

    PAD_ID = 0
    CLS_ID = 101
    SEP_ID = 102

    def __init__(self, vocab_size: int = 30522) -> None:
        self.vocab_size = vocab_size

    def tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9\-]+|[^\s\w]", text.lower())

    def encode(
        self,
        text: str,
        max_length: int = 256,
    ) -> Tuple[List[int], List[int], List[str]]:
        toks = self.tokenize(text)[: max(1, max_length - 2)]
        ids = (
            [self.CLS_ID]
            + [1000 + (zlib.crc32(t.encode("utf-8")) % (self.vocab_size - 1001)) for t in toks]
            + [self.SEP_ID]
        )
        mask = [1] * len(ids)
        return ids, mask, ["[CLS]"] + toks + ["[SEP]"]


def load_jsonl_benchmark(
    data_dir: str | Path,
    clause_seg: Optional[ClauseSeg] = None,
) -> Tuple[TaxonomyBundle, List[ClauseExample], List[ClauseExample], List[ClauseExample]]:
    """Load preprocessed OPP-115 / APP-350 / GoPPC-150 JSONL benchmark files.

    Expected directory structure:
      data_dir/
        taxonomy.json   # {"label_names": [...], "label_descriptions": [...],
                        #  "label_levels": [...], "tax_edges": [[p, c], ...]}
        train.jsonl     # {"policy_id": "...", "text": "...", "labels": [0/1, ...]}
        val.jsonl
        test.jsonl
    """
    root = Path(data_dir)
    with open(root / "taxonomy.json", "r", encoding="utf-8") as f:
        tax_raw = json.load(f)
    taxonomy = TaxonomyBundle(
        label_names=tax_raw["label_names"],
        label_descriptions=tax_raw.get("label_descriptions", tax_raw["label_names"]),
        label_levels=tax_raw["label_levels"],
        tax_edges=[(int(p), int(c)) for p, c in tax_raw["tax_edges"]],
    )

    def read_split(fname: str) -> List[ClauseExample]:
        items: List[ClauseExample] = []
        with open(root / fname, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pid = str(rec["policy_id"])
                text = str(rec["text"])
                y = np.asarray(rec["labels"], dtype=np.float32)
                if clause_seg is not None and rec.get("raw_policy", False):
                    segs = clause_seg.segment(pid, text)
                    for seg in segs:
                        items.append(ClauseExample(pid, seg.segment_idx, seg.text, y))
                else:
                    items.append(ClauseExample(pid, int(rec.get("segment_idx", len(items))), text, y))
        return items

    train_ex = read_split("train.jsonl")
    val_ex = read_split("val.jsonl")
    test_ex = read_split("test.jsonl")

    # Guard against accidental policy leakage across splits
    train_pids = {e.policy_id for e in train_ex}
    val_pids = {e.policy_id for e in val_ex}
    test_pids = {e.policy_id for e in test_ex}
    if not (train_pids.isdisjoint(test_pids) and val_pids.isdisjoint(test_pids)):
        raise ValueError("Document-level leakage detected between splits!")

    return taxonomy, train_ex, val_ex, test_ex


def build_synthetic_demo_benchmark(
    num_policies: int = 18,
    clauses_per_policy: int = 4,
    seed: int = 42,
) -> Tuple[TaxonomyBundle, List[ClauseExample], List[ClauseExample], List[ClauseExample]]:
    """Create a realistic synthetic 3-level GDPR-style privacy corpus for smoke testing."""
    rng = random.Random(seed)
    label_names = [
        # Level 1 (4 chapters)
        "First-Party Collection",
        "Third-Party Sharing",
        "Data Retention & Security",
        "Cross-Border Transfers",
        # Level 2 (6 obligations)
        "Special Category Biometric",
        "Device Identifier Collection",
        "Third-Party Analytics Sharing",
        "Third-Party Opt-Out Disclaimer",
        "Specified Retention & Encryption",
        "Transfer Safeguard Mechanism",
        # Level 3 (8 leaf provisions)
        "Biometric Voiceprint & Faceprint Collection",
        "Biometric Identifier Transfer",
        "Cookie & Device ID Tracking",
        "Automated Behavioral Profiling",
        "Ad-Sale Opt-Out Disclaimer",
        "Fixed Retention Window",
        "Encryption-in-Transit",
        "EU Art. 46 Standard Contractual Clauses",
    ]
    label_levels = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]
    tax_edges = [
        (0, 4), (0, 5),
        (1, 6), (1, 7),
        (2, 8),
        (3, 9),
        (4, 10), (4, 11),
        (5, 12),
        (6, 13), (6, 11),
        (7, 14),
        (8, 15), (8, 16),
        (9, 17),
    ]
    taxonomy = TaxonomyBundle(
        label_names=label_names,
        label_descriptions=[f"Statutory privacy provision governing {n.lower()}." for n in label_names],
        label_levels=label_levels,
        tax_edges=tax_edges,
    )

    templates: List[Tuple[str, List[int]]] = [
        (
            "We collect biometric data including faceprint and voiceprint during onboarding. "
            "Such templates are transmitted to fraud-analytics partners for risk profiling.",
            [10, 11, 13],
        ),
        (
            "We do not sell personal contact records to ad brokers; however, encrypted account logs "
            "are replicated to US servers under EU Standard Contractual Clauses.",
            [14, 16, 17],
        ),
        (
            "Our application collects device identifiers and cookies for targeted advertising "
            "and behavioral profiling with analytics partner services.",
            [12, 13],
        ),
        (
            "Account logs are deleted within 90 days of closure, and all personal data is protected "
            "with encryption during transit and storage.",
            [15, 16],
        ),
        (
            "We collect personal information such as device identifiers and share this data with "
            "third-party analytics partners for service delivery.",
            [12, 6],
        ),
        (
            "Biometric data like facial geometry is collected strictly for identity verification "
            "and retained for a fixed 30-day period.",
            [10, 15],
        ),
    ]

    L = taxonomy.num_labels
    all_examples: List[ClauseExample] = []
    for p_idx in range(num_policies):
        pid = f"policy_{p_idx:03d}"
        for c_idx in range(clauses_per_policy):
            text, leaf_ids = rng.choice(templates)
            y = np.zeros(L, dtype=np.float32)
            for lid in leaf_ids:
                y[lid] = 1.0
            y = enforce_ancestral_closure(y, tax_edges)
            all_examples.append(ClauseExample(pid, c_idx, text, y))

    train_ex, val_ex, test_ex = strict_document_level_split(all_examples, seed=seed)
    return taxonomy, train_ex, val_ex, test_ex


class PrivacyPolicyDataset(Dataset):
    """PyTorch Dataset returning tokenized clauses, multi-label targets, LSKG, and local sub-tree masks."""

    def __init__(
        self,
        examples: Sequence[ClauseExample],
        taxonomy: TaxonomyBundle,
        tokenizer: Any,
        lskg_pipeline: LSKGPipeline,
        coding_tree: CodingTree,
        max_clause_len: int = 256,
        max_kg_token_len: int = 12,
    ) -> None:
        self.examples = list(examples)
        self.taxonomy = taxonomy
        self.tokenizer = tokenizer
        self.lskg_pipeline = lskg_pipeline
        self.coding_tree = coding_tree
        self.max_clause_len = max_clause_len
        self.max_kg_token_len = max_kg_token_len
        self._is_simple = isinstance(tokenizer, SimpleHashTokenizer)

        # Stage 1 offline LSKG preparation (Algorithm 1 Lines 2-5)
        for ex in self.examples:
            if ex.lskg is None:
                _, _, toks = self._encode_text(ex.text, self.max_clause_len)
                ex.lskg = self.lskg_pipeline.build_graph(
                    ex.text, tokens=toks, label_names=taxonomy.label_names
                )

    def _encode_text(self, text: str, max_len: int) -> Tuple[List[int], List[int], List[str]]:
        if self._is_simple:
            return self.tokenizer.encode(text, max_length=max_len)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            return_attention_mask=True,
        )
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        toks = self.tokenizer.convert_ids_to_tokens(ids)
        return ids, mask, toks

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        input_ids, attn_mask, _ = self._encode_text(ex.text, self.max_clause_len)
        graph = ex.lskg
        assert graph is not None

        kg_ids = []
        kg_masks = []
        for node in graph.nodes:
            n_ids, n_mask, _ = self._encode_text(node.surface, self.max_kg_token_len)
            kg_ids.append(n_ids)
            kg_masks.append(n_mask)

        if graph.edges:
            edge_index = torch.tensor(
                [[e.src for e in graph.edges], [e.dst for e in graph.edges]],
                dtype=torch.long,
            )
            edge_type = torch.tensor([e.rel_id for e in graph.edges], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_type = torch.zeros((0,), dtype=torch.long)

        # Build local sub-tree active node mask T_{loc, i} subseteq T*
        active_labels = np.where(ex.labels > 0.5)[0].tolist()
        retained_nodes = self.coding_tree.extract_local_subtree_mask(active_labels)
        tree_mask = torch.zeros(len(self.coding_tree.nodes), dtype=torch.float32)
        for nid in retained_nodes:
            tree_mask[nid] = 1.0

        return {
            "policy_id": ex.policy_id,
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "labels": torch.tensor(ex.labels, dtype=torch.float32),
            "kg_node_ids": kg_ids,
            "kg_node_masks": kg_masks,
            "kg_edge_index": edge_index,
            "kg_edge_type": edge_type,
            "token_to_nodes": graph.token_to_nodes,
            "label_to_nodes": graph.label_to_nodes,
            "local_subtree_mask": tree_mask,
        }


def make_collate_fn(num_labels: int, pad_id: int = 0) -> Callable[[List[Dict[str, Any]]], Dict[str, Any]]:
    """Create a dynamic-padding collate function for LegalSem-HML mini-batches."""

    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        max_s = max(len(item["input_ids"]) for item in batch)
        max_n = max(len(item["kg_node_ids"]) for item in batch)
        max_kg_s = max(len(ids) for item in batch for ids in item["kg_node_ids"])

        input_ids = torch.full((B, max_s), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_s), dtype=torch.long)
        labels = torch.stack([item["labels"] for item in batch], dim=0)
        local_subtree_masks = torch.stack([item["local_subtree_mask"] for item in batch], dim=0)

        kg_node_input_ids = torch.full((B, max_n, max_kg_s), pad_id, dtype=torch.long)
        kg_node_attention_mask = torch.zeros((B, max_n, max_kg_s), dtype=torch.long)
        token_kg_mask = torch.zeros((B, max_s, max_n), dtype=torch.bool)
        label_kg_mask = torch.zeros((B, num_labels, max_n), dtype=torch.bool)

        kg_edge_index: List[torch.Tensor] = []
        kg_edge_type: List[torch.Tensor] = []
        kg_node_counts: List[int] = []

        for b, item in enumerate(batch):
            s_len = len(item["input_ids"])
            input_ids[b, :s_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[b, :s_len] = torch.tensor(item["attention_mask"], dtype=torch.long)

            n_nodes = len(item["kg_node_ids"])
            kg_node_counts.append(n_nodes)
            for n_idx in range(n_nodes):
                n_len = len(item["kg_node_ids"][n_idx])
                kg_node_input_ids[b, n_idx, :n_len] = torch.tensor(
                    item["kg_node_ids"][n_idx], dtype=torch.long
                )
                kg_node_attention_mask[b, n_idx, :n_len] = torch.tensor(
                    item["kg_node_masks"][n_idx], dtype=torch.long
                )

            for t_idx, n_list in item["token_to_nodes"].items():
                if 0 <= t_idx < max_s:
                    for nid in n_list:
                        if 0 <= nid < max_n:
                            token_kg_mask[b, t_idx, nid] = True

            for l_idx, n_list in item["label_to_nodes"].items():
                if 0 <= l_idx < num_labels:
                    for nid in n_list:
                        if 0 <= nid < max_n:
                            label_kg_mask[b, l_idx, nid] = True

            kg_edge_index.append(item["kg_edge_index"])
            kg_edge_type.append(item["kg_edge_type"])

        return {
            "policy_ids": [item["policy_id"] for item in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "kg_node_input_ids": kg_node_input_ids,
            "kg_node_attention_mask": kg_node_attention_mask,
            "kg_edge_index": kg_edge_index,
            "kg_edge_type": kg_edge_type,
            "kg_node_counts": kg_node_counts,
            "token_kg_mask": token_kg_mask,
            "label_kg_mask": label_kg_mask,
            "local_subtree_masks": local_subtree_masks,
        }

    return collate


def encode_label_descriptors(
    taxonomy: TaxonomyBundle,
    tokenizer: Any,
    max_len: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize all L statutory label descriptions for shared Legal-BERT encoding."""
    is_simple = isinstance(tokenizer, SimpleHashTokenizer)
    encoded_ids: List[List[int]] = []
    encoded_masks: List[List[int]] = []
    for name, desc in zip(taxonomy.label_names, taxonomy.label_descriptions):
        text = f"{name}: {desc}"
        if is_simple:
            ids, mask, _ = tokenizer.encode(text, max_length=max_len)
        else:
            enc = tokenizer(text, truncation=True, max_length=max_len, return_attention_mask=True)
            ids, mask = enc["input_ids"], enc["attention_mask"]
        encoded_ids.append(ids)
        encoded_masks.append(mask)

    L = len(encoded_ids)
    max_s = max(len(x) for x in encoded_ids)
    pad_id = 0 if is_simple else (tokenizer.pad_token_id or 0)
    ids_t = torch.full((L, max_s), pad_id, dtype=torch.long)
    mask_t = torch.zeros((L, max_s), dtype=torch.long)
    for i in range(L):
        ids_t[i, : len(encoded_ids[i])] = torch.tensor(encoded_ids[i], dtype=torch.long)
        mask_t[i, : len(encoded_masks[i])] = torch.tensor(encoded_masks[i], dtype=torch.long)
    return ids_t, mask_t
