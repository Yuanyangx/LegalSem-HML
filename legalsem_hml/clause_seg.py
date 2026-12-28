"""Structure-Preserving Policy Clause Segmentation (ClauseSeg, Section 3.3.1)."""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np


_SECTION_RE = re.compile(r"^(?:#{1,4}\s+|\d+(?:\.\d+)*\.?\s+[A-Z]|[A-Z][A-Z\s,&/\-]{3,}$)")
_ENUM_RE = re.compile(r"^(?:[-*\u2022\u2023\u25E6]|(?:\(?[a-zA-Z0-9]{1,3}[\.\)]))[\s]+(.+)$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+(?=[A-Z\"(])")


@dataclass
class HierarchyNode:
    """Node in the parsed policy structural hierarchy tree."""

    node_type: str  # [SECTION], [CLAUSE], [SUB-CLAUSE], [ENUM-ITEM]
    text: str
    heading: str = ""
    parent_predicate: str = ""


@dataclass
class ClauseSegment:
    """A discourse-coherent privacy policy clause segment c_i^k."""

    policy_id: str
    segment_idx: int
    text: str
    section_heading: str = ""
    node_types: List[str] = field(default_factory=list)
    token_count: int = 0


def _bag_of_words_embedding(text: str, dim: int = 128) -> np.ndarray:
    """Deterministic lightweight text vector used when no neural embedder is passed."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        idx = zlib.crc32(tok.encode("utf-8")) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class ClauseSeg:
    """Structure-preserving privacy policy clause segmenter (Section 3.3.1).

    Parses policy documents into [SECTION], [CLAUSE], [SUB-CLAUSE], and
    [ENUM-ITEM] nodes, propagates parent headings and introductory predicates to
    enumerated items, and merges adjacent micro-sentences whose Legal-BERT cosine
    similarity exceeds ``tau_seg`` within maximum length ``max_clause_len``.
    """

    def __init__(
        self,
        max_clause_len: int = 256,
        tau_seg: float = 0.72,
        structure_preserving: bool = True,
        embed_fn: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
    ) -> None:
        self.max_clause_len = max_clause_len
        self.tau_seg = tau_seg
        self.structure_preserving = structure_preserving
        self.embed_fn = embed_fn

    def parse_hierarchy(self, policy_text: str) -> List[HierarchyNode]:
        """Parse raw policy prose into typed structural hierarchy nodes."""
        nodes: List[HierarchyNode] = []
        current_heading = ""
        current_predicate = ""

        for raw_line in policy_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            enum_match = _ENUM_RE.match(line)
            if enum_match:
                item_body = enum_match.group(1).strip()
                nodes.append(
                    HierarchyNode(
                        node_type="[ENUM-ITEM]",
                        text=item_body,
                        heading=current_heading,
                        parent_predicate=current_predicate,
                    )
                )
                continue

            if _SECTION_RE.match(line) and len(line.split()) <= 16 and not line.endswith("."):
                current_heading = re.sub(r"^#{1,4}\s+", "", line).strip()
                current_predicate = ""
                nodes.append(
                    HierarchyNode(
                        node_type="[SECTION]",
                        text=current_heading,
                        heading=current_heading,
                    )
                )
                continue

            # Regular paragraph: detect governing introductory predicate ending in ':'
            if line.endswith(":"):
                current_predicate = line
                nodes.append(
                    HierarchyNode(
                        node_type="[CLAUSE]",
                        text=line,
                        heading=current_heading,
                        parent_predicate="",
                    )
                )
            else:
                sentences = _SENT_SPLIT_RE.split(line)
                for idx, sent in enumerate(sentences):
                    sent = sent.strip()
                    if not sent:
                        continue
                    ntype = "[CLAUSE]" if idx == 0 else "[SUB-CLAUSE]"
                    if sent.endswith(":"):
                        current_predicate = sent
                    nodes.append(
                        HierarchyNode(
                            node_type=ntype,
                            text=sent,
                            heading=current_heading,
                            parent_predicate="",
                        )
                    )
        return nodes

    def _encode_units(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 128), dtype=np.float32)
        if self.embed_fn is not None:
            embs = np.asarray(self.embed_fn(texts), dtype=np.float32)
            return embs
        return np.stack([_bag_of_words_embedding(t) for t in texts], axis=0)

    def _fixed_window_segment(self, policy_id: str, policy_text: str) -> List[ClauseSegment]:
        """Fixed-length sliding window baseline (Table 4 Variant 1 ablation)."""
        words = policy_text.split()
        if not words:
            return []
        segments: List[ClauseSegment] = []
        step = max(1, self.max_clause_len)
        for seg_idx, start in enumerate(range(0, len(words), step)):
            chunk = words[start : start + self.max_clause_len]
            segments.append(
                ClauseSegment(
                    policy_id=policy_id,
                    segment_idx=seg_idx,
                    text=" ".join(chunk),
                    node_types=["[FIXED-WINDOW]"],
                    token_count=len(chunk),
                )
            )
        return segments

    def segment(self, policy_id: str, policy_text: str) -> List[ClauseSegment]:
        """Partition policy document P_i into discourse-coherent segments {c_i^1..c_i^n}."""
        if not self.structure_preserving:
            return self._fixed_window_segment(policy_id, policy_text)

        nodes = self.parse_hierarchy(policy_text)
        # Filter section-only headers while preserving heading & predicate inheritance
        units: List[HierarchyNode] = []
        for node in nodes:
            if node.node_type == "[SECTION]":
                continue
            if node.node_type == "[ENUM-ITEM]":
                prefix_parts = [p for p in (node.heading, node.parent_predicate) if p]
                enriched = " ".join(prefix_parts + [node.text]) if prefix_parts else node.text
                units.append(
                    HierarchyNode(
                        node_type="[ENUM-ITEM]",
                        text=enriched,
                        heading=node.heading,
                        parent_predicate=node.parent_predicate,
                    )
                )
            else:
                units.append(node)

        if not units:
            return self._fixed_window_segment(policy_id, policy_text)

        embeddings = self._encode_units([u.text for u in units])
        segments: List[ClauseSegment] = []

        cur_texts: List[str] = [units[0].text]
        cur_types: List[str] = [units[0].node_type]
        cur_heading: str = units[0].heading
        cur_tokens: int = len(units[0].text.split())
        prev_emb = embeddings[0]

        for idx in range(1, len(units)):
            unit = units[idx]
            unit_tokens = len(unit.text.split())
            sim = _cosine_similarity(prev_emb, embeddings[idx])
            same_section = unit.heading == cur_heading

            if same_section and sim >= self.tau_seg and (cur_tokens + unit_tokens) <= self.max_clause_len:
                cur_texts.append(unit.text)
                cur_types.append(unit.node_type)
                cur_tokens += unit_tokens
                prev_emb = 0.5 * (prev_emb + embeddings[idx])
            else:
                segments.append(
                    ClauseSegment(
                        policy_id=policy_id,
                        segment_idx=len(segments),
                        text=" ".join(cur_texts),
                        section_heading=cur_heading,
                        node_types=cur_types,
                        token_count=cur_tokens,
                    )
                )
                cur_texts = [unit.text]
                cur_types = [unit.node_type]
                cur_heading = unit.heading
                cur_tokens = unit_tokens
                prev_emb = embeddings[idx]

        segments.append(
            ClauseSegment(
                policy_id=policy_id,
                segment_idx=len(segments),
                text=" ".join(cur_texts),
                section_heading=cur_heading,
                node_types=cur_types,
                token_count=cur_tokens,
            )
        )

        # Enforce strict B_max token bound if any single clause exceeded B_max
        bounded: List[ClauseSegment] = []
        for seg in segments:
            words = seg.text.split()
            if len(words) <= self.max_clause_len:
                seg.segment_idx = len(bounded)
                seg.token_count = len(words)
                bounded.append(seg)
            else:
                n_chunks = int(math.ceil(len(words) / self.max_clause_len))
                for c in range(n_chunks):
                    chunk = words[c * self.max_clause_len : (c + 1) * self.max_clause_len]
                    bounded.append(
                        ClauseSegment(
                            policy_id=policy_id,
                            segment_idx=len(bounded),
                            text=" ".join(chunk),
                            section_heading=seg.section_heading,
                            node_types=list(seg.node_types),
                            token_count=len(chunk),
                        )
                    )
        return bounded
