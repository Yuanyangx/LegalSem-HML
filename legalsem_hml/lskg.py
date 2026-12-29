"""Legal Semantic Knowledge Graph (LSKG) pipeline, R-GCN encoder, and Dual-Channel Fusion (Section 3.3.2)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ENTITY_TYPES: Tuple[str, ...] = ("ENTITY", "ACTION", "LEGAL-DATA", "IDENTIFIER")
RELATION_TYPES: Tuple[str, ...] = ("COLLECT", "SUBSUME", "PURPOSE", "COREF", "SHARE")
RELATION_TO_ID: Dict[str, int] = {r: i for i, r in enumerate(RELATION_TYPES)}


# Canonical privacy-law lexicons used for Legal Entity Recognition & Legal Term Normalization
_ENTITY_PATTERNS: Dict[str, List[str]] = {
    "ENTITY": [
        "we", "our company", "controller", "service provider", "third party", "third-party",
        "ad partner", "analytics partner", "fraud-analytics partners", "ad brokers",
        "affiliates", "processors", "advertising partners", "us servers",
    ],
    "ACTION": [
        "collect", "collects", "collected", "share", "shares", "shared", "transmit",
        "transmitted", "transfer", "transferred", "retain", "retained", "delete", "deleted",
        "process", "processed", "sell", "disclose", "replicated", "store", "profiling",
    ],
    "LEGAL-DATA": [
        "personal data", "personal information", "biometric data", "biometric", "faceprint",
        "voiceprint", "voiceprints", "facial geometry", "special category", "health data",
        "geolocation", "location data", "contact records", "account logs", "archival backups",
        "financial data", "children data", "standard contractual clauses", "scc",
    ],
    "IDENTIFIER": [
        "device id", "device identifiers", "cookie", "cookies", "ip address", "mac address",
        "advertising id", "pixel", "beacon", "session identifier",
    ],
}

_SUBSUME_TRIGGERS = (
    r"(?P<hyper>[a-z\-\s]{3,32}?)\s+(?:such as|including|like|e\.g\.,?)\s+(?P<hypos>[^.;:]+)"
)
_PURPOSE_TRIGGERS = (
    r"(?:for|to)\s+(?P<purpose>(?:risk\s+profiling|targeted\s+advertising|behavioral\s+profiling|"
    r"analytics|fraud\s+prevention|marketing|personalization|security|legal\s+compliance|"
    r"service\s+delivery|[a-z]+\s+profiling))"
)
_COREF_ANAPHORS = (
    "this data", "such data", "such templates", "these records", "this information",
    "such information", "the above data", "it", "they",
)
_TERM_NORMALIZATION: Dict[str, str] = {
    "faceprint": "biometric_data",
    "voiceprint": "biometric_data",
    "voiceprints": "biometric_data",
    "facial geometry": "biometric_data",
    "biometric": "biometric_data",
    "biometric data": "biometric_data",
    "device id": "device_identifier",
    "device identifiers": "device_identifier",
    "cookies": "cookie",
    "cookie": "cookie",
    "ad brokers": "third_party_advertising",
    "ad partner": "third_party_advertising",
    "advertising partners": "third_party_advertising",
    "fraud-analytics partners": "third_party_analytics",
    "analytics partner": "third_party_analytics",
    "standard contractual clauses": "cross_border_scc",
    "scc": "cross_border_scc",
    "archival backups": "retention_exception",
    "account logs": "account_log_data",
}


@dataclass
class LSKGNode:
    """Node u in V_lex."""

    node_id: int
    surface: str
    canonical: str
    entity_type: str
    token_indices: List[int] = field(default_factory=list)


@dataclass
class LSKGEdge:
    """Typed directed edge (u, r, v) in E_lex."""

    src: int
    dst: int
    relation: str

    @property
    def rel_id(self) -> int:
        return RELATION_TO_ID[self.relation]


@dataclass
class LSKGGraph:
    """Policy/clause-grounded Legal Semantic Knowledge Graph G_lex = (V_lex, E_lex, R_lex)."""

    nodes: List[LSKGNode] = field(default_factory=list)
    edges: List[LSKGEdge] = field(default_factory=list)
    token_to_nodes: Dict[int, List[int]] = field(default_factory=dict)
    label_to_nodes: Dict[int, List[int]] = field(default_factory=dict)


class LSKGPipeline:
    """Four-stage legal linguistic pipeline constructing G_lex (Section 3.3.2).

    Uses spaCy dependency parsing (nsubj, dobj, prep, pobj) when available and
    falls back cleanly to a deterministic legal lexicon + pattern annotator so
    the pipeline runs cleanly even without downloading external spaCy transformer weights.
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_trf",
        use_coref_subsume: bool = True,
        label_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.use_coref_subsume = use_coref_subsume
        self.label_names = [s.lower() for s in label_names] if label_names is not None else []
        self._nlp = None
        try:
            import spacy  # type: ignore

            self._nlp = spacy.load(spacy_model)
        except Exception:
            self._nlp = None

    @staticmethod
    def normalize_term(surface: str) -> str:
        key = surface.strip().lower()
        if key in _TERM_NORMALIZATION:
            return _TERM_NORMALIZATION[key]
        return re.sub(r"[^a-z0-9]+", "_", key).strip("_") or "legal_concept"

    def _extract_spans(self, text: str, tokens: Sequence[str]) -> List[LSKGNode]:
        lower_text = text.lower()
        lower_tokens = [t.lower().strip(".,;:()\"'") for t in tokens]
        found: Dict[Tuple[str, str], LSKGNode] = {}

        # Stage 1: Legal Entity Recognition (spaCy dependency/NER + privacy lexicon)
        for etype, phrases in _ENTITY_PATTERNS.items():
            for phrase in phrases:
                if re.search(r"\b" + re.escape(phrase) + r"\b", lower_text):
                    canonical = self.normalize_term(phrase)
                    key = (canonical, etype)
                    tok_words = set(re.findall(r"[a-z0-9]+", phrase))
                    tok_idxs = [i for i, tok in enumerate(lower_tokens) if tok in tok_words]
                    if key not in found:
                        found[key] = LSKGNode(
                            node_id=len(found),
                            surface=phrase,
                            canonical=canonical,
                            entity_type=etype,
                            token_indices=tok_idxs,
                        )
                    else:
                        existing = set(found[key].token_indices)
                        found[key].token_indices = sorted(existing.union(tok_idxs))

        if self._nlp is not None:
            doc = self._nlp(text)
            for tok in doc:
                if tok.dep_ in {"nsubj", "dobj", "pobj"} and tok.pos_ in {"NOUN", "PROPN"}:
                    phrase = tok.text.lower()
                    canonical = self.normalize_term(phrase)
                    etype = "ENTITY" if tok.dep_ == "nsubj" else "LEGAL-DATA"
                    key = (canonical, etype)
                    if key not in found:
                        found[key] = LSKGNode(
                            node_id=len(found),
                            surface=phrase,
                            canonical=canonical,
                            entity_type=etype,
                            token_indices=[min(tok.i, max(0, len(tokens) - 1))],
                        )

        # Ensure at least one anchor node for empty/boilerplate clauses
        if not found:
            found[("privacy_clause", "LEGAL-DATA")] = LSKGNode(
                node_id=0,
                surface=text[:40],
                canonical="privacy_clause",
                entity_type="LEGAL-DATA",
                token_indices=[0] if tokens else [],
            )

        nodes = list(found.values())
        for idx, node in enumerate(nodes):
            node.node_id = idx
        return nodes

    def build_graph(
        self,
        clause_text: str,
        tokens: Optional[Sequence[str]] = None,
        label_names: Optional[Sequence[str]] = None,
    ) -> LSKGGraph:
        """Build multi-relational Legal Semantic Knowledge Graph for a clause."""
        tok_list = list(tokens) if tokens is not None else clause_text.split()
        nodes = self._extract_spans(clause_text, tok_list)
        edges: List[LSKGEdge] = []
        edge_set: set[Tuple[int, int, str]] = set()

        def add_edge(src: int, dst: int, rel: str) -> None:
            if src == dst:
                return
            if not self.use_coref_subsume and rel in {"COREF", "SUBSUME"}:
                return
            if (src, dst, rel) not in edge_set:
                edge_set.add((src, dst, rel))
                edges.append(LSKGEdge(src=src, dst=dst, relation=rel))

        entities = [n for n in nodes if n.entity_type == "ENTITY"]
        actions = [n for n in nodes if n.entity_type == "ACTION"]
        data_nodes = [n for n in nodes if n.entity_type in {"LEGAL-DATA", "IDENTIFIER"}]
        lower_text = clause_text.lower()

        # 1. COLLECT & SHARE annotators
        has_collect = any(w in lower_text for w in ("collect", "obtain", "gather", "record"))
        has_share = any(
            w in lower_text for w in ("share", "transmit", "transfer", "disclose", "sell", "replicated")
        )
        is_negated_share = bool(re.search(r"\b(?:do\s+not|never|not)\s+(?:sell|share|disclose)\b", lower_text))

        for ent in entities:
            for dn in data_nodes:
                if has_collect:
                    add_edge(ent.node_id, dn.node_id, "COLLECT")
                if has_share and not is_negated_share:
                    add_edge(ent.node_id, dn.node_id, "SHARE")

        # 2. PURPOSE annotator
        for m in re.finditer(_PURPOSE_TRIGGERS, lower_text):
            purpose_surface = m.group("purpose").strip()
            p_canonical = f"purpose_{self.normalize_term(purpose_surface)}"
            p_node = LSKGNode(
                node_id=len(nodes),
                surface=purpose_surface,
                canonical=p_canonical,
                entity_type="ACTION",
                token_indices=[
                    i
                    for i, t in enumerate(tok_list)
                    if t.lower().strip(".,;:") in purpose_surface.split()
                ],
            )
            nodes.append(p_node)
            for dn in data_nodes:
                add_edge(dn.node_id, p_node.node_id, "PURPOSE")
            for act in actions:
                add_edge(act.node_id, p_node.node_id, "PURPOSE")

        # 3. SUBSUME annotator (hypernym -> hyponym)
        if self.use_coref_subsume:
            for m in re.finditer(_SUBSUME_TRIGGERS, lower_text):
                hyper = m.group("hyper").strip()
                hypos = m.group("hypos").strip()
                hyper_matches = [n for n in data_nodes if n.surface in hyper or hyper in n.surface]
                hypo_matches = [n for n in data_nodes if n.surface in hypos]
                for hn in hyper_matches:
                    for cn in hypo_matches:
                        add_edge(hn.node_id, cn.node_id, "SUBSUME")
            # Built-in statutory biometric subsumption (e.g., faceprint/voiceprint -> biometric_data)
            bio_nodes = [n for n in data_nodes if n.canonical == "biometric_data"]
            if len(bio_nodes) >= 2:
                for other in bio_nodes[1:]:
                    add_edge(bio_nodes[0].node_id, other.node_id, "SUBSUME")

        # 4. COREF annotator (cross-sentence anaphora propagation)
        if self.use_coref_subsume and data_nodes:
            for anaphor in _COREF_ANAPHORS:
                if re.search(r"\b" + re.escape(anaphor) + r"\b", lower_text):
                    a_tokens = [
                        i
                        for i, t in enumerate(tok_list)
                        if t.lower().strip(".,;:") in anaphor.split()
                    ]
                    a_node = LSKGNode(
                        node_id=len(nodes),
                        surface=anaphor,
                        canonical=f"coref_{self.normalize_term(anaphor)}",
                        entity_type="LEGAL-DATA",
                        token_indices=a_tokens,
                    )
                    nodes.append(a_node)
                    # Link anaphor to antecedent data nodes
                    for ant in data_nodes:
                        add_edge(a_node.node_id, ant.node_id, "COREF")
                        # Propagate antecedent token anchors for Equation (3)
                        for t_idx in a_tokens:
                            if t_idx not in ant.token_indices:
                                ant.token_indices.append(t_idx)

        # Build token -> node mapping M(w_{i,s})
        token_to_nodes: Dict[int, List[int]] = {}
        for node in nodes:
            for t_idx in node.token_indices:
                token_to_nodes.setdefault(t_idx, []).append(node.node_id)

        # Build label -> node mapping A(l_j) by canonical token overlap
        labels = [s.lower() for s in label_names] if label_names is not None else self.label_names
        label_to_nodes: Dict[int, List[int]] = {}
        for l_idx, lname in enumerate(labels):
            l_words = set(re.findall(r"[a-z0-9]+", lname))
            matched = []
            for node in nodes:
                n_words = set(re.findall(r"[a-z0-9]+", node.canonical.replace("_", " ") + " " + node.surface))
                if l_words.intersection(n_words):
                    matched.append(node.node_id)
            if matched:
                label_to_nodes[l_idx] = matched

        return LSKGGraph(
            nodes=nodes,
            edges=edges,
            token_to_nodes=token_to_nodes,
            label_to_nodes=label_to_nodes,
        )


class LegalRGCN(nn.Module):
    """Multi-relational Graph Neural Encoder over G_lex (Equation 2).

    z_u^{(t+1)} = GELU(W_0 z_u^{(t)} + sum_{r in R_lex} (1 / |N_r(u)|) sum_{v in N_r(u)} W_r z_v^{(t)})
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_relations: int = 5,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.num_layers = num_layers

        self.self_loops = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=True) for _ in range(num_layers)]
        )
        self.rel_weights = nn.ModuleList(
            [
                nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_relations)])
                for _ in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """Run T_kg relational message-passing layers.

        Args:
            node_features: (N, d) initial LSKG node embeddings z^{(0)}.
            edge_index: (2, E) directed edges [src; dst].
            edge_type: (E,) integer relation IDs in [0, num_relations - 1].

        Returns:
            (N, d) updated LSKG node embeddings z^{(T_kg)}.
        """
        num_nodes = node_features.size(0)
        z = node_features
        if num_nodes == 0:
            return z

        for layer in range(self.num_layers):
            out = self.self_loops[layer](z)
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                for r in range(self.num_relations):
                    mask = edge_type == r
                    if not torch.any(mask):
                        continue
                    r_src = src[mask]
                    r_dst = dst[mask]
                    msg = self.rel_weights[layer][r](z[r_src])
                    agg = torch.zeros_like(out)
                    agg.index_add_(0, r_dst, msg)
                    deg = torch.zeros(num_nodes, device=z.device, dtype=z.dtype)
                    deg.index_add_(0, r_dst, torch.ones_like(r_dst, dtype=z.dtype))
                    out = out + agg / deg.clamp(min=1.0).unsqueeze(-1)
            z = self.dropout(self.act(out))
        return z


class DualChannelGatedFusion(nn.Module):
    """Dual-channel semantic extraction (Eq. 3) and gated residual fusion (Eqs. 4-5)."""

    def __init__(
        self,
        hidden_dim: int = 768,
        use_clause_kg: bool = True,
        use_label_kg: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_clause_kg = use_clause_kg
        self.use_label_kg = use_label_kg

        # Attention projections for alpha_{s,u} and beta_{j,u} in Equation (3)
        self.clause_attn_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.label_attn_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Clause-channel gated residual fusion (Equation 4)
        self.W_g = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U_w = nn.Linear(2 * hidden_dim, hidden_dim, bias=True)
        self.norm_w = nn.LayerNorm(hidden_dim)

        # Label-channel gated residual fusion (Equation 5)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U_l = nn.Linear(2 * hidden_dim, hidden_dim, bias=True)
        self.norm_l = nn.LayerNorm(hidden_dim)

    def extract_dual_embeddings(
        self,
        token_states: torch.Tensor,
        label_states: torch.Tensor,
        kg_node_states: torch.Tensor,
        token_kg_mask: torch.Tensor,
        label_kg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (E_i^g, E_l) via normalized semantic attention weights (Equation 3).

        Args:
            token_states: (B, S, d) Legal-BERT token representations H_i^{(w)}.
            label_states: (L, d) initial Legal-BERT label representations h_l.
            kg_node_states: (B, N, d) R-GCN node states z^{(T_kg)}.
            token_kg_mask: (B, S, N) boolean mask indicating u in M(w_{i,s}).
            label_kg_mask: (B, L, N) boolean mask indicating u in A(l_j).

        Returns:
            E_clause: (B, S, d), E_label: (B, L, d).
        """
        scale = self.hidden_dim ** 0.5
        # Clause token -> LSKG node attention alpha_{s,u}
        q_w = self.clause_attn_proj(token_states)  # (B, S, d)
        scores_w = torch.bmm(q_w, kg_node_states.transpose(1, 2)) / scale  # (B, S, N)
        has_w_anchor = token_kg_mask.any(dim=-1, keepdim=True)  # (B, S, 1)
        masked_scores_w = scores_w.masked_fill(~token_kg_mask, -1e9)
        alpha = F.softmax(masked_scores_w, dim=-1) * has_w_anchor.to(token_states.dtype)
        E_clause = torch.bmm(alpha, kg_node_states)  # (B, S, d)

        # Label prototype -> LSKG node attention beta_{j,u}
        B = token_states.size(0)
        q_l = self.label_attn_proj(label_states).unsqueeze(0).expand(B, -1, -1)  # (B, L, d)
        scores_l = torch.bmm(q_l, kg_node_states.transpose(1, 2)) / scale  # (B, L, N)
        has_l_anchor = label_kg_mask.any(dim=-1, keepdim=True)  # (B, L, 1)
        masked_scores_l = scores_l.masked_fill(~label_kg_mask, -1e9)
        beta = F.softmax(masked_scores_l, dim=-1) * has_l_anchor.to(label_states.dtype)
        E_label = torch.bmm(beta, kg_node_states)  # (B, L, d)

        return E_clause, E_label

    def forward(
        self,
        H_w: torch.Tensor,
        h_l: torch.Tensor,
        E_clause: torch.Tensor,
        E_label: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply gated residual fusion in clause and label channels (Equations 4-5)."""
        B = H_w.size(0)
        if self.use_clause_kg:
            G_w = torch.sigmoid(self.U_w(torch.cat([H_w, E_clause], dim=-1)))
            H_w_prime = self.norm_w(H_w + G_w * self.W_g(E_clause))
        else:
            H_w_prime = H_w

        h_l_batch = h_l.unsqueeze(0).expand(B, -1, -1) if h_l.dim() == 2 else h_l
        if self.use_label_kg:
            G_l = torch.sigmoid(self.U_l(torch.cat([h_l_batch, E_label], dim=-1)))
            H_l = self.norm_l(h_l_batch + G_l * self.W_e(E_label))
        else:
            H_l = h_l_batch

        return H_w_prime, H_l
