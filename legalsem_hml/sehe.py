"""Structural-Entropy Hierarchy Encoding (SEHE) and SE-GCN (Section 3.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class CodingTreeNode:
    """Node v in the height-K coding tree T*."""

    node_id: int
    level: int  # 0 = leaf label, 1..K-1 = intermediate community, K = root
    leaves: Set[int] = field(default_factory=set)
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    volume: float = 0.0
    cut: float = 0.0  # g_v: total edge weight leaving partition P(v)


@dataclass
class CodingTree:
    """Height-K Structural-Entropy Coding Tree T* (Section 3.4.1)."""

    num_labels: int
    height: int
    root_id: int
    nodes: Dict[int, CodingTreeNode]
    total_volume: float
    structural_entropy: float

    def level_nodes(self, level: int) -> List[CodingTreeNode]:
        return [n for n in self.nodes.values() if n.level == level]

    def extract_local_subtree_mask(self, active_labels: Sequence[int]) -> Set[int]:
        """Extract active local sub-tree T_{loc, i} subseteq T* (Section 3.5.2).

        Retains all positive leaf nodes Y_i^+, their ancestors up to root l_r^T,
        and their direct children/siblings in T* to preserve local decision margins.
        """
        retained: Set[int] = {self.root_id}
        if not active_labels:
            # Fallback to root + all leaves if sample has zero positive labels
            return set(self.nodes.keys())

        for leaf_id in active_labels:
            if leaf_id not in self.nodes:
                continue
            cur: Optional[int] = leaf_id
            while cur is not None:
                retained.add(cur)
                node = self.nodes[cur]
                # Retain direct children
                for child_id in node.children:
                    retained.add(child_id)
                # Retain direct siblings
                if node.parent is not None:
                    for sib_id in self.nodes[node.parent].children:
                        retained.add(sib_id)
                cur = node.parent
        return retained


class WeightedLabelGraph:
    """Undirected weighted Label Taxonomy Graph G = (L, E_G, w_G) (Equation 6)."""

    def __init__(
        self,
        num_labels: int,
        tax_edges: Sequence[Tuple[int, int]],
        gamma_tax: float = 0.65,
        delta_0: float = 0.15,
    ) -> None:
        self.num_labels = num_labels
        self.tax_edges = list(tax_edges)
        self.gamma_tax = gamma_tax
        self.delta_0 = delta_0

    def build_adjacency(self, train_labels: np.ndarray) -> np.ndarray:
        """Compute symmetric weighted adjacency matrix W_G via Equation (6).

        Args:
            train_labels: (N_train, L) binary training multi-label matrix.

        Returns:
            W_G: (L, L) symmetric non-negative weight matrix.
        """
        L = self.num_labels
        tax_adj = np.zeros((L, L), dtype=np.float64)
        for p, c in self.tax_edges:
            if 0 <= p < L and 0 <= c < L and p != c:
                tax_adj[p, c] = 1.0
                tax_adj[c, p] = 1.0

        # Compute positive PMI strictly on training split
        N = max(1, train_labels.shape[0])
        counts = train_labels.sum(axis=0).astype(np.float64)  # (L,)
        cooc = (train_labels.T @ train_labels).astype(np.float64)  # (L, L)

        p_i = np.clip(counts / N, 1e-12, 1.0)
        p_ij = cooc / N
        denom = np.outer(p_i, p_i)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_pmi = np.where(p_ij > 0, np.log(p_ij / np.clip(denom, 1e-12, None)), 0.0)
        pos_pmi = np.maximum(raw_pmi, 0.0)
        np.fill_diagonal(pos_pmi, 0.0)

        max_pmi = float(pos_pmi.max())
        norm_pmi = pos_pmi / max_pmi if max_pmi > 1e-12 else np.zeros_like(pos_pmi)
        pruned_pmi = np.where(pos_pmi > self.delta_0, norm_pmi, 0.0)

        W_G = self.gamma_tax * tax_adj + (1.0 - self.gamma_tax) * pruned_pmi
        np.fill_diagonal(W_G, 0.0)

        # Ensure every leaf node has positive degree (self-regularized isolation guard)
        degrees = W_G.sum(axis=1)
        isolated = np.where(degrees <= 1e-12)[0]
        if len(isolated) > 0 and L > 1:
            for u in isolated:
                v = (u + 1) % L
                W_G[u, v] = 1e-4
                W_G[v, u] = 1e-4
        return W_G


class StructuralEntropyCodingTree:
    """Polynomial-time greedy structural-entropy minimization (Equations 7-8)."""

    def __init__(self, height: int = 3) -> None:
        if height < 2:
            raise ValueError("Coding tree height K must be >= 2.")
        self.height = height

    @staticmethod
    def compute_partition_stats(
        W: np.ndarray,
        degrees: np.ndarray,
        leaves: Set[int],
    ) -> Tuple[float, float]:
        """Compute (vol(v), g_v) for a partition P(v)."""
        idx = sorted(leaves)
        vol = float(degrees[idx].sum())
        internal_w = float(W[np.ix_(idx, idx)].sum())
        cut = max(0.0, vol - internal_w)
        return vol, cut

    @staticmethod
    def compute_structural_entropy(
        W: np.ndarray,
        nodes: Dict[int, CodingTreeNode],
        root_id: int,
    ) -> float:
        """Compute exact structural entropy H^T(G) via Equation (7)."""
        degrees = W.sum(axis=1)
        vol_G = float(degrees.sum())
        if vol_G <= 1e-12:
            return 0.0
        entropy = 0.0
        for nid, node in nodes.items():
            if nid == root_id or node.parent is None:
                continue
            parent_vol = nodes[node.parent].volume
            if node.volume > 1e-12 and parent_vol > 1e-12 and node.cut > 0:
                entropy -= (node.cut / vol_G) * math.log2(node.volume / parent_vol)
        return float(entropy)

    def _greedy_merge_level(
        self,
        W: np.ndarray,
        degrees: np.ndarray,
        vol_G: float,
        child_groups: List[Set[int]],
        target_groups: int,
    ) -> List[List[int]]:
        """Greedily merge communities maximizing structural entropy reduction Delta H."""
        n = len(child_groups)
        if n <= target_groups:
            return [[i] for i in range(n)]

        # Precompute partition volumes and inter-group edge weights
        active: Dict[int, Set[int]] = {i: set(g) for i, g in enumerate(child_groups)}
        members: Dict[int, List[int]] = {i: [i] for i in range(n)}
        vols: Dict[int, float] = {i: float(degrees[sorted(g)].sum()) for i, g in active.items()}
        cuts: Dict[int, float] = {}
        for i, g in active.items():
            _, cut_i = self.compute_partition_stats(W, degrees, g)
            cuts[i] = cut_i

        # Pairwise edge weight between communities
        pair_w: Dict[Tuple[int, int], float] = {}
        ids = list(active.keys())
        for a_idx in range(len(ids)):
            i = ids[a_idx]
            idx_i = sorted(active[i])
            for b_idx in range(a_idx + 1, len(ids)):
                j = ids[b_idx]
                idx_j = sorted(active[j])
                w_ij = float(W[np.ix_(idx_i, idx_j)].sum())
                if w_ij > 0:
                    pair_w[(i, j)] = w_ij

        next_cid = n
        while len(active) > target_groups:
            best_pair: Optional[Tuple[int, int]] = None
            best_gain = -float("inf")

            # Evaluate candidate pairs with positive affinity first; fallback to smallest-vol pair
            candidates = list(pair_w.keys())
            if not candidates:
                sorted_ids = sorted(active.keys(), key=lambda x: vols[x])
                candidates = [(sorted_ids[0], sorted_ids[1])]

            for i, j in candidates:
                if i not in active or j not in active:
                    continue
                vi, vj = vols[i], vols[j]
                gi, gj = cuts[i], cuts[j]
                wij = pair_w.get((min(i, j), max(i, j)), 0.0)
                v_m = vi + vj
                g_m = max(0.0, gi + gj - 2.0 * wij)
                if vi <= 1e-12 or vj <= 1e-12 or v_m <= 1e-12 or vol_G <= 1e-12:
                    gain = 0.0
                else:
                    # Entropy reduction of introducing merged parent over (i, j)
                    h_before = (
                        -(gi / vol_G) * math.log2(vi / vol_G)
                        - (gj / vol_G) * math.log2(vj / vol_G)
                    )
                    h_after = (
                        -(g_m / vol_G) * math.log2(v_m / vol_G)
                        - (gi / vol_G) * math.log2(vi / v_m)
                        - (gj / vol_G) * math.log2(vj / v_m)
                    )
                    gain = h_before - h_after
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (i, j)

            if best_pair is None:
                break

            i, j = best_pair
            merged_leaves = active[i].union(active[j])
            merged_vol = vols[i] + vols[j]
            wij = pair_w.get((min(i, j), max(i, j)), 0.0)
            merged_cut = max(0.0, cuts[i] + cuts[j] - 2.0 * wij)

            new_id = next_cid
            next_cid += 1
            active[new_id] = merged_leaves
            members[new_id] = members[i] + members[j]
            vols[new_id] = merged_vol
            cuts[new_id] = merged_cut

            # Update pairwise weights
            for other in list(active.keys()):
                if other in (i, j, new_id):
                    continue
                w_io = pair_w.pop((min(i, other), max(i, other)), 0.0)
                w_jo = pair_w.pop((min(j, other), max(j, other)), 0.0)
                w_no = w_io + w_jo
                if w_no > 0:
                    pair_w[(min(new_id, other), max(new_id, other))] = w_no

            pair_w.pop((min(i, j), max(i, j)), None)
            del active[i], active[j], vols[i], vols[j], cuts[i], cuts[j], members[i], members[j]

        return list(members.values())

    def build(self, W_G: np.ndarray) -> CodingTree:
        """Build structural-entropy-minimal coding tree T* of height K."""
        L = W_G.shape[0]
        K = self.height
        degrees = W_G.sum(axis=1)
        vol_G = float(degrees.sum())

        nodes: Dict[int, CodingTreeNode] = {}
        # Level 0: bijective leaf nodes 0..L-1
        for l_idx in range(L):
            vol, cut = self.compute_partition_stats(W_G, degrees, {l_idx})
            nodes[l_idx] = CodingTreeNode(
                node_id=l_idx,
                level=0,
                leaves={l_idx},
                volume=vol,
                cut=cut,
            )

        next_id = L
        current_level_ids = list(range(L))

        # Construct intermediate levels 1 .. K-1 via greedy structural entropy minimization
        for m in range(1, K):
            # Target number of partitions decays geometrically toward root
            ratio = (K - m) / K
            target = max(2, int(round(L ** ratio)))
            target = min(target, max(1, len(current_level_ids) - 1)) if len(current_level_ids) > 1 else 1

            child_groups = [nodes[cid].leaves for cid in current_level_ids]
            merged_clusters = self._greedy_merge_level(W_G, degrees, vol_G, child_groups, target)

            new_level_ids: List[int] = []
            for cluster_indices in merged_clusters:
                child_ids = [current_level_ids[idx] for idx in cluster_indices]
                union_leaves: Set[int] = set()
                for cid in child_ids:
                    union_leaves.update(nodes[cid].leaves)
                vol, cut = self.compute_partition_stats(W_G, degrees, union_leaves)
                nid = next_id
                next_id += 1
                nodes[nid] = CodingTreeNode(
                    node_id=nid,
                    level=m,
                    leaves=union_leaves,
                    children=child_ids,
                    volume=vol,
                    cut=cut,
                )
                for cid in child_ids:
                    nodes[cid].parent = nid
                new_level_ids.append(nid)
            current_level_ids = new_level_ids

        # Level K: Root node l_r^T
        root_id = next_id
        nodes[root_id] = CodingTreeNode(
            node_id=root_id,
            level=K,
            leaves=set(range(L)),
            children=current_level_ids,
            volume=vol_G,
            cut=0.0,
        )
        for cid in current_level_ids:
            nodes[cid].parent = root_id

        se = self.compute_structural_entropy(W_G, nodes, root_id)
        return CodingTree(
            num_labels=L,
            height=K,
            root_id=root_id,
            nodes=nodes,
            total_volume=vol_G,
            structural_entropy=se,
        )


class SEGCN(nn.Module):
    """Structure-Enhanced Graph Convolution over Coding Tree T* (Equations 9-10).

    Performs a bottom-up coarse-graining pass (m=1..K) weighted by vol(u)/vol(v)
    followed by a top-down hierarchical refinement pass (m=K..1).
    """

    def __init__(
        self,
        coding_tree: CodingTree,
        hidden_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.coding_tree = coding_tree
        self.hidden_dim = hidden_dim
        self.height = coding_tree.height
        self.num_nodes = len(coding_tree.nodes)
        self.num_labels = coding_tree.num_labels

        # Bottom-up MLPs for levels m = 1..K (Equation 9)
        self.mlp_up = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(self.height)
            ]
        )
        # Top-down linear projections + LayerNorms for levels m = K..1 (Equation 10)
        self.W_down = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(self.height)]
        )
        self.norm_down = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.height)])

        # Precompute level-by-level volume-weighted aggregation matrices
        self._register_tree_buffers()

    def _register_tree_buffers(self) -> None:
        tree = self.coding_tree
        for m in range(1, self.height + 1):
            parents = sorted(tree.level_nodes(m), key=lambda x: x.node_id)
            children = sorted(tree.level_nodes(m - 1), key=lambda x: x.node_id)
            p_map = {n.node_id: idx for idx, n in enumerate(parents)}
            c_map = {n.node_id: idx for idx, n in enumerate(children)}

            agg_mat = torch.zeros(len(parents), len(children), dtype=torch.float32)
            p_of_c = torch.zeros(len(children), dtype=torch.long)

            for p in parents:
                pi = p_map[p.node_id]
                p_vol = max(p.volume, 1e-12)
                for cid in p.children:
                    ci = c_map[cid]
                    c_vol = tree.nodes[cid].volume
                    agg_mat[pi, ci] = c_vol / p_vol
                    p_of_c[ci] = pi

            self.register_buffer(f"agg_up_{m}", agg_mat)
            self.register_buffer(f"parent_of_child_{m}", p_of_c)
            self.register_buffer(
                f"level_ids_{m}",
                torch.tensor([n.node_id for n in parents], dtype=torch.long),
            )
            if m == 1:
                self.register_buffer(
                    "level_ids_0",
                    torch.tensor([n.node_id for n in children], dtype=torch.long),
                )

    def forward(
        self,
        H_l: torch.Tensor,
        active_node_masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Propagate label embeddings H_l over T* (or local sub-trees T_{loc, i}).

        Args:
            H_l: (B, L, d) or (L, d) knowledge-grounded label features.
            active_node_masks: Optional (B, num_tree_nodes) float mask in {0, 1}
                restricting message passing strictly to clause-specific local
                sub-tree T_{loc, i} during training-time LGHA.

        Returns:
            H_l_prime: (B, L, d) structure-enhanced label prototypes.
        """
        squeezed = False
        if H_l.dim() == 2:
            H_l = H_l.unsqueeze(0)
            squeezed = True

        B = H_l.size(0)
        q_levels: List[torch.Tensor] = [H_l]

        # Bottom-up coarse-graining pass (m = 1 .. K, Equation 9)
        for m in range(1, self.height + 1):
            agg_mat: torch.Tensor = getattr(self, f"agg_up_{m}")  # (P, C)
            q_prev = q_levels[m - 1]  # (B, C, d)
            if active_node_masks is not None:
                c_ids: torch.Tensor = getattr(self, f"level_ids_{m - 1}")
                c_mask = active_node_masks[:, c_ids].unsqueeze(-1)  # (B, C, 1)
                q_prev_masked = q_prev * c_mask
                # Re-normalize volume weights over active children in T_{loc, i}
                w_batch = agg_mat.unsqueeze(0) * c_mask.transpose(1, 2)  # (B, P, C)
                w_sum = w_batch.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                agg = torch.bmm(w_batch / w_sum, q_prev_masked)
            else:
                agg = torch.einsum("pc,bcd->bpd", agg_mat, q_prev)
            q_m = torch.relu(self.mlp_up[m - 1](agg))
            q_levels.append(q_m)

        # Top-down hierarchical refinement pass (m = K .. 1, Equation 10)
        q_tilde = q_levels[self.height]  # (B, 1, d) at root
        for m in range(self.height, 0, -1):
            p_of_c: torch.Tensor = getattr(self, f"parent_of_child_{m}")  # (C,)
            parent_feats = q_tilde[:, p_of_c, :]  # (B, C, d)
            q_child = q_levels[m - 1]
            q_tilde = self.norm_down[m - 1](q_child + self.W_down[m - 1](parent_feats))
            if active_node_masks is not None:
                c_ids = getattr(self, f"level_ids_{m - 1}")
                c_mask = active_node_masks[:, c_ids].unsqueeze(-1)
                # Keep inactive leaves uncorrupted by irrelevant local branches
                q_tilde = c_mask * q_tilde + (1.0 - c_mask) * q_child

        return q_tilde.squeeze(0) if squeezed else q_tilde


class RawDAGGCN(nn.Module):
    """Standard 2-layer GCN over the raw taxonomy DAG (Table 4 Variant 6 ablation)."""

    def __init__(
        self,
        num_labels: int,
        tax_edges: Sequence[Tuple[int, int]],
        hidden_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        adj = torch.eye(num_labels, dtype=torch.float32)
        for p, c in tax_edges:
            if 0 <= p < num_labels and 0 <= c < num_labels:
                adj[p, c] = 1.0
                adj[c, p] = 1.0
        deg_inv_sqrt = adj.sum(dim=-1).pow(-0.5)
        norm_adj = deg_inv_sqrt.unsqueeze(-1) * adj * deg_inv_sqrt.unsqueeze(0)
        self.register_buffer("norm_adj", norm_adj)

        self.gc1 = nn.Linear(hidden_dim, hidden_dim)
        self.gc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        H_l: torch.Tensor,
        active_node_masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del active_node_masks
        h = torch.relu(self.gc1(torch.einsum("ij,bjd->bid", self.norm_adj, H_l)))
        h = self.dropout(h)
        h = self.gc2(torch.einsum("ij,bjd->bid", self.norm_adj, h))
        return self.norm(H_l + h)
