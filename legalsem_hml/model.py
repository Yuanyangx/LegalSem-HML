"""End-to-End LegalSem-HML Model Architecture (Figure 1 & Algorithm 1)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import LegalSemConfig
from .lgha import CrossAttBlock, HierFCHead, HierarchicalDiscriminator
from .lskg import DualChannelGatedFusion, LegalRGCN
from .sehe import CodingTree, RawDAGGCN, SEGCN


class LightweightTextEncoder(nn.Module):
    """Offline lightweight Transformer encoder mirroring Legal-BERT's I/O contract.

    Used only when ``use_lightweight_encoder=True`` (e.g., ``--demo`` or unit tests)
    so reviewers can run end-to-end verification without downloading 440 MB checkpoints.
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        hidden_dim: int = 128,
        max_len: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.tok_emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len + 4, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(2, min(8, hidden_dim // 32)),
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        pos = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, S)
        x = self.tok_emb(input_ids.clamp(min=0, max=self.tok_emb.num_embeddings - 1)) + self.pos_emb(
            pos.clamp(max=self.pos_emb.num_embeddings - 1)
        )
        key_padding_mask = (~attention_mask.bool()) if attention_mask is not None else None
        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return self.norm(out)


class SharedLegalBERTEncoder(nn.Module):
    """Shared Legal-BERT backbone encoding clauses (Eq. 1), labels, and LSKG nodes."""

    def __init__(self, config: LegalSemConfig) -> None:
        super().__init__()
        self.use_lightweight = config.use_lightweight_encoder
        if self.use_lightweight:
            self.backbone = LightweightTextEncoder(
                vocab_size=config.vocab_size,
                hidden_dim=config.hidden_dim,
                max_len=config.max_clause_len,
                num_layers=min(2, config.num_encoder_layers),
                dropout=config.dropout,
            )
            self.hidden_dim = config.hidden_dim
        else:
            from transformers import AutoModel  # type: ignore

            self.backbone = AutoModel.from_pretrained(config.backbone_name)
            self.hidden_dim = int(self.backbone.config.hidden_size)

    def encode_sequence(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute [H^{(cls)}; H^{(w)}] via Equation (1)."""
        if self.use_lightweight:
            hidden = self.backbone(input_ids, attention_mask=attention_mask)
        else:
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state
        H_cls = hidden[:, 0, :]  # [CLS] summary vector
        H_w = hidden  # Token-level hidden state matrix
        return H_cls, H_w

    def encode_mean_pool(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode label descriptors h_l or LSKG surface forms z^{(0)} via mean pooling."""
        _, hidden = self.encode_sequence(input_ids, attention_mask)
        mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (hidden * mask).sum(dim=1) / denom


class LegalSemHML(nn.Module):
    """Full LegalSem-HML Framework (Figure 1 & Algorithm 1).

    Unifies:
      - Stage a: Shared Legal-BERT encoding of clauses and statutory label descriptors
      - Stage b: Dual-channel LSKG R-GCN encoding and gated residual fusion
      - Stage c: SEHE structural-entropy coding-tree propagation via Global SE-GCN
      - Stage d: CrossAtt clause-label refinement, Hier-FC decoding, and training-only
                 LGHA (Local SE-GCN + Hierarchical Discriminator D_hier)
    """

    def __init__(
        self,
        config: LegalSemConfig,
        coding_tree: CodingTree,
        tax_edges: Sequence[Tuple[int, int]],
    ) -> None:
        super().__init__()
        self.config = config
        self.coding_tree = coding_tree
        self.tax_edges = list(tax_edges)
        self.deployment_mode = False

        # Stage a: Shared Legal-BERT encoder
        self.encoder = SharedLegalBERTEncoder(config)
        d = self.encoder.hidden_dim
        self.hidden_dim = d

        # Stage b: LSKG R-GCN & Dual-Channel Gated Residual Fusion
        self.rgcn = LegalRGCN(
            hidden_dim=d,
            num_relations=config.num_relations,
            num_layers=config.num_rgcn_layers,
            dropout=config.dropout,
        )
        self.kg_fusion = DualChannelGatedFusion(
            hidden_dim=d,
            use_clause_kg=config.use_clause_kg,
            use_label_kg=config.use_label_kg,
        )

        # Stage c: Global SE-GCN (or Raw DAG GCN for Variant 6 ablation)
        if config.use_sehe:
            self.global_hierarchy: nn.Module = SEGCN(
                coding_tree=coding_tree,
                hidden_dim=d,
                dropout=config.dropout,
            )
        else:
            self.global_hierarchy = RawDAGGCN(
                num_labels=config.num_labels,
                tax_edges=tax_edges,
                hidden_dim=d,
                dropout=config.dropout,
            )

        # Stage d: Shared CrossAtt & Hier-FC
        self.cross_att = CrossAttBlock(hidden_dim=d, use_crossatt=config.use_crossatt)
        self.hier_fc = HierFCHead(num_labels=config.num_labels, hidden_dim=d)

        # Training-only LGHA oracle branch (detached in Stage 3 deployment)
        if config.use_lgha and config.use_sehe:
            self.local_segcn: Optional[SEGCN] = SEGCN(
                coding_tree=coding_tree,
                hidden_dim=d,
                dropout=config.dropout,
            )
            self.discriminator: Optional[HierarchicalDiscriminator] = HierarchicalDiscriminator(
                hidden_dim=d
            )
        else:
            self.local_segcn = None
            self.discriminator = None

    def detach_training_modules(self) -> int:
        """Algorithm 1 Line 21: Discard Local SE-GCN and D_hier for zero-overhead inference.

        Returns:
            Number of auxiliary training-only parameters removed.
        """
        removed = 0
        if self.local_segcn is not None:
            removed += sum(p.numel() for p in self.local_segcn.parameters())
            self.local_segcn = None
        if self.discriminator is not None:
            removed += sum(p.numel() for p in self.discriminator.parameters())
            self.discriminator = None
        self.deployment_mode = True
        return removed

    def backbone_parameters(self):
        return self.encoder.parameters()

    def discriminator_parameters(self):
        if self.discriminator is None:
            return []
        return self.discriminator.parameters()

    def module_parameters(self):
        """All non-backbone, non-discriminator parameters (graph, attention, classifier)."""
        modules = [self.rgcn, self.kg_fusion, self.global_hierarchy, self.cross_att, self.hier_fc]
        if self.local_segcn is not None:
            modules.append(self.local_segcn)
        for mod in modules:
            yield from mod.parameters()

    def _encode_batched_lskg(
        self,
        kg_node_input_ids: torch.Tensor,
        kg_node_attention_mask: torch.Tensor,
        kg_edge_index: Sequence[torch.Tensor],
        kg_edge_type: Sequence[torch.Tensor],
        kg_node_counts: Sequence[int],
    ) -> torch.Tensor:
        """Encode batched LSKG node forms via Legal-BERT + R-GCN (Equation 2).

        Args:
            kg_node_input_ids: (B, N_max, S_kg)
            kg_node_attention_mask: (B, N_max, S_kg)
            kg_edge_index: list of length B, each (2, E_i)
            kg_edge_type: list of length B, each (E_i,)
            kg_node_counts: list of length B with actual node counts N_i <= N_max

        Returns:
            (B, N_max, d) padded R-GCN node representations z^{(T_kg)}.
        """
        B, N_max, S_kg = kg_node_input_ids.shape
        flat_ids = kg_node_input_ids.reshape(B * N_max, S_kg)
        flat_mask = kg_node_attention_mask.reshape(B * N_max, S_kg)
        z0 = self.encoder.encode_mean_pool(flat_ids, flat_mask).reshape(B, N_max, -1)

        out = torch.zeros_like(z0)
        for b in range(B):
            n_b = kg_node_counts[b]
            if n_b <= 0:
                continue
            z_b = self.rgcn(z0[b, :n_b], kg_edge_index[b], kg_edge_type[b])
            out[b, :n_b] = z_b
        return out

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        label_input_ids: torch.Tensor,
        label_attention_mask: torch.Tensor,
        kg_node_input_ids: torch.Tensor,
        kg_node_attention_mask: torch.Tensor,
        kg_edge_index: Sequence[torch.Tensor],
        kg_edge_type: Sequence[torch.Tensor],
        kg_node_counts: Sequence[int],
        token_kg_mask: torch.Tensor,
        label_kg_mask: torch.Tensor,
        local_subtree_masks: Optional[torch.Tensor] = None,
        return_interpretability: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run LegalSem-HML forward pass (training with LGHA or zero-overhead inference)."""
        # Stage a: Shared Legal-BERT encoding (Equation 1)
        H_cls, H_w = self.encoder.encode_sequence(input_ids, attention_mask)
        h_l = self.encoder.encode_mean_pool(label_input_ids, label_attention_mask)  # (L, d)

        # Stage b: LSKG R-GCN (Eq. 2) + Dual-Channel Extraction (Eq. 3) + Gated Fusion (Eqs. 4-5)
        if self.config.use_clause_kg or self.config.use_label_kg:
            kg_states = self._encode_batched_lskg(
                kg_node_input_ids,
                kg_node_attention_mask,
                kg_edge_index,
                kg_edge_type,
                kg_node_counts,
            )
            E_clause, E_label = self.kg_fusion.extract_dual_embeddings(
                H_w, h_l, kg_states, token_kg_mask, label_kg_mask
            )
            H_w_prime, H_l = self.kg_fusion(H_w, h_l, E_clause, E_label)
        else:
            H_w_prime = H_w
            H_l = h_l.unsqueeze(0).expand(H_w.size(0), -1, -1)

        # Stage c: Global SE-GCN propagation over coding tree T* (Equations 9-10)
        H_l_prime = self.global_hierarchy(H_l)  # (B, L, d)

        # Stage d (Inference Backbone): CrossAtt (Eqs. 11-12) + Hier-FC (Eq. 13)
        R_global, H_w_double, m_i, A_i = self.cross_att(
            H_w_prime, H_l_prime, attention_mask=attention_mask
        )
        H_fuse_global, logits_global, probs_global = self.hier_fc(R_global, H_l_prime, H_cls)

        outputs: Dict[str, torch.Tensor] = {
            "probs": probs_global,
            "logits": logits_global,
            "H_fuse_global": H_fuse_global,
        }

        if return_interpretability:
            outputs["token_salience"] = m_i
            outputs["crossatt_affinity"] = A_i
            outputs["H_w_refined"] = H_w_double

        # Stage d (Training-Only Oracle LGHA Branch, Equation 14)
        if (
            self.training
            and not self.deployment_mode
            and self.local_segcn is not None
            and local_subtree_masks is not None
        ):
            H_l_local = self.local_segcn(H_l, active_node_masks=local_subtree_masks)
            R_local, _, _, _ = self.cross_att(H_w_prime, H_l_local, attention_mask=attention_mask)
            H_fuse_local, logits_local, probs_local = self.hier_fc(R_local, H_l_local, H_cls)
            outputs["probs_local"] = probs_local
            outputs["logits_local"] = logits_local
            outputs["H_fuse_local"] = H_fuse_local

        return outputs
