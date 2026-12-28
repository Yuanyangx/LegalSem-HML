"""Clause-Label Cross-Attention (CrossAtt), Hier-FC, and LGHA Discriminator (Section 3.5)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class CrossAttBlock(nn.Module):
    """Fine-Grained Clause-Label Cross-Attention (Equations 11-12).

    Computes token-to-label affinity A_i, max-pooled salience gating vector m_i,
    refined token states H_i^{(w)''} = (1 + S * m_{i,s}) H_{i,s}^{(w)'}, and
    label-specific clause readout R_i = Softmax_seq(A_i^T) H_i^{(w)''}.
    """

    def __init__(self, hidden_dim: int = 768, use_crossatt: bool = True) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_crossatt = use_crossatt
        self.W_Q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_K = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        H_w_prime: torch.Tensor,
        H_l_prime: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute CrossAtt refinement and label-specific clause readout.

        Args:
            H_w_prime: (B, S, d) LSKG-grounded token states.
            H_l_prime: (B, L, d) SEHE-encoded label prototypes.
            attention_mask: Optional (B, S) binary mask (1=valid token, 0=pad).

        Returns:
            R_i: (B, L, d) label-specific clause readout.
            H_w_double: (B, S, d) salience-gated token states.
            m_i: (B, S) token-level regulatory salience gating vector.
            A_i: (B, S, L) token-to-label affinity matrix (for interpretability).
        """
        B, S, d = H_w_prime.shape
        L = H_l_prime.size(1)

        if not self.use_crossatt:
            # Table 4 Variant (8): Mean Token Pooling Only
            if attention_mask is not None:
                mask_f = attention_mask.to(H_w_prime.dtype).unsqueeze(-1)
                denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                pooled = (H_w_prime * mask_f).sum(dim=1, keepdim=True) / denom
                m_i = (attention_mask.to(H_w_prime.dtype)) / denom.squeeze(-1)
            else:
                pooled = H_w_prime.mean(dim=1, keepdim=True)
                m_i = torch.full((B, S), 1.0 / S, device=H_w_prime.device, dtype=H_w_prime.dtype)
            R_i = pooled.expand(B, L, d)
            A_i = torch.zeros(B, S, L, device=H_w_prime.device, dtype=H_w_prime.dtype)
            return R_i, H_w_prime, m_i, A_i

        # Equation (11): Affinity matrix A_i and max-pooled salience gating vector m_i
        Q = self.W_Q(H_w_prime)  # (B, S, d)
        K = self.W_K(H_l_prime)  # (B, L, d)
        A_i = torch.bmm(Q, K.transpose(1, 2)) / (d ** 0.5)  # (B, S, L)

        max_resp = A_i.max(dim=-1).values  # (B, S)
        if attention_mask is not None:
            valid = attention_mask.bool()
            max_resp = max_resp.masked_fill(~valid, -1e9)
            seq_lens = valid.sum(dim=-1, keepdim=True).clamp(min=1).to(H_w_prime.dtype)
        else:
            seq_lens = torch.full((B, 1), float(S), device=H_w_prime.device, dtype=H_w_prime.dtype)

        m_i = F.softmax(max_resp, dim=-1)  # (B, S)

        # Equation (12): Refined token states and label-specific clause readout
        gate = (1.0 + seq_lens * m_i).unsqueeze(-1)  # (B, S, 1)
        H_w_double = gate * H_w_prime  # (B, S, d)

        A_t = A_i.transpose(1, 2)  # (B, L, S)
        if attention_mask is not None:
            A_t = A_t.masked_fill(~attention_mask.bool().unsqueeze(1), -1e9)
        attn_weights = F.softmax(A_t, dim=-1)  # (B, L, S)
        R_i = torch.bmm(attn_weights, H_w_double)  # (B, L, d)

        return R_i, H_w_double, m_i, A_i


class HierFCHead(nn.Module):
    """Hierarchical Multi-Label Classification Head (Equations 13 & 14).

    H_{fuse, i} = (R_i W_r) odot H_l'
    y_hat_{i,j} = Sigmoid(w_{fc, j}^T [H_{fuse, i, j}; H_i^{(cls)}] + b_{fc, j})
    """

    def __init__(self, num_labels: int, hidden_dim: int = 768) -> None:
        super().__init__()
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim

        self.W_r = nn.Linear(hidden_dim, hidden_dim, bias=False)
        # Per-label weights w_{fc, j} in R^{2d} and bias b_{fc, j}
        self.w_fc = nn.Parameter(torch.empty(num_labels, 2 * hidden_dim))
        self.b_fc = nn.Parameter(torch.zeros(num_labels))
        nn.init.xavier_uniform_(self.w_fc)

    def forward(
        self,
        R_i: torch.Tensor,
        H_l_prime: torch.Tensor,
        H_cls: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute fused representation H_{fuse, i}, logits, and probabilities y_hat_i."""
        H_fuse = self.W_r(R_i) * H_l_prime  # (B, L, d)
        H_cls_exp = H_cls.unsqueeze(1).expand(-1, self.num_labels, -1)  # (B, L, d)
        concat = torch.cat([H_fuse, H_cls_exp], dim=-1)  # (B, L, 2d)
        logits = torch.einsum("bld,ld->bl", concat, self.w_fc) + self.b_fc  # (B, L)
        probs = torch.sigmoid(logits)
        return H_fuse, logits, probs


class HierarchicalDiscriminator(nn.Module):
    """Spectral-normalized 2-layer LeakyReLU Discriminator D_hier (Section 3.5.2, Eqs. 15-16).

    Distinguishes label-pooled oracle local representations (target=1) from
    global inference representations (target=0). Detached after training.
    """

    def __init__(self, hidden_dim: int = 768, negative_slope: float = 0.2) -> None:
        super().__init__()
        mid_dim = max(64, hidden_dim // 2)
        self.net = nn.Sequential(
            spectral_norm(nn.Linear(hidden_dim, mid_dim)),
            nn.LeakyReLU(negative_slope=negative_slope, inplace=True),
            spectral_norm(nn.Linear(mid_dim, 1)),
        )

    def forward(self, H_fuse: torch.Tensor) -> torch.Tensor:
        """Compute discriminator probability D_hier(mean_j H_{fuse, i, j}) in (0, 1)."""
        pooled = H_fuse.mean(dim=1)  # (B, d)
        logits = self.net(pooled).squeeze(-1)  # (B,)
        return torch.sigmoid(logits)
