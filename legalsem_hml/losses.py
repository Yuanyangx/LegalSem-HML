"""Joint Loss Functions for LegalSem-HML (Equations 15-19, Section 3.6)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class AsymmetricMultiLabelLoss(nn.Module):
    """Asymmetric Multi-Label Loss with probability margin shift (Equation 17)."""

    def __init__(
        self,
        gamma_pos: float = 1.0,
        gamma_neg: float = 3.0,
        margin: float = 0.05,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.margin = margin
        self.eps = eps

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute L_cls over predicted probabilities (B, L) and binary targets (B, L)."""
        p = probs.clamp(min=self.eps, max=1.0 - self.eps)
        p_m = (p - self.margin).clamp(min=0.0, max=1.0 - self.eps)

        pos_term = targets * ((1.0 - p) ** self.gamma_pos) * torch.log(p)
        neg_term = (1.0 - targets) * (p_m ** self.gamma_neg) * torch.log((1.0 - p_m).clamp(min=self.eps))
        return -(pos_term + neg_term).mean()


class HierarchicalPathConsistencyLoss(nn.Module):
    """Differentiable Hierarchical Path-Consistency Regularization (Equation 18).

    Penalizes violations where child confidence exceeds parent confidence:
    L_path = mean_{(l_p, l_c) in E_tax} (max(0, y_hat_{i,c} - y_hat_{i,p}))^2
    """

    def __init__(self, tax_edges: Sequence[Tuple[int, int]]) -> None:
        super().__init__()
        if tax_edges:
            parents = torch.tensor([p for p, _ in tax_edges], dtype=torch.long)
            children = torch.tensor([c for _, c in tax_edges], dtype=torch.long)
        else:
            parents = torch.zeros(0, dtype=torch.long)
            children = torch.zeros(0, dtype=torch.long)
        self.register_buffer("parent_idx", parents)
        self.register_buffer("child_idx", children)

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        if self.parent_idx.numel() == 0:
            return probs.new_tensor(0.0)
        p_parent = probs[:, self.parent_idx]
        p_child = probs[:, self.child_idx]
        violation = torch.relu(p_child - p_parent)
        return (violation ** 2).mean()


class LegalSemLoss(nn.Module):
    """Composite training objective for LegalSem-HML (Equations 15, 16, 17, 18, 19)."""

    def __init__(
        self,
        tax_edges: Sequence[Tuple[int, int]],
        lambda_loc: float = 0.50,
        lambda_adv: float = 0.10,
        lambda_path: float = 0.10,
        gamma_pos: float = 1.0,
        gamma_neg: float = 3.0,
        margin: float = 0.05,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.lambda_loc = lambda_loc
        self.lambda_adv = lambda_adv
        self.lambda_path = lambda_path
        self.eps = eps

        self.asl = AsymmetricMultiLabelLoss(
            gamma_pos=gamma_pos,
            gamma_neg=gamma_neg,
            margin=margin,
            eps=eps,
        )
        self.path_loss = HierarchicalPathConsistencyLoss(tax_edges)

    def discriminator_loss(
        self,
        d_local_detached: torch.Tensor,
        d_global_detached: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L_dis (Equation 15) with StopGrad on oracle and generator inputs."""
        real_loss = torch.log(d_local_detached.clamp(min=self.eps))
        fake_loss = torch.log((1.0 - d_global_detached).clamp(min=self.eps))
        return -(real_loss + fake_loss).mean()

    def adversarial_loss(self, d_global: torch.Tensor) -> torch.Tensor:
        """Compute generator alignment loss L_adv (Equation 16)."""
        return -torch.log(d_global.clamp(min=self.eps)).mean()

    def forward(
        self,
        probs_global: torch.Tensor,
        targets: torch.Tensor,
        probs_local: Optional[torch.Tensor] = None,
        d_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute composite backbone loss L_total (Equation 19)."""
        l_cls = self.asl(probs_global, targets)
        l_path = self.path_loss(probs_global) if self.lambda_path > 0 else probs_global.new_tensor(0.0)
        l_loc = (
            self.asl(probs_local, targets)
            if (probs_local is not None and self.lambda_loc > 0)
            else probs_global.new_tensor(0.0)
        )
        l_adv = (
            self.adversarial_loss(d_global)
            if (d_global is not None and self.lambda_adv > 0)
            else probs_global.new_tensor(0.0)
        )

        total = l_cls + self.lambda_loc * l_loc + self.lambda_adv * l_adv + self.lambda_path * l_path
        stats = {
            "loss_total": float(total.detach().item()),
            "loss_cls": float(l_cls.detach().item()),
            "loss_loc": float(l_loc.detach().item()),
            "loss_adv": float(l_adv.detach().item()),
            "loss_path": float(l_path.detach().item()),
        }
        return total, stats
