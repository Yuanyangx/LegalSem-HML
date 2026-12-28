"""Training and Zero-Overhead Inference Entry Point for LegalSem-HML (Algorithm 1).

Usage:
    # Quick end-to-end verification on synthetic GDPR-style privacy clauses (no download needed):
    python train.py --demo --epochs 3

    # Full training on preprocessed GoPPC-150 / OPP-115 / APP-350 JSONL splits:
    python train.py --config configs/goppc150.yaml --data-dir data/goppc150 --output-dir outputs/goppc150

    # Run Table 4 ablation Variant 7 (w/o LGHA):
    python train.py --config configs/goppc150.yaml --data-dir data/goppc150 --ablation 7
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from legalsem_hml import (
    ClauseSeg,
    LSKGPipeline,
    LegalSemConfig,
    LegalSemHML,
    LegalSemLoss,
    StructuralEntropyCodingTree,
    WeightedLabelGraph,
    compute_hmtc_metrics,
    compute_stratified_macro_f1,
)
from legalsem_hml.data import (
    PrivacyPolicyDataset,
    SimpleHashTokenizer,
    build_synthetic_demo_benchmark,
    encode_label_descriptors,
    load_jsonl_benchmark,
    make_collate_fn,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_linear_warmup_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, lr_lambda)


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    moved = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device)
        elif k in ("kg_edge_index", "kg_edge_type"):
            moved[k] = [t.to(device) for t in v]
        else:
            moved[k] = v
    return moved


@torch.no_grad()
def evaluate_loader(
    model: LegalSemHML,
    loader: DataLoader,
    label_ids: torch.Tensor,
    label_mask: torch.Tensor,
    tax_edges,
    device: torch.device,
    threshold: float = 0.50,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    all_probs = []
    all_targets = []
    for raw_batch in loader:
        batch = move_batch_to_device(raw_batch, device)
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            label_input_ids=label_ids,
            label_attention_mask=label_mask,
            kg_node_input_ids=batch["kg_node_input_ids"],
            kg_node_attention_mask=batch["kg_node_attention_mask"],
            kg_edge_index=batch["kg_edge_index"],
            kg_edge_type=batch["kg_edge_type"],
            kg_node_counts=batch["kg_node_counts"],
            token_kg_mask=batch["token_kg_mask"],
            label_kg_mask=batch["label_kg_mask"],
        )
        all_probs.append(out["probs"].cpu().numpy())
        all_targets.append(batch["labels"].cpu().numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_hmtc_metrics(y_true, y_prob, tax_edges, threshold=threshold)
    return metrics, y_true, y_prob


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate LegalSem-HML (Algorithm 1).")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with taxonomy.json and JSONL splits.")
    parser.add_argument("--output-dir", type=str, default="outputs/run", help="Output checkpoint and metrics dir.")
    parser.add_argument("--demo", action="store_true", help="Run offline synthetic demo (no HF download).")
    parser.add_argument("--ablation", type=int, default=None, choices=range(1, 10), help="Table 4 ablation variant 1..9.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max_epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected if omitted).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = LegalSemConfig.from_yaml(args.config) if args.config else LegalSemConfig()
    cfg.apply_ablation(args.ablation)
    if args.epochs is not None:
        cfg.max_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.seed is not None:
        cfg.seed = args.seed

    set_seed(cfg.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 1: Offline ClauseSeg, LSKG & Structural-Entropy Coding Tree
    # ------------------------------------------------------------------
    if args.demo:
        cfg.use_lightweight_encoder = True
        cfg.hidden_dim = 128
        cfg.batch_size = min(cfg.batch_size, 8)
        taxonomy, train_ex, val_ex, test_ex = build_synthetic_demo_benchmark(seed=cfg.seed)
        cfg.num_labels = taxonomy.num_labels
        tokenizer = SimpleHashTokenizer(vocab_size=cfg.vocab_size)
        pad_id = tokenizer.PAD_ID
    else:
        if not args.data_dir:
            raise SystemExit("Provide --data-dir <path> or pass --demo for offline verification.")
        from transformers import AutoTokenizer  # type: ignore

        clause_seg = ClauseSeg(
            max_clause_len=cfg.max_clause_len,
            tau_seg=cfg.tau_seg,
            structure_preserving=cfg.use_clause_seg,
        )
        taxonomy, train_ex, val_ex, test_ex = load_jsonl_benchmark(args.data_dir, clause_seg=clause_seg)
        cfg.num_labels = taxonomy.num_labels
        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
        pad_id = tokenizer.pad_token_id or 0

    train_label_mat = np.stack([e.labels for e in train_ex], axis=0)
    w_graph = WeightedLabelGraph(
        num_labels=taxonomy.num_labels,
        tax_edges=taxonomy.tax_edges,
        gamma_tax=cfg.gamma_tax,
        delta_0=cfg.delta_0,
    ).build_adjacency(train_label_mat)
    coding_tree = StructuralEntropyCodingTree(height=cfg.coding_tree_height).build(w_graph)
    print(
        f"[Stage 1] Dataset={cfg.dataset_name} | Train/Val/Test clauses={len(train_ex)}/{len(val_ex)}/{len(test_ex)} "
        f"| L={taxonomy.num_labels} | CodingTree height={coding_tree.height} | H^T(G)={coding_tree.structural_entropy:.4f}"
    )

    lskg_pipeline = LSKGPipeline(
        spacy_model=cfg.spacy_model,
        use_coref_subsume=cfg.use_coref_subsume,
        label_names=taxonomy.label_names,
    )
    train_ds = PrivacyPolicyDataset(train_ex, taxonomy, tokenizer, lskg_pipeline, coding_tree, cfg.max_clause_len)
    val_ds = PrivacyPolicyDataset(val_ex, taxonomy, tokenizer, lskg_pipeline, coding_tree, cfg.max_clause_len)
    test_ds = PrivacyPolicyDataset(test_ex, taxonomy, tokenizer, lskg_pipeline, coding_tree, cfg.max_clause_len)

    collate = make_collate_fn(num_labels=taxonomy.num_labels, pad_id=pad_id)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    label_ids, label_mask = encode_label_descriptors(taxonomy, tokenizer)
    label_ids = label_ids.to(device)
    label_mask = label_mask.to(device)

    # ------------------------------------------------------------------
    # Stage 2: Mini-Batch Minimax Representation & Classification Training
    # ------------------------------------------------------------------
    model = LegalSemHML(cfg, coding_tree, taxonomy.tax_edges).to(device)
    criterion = LegalSemLoss(
        tax_edges=taxonomy.tax_edges,
        lambda_loc=cfg.lambda_loc if cfg.use_lgha else 0.0,
        lambda_adv=cfg.lambda_adv if cfg.use_lgha else 0.0,
        lambda_path=cfg.lambda_path if cfg.use_path_loss else 0.0,
        gamma_pos=cfg.asl_gamma_pos,
        gamma_neg=cfg.asl_gamma_neg,
        margin=cfg.asl_margin,
    ).to(device)

    total_train_params = sum(p.numel() for p in model.parameters())
    print(f"[Stage 2] Initialized LegalSem-HML on {device} | Trainable params: {total_train_params / 1e6:.2f}M")

    opt_f = AdamW(
        [
            {"params": list(model.backbone_parameters()), "lr": cfg.lr_backbone},
            {"params": list(model.module_parameters()), "lr": cfg.lr_modules},
        ],
        weight_decay=cfg.weight_decay,
    )
    total_steps = max(1, len(train_loader) * cfg.max_epochs)
    sched_f = make_linear_warmup_scheduler(opt_f, total_steps, cfg.warmup_ratio)

    opt_d = None
    if model.discriminator is not None:
        opt_d = AdamW(
            list(model.discriminator_parameters()),
            lr=cfg.lr_discriminator,
            weight_decay=cfg.weight_decay,
        )

    best_val_ma = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        running_dis = 0.0
        n_batches = 0

        for raw_batch in train_loader:
            batch = move_batch_to_device(raw_batch, device)

            # Forward pass producing both global and (if enabled) oracle local branch outputs
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                label_input_ids=label_ids,
                label_attention_mask=label_mask,
                kg_node_input_ids=batch["kg_node_input_ids"],
                kg_node_attention_mask=batch["kg_node_attention_mask"],
                kg_edge_index=batch["kg_edge_index"],
                kg_edge_type=batch["kg_edge_type"],
                kg_node_counts=batch["kg_node_counts"],
                token_kg_mask=batch["token_kg_mask"],
                label_kg_mask=batch["label_kg_mask"],
                local_subtree_masks=batch["local_subtree_masks"],
            )

            # Step 16: Update discriminator Theta_D via Equation (15) with StopGrad
            if opt_d is not None and model.discriminator is not None and "H_fuse_local" in out:
                opt_d.zero_grad()
                d_real = model.discriminator(out["H_fuse_local"].detach())
                d_fake = model.discriminator(out["H_fuse_global"].detach())
                loss_dis = criterion.discriminator_loss(d_real, d_fake)
                loss_dis.backward()
                opt_d.step()
                running_dis += float(loss_dis.item())

            # Steps 17-18: Update backbone & oracle encoders Theta_F via Equation (19)
            opt_f.zero_grad()
            d_global_for_adv = None
            if model.discriminator is not None and "H_fuse_local" in out:
                for p in model.discriminator.parameters():
                    p.requires_grad_(False)
                d_global_for_adv = model.discriminator(out["H_fuse_global"])
            loss_total, _ = criterion(
                probs_global=out["probs"],
                targets=batch["labels"],
                probs_local=out.get("probs_local"),
                d_global=d_global_for_adv,
            )
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.backbone_parameters()) + list(model.module_parameters()), max_norm=1.0
            )
            opt_f.step()
            sched_f.step()
            if model.discriminator is not None:
                for p in model.discriminator.parameters():
                    p.requires_grad_(True)

            running_loss += float(loss_total.item())
            n_batches += 1

        val_metrics, _, _ = evaluate_loader(
            model, val_loader, label_ids, label_mask, taxonomy.tax_edges, device, cfg.threshold
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Epoch {epoch:02d}/{cfg.max_epochs:02d} ({elapsed:.1f}s) | "
            f"L_total={running_loss / max(1, n_batches):.4f} | L_dis={running_dis / max(1, n_batches):.4f} | "
            f"Val Mi-F1={val_metrics['micro_f1']:.2f}% Ma-F1={val_metrics['macro_f1']:.2f}% HC={val_metrics['hc']:.2f}%"
        )

        if val_metrics["macro_f1"] >= best_val_ma:
            best_val_ma = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                print(f"[Early Stopping] No validation Macro-F1 improvement for {cfg.patience} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ------------------------------------------------------------------
    # Stage 3: Zero-Overhead Deployment Inference (Algorithm 1 Line 21)
    # ------------------------------------------------------------------
    removed_params = model.detach_training_modules()
    deploy_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Stage 3] Detached Local SE-GCN & D_hier ({removed_params / 1e6:.2f}M params) | "
        f"Deployment params: {deploy_params / 1e6:.2f}M"
    )

    test_metrics, y_true, y_prob = evaluate_loader(
        model, test_loader, label_ids, label_mask, taxonomy.tax_edges, device, cfg.threshold
    )
    stratified = compute_stratified_macro_f1(
        y_true, y_prob, taxonomy.label_levels, train_label_mat.sum(axis=0), cfg.threshold
    )

    summary = {
        "train_params": total_train_params,
        "deploy_params": deploy_params,
        "detached_params": removed_params,
        "test_metrics": test_metrics,
        "stratified_macro_f1": stratified,
    }
    print("[Test Results]", json.dumps(summary, indent=2))

    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "taxonomy": taxonomy,
            "coding_tree": coding_tree,
        },
        out_dir / "legalsem_hml_deploy.pt",
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    cfg.to_yaml(out_dir / "config_used.yaml")


if __name__ == "__main__":
    main()
