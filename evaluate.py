"""Checkpoint Evaluation, Latency Benchmarking, and CrossAtt Interpretability Export."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from legalsem_hml import LSKGPipeline, LegalSemHML, compute_hmtc_metrics
from legalsem_hml.data import (
    PrivacyPolicyDataset,
    SimpleHashTokenizer,
    build_synthetic_demo_benchmark,
    encode_label_descriptors,
    load_jsonl_benchmark,
    make_collate_fn,
)
from train import move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate deployed LegalSem-HML checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to legalsem_hml_deploy.pt.")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing test.jsonl.")
    parser.add_argument("--demo", action="store_true", help="Evaluate on synthetic demo test split.")
    parser.add_argument("--export-interpretability", type=str, default=None, help="Optional JSON output for CrossAtt weights.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    taxonomy = ckpt["taxonomy"]
    coding_tree = ckpt["coding_tree"]

    model = LegalSemHML(cfg, coding_tree, taxonomy.tax_edges)
    model.detach_training_modules()
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()

    if args.demo or cfg.use_lightweight_encoder:
        _, _, _, test_ex = build_synthetic_demo_benchmark(seed=cfg.seed)
        tokenizer = SimpleHashTokenizer(vocab_size=cfg.vocab_size)
        pad_id = tokenizer.PAD_ID
    else:
        if not args.data_dir:
            raise SystemExit("Provide --data-dir <path> when evaluating non-demo checkpoints.")
        from transformers import AutoTokenizer  # type: ignore

        _, _, _, test_ex = load_jsonl_benchmark(args.data_dir)
        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name)
        pad_id = tokenizer.pad_token_id or 0

    lskg_pipeline = LSKGPipeline(
        spacy_model=cfg.spacy_model,
        use_coref_subsume=cfg.use_coref_subsume,
        label_names=taxonomy.label_names,
    )
    test_ds = PrivacyPolicyDataset(test_ex, taxonomy, tokenizer, lskg_pipeline, coding_tree, cfg.max_clause_len)
    loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(taxonomy.num_labels, pad_id=pad_id),
    )

    label_ids, label_mask = encode_label_descriptors(taxonomy, tokenizer)
    label_ids, label_mask = label_ids.to(device), label_mask.to(device)

    all_probs, all_targets = [], []
    interp_records = []
    t_start = time.perf_counter()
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
            return_interpretability=bool(args.export_interpretability),
        )
        all_probs.append(out["probs"].cpu().numpy())
        all_targets.append(batch["labels"].cpu().numpy())
        if args.export_interpretability and len(interp_records) < 10:
            interp_records.append(
                {
                    "policy_id": batch["policy_ids"][0],
                    "token_salience": out["token_salience"][0].cpu().tolist(),
                    "predicted_labels": [
                        taxonomy.label_names[j]
                        for j, p in enumerate(out["probs"][0].cpu().tolist())
                        if p >= cfg.threshold
                    ],
                }
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    n_policies = max(1, len({e.policy_id for e in test_ex}))

    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_hmtc_metrics(y_true, y_prob, taxonomy.tax_edges, threshold=cfg.threshold)
    metrics["deploy_params"] = sum(p.numel() for p in model.parameters())
    metrics["latency_ms_per_policy"] = total_ms / n_policies

    print(json.dumps(metrics, indent=2))
    if args.export_interpretability:
        out_path = Path(args.export_interpretability)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(interp_records, f, indent=2)


if __name__ == "__main__":
    main()
