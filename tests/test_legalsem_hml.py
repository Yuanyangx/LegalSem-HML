"""Unit and integration tests for LegalSem-HML modules and Algorithm 1."""

from __future__ import annotations

import numpy as np
import torch

from legalsem_hml import (
    ClauseSeg,
    CrossAttBlock,
    DualChannelGatedFusion,
    HierFCHead,
    HierarchicalDiscriminator,
    LSKGPipeline,
    LegalRGCN,
    LegalSemConfig,
    LegalSemHML,
    LegalSemLoss,
    SEGCN,
    StructuralEntropyCodingTree,
    WeightedLabelGraph,
    compute_hmtc_metrics,
)
from legalsem_hml.data import (
    PrivacyPolicyDataset,
    SimpleHashTokenizer,
    build_synthetic_demo_benchmark,
    encode_label_descriptors,
    make_collate_fn,
)


def test_clause_seg_preserves_enumerated_predicate():
    policy = (
        "1. Data Collection\n"
        "We collect and share the following categories of personal data:\n"
        "- faceprint and voiceprint biometric templates;\n"
        "- device identifiers and cookies.\n"
    )
    seg = ClauseSeg(max_clause_len=64, tau_seg=0.85, structure_preserving=True)
    clauses = seg.segment("p1", policy)
    assert len(clauses) >= 1
    combined = " ".join(c.text.lower() for c in clauses)
    assert "faceprint" in combined
    assert "we collect and share" in combined


def test_lskg_extracts_statutory_relations():
    clause = (
        "We collect biometric data like faceprint and voiceprint during onboarding. "
        "Such templates are transmitted to fraud-analytics partners for risk profiling."
    )
    pipe = LSKGPipeline(use_coref_subsume=True, label_names=["Biometric Data", "Third-Party Analytics"])
    g = pipe.build_graph(clause)
    rels = {e.relation for e in g.edges}
    assert len(g.nodes) >= 3
    assert "COLLECT" in rels
    assert "COREF" in rels
    assert "PURPOSE" in rels


def test_lskg_ablation_removes_coref_subsume():
    clause = (
        "We collect biometric data like faceprint and voiceprint. "
        "Such templates are shared with ad partner for targeted advertising."
    )
    pipe = LSKGPipeline(use_coref_subsume=False)
    g = pipe.build_graph(clause)
    rels = {e.relation for e in g.edges}
    assert "COREF" not in rels
    assert "SUBSUME" not in rels


def test_sehe_coding_tree_and_segcn():
    taxonomy, train_ex, _, _ = build_synthetic_demo_benchmark(num_policies=9, clauses_per_policy=3)
    y_train = np.stack([e.labels for e in train_ex], axis=0)
    W_G = WeightedLabelGraph(taxonomy.num_labels, taxonomy.tax_edges, gamma_tax=0.65, delta_0=0.15).build_adjacency(
        y_train
    )
    assert W_G.shape == (taxonomy.num_labels, taxonomy.num_labels)
    assert np.allclose(W_G, W_G.T)

    tree = StructuralEntropyCodingTree(height=3).build(W_G)
    assert tree.height == 3
    assert len(tree.level_nodes(0)) == taxonomy.num_labels
    assert len(tree.level_nodes(3)) == 1
    assert tree.structural_entropy >= 0.0

    segcn = SEGCN(tree, hidden_dim=64)
    H_l = torch.randn(4, taxonomy.num_labels, 64)
    H_l_prime = segcn(H_l)
    assert H_l_prime.shape == (4, taxonomy.num_labels, 64)

    # Local sub-tree masked propagation
    mask = torch.zeros(4, len(tree.nodes))
    for b in range(4):
        retained = tree.extract_local_subtree_mask([0, 4, 10])
        for nid in retained:
            mask[b, nid] = 1.0
    H_l_loc = segcn(H_l, active_node_masks=mask)
    assert H_l_loc.shape == (4, taxonomy.num_labels, 64)


def test_crossatt_lgha_and_losses():
    B, S, L, d = 3, 12, 18, 64
    H_w = torch.randn(B, S, d)
    H_l = torch.randn(B, L, d)
    H_cls = torch.randn(B, d)
    attn_mask = torch.ones(B, S, dtype=torch.long)

    cross = CrossAttBlock(hidden_dim=d)
    R, H_w2, m, A = cross(H_w, H_l, attn_mask)
    assert R.shape == (B, L, d)
    assert H_w2.shape == (B, S, d)
    assert m.shape == (B, S)
    assert A.shape == (B, S, L)
    assert torch.allclose(m.sum(dim=-1), torch.ones(B), atol=1e-5)

    head = HierFCHead(num_labels=L, hidden_dim=d)
    H_fuse, logits, probs = head(R, H_l, H_cls)
    assert H_fuse.shape == (B, L, d)
    assert probs.shape == (B, L)
    assert (probs > 0).all() and (probs < 1).all()

    disc = HierarchicalDiscriminator(hidden_dim=d)
    d_out = disc(H_fuse)
    assert d_out.shape == (B,)

    loss_fn = LegalSemLoss(tax_edges=[(0, 4), (4, 10)])
    targets = torch.randint(0, 2, (B, L)).float()
    total, stats = loss_fn(probs, targets, probs_local=probs.detach(), d_global=d_out)
    assert total.item() > 0
    assert "loss_path" in stats


def test_end_to_end_forward_backward_and_zero_overhead_detachment():
    taxonomy, train_ex, val_ex, test_ex = build_synthetic_demo_benchmark(num_policies=12, clauses_per_policy=3)
    # Strict document-level split guarantee
    assert {e.policy_id for e in train_ex}.isdisjoint({e.policy_id for e in test_ex})
    assert {e.policy_id for e in val_ex}.isdisjoint({e.policy_id for e in test_ex})

    cfg = LegalSemConfig(
        num_labels=taxonomy.num_labels,
        use_lightweight_encoder=True,
        hidden_dim=64,
        num_encoder_layers=2,
        coding_tree_height=3,
    )
    y_train = np.stack([e.labels for e in train_ex], axis=0)
    W_G = WeightedLabelGraph(taxonomy.num_labels, taxonomy.tax_edges).build_adjacency(y_train)
    tree = StructuralEntropyCodingTree(height=cfg.coding_tree_height).build(W_G)

    tok = SimpleHashTokenizer(vocab_size=cfg.vocab_size)
    pipe = LSKGPipeline(label_names=taxonomy.label_names)
    ds = PrivacyPolicyDataset(train_ex[:4], taxonomy, tok, pipe, tree, max_clause_len=64)
    batch = make_collate_fn(taxonomy.num_labels)(list(ds))
    label_ids, label_mask = encode_label_descriptors(taxonomy, tok)

    model = LegalSemHML(cfg, tree, taxonomy.tax_edges)
    loss_fn = LegalSemLoss(taxonomy.tax_edges)

    train_params_before = sum(p.numel() for p in model.parameters())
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
        return_interpretability=True,
    )
    assert "probs_local" in out and "H_fuse_local" in out

    # Verify gradients flow through both discriminator and backbone
    d_loss = loss_fn.discriminator_loss(
        model.discriminator(out["H_fuse_local"].detach()),
        model.discriminator(out["H_fuse_global"].detach()),
    )
    d_loss.backward()

    d_adv = model.discriminator(out["H_fuse_global"])
    total_loss, _ = loss_fn(out["probs"], batch["labels"], out["probs_local"], d_adv)
    total_loss.backward()

    # Stage 3 zero-overhead deployment detachment (Algorithm 1 Line 21)
    removed = model.detach_training_modules()
    deploy_params = sum(p.numel() for p in model.parameters())
    assert removed > 0
    assert deploy_params == train_params_before - removed
    assert model.local_segcn is None and model.discriminator is None

    model.eval()
    with torch.no_grad():
        inf_out = model(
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
    assert "probs_local" not in inf_out
    metrics = compute_hmtc_metrics(
        batch["labels"].numpy(), inf_out["probs"].numpy(), taxonomy.tax_edges, threshold=0.50
    )
    assert 0.0 <= metrics["hc"] <= 100.0
