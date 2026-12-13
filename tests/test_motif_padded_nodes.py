import torch

from data import ReconstructedDataWrapper


def _wrapper(node_counts, use_soft_adj=True):
    torch.manual_seed(0)
    B, N, D = 2, 5, 3
    return ReconstructedDataWrapper(
        reconstructed_adj=torch.randn(B, N, N) * 3,  # logits
        node_feat_logits=torch.randn(B, N, D),
        edge_feat_logits=torch.randn(B, 2, N, N),
        relation_keys=["edges"],
        node_onehot_info=None,
        feature_onehot_mapping={},
        edge_onehot_info=None,
        edge_feature_info_mapping=None,
        use_soft_adj=use_soft_adj,
        device="cpu",
        node_counts=node_counts,
    )


def test_padded_nodes_contribute_nothing():
    for soft in (True, False):
        w = _wrapper([3, 5], use_soft_adj=soft)
        adj, feat, edge = w.all_adj["edges"], w.all_feat_onehot, w.all_edge[0]
        # graph 0 has 3 real nodes: rows/columns 3 and 4 are padding
        assert torch.all(adj[0, 3:, :] == 0) and torch.all(adj[0, :, 3:] == 0)
        assert torch.all(feat[0, 3:, :] == 0)
        assert torch.all(edge[0, :, 3:, :] == 0) and torch.all(edge[0, :, :, 3:] == 0)
        # real nodes are untouched: equal to the unmasked wrapper
        ref = _wrapper(None, use_soft_adj=soft)
        assert torch.equal(adj[0, :3, :3], ref.all_adj["edges"][0, :3, :3])
        assert torch.equal(feat[0, :3], ref.all_feat_onehot[0, :3])
        # graph 1 has no padding: identical to the unmasked wrapper
        assert torch.equal(adj[1], ref.all_adj["edges"][1])
        assert torch.equal(feat[1], ref.all_feat_onehot[1])


def test_without_node_counts_padding_is_counted():
    w = _wrapper(None)
    assert w.node_mask is None
    assert w.all_adj["edges"][0, 3:, :].abs().sum() > 0  # the old behaviour: padded positions have probability


def test_real_side_mask_matches_predicted_side():
    import numpy as np
    import scipy.sparse as sp
    from data import DataWrapper
    N = 5
    # graph 0: 3 real nodes padded to 5, stored as A+I on ALL slots (as Datasets.process does with self_for_none)
    a0 = sp.lil_matrix((N, N)); a0[0, 1] = a0[1, 0] = a0[1, 2] = a0[2, 1] = 1; a0.setdiag(1)
    a1 = sp.lil_matrix((N, N)); a1[0, 1] = a1[1, 0] = 1; a1.setdiag(1)
    merged = {"processed_adjs": [a0.tocsr(), a1.tocsr()], "processed_Xs": [np.ones((N, 1)), np.ones((N, 1))],
              "processed_node_onehot": [None, None], "processed_edge_onehot": [None, None],
              "max_num_nodes": N, "num_nodes": [3, 5]}
    w = DataWrapper(merged, ["edges"], node_onehot_info=None, device="cpu", node_counts=merged["num_nodes"])
    adj = w.all_adj["edges"]
    assert torch.all(adj[0, 3:, :] == 0) and torch.all(adj[0, :, 3:] == 0)   # padded diagonal 1s removed
    assert torch.all(torch.diagonal(adj[0])[:3] == 1)                        # real self-loops kept
    assert torch.equal(adj[1], torch.as_tensor(a1.toarray(), dtype=torch.float32))  # unpadded graph untouched
    p = _wrapper([3, 5])
    assert torch.all(p.all_adj["edges"][0, 3:, :] == 0) and torch.all(p.all_adj["edges"][0, :, 3:] == 0)


def test_masking_gradient_matches_finite_differences():
    torch.manual_seed(0)
    B, N, D = 2, 4, 3
    node_logits = torch.randn(B, N, D, dtype=torch.float64)

    def masked_adjacency(adj_logits):
        w = ReconstructedDataWrapper(
            reconstructed_adj=adj_logits, node_feat_logits=node_logits, edge_feat_logits=None,
            relation_keys=["edges"], node_onehot_info=None, feature_onehot_mapping={}, device="cpu",
            node_counts=[2, 4])
        return w.all_adj["edges"]

    logits = (torch.randn(B, N, N, dtype=torch.float64) * 2).requires_grad_(True)
    assert torch.autograd.gradcheck(masked_adjacency, (logits,), eps=1e-6, atol=1e-5)
    out = masked_adjacency(logits)
    (g,) = torch.autograd.grad((out * torch.randn_like(out)).sum(), logits)
    assert torch.all(g[0, 2:, :] == 0) and torch.all(g[0, :, 2:] == 0)  # padded entries get no motif gradient
    assert g[0, :2, :2].abs().sum() > 0 and g[1].abs().sum() > 0       # real entries do
