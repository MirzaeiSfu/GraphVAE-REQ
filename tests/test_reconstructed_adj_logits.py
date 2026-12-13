import torch

from data import ReconstructedDataWrapper


def _adj(reconstructed_adj, adj_is_logits):
    B, N, _ = reconstructed_adj.shape
    w = ReconstructedDataWrapper(
        reconstructed_adj=reconstructed_adj,
        node_feat_logits=torch.zeros(B, N, 2),
        edge_feat_logits=None,
        relation_keys=["edges"],
        node_onehot_info=None,
        feature_onehot_mapping={},
        edge_onehot_info=None,
        edge_feature_info_mapping=None,
        device="cpu",
        adj_is_logits=adj_is_logits,
    )
    return w.all_adj["edges"]


def test_logits_inside_unit_range_still_get_sigmoid():
    # Every logit lies in [0, 1]: the old range guess would treat them as probabilities.
    logits = torch.rand(2, 4, 4)
    assert torch.allclose(_adj(logits, True), torch.sigmoid(logits))
    assert torch.equal(_adj(logits, None), logits)  # the old guess, kept only for callers that don't say


def test_probabilities_are_used_as_given():
    probs = torch.rand(2, 4, 4)
    assert torch.equal(_adj(probs, False), probs)


def test_explicit_logits_match_old_guess_on_typical_logits():
    logits = torch.randn(2, 4, 4) * 3
    assert torch.equal(_adj(logits, True), _adj(logits, None))
