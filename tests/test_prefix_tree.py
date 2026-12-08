import torch

from btree.prefix_tree import PrefixTree, select_candidates


def test_structure_and_mask():
    tree = PrefixTree(seq_id=0, context_len=5)
    a = tree.add(-1, 10, -0.1, 0.9)
    b = tree.add(-1, 11, -0.2, 0.8)
    c = tree.add(a.index, 20, -0.3, 0.7)
    d = tree.add(a.index, 21, -0.4, 0.6)

    assert len(tree) == 4
    assert a.depth == 1 and c.depth == 2
    assert a.position == 5 and c.position == 6
    assert tree.nodes_at_depth(1) == [a.index, b.index]
    assert tree.nodes_at_depth(2) == [c.index, d.index]
    assert set(tree.leaves()) == {b.index, c.index, d.index}
    assert tree.path_tokens(c.index) == [10, 20]
    assert abs(tree.nodes[c.index].path_logprob - (-0.4)) < 1e-6

    mask = tree.ancestor_mask()
    assert mask.shape == (4, 4)
    assert mask[c.index, a.index] and mask[c.index, c.index]
    assert not mask[c.index, b.index]
    assert not mask[d.index, c.index]
    assert mask[b.index, b.index] and not mask[b.index, a.index]


def test_select_candidates_topk_and_pruning():
    logits = torch.tensor([0.0, 5.0, 4.0, 3.0, 1.0])
    ids, lps, ps, lg = select_candidates(logits, top_k=3)
    assert ids == [1, 2, 3]
    assert lg[0] == 5.0 and ps[0] > ps[1] > ps[2]

    ids, lps, ps, _ = select_candidates(logits, top_k=3, min_prob=0.5)
    assert ids[0] == 1  # top-1 永远保留

    ids, lps, ps, _ = select_candidates(logits, top_k=5, cumulative_prob=0.5)
    assert ids[0] == 1 and len(ids) < 5
