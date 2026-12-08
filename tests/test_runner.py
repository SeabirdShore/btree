import torch

from btree.config import TreeConfig
from btree.modeling.llama import LlamaConfig, LlamaForCausalLM
from btree.paged_cache import PagedKVCache
from btree.runner import TreeAttentionRunner
from btree.verify import verify_tree_against_sequential


def make_runner(backend="paged_flash", kv_chunk_tokens=None):
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = LlamaForCausalLM.random_init(config, seed=0)
    cache = PagedKVCache(
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        block_size=4,
        num_blocks=512,
        dtype="float32",
    )
    runner = TreeAttentionRunner(
        model, cache, backend=backend, kv_chunk_tokens=kv_chunk_tokens
    )
    return model, cache, runner


def test_tree_matches_sequential_decode():
    model, cache, runner = make_runner()
    cfg = TreeConfig(top_k=3, max_depth=3, max_nodes=64, keep_logits=True)
    result = runner.build_prefix_tree(seq_id=0, prompt_tokens=[1, 2, 3, 4], tree_config=cfg)
    tree = result.tree

    assert len(tree) > 0
    assert tree.context_len == 4
    assert max(tree.depths()) == 3
    assert all(n.topk_token_ids is not None for n in tree.nodes)

    report = verify_tree_against_sequential(model, cache, result, atol=1e-4, rtol=1e-4)
    assert report["passed"], report


def test_tree_matches_sequential_with_start_position():
    model, cache, runner = make_runner()
    cfg = TreeConfig(top_k=2, max_depth=2, max_nodes=32, keep_logits=True)
    result = runner.build_prefix_tree(
        seq_id=0, prompt_tokens=[5, 6, 7], start_position=6, tree_config=cfg
    )
    assert result.context_len == 6
    assert len(result.greedy_tokens) == 3
    report = verify_tree_against_sequential(model, cache, result, atol=1e-4, rtol=1e-4)
    assert report["passed"], report


def test_sibling_independence():
    """同一路径在不同 top_k 下算出的节点 logits 应一致（兄弟节点被掩码隔离）。"""
    model, cache, runner = make_runner()
    prompt = [1, 2, 3]
    r1 = runner.build_prefix_tree(
        seq_id=0, prompt_tokens=prompt, tree_config=TreeConfig(top_k=1, max_depth=2, keep_logits=True)
    )
    r3 = runner.build_prefix_tree(
        seq_id=1, prompt_tokens=prompt, tree_config=TreeConfig(top_k=3, max_depth=2, keep_logits=True)
    )
    # top_k=1 的路径是 top_k=3 树中下标 0 那一支
    for depth in (1, 2):
        idx1 = r1.tree.nodes_at_depth(depth)[0]
        idx3 = r3.tree.nodes_at_depth(depth)[0]
        assert r1.tree.nodes[idx1].token_id == r3.tree.nodes[idx3].token_id
        assert torch.allclose(
            r1.node_logits[idx1], r3.node_logits[idx3], atol=1e-4, rtol=1e-4
        )


def test_ref_and_paged_flash_agree():
    model, cache, runner = make_runner()
    cfg = TreeConfig(top_k=2, max_depth=2, keep_logits=True)
    result = runner.build_prefix_tree(seq_id=0, prompt_tokens=[1, 2, 3], tree_config=cfg)
    report = verify_tree_against_sequential(
        model, cache, result, backend="ref", atol=1e-4, rtol=1e-4
    )
    assert report["passed"], report


def test_batched_trees():
    model, cache, runner = make_runner()
    cfg = TreeConfig(top_k=2, max_depth=2, keep_logits=True)
    results = runner.build_prefix_trees(
        {0: [1, 2, 3], 1: [4, 5, 6, 7]}, tree_config=cfg
    )
    for sid, res in results.items():
        assert len(res.tree) > 0
        report = verify_tree_against_sequential(model, cache, res, atol=1e-4, rtol=1e-4)
        assert report["passed"], (sid, report)
