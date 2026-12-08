import torch

from btree.attention import ForwardRequest, build_metadata, tree_attention
from btree.paged_cache import PagedKVCache


def setup(num_heads=4, num_kv_heads=2, head_dim=8, block_size=4):
    cache = PagedKVCache(
        num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=block_size, num_blocks=32, dtype="float32",
    )
    return cache


def test_backends_agree_on_causal_batch():
    torch.manual_seed(0)
    cache = setup()
    reqs = [
        ForwardRequest(0, [1, 2, 3, 4], [0, 1, 2, 3]),
        ForwardRequest(1, [5, 6], [0, 1]),
    ]
    meta = build_metadata(cache, reqs)
    total_q = meta.total_query_len
    q = torch.randn(total_q, 4, 8)
    k = torch.randn(total_q, 2, 8)
    v = torch.randn(total_q, 2, 8)
    cache.write(0, meta.slot_mapping, k, v)

    ref = tree_attention(q, cache, meta, 0, backend="ref")
    flash = tree_attention(q, cache, meta, 0, backend="paged_flash", kv_chunk_tokens=3)
    assert ref.shape == flash.shape
    assert torch.allclose(ref, flash, atol=1e-5, rtol=1e-4)


def test_masked_tokens_do_not_leak():
    """树掩码：兄弟节点之间互不可见，改动兄弟的 K/V 不应影响当前节点输出。"""
    torch.manual_seed(1)
    cache = setup()
    # 公共前缀 3 个 token + 2 个 query：query0 只看前缀和自己，query1 只看前缀和自己
    mask = torch.zeros(2, 3 + 2, dtype=torch.bool)
    mask[:, :3] = True
    mask[0, 3] = True
    mask[1, 4] = True
    reqs = [ForwardRequest(0, [1, 2], [3, 3], mask=mask)]
    meta = build_metadata(cache, reqs)
    q = torch.randn(2, 4, 8)
    k = torch.randn(2, 2, 8)
    v = torch.randn(2, 2, 8)
    cache.write(0, meta.slot_mapping, k, v)
    out_a = tree_attention(q, cache, meta, 0, backend="paged_flash")

    slots = cache.slots_for_logical(0, 3, 5)
    k2 = k.clone()
    k2[1] = torch.randn(2, 8)  # 只改 query1 的 K
    cache.write(0, slots, k2, v)
    out_b = tree_attention(q, cache, meta, 0, backend="paged_flash")

    assert torch.allclose(out_a[0], out_b[0], atol=1e-6)
    assert not torch.allclose(out_a[1], out_b[1], atol=1e-6)


def test_tree_mask_shape_validation():
    cache = setup()
    bad = torch.ones(2, 5, dtype=torch.bool)  # 期望 [2, 0+2]
    try:
        build_metadata(cache, [ForwardRequest(0, [1, 2], [0, 1], mask=bad)])
    except ValueError:
        return
    raise AssertionError("mask shape 校验未生效")
