import torch

from btree.paged_cache import PagedKVCache


def make_cache(block_size=4, num_blocks=16):
    return PagedKVCache(
        num_layers=2, num_kv_heads=2, head_dim=3,
        block_size=block_size, num_blocks=num_blocks, dtype="float32",
    )


def test_append_and_read_roundtrip():
    cache = make_cache()
    slots1 = cache.append(seq_id=0, n_new=6)  # 跨 block 边界
    assert slots1.shape == (6,)
    assert cache.seq_lens[0] == 6
    assert len(cache.block_tables[0]) == 2

    k = torch.arange(6 * 2 * 3, dtype=torch.float32).reshape(6, 2, 3)
    v = -k
    cache.write(0, slots1, k, v)
    k_read, v_read = cache.read_logical(0, 0, 0, 6)
    assert torch.equal(k_read, k)
    assert torch.equal(v_read, v)

    slots2 = cache.append(seq_id=0, n_new=3)
    assert cache.seq_lens[0] == 9
    k2 = torch.randn(3, 2, 3)
    cache.write(0, slots2, k2, k2)
    k_read, _ = cache.read_logical(0, 0, 6, 9)
    assert torch.equal(k_read, k2)


def test_two_sequences_are_isolated():
    cache = make_cache()
    s0 = cache.append(0, 3)
    s1 = cache.append(1, 5)
    assert set(s0.tolist()).isdisjoint(set(s1.tolist()))
    k0 = torch.randn(3, 2, 3)
    k1 = torch.randn(5, 2, 3)
    cache.write(0, s0, k0, k0)
    cache.write(0, s1, k1, k1)
    assert torch.equal(cache.read_logical(0, 0, 0, 3)[0], k0)
    assert torch.equal(cache.read_logical(0, 1, 0, 5)[0], k1)


def test_free_returns_blocks():
    cache = make_cache(num_blocks=8)
    cache.append(0, 5)
    free_before = len(cache._free_blocks)
    cache.free(0)
    assert len(cache._free_blocks) == free_before + 2
    assert 0 not in cache.seq_lens


def test_clone_is_independent():
    cache = make_cache()
    slots = cache.append(0, 4)
    k = torch.randn(4, 2, 3)
    cache.write(0, slots, k, k)
    clone = cache.clone()
    clone.write(0, clone.slots_for_logical(0, 0, 4), torch.zeros(4, 2, 3), torch.zeros(4, 2, 3))
    assert torch.equal(cache.read_logical(0, 0, 0, 4)[0], k)
