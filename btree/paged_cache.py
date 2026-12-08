"""vLLM 风格的 paged KV cache。

布局与 vLLM 一致：每层两个张量 [num_blocks, block_size, num_kv_heads, head_dim]，
每个序列一张 block table，逻辑位置 -> 物理 slot 的映射为
    slot = block_table[logical // block_size] * block_size + logical % block_size
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Tuple

import torch

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype not in _DTYPES:
        raise ValueError(f"不支持的 dtype: {dtype}")
    return _DTYPES[dtype]


class PagedKVCache:
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        num_blocks: int = 4096,
        dtype: str | torch.dtype = "float32",
        device: str | torch.device = "cpu",
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = resolve_dtype(dtype)
        self.device = torch.device(device)

        self.k_cache = [
            torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, dtype=self.dtype, device=self.device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, dtype=self.dtype, device=self.device)
            for _ in range(num_layers)
        ]
        self.block_tables: Dict[int, List[int]] = {}
        self.seq_lens: Dict[int, int] = {}
        self._free_blocks: deque[int] = deque(range(num_blocks))

    # ---------------------------------------------------------------- 分配
    def num_blocks_for(self, n_tokens: int) -> int:
        return (n_tokens + self.block_size - 1) // self.block_size

    def _alloc_blocks(self, n: int) -> List[int]:
        if n > len(self._free_blocks):
            raise RuntimeError(
                f"KV cache 空间不足：需要 {n} 个 block，仅剩 {len(self._free_blocks)} 个"
            )
        return [self._free_blocks.popleft() for _ in range(n)]

    def ensure_capacity(self, seq_id: int, n_tokens: int) -> None:
        table = self.block_tables.setdefault(seq_id, [])
        need = self.num_blocks_for(n_tokens) - len(table)
        if need > 0:
            table.extend(self._alloc_blocks(need))
        self.seq_lens.setdefault(seq_id, 0)

    def append(self, seq_id: int, n_new: int) -> torch.Tensor:
        """为序列追加 n_new 个逻辑位置，返回它们的物理 slot（写入用）。"""
        start = self.seq_lens.get(seq_id, 0)
        end = start + n_new
        self.ensure_capacity(seq_id, end)
        slots = self.slots_for_logical(seq_id, start, end)
        self.seq_lens[seq_id] = end
        return slots

    def slots_for_logical(self, seq_id: int, start: int, end: int) -> torch.Tensor:
        """逻辑区间 [start, end) 对应的物理 slot。"""
        table = self.block_tables[seq_id]
        if end > self.num_blocks_for(len(table)) * self.block_size:
            raise IndexError(f"逻辑区间 [{start}, {end}) 超出已分配容量")
        idx = torch.arange(start, end, device=self.device)
        block_ids = torch.tensor(table, dtype=torch.long, device=self.device)
        blocks = block_ids[torch.div(idx, self.block_size, rounding_mode="floor")]
        return blocks * self.block_size + (idx % self.block_size)

    def free(self, seq_id: int) -> None:
        for block in self.block_tables.pop(seq_id, []):
            self._free_blocks.append(block)
        self.seq_lens.pop(seq_id, None)

    # ---------------------------------------------------------------- 读写
    def _flat(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self.k_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        return k, v

    def write(self, layer_idx: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        flat_k, flat_v = self._flat(layer_idx)
        flat_k[slots] = k.to(flat_k.dtype)
        flat_v[slots] = v.to(flat_v.dtype)

    def read_slots(self, layer_idx: int, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        flat_k, flat_v = self._flat(layer_idx)
        return flat_k[slots], flat_v[slots]

    def read_logical(
        self, layer_idx: int, seq_id: int, start: int, end: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.read_slots(layer_idx, self.slots_for_logical(seq_id, start, end))

    # ---------------------------------------------------------------- 工具
    def clone(self) -> "PagedKVCache":
        """深拷贝（验证时用来重放顺序解码，不污染原树的状态）。"""
        new = PagedKVCache(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            block_size=self.block_size,
            num_blocks=self.num_blocks,
            dtype=self.dtype,
            device=self.device,
        )
        for i in range(self.num_layers):
            new.k_cache[i].copy_(self.k_cache[i])
            new.v_cache[i].copy_(self.v_cache[i])
        new.block_tables = {sid: list(t) for sid, t in self.block_tables.items()}
        new.seq_lens = dict(self.seq_lens)
        new._free_blocks = deque(self._free_blocks)
        return new

    def memory_bytes(self) -> int:
        per = self.num_blocks * self.block_size * self.num_kv_heads * self.head_dim
        return 2 * self.num_layers * per * torch.empty((), dtype=self.dtype).element_size()
