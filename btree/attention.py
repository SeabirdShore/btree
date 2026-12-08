"""tree attention：paged KV cache + ragged batch，数值路径模仿 vLLM。

与 vLLM 原生推理的对应关系：
  * 一次 forward 处理一个 ragged batch：所有序列的 query token 拍平成一维，
    用 query_start_locs 划分（vLLM 的 FlashAttentionMetadata.query_start_loc）。
  * 每个序列有独立的 block table 与 seq_len；新 token 的 K/V 先按 slot_mapping
    写入 paged cache，再由 attention kernel 从 cache 中按页读取。
  * tree attention 复用同一个 paged kernel：序列的 query 长度 > 1，掩码只作用在
    "对角 query block"上，公共前缀部分保持全可见——这正是 vLLM 里 spec-decode
    tree mask 的用法。
  * 数值上用 online softmax + fp32 累加（FlashAttention 的做法），并按
    kv_chunk_tokens 分块读页；分块边界会改变归约顺序，这正是后续研究
    "batch 变化引起数值变异"时需要控制的变量。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch

from .paged_cache import PagedKVCache


@dataclass
class ForwardRequest:
    """一个序列在本次 forward 中要计算的 query token。

    mask: [n_query, context_len + n_query] 的 bool 张量，True 表示可见；
          None 表示普通因果掩码（缓存全可见 + query 内部下三角）。
    """

    seq_id: int
    token_ids: List[int]
    positions: List[int]
    mask: Optional[torch.Tensor] = None


@dataclass
class TreeAttentionMetadata:
    seq_ids: List[int]
    query_start_locs: List[int]  # 长度 = num_seqs + 1
    context_lens: List[int]  # 本次 forward 之前已缓存的 token 数
    query_lens: List[int]
    seq_lens: List[int]  # context_len + query_len
    max_query_len: int
    max_seq_len: int
    block_tables: List[List[int]]
    slot_mapping: torch.Tensor  # [total_q] 新 token 的物理 slot
    attn_mask: torch.Tensor  # [total_q, max_seq_len] bool，按逻辑位置排列
    positions: torch.Tensor  # [total_q] RoPE 位置

    @property
    def num_seqs(self) -> int:
        return len(self.seq_ids)

    @property
    def total_query_len(self) -> int:
        return int(self.slot_mapping.shape[0])

    def query_slice(self, i: int) -> slice:
        return slice(self.query_start_locs[i], self.query_start_locs[i + 1])


def causal_mask(context_len: int, query_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(query_len, context_len + query_len, dtype=torch.bool, device=device)
    mask[:, context_len:] = torch.tril(
        torch.ones(query_len, query_len, dtype=torch.bool, device=device)
    )
    return mask


def build_metadata(
    cache: PagedKVCache, requests: List[ForwardRequest], device: torch.device | str = "cpu"
) -> TreeAttentionMetadata:
    """把一批 ForwardRequest 变成 vLLM 风格的 attention metadata（会推进 cache 长度）。"""
    if not requests:
        raise ValueError("requests 不能为空")
    device = torch.device(device)

    seq_ids: List[int] = []
    query_start_locs: List[int] = [0]
    context_lens: List[int] = []
    query_lens: List[int] = []
    seq_lens: List[int] = []
    masks: List[torch.Tensor] = []
    slots: List[torch.Tensor] = []
    positions: List[int] = []

    for req in requests:
        n_q = len(req.token_ids)
        if n_q == 0:
            raise ValueError(f"seq {req.seq_id} 的 query 为空")
        if len(req.positions) != n_q:
            raise ValueError(f"seq {req.seq_id} 的 positions 长度与 token 数不一致")
        ctx = cache.seq_lens.get(req.seq_id, 0)
        if req.mask is None:
            mask = causal_mask(ctx, n_q, device)
        else:
            mask = req.mask.to(device)
            if tuple(mask.shape) != (n_q, ctx + n_q):
                raise ValueError(
                    f"seq {req.seq_id} 的 mask shape={tuple(mask.shape)}，"
                    f"期望 {(n_q, ctx + n_q)}"
                )
        slot = cache.append(req.seq_id, n_q)

        seq_ids.append(req.seq_id)
        context_lens.append(ctx)
        query_lens.append(n_q)
        seq_lens.append(ctx + n_q)
        masks.append(mask)
        slots.append(slot)
        positions.extend(req.positions)
        query_start_locs.append(query_start_locs[-1] + n_q)

    max_seq_len = max(seq_lens)
    padded = []
    for mask, seq_len in zip(masks, seq_lens):
        if seq_len < max_seq_len:
            pad = torch.zeros(mask.shape[0], max_seq_len - seq_len, dtype=torch.bool, device=device)
            padded.append(torch.cat([mask, pad], dim=1))
        else:
            padded.append(mask)

    return TreeAttentionMetadata(
        seq_ids=seq_ids,
        query_start_locs=query_start_locs,
        context_lens=context_lens,
        query_lens=query_lens,
        seq_lens=seq_lens,
        max_query_len=max(query_lens),
        max_seq_len=max_seq_len,
        block_tables=[list(cache.block_tables[sid]) for sid in seq_ids],
        slot_mapping=torch.cat(slots).to(torch.long),
        attn_mask=torch.cat(padded, dim=0),
        positions=torch.tensor(positions, dtype=torch.long, device=device),
    )


def _repeat_kv(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """GQA：把 KV head 复制到 query head 数。x: [n, num_kv_heads, head_dim]"""
    if x.shape[1] == num_heads:
        return x
    if num_heads % x.shape[1] != 0:
        raise ValueError(f"num_heads={num_heads} 不能被 num_kv_heads={x.shape[1]} 整除")
    return x.repeat_interleave(num_heads // x.shape[1], dim=1)


def _attention_ref(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    seq_id: int,
    seq_len: int,
    mask: torch.Tensor,
    num_heads: int,
    scale: float,
    kv_chunk_tokens: Optional[int],
) -> torch.Tensor:
    """参考实现：整段 gather + 显式掩码 + softmax，用作数值 ground truth。"""
    slots = cache.slots_for_logical(seq_id, 0, seq_len)
    k, v = cache.read_slots(layer_idx, slots)
    k = _repeat_kv(k, num_heads).float()
    v = _repeat_kv(v, num_heads).float()

    scores = torch.einsum("qhd,khd->hqk", q.float(), k) * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", probs, v)
    return out.to(q.dtype)


def _attention_paged_flash(
    q: torch.Tensor,
    cache: PagedKVCache,
    layer_idx: int,
    seq_id: int,
    seq_len: int,
    mask: torch.Tensor,
    num_heads: int,
    scale: float,
    kv_chunk_tokens: Optional[int],
) -> torch.Tensor:
    """vLLM/FlashAttention 风格：按页分块读 KV，online softmax，fp32 累加。"""
    if kv_chunk_tokens is None:
        kv_chunk_tokens = cache.block_size * 8
    qf = q.float()
    n_q, num_heads_, head_dim = qf.shape
    device = qf.device

    m_i = torch.full((n_q, num_heads_), float("-inf"), dtype=torch.float32, device=device)
    l_i = torch.zeros((n_q, num_heads_), dtype=torch.float32, device=device)
    acc = torch.zeros((n_q, num_heads_, head_dim), dtype=torch.float32, device=device)

    for start in range(0, seq_len, kv_chunk_tokens):
        end = min(start + kv_chunk_tokens, seq_len)
        slots = cache.slots_for_logical(seq_id, start, end)
        k, v = cache.read_slots(layer_idx, slots)
        k = _repeat_kv(k, num_heads).float()
        v = _repeat_kv(v, num_heads).float()

        scores = torch.einsum("qhd,khd->hqk", qf, k) * scale
        scores = scores.masked_fill(~mask[:, start:end].unsqueeze(0), float("-inf"))

        m_new = torch.maximum(m_i, scores.amax(dim=-1))
        # 整块都被掩掉时 m_new 仍是 -inf，需要避免 (-inf) - (-inf) = nan
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        p = torch.exp(scores - m_safe.unsqueeze(-1))
        alpha = torch.where(torch.isinf(m_i), torch.zeros_like(m_i), torch.exp(m_i - m_safe))

        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("hqk,khd->qhd", p, v)
        m_i = m_new

    out = acc / l_i.unsqueeze(-1).clamp_min(torch.finfo(torch.float32).tiny)
    return out.to(q.dtype)


_BACKENDS = {
    "ref": _attention_ref,
    "paged_flash": _attention_paged_flash,
}


def tree_attention(
    q: torch.Tensor,
    cache: PagedKVCache,
    meta: TreeAttentionMetadata,
    layer_idx: int,
    backend: str = "paged_flash",
    kv_chunk_tokens: Optional[int] = None,
    scale: Optional[float] = None,
) -> torch.Tensor:
    """对整个 ragged batch 做 tree attention。

    q: [total_q, num_heads, head_dim]，已经做完 RoPE；新 token 的 K/V 必须已经
    通过 cache.write 写入 slot_mapping 指向的位置。
    返回 [total_q, num_heads, head_dim]。
    """
    if backend not in _BACKENDS:
        raise ValueError(f"未知 backend: {backend}，可选 {list(_BACKENDS)}")
    if q.shape[0] != meta.total_query_len:
        raise ValueError("q 的 token 数与 metadata 不一致")
    num_heads = q.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    kernel = _BACKENDS[backend]
    out = torch.empty_like(q)
    for i in range(meta.num_seqs):
        qs = meta.query_slice(i)
        seq_id = meta.seq_ids[i]
        seq_len = meta.seq_lens[i]
        mask = meta.attn_mask[qs, :seq_len]
        out[qs] = kernel(q[qs], cache, layer_idx, seq_id, seq_len, mask, num_heads, scale, kv_chunk_tokens)
    return out
