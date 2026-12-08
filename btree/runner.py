"""tree attention 前缀树的构造流程。

流程（SPEC.md 实现步骤 1）：
  1. prefill prompt，得到分叉位置之前的全部 KV；
  2. 如需，先贪心解码到指定分叉位置 start_position；
  3. 取分叉位置分布的 top-k 作为树根（depth=1）；
  4. 逐层推进：把当前层所有节点一次性送进 tree attention（一个 ragged batch），
     得到每个节点对下一 token 的分布，再按策略展开成下一层；
  5. 所有树节点的 K/V 都留在 paged cache 里，后续层通过祖先掩码访问。

逐层推进是必要的：子节点的选择依赖父节点的输出分布，所以不能在一次 forward 里
把整棵树算完（这也是它与 Medusa/EAGLE 式"先建树再一次验证"的区别）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .attention import ForwardRequest, build_metadata
from .config import TreeConfig
from .modeling.llama import LlamaForCausalLM
from .paged_cache import PagedKVCache
from .prefix_tree import PrefixTree, select_candidates


@dataclass
class TreeBuildResult:
    tree: PrefixTree
    prompt_tokens: List[int]
    greedy_tokens: List[int]  # prefill 之后、到分叉点为止的贪心续写
    context_len: int  # 分叉点之前已缓存的 token 数
    branch_logits: torch.Tensor  # 分叉位置的分布 [vocab]
    node_logits: Dict[int, torch.Tensor] = field(default_factory=dict)  # keep_logits 时填充
    num_forward_calls: int = 0
    num_forward_tokens: int = 0


class TreeAttentionRunner:
    def __init__(
        self,
        model: LlamaForCausalLM,
        cache: PagedKVCache,
        tree_config: Optional[TreeConfig] = None,
        backend: str = "paged_flash",
        kv_chunk_tokens: Optional[int] = None,
        device: str | torch.device = "cpu",
    ):
        self.model = model
        self.cache = cache
        self.tree_config = tree_config or TreeConfig()
        self.backend = backend
        self.kv_chunk_tokens = kv_chunk_tokens
        self.device = torch.device(device)
        self.num_forward_calls = 0
        self.num_forward_tokens = 0

    # ---------------------------------------------------------------- 基础
    def forward(self, requests: List[ForwardRequest]) -> torch.Tensor:
        """一个 ragged batch 的 forward，返回 [total_q, vocab] logits。"""
        meta = build_metadata(self.cache, requests, self.device)
        input_ids = torch.tensor(
            [t for r in requests for t in r.token_ids], dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            logits = self.model(
                input_ids,
                meta,
                self.cache,
                backend=self.backend,
                kv_chunk_tokens=self.kv_chunk_tokens,
            )
        self.num_forward_calls += 1
        self.num_forward_tokens += int(input_ids.shape[0])
        return logits

    def prefill(self, seq_id: int, token_ids: List[int]) -> torch.Tensor:
        """因果 prefill，返回最后一个 token 的 logits。"""
        req = ForwardRequest(seq_id, list(token_ids), list(range(len(token_ids))))
        return self.forward([req])[-1]

    def decode(self, seq_id: int, token_id: int) -> torch.Tensor:
        """单 token 解码，返回该位置的 logits。"""
        pos = self.cache.seq_lens.get(seq_id, 0)
        req = ForwardRequest(seq_id, [token_id], [pos])
        return self.forward([req])[-1]

    # ---------------------------------------------------------------- 树
    def _tree_request(self, tree: PrefixTree, level: List[int]) -> ForwardRequest:
        """为某一层节点构造 ForwardRequest（含祖先掩码）。

        掩码列布局 = [公共前缀 context_len | 已缓存的树节点 | 本层节点]，
        与 cache 中的逻辑位置顺序一致（树节点按 BFS 下标顺序写入）。
        """
        depth = tree.nodes[level[0]].depth
        cached_nodes = [i for i, n in enumerate(tree.nodes) if n.depth < depth]
        anc = tree.ancestor_mask()
        cols = cached_nodes + level
        sub = anc[level][:, cols]  # [n_q, len(cached_nodes) + n_q]
        n_q = len(level)
        mask = torch.cat(
            [
                torch.ones(n_q, tree.context_len, dtype=torch.bool, device=self.device),
                sub.to(self.device),
            ],
            dim=1,
        )
        return ForwardRequest(
            seq_id=tree.seq_id,
            token_ids=[tree.nodes[i].token_id for i in level],
            positions=[tree.nodes[i].position for i in level],
            mask=mask,
        )

    def build_prefix_trees(
        self,
        prompts: Dict[int, List[int]],
        start_positions: Optional[Dict[int, int]] = None,
        tree_config: Optional[TreeConfig] = None,
    ) -> Dict[int, TreeBuildResult]:
        """对一批序列同时构造前缀树（每个 forward 都是一个 ragged batch）。"""
        cfg = tree_config or self.tree_config
        start_positions = start_positions or {}
        seq_ids = list(prompts)

        # 1) prefill
        reqs = [
            ForwardRequest(sid, list(prompts[sid]), list(range(len(prompts[sid]))))
            for sid in seq_ids
        ]
        logits = self.forward(reqs)
        offsets, total = [], 0
        for sid in seq_ids:
            offsets.append(total)
            total += len(prompts[sid])
        cur = {
            sid: logits[offsets[i] + len(prompts[sid]) - 1]
            for i, sid in enumerate(seq_ids)
        }

        # 2) 贪心解码到分叉点
        greedy: Dict[int, List[int]] = {sid: [] for sid in seq_ids}
        context_lens = {sid: len(prompts[sid]) for sid in seq_ids}
        targets = {sid: start_positions.get(sid, len(prompts[sid])) for sid in seq_ids}
        for sid in seq_ids:
            if targets[sid] < context_lens[sid]:
                raise ValueError(
                    f"seq {sid}: start_position={targets[sid]} 小于 prompt 长度 {context_lens[sid]}"
                )
        while True:
            active = [sid for sid in seq_ids if context_lens[sid] < targets[sid]]
            if not active:
                break
            toks = {sid: int(cur[sid].argmax()) for sid in active}
            for sid in active:
                greedy[sid].append(toks[sid])
            reqs = [
                ForwardRequest(sid, [toks[sid]], [context_lens[sid]]) for sid in active
            ]
            logits = self.forward(reqs)
            for i, sid in enumerate(active):
                cur[sid] = logits[i]
                context_lens[sid] += 1

        # 3) 树根 = 分叉位置分布的 top-k
        trees = {sid: PrefixTree(sid, context_lens[sid]) for sid in seq_ids}
        branch_logits = {sid: cur[sid].detach().clone() for sid in seq_ids}
        node_logits: Dict[int, Dict[int, torch.Tensor]] = {sid: {} for sid in seq_ids}
        for sid in seq_ids:
            ids, lps, ps, _ = select_candidates(
                cur[sid], cfg.top_k, cfg.min_prob, cfg.cumulative_prob
            )
            for t, lp, p in zip(ids, lps, ps):
                trees[sid].add(-1, t, lp, p)

        # 4) 逐层展开
        for depth in range(1, cfg.max_depth + 1):
            levels: Dict[int, List[int]] = {}
            reqs = []
            for sid in seq_ids:
                level = trees[sid].nodes_at_depth(depth)
                if not level:
                    continue
                levels[sid] = level
                reqs.append(self._tree_request(trees[sid], level))
            if not reqs:
                break
            logits = self.forward(reqs)

            row = 0
            for sid, level in levels.items():
                tree = trees[sid]
                for idx in level:
                    node = tree.nodes[idx]
                    ids, lps, ps, lg = select_candidates(
                        logits[row], cfg.top_k, cfg.min_prob, cfg.cumulative_prob
                    )
                    node.topk_token_ids = ids
                    node.topk_logprobs = lps
                    node.topk_probs = ps
                    node.topk_logits = lg
                    if cfg.keep_logits:
                        node_logits[sid][idx] = logits[row].detach().clone()
                    row += 1

            if depth == cfg.max_depth:
                break
            for sid, level in levels.items():
                tree = trees[sid]
                for idx in level:
                    node = tree.nodes[idx]
                    for t, lp, p in zip(
                        node.topk_token_ids, node.topk_logprobs, node.topk_probs
                    ):
                        if len(tree) >= cfg.max_nodes:
                            break
                        tree.add(idx, t, lp, p)

        return {
            sid: TreeBuildResult(
                tree=trees[sid],
                prompt_tokens=list(prompts[sid]),
                greedy_tokens=greedy[sid],
                context_len=context_lens[sid],
                branch_logits=branch_logits[sid],
                node_logits=node_logits[sid],
                num_forward_calls=self.num_forward_calls,
                num_forward_tokens=self.num_forward_tokens,
            )
            for sid in seq_ids
        }

    def build_prefix_tree(
        self,
        seq_id: int,
        prompt_tokens: List[int],
        start_position: Optional[int] = None,
        tree_config: Optional[TreeConfig] = None,
    ) -> TreeBuildResult:
        start = {seq_id: start_position} if start_position is not None else None
        return self.build_prefix_trees({seq_id: prompt_tokens}, start, tree_config)[seq_id]
