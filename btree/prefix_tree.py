"""前缀树数据结构与候选 token 选择。

树的语义：以序列已缓存的 context_len 个 token 为公共前缀，树的根节点对应
position == context_len 处的候选 token；深度为 d 的节点对应 position
context_len + d - 1。节点按 BFS 顺序追加，因此"下标顺序 == 写入 KV cache 的
逻辑顺序"，这一点被 attention 掩码的构造直接依赖。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class TreeNode:
    index: int
    parent: int  # -1 表示直接挂在公共前缀之后（树根）
    token_id: int
    depth: int  # 树根为 1
    position: int  # 序列中的绝对位置 = context_len + depth - 1
    logprob: float  # 该 token 在父节点分布下的 logprob
    prob: float
    path_logprob: float  # 从树根到该节点的累计 logprob
    children: List[int] = field(default_factory=list)
    # 该节点预测的下一 token 候选（下一层展开时使用）
    topk_token_ids: Optional[List[int]] = None
    topk_logprobs: Optional[List[float]] = None
    topk_probs: Optional[List[float]] = None
    topk_logits: Optional[List[float]] = None

    @property
    def is_leaf(self) -> bool:
        return not self.children


class PrefixTree:
    def __init__(self, seq_id: int, context_len: int):
        self.seq_id = seq_id
        self.context_len = context_len
        self.nodes: List[TreeNode] = []

    # ---------------------------------------------------------------- 构造
    def add(self, parent: int, token_id: int, logprob: float, prob: float) -> TreeNode:
        if parent >= 0 and not (0 <= parent < len(self.nodes)):
            raise IndexError(f"非法父节点下标: {parent}")
        if parent >= 0 and len(self.nodes[parent].children) > 0:
            # 允许，但提醒：同一层内父节点的孩子必须连续追加，否则会破坏
            # "下标顺序 == cache 逻辑顺序"的假设。
            pass
        depth = 1 if parent < 0 else self.nodes[parent].depth + 1
        path_logprob = logprob if parent < 0 else self.nodes[parent].path_logprob + logprob
        node = TreeNode(
            index=len(self.nodes),
            parent=parent,
            token_id=token_id,
            depth=depth,
            position=self.context_len + depth - 1,
            logprob=logprob,
            prob=prob,
            path_logprob=path_logprob,
        )
        self.nodes.append(node)
        if parent >= 0:
            self.nodes[parent].children.append(node.index)
        return node

    def __len__(self) -> int:
        return len(self.nodes)

    # ---------------------------------------------------------------- 查询
    def parents(self) -> List[int]:
        return [n.parent for n in self.nodes]

    def depths(self) -> List[int]:
        return [n.depth for n in self.nodes]

    def token_ids(self) -> List[int]:
        return [n.token_id for n in self.nodes]

    def positions(self) -> List[int]:
        return [n.position for n in self.nodes]

    def nodes_at_depth(self, depth: int) -> List[int]:
        return [n.index for n in self.nodes if n.depth == depth]

    def leaves(self) -> List[int]:
        return [n.index for n in self.nodes if n.is_leaf]

    def path_indices(self, index: int) -> List[int]:
        """从树根到该节点的下标路径（含自身）。"""
        path: List[int] = []
        cur = index
        while cur >= 0:
            path.append(cur)
            cur = self.nodes[cur].parent
        path.reverse()
        return path

    def path_tokens(self, index: int) -> List[int]:
        return [self.nodes[i].token_id for i in self.path_indices(index)]

    def ancestor_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """[n, n] bool 矩阵：mask[i, j] 为 True 表示 j 是 i 的祖先或 i 自身。

        节点下标满足 parent < index，因此可以一路向上回溯。
        """
        n = len(self.nodes)
        mask = torch.zeros(n, n, dtype=torch.bool, device=device)
        for i, node in enumerate(self.nodes):
            j = i
            while j >= 0:
                mask[i, j] = True
                j = self.nodes[j].parent
        return mask

    # ---------------------------------------------------------------- 导出
    def summary(self) -> Dict[str, object]:
        depth_hist: Dict[int, int] = {}
        for n in self.nodes:
            depth_hist[n.depth] = depth_hist.get(n.depth, 0) + 1
        return {
            "seq_id": self.seq_id,
            "context_len": self.context_len,
            "num_nodes": len(self.nodes),
            "num_leaves": len(self.leaves()),
            "max_depth": max(depth_hist) if depth_hist else 0,
            "nodes_per_depth": {str(k): v for k, v in sorted(depth_hist.items())},
        }

    def to_dict(self) -> Dict[str, object]:
        return {
            "seq_id": self.seq_id,
            "context_len": self.context_len,
            "nodes": [
                {
                    "index": n.index,
                    "parent": n.parent,
                    "token_id": n.token_id,
                    "depth": n.depth,
                    "position": n.position,
                    "logprob": n.logprob,
                    "prob": n.prob,
                    "path_logprob": n.path_logprob,
                    "topk_token_ids": n.topk_token_ids,
                    "topk_logprobs": n.topk_logprobs,
                    "topk_probs": n.topk_probs,
                }
                for n in self.nodes
            ],
        }


def select_candidates(
    logits: torch.Tensor,
    top_k: int,
    min_prob: float = 0.0,
    cumulative_prob: float = 1.0,
) -> Tuple[List[int], List[float], List[float], List[float]]:
    """从一行 logits 中选出要展开的候选 token。

    返回 (token_ids, logprobs, probs, logits)，按概率降序，且 top-1 永远保留。
    """
    if logits.dim() != 1:
        raise ValueError(f"期望 1-D logits，实际 shape={tuple(logits.shape)}")
    logits = logits.detach().float()
    logprobs = torch.log_softmax(logits, dim=-1)
    k = max(1, min(top_k, logprobs.numel()))
    top_lp, top_idx = torch.topk(logprobs, k)
    probs = top_lp.exp()

    keep = probs >= min_prob
    if cumulative_prob < 1.0:
        cum = torch.cumsum(probs, dim=0)
        cutoff = int((cum < cumulative_prob).sum().item()) + 1
        keep[cutoff:] = False
    keep[0] = True  # top-1 永远保留，否则树会断掉

    idx = top_idx[keep]
    return (
        [int(t) for t in idx.tolist()],
        [float(v) for v in top_lp[keep].tolist()],
        [float(v) for v in probs[keep].tolist()],
        [float(v) for v in logits[idx].tolist()],
    )
