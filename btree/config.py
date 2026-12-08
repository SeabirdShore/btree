"""配置项：paged KV cache 与前缀树展开策略。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CacheConfig:
    """paged KV cache 配置，字段含义与 vLLM 的 CacheConfig 对齐。"""

    block_size: int = 16
    num_blocks: int = 4096
    # CPU 上默认 fp32；后续在 GPU 上复现 vLLM 时改成 float16 / bfloat16。
    dtype: str = "float32"
    device: str = "cpu"


@dataclass
class TreeConfig:
    """前缀树展开策略。

    注意：SPEC.md 的第 3 步才是"设计剪枝方案"，这里的 top_k / min_prob /
    cumulative_prob / max_nodes 只是第一步原型的占位策略，保证树能被构造出来。
    """

    # 现象观察：翻转通常发生在 top-1 ~ top-8，所以默认取 8。
    top_k: int = 8
    max_depth: int = 8
    # 整棵树的节点预算，防止组合爆炸。
    max_nodes: int = 256
    # 概率低于该阈值的候选不展开（0 表示不剪）。
    min_prob: float = 0.0
    # 每个节点保留的累计概率质量（1.0 表示只受 top_k 限制）。
    cumulative_prob: float = 1.0
    # 是否保存每个节点的完整 logits（验证 tree attention 正确性时需要）。
    keep_logits: bool = False
