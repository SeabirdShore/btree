"""btree: 用 tree attention 枚举 batch 变化引起的 token 变异前缀树。

第一步原型（SPEC.md 实现步骤 1）：
    - paged KV cache + ragged batch 的 tree attention；
    - 以序列某个位置的前 top-k token 为根，按层展开前缀树。
"""

from .attention import (
    ForwardRequest,
    TreeAttentionMetadata,
    build_metadata,
    tree_attention,
)
from .config import CacheConfig, TreeConfig
from .modeling.llama import LlamaConfig, LlamaForCausalLM
from .paged_cache import PagedKVCache
from .prefix_tree import PrefixTree, TreeNode, select_candidates
from .runner import TreeAttentionRunner, TreeBuildResult
from .verify import verify_tree_against_sequential

__all__ = [
    "CacheConfig",
    "TreeConfig",
    "ForwardRequest",
    "TreeAttentionMetadata",
    "build_metadata",
    "tree_attention",
    "LlamaConfig",
    "LlamaForCausalLM",
    "PagedKVCache",
    "PrefixTree",
    "TreeNode",
    "select_candidates",
    "TreeAttentionRunner",
    "TreeBuildResult",
    "verify_tree_against_sequential",
]
