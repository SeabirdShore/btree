"""正确性验证：tree attention 的每个节点 logits 是否等于逐 token 顺序解码的结果。

这是"tree attention 忠实模仿 vLLM 原生推理"的核心检验：同一批 token，一次性用
树掩码算出来，和一个 token 一个 token 走标准 decode 算出来，应当只差浮点误差。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .modeling.llama import LlamaForCausalLM
from .paged_cache import PagedKVCache
from .runner import TreeAttentionRunner, TreeBuildResult


def verify_tree_against_sequential(
    model: LlamaForCausalLM,
    cache: PagedKVCache,
    result: TreeBuildResult,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    max_paths: Optional[int] = None,
    backend: str = "paged_flash",
    kv_chunk_tokens: Optional[int] = None,
    device: str | torch.device = "cpu",
    verbose: bool = False,
) -> Dict[str, object]:
    """对树的每条叶子路径重放顺序解码，比较每个节点的 logits。

    需要 result.node_logits 非空（构造时 TreeConfig.keep_logits=True）。
    """
    tree = result.tree
    if not result.node_logits:
        raise ValueError("需要 TreeConfig(keep_logits=True) 才能验证")

    leaves = tree.leaves()
    if max_paths is not None:
        leaves = leaves[:max_paths]

    per_path: List[Dict[str, object]] = []
    max_abs = 0.0
    max_rel = 0.0
    num_steps = 0
    for k, leaf in enumerate(leaves):
        fresh_cache = cache.clone()
        runner = TreeAttentionRunner(
            model, fresh_cache, backend=backend, kv_chunk_tokens=kv_chunk_tokens, device=device
        )
        seq_id = 1_000_000 + k
        logits = runner.prefill(seq_id, result.prompt_tokens)
        for tok in result.greedy_tokens:
            logits = runner.decode(seq_id, tok)

        path = tree.path_indices(leaf)
        step_diffs: List[float] = []
        for idx in path:
            logits = runner.decode(seq_id, tree.nodes[idx].token_id)
            ref = result.node_logits[idx]
            diff = (logits.float() - ref.float()).abs()
            denom = ref.float().abs().clamp_min(1e-6)
            abs_max = float(diff.max())
            rel_max = float((diff / denom).max())
            step_diffs.append(abs_max)
            max_abs = max(max_abs, abs_max)
            max_rel = max(max_rel, rel_max)
            num_steps += 1
        if verbose:
            print(f"  path {k}: tokens={tree.path_tokens(leaf)} max_abs={max(step_diffs):.3e}")
        per_path.append(
            {
                "leaf": leaf,
                "tokens": tree.path_tokens(leaf),
                "step_max_abs_diff": step_diffs,
            }
        )
        fresh_cache.free(seq_id)

    passed = max_abs <= atol + rtol * max(1.0, max_abs)
    return {
        "num_paths": len(leaves),
        "num_steps": num_steps,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "atol": atol,
        "rtol": rtol,
        "passed": bool(passed),
        "per_path": per_path,
    }
