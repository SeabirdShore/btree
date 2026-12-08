"""第一步原型的命令行入口：构造并打印某个位置的前缀树。

用法示例：
  # 随机小模型（不下载任何权重，仅验证机制）
  python scripts/build_prefix_tree.py --prompt-tokens 1,5,7,9 --top-k 4 --max-depth 3

  # 本地 HF 权重目录（需自行准备好模型文件）
  python scripts/build_prefix_tree.py --model-path D:/models/Qwen2.5-0.5B \
      --prompt "Hello world" --top-k 8 --max-depth 6 --start-position 12

本脚本不会联网下载模型；--model-path 指向本地目录。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from btree.config import CacheConfig, TreeConfig
from btree.modeling.llama import LlamaConfig, LlamaForCausalLM
from btree.paged_cache import PagedKVCache
from btree.runner import TreeAttentionRunner
from btree.verify import verify_tree_against_sequential


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="tree attention 前缀树原型")
    p.add_argument("--model-path", type=str, default=None, help="本地 HF 权重目录（含 config.json 与 *.safetensors）")
    p.add_argument("--prompt", type=str, default=None, help="文本 prompt（需要 --tokenizer）")
    p.add_argument("--tokenizer", type=str, default=None, help="本地 tokenizer 目录（可选）")
    p.add_argument("--prompt-tokens", type=str, default="1,2,3,4", help="逗号分隔的 token id")
    p.add_argument("--start-position", type=int, default=None, help="在序列哪个位置分叉（默认 prompt 末尾）")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--max-nodes", type=int, default=128)
    p.add_argument("--min-prob", type=float, default=0.0)
    p.add_argument("--cumulative-prob", type=float, default=1.0)
    p.add_argument("--dtype", type=str, default="float32", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=2048)
    p.add_argument("--backend", type=str, default="paged_flash", choices=["paged_flash", "ref"])
    p.add_argument("--kv-chunk-tokens", type=int, default=None)
    p.add_argument("--verify", action="store_true", help="用顺序解码验证 tree attention")
    p.add_argument("--output", type=str, default=None, help="把树导出为 JSON")
    return p.parse_args()


def build_model(args: argparse.Namespace) -> LlamaForCausalLM:
    if args.model_path:
        return LlamaForCausalLM.from_pretrained(args.model_path, dtype=args.dtype, device=args.device)
    print("[btree] 未指定 --model-path：使用随机初始化的小模型（概率分布无意义，仅验证机制）")
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    return LlamaForCausalLM.random_init(config, seed=0, dtype=args.dtype).to(args.device)


def main() -> None:
    args = parse_args()
    model = build_model(args)

    if args.prompt is not None:
        if not args.tokenizer:
            raise SystemExit("--prompt 需要同时提供 --tokenizer（本地目录）")
        from transformers import AutoTokenizer  # 延迟导入

        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        prompt_tokens = tok.encode(args.prompt)
    else:
        prompt_tokens = [int(t) for t in args.prompt_tokens.split(",") if t.strip()]

    cache = PagedKVCache(
        num_layers=model.config.num_hidden_layers,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        dtype=args.dtype,
        device=args.device,
    )
    tree_cfg = TreeConfig(
        top_k=args.top_k,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        min_prob=args.min_prob,
        cumulative_prob=args.cumulative_prob,
        keep_logits=args.verify,
    )
    runner = TreeAttentionRunner(
        model, cache, tree_config=tree_cfg, backend=args.backend,
        kv_chunk_tokens=args.kv_chunk_tokens, device=args.device,
    )

    result = runner.build_prefix_tree(
        seq_id=0, prompt_tokens=prompt_tokens, start_position=args.start_position
    )
    tree = result.tree
    print("\n=== 前缀树 ===")
    print(json.dumps(tree.summary(), ensure_ascii=False, indent=2))
    print(f"prompt 长度 {len(prompt_tokens)}，贪心续写 {result.greedy_tokens}，"
          f"分叉位置 {result.context_len}")
    print(f"forward 次数 {result.num_forward_calls}，处理 token 数 {result.num_forward_tokens}")

    print("\n=== 叶子路径 ===")
    for leaf in tree.leaves():
        node = tree.nodes[leaf]
        print(f"  {tree.path_tokens(leaf)}  path_logprob={node.path_logprob:.4f}")

    if args.verify:
        print("\n=== 与顺序解码对比 ===")
        report = verify_tree_against_sequential(
            model, cache, result, backend=args.backend,
            kv_chunk_tokens=args.kv_chunk_tokens, device=args.device, verbose=True,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "per_path"},
                         ensure_ascii=False, indent=2))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(tree.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"\n已导出: {args.output}")


if __name__ == "__main__":
    main()
