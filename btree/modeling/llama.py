"""Llama 家族（Llama / Qwen2 等）的最小实现，权重可从 HF safetensors 加载。

刻意不依赖 transformers：手写 RMSNorm / RoPE(neox) / GQA / SwiGLU，计算路径与
vLLM 的 Llama 实现一致，attention 走 btree.attention.tree_attention。
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..attention import TreeAttentionMetadata, tree_attention
from ..paged_cache import PagedKVCache, resolve_dtype


@dataclass
class LlamaConfig:
    vocab_size: int = 32000
    hidden_size: int = 256
    intermediate_size: int = 688
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 4096
    tie_word_embeddings: bool = False
    attention_bias: bool = False

    @classmethod
    def from_hf_config(cls, d: Dict[str, object]) -> "LlamaConfig":
        num_heads = int(d["num_attention_heads"])
        return cls(
            vocab_size=int(d.get("vocab_size", 32000)),
            hidden_size=int(d["hidden_size"]),
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=num_heads,
            num_key_value_heads=int(d.get("num_key_value_heads", num_heads)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(d.get("rope_theta", 10000.0)),
            max_position_embeddings=int(d.get("max_position_embeddings", 4096)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            attention_bias=bool(d.get("attention_bias", False)),
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf).to(orig_dtype)


def compute_rope_cache(
    head_dim: int, max_positions: int, theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    )
    t = torch.arange(max_positions, device=device).float()
    freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """neox 风格 RoPE。x: [n, num_heads, head_dim]，cos/sin: [n, head_dim/2]。"""
    d = x.shape[-1]
    xf = x.float()
    x1 = xf[..., : d // 2]
    x2 = xf[..., d // 2 :]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat((out1, out2), dim=-1).to(x.dtype)


class LlamaAttention(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: PagedKVCache,
        meta: TreeAttentionMetadata,
        layer_idx: int,
        backend: str,
        kv_chunk_tokens: Optional[int],
    ) -> torch.Tensor:
        n = hidden.shape[0]
        q = self.q_proj(hidden).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).view(n, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden).view(n, self.num_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 与 vLLM 一致：先写 paged cache，再由 kernel 从 cache 读（含新 token）
        cache.write(layer_idx, meta.slot_mapping, k, v)
        attn_out = tree_attention(
            q, cache, meta, layer_idx, backend=backend, kv_chunk_tokens=kv_chunk_tokens
        )
        return self.o_proj(attn_out.reshape(n, self.num_heads * self.head_dim))


class LlamaMLP(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.self_attn = LlamaAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: PagedKVCache,
        meta: TreeAttentionMetadata,
        layer_idx: int,
        backend: str,
        kv_chunk_tokens: Optional[int],
    ) -> torch.Tensor:
        residual = hidden
        hidden = self.self_attn(
            self.input_layernorm(hidden), cos, sin, cache, meta, layer_idx, backend, kv_chunk_tokens
        )
        hidden = residual + hidden
        residual = hidden
        hidden = self.mlp(self.post_attention_layernorm(hidden))
        return residual + hidden


class LlamaForCausalLM(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = compute_rope_cache(
            config.head_dim, config.max_position_embeddings, config.rope_theta, torch.device("cpu")
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    # ---------------------------------------------------------------- 前向
    def _rope(self, positions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 0
        if max_pos > self.rope_cos.shape[0]:
            cos, sin = compute_rope_cache(
                self.config.head_dim,
                max(max_pos, self.config.max_position_embeddings),
                self.config.rope_theta,
                positions.device,
            )
            self.rope_cos = cos.to(self.rope_cos.device)
            self.rope_sin = sin.to(self.rope_sin.device)
        return self.rope_cos[positions], self.rope_sin[positions]

    def forward(
        self,
        input_ids: torch.Tensor,
        meta: TreeAttentionMetadata,
        cache: PagedKVCache,
        backend: str = "paged_flash",
        kv_chunk_tokens: Optional[int] = None,
    ) -> torch.Tensor:
        """input_ids: [total_q]；返回每个 query token 的 logits [total_q, vocab]。"""
        hidden = self.embed_tokens(input_ids)
        cos, sin = self._rope(meta.positions)
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, cos, sin, cache, meta, i, backend, kv_chunk_tokens)
        hidden = self.norm(hidden)
        return self.lm_head(hidden)

    # ---------------------------------------------------------------- 权重
    def _hf_name_map(self) -> Dict[str, str]:
        mapping = {"model.embed_tokens.weight": "embed_tokens.weight"}
        for i in range(self.config.num_hidden_layers):
            p = f"model.layers.{i}."
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mapping[p + f"self_attn.{proj}.weight"] = f"layers.{i}.self_attn.{proj}.weight"
                if self.config.attention_bias and proj != "o_proj":
                    mapping[p + f"self_attn.{proj}.bias"] = f"layers.{i}.self_attn.{proj}.bias"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mapping[p + f"mlp.{proj}.weight"] = f"layers.{i}.mlp.{proj}.weight"
            mapping[p + "input_layernorm.weight"] = f"layers.{i}.input_layernorm.weight"
            mapping[p + "post_attention_layernorm.weight"] = f"layers.{i}.post_attention_layernorm.weight"
        mapping["model.norm.weight"] = "norm.weight"
        mapping["lm_head.weight"] = "lm_head.weight"
        return mapping

    def load_hf_state_dict(self, sd: Dict[str, torch.Tensor]) -> Tuple[List[str], List[str], List[str]]:
        """按 HF 命名加载权重，返回 (loaded, missing, unexpected)。"""
        own = dict(self.named_parameters())
        mapping = self._hf_name_map()
        loaded: List[str] = []
        missing: List[str] = []
        for hf_name, our_name in mapping.items():
            if our_name not in own:
                continue
            if hf_name not in sd:
                missing.append(hf_name)
                continue
            tensor = sd[hf_name]
            if tuple(tensor.shape) != tuple(own[our_name].shape):
                raise ValueError(
                    f"{hf_name} shape {tuple(tensor.shape)} 与 {our_name} "
                    f"{tuple(own[our_name].shape)} 不匹配"
                )
            with torch.no_grad():
                own[our_name].copy_(tensor.to(own[our_name].dtype))
            loaded.append(hf_name)
        if self.config.tie_word_embeddings and "lm_head.weight" not in sd:
            with torch.no_grad():
                self.lm_head.weight.copy_(self.embed_tokens.weight)
        unexpected = [k for k in sd if k not in mapping]
        return loaded, missing, unexpected

    @classmethod
    def from_pretrained(
        cls, path: str, dtype: str | torch.dtype = "float32", device: str | torch.device = "cpu"
    ) -> "LlamaForCausalLM":
        """从 HF 目录加载（config.json + *.safetensors），不联网。"""
        from safetensors.torch import load_file  # 延迟导入，未用到模型时无需安装

        with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
            hf_config = json.load(f)
        model = cls(LlamaConfig.from_hf_config(hf_config))
        sd: Dict[str, torch.Tensor] = {}
        for fpath in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            sd.update(load_file(fpath, device="cpu"))
        loaded, missing, unexpected = model.load_hf_state_dict(sd)
        if missing:
            raise RuntimeError(f"缺少权重: {missing[:8]}{' ...' if len(missing) > 8 else ''}")
        if unexpected:
            print(f"[btree] 忽略未识别的权重: {unexpected[:8]}")
        model = model.to(device=torch.device(device), dtype=resolve_dtype(dtype))
        model.eval()
        return model

    @classmethod
    def random_init(cls, config: LlamaConfig, seed: int = 0, dtype: str | torch.dtype = "float32") -> "LlamaForCausalLM":
        """随机初始化的小模型，仅用于验证 tree attention 的机制，不代表真实分布。"""
        torch.manual_seed(seed)
        model = cls(config)
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(mean=0.0, std=0.02)
        model = model.to(dtype=resolve_dtype(dtype))
        model.eval()
        return model
