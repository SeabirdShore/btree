"""模型实现（纯 PyTorch，CPU 可跑）。"""

from .llama import LlamaConfig, LlamaForCausalLM

__all__ = ["LlamaConfig", "LlamaForCausalLM"]
