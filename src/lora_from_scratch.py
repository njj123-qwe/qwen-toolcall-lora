"""Pure-Python / PyTorch LoRA from Scratch — 彻底吃透 LoRA 数学原理与权重合并机制.

核心公式：
    h = W_0 * x + (alpha / r) * B * (A * x)

面试高频考点：
1. 为什么 A 用高斯/Kaiming 初始化，而 B 必须初始化为全 0？
   - 训练第 0 步时 ΔW = B @ A = 0，保证微调起点与预训练原模型输出完全一致，避免初期梯度震荡破坏预训练知识。
2. 为什么推理时可以零额外延迟？
   - 通过 merge_weights() 将 W_merged = W_0 + (alpha / r) * (B @ A) 直接合入原线性层权重，推理结构与原模型 100% 相同。
3. 显存为什么大幅下降？
   - 主干权重 W_0 冻结（requires_grad=False），优化器（如 AdamW 需 2 份状态 m, v）只需为极小比例的 A、B 参数分配状态显存。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LoRAParamStats:
    total_params: int
    trainable_params: int
    trainable_ratio: float
    estimated_adamw_state_mb: float


def compute_lora_param_stats(
    in_features: int,
    out_features: int,
    rank: int,
    num_layers: int = 28,
    num_projections_per_layer: int = 7,
) -> LoRAParamStats:
    """Estimate trainable parameter ratio and AdamW optimizer memory for LoRA vs Full FT."""
    base_per_proj = in_features * out_features
    lora_per_proj = rank * (in_features + out_features)

    total_base = base_per_proj * num_projections_per_layer * num_layers
    total_lora = lora_per_proj * num_projections_per_layer * num_layers
    total_all = total_base + total_lora

    # AdamW stores fp32 master weight (4B) + m (4B) + v (4B) + grad (4B) ≈ 16 bytes/trainable param
    adamw_mb = (total_lora * 16) / (1024 * 1024)
    return LoRAParamStats(
        total_params=total_all,
        trainable_params=total_lora,
        trainable_ratio=round(total_lora / max(1, total_all), 6),
        estimated_adamw_state_mb=round(adamw_mb, 2),
    )


def build_torch_lora_linear_class() -> Any:
    """Dynamically return a PyTorch nn.Module implementation of LoRALinear when torch is installed."""
    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        """Drop-in replacement for nn.Linear with frozen base weights and trainable low-rank adapters."""

        def __init__(
            self,
            base_layer: nn.Linear,
            r: int = 16,
            lora_alpha: int = 32,
            lora_dropout: float = 0.05,
        ) -> None:
            super().__init__()
            if r <= 0:
                raise ValueError("LoRA rank r must be > 0")

            self.base_layer = base_layer
            self.in_features = base_layer.in_features
            self.out_features = base_layer.out_features
            self.r = r
            self.lora_alpha = lora_alpha
            self.scaling = lora_alpha / r
            self.merged = False

            # 1) 冻结预训练主干权重
            for param in self.base_layer.parameters():
                param.requires_grad = False

            # 2) 定义低秩矩阵 A (r x d_in) 与 B (d_out x r)
            self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
            self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()

            # Kaiming 均匀初始化 A，确保 B=0 时初始 ΔW = 0
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.merged:
                return self.base_layer(x)
            base_out = self.base_layer(x)
            lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
            return base_out + self.scaling * lora_out

        @torch.no_grad()
        def merge_weights(self) -> None:
            """Merge ΔW = (alpha / r) * (B @ A) into base_layer.weight for zero-overhead inference."""
            if self.merged:
                return
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data += delta_w.to(self.base_layer.weight.dtype)
            self.merged = True

        @torch.no_grad()
        def unmerge_weights(self) -> None:
            """Revert merged weights back to separate base + adapter form."""
            if not self.merged:
                return
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.data -= delta_w.to(self.base_layer.weight.dtype)
            self.merged = False

    return LoRALinear


if __name__ == "__main__":
    # 示例：估算 Qwen2.5-1.5B (hidden=1536, 28 layers, r=16) 的可训练参数占比
    stats = compute_lora_param_stats(in_features=1536, out_features=1536, rank=16, num_layers=28)
    print(f"总参数量(线性层): {stats.total_params:,}")
    print(f"LoRA 可训练参数量: {stats.trainable_params:,} ({stats.trainable_ratio:.2%})")
    print(f"AdamW 优化器状态显存估算: {stats.estimated_adamw_state_mb} MB")
