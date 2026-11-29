"""LoRA 外掛模組：基礎模型（例如 NEXUX-1 General）的權重完全凍結，只訓練每層旁邊的一對小矩陣 A、B。

輸出 = 原本的 Linear(x) + (x @ Aᵀ @ Bᵀ) × (alpha / r)
- 訓練：只更新 A、B，基礎模型的一般對話能力不會被蓋掉。
- 匯出：只存 A、B（幾 MB），回答時把 B @ A × scale 加回基礎權重即可（merge）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

TARGETS = ("attn.qkv", "attn.proj", "ffn.fc", "ffn.proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))   # B 從 0 開始：一開始輸出和基礎模型完全相同
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def inject(model: nn.Module, r: int, alpha: float) -> int:
    """把每個 block 的目標 Linear 換成 LoRALinear，並凍結所有原本的參數。回傳可訓練參數量。"""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        for path in TARGETS:
            parent_name, child = path.split(".")
            parent = getattr(blk, parent_name)
            lin = getattr(parent, child)
            if not isinstance(lin, LoRALinear):
                setattr(parent, child, LoRALinear(lin, r, alpha).to(lin.weight.device))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_state(model: nn.Module) -> dict:
    """只取出 LoRA 參數：{"blocks.0.attn.qkv.lora_A": tensor, ...}"""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_A" in k or ".lora_B" in k}


def base_state(model: nn.Module) -> dict:
    """把注入後的鍵名（xxx.base.weight）還原成原本的鍵名（xxx.weight），不含 LoRA。"""
    return {k.replace(".base.", "."): v for k, v in model.state_dict().items() if ".lora_" not in k}


def merge(base_sd: dict, lora_sd: dict, scale: float) -> dict:
    """回答用：把 B @ A × scale 加進基礎權重，得到一份一般格式的權重（不改動 base_sd 本身）。"""
    out = dict(base_sd)
    for k in [k for k in lora_sd if k.endswith(".lora_A")]:
        mod = k[: -len(".lora_A")]
        A, B = lora_sd[k].float(), lora_sd[mod + ".lora_B"].float()
        w = out[mod + ".weight"]
        out[mod + ".weight"] = (w.float() + (B @ A) * scale).to(w.dtype)
    return out
