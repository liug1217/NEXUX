"""NEXUX-1 的模型與訓練設定，從 configs/*.yaml 讀入。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    max_seq_len: int = 1024
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ffn_hidden: int = 0          # 0 = 自動設為約 8/3 × d_model（SwiGLU 慣例）
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True  # 輸入與輸出共用詞嵌入，省參數
    norm_eps: float = 1e-5

    def __post_init__(self):
        if self.ffn_hidden <= 0:
            h = int(8 * self.d_model / 3)
            self.ffn_hidden = (h + 63) // 64 * 64
        if self.d_model % self.n_heads:
            raise ValueError("d_model 必須能被 n_heads 整除")

    def param_count(self) -> int:
        """精確計算參數量（與 NexuxLM 實際建出來的參數完全一致，不需要 PyTorch）。"""
        d, h = self.d_model, self.ffn_hidden
        per_layer = 4 * d * d + 3 * d * h + 2 * d  # 注意力 qkv+proj、SwiGLU 三個矩陣、兩個 RMSNorm
        embed = self.vocab_size * d
        head = 0 if self.tie_embeddings else self.vocab_size * d
        return embed + head + self.n_layers * per_layer + d  # 最後一個 RMSNorm


@dataclass
class TrainConfig:
    stage: str = "pretrain"      # pretrain = 預訓練；sft = 對話微調
    out_dir: str = "checkpoints/nexux1"
    data_dir: str = "data/processed"
    tokenizer_path: str = "tokenizer/nexux_tokenizer.json"
    sft_files: list = field(default_factory=list)  # [{path: ..., repeat: N}]
    sft_val_ratio: float = 0.02
    init_from: str = ""          # sft 用：從哪個預訓練 checkpoint 開始

    batch_size: int = 16         # 每張 GPU 每次的筆數
    grad_accum: int = 4          # 累積幾次梯度才更新一次
    max_steps: int = 10000
    lr: float = 0.0006
    min_lr: float = 0.00006
    warmup_steps: int = 500
    # 學習率排程：wsd（預設，適合持續訓練）或 cosine
    #   wsd = warmup → 穩定 → 最後 decay_ratio 比例的步數才下降。
    #   穩定期結束時會存 ckpt_stable.pt，下一輪持續訓練從這裡接，不會被「已降溫」的權重拖累。
    lr_schedule: str = "wsd"
    decay_ratio: float = 0.2
    run_name: str = ""           # 這一輪訓練的名稱（寫進訓練紀錄），例如 round1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    eval_interval: int = 500
    eval_steps: int = 50
    save_interval: int = 500
    log_interval: int = 20
    max_hours: float = 11.0      # Kaggle 單次上限約 12 小時，提早存檔停下
    dtype: str = "fp16"          # fp16（T4/P100）、bf16（A100 等）、fp32
    compile: bool = False        # torch.compile，T4 上效益有限，預設關閉
    seed: int = 1337

    def __post_init__(self):
        if self.stage not in ("pretrain", "sft"):
            raise ValueError("stage 必須是 pretrain 或 sft")
        if self.lr_schedule not in ("wsd", "cosine"):
            raise ValueError("lr_schedule 必須是 wsd 或 cosine")


def load_config(path: str) -> tuple[ModelConfig, TrainConfig]:
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ModelConfig(**(raw.get("model") or {})), TrainConfig(**(raw.get("train") or {}))
