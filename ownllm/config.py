"""設定檔（JSON）讀取與資料結構。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    tokenizer_path: str = "data/tokenizer/tokenizer.json"
    vocab_size: int = 8000
    min_frequency: int = 2
    val_ratio: float = 0.1
    seed: int = 1337
    repeat: dict = field(default_factory=dict)   # {資料群組(第一層子資料夾): 訓練時重複次數}


@dataclass
class ModelConfig:
    vocab_size: int = 0          # 0 = 由 tokenizer 決定
    block_size: int = 256        # context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 2000
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    save_interval: int = 200
    log_interval: int = 10
    amp: bool = True
    seed: int = 1337
    num_workers: int = 0
    train_stride: int = 0        # 0 = block_size // 2
    out_dir: str = "runs"
    time_budget_min: float = 0   # >0：依實測速度自動把 max_steps 調整到這個時間內跑完，時間到必定存檔結束
    init_from: str = ""          # 只載入權重（不含 optimizer）當作起點，用於「接續上一版繼續訓練」
    lora_r: int = 0              # >0：凍結基礎模型，只訓練 LoRA 外掛模組（秩 r）
    lora_alpha: float = 32.0


@dataclass
class Config:
    run_name: str = "run"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            run_name=d.get("run_name", "run"),
            data=DataConfig(**d.get("data", {})),
            model=ModelConfig(**d.get("model", {})),
            train=TrainConfig(**d.get("train", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, "r", encoding="utf-8-sig") as f:   # 容許記事本存檔產生的 BOM
            return cls.from_dict(json.load(f))

    def resolve(self, rel: str) -> Path:
        """將設定中的相對路徑解析為專案根目錄下的絕對路徑。"""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def run_dir(self) -> Path:
        return self.resolve(self.train.out_dir) / self.run_name
