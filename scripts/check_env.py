"""環境檢查：Python / PyTorch / CUDA / GPU / VRAM / 必要套件。"""
import _bootstrap  # noqa: F401
import platform
import sys

import torch


def main():
    ok = True
    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.release()})")
    print(f"PyTorch     : {torch.__version__} (CUDA build {torch.version.cuda})")
    print(f"CUDA 可用   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        print(f"GPU         : {p.name}  compute {p.major}.{p.minor}")
        print(f"VRAM        : 可用 {free / 2**20:.0f} MB / 總共 {total / 2**20:.0f} MB")
        x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        y = (x @ x).float().abs().mean().item()
        print(f"FP16 matmul : OK ({y:.3f})")
    else:
        print("GPU         : 無，將使用 CPU（速度會很慢）")
    for mod in ("numpy", "tokenizers", "tqdm"):
        try:
            m = __import__(mod)
            print(f"{mod:<12}: {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"{mod:<12}: 未安裝！")
            ok = False
    print("結果        :", "全部正常" if ok else "有缺少的套件")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
