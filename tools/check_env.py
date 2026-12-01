"""环境检查 —— 上 SCOW 国产卡的第一件事。

用法： python3 tools/check_env.py
把输出整段贴给队友/老师，谁都不用猜环境到底通没通。
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<失败: {e}>"


def main() -> None:
    print("=" * 60)
    print("Python :", sys.version.split()[0])
    print("系统   :", platform.platform())

    print("-" * 60)
    try:
        import torch
        print("PyTorch:", torch.__version__)
        print("CUDA可用:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("设备数 :", torch.cuda.device_count())
            for i in range(torch.cuda.device_count()):
                print(f"  GPU[{i}]:", torch.cuda.get_device_name(i))
                props = torch.cuda.get_device_properties(i)
                print("          显存 %.1f GB, SM %d" % (props.total_memory / 1e9, props.multi_processor_count))
        else:
            print("警告：CUDA 不可用。国产卡请确认装的是厂商适配版 torch，而不是官方 CUDA 版。")
    except ImportError:
        print("PyTorch: 未安装")

    print("-" * 60)
    found = False
    for cmd in (["nvidia-smi"], ["ixsmi"], ["cnmon"], ["rocm-smi"]):
        if shutil.which(cmd[0]):
            print(f"[{cmd[0]}]")
            print(run(cmd))
            found = True
            break
    if not found:
        print("没找到 GPU 监控命令（nvidia-smi / ixsmi / cnmon / rocm-smi）。")

    print("-" * 60)
    for mod in ("mmcv", "mmdet", "mmengine", "cv2", "numpy", "scipy", "lightgbm", "torch_geometric"):
        try:
            m = __import__(mod)
            print(f"{mod:16s} OK  {getattr(m, '__version__', '?')}")
        except Exception:  # noqa: BLE001
            print(f"{mod:16s} 缺失")

    print("=" * 60)
    print("判读标准：")
    print("  1) torch.cuda.is_available() 为 True 且能打印设备名 -> 环境通")
    print("  2) False / 报错 -> 先找信息网络中心，别自己重装驱动")
    print("  3) mmcv/mmdet 缺失是正常的，先跑通 L0 基线再说")


if __name__ == "__main__":
    main()
