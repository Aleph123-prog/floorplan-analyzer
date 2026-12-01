"""定位 .cuda() 卡在哪一步（GPT 建议的逐参数迁移探针）。

用法（在 SCOW 的 fpc-patch 目录下）：
    PYTHONPATH=src python -u tools/probe_cuda.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from train_seg import UNet  # noqa: E402

torch.backends.cudnn.enabled = False
t0 = time.time()

print("A: before cuda init", flush=True)
torch.cuda.init()
print(f"B: cuda init OK ({time.time()-t0:.2f}s)", flush=True)

t = time.time()
tiny = torch.ones(1).to("cuda")
torch.cuda.synchronize()
print(f"C: tiny transfer OK ({time.time()-t:.2f}s)", flush=True)

model = UNet()
n_params = sum(1 for _ in model.parameters())
print(f"模型参数张量数: {n_params}", flush=True)

for i, (name, param) in enumerate(model.named_parameters()):
    print(f"BEGIN [{i+1}/{n_params}] {name} {tuple(param.shape)}", flush=True)
    t = time.time()
    dst = torch.empty_like(param, device="cuda")
    torch.cuda.synchronize()
    print(f"  ALLOC OK ({time.time()-t:.2f}s)", flush=True)
    t = time.time()
    dst.copy_(param.detach(), non_blocking=False)
    torch.cuda.synchronize()
    print(f"  COPY OK ({time.time()-t:.2f}s)", flush=True)

print(f"D: 全部参数迁移成功（总 {time.time()-t0:.2f}s）", flush=True)
