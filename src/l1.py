"""L1：图注意力网络（GAT）做图元分类。

比 L0 多用的信息：图元之间的关系（相接、近邻）。纯 torch 实现，
不依赖 torch_geometric（平台环境里没装，装起来还容易和国产卡打架）。

用法：
    python3 src/l1.py --epochs 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_svg            # noqa: E402
from aggregate import aggregate           # noqa: E402
from graph import build_edges             # noqa: E402
from pq import panoptic_quality           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "synthetic"
CATS = ["wall", "door", "window", "furniture"]
CAT2ID = {c: i for i, c in enumerate(CATS)}


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, residual: bool = True):
        super().__init__()
        self.h, self.d = heads, out_dim
        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.res = nn.Linear(in_dim, heads * out_dim, bias=False) if residual and in_dim != heads * out_dim else None
        self.norm = nn.LayerNorm(heads * out_dim)

    def forward(self, x, adj, edge_attr=None):
        n = x.size(0)
        h = self.lin(x).view(n, self.h, self.d)
        s = (h * self.a_src).sum(-1)[:, None, :] + (h * self.a_dst).sum(-1)[None, :, :]
        s = F.leaky_relu(s, 0.2)
        s = s.masked_fill(~adj.unsqueeze(-1), -1e9)
        alpha = torch.softmax(s, dim=1)
        out = torch.einsum("ijh,jhd->ihd", alpha, h).reshape(n, self.h * self.d)
        if self.res is not None:
            out = out + self.res(x)
        return self.norm(F.elu(out))


class GAT(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, hidden: int = 32, heads: int = 4, layers: int = 2):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList()
        d = hidden
        for _ in range(layers):
            self.layers.append(GATLayer(d, hidden, heads))
            d = hidden * heads
        self.out = nn.Linear(d, n_cls)

    def forward(self, x, adj, edge_attr=None):
        x = F.elu(self.inp(x))
        for layer in self.layers:
            x = layer(x, adj, edge_attr)
        return self.out(x)


def load_dataset(files):
    graphs = []
    for svg in files:
        ann = json.loads(svg.with_suffix(".json").read_text())
        prims = load_svg(str(svg))
        X = np.stack([p.feature_vector() for p in prims])
        y = np.array([CAT2ID[p["category"]] for p in ann["primitives"]], dtype=np.int64)
        ei, ea = build_edges(prims)
        n = len(prims)
        adj = torch.zeros(n, n, dtype=torch.bool)
        if ei.shape[1]:
            adj[ei[0], ei[1]] = True
        graphs.append({
            "svg": svg, "prims": prims, "X": X, "y": y, "adj": adj,
            "pid": [p["id"] for p in ann["primitives"]],
            "inst": [p["instance"] for p in ann["primitives"]],
            "cat": [p["category"] for p in ann["primitives"]],
        })
    return graphs


def make_instances(prims, labels, inst_names_by_pid, prim_cats):
    """把预测标签 + 聚合结果转成 PQ 需要的 (category, set(pid))。"""
    insts = aggregate(prims, labels, eps=3.0)
    return insts


def evaluate(model, graphs, device, verbose=False):
    model.eval()
    out = []
    with torch.no_grad():
        for g in graphs:
            x = torch.tensor(g["X"], dtype=torch.float32, device=device)
            adj = g["adj"].to(device)
            logits = model(x, adj)
            pred = logits.argmax(-1).cpu().numpy()
            labels = [CATS[int(i)] for i in pred]
            pred_insts = aggregate(g["prims"], labels, eps=3.0)

            gt: dict[str, set] = {}
            gt_cat: dict[str, str] = {}
            for pid, name, cat in zip(g["pid"], g["inst"], g["cat"]):
                gt.setdefault(name, set()).add(pid)
                gt_cat[name] = cat
            gt_insts = [(gt_cat[k], v) for k, v in gt.items()]

            r = panoptic_quality(pred_insts, gt_insts, kind="primitive")
            out.append(r)
            if verbose:
                print(f"  {g['svg'].name}: pq={r['pq']:.3f}")
    agg = {k: float(np.mean([r[k] for r in out])) for k in out[0]}
    return agg, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    files = sorted(DATA.glob("*.svg"))
    if not files:
        sys.exit("没有合成数据，先跑 python3 tools/make_synthetic.py")
    graphs = load_dataset(files)
    n_val = max(1, len(graphs) // 10)
    val, train = graphs[:n_val], graphs[n_val:]

    model = GAT(graphs[0]["X"].shape[1], len(CATS), args.hidden, args.heads).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        total, cnt = 0.0, 0
        for g in train:
            x = torch.tensor(g["X"], dtype=torch.float32, device=device)
            adj = g["adj"].to(device)
            y = torch.tensor(g["y"], device=device)
            logits = model(x, adj)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(y)
            cnt += len(y)
        if ep % 50 == 0 or ep == 1:
            acc = evaluate(model, val, device)[1]
            print(f"ep {ep:3d}  loss={total/cnt:.4f}  val_pq={np.mean([r['pq'] for r in acc]):.3f}")
    agg, _ = evaluate(model, val, device, verbose=True)
    print(f"\n=== L1 结果 ===")
    print(f"  PQ={agg['pq']:.4f}  SQ={agg['sq']:.4f}  RQ={agg['rq']:.4f}")


if __name__ == "__main__":
    main()
