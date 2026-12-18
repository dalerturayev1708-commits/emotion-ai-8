"""Step 2 (GPU venv with PyTorch): train a 48px CNN from scratch.

Only the train split is used for learning and only the validation split for
choosing the best epoch. The test split is never loaded here.

    python train.py --data fer48.npz --arch vgg --out runs/vgg --epochs 80
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_OUT = 7  # sigma has no photos; export.py puts it back as an impossible class
SIGMA = 4


def pick_device(name: str):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if name in ("auto", "dml"):
        try:
            import torch_directml

            return torch_directml.device(torch_directml.default_device())
        except ImportError:
            if name == "dml":
                raise
    return torch.device("cpu")


class ConvBN(nn.Module):
    def __init__(self, i, o, k=3, s=1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        return self.bn(self.conv(x))


class VGG(nn.Module):
    """Four conv blocks + two dense layers."""

    def __init__(self, widths=(64, 128, 256, 512), convs=(2, 2, 3, 3), drop=0.5):
        super().__init__()
        c, self.blocks = 1, nn.ModuleList()
        for w, n in zip(widths, convs):
            self.blocks.append(nn.ModuleList([ConvBN(c if j == 0 else w, w) for j in range(n)]))
            c = w
        self.fc = nn.Linear(c * 9, 512)
        self.out = nn.Linear(512, N_OUT)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        for b in self.blocks:
            for layer in b:
                x = F.relu(layer(x))
            x = F.max_pool2d(x, 2)
        x = self.drop(torch.flatten(x, 1))
        return self.out(self.drop(F.relu(self.fc(x))))


class Res(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.a, self.b = ConvBN(i, o, 3, s), ConvBN(o, o)
        self.short = ConvBN(i, o, 1, s) if (s != 1 or i != o) else None

    def forward(self, x):
        y = self.b(F.relu(self.a(x)))
        return F.relu(y + (x if self.short is None else self.short(x)))


class ResNet(nn.Module):
    """ResNet-18 layout with a full-resolution stem for 48px faces."""

    def __init__(self, widths=(64, 128, 256, 512), n=2, drop=0.4):
        super().__init__()
        self.stem, c, self.blocks = ConvBN(1, widths[0]), widths[0], nn.ModuleList()
        for k, w in enumerate(widths):
            for j in range(n):
                self.blocks.append(Res(c, w, 2 if (j == 0 and k > 0) else 1))
                c = w
        self.out = nn.Linear(c, N_OUT)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = F.relu(self.stem(x))
        for b in self.blocks:
            x = b(x)
        return self.out(self.drop(x.mean((2, 3))))


ARCHS = {"vgg": VGG, "resnet": ResNet}


def normalise(x):  # per-image standardisation is avoided: the exported graph must match exactly
    return (x - 127.5) / 64.0


def augment(x, g):
    """Random flip, rotation, zoom, shift, brightness/contrast and one erased patch (CPU)."""
    n = len(x)
    u = lambda a, b, *s: torch.rand(n, *s, generator=g) * (b - a) + a  # noqa: E731
    ang, zoom = u(-15, 15) * math.pi / 180, u(0.85, 1.15)
    flip = (torch.rand(n, generator=g) < 0.5).float() * 2 - 1
    th = torch.zeros(n, 2, 3)
    th[:, 0, 0], th[:, 0, 1], th[:, 0, 2] = flip * torch.cos(ang) * zoom, -torch.sin(ang) * zoom, u(-0.16, 0.16)
    th[:, 1, 0], th[:, 1, 1], th[:, 1, 2] = flip * torch.sin(ang) * zoom, torch.cos(ang) * zoom, u(-0.16, 0.16)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * u(0.7, 1.3, 1, 1, 1) + m + u(-25, 25, 1, 1, 1)).clamp(0, 255)
    hw, cx, cy = u(3, 9, 1, 1, 1), u(0, 48, 1, 1, 1), u(0, 48, 1, 1, 1)
    r = torch.arange(48.0)
    hole = ((r.view(1, 1, 48, 1) - cy).abs() < hw) & ((r.view(1, 1, 1, 48) - cx).abs() < hw)
    return torch.where(hole & (torch.rand(n, 1, 1, 1, generator=g) < 0.5), m.expand_as(x), x)


@torch.no_grad()
def predict(model, x, dev, flip=False):
    model.eval()
    out = []
    for i in range(0, len(x), 256):
        b = normalise(x[i : i + 256].float())
        z = F.log_softmax(model(b.to(dev)).cpu(), 1)
        if flip:
            z = (z + F.log_softmax(model(b.flip(3).to(dev)).cpu(), 1)) / 2
        out.append(z)
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=ARCHS, default="vgg")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--mixup", type=float, default=0.2)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=0, help="speed test: stop each epoch after N steps")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    dev = pick_device(a.device)
    d = np.load(a.data)
    to7 = lambda y: torch.from_numpy(np.where(y > SIGMA, y - 1, y))  # noqa: E731
    xt, yt = torch.from_numpy(d["x_train"])[:, None], to7(d["y_train"])
    xv, yv = torch.from_numpy(d["x_validation"])[:, None], to7(d["y_validation"])

    model = ARCHS[a.arch]().to(dev)
    ema = ARCHS[a.arch]().to(dev)
    ema.load_state_dict(model.state_dict())
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}],
                          lr=a.lr, momentum=0.9, nesterov=True, foreach=False)
    steps = len(xt) // a.batch
    steps = min(steps, a.max_steps) if a.max_steps else steps
    total, warm, it, best = a.epochs * steps, 3 * steps, 0, 0.0
    params = sum(p.numel() for p in model.parameters())
    print(f"{a.arch} on {dev}: {params:,} parameters, {steps} steps/epoch", flush=True)
    hist = {k: [] for k in ("epoch", "loss", "accuracy", "val_loss", "val_accuracy", "lr", "phase", "seconds")}
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.from_numpy(rng.permutation(len(xt)))
        tot = torch.zeros((), device=dev)
        hit = torch.zeros((), device=dev)
        for s in range(steps):
            idx = perm[s * a.batch : (s + 1) * a.batch]
            x, y = augment(xt[idx].float(), g), F.one_hot(yt[idx], N_OUT).float()
            hard = yt[idx]
            lam = float(rng.beta(a.mixup, a.mixup)) if a.mixup else 1.0
            lam = max(lam, 1 - lam)
            j = torch.randperm(len(x), generator=g)
            x, y = lam * x + (1 - lam) * x[j], lam * y + (1 - lam) * y[j]
            y = y * (1 - a.smooth) + a.smooth / N_OUT
            lr = a.lr * (it + 1) / warm if it < warm else a.lr * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))
            for gr in opt.param_groups:
                gr["lr"] = lr
            z = model(normalise(x).to(dev))
            loss = -(F.log_softmax(z, 1) * y.to(dev)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            it += 1
            k = min(a.ema, (1 + it) / (10 + it))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(k).add_(p.detach() * (1 - k))
                for (_, be), (_, b) in zip(ema.named_buffers(), model.named_buffers()):
                    if be.dtype.is_floating_point:
                        be.mul_(k).add_(b * (1 - k))
            tot += loss.detach()
            hit += (z.detach().argmax(1) == hard.to(dev)).float().mean()
        zv = predict(ema, xv, dev)
        acc = float((zv.argmax(1) == yv).float().mean())
        vl = float(F.nll_loss(zv, yv))
        row = (ep, float(tot) / steps, float(hit) / steps, vl, acc, lr, "full", round(time.time() - t0, 2))
        for k_, v in zip(hist, row):
            hist[k_].append(v)
        star = ""
        if acc > best:
            best, star = acc, " *"
            np.savez(out / "best.npz", **{k_: v.cpu().numpy() for k_, v in ema.state_dict().items() if v.dtype.is_floating_point})
        (out / "history.json").write_text(json.dumps(hist))
        (out / "meta.json").write_text(json.dumps({**vars(a), "params": params, "best_val_accuracy": best, "device_used": str(dev), "fingerprint": str(d["fingerprint"])}))
        print(f"epoch {ep}/{a.epochs} loss {row[1]:.4f} acc {row[2]:.4f} | val_loss {vl:.4f} val_acc {acc:.4f} | {row[7]}s{star}", flush=True)


if __name__ == "__main__":
    main()
