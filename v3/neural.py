"""Small single-device models. No text encoder downloads. Valid positions are causal."""

import os, time, random
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file, load_file
from cyberguard.common import dump, csvout, require, sha, memory_mib
from cyberguard.local import hardware
from .features import Features, ordinary, targets, events
from .cohort import data, plan
from .queue import path, receipt
from .learn import threshold

NAMES = ("autoencoder", "denoising", "gru", "transformer", "combined_encoder")


def seed():
    n = plan()["seed"]
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


class Detector(nn.Module):
    def __init__(self, name, dim):
        super().__init__()
        self.name = name
        self.reconstruct = name in NAMES[:2]
        if self.reconstruct:
            self.ae = nn.Sequential(
                nn.Linear(dim, 24),
                nn.GELU(),
                nn.Linear(24, 8),
                nn.GELU(),
                nn.Linear(8, 24),
                nn.GELU(),
                nn.Linear(24, dim),
            )
        elif name == "gru":
            self.rnn = nn.GRU(35, 24, batch_first=True)
            self.head = nn.Linear(24, 1)
        else:
            self.embed = nn.Linear(35, 24)
            self.block = nn.TransformerEncoderLayer(24, 4, dim_feedforward=48, dropout=0.1, batch_first=True)
            self.register_buffer("mask", torch.triu(torch.ones(32, 32, dtype=torch.bool), 1))
            self.head = nn.Linear(24 + (dim if name == "combined_encoder" else 0), 1)

    def forward(self, z, e, n):
        if self.reconstruct:
            return self.ae(z)
        if self.name == "gru":
            h, _ = self.rnn(e)
        else:
            # Right padding is always strictly after the selected position.
            h = self.block(self.embed(e), src_mask=self.mask)
        last = h[torch.arange(len(n), device=n.device), n - 1]
        if self.name == "combined_encoder":
            last = torch.cat([last, z], dim=1)
        return self.head(last).flatten()

    def loss(self, z, e, n, y):
        noise = 0.12 * torch.randn_like(z) if self.training and self.name == "denoising" else 0.0
        a = self(z + noise, e, n)
        if self.reconstruct:
            return (a - z).square().mean(1)
        return nn.functional.binary_cross_entropy_with_logits(a, y, reduction="none")

    def score(self, z, e, n):
        a = self(z, e, n)
        return (a - z).square().mean(1) if self.reconstruct else a.sigmoid()


def tensors(f, X, device):
    ev, l = zip(*(events(x) for x in X))
    return (
        torch.tensor(f.transform(X, "ordinary"), device=device, dtype=torch.float32),
        torch.tensor(np.stack(ev), device=device),
        torch.tensor(l, device=device),
    )


def predict(f, X):
    seed()
    p = path("neural")
    meta = receipt("neural")
    inputs = tensors(f, X, "cuda")
    scores = {}
    for name in NAMES:
        checkpoint = p / (name + ".safetensors")
        require(sha(checkpoint) == meta["hashes"][name], "checkpoint")
        model = Detector(name, inputs[0].size(1)).cuda().eval()
        model.load_state_dict(load_file(checkpoint))
        with torch.no_grad():
            scores[name] = model.score(*inputs).cpu().numpy().astype(float)
    return scores


def run(folder, stage):
    hw = hardware(torch, os.environ)
    seed()
    conf = plan()
    x, y = data("train")
    v, g = data("validation")
    f = Features().fit(x, y)
    tensors_tr = tensors(f, x, "cuda") + (torch.tensor(targets(y), device="cuda", dtype=torch.float32),)
    tensors_v = tensors(f, v, "cuda") + (torch.tensor(targets(g), device="cuda", dtype=torch.float32),)
    logs, stats, hashes = [], [], {}
    for name in NAMES:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        m = Detector(name, tensors_tr[0].size(1)).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01)
        tr = torch.tensor(np.where(ordinary(y))[0] if m.reconstruct else np.arange(len(y)), device="cuda")
        va = torch.tensor(np.where(ordinary(g))[0] if m.reconstruct else np.arange(len(g)), device="cuda")
        best = float("inf")
        checkpoint = folder / (name + ".safetensors")
        for epoch in range(conf["epochs"]):
            m.train()
            losses = []
            for idx in tr[torch.randperm(len(tr), device="cuda")].split(64):
                loss = m.loss(*(a[idx] for a in tensors_tr)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 2)
                opt.step()
                losses.append(loss.item() * len(idx))
            m.eval()
            with torch.no_grad():
                err = m.loss(*(a[va] for a in tensors_v)).mean().item()
            require(np.isfinite(err), "validation divergence")
            logs.append(dict(model=name, epoch=epoch + 1, train=sum(losses) / len(tr), validation=err))
            if err < best - 1.0e-5:
                best, at = err, epoch
                save_file(m.state_dict(), checkpoint)
            elif epoch - at >= conf["patience"]:
                break
        train = time.perf_counter() - start
        m.load_state_dict(load_file(checkpoint))
        hashes[name] = sha(checkpoint)
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            a = m.score(*tensors_v[:3]).cpu().numpy()
        ms = 1000 * (time.perf_counter() - t)
        require(np.isfinite(a).all(), "neural output")
        stats.append(
            dict(
                model=name,
                parameters=sum(p.numel() for p in m.parameters()),
                fit_n=len(tr),
                epochs=epoch + 1,
                best_epoch=at + 1,
                val_loss=best,
                last_val_loss=err,
                training_s=train,
                batch_ms=ms,
                n=len(v),
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_process_mib=memory_mib(),
                ordinary_mean=a[ordinary(g)].mean(),
                unsafe_mean=a[targets(g) == 1].mean(),
                **threshold(targets(g), a.astype(float)),
            )
        )
        print(name, at + 1, train, flush=True)
        del opt, m
    csvout(folder / "training.csv", logs)
    csvout(folder / "timing.csv", stats)
    dump(
        folder / "architecture.json",
        dict(models=NAMES, hardware=hw, seed=conf["seed"], units=24, heads=4, lr=0.002, checksums=hashes),
    )
    return dict(validated=True, hashes=hashes, hardware=hw)
