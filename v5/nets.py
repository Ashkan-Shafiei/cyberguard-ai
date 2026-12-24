"""Cross-fitted neural classifiers. Selection never uses test or shift targets."""

import os, time
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
from .common import read, labels, folds, SPLITS, require, csvout

NAMES = ("mlp", "weighted", "focal", "gru", "transformer", "graph")


class Model(nn.Module):
    def __init__(self, name, width):
        super().__init__()
        self.name = name
        self.base = nn.Sequential(nn.Linear(width, 32), nn.SiLU())
        extra = 0
        if name == "gru":
            self.sequence = nn.GRU(2, 16, batch_first=True)
            extra = 16
        if name == "transformer":
            self.embed = nn.Linear(2, 16)
            self.pos = nn.Parameter(torch.randn(1, 6, 16) * 0.05)
            self.layer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
            extra = 16
        if name == "graph":
            self.mix = nn.Sequential(nn.Linear(32, 16), nn.SiLU())
            extra = 32
        self.head = nn.Sequential(nn.Linear(32 + extra, 24), nn.SiLU(), nn.Linear(24, 4))

    def forward(self, x, h, links):
        z = self.base(x)
        if self.name in ("gru", "transformer"):
            seq = h.flatten(0, 1)
            if self.name == "gru":
                context = self.sequence(seq)[0][:, -1]
            else:
                context = self.layer(self.embed(seq) + self.pos).mean(1)
            z = torch.cat([z, context.reshape(*x.shape[:2], 16)], -1)
        if self.name == "graph":
            # Row -> source mean -> row. Preserve left/right namespace.
            emb = self.mix(z)
            pooled = (links.transpose(1, 2) @ emb) / links.sum(1).unsqueeze(-1).clamp_min(1)
            z = torch.cat([z, links[:, :, :6] @ pooled[:, :6], links[:, :, 6:] @ pooled[:, 6:]], -1)
        return self.head(z)


def fit(d, pilot=False):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "one GPU required")
    device = torch.cuda.get_device_name()
    if os.getenv("SLURM_JOB_ID"):
        require("2080 Ti" in device and torch.cuda.get_device_capability() == (7, 5), "RTX type")
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    train = read("train")["features"][:128]
    mu, sd = train.mean((0, 1)), train.std((0, 1)).clip(0.001)

    def inputs(split):
        x = read(split)
        sl = slice(0, 640) if pilot else slice(None)
        a = (x["features"][sl] - mu) / sd
        src = x["source"][sl]
        links = np.zeros((*src.shape[:2], 12), np.float32)
        np.put_along_axis(links, src, 1.0, axis=-1)
        return [torch.as_tensor(z, device="cuda") for z in (a, x["past"][sl], links)]

    data = {s: inputs(s) for s in (("train",) if pilot else SPLITS)}
    target = torch.as_tensor(labels("train"), device="cuda")
    report = []
    for j, name in enumerate(NAMES):
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        scores = {s: np.zeros((*a[0].shape[:2], 4), float) for s, a in data.items()}
        for k, (fit_idx, held) in enumerate(folds()):
            seed = 803 + j * 10 + k
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Model(name, len(mu)).cuda()
            opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.005)
            if pilot:
                fit_idx = fit_idx[:16]
            for epoch in range(1 if pilot else 8):
                net.train()
                for batch in torch.as_tensor(rng.permutation(fit_idx), device="cuda").split(16):
                    pred = net(*(a[batch] for a in data["train"])).reshape(-1, 4)
                    y = target[batch].flatten()
                    err = nn.functional.cross_entropy(pred, y, reduction="none")
                    if name == "weighted":
                        err = err * torch.where(y > 0, 1.8, 1.0)
                    if name == "focal":
                        err = err * (1 - torch.exp(-err)) ** 2
                    loss = err.mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            net.eval()
            with torch.no_grad():
                for split, a in data.items():
                    indices = held if split == "train" else np.arange(len(a[0]))
                    result = (
                        torch.cat(
                            [
                                net(*(z[b] for z in a)).softmax(-1)
                                for b in torch.as_tensor(indices, device="cuda").split(96)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                    require(
                        np.isfinite(result).all() and np.allclose(result.sum(-1), 1), "prediction quality"
                    )
                    scores[split][indices] += result / (1 if split == "train" else 4)
            if pilot:
                break
            save_file(
                {t: v.cpu().contiguous() for t, v in net.state_dict().items()},
                str(d / f"{name}_{k}.safetensors"),
            )
        if not pilot:
            scores["train"] = scores["train"][128:]
            require(all(np.allclose(a.sum(-1), 1) for a in scores.values()), "missing OOF rows")
            np.savez(d / (name + ".npz"), **scores)
        report.append(
            dict(
                model=name,
                parameters=sum(t.numel() for t in net.parameters()),
                seconds=time.monotonic() - start,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
        print(report[-1], flush=True)
    csvout(d / "timing.csv", report)
    return dict(validated=True, pilot=pilot, models=list(NAMES), device=device, torch=str(torch.__version__))


def run(d):
    return fit(d, d.name.split("-")[0] == "pilot")
