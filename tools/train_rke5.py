#!/usr/bin/env python3
"""Train an RKE5 net (HalfKAv2_hm, 32 king buckets, pairwise FT, 16-32-32 head).

Mirrors src/rke5.rs exactly: unit-scale float math, then export to the int
format with the same scales (FT x255 i16, hidden x127 i8/i32, out/PSQT
x16129 i32). Loss is Stockfish's sf loss (lambda blend), as in src/train.rs.

Usage:
  python3 tools/train_rke5.py --cache D:\rke5_cache\train1.npz --out nets\rke5_test.bin \
      --epochs 1 --batch 4096 --lr 1e-4 --lambda 0.9 --wd 1e-4 --seed 7 --limit-batches 50
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from rke5_data import INPUTS, MAX_FEATS, PAD, load

H = 512
L2 = 16
L3 = 32
OB = 8
L1IN = H

# Stockfish nnue-pytorch LossParams defaults (model/config.py), same as train.rs
SF_IN_OFFSET = 285.2706341467852
SF_IN_SCALING = 295.6539508488627
SF_OUT_OFFSET = 289.1258344152218
SF_OUT_SCALING = 379.98724077106635
SF_POW_EXP = 2.4340402395048404
SF_QP_ASYMMETRY = 0.22866886710086187

K = 400.0 / math.log(10)
PSQ_SCALE = 127 * 127


def sf_win_prob(cp, offset, scaling):
    a = (cp - offset) / scaling
    b = (-cp - offset) / scaling
    return 0.5 * (1.0 + torch.sigmoid(a) - torch.sigmoid(b))


def sf_loss(z, cp_stm, res_stm, lam):
    scorenet = z * K
    qf = sf_win_prob(scorenet, SF_IN_OFFSET, SF_IN_SCALING)
    pf = sf_win_prob(cp_stm, SF_OUT_OFFSET, SF_OUT_SCALING)
    pt = pf * lam + res_stm * (1.0 - lam)
    e = pt - qf
    ae = e.abs().clamp(min=1e-6)
    loss = ae.pow(SF_POW_EXP)
    asym = torch.where(qf > pt, 1.0 + SF_QP_ASYMMETRY, torch.ones_like(e))
    return (loss * asym).mean()


class SparseFT(torch.autograd.Function):
    """Dual-perspective FT accumulation with sparse gradients.

    idx_w/idx_b: [B, 32] int64 (PAD already replaced by 0), mask_w/mask_b:
    [B, 32] bool. Forward accumulates ft rows into per-perspective [B, H]
    accumulators; backward scatters the accumulator gradients into a dense
    [INPUTS, H] gradient, so no [B, 32, H] tensors are retained.
    """

    @staticmethod
    def forward(ctx, ft, ft_bias, idx_w, idx_b, mask_w, mask_b):
        b = idx_w.shape[0]
        h = ft.shape[1]
        acc_w = ft_bias.unsqueeze(0).expand(b, h).clone()
        acc_b = ft_bias.unsqueeze(0).expand(b, h).clone()
        for j in range(idx_w.shape[1]):
            acc_w.index_add_(0, idx_w[:, j], ft[idx_w[:, j]] * mask_w[:, j].unsqueeze(1).to(ft.dtype))
            acc_b.index_add_(0, idx_b[:, j], ft[idx_b[:, j]] * mask_b[:, j].unsqueeze(1).to(ft.dtype))
        ctx.save_for_backward(idx_w, idx_b, mask_w, mask_b)
        ctx.shape = ft.shape
        return acc_w, acc_b

    @staticmethod
    def backward(ctx, gw, gb):
        idx_w, idx_b, mask_w, mask_b = ctx.saved_tensors
        gf = torch.zeros(ctx.shape, dtype=gw.dtype, device=gw.device)
        for j in range(idx_w.shape[1]):
            gf.index_add_(0, idx_w[:, j], gw * mask_w[:, j].unsqueeze(1).to(gw.dtype))
            gf.index_add_(0, idx_b[:, j], gb * mask_b[:, j].unsqueeze(1).to(gb.dtype))
        return gf, gw.sum(0) + gb.sum(0), None, None, None, None


class RKE5(nn.Module):
    def __init__(self):
        super().__init__()
        self.ft = nn.Parameter(torch.empty(INPUTS, H))
        self.ft_bias = nn.Parameter(torch.zeros(H))
        self.l1 = nn.Parameter(torch.empty(L2, L1IN))
        self.l1_bias = nn.Parameter(torch.zeros(L2))
        self.l2 = nn.Parameter(torch.empty(OB, L2, 2, L3))
        self.l2_bias = nn.Parameter(torch.zeros(OB, L3))
        self.out_w = nn.Parameter(torch.empty(OB, L3))
        self.out_bias = nn.Parameter(torch.zeros(OB))
        self.psq = nn.Parameter(torch.empty(INPUTS, OB))
        nn.init.normal_(self.ft, 0.0, 0.05)
        nn.init.normal_(self.l1, 0.0, 0.05)
        nn.init.normal_(self.l2, 0.0, 0.18)
        nn.init.normal_(self.out_w, 0.0, 0.18)
        nn.init.normal_(self.psq, 0.0, 0.05)

    def forward(self, idx_w, idx_b, bucket, cp_stm, res_stm, stm_white):
        mask_w = idx_w != PAD
        mask_b = idx_b != PAD
        iw = torch.where(mask_w, idx_w, torch.zeros_like(idx_w))
        ib = torch.where(mask_b, idx_b, torch.zeros_like(idx_b))
        acc_w, acc_b = SparseFT.apply(self.ft, self.ft_bias, iw, ib, mask_w, mask_b)

        pw = acc_w.clamp(0.0, 1.0)
        pb = acc_b.clamp(0.0, 1.0)
        ww = pw[:, : H // 2] * pw[:, H // 2:]
        wb = pb[:, : H // 2] * pb[:, H // 2:]
        both = torch.cat([ww, wb], dim=1)
        swapped = torch.cat([wb, ww], dim=1)
        pairwise = torch.where(stm_white.unsqueeze(1), both, swapped)

        h1 = torch.clamp(pairwise @ self.l1.t() + self.l1_bias, 0.0, 1.0)
        h2_pre = torch.einsum("bn,bnm->bm", h1 * h1, self.l2[bucket][:, :, 0, :]) + torch.einsum("bn,bnm->bm", h1, self.l2[bucket][:, :, 1, :]) + self.l2_bias[bucket]
        h2 = torch.clamp(h2_pre, 0.0, 1.0)

        b = idx_w.shape[0]
        ar = torch.arange(b, device=idx_w.device)
        psq_w_all = self.psq[iw]  # [B, 32, OB]
        psq_b_all = self.psq[ib]
        psq_w = (psq_w_all[ar, :, bucket] * mask_w).sum(1)
        psq_b = (psq_b_all[ar, :, bucket] * mask_b).sum(1)
        psq_diff = torch.where(stm_white, psq_w - psq_b, psq_b - psq_w) * 0.5

        z = (h2 * self.out_w[bucket]).sum(1) + self.out_bias[bucket] + psq_diff
        return z


def batch_from_indices(data, idxs, device):
    iw = torch.from_numpy(data["idx_w"][idxs].astype(np.int64)).to(device)
    ib = torch.from_numpy(data["idx_b"][idxs].astype(np.int64)).to(device)
    bucket = torch.from_numpy(data["bucket"][idxs].astype(np.int64)).to(device)
    cp = torch.from_numpy(data["cp"][idxs].astype(np.float32)).to(device)
    res = torch.from_numpy(data["result"][idxs].astype(np.float32)).to(device)
    sw = torch.from_numpy(data["stm_white"][idxs]).to(device)
    cp_stm = torch.where(sw, cp, -cp)
    res_stm = torch.where(sw, res, 1.0 - res)
    return iw, ib, bucket, cp_stm, res_stm, sw


@torch.no_grad()
def evaluate(model, data, val_idx, lam, device, batch=8192):
    model.eval()
    total_loss = 0.0
    total_abs = 0.0
    total_sign = 0
    n = 0
    for s in range(0, len(val_idx), batch):
        idxs = val_idx[s:s + batch]
        iw, ib, bucket, cp_stm, res_stm, sw = batch_from_indices(data, idxs, device)
        z = model(iw, ib, bucket, cp_stm, res_stm, sw)
        total_loss += sf_loss(z, cp_stm, res_stm, lam).item() * len(idxs)
        cp_pred = z * K
        total_abs += (cp_pred - cp_stm).abs().sum().item()
        total_sign += ((cp_pred > 0) == (cp_stm > 0)).sum().item()
        n += len(idxs)
    model.train()
    return total_loss / n, total_abs / n, total_sign / n


def export(net, path):
    ft = net.ft.detach().cpu().numpy().astype(np.float32)
    ft_bias = net.ft_bias.detach().cpu().numpy().astype(np.float32)
    l1 = net.l1.detach().cpu().numpy().astype(np.float32)
    l1_bias = net.l1_bias.detach().cpu().numpy().astype(np.float32)
    l2 = net.l2.detach().cpu().numpy().astype(np.float32)
    l2_bias = net.l2_bias.detach().cpu().numpy().astype(np.float32)
    out_w = net.out_w.detach().cpu().numpy().astype(np.float32)
    out_bias = net.out_bias.detach().cpu().numpy().astype(np.float32)
    psq = net.psq.detach().cpu().numpy().astype(np.float32)

    def q16(x):
        return np.round(x * 255).clip(-32768, 32767).astype("<i2")

    def q8(x):
        return np.round(x * 127).clip(-128, 127).astype("<i1")

    def q32(x):
        return np.round(x).clip(-2147483648, 2147483647).astype("<i4")

    ft_i = q16(ft)
    ft_bias_i = q16(ft_bias)
    l1_i = q8(l1)
    l1_bias_i = q32(l1_bias * 127)
    l2_i = q8(l2)
    l2_bias_i = q32(l2_bias * 127)
    out_w_i = q8(out_w)
    out_bias_i = q32(out_bias * PSQ_SCALE)
    psq_i = q32(psq * PSQ_SCALE)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"RKE5\x01\x00\x00\x00")
        import struct
        f.write(struct.pack("<7I", INPUTS, H, L2, OB, 255, 127, L3))
        ft_bias_i.tofile(f)
        ft_i.tofile(f)
        l1_bias_i.tofile(f)
        l1_i.tofile(f)
        l2_bias_i.tofile(f)
        l2_i.tofile(f)
        out_bias_i.tofile(f)
        out_w_i.tofile(f)
        psq_i.tofile(f)
    print(f"exported {path}: ft={ft_i.shape} l1={l1_i.shape} l2={l2_i.shape} psq={psq_i.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--val", type=int, default=20000)
    ap.add_argument("--limit-batches", type=int, default=0, help="cap batches per epoch (0 = all)")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    data = load(a.cache)
    n = len(data["cp"])
    print(f"cache {a.cache}: {n} rows")

    g = np.random.default_rng(a.seed)
    perm = g.permutation(n)
    val_idx = np.sort(perm[: min(a.val, n // 10)])
    train_idx = perm[min(a.val, n // 10):]

    model = RKE5().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = len(train_idx) // a.batch
    total_steps = max(1, steps_per_epoch * a.epochs)
    warmup = 200

    def lr_at(step):
        if step <= warmup:
            return a.lr * step / warmup
        t = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return a.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t)))

    step = 0
    t0 = time.time()
    seen = 0
    model.train()
    for epoch in range(a.epochs):
        order = np.random.default_rng(a.seed + epoch).permutation(train_idx)
        for b in range(0, len(order) - a.batch + 1, a.batch):
            if a.limit_batches and (epoch * steps_per_epoch + b // a.batch) >= a.limit_batches:
                break
            idxs = order[b:b + a.batch]
            iw, ib, bucket, cp_stm, res_stm, sw = batch_from_indices(data, idxs, device)
            lr = lr_at(step)
            for grp in opt.param_groups:
                grp["lr"] = lr
            opt.zero_grad(set_to_none=True)
            z = model(iw, ib, bucket, cp_stm, res_stm, sw)
            loss = sf_loss(z, cp_stm, res_stm, a.lam)
            loss.backward()
            opt.step()
            step += 1
            seen += len(idxs)
            if a.log_every and (step % a.log_every == 0):
                el = time.time() - t0
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.5f} lr {lr:.2e} "
                      f"{seen / el:.0f} pos/s elapsed {el / 60:.1f}m", flush=True)
        if a.limit_batches:
            break
    val_loss, val_mae, val_sign = evaluate(model, data, val_idx, a.lam, device)
    print(f"val loss {val_loss:.5f} mae {val_mae:.1f}cp sign {val_sign:.4f} ({len(val_idx)} rows)")
    export(model, a.out)
    print(f"done in {(time.time() - t0) / 60:.1f}m, {step} steps, {seen} rows")


if __name__ == "__main__":
    main()