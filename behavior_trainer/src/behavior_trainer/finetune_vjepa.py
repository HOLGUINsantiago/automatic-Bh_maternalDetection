"""Fine-tune V-JEPA 2 on the maternal behaviour clips, then export per-frame features for the temporal head.

    # 1) train (selects the best epoch on val mAP)
    python -m behavior_trainer.finetune_vjepa train --cache FRAMES --run vjepa2l_ft
    # 2) export: fine-tuned features for every video (+ held-out) -> results/features/<run>[_heldout]
    python -m behavior_trainer.finetune_vjepa export --cache FRAMES --heldout-cache FRAMES_HO --run vjepa2l_ft
    # 3) as for any cache: train_temporal feat_name=<run>, apply_temporal, compare_caches, condition_bias

Model: V-JEPA 2 encoder (last --unfreeze of 24 blocks trainable, layer-wise lr decay) + attentive
pooling head (one learned query cross-attending to all tokens, the V-JEPA evaluation protocol) -> K
logits for the clip's CENTRE frame. Clip = 16 frames x step 2 around the centre (~1 s), whole frame at
256 px, as the frozen run. Rare-aware sampling (as the champion's WeightedRandomSampler) + BCE with
pos_weight = ((1-f)/f)^0.75 capped at 15 (the temporal recipe's weighting).

Export writes, on the same row grid as the other caches (one row per 4 frames, clip every 8 frames):
    results/features/<run>/<key>.npz         logits = [pooled embedding (1024), clip logits (K)]  -> temporal head
    results/features/STAGE1_<run>/<key>.npz  logits = clip logits (K)  -> scorable alone (compare_caches)
"""

import argparse
import json
import math
import os
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .extract_foundation import PKG_ROOT
from .frame_cache import open_cache
from .metrics import per_class_map_auroc

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)


# ----------------------------------------------------------------------------------------------- data
class Clips(Dataset):
    def __init__(self, videos, items, frames: int):
        self.videos, self.items, self.frames = videos, items, frames      # items: (video_idx, centre)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        v, c = self.items[i]
        vid = self.videos[v]
        return torch.from_numpy(vid.clip(c, self.frames)), torch.from_numpy(vid.labels[c].astype(np.float32)), v, c


def centres(videos, stride):
    return [(vi, c) for vi, v in enumerate(videos) for c in range(0, v.n, stride)]


def rare_aware_weights(videos, items, cap: float = 30.0):
    """Sample weight = largest (1/freq)^0.5 among the positive classes of the centre frame (>= 1)."""
    Y = np.stack([videos[v].labels[c] for v, c in items]).astype(np.float32)
    f = Y.mean(0)
    cw = np.where(f > 0, np.minimum((1.0 / np.maximum(f, 1e-6)) ** 0.5, cap), 0.0)
    w = np.maximum((Y * cw).max(1), 1.0)
    return w, f


# ---------------------------------------------------------------------------------------------- model
class AttentivePool(nn.Module):
    def __init__(self, d: int, k: int, heads: int = 16):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.q, std=0.02)
        self.norm_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm_out = nn.LayerNorm(d)
        self.fc = nn.Linear(d, k)

    def forward(self, tok):
        kv = self.norm_kv(tok)
        x = self.q.expand(tok.shape[0], -1, -1)
        x = x + self.attn(x, kv, kv, need_weights=False)[0]
        x = x + self.mlp(self.norm(x))
        emb = self.norm_out(x[:, 0])
        return self.fc(emb), emb


# V-JEPA 2.1 (official code: github.com/facebookresearch/vjepa2, weights: dl.fbaipublicfiles.com/vjepa2).
# --model v21:<hub name>; the repo clone and the downloaded .pt live outside the package (env vars below).
V21 = {
    "vjepa2_1_vit_large_384": ("vjepa2_1_vitl_dist_vitG_384", "ema_encoder",
                               dict(predictor_depth=12, predictor_num_mask_tokens=8, n_output_distillation=1,
                                    return_all_tokens=True, teacher_embed_dim=1664)),
    "vjepa2_1_vit_giant_384": ("vjepa2_1_vitg_384", "target_encoder",
                               dict(predictor_num_mask_tokens=8, n_output_distillation=4, return_all_tokens=True)),
}
VJEPA_REPO = os.environ.get("VJEPA_REPO", os.path.expanduser("~/santiago/LBN/vjepa2_repo"))
VJEPA_WEIGHTS = os.environ.get("VJEPA_WEIGHTS", os.path.expanduser("~/santiago/LBN/weights"))

# External comparators. VideoMAE V2 (--model vmae2:<repo>): models/videomae_v2.py + pinned HF weights;
# 224 px / patch 14 / 16 frames with fixed sin-cos positions -> clips are resized to 224 inside the forward.
VMAE2_REV = {"OpenGVLab/VideoMAEv2-giant": "d27568eb41ccb2d41bb191fc2e3fe5aad74942d4"}


def _resize(x, size: int):
    """(B, T, C, H, W) -> (B, T, C, size, size), bilinear with antialiasing."""
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    B, T = x.shape[:2]
    y = F.interpolate(x.flatten(0, 1), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return y.view(B, T, *y.shape[1:])


def load_encoder(name: str):
    """-> (encoder, blocks ModuleList, final norm, hidden size, forward(x B,T,C,H,W) -> tokens, set_ckpt())."""
    if name.startswith("v21:"):
        import sys
        if VJEPA_REPO not in sys.path:
            sys.path.insert(0, VJEPA_REPO)
        from src.hub.backbones import _clean_backbone_key, _make_vjepa2_1_model
        hub, (fname, key, kw) = name[4:], V21[name[4:]]
        enc, _ = _make_vjepa2_1_model(model_name=hub, pretrained=False, **kw)
        sd = torch.load(os.path.join(VJEPA_WEIGHTS, f"{fname}.pt"), map_location="cpu", weights_only=True)
        enc.load_state_dict(_clean_backbone_key(sd[key]), strict=True)
        del sd

        def ckpt():
            enc.use_activation_checkpointing = True
        return enc, enc.blocks, enc.norms_block[-1], enc.embed_dim, lambda x: enc(x.permute(0, 2, 1, 3, 4)), ckpt
    if name.startswith("vmae2:"):
        from .models.videomae_v2 import load_videomae_v2
        repo = name[6:]
        vit = load_videomae_v2(repo, VMAE2_REV[repo])   # own ViT + safetensors weights (no remote code)

        def ckpt():
            vit.with_cp = True
        fwd = lambda x: vit(_resize(x, vit.img_size).permute(0, 2, 1, 3, 4))   # noqa: E731
        return vit, vit.blocks, vit.norm, vit.embed_dim, fwd, ckpt
    if name.startswith("iv2:"):                        # iv2:<.pth file in VJEPA_WEIGHTS>, e.g. iv2:1B_ft_k710_ft_k400_f16
        from .models.internvideo2 import load_internvideo2
        vit = load_internvideo2(os.path.join(VJEPA_WEIGHTS, f"{name[4:]}.pth"))

        def ckpt():
            vit.with_cp = True
        fwd = lambda x: vit(_resize(x, vit.img_size).permute(0, 2, 1, 3, 4))   # noqa: E731
        return vit, vit.blocks, vit.norm, vit.embed_dim, fwd, ckpt
    from transformers import VJEPA2Model
    m = VJEPA2Model.from_pretrained(name, attn_implementation="sdpa")
    enc = m.encoder                                    # predictor is not needed

    def ckpt():
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return enc, enc.layer, enc.layernorm, m.config.hidden_size, lambda x: enc(x).last_hidden_state, ckpt


class VJEPAClassifier(nn.Module):
    def __init__(self, name: str, k: int, unfreeze: int, grad_ckpt: bool = True):
        super().__init__()
        self.encoder, self.blocks, self.final_norm, d, self._fwd, ckpt = load_encoder(name)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.first_trainable = len(self.blocks) - unfreeze
        if unfreeze > 0:
            for blk in self.blocks[self.first_trainable:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.final_norm.parameters():
                p.requires_grad = True
            if grad_ckpt:
                ckpt()
        self.head = AttentivePool(d, k)

    def forward(self, x):                              # x: (B, T, C, H, W) normalised
        return self.head(self._fwd(x))

    def param_groups(self, lr, head_lr, llrd, wd):
        groups = [{"params": list(self.head.parameters()), "lr": head_lr, "weight_decay": wd}]
        if self.first_trainable < len(self.blocks):
            groups.append({"params": list(self.final_norm.parameters()), "lr": lr, "weight_decay": 0.0})
        L = len(self.blocks)
        for i in range(self.first_trainable, L):
            scale = llrd ** (L - 1 - i)
            dec = [p for n, p in self.blocks[i].named_parameters() if p.ndim > 1]
            nodec = [p for n, p in self.blocks[i].named_parameters() if p.ndim <= 1]
            groups += [{"params": dec, "lr": lr * scale, "weight_decay": wd},
                       {"params": nodec, "lr": lr * scale, "weight_decay": 0.0}]
        for g in groups:
            g["base_lr"] = g["lr"]
        return groups

    def trainable_state(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: t for n, t in self.state_dict().items() if n in names}


def prep(x_uint8, device, train: bool):
    x = x_uint8.to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)   # B,T,C,H,W
    if train:
        B = x.shape[0]
        flip = torch.rand(B, device=device) < 0.5
        x = torch.where(flip.view(B, 1, 1, 1, 1), x.flip(-1), x)
        bright = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.8, 1.2)
        contrast = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.8, 1.2)
        mu = x.mean((1, 2, 3, 4), keepdim=True)
        x = ((x - mu) * contrast + mu * bright).clamp_(0, 1)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, y, _, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(prep(x, device, False))
        P.append(torch.sigmoid(logits.float()).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def per_of(h, class_names):
    return [h.get(f"val_{c}", float("nan")) for c in class_names]


def mean_map(P, Y):
    m = per_class_map_auroc(P, Y)["mAP"]
    return float(np.nanmean(m[1:])), m


# ---------------------------------------------------------------------------------------------- train
def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda")
    run_dir = os.path.join(PKG_ROOT, "results", "checkpoints", a.run)
    os.makedirs(run_dir, exist_ok=True)
    class_names = json.load(open(os.path.join(PKG_ROOT, "results", "champion_thresholds.json")))["class_names"]
    K = len(class_names)

    tr_v, va_v = open_cache(a.cache, {"train"}), open_cache(a.cache, {"val"})
    tr_items, va_items = centres(tr_v, a.train_stride), centres(va_v, a.val_stride)
    w, freq = rare_aware_weights(tr_v, tr_items)
    pos_weight = torch.tensor(np.minimum(((1 - freq) / np.maximum(freq, 1e-4)) ** 0.75, 15.0), dtype=torch.float32,
                              device=device)
    pos_weight[torch.tensor(freq, device=device) == 0] = 1.0
    print(f"[ft] train {len(tr_v)} videos / {len(tr_items)} centres, val {len(va_v)} / {len(va_items)}")
    print("[ft] train prior " + ", ".join(f"{c}={f:.4f}" for c, f in zip(class_names, freq)))

    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.samples_per_epoch, replacement=True)
    tr_loader = DataLoader(Clips(tr_v, tr_items, a.frames), batch_size=a.batch_size, sampler=sampler,
                           num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True,
                           prefetch_factor=4)
    va_loader = DataLoader(Clips(va_v, va_items, a.frames), batch_size=a.batch_size * 2, shuffle=False,
                           num_workers=a.workers, pin_memory=True, persistent_workers=True)

    model = VJEPAClassifier(a.model, K, a.unfreeze).to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ft] trainable params {n_tr / 1e6:.1f} M (last {a.unfreeze} blocks + head)")
    opt = torch.optim.AdamW(model.param_groups(a.lr, a.head_lr, a.llrd, a.wd), betas=(0.9, 0.999))
    steps_per_epoch = a.samples_per_epoch // a.batch_size
    total, warm = steps_per_epoch * a.epochs, steps_per_epoch // 2

    best, best_ep, bad, step = -1.0, -1, 0, 0
    hist = []
    for ep in range(a.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y, _, _ in tr_loader:
            lr_scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * max(lr_scale, 1e-3)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(prep(x, device, True))
            loss = F.binary_cross_entropy_with_logits(logits.float(), y.to(device), pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            run_loss += loss.item(); step += 1
            if step % 200 == 0:
                print(f"[ft] ep {ep} step {step}/{total} loss {run_loss / 200:.4f} "
                      f"{200 * a.batch_size / (time.time() - t0):.1f} clips/s", flush=True)
                run_loss, t0 = 0.0, time.time()
        P, Y = predict(model, va_loader, device)
        val_map, per = mean_map(P, Y)
        hist.append({"epoch": ep, "val_mAP": val_map, **{f"val_{c}": float(v) for c, v in zip(class_names, per)}})
        print(f"[ft] epoch {ep} val_mAP {val_map:.4f}  " +
              " ".join(f"{c[:6]}={v:.2f}" for c, v in zip(class_names[1:], per[1:])), flush=True)
        if val_map > best:
            best, best_ep, bad = val_map, ep, 0
            torch.save({"state": model.trainable_state(), "args": vars(a), "class_names": class_names,
                        "epoch": ep, "val_mAP": val_map}, os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"[ft] early stop at epoch {ep}")
                break
        json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"), indent=1)
    print(f"[ft] best val_mAP {best:.4f} at epoch {best_ep} -> {run_dir}/best.pt")
    if a.eval_after:
        del opt, tr_loader
        ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
        model.load_state_dict(ck["state"], strict=False)
        res = {"run": a.run, "model": a.model, "unfreeze": a.unfreeze, "best_epoch": best_ep, "val_mAP": best,
               "val": dict(zip(class_names, per_of(hist[best_ep], class_names)))}
        evals = [("test", a.cache, {"test"})] + ([("heldout", a.heldout_cache, None)] if a.heldout_cache else [])
        for name, cache, splits in evals:
            vids = open_cache(cache, splits)
            P, Y = predict(model, DataLoader(Clips(vids, centres(vids, a.val_stride), a.frames),
                                             batch_size=a.batch_size * 2, num_workers=a.workers, pin_memory=True), device)
            m, per = mean_map(P, Y)
            res[f"{name}_mAP"] = m
            res[name] = {c: float(v) for c, v in zip(class_names, per)}
            print(f"[ft] {name} clip mAP {m:.4f}  " + " ".join(f"{c[:6]}={v:.2f}" for c, v in zip(class_names[1:], per[1:])),
                  flush=True)
        json.dump(res, open(os.path.join(run_dir, "eval.json"), "w"), indent=1)


# --------------------------------------------------------------------------------------------- export
@torch.no_grad()
def export(a):
    device = torch.device("cuda")
    ck = torch.load(os.path.join(PKG_ROOT, "results", "checkpoints", a.run, "best.pt"), map_location="cpu")
    targs, K = ck["args"], len(ck["class_names"])
    model = VJEPAClassifier(targs["model"], K, targs["unfreeze"], grad_ckpt=False)
    missing = set(ck["state"]) - set(model.state_dict())
    assert not missing, f"unknown keys in checkpoint: {sorted(missing)[:5]}"
    model.load_state_dict(ck["state"], strict=False)
    model = model.to(device).eval()
    print(f"[export] {a.run}: epoch {ck['epoch']} val_mAP {ck['val_mAP']:.4f}")

    jobs = [(a.cache, a.run)] + ([(a.heldout_cache, f"{a.run}_heldout")] if a.heldout_cache else [])
    for cache, name in jobs:
        out = os.path.join(PKG_ROOT, "results", "features", name)
        out1 = os.path.join(PKG_ROOT, "results", "features", f"STAGE1_{name}")
        os.makedirs(out, exist_ok=True); os.makedirs(out1, exist_ok=True)
        vids = [v for v in open_cache(cache) if not os.path.isfile(os.path.join(out, f"{v.key}.npz"))]
        items = centres(vids, a.clip_stride)
        need = {vi: len(range(0, v.n, a.clip_stride)) for vi, v in enumerate(vids)}
        loader = DataLoader(Clips(vids, items, targs["frames"]), batch_size=a.batch_size, shuffle=False,
                            num_workers=a.workers, pin_memory=True)
        buf, t0, done = {}, time.time(), 0
        print(f"[export] {len(vids)} videos, {len(items)} clips -> {out}", flush=True)
        for x, _, v, c in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, emb = model(prep(x, device, False))
            feat = torch.cat([emb.float(), logits.float()], 1).cpu().numpy()
            for vi, ci, f in zip(v.tolist(), c.tolist(), feat):
                buf.setdefault(vi, {})[ci // a.clip_stride] = f
                if len(buf[vi]) == need[vi]:
                    vid, d = vids[vi], buf.pop(vi)
                    F_ = np.stack([d[i] for i in range(need[vi])])
                    rows = np.minimum(np.arange(0, vid.n, a.stride) // a.clip_stride, need[vi] - 1)
                    lab = vid.labels[np.arange(0, vid.n, a.stride)]
                    np.savez_compressed(os.path.join(out, f"{vid.key}.npz"), logits=F_[rows].astype(np.float16),
                                        labels=lab, split=vid.split)
                    np.savez_compressed(os.path.join(out1, f"{vid.key}.npz"), logits=F_[rows, -K:].astype(np.float32),
                                        labels=lab, split=vid.split)
                    done += 1
                    if done % 100 == 0:
                        print(f"[export] {done}/{len(vids)} {(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"[export] done {name}: {done} videos in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "export"])
    ap.add_argument("--cache", required=True, help="frame_cache dir of the maternal videos")
    ap.add_argument("--heldout-cache", default="")
    ap.add_argument("--run", default="vjepa2l_ft")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--unfreeze", type=int, default=12, help="trainable last encoder blocks (of 24)")
    ap.add_argument("--lr", type=float, default=3e-5, help="lr of the LAST block; earlier blocks x llrd^depth")
    ap.add_argument("--llrd", type=float, default=0.85)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--samples-per-epoch", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-stride", type=int, default=4)
    ap.add_argument("--val-stride", type=int, default=32)
    ap.add_argument("--clip-stride", type=int, default=8)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--eval-after", action="store_true",
                    help="after training: clip mAP of the best checkpoint on test (+ --heldout-cache) at --val-stride")
    a = ap.parse_args()
    (train if a.mode == "train" else export)(a)


if __name__ == "__main__":
    main()
