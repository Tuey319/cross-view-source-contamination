"""Train a target-feature predictor on normal training specimens only.

modes
  nosource      queries (position + target view/illumination) only; no source input at all
  unrestricted  queries cross-attend to source tokens; a linear head regresses target features freely
  prototype     same network, but the output is a softmax-weighted sum of frozen normal prototypes
                (k-means centres of normal training tokens): the source can only select/weight prototypes

    python src/train_predictor.py --mode prototype --feat Tube_dinov2_448 --seed 0
    python src/train_predictor.py --resume runs/<run_id>          # continue an interrupted run
"""
import argparse, json, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import FEAT, ILLUMS, VIEWS, Run, load_manifest, val_specimens


class Predictor(nn.Module):
    def __init__(self, mode, tokens, d_in, d=384, layers=4, heads=6, prototypes=None, tau=0.1, topk=0):
        super().__init__()
        self.mode, self.tau, self.topk = mode, tau, topk
        self.q_pos = nn.Parameter(torch.randn(tokens, d) * 0.02)
        self.s_pos = nn.Parameter(torch.randn(tokens, d) * 0.02)
        self.t_view, self.t_ill = nn.Embedding(len(VIEWS), d), nn.Embedding(len(ILLUMS), d)
        self.s_view, self.s_ill = nn.Embedding(len(VIEWS), d), nn.Embedding(len(ILLUMS), d)
        self.s_proj = nn.Linear(d_in, d)
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)  # stands in for "no source"
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        if mode == "prototype":
            self.register_buffer("protos", prototypes)  # [K, d_in], unit norm, frozen
            self.head = nn.Linear(d, prototypes.shape[0])
        else:
            self.head = nn.Linear(d, d_in)

    def forward(self, src, sv, si, tv, ti, drop=None):
        """src [B,T,d_in] or None; sv/si/tv/ti [B] long condition ids; drop [B] bool = replace source by null."""
        B = tv.shape[0]
        q = (self.q_pos + self.t_view(tv)[:, None] + self.t_ill(ti)[:, None])
        null = self.null.expand(B, 1, -1)
        if src is None or self.mode == "nosource":
            mem = null
        else:
            mem = self.s_proj(src) + self.s_pos + self.s_view(sv)[:, None] + self.s_ill(si)[:, None]
            mask = torch.zeros(B, mem.shape[1] + 1, dtype=torch.bool, device=mem.device)
            if drop is not None:  # dropped samples may only attend to the null token
                mask[:, :-1] = drop[:, None]
            mask[:, -1] = True if drop is None else ~drop
            h = self.norm(self.dec(q, torch.cat([mem, null], 1), memory_key_padding_mask=mask))
            return self._out(h)
        return self._out(self.norm(self.dec(q, mem)))

    def _out(self, h):
        o = self.head(h.float())
        if self.mode != "prototype":
            return o
        if self.topk:  # hard selection of the k best prototypes (ablation)
            v, i = o.topk(self.topk, -1)
            o = torch.full_like(o, -1e4).scatter(-1, i, v)
        return F.softmax(o / self.tau, -1) @ self.protos


def patch_score(pred, tgt):
    """Per-patch anomaly score = cosine distance between predicted and observed target tokens. Range [0, 2]."""
    return 1 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)


def kmeans(x, k, iters=25, seed=0):
    """Plain spherical k-means on GPU. x [N, D] unit norm."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    c = x[torch.randperm(len(x), generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = torch.cat([(x[i:i + 65536] @ c.T).argmax(1) for i in range(0, len(x), 65536)])
        c = F.normalize(torch.zeros_like(c).index_add_(0, a, x) + 1e-6 * c, dim=1)
    return c


class Pairs(torch.utils.data.Dataset):
    """(source, target) index pairs within one normal specimen: source = neighbouring view (+-30 deg);
    source illumination equals the target's with prob 0.5, otherwise uniform over the 10 settings."""
    def __init__(self, rows, specimens, seed, train):
        self.key = {(r["specimen"], r["view"], r["illum"]): r["idx"] for r in rows}
        self.items = [r for r in rows if r["specimen"] in specimens]
        self.train, self.seed, self.epoch = train, seed, 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        rng = np.random.default_rng((self.seed, self.epoch if self.train else 0, i))
        v = VIEWS.index(r["view"])
        sv = (v + rng.choice([-1, 1])) % len(VIEWS)
        si = ILLUMS.index(r["illum"]) if rng.random() < 0.5 else int(rng.integers(len(ILLUMS)))
        s = self.key[(r["specimen"], VIEWS[sv], ILLUMS[si])]
        return s, r["idx"], sv, si, v, ILLUMS.index(r["illum"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["nosource", "unrestricted", "prototype"])
    ap.add_argument("--feat", default="Tube_dinov2_448")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--k", type=int, default=2048, help="number of prototypes")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--src_drop", type=float, default=0.1, help="prob. of replacing the source by the null token")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop early")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    if a.resume:  # reuse the stored config, continue from last.pt in a NEW run dir (old one is never overwritten)
        cfg = json.loads((Path(a.resume) / "run.json").read_text())["config"]
        cfg["resume"] = a.resume
    else:
        assert a.mode, "--mode required"
        cfg = vars(a)

    with Run(f"train-{cfg['mode']}", cfg) as run:
        torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
        fdir = FEAT / cfg["feat"]
        meta = json.loads((fdir / "meta.json").read_text())
        rows = load_manifest(meta["category"])
        n_train = sum(r["split"] == "train" for r in rows)  # train rows come first in the manifest
        assert all(r["split"] == "train" for r in rows[:n_train])
        mm = np.array(np.load(fdir / "tokens.f16", mmap_mode="r")[:n_train])  # normal training tokens in RAM (5.6 GB): disk reads were the bottleneck
        val = val_specimens(rows, seed=0)  # fixed across seeds so runs are comparable
        tr = {r["specimen"] for r in rows if r["split"] == "train"} - val
        run.save_json("split.json", dict(train=sorted(tr), val=sorted(val)))
        print(f"train specimens {len(tr)}, val specimens {len(val)}")

        # protocol v2 (cropped features): loss over the object patches of the target only
        fgw = torch.from_numpy(np.load(fdir / "fg_patch.npy")[:n_train] > 127).cuda() if meta.get("crop") else None

        def get(idx):  # sorted unique read from memmap, then un-sort
            u, inv = np.unique(idx.numpy(), return_inverse=True)
            return F.normalize(torch.from_numpy(mm[u]).cuda().float(), dim=-1)[torch.from_numpy(inv).cuda()]

        protos = None
        if cfg["mode"] == "prototype":
            ti = np.array([r["idx"] for r in rows if r["specimen"] in tr])
            sel = np.sort(np.random.default_rng(cfg["seed"]).choice(ti, 400, replace=False))
            x = F.normalize(torch.from_numpy(mm[sel]).cuda().float().flatten(0, 1), dim=-1)
            protos = kmeans(x, cfg["k"], seed=cfg["seed"])
            print("prototypes", tuple(protos.shape), "from", len(x), "normal training tokens")
            del x
        model = Predictor(cfg["mode"], meta["tokens"], meta["dim"], prototypes=protos, tau=cfg["tau"], topk=cfg["topk"]).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.05)
        dtr, dva = Pairs(rows, tr, cfg["seed"], True), Pairs(rows, val, cfg["seed"], False)
        ltr = torch.utils.data.DataLoader(dtr, batch_size=cfg["batch"], shuffle=True, drop_last=True,
                                          generator=torch.Generator().manual_seed(cfg["seed"]))
        lva = torch.utils.data.DataLoader(dva, batch_size=cfg["batch"])
        total = cfg["epochs"] * len(ltr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=total, pct_start=0.05)
        ck = run.dir / "checkpoints"; ck.mkdir()
        ep0, best, hist = 0, math.inf, []
        if cfg.get("resume"):
            st = torch.load(Path(cfg["resume"]) / "checkpoints" / "last.pt", weights_only=True)
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            ep0, best, hist = st["epoch"] + 1, st["best"], st["hist"]
            print("resumed from", cfg["resume"], "at epoch", ep0)

        def step(batch, train):
            s, t, sv, si, tv, ti_ = batch
            drop = (torch.rand(len(s)) < cfg["src_drop"]).cuda() if train else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(get(s), sv.cuda(), si.cuda(), tv.cuda(), ti_.cuda(), drop)
            ps = patch_score(pred, get(t))
            if fgw is None:
                return ps.mean()
            w = fgw[t.cuda()].float()
            return (ps * w).sum() / w.sum()

        n = 0
        for ep in range(ep0, cfg["epochs"]):
            dtr.epoch = ep; model.train(); tl = []
            for batch in ltr:
                loss = step(batch, True)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                tl.append(loss.item()); n += 1
                if cfg["max_steps"] and n >= cfg["max_steps"]:
                    break
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([step(b, False).item() for b in lva]))
            hist.append(dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=vl))
            print(json.dumps(hist[-1]))
            st = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                      best=min(best, vl), hist=hist, cfg=cfg, meta=meta)
            torch.save(st, ck / "last.pt")
            if vl < best:
                best = vl; torch.save(st, ck / "best.pt")
            run.save_json("history.json", hist)
            if cfg["max_steps"] and n >= cfg["max_steps"]:
                break
        run.save_json("metrics.json", dict(best_val_loss=best, epochs_done=len(hist)))


def load_model(run_dir):
    st = torch.load(Path(run_dir) / "checkpoints" / "best.pt", weights_only=True)
    cfg, meta = st["cfg"], st["meta"]
    protos = st["model"].get("protos")
    m = Predictor(cfg["mode"], meta["tokens"], meta["dim"], prototypes=protos, tau=cfg["tau"], topk=cfg["topk"])
    m.load_state_dict(st["model"])
    return m.cuda().eval(), cfg, meta


if __name__ == "__main__":
    main()
