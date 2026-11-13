"""Fixed-target source-swap scoring on the M2AD test split.

Every row of the output is one evaluation a(T | S): the anomaly score of a fixed target image T under a
given source S. Pairing (clean vs defective source of the same T) is done later in analyze.py, so every
reported contrast can be regenerated from scores.csv.

    python src/eval_swap.py prep  --feat Tube_dinov2_448           # masks, synthetic + unrelated sources
    python src/eval_swap.py score --feat Tube_dinov2_448 --model runs/<train run id>
    python src/eval_swap.py knn   --feat Tube_dinov2_448           # single-view memory-bank baseline

Source kinds in scores.csv
  own      neighbouring view (+-30 deg) of the SAME specimen, any of the 10 source illuminations
  xspec    same neighbouring view/illumination from a DIFFERENT normal test specimen
  none     null source token (no-source control)
  unrel    an MVTec AD image (unrelated object) passed as the source
  synth    'own' source image with a synthetic dark cut-paste defect (pilot only; not physical evidence)
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import FEAT, ILLUMS, VIEWS, Run, ZipImages, load_manifest, val_specimens, write_csv

MVTEC = Path("C:/Users/tueyc/Hackathon/Evidently/data/mvtec_ad_cache")  # local copy, CC BY-NC-SA 4.0
N_XSPEC, N_UNREL, TOPFRAC = 3, 8, 0.01


def synth_defect(img, rng):
    """Paste a darkened patch copied from elsewhere on the object onto a random object location.
    Returns (image, bbox) or (None, None) if no foreground is found. Works at native resolution."""
    a = np.asarray(img.convert("RGB")).copy()
    ys, xs = np.nonzero(a.mean(2) > 40)  # object is bright on a black background
    if len(ys) < 1000:
        return None, None
    side = int(max(np.ptp(ys), np.ptp(xs)))
    h, w = (int(side * rng.uniform(0.06, 0.15)) for _ in range(2))
    i, j = rng.integers(len(ys), size=2)
    sy, sx = np.clip(ys[i] - h // 2, 0, a.shape[0] - h), np.clip(xs[i] - w // 2, 0, a.shape[1] - w)
    dy, dx = np.clip(ys[j] - h // 2, 0, a.shape[0] - h), np.clip(xs[j] - w // 2, 0, a.shape[1] - w)
    a[dy:dy + h, dx:dx + w] = (a[sy:sy + h, sx:sx + w] * rng.uniform(0.3, 0.7)).astype(np.uint8)
    from PIL import Image
    return Image.fromarray(a), (int(dy), int(dx), h, w)


def prep(cfg, run):
    """Derived, cached inputs: GT masks at patch + 256px resolution, synthetic-source and unrelated-source tokens."""
    from PIL import Image
    from extract_features import encode, load_encoder, preprocess
    fdir = FEAT / cfg["feat"]
    meta = json.loads((fdir / "meta.json").read_text())
    rows = load_manifest(meta["category"])
    z, g, res = ZipImages(meta["category"]), int(meta["tokens"] ** 0.5), meta["res"]
    boxes = np.load(fdir / "boxes.npy") if meta.get("crop") else None  # protocol v2: same object crop as the features
    box_of = (lambda idx: None) if boxes is None else (lambda idx: tuple(int(b) for b in boxes[idx]))
    mask_row = {r["mask_path"]: r["idx"] for r in rows if r["mask_path"]}

    # --- masks: one per (specimen, view); identical across illuminations in M2AD
    mpaths = sorted({r["mask_path"] for r in rows if r["mask_path"]})
    m256 = np.zeros((len(mpaths), 256, 256), np.uint8); mpatch = np.zeros((len(mpaths), g * g), np.float32)
    for k, p in enumerate(mpaths):
        mi = z.open(p).convert("L")
        if boxes is not None:
            mi = mi.crop(box_of(mask_row[p]))
        m = (np.asarray(mi) > 0).astype(np.float32)
        t = torch.from_numpy(m)[None, None]
        m256[k] = (F.adaptive_max_pool2d(t, 256)[0, 0] > 0).numpy()
        mpatch[k] = F.adaptive_avg_pool2d(t, g)[0, 0].flatten().numpy()  # fraction of each patch that is defect
    np.savez_compressed(fdir / "masks.npz", paths=np.array(mpaths), m256=m256, mpatch=mpatch)
    area = m256.reshape(len(mpaths), -1).mean(1)
    print(f"masks {len(mpaths)}; empty {(area == 0).sum()}; median area fraction {np.median(area):.5f}")

    model = load_encoder(meta["encoder"])
    def enc(imgs, bx=None):
        bx = bx or [None] * len(imgs)
        out = [encode(model, meta["encoder"], torch.stack([preprocess(im, res, b) for im, b in zip(imgs[i:i + 32], bx[i:i + 32])])) for i in range(0, len(imgs), 32)]
        return torch.cat(out).float().cpu().numpy().astype(np.float16)

    # --- unrelated sources: first training image of N_UNREL MVTec categories (fixed, sorted)
    cats = sorted(p.name for p in MVTEC.iterdir() if p.is_dir())[:N_UNREL]
    np.save(fdir / "unrel.npy", enc([Image.open(MVTEC / c / "train" / "good" / "000.png") for c in cats]))
    print("unrelated sources:", cats)

    # --- synthetic defective sources: every defect-free test image, one seeded defect each
    clean = [r for r in rows if r["split"] == "test" and r["image_anomaly"] == 0]
    idx, sboxes, buf, bbuf = [], [], [], []
    mm = np.lib.format.open_memmap(fdir / "synth.f16", mode="w+", dtype=np.float16, shape=(len(clean), meta["tokens"], meta["dim"]))
    for r in clean:
        im, box = synth_defect(z.open(r["img_path"]), np.random.default_rng((cfg["seed"], r["idx"])))
        if im is None:
            continue
        idx.append(r["idx"]); sboxes.append(box); buf.append(im); bbuf.append(box_of(r["idx"]))
        if len(idx) == 3: (im.crop(bbuf[-1]) if bbuf[-1] else im).resize((448, 448)).save(run.dir / "synth_example.png")
        if len(buf) == 64:
            mm[len(idx) - 64:len(idx)] = enc(buf, bbuf); buf, bbuf = [], []
            if len(idx) % 640 == 0: print("synth", len(idx), "/", len(clean))
    if buf:
        mm[len(idx) - len(buf):len(idx)] = enc(buf, bbuf)
    mm.flush()
    np.savez(fdir / "synth_index.npz", idx=np.array(idx), boxes=np.array(sboxes), seed=cfg["seed"])
    run.save_json("metrics.json", dict(masks=len(mpaths), synth=len(idx), synth_skipped=len(clean) - len(idx), unrel=cats))


def build_evals(rows, seed):
    """List of (tgt idx, kind, source row, source view id, source illum id). Deterministic."""
    key = {(r["specimen"], r["view"], r["illum"]): r["idx"] for r in rows}
    test = [r for r in rows if r["split"] == "test"]
    good = sorted({r["specimen"] for r in test if r["object_anomaly"] == 0})
    ev = []
    for r in test:
        v, i = VIEWS.index(r["view"]), ILLUMS.index(r["illum"])
        rng = np.random.default_rng((seed, r["idx"]))
        ev.append((r["idx"], "none", -1, 0, 0))
        for u in rng.choice(N_UNREL, 2, replace=False):
            ev.append((r["idx"], "unrel", int(u), (v + 1) % 12, i))
        for d in (-1, 1):
            sv = (v + d) % 12
            for si in range(len(ILLUMS)):
                ev.append((r["idx"], "own", key[(r["specimen"], VIEWS[sv], ILLUMS[si])], sv, si))
            ev.append((r["idx"], "synth", key[(r["specimen"], VIEWS[sv], r["illum"])], sv, i))  # resolved to synth row later
            others = [g for g in good if g != r["specimen"]]
            for gspec in rng.choice(others, N_XSPEC, replace=False):
                ev.append((r["idx"], "xspec", key[(gspec, VIEWS[sv], r["illum"])], sv, i))
    return ev


def aggregate(s, mp, fg=None):
    """s [B,T] patch scores, mp [B,T] defect fraction per patch (zeros if none), fg [B,T] bool object patches or None.
    Protocol v1 (fg None): score = mean of the top 1% of all patches.
    Protocol v2 (fg given): score = mean of the top 1% of the object patches of the target (at least 3); background ignored."""
    w = mp / mp.sum(1, keepdim=True).clamp_min(1e-9)
    inmask = torch.where(mp.sum(1) > 0, (s * w).sum(1), torch.full_like(s[:, 0], float("nan")))
    if fg is None:
        k = max(1, int(TOPFRAC * s.shape[1]))
        return dict(score=s.topk(k, 1).values.mean(1), score_max=s.max(1).values, score_mean=s.mean(1), score_inmask=inmask)
    n = fg.sum(1)
    srt = s.masked_fill(~fg, -1.0).sort(1, descending=True).values
    k = (TOPFRAC * n).long().clamp_min(3).clamp_max(n.clamp_min(1))
    keep = torch.arange(s.shape[1], device=s.device)[None] < k[:, None]
    return dict(score=(srt * keep).sum(1) / k, score_max=srt[:, 0], score_mean=(s * fg).sum(1) / n.clamp_min(1), score_inmask=inmask)


class Store:
    """Token access for all source kinds + per-image patch masks."""
    def __init__(self, fdir, rows, ram=True):
        mm = np.load(fdir / "tokens.f16", mmap_mode="r")
        self.off = sum(r["split"] == "train" for r in rows)  # test rows follow train rows; keep them in RAM (12.9 GB)
        self.mm = np.array(mm[self.off:]) if ram else mm
        if not ram: self.off = 0
        self.synth = np.load(fdir / "synth.f16", mmap_mode="r")
        self.synth_row = {int(i): k for k, i in enumerate(np.load(fdir / "synth_index.npz")["idx"])}
        self.unrel = torch.from_numpy(np.load(fdir / "unrel.npy")).cuda().float()
        m = np.load(fdir / "masks.npz")
        mrow = {p: k for k, p in enumerate(m["paths"])}
        self.mpatch = torch.from_numpy(m["mpatch"])
        self.m256 = m["m256"]
        self.mask_id = np.array([mrow.get(r["mask_path"], -1) if r["image_anomaly"] else -1 for r in rows])
        v2 = json.loads((fdir / "meta.json").read_text()).get("crop", False)
        self.fg = torch.from_numpy(np.load(fdir / "fg_patch.npy") > 127) if v2 else None  # protocol v2: object-only scoring

    def fg_mask(self, tgt):
        return None if self.fg is None else self.fg[tgt].cuda()

    def tokens(self, arr, idx):
        u, inv = np.unique(idx, return_inverse=True)
        if arr is self.mm: u = u - self.off
        return F.normalize(torch.from_numpy(arr[u]).cuda().float(), dim=-1)[torch.from_numpy(inv).cuda()]

    def patch_mask(self, tgt):
        mid = self.mask_id[tgt]
        out = torch.zeros(len(tgt), self.mpatch.shape[1])
        out[mid >= 0] = self.mpatch[mid[mid >= 0]]
        return out.cuda()


def score(cfg, run):
    from train_predictor import load_model, patch_score
    model, mcfg, meta = load_model(cfg["model"])
    assert mcfg["feat"] == cfg["feat"]
    fdir = FEAT / cfg["feat"]
    rows = load_manifest(meta["category"])
    st = Store(fdir, rows)
    ev = [e for e in build_evals(rows, cfg["seed"]) if e[1] != "synth" or e[2] in st.synth_row]
    if mcfg["mode"] == "nosource":  # output cannot depend on the source: one evaluation per target is enough
        ev = [e for e in ev if e[1] == "none"]
    if cfg["limit"]:
        ev = ev[:cfg["limit"]]
    print(f"model {mcfg['mode']} seed {mcfg['seed']}; evaluations {len(ev)}")
    tgt = np.array([e[0] for e in ev]); kind = np.array([e[1] for e in ev]); src = np.array([e[2] for e in ev])
    sv = torch.tensor([e[3] for e in ev]); si = torch.tensor([e[4] for e in ev])
    tv = torch.tensor([VIEWS.index(rows[t]["view"]) for t in tgt]); ti = torch.tensor([ILLUMS.index(rows[t]["illum"]) for t in tgt])
    out = {k: np.zeros(len(ev), np.float32) for k in ("score", "score_max", "score_mean", "score_inmask")}
    # patch maps kept for the standard-metric setting: own source, view -30 deg, same illumination
    std = np.flatnonzero((kind == "own") & (si.numpy() == ti.numpy()) & (sv.numpy() == (tv.numpy() - 1) % 12)) if mcfg["mode"] != "nosource" else np.arange(len(ev))
    maps = np.zeros((len(std), meta["tokens"]), np.float16); std_pos = {int(e): k for k, e in enumerate(std)}
    B = cfg["batch"]
    with torch.no_grad():
        for kd in np.unique(kind):
            sel = np.flatnonzero(kind == kd)
            for b in range(0, len(sel), B):
                e = sel[b:b + B]
                zt = st.tokens(st.mm, tgt[e])
                if kd == "none": zs = None
                elif kd == "unrel": zs = F.normalize(st.unrel[src[e]], dim=-1)
                elif kd == "synth": zs = st.tokens(st.synth, np.array([st.synth_row[int(s)] for s in src[e]]))
                else: zs = st.tokens(st.mm, src[e])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(zs, sv[e].cuda(), si[e].cuda(), tv[e].cuda(), ti[e].cuda())
                s = patch_score(pred, zt)
                for k, v in aggregate(s, st.patch_mask(tgt[e]), st.fg_mask(tgt[e])).items():
                    out[k][e] = v.cpu().numpy()
                for q, ee in enumerate(e):
                    if int(ee) in std_pos: maps[std_pos[int(ee)]] = s[q].cpu().numpy()
            print(kd, len(sel), "done")
    pred_dir = run.dir / "predictions"; pred_dir.mkdir()
    write_csv(pred_dir / "scores.csv", [dict(tgt=int(tgt[n]), kind=kind[n], src=int(src[n]), src_view=VIEWS[sv[n]], src_illum=ILLUMS[si[n]],
                                             **{k: float(out[k][n]) for k in out}) for n in range(len(ev))])
    np.save(pred_dir / "std_maps.npy", maps); np.save(pred_dir / "std_tgt.npy", tgt[std])
    run.save_json("metrics.json", dict(n_evals=len(ev), mode=mcfg["mode"], train_seed=mcfg["seed"],
                                       score_min=float(out["score"].min()), score_max=float(out["score"].max())))


def knn(cfg, run):
    """Single-view baseline: nearest-neighbour cosine distance to a memory bank of normal training tokens
    (PatchCore-style scoring on the same frozen encoder; random 10% subsample instead of greedy coreset)."""
    fdir = FEAT / cfg["feat"]
    meta = json.loads((fdir / "meta.json").read_text())
    rows = load_manifest(meta["category"])
    st = Store(fdir, rows, ram=False)  # also reads training rows
    tr = sorted({r["specimen"] for r in rows if r["split"] == "train"} - val_specimens(rows, seed=0))
    rng = np.random.default_rng(cfg["seed"])
    bank = []
    for r in rows:
        if r["specimen"] in tr:
            t = torch.from_numpy(st.mm[r["idx"]][np.sort(rng.choice(meta["tokens"], meta["tokens"] // 10, replace=False))])
            bank.append(t)
    bank = F.normalize(torch.cat(bank).cuda().float(), dim=-1).half()
    print("memory bank", tuple(bank.shape))
    tgt = np.array([r["idx"] for r in rows if r["split"] == "test"])
    out = {k: np.zeros(len(tgt), np.float32) for k in ("score", "score_max", "score_mean", "score_inmask")}
    maps = np.zeros((len(tgt), meta["tokens"]), np.float16)
    with torch.no_grad():
        for b in range(0, len(tgt), 16):
            e = np.arange(b, min(b + 16, len(tgt)))
            zt = st.tokens(st.mm, tgt[e]).half()
            s = (1 - torch.cat([(zt[q] @ bank.T).max(1).values[None] for q in range(len(e))])).float()
            for k, v in aggregate(s, st.patch_mask(tgt[e]), st.fg_mask(tgt[e])).items():
                out[k][e] = v.cpu().numpy()
            maps[e] = s.cpu().numpy()
    pred_dir = run.dir / "predictions"; pred_dir.mkdir()
    write_csv(pred_dir / "scores.csv", [dict(tgt=int(tgt[n]), kind="none", src=-1, src_view="", src_illum="",
                                             **{k: float(out[k][n]) for k in out}) for n in range(len(tgt))])
    np.save(pred_dir / "std_maps.npy", maps); np.save(pred_dir / "std_tgt.npy", tgt)
    run.save_json("metrics.json", dict(n_evals=len(tgt), mode="knn", bank=len(bank)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "score", "knn"])
    ap.add_argument("--feat", default="Tube_dinov2_448")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N evaluations")
    cfg = vars(ap.parse_args())
    with Run(f"eval-{cfg['stage']}", cfg) as run:
        dict(prep=prep, score=score, knn=knn)[cfg["stage"]](cfg, run)
