"""Cache frozen-encoder patch tokens for every image of one M2AD category.

Output: data/features/<category>_<encoder>_<res>[crop]/
          tokens.f16    memmap [N, T, D] float16, row = manifest idx
          fg_patch.npy  [N, T] uint8, fraction (0-255) of each patch covered by the object (grey > 40)
          boxes.npy     [N, 4] crop box (left, top, right, bottom) in source pixels (only with --crop)
          meta.json
Resumable: finished rows are tracked in done.npy.

    python src/extract_features.py --category Tube --encoder dinov2 --res 448           # protocol v1: full frame
    python src/extract_features.py --category Tube --encoder dinov2 --res 448 --crop    # protocol v2: object crop
"""
import argparse, json

import numpy as np
import torch

from common import FEAT, RAW, Run, ZipImages, load_manifest, sha256_file

ENCODERS = {  # name -> (hf id, patch size)
    "dinov2": ("facebook/dinov2-base", 14),
    "ijepa": ("facebook/ijepa_vith14_1k", 14),
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
FG_THRESH, MARGIN = 40, 1.15


def load_encoder(name, device="cuda"):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(ENCODERS[name][0]).eval().half().to(device)
    return model


def preprocess(img, res, box=None, with_fg=False):
    """PIL -> normalized float tensor [3, res, res]. Optional square crop (may extend past the frame: padded black).
    with_fg: also return the per-patch object fraction [T] uint8 computed on the same resized image."""
    from PIL import Image
    img = img.convert("RGB")
    if box is not None:
        img = img.crop(tuple(int(b) for b in box))
    img = img.resize((res, res), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32)
    x = torch.from_numpy((a / 255.0 - MEAN) / STD).permute(2, 0, 1).float()
    if not with_fg:
        return x
    g = res // 14
    fg = (a.mean(2) > FG_THRESH).reshape(g, 14, g, 14).mean((1, 3))
    return x, torch.from_numpy((fg * 255).astype(np.uint8).ravel())


def crop_boxes(rows, category):
    """One square box per (specimen, view): bounding box of the union over illuminations of grey > FG_THRESH,
    enlarged by MARGIN. Returns [N, 4] int (same box for all illuminations of a view)."""
    import io, threading, zipfile
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    tl = threading.local()

    def mask(r):  # object mask at 256 px
        if not hasattr(tl, "z"):
            tl.z = zipfile.ZipFile(RAW / f"{category}.zip")
        im = Image.open(io.BytesIO(tl.z.read(r["img_path"])))
        return np.asarray(im.convert("L").resize((256, 256), Image.BILINEAR)) > FG_THRESH, im.size[0]

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(mask, rows))
    union = {}
    for r, (m, _) in zip(rows, res):
        k = (r["specimen"], r["view"])
        union[k] = m if k not in union else union[k] | m
    boxes = np.zeros((len(rows), 4), np.int32)
    for n, (r, (_, size)) in enumerate(zip(rows, res)):
        ys, xs = np.nonzero(union[(r["specimen"], r["view"])])
        s = size / 256
        cy, cx = (ys.min() + ys.max() + 1) / 2 * s, (xs.min() + xs.max() + 1) / 2 * s
        half = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * s * MARGIN / 2
        boxes[n] = [round(cx - half), round(cy - half), round(cx + half), round(cy + half)]
    return boxes


class DS(torch.utils.data.Dataset):  # module level so Windows worker processes can pickle it
    def __init__(self, rows, todo, category, res, boxes):
        self.rows, self.todo, self.category, self.res, self.boxes, self.z = rows, todo, category, res, boxes, None

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        if self.z is None:
            self.z = ZipImages(self.category)  # one zip handle per worker
        idx = int(self.todo[i])
        box = None if self.boxes is None else self.boxes[idx]
        x, fg = preprocess(self.z.open(self.rows[idx]["img_path"]), self.res, box, with_fg=True)
        return idx, x, fg


@torch.no_grad()
def encode(model, name, x):
    """x [B,3,R,R] -> patch tokens [B, T, D] (last layer, after final norm, CLS removed)."""
    kw = dict(interpolate_pos_encoding=True) if name == "ijepa" else {}
    h = model(pixel_values=x.half().cuda(), **kw).last_hidden_state
    return h[:, 1:] if name == "dinov2" else h  # I-JEPA has no CLS token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="Tube")
    ap.add_argument("--encoder", default="dinov2", choices=list(ENCODERS))
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--crop", action="store_true", help="protocol v2: square object crop before resizing")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    cfg = vars(ap.parse_args())
    out = FEAT / f"{cfg['category']}_{cfg['encoder']}_{cfg['res']}{'crop' if cfg['crop'] else ''}"
    out.mkdir(parents=True, exist_ok=True)

    with Run("extract", cfg) as run:
        rows = load_manifest(cfg["category"])
        boxes = None
        if cfg["crop"]:
            if not (out / "boxes.npy").exists():
                np.save(out / "boxes.npy", crop_boxes(rows, cfg["category"]))
            boxes = np.load(out / "boxes.npy")
            side = boxes[:, 2] - boxes[:, 0]
            print(f"crop side px: median {np.median(side):.0f}, min {side.min()}, max {side.max()}")
        model = load_encoder(cfg["encoder"])
        T = (cfg["res"] // ENCODERS[cfg["encoder"]][1]) ** 2
        D = model.config.hidden_size
        zip_sha = sha256_file(RAW / f"{cfg['category']}.zip")
        print("zip sha256", zip_sha)
        path, done_path, fg_path = out / "tokens.f16", out / "done.npy", out / "fg_patch.npy"
        mm = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.float16, shape=(len(rows), T, D))
        done = np.load(done_path) if done_path.exists() else np.zeros(len(rows), bool)
        fg_all = np.load(fg_path) if fg_path.exists() and done.any() else np.zeros((len(rows), T), np.uint8)

        ds = DS(rows, np.flatnonzero(~done), cfg["category"], cfg["res"], boxes)
        dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], num_workers=cfg["workers"])
        for b, (idx, x, fg) in enumerate(dl):
            mm[idx.numpy()] = encode(model, cfg["encoder"], x).float().cpu().numpy().astype(np.float16)
            fg_all[idx.numpy()] = fg.numpy()
            done[idx.numpy()] = True
            if b % 25 == 0:
                mm.flush(); np.save(fg_path, fg_all); np.save(done_path, done)
                print(f"{done.sum()}/{len(rows)}")
        mm.flush(); np.save(fg_path, fg_all); np.save(done_path, done)
        assert done.all()
        nfg = (fg_all > 127).sum(1)
        meta = dict(cfg, n=len(rows), tokens=T, dim=D, hf_id=ENCODERS[cfg["encoder"]][0], zip_sha256=zip_sha,
                    layer="last_hidden_state (post final norm), CLS dropped", dtype="float16", run_id=run.id,
                    fg_patches_median=float(np.median(nfg)), fg_patches_min=int(nfg.min()))
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        run.save_json("metrics.json", meta)


if __name__ == "__main__":
    main()
