"""Cache frozen-encoder patch tokens for every image of one M2AD category.

Output: data/features/<category>_<encoder>_<res>/tokens.f16 (memmap [N, T, D] float16, row = manifest idx)
        + meta.json. Resumable: finished rows are tracked in done.npy.

    python src/extract_features.py --category Tube --encoder dinov2 --res 448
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


def load_encoder(name, device="cuda"):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(ENCODERS[name][0]).eval().half().to(device)
    return model


def preprocess(img, res):
    """PIL -> normalized float tensor [3, res, res]. Bicubic resize of the full frame, no crop."""
    from PIL import Image
    a = np.asarray(img.convert("RGB").resize((res, res), Image.BICUBIC), dtype=np.float32) / 255.0
    return torch.from_numpy((a - MEAN) / STD).permute(2, 0, 1).float()


@torch.no_grad()
def encode(model, name, x):
    """x [B,3,R,R] -> patch tokens [B, T, D] (last layer, after final norm, CLS removed)."""
    kw = dict(interpolate_pos_encoding=True) if name == "ijepa" else {}
    h = model(pixel_values=x.half().cuda(), **kw).last_hidden_state
    return h[:, 1:] if name == "dinov2" else h  # I-JEPA has no CLS token


class DS(torch.utils.data.Dataset):  # module level so Windows worker processes can pickle it
    def __init__(self, rows, todo, category, res):
        self.rows, self.todo, self.category, self.res, self.z = rows, todo, category, res, None

    def __len__(self):
        return len(self.todo)

    def __getitem__(self, i):
        if self.z is None:
            self.z = ZipImages(self.category)  # one zip handle per worker
        idx = int(self.todo[i])
        return idx, preprocess(self.z.open(self.rows[idx]["img_path"]), self.res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="Tube")
    ap.add_argument("--encoder", default="dinov2", choices=list(ENCODERS))
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    cfg = vars(ap.parse_args())
    out = FEAT / f"{cfg['category']}_{cfg['encoder']}_{cfg['res']}"
    out.mkdir(parents=True, exist_ok=True)

    with Run("extract", cfg) as run:
        rows = load_manifest(cfg["category"])
        model = load_encoder(cfg["encoder"])
        T = (cfg["res"] // ENCODERS[cfg["encoder"]][1]) ** 2
        D = model.config.hidden_size
        zip_sha = sha256_file(RAW / f"{cfg['category']}.zip")
        print("zip sha256", zip_sha)
        path, done_path = out / "tokens.f16", out / "done.npy"
        mm = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.float16, shape=(len(rows), T, D))
        done = np.load(done_path) if done_path.exists() else np.zeros(len(rows), bool)

        ds = DS(rows, np.flatnonzero(~done), cfg["category"], cfg["res"])
        dl = torch.utils.data.DataLoader(ds, batch_size=cfg["batch"], num_workers=cfg["workers"])
        for b, (idx, x) in enumerate(dl):
            mm[idx.numpy()] = encode(model, cfg["encoder"], x).float().cpu().numpy().astype(np.float16)
            done[idx.numpy()] = True
            if b % 25 == 0:
                mm.flush(); np.save(done_path, done)
                print(f"{done.sum()}/{len(rows)}")
        mm.flush(); np.save(done_path, done)
        assert done.all()
        meta = dict(cfg, n=len(rows), tokens=T, dim=D, hf_id=ENCODERS[cfg["encoder"]][0], zip_sha256=zip_sha,
                    layer="last_hidden_state (post final norm), CLS dropped", dtype="float16", run_id=run.id)
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        run.save_json("metrics.json", meta)


if __name__ == "__main__":
    main()
