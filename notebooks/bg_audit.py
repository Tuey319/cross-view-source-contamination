"""Background audit of Real-IAD 256 px categories (extends DATA_AUDIT 1.4 to all categories).
For each category: 40 training images (8 OK capture sets x 5 cameras, first sets in manifest order).
- polarity: median grey of a 6 px frame border; < 60 -> black, > 180 -> white, else grey (no rule).
- object mask: black -> max(R,G,B) > 60; white -> grey < 200 (R1/R2 rules).
- border_obj: fraction of border pixels marked object (median over images); obj_frac: object area fraction (median).
Pass (registered for J2c before any J2c output): polarity in {black, white}, border_obj median <= 0.05, obj_frac median in [0.02, 0.85],
and every camera's median obj_frac >= 0.01 (no camera loses the part). A contact sheet per category is saved for visual review.
Usage: python bg_audit.py <out_dir>"""
import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/realiad"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
jz = zipfile.ZipFile(RAW / "realiad_jsons.zip")
rows = []
for zp in sorted((RAW / "realiad_256").glob("*.zip")):
    cat = zp.stem
    try:
        j = json.load(jz.open(f"realiad_jsons/{cat}.json"))
    except KeyError:
        continue
    z = zipfile.ZipFile(zp)
    tr = [r for r in j["train"]]
    sets = []
    for r in tr:
        s = "/".join(r["image_path"].split("/")[:-1])
        if s not in sets:
            sets.append(s)
    sets = sets[:8]
    imgs = [r for r in tr if "/".join(r["image_path"].split("/")[:-1]) in sets]
    stats = []
    sheet = []
    for r in imgs:
        a = np.asarray(Image.open(io.BytesIO(z.read(f"{cat}/{r['image_path']}"))).convert("RGB"), dtype=np.float32)
        g = a.mean(2); b = np.concatenate([g[:6].ravel(), g[-6:].ravel(), g[:, :6].ravel(), g[:, -6:].ravel()])
        stats.append(dict(cam=r["image_path"].split("_C")[-1][0], border_grey=float(np.median(b)), img=a))
    bg = float(np.median([s["border_grey"] for s in stats]))
    pol = "black" if bg < 60 else ("white" if bg > 180 else "grey")
    bo, of, cams = [], [], {}
    for s in stats:
        a = s["img"]
        m = (a.max(2) > 60) if pol == "black" else (a.mean(2) < 200)
        border = np.concatenate([m[:6].ravel(), m[-6:].ravel(), m[:, :6].ravel(), m[:, -6:].ravel()])
        bo.append(border.mean()); of.append(m.mean()); cams.setdefault(s["cam"], []).append(m.mean())
    cam_min = min(float(np.median(v)) for v in cams.values())
    ok = pol in ("black", "white") and np.median(bo) <= 0.05 and 0.02 <= np.median(of) <= 0.85 and cam_min >= 0.01
    rows.append(dict(category=cat, border_grey=round(bg, 1), polarity=pol, border_obj_median=round(float(np.median(bo)), 4),
                     obj_frac_median=round(float(np.median(of)), 4), min_camera_obj_frac=round(cam_min, 4), passes=bool(ok)))
    # contact sheet: first capture set, 5 cameras, image over mask
    first = [s for s, r in zip(stats, imgs) if r["image_path"].startswith(sets[0] + "/")][:5]
    tiles = []
    for s in first:
        a = s["img"]; m = (a.max(2) > 60) if pol == "black" else (a.mean(2) < 200)
        mm = np.repeat((m * 255).astype(np.uint8)[..., None], 3, 2)
        tiles.append(np.concatenate([a.astype(np.uint8), mm], 0))
    Image.fromarray(np.concatenate(tiles, 1)).resize((5 * 128, 256)).save(out / f"{cat}.png")
    print(rows[-1], flush=True)
(out / "bg_audit.json").write_text(json.dumps(rows, indent=1))
