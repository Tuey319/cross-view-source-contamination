"""Real-IAD audit: is a specimen ID the same physical part in the OK session and the later NG sessions?

Instance retrieval with frozen DINOv2 features (mean patch token, 224 px from the 256 px release).
Query: a view labelled defect-free in an NG session. Gallery: the same camera's OK-session images of
all specimen IDs. If IDs are arbitrary counters, the true ID's rank is uniform (median ~ N/2).

    python src/realiad_identity_check.py --category audiojack
"""
import argparse, io, json, re, zipfile

import numpy as np
import torch

from common import ROOT, Run
from extract_features import MEAN, STD

PAT = re.compile(r"(?P<folder>.*)/S(?P<sid>\d+)/.+_C(?P<cam>\d)_(?P<ts>\d+)\.jpg$")
ap = argparse.ArgumentParser(); ap.add_argument("--category", default="audiojack")
cfg = vars(ap.parse_args())
with Run("realiad-identity", cfg) as run:
    from PIL import Image
    from transformers import AutoModel
    base = ROOT / "data" / "raw" / "realiad"
    j = json.load(zipfile.ZipFile(base / "realiad_jsons.zip").open(f"realiad_jsons/{cfg['category']}.json"))
    z = zipfile.ZipFile(base / "realiad_256" / f"{cfg['category']}.zip")
    rows = []
    for sp in ("train", "test"):
        for r in j[sp]:
            m = PAT.match(r["image_path"])
            rows.append(dict(path=f"{cfg['category']}/{r['image_path']}", folder=m["folder"], sid=m["sid"], cam=m["cam"], cls=r["anomaly_class"]))
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval().half().cuda()
    feats = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            x = np.stack([np.asarray(Image.open(io.BytesIO(z.read(r["path"]))).convert("RGB").resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255 for r in rows[i:i + 64]])
            x = torch.from_numpy((x - MEAN) / STD).permute(0, 3, 1, 2).half().cuda()
            h = model(pixel_values=x).last_hidden_state[:, 1:]
            feats.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu())  # per-patch unit tokens [B,256,768]
    F = torch.cat(feats)
    out = {}
    for name, qsel in (("clean view in NG session -> OK session", lambda r: r["folder"] != "OK" and r["cls"] == "OK"),
                       ("defect view in NG session -> OK session", lambda r: r["folder"] != "OK" and r["cls"] != "OK")):
        ranks, n_gal = [], []
        for cam in "12345":
            gal = [i for i, r in enumerate(rows) if r["folder"] == "OK" and r["cam"] == cam]
            gsid = np.array([rows[i]["sid"] for i in gal]); G = F[gal].cuda()
            for q in [i for i, r in enumerate(rows) if r["cam"] == cam and qsel(r)]:
                if rows[q]["sid"] not in set(gsid):
                    continue
                sim = (F[q].cuda()[None] * G).sum(-1).mean(-1).cpu().numpy()  # mean patch-wise cosine at the same position
                ranks.append(int((sim > sim[gsid == rows[q]["sid"]][0]).sum()) + 1); n_gal.append(len(gal))
        ranks = np.array(ranks)
        out[name] = dict(queries=len(ranks), gallery=int(np.mean(n_gal)), top1=float((ranks == 1).mean()), top5=float((ranks <= 5).mean()),
                         median_rank=float(np.median(ranks)), chance_top1=float(1 / np.mean(n_gal)))
        print(name, out[name])
    run.save_json("metrics.json", out)
