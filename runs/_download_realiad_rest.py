# Download the remaining Real-IAD 256 px categories (pinned revision) and DINOv2-large; log sha256 per file.
import hashlib, json, shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
REV = "6713deac4c5fb286c2139b2d674258a25af5ddde"
DST = Path("data/raw/realiad/realiad_256"); DST.mkdir(parents=True, exist_ok=True)
have = {p.name for p in DST.glob("*.zip")}
cats = ['bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood', 'pcb', 'phone_battery', 'plastic_nut', 'regulator', 'rolled_strip_base',
        'sim_card_set', 'tape', 'terminalblock', 'toy', 'toy_brick', 'transistor1', 'u_block', 'usb', 'usb_adaptor', 'vcpill', 'woodstick', 'zipper']
log = Path("runs/_download_realiad_rest.jsonl")
for c in cats:
    if f"{c}.zip" in have:
        continue
    t0 = time.time()
    p = hf_hub_download("Real-IAD/Real-IAD", f"realiad_256/{c}.zip", repo_type="dataset", revision=REV)
    shutil.copyfile(p, DST / f"{c}.zip")
    sha = hashlib.sha256((DST / f"{c}.zip").read_bytes()).hexdigest()
    rec = dict(file=f"realiad_256/{c}.zip", revision=REV, bytes=(DST / f"{c}.zip").stat().st_size, sha256=sha, seconds=round(time.time() - t0, 1))
    log.open("a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
p = snapshot_download("facebook/dinov2-large"); print("dinov2-large at", p, flush=True)
print("DONE", flush=True)
