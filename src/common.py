"""Shared helpers: paths, M2AD manifest, in-place zip image access, run tracking."""
import csv, hashlib, io, json, os, platform, subprocess, sys, time, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "m2ad"
FEAT = ROOT / "data" / "features"
RUNS = ROOT / "runs"
VIEWS = [f"{a:03d}" for a in range(0, 360, 30)]
ILLUMS = [f"{i:02d}" for i in range(1, 11)]


# ---------------------------------------------------------------- manifest
def load_manifest(category):
    """One row per image, from the official meta_unsupervised.json. Row order is the feature index."""
    meta = json.load(zipfile.ZipFile(RAW / "jsons.zip").open("meta_unsupervised.json"))
    rows = []
    for split in ("train", "test"):
        for r in meta[split][category]:
            kind = r["img_path"].split("/")[1]  # Good | NG
            rows.append(dict(
                idx=len(rows), split=split, category=category,
                specimen=f"{category}/{kind}/{r['object_name']}",  # unique physical object
                view=r["view"], illum=r["illumination"],
                object_anomaly=int(r["object_anomaly"]), image_anomaly=int(r["image_anomaly"]),
                detectable={True: 1, False: 0}.get(r["detectable"], -1),  # -1 = not applicable
                img_path=r["img_path"], mask_path=r["mask_path"]))
    # leakage guard: a specimen appears in exactly one split
    by = {}
    for r in rows:
        assert by.setdefault(r["specimen"], r["split"]) == r["split"], r["specimen"]
    return rows


def val_specimens(rows, n_val=6, seed=0):
    """Hold out whole normal training specimens for predictor validation."""
    specs = sorted({r["specimen"] for r in rows if r["split"] == "train"})
    return set(np.random.default_rng(seed).permutation(specs)[:n_val].tolist())


class ZipImages:
    """Reads images straight from the immutable category zip (never extracted)."""
    def __init__(self, category):
        self.z = zipfile.ZipFile(RAW / f"{category}.zip")

    def open(self, path):
        from PIL import Image
        return Image.open(io.BytesIO(self.z.read(path)))


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- run tracking
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout
    except Exception as e:  # git missing
        return f"<git error {e}>"


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


class Run:
    """Unique run directory + append-only ledger (runs/ledger.jsonl). Never reuses a run id.

    with Run("train", cfg) as run: ...   -> status completed / failed is recorded on exit.
    """
    def __init__(self, name, config):
        import torch
        self.id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{name}_{uuid.uuid4().hex[:6]}"
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.config, self.t0 = config, time.time()
        diff = _git("diff", "HEAD") + _git("status", "--porcelain")
        self.info = dict(
            run_id=self.id, name=name, command=" ".join(sys.argv), cwd=os.getcwd(),
            start_utc=datetime.now(timezone.utc).isoformat(),
            git_commit=_git("rev-parse", "HEAD").strip(), git_dirty=bool(diff.strip()),
            git_dirty_diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),
            python=sys.version, platform=platform.platform(),
            torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            numpy=np.__version__, config=config)
        try:
            import transformers, sklearn, scipy
            self.info.update(transformers=transformers.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__)
        except ImportError:
            pass
        (self.dir / "run.json").write_text(json.dumps(self.info, indent=1))
        (self.dir / "git_dirty.diff").write_text(diff, encoding="utf-8")
        self._log = open(self.dir / "log.txt", "a", encoding="utf-8")
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(self._out, self._log), Tee(self._err, self._log)
        self._ledger(status="started")
        print(f"[run] {self.id}")

    def _ledger(self, **kw):
        with open(RUNS / "ledger.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(run_id=self.id, utc=datetime.now(timezone.utc).isoformat(),
                                    name=self.info["name"], command=self.info["command"],
                                    git_commit=self.info["git_commit"], git_dirty=self.info["git_dirty"], **kw)) + "\n")

    def save_json(self, name, obj):
        (self.dir / name).write_text(json.dumps(obj, indent=1))

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        import torch, traceback
        status = "completed" if et is None else ("interrupted" if et is KeyboardInterrupt else "failed")
        if et is not None:
            traceback.print_exception(et, ev, tb)
        end = dict(status=status, seconds=round(time.time() - self.t0, 1),
                   peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                   error=repr(ev) if ev else None)
        self.save_json("end.json", dict(end_utc=datetime.now(timezone.utc).isoformat(), **end))
        self._ledger(**end)
        print(f"[run] {self.id} {status} in {end['seconds']}s")
        sys.stdout, sys.stderr = self._out, self._err
        self._log.close()
        return False


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
