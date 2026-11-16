"""J1 feasibility probe for an A-ijepa arm: can I-JEPA ViT-H/14 be adapted (last 4 of 32 blocks + final norm) on the 8 GB GPU
with the A-jepa objective at 448 px? Random input, worst-case mask shapes as the J1 probe. Prints one JSON line per setting.
Two memory layouts: (a) full deepcopy teacher in fp32 (as the DINOv2 arms), (b) frozen trunk shared and kept in bf16,
teacher copy of the trained blocks only."""
import copy, json, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel

REV = "f157467ea509bc356ff9f61fd3c0d840eec5e04e"
NTOK, N_TRAIN = 1024, 4


def run(layout, batch, steps=6, warm=2):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = AutoModel.from_pretrained("facebook/ijepa_vith14_1k", revision=REV)
    emb, blocks, norm = m.embeddings, m.encoder.layer, m.layernorm
    nf = len(blocks) - N_TRAIN
    m.requires_grad_(False)
    for b in blocks[nf:]:
        b.requires_grad_(True)
    norm.requires_grad_(True)
    if layout == "b":
        emb.to(torch.bfloat16); [b.to(torch.bfloat16) for b in blocks[:nf]]
    m.cuda()
    tea_tail = copy.deepcopy(nn.ModuleList(list(blocks[nf:]) + [norm])).requires_grad_(False)
    tea_full = copy.deepcopy(m).requires_grad_(False) if layout == "a" else None
    D = m.config.hidden_size
    pred = nn.Sequential(nn.Linear(D, 384), nn.TransformerEncoder(nn.TransformerEncoderLayer(384, 6, 1536, 0.0, batch_first=True, norm_first=True), 6,
                                                                    enable_nested_tensor=False), nn.Linear(384, D)).cuda()
    params = [p for p in m.parameters() if p.requires_grad] + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4)

    def trunk(x, keep=None):
        with torch.no_grad():
            h = emb(x.to(emb.patch_embeddings.projection.weight.dtype), interpolate_pos_encoding=True)
            if keep is not None:
                h = torch.gather(h, 1, keep[..., None].expand(-1, -1, h.shape[-1]))
            for b in blocks[:nf]:
                h = b(h)
        return h.float()

    def student(x, keep):
        h = trunk(x, keep)
        for b in blocks[nf:]:
            h = checkpoint(b, h, use_reentrant=False)
        return norm(h)

    @torch.no_grad()
    def teacher(x):
        if layout == "a":
            return tea_full(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        h = trunk(x)
        for b in tea_tail[:-1]:
            h = b(h)
        return tea_tail[-1](h)

    K, M = int(0.85 * NTOK), min(NTOK, 4 * int(0.2 * NTOK))
    ts = []
    for s in range(warm + steps):
        x = torch.randn(batch, 3, 448, 448, device="cuda")
        keep = torch.stack([torch.randperm(NTOK, device="cuda")[:K] for _ in range(batch)])
        tgt = torch.stack([torch.randperm(NTOK, device="cuda")[:M] for _ in range(batch)])
        torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = student(x, keep); zt = F.layer_norm(teacher(x).float(), (D,))
            p = pred(z)[:, :M]
            loss = F.smooth_l1_loss(p.float(), torch.gather(zt, 1, tgt[..., None].expand(-1, -1, D)))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); torch.cuda.synchronize()
        if s >= warm:
            ts.append(time.time() - t0)
        assert torch.isfinite(loss)
    return dict(layout=layout, batch=batch, peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), sec_per_step=round(sum(ts) / len(ts), 3))


if __name__ == "__main__":
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))), flush=True)
    for layout in ("b", "a"):
        for batch in (2, 4, 8, 12):
            try:
                r = run(layout, batch)
            except torch.OutOfMemoryError:
                r = dict(layout=layout, batch=batch, oom=True)
            print(json.dumps(r), flush=True)
            torch.cuda.empty_cache()
            if r.get("oom"):
                break
