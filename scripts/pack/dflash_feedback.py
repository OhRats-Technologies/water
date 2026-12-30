#!/usr/bin/env python3
"""Pack a DFlash-2 drafter with pair-level error feedback using Water's own fused CUDA kernels.

Streams prompts through the target Water model (`open_model`) to produce exact tapped hidden states,
collects per-linear `X^T X` second moments inside the BF16 `DFlash2DraftModel`, and packs one or more
uniform rates (e.g. 2.0, 2.5, 3.0 bpw) in a single pass with `pack_tensor_trellis2d(..., second_moment=H)`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from water.codecs.trellis2d.encode import pack_tensor_trellis2d  # noqa: E402
from water.serving.loaders import open_drafter, open_model  # noqa: E402

EXCLUDE_RE = re.compile(r"codebook|base_kernel|norm")


def load_texts(path: str, tokenizer, n_chunks: int, length: int) -> List[List[int]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    texts = data if isinstance(data, list) else [data]
    chunks: List[List[int]] = []
    for item in texts:
        txt = item if isinstance(item, str) else item.get("text", "")
        ids = tokenizer.encode(txt)
        for s in range(0, len(ids) - length, length):
            chunks.append(ids[s : s + length])
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-dir", required=True, help="Water target pack (e.g. Muse 3.0b)")
    ap.add_argument("--draft-dir", required=True, help="BF16 DFlash-2 drafter directory")
    ap.add_argument("--text", required=True, help="JSON text file (e.g. good_text.json)")
    ap.add_argument("--n-chunks", type=int, default=128)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    args = ap.parse_args()
    assert len(args.rates) == len(args.out), "--rates and --out must have the same length"

    t0 = time.time()
    dev = torch.device("cuda")
    opened = open_model(args.target_dir, dev, max_seq_len=args.length + 64, kv_bits=(0, 0), cpu_embed=True, source_dir=None)
    runner, tok = opened.runner, opened.tokenizer
    runner.allocate()
    draft = open_drafter(args.draft_dir, dev, keep_selector=False)
    chunks = load_texts(args.text, tok, args.n_chunks, args.length)
    print(f"[dflash-fb] {len(chunks)} chunks of {args.length} tokens, taps={list(draft.target_layer_ids)}", flush=True)

    # Hook every nn.Linear in DFlash2DraftModel to accumulate X^T X
    sums: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    handles = []
    for name, mod in draft.named_modules():
        if isinstance(mod, nn.Linear):
            k_dim = mod.in_features
            sums[f"{name}.weight"] = torch.zeros((k_dim, k_dim), device="cpu", dtype=torch.float32)
            counts[f"{name}.weight"] = 0

            def _make_hook(wname: str):
                def _hook(_m, inp, _out):
                    x = inp[0].reshape(-1, inp[0].shape[-1])
                    if x.shape[1] > 8192:
                        xc = x.cpu().float()
                        sums[wname].addmm_(xc.T, xc)
                    else:
                        xf = x.float()
                        sums[wname].add_((xf.T @ xf).cpu())
                    counts[wname] += x.shape[0]
                return _hook

            handles.append(mod.register_forward_hook(_make_hook(f"{name}.weight")))

    # Run prompts through Water's own fused CUDA target decoder + BF16 drafter (no graph capture so hooks fire)
    taps = list(draft.target_layer_ids)
    embed_fn = runner.raw_embeddings
    head_fn = runner.lm_head
    for ci, ids in enumerate(chunks):
        draft.reset_cache()
        def _embed(s: int, e: int) -> torch.Tensor:
            return runner.embed_tokens(ids[s:e])
        for end, _h, tapped in runner.decoder.chunks(_embed, ids, 0, args.length, taps):
            feat = torch.cat([tapped[i] for i in taps], dim=-1)
            draft.ingest_target_features(feat)
        # Run 2 draft steps per prompt to populate query/attention/MLP stats
        draft.draft_block(ids[-1], embed_fn=embed_fn, lm_head_fn=head_fn, use_selector=False)
        if (ci + 1) % 32 == 0:
            print(f"  [stats] {ci + 1}/{len(chunks)} ({time.time() - t0:.1f}s)", flush=True)

    for h in handles:
        h.remove()
    del runner, opened, draft, embed_fn, head_fn, handles
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    hessians: Dict[str, torch.Tensor] = {
        k: (v / max(1, counts[k])) for k, v in sums.items() if counts[k] > 0
    }
    print(f"[dflash-fb] Collected X^T X for {len(hessians)} linears in {time.time() - t0:.1f}s", flush=True)

    # Read BF16 drafter weights and pack all requested rates
    src_st = os.path.join(args.draft_dir, "model.safetensors")
    with safe_open(src_st, framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        weights = {k: f.get_tensor(k) for k in all_keys}

    for rate, out_dir in zip(args.rates, args.out):
        tp = time.time()
        os.makedirs(out_dir, exist_ok=True)
        tensors_out: Dict[str, torch.Tensor] = {}
        manifest_tensors: Dict[str, dict] = {}
        n_q, n_pass = 0, 0
        for name in all_keys:
            w = weights[name]
            if w.ndim == 2 and not EXCLUDE_RE.search(name) and w.shape[0] % 32 == 0 and w.shape[1] % 64 == 0:
                h_mat = hessians.get(name)
                col_rms = h_mat.diagonal().clamp_min(1e-12).sqrt().cpu().numpy() if h_mat is not None else None
                # Skip FP64 Cholesky on >16k-wide fc.weight (8.25 GiB in FP64); keep exact col_rms
                h_fb = h_mat if (h_mat is not None and h_mat.shape[0] <= 16384) else None
                packed = pack_tensor_trellis2d(w.to(dev), rate, dev, col_rms=col_rms, second_moment=h_fb, ridge=args.ridge)
                kmap = {}
                for pk, pv in packed.items():
                    full = f"{name}.{pk}"
                    tensors_out[full] = pv.cpu()
                    kmap[pk] = full
                manifest_tensors[name] = {"kind": "dense", "rate": rate, "shape": list(w.shape), "shard": "trellis2d-000.safetensors", "keys": kmap}
                n_q += 1
            else:
                tensors_out[name] = w
                manifest_tensors[name] = {"kind": "passthrough", "shape": list(w.shape), "shard": "trellis2d-000.safetensors", "keys": {"weight": name}}
                n_pass += 1

        save_file(tensors_out, os.path.join(out_dir, "trellis2d-000.safetensors"))
        with open(os.path.join(out_dir, "trellis2d_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump({"format": "trellis2d_v1", "tensors": manifest_tensors}, mf, indent=2)
        for fn in os.listdir(args.draft_dir):
            if fn.endswith(".json") and fn != "model.safetensors.index.json":
                shutil.copy2(os.path.join(args.draft_dir, fn), os.path.join(out_dir, fn))
        sz = os.path.getsize(os.path.join(out_dir, "trellis2d-000.safetensors")) / 1e9
        print(f"[dflash-fb] Packed {rate:.1f}b -> {out_dir} ({sz:.2f} GB, {n_q} quantized, {n_pass} passthrough) in {time.time() - tp:.1f}s", flush=True)


if __name__ == "__main__":
    main()
