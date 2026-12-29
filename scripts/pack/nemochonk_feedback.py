#!/usr/bin/env python3
"""Pack Mistral native MXFP4+BF16 NemoChonk-Nano-95B-A7B-Preview with pair-level error feedback.

Streams the 58.9 GiB native checkpoint one block at a time on synthetic text (`good_text.json`),
accumulates exact per-projection and per-expert input second moments `H = X^T X`, and packs one or
more `(moe_rate, dense_rate)` targets in a single pass with Water's pair-level feedback Trellis2D
encoder. Output format is identical to `scripts/pack/mistral_mxfp4.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.pack.mistral_mxfp4 import _MXFP4_LUT, dequant_mxfp4_gpu  # noqa: E402
from water.codecs.trellis2d.encode import get_universal_codebooks, pack_moe_trellis2d, pack_tensor_trellis2d  # noqa: E402
from water.models.nemochonk import NemoChonkConfig  # noqa: E402
from water.models.tekken import TekkenTokenizer  # noqa: E402
from water.targets.cuda_load import file_kernels, launch  # noqa: E402

_EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2|w3)\.weight$")


class ShardWriter:
    """Streams packed tensors into bounded safetensors shards and builds the manifest."""

    def __init__(self, out_dir: str, dense_rate: float, moe_rate: float, shard_max_gb: float = 4.0) -> None:
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.dense_rate = dense_rate
        self.moe_rate = moe_rate
        self.shard_limit = int(shard_max_gb * (1024 ** 3))
        self.shard_tensors: Dict[str, torch.Tensor] = {}
        self.shard_bytes = 0
        self.shard_idx = 0
        self.total_bytes = 0
        self.manifest: Dict[str, object] = {
            "format": "water_trellis2d_mistral_mxfp4",
            "mode": 4,
            "dense_rate": dense_rate,
            "moe_rate": moe_rate,
            "quantized": {},
            "moe_quantized": {},
            "passthrough": {},
        }

    def flush(self) -> None:
        if not self.shard_tensors:
            return
        fn = f"trellis2d-{self.shard_idx:03d}.safetensors"
        save_file(self.shard_tensors, os.path.join(self.out_dir, fn))
        self.shard_tensors = {}
        self.shard_bytes = 0
        self.shard_idx += 1

    def _add(self, key: str, tensor: torch.Tensor) -> str:
        nbytes = tensor.numel() * tensor.element_size()
        if self.shard_bytes > 0 and self.shard_bytes + nbytes > self.shard_limit:
            self.flush()
        fn = f"trellis2d-{self.shard_idx:03d}.safetensors"
        self.shard_tensors[key] = tensor.cpu().contiguous()
        self.shard_bytes += nbytes
        self.total_bytes += nbytes
        return fn

    def add_passthrough(self, key: str, tensor: torch.Tensor) -> None:
        fn = self._add(key, tensor)
        self.manifest["passthrough"][key] = fn

    def add_dense(self, key: str, shape: List[int], packed: Dict[str, torch.Tensor]) -> None:
        keys_map: Dict[str, str] = {}
        t_b = 0
        fn = ""
        for pk, pv in packed.items():
            full_k = f"{key}__{pk}"
            fn = self._add(full_k, pv)
            keys_map[pk] = full_k
            t_b += pv.numel() * pv.element_size()
        self.manifest["quantized"][key] = {
            "shard": fn,
            "rate": self.dense_rate,
            "mode": 4,
            "shape": shape,
            "bytes": t_b,
            "keys": keys_map,
        }

    def add_moe(self, key: str, packed: Dict[str, torch.Tensor]) -> None:
        keys_map: Dict[str, str] = {}
        t_b = 0
        fn = ""
        for pk, pv in packed.items():
            full_k = f"{key}__{pk}"
            fn = self._add(full_k, pv)
            keys_map[pk] = full_k
            t_b += pv.numel() * pv.element_size()
        self.manifest["moe_quantized"][key] = {
            "shard": fn,
            "rate": self.moe_rate,
            "bytes": t_b,
            "keys": keys_map,
        }

    def finish(self, model_dir: str) -> None:
        self.flush()
        self.manifest["total_bytes"] = self.total_bytes
        with open(os.path.join(self.out_dir, "trellis2d_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2)
        for meta in ("params.json", "tekken.json", "README.md", "LICENSE.md"):
            src = os.path.join(model_dir, meta)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(self.out_dir, meta))
        print(f"  [done] {self.total_bytes / 1e9:.2f} GB in {self.out_dir}", flush=True)


def _load_chunks(tekken_path: str, text_json: str, n_chunks: int, length: int) -> torch.Tensor:
    tok = TekkenTokenizer(tekken_path)
    raw = json.load(open(text_json, encoding="utf-8"))
    texts = raw["texts"] if isinstance(raw, dict) and "texts" in raw else raw
    rows: List[torch.Tensor] = []
    for t in texts:
        ids = tok.encode(t, add_bos=True)
        if len(ids) >= length:
            rows.append(torch.tensor(ids[:length], dtype=torch.long))
            if len(rows) >= n_chunks:
                break
    if not rows:
        raise RuntimeError(f"No texts in {text_json} reached length {length}")
    return torch.stack(rows, dim=0)


def _quantizable_dense(key: str, tensor: torch.Tensor) -> bool:
    skip = ("tok_embeddings", "output.weight", "vision_encoder", "qscale_weight", "router")
    return (
        tensor.ndim == 2
        and tensor.dtype == torch.bfloat16
        and not any(s in key for s in skip)
        and min(tensor.shape) >= 128
        and (tensor.shape[0] % 32 == 0)
        and (tensor.shape[1] % 128 == 0)
    )


def _acc_h(acc: Optional[torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
    xf = inp.float()
    prod = xf.T @ xf
    return prod if acc is None else (acc + prod)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--text", required=True, help="JSON list of synthetic calibration texts")
    ap.add_argument("--n-chunks", type=int, default=192)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--dense-rate", type=float, default=4.0)
    ap.add_argument("--moe-rates", type=float, nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    args = ap.parse_args()
    assert len(args.moe_rates) == len(args.out), "--moe-rates and --out must match in length"

    t0 = time.time()
    dev = torch.device("cuda")
    get_universal_codebooks(dev)
    lut_gpu = _MXFP4_LUT.to(dev)
    cfg = NemoChonkConfig.from_params(os.path.join(args.model_dir, "params.json"))
    chunks = _load_chunks(os.path.join(args.model_dir, "tekken.json"), args.text, args.n_chunks, args.length)
    B, T = chunks.shape
    H = cfg.dim
    print(f"[nemochonk-fb] {B} texts of {T} tokens -> packing moe_rates={args.moe_rates}, dense={args.dense_rate}", flush=True)

    with open(os.path.join(args.model_dir, "consolidated.safetensors.index.json"), encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]

    open_shards: Dict[str, object] = {}

    def get_t(key: str, dtype: Optional[torch.dtype] = None, to_dev: bool = True) -> torch.Tensor:
        fn = weight_map[key]
        if fn not in open_shards:
            open_shards[fn] = safe_open(os.path.join(args.model_dir, fn), framework="pt", device="cpu")
        t = open_shards[fn].get_tensor(key)
        if to_dev:
            t = t.to(dev, non_blocking=True)
        return t.to(dtype) if dtype is not None else t

    writers = [ShardWriter(out_dir, args.dense_rate, mr) for mr, out_dir in zip(args.moe_rates, args.out)]
    written_keys: set[str] = set()

    def pack_dense_key(key: str, w: torch.Tensor, h_mat: Optional[torch.Tensor]) -> None:
        written_keys.add(key)
        if not _quantizable_dense(key, w):
            for wr in writers:
                wr.add_passthrough(key, w)
            return
        col_rms = h_mat.diagonal().clamp_min(1e-12).sqrt().cpu().numpy() if h_mat is not None else None
        packed = pack_tensor_trellis2d(w.to(dev), args.dense_rate, dev, col_rms=col_rms, second_moment=h_mat, ridge=args.ridge)
        for wr in writers:
            wr.add_dense(key, list(w.shape), packed)

    # Compile NemoChonk CUDA kernels for the exact streaming forward pass
    k = {
        **file_kernels("wide", dev),
        **file_kernels("householder", dev),
        **file_kernels("latent_experts", dev),
    }

    def run(fn, grid, block, ka, rows=1):
        launch(fn, grid, block, list(ka), dev, rows=rows)

    # Initial wide residual states stored on host RAM to keep VRAM low
    emb_cpu = get_t("tok_embeddings.weight", torch.bfloat16, to_dev=False)
    res_host: List[torch.Tensor] = []
    for bi in range(B):
        emb = emb_cpu[chunks[bi]].to(dev).contiguous()
        res = torch.empty((T, 3, H), device=dev, dtype=torch.float32)
        run(k["wide_init"], H // 256, 256, (emb, res, T, H), rows=T)
        res_host.append(res.cpu())
        del emb, res
    del emb_cpu

    pending_host: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = [None] * B
    x = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    routed_in = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    xf = torch.empty((T, H), device=dev, dtype=torch.bfloat16)
    gdp_out = torch.empty((T, cfg.gdp_n_heads * cfg.gdp_v_dim), device=dev, dtype=torch.bfloat16)
    e_ids = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.int32)
    e_wts = torch.empty((T, cfg.moe_top_k), device=dev, dtype=torch.float32)
    lat_sum = torch.empty((T, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)

    pat = cfg.pattern
    for i, ch in enumerate(pat):
        if ch == "E":
            continue
        tb = time.time()
        p = f"layers.{i}"
        has_moe = (i + 1 < len(pat) and pat[i + 1] == "E")

        if ch == "-":
            ffn_read = get_t(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = get_t(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = get_t(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = get_t(f"{p}.ffn_norm.weight", torch.bfloat16)
            ffn_w1 = get_t(f"{p}.ffn.ffn.w1.weight", torch.bfloat16)
            ffn_w2 = get_t(f"{p}.ffn.ffn.w2.weight", torch.bfloat16)
            h_w1, h_w2 = None, None
            for bi in range(B):
                res = res_host[bi].to(dev)
                pend = pending_host[bi]
                pw, pret, pupd, pext = (
                    (pend[0].to(dev), pend[1].to(dev), pend[2].to(dev), pend[3].to(dev) if pend[3] is not None else None)
                    if pend is not None else (None, None, None, None)
                )
                run(k["wide_step"], T, 768, (res, pw, pret, pupd, pext, ffn_read, ffn_norm, x, None, None, None, 1 if pend is not None else 0, 1, T, H))
                res_host[bi] = res.cpu()
                h_w1 = _acc_h(h_w1, x)
                h_ffn = F.linear(x, ffn_w1)
                run(k["clamped_relu2"], (h_ffn.numel() + 255) // 256, 256, (h_ffn, h_ffn.numel()))
                h_w2 = _acc_h(h_w2, h_ffn)
                y_ffn = F.linear(h_ffn, ffn_w2)
                pending_host[bi] = (ffn_write.cpu(), ffn_ret.cpu(), y_ffn.cpu(), None)
                del res, h_ffn, y_ffn
            pack_dense_key(f"{p}.ffn.ffn.w1.weight", ffn_w1, h_w1 / (B * T))
            pack_dense_key(f"{p}.ffn.ffn.w2.weight", ffn_w2, h_w2 / (B * T))
            del ffn_read, ffn_write, ffn_ret, ffn_norm, ffn_w1, ffn_w2, h_w1, h_w2
            print(f"block {i:2d} (-): {time.time() - tb:.1f}s", flush=True)
            continue

        attn_read = get_t(f"{p}.attention_connection.reader.read_logit", torch.bfloat16)
        attn_write = get_t(f"{p}.attention_connection.writer.write_logit", torch.bfloat16)
        attn_ret = get_t(f"{p}.attention_connection.writer.discount.retention_logit", torch.bfloat16)
        attn_norm = get_t(f"{p}.attention_norm.weight", torch.bfloat16)
        wq = get_t(f"{p}.attention.wq.weight", torch.bfloat16)
        wk = get_t(f"{p}.attention.wk.weight", torch.bfloat16)
        wv = get_t(f"{p}.attention.wv.weight", torch.bfloat16)
        wo = get_t(f"{p}.attention.wo.weight", torch.bfloat16)
        if ch == "M":
            wg = get_t(f"{p}.attention.wo_gate.weight", torch.bfloat16)
            q_conv = get_t(f"{p}.attention.q_conv1d.weight", torch.bfloat16)
            k_conv = get_t(f"{p}.attention.k_conv1d.weight", torch.bfloat16)
            v_conv = get_t(f"{p}.attention.v_conv1d.weight", torch.bfloat16)
            wb = get_t(f"{p}.attention.w_beta.weight", torch.bfloat16)
            wd = get_t(f"{p}.attention.w_decay.weight", torch.bfloat16)
            wb_wd = torch.cat([wb, wd], dim=0).contiguous()
            del wb, wd
            a_log = get_t(f"{p}.attention.decay.A_log", torch.bfloat16)
            dt_bias = get_t(f"{p}.attention.decay.dt_bias", torch.bfloat16)
            o_norm = get_t(f"{p}.attention.o_norm.weight", torch.bfloat16)

        if has_moe:
            ffn_read = get_t(f"{p}.ffn_connection.reader.read_logit", torch.bfloat16)
            ffn_write = get_t(f"{p}.ffn_connection.writer.write_logit", torch.bfloat16)
            ffn_ret = get_t(f"{p}.ffn_connection.writer.discount.retention_logit", torch.bfloat16)
            ffn_norm = get_t(f"{p}.ffn_norm.weight", torch.bfloat16)
            shortcut_read = get_t(f"{p}.shortcut_moe_reader.read_logit", torch.bfloat16)
            shortcut_pre_norm = get_t(f"{p}.shortcut_moe_pre_norm.weight", torch.bfloat16)
            gate_w = get_t(f"{p}.gate.weight", torch.bfloat16)
            down_w = get_t(f"{p}.routed_expert_down_proj.weight", torch.bfloat16)
            router_bias = get_t(f"{p}.router_biases", torch.float32)
            latent_norm = get_t(f"{p}.routed_expert_norm.weight", torch.bfloat16)
            up_w = get_t(f"{p}.routed_expert_up_proj.weight", torch.bfloat16)
            sh_w1 = get_t(f"{p}.shared_experts.w1.weight", torch.bfloat16)
            sh_w2 = get_t(f"{p}.shared_experts.w2.weight", torch.bfloat16)
            E = cfg.moe_num_experts
            w1_3d = torch.stack([dequant_mxfp4_gpu(get_t(f"{p}.experts.{ei}.w1.weight"), get_t(f"{p}.experts.{ei}.w1.weight_scale"), lut_gpu).to(torch.bfloat16) for ei in range(E)], dim=0)
            w2_3d = torch.stack([dequant_mxfp4_gpu(get_t(f"{p}.experts.{ei}.w2.weight"), get_t(f"{p}.experts.{ei}.w2.weight_scale"), lut_gpu).to(torch.bfloat16) for ei in range(E)], dim=0)
            h_routed_in, h_xf, h_sh_w2, h_lat = None, None, None, None
            h_e1 = torch.zeros((E, cfg.moe_latent_dim, cfg.moe_latent_dim), device=dev, dtype=torch.float32)
            he_chunks: List[List[torch.Tensor]] = [[] for _ in range(E)]
            e_cnt = torch.zeros(E, dtype=torch.long)

        h_x, h_wo = None, None
        for bi in range(B):
            res = res_host[bi].to(dev)
            pend = pending_host[bi]
            pw, pret, pupd, pext = (
                (pend[0].to(dev), pend[1].to(dev), pend[2].to(dev), pend[3].to(dev) if pend[3] is not None else None)
                if pend is not None else (None, None, None, None)
            )
            has_w = 1 if pend is not None else 0
            if has_moe:
                run(k["wide_step"], T, 768, (res, pw, pret, pupd, pext, shortcut_read, shortcut_pre_norm, routed_in, attn_read, attn_norm, x, has_w, 2, T, H))
                h_routed_in = _acc_h(h_routed_in, routed_in)
                r_logits = F.linear(routed_in, gate_w)
                down_in = F.linear(routed_in, down_w)
                run(k["choose_experts"], T, 512, (r_logits, router_bias, e_ids, e_wts, T, cfg.moe_routed_scale))
            else:
                run(k["wide_step"], T, 768, (res, pw, pret, pupd, pext, attn_read, attn_norm, x, None, None, None, has_w, 1, T, H))

            h_x = _acc_h(h_x, x)
            if ch == "M":
                q, kk, v, g = F.linear(x, wq), F.linear(x, wk), F.linear(x, wv), F.linear(x, wg)
                bd = F.linear(x, wb_wd)
                gdp_state = torch.zeros((cfg.gdp_n_heads, cfg.gdp_v_dim, cfg.gdp_qk_dim), device=dev, dtype=torch.float32)
                mixed = [torch.empty_like(t) for t in (q, kk, v)]
                conv_q = torch.zeros((3, 3072), device=dev, dtype=torch.bfloat16)
                conv_k = torch.zeros((3, 9216), device=dev, dtype=torch.bfloat16)
                conv_v = torch.zeros((3, 4608), device=dev, dtype=torch.bfloat16)
                run(k["conv_prompt"], 66, 256, (q, q_conv, conv_q, mixed[0], kk, k_conv, conv_k, mixed[1], v, v_conv, conv_v, mixed[2], T, 0), rows=(T + 15) // 16)
                run(k["householder_step"], cfg.gdp_v_dim // 8, 256, (*mixed, bd[:, :72].contiguous(), bd[:, 72:].contiguous(), a_log, dt_bias, gdp_state, gdp_out, T, cfg.gdp_n_heads, cfg.gdp_v_dim), rows=cfg.gdp_n_heads)
                run(k["gate_norm"], T * cfg.gdp_n_heads, cfg.gdp_v_dim, (gdp_out, g, o_norm, T, cfg.gdp_n_heads, cfg.gdp_v_dim))
                h_wo = _acc_h(h_wo, gdp_out)
                y_mix = F.linear(gdp_out, wo)
            else:
                q, kk, v = F.linear(x, wq), F.linear(x, wk), F.linear(x, wv)
                q_4d = q.view(1, T, 16, 256).transpose(1, 2)
                k_4d = kk.view(1, 1, T, 256).expand(1, 16, T, 256)
                v_4d = v.view(1, 1, T, 256).expand(1, 16, T, 256)
                ao = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, is_causal=True, scale=0.0625).transpose(1, 2).reshape(T, 4096)
                h_wo = _acc_h(h_wo, ao)
                y_mix = F.linear(ao, wo)

            if has_moe:
                run(k["wide_step"], T, 768, (res, attn_write, attn_ret, y_mix, None, ffn_read, ffn_norm, xf, None, None, None, 1, 1, T, H))
                h_xf = _acc_h(h_xf, xf)
                sh_h = F.linear(xf, sh_w1)
                run(k["clamped_relu2"], (sh_h.numel() + 255) // 256, 256, (sh_h, sh_h.numel()))
                h_sh_w2 = _acc_h(h_sh_w2, sh_h)
                y_shared = F.linear(sh_h, sh_w2)
                P = T * cfg.moe_top_k
                p_out = torch.empty((P, cfg.moe_latent_dim), device=dev, dtype=torch.bfloat16)
                sorted_e, perm = torch.sort(e_ids.reshape(-1))
                tok_base = torch.arange(T, device=dev, dtype=torch.long).repeat_interleave(cfg.moe_top_k)
                counts = torch.bincount(sorted_e, minlength=E).tolist()
                off = 0
                for ei, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    idx_p = perm[off : off + cnt]
                    di = down_in[tok_base[idx_p]]
                    df = di.float()
                    h_e1[ei].addmm_(df.T, df)
                    he = F.linear(di, w1_3d[ei])
                    run(k["clamped_relu2"], (he.numel() + 255) // 256, 256, (he, he.numel()))
                    he_chunks[ei].append(he.cpu())
                    p_out[idx_p] = F.linear(he, w2_3d[ei])
                    e_cnt[ei] += cnt
                    off += cnt
                run(k["weighted_sum_norm"], T, 256, (p_out, e_wts, latent_norm, lat_sum, T, cfg.moe_top_k, cfg.moe_latent_dim))
                h_lat = _acc_h(h_lat, lat_sum)
                y_routed = F.linear(lat_sum, up_w)
                pending_host[bi] = (ffn_write.cpu(), ffn_ret.cpu(), y_shared.cpu(), y_routed.cpu())
            else:
                pending_host[bi] = (attn_write.cpu(), attn_ret.cpu(), y_mix.cpu(), None)
            res_host[bi] = res.cpu()
            del res

        t_stat = time.time() - tb
        te = time.time()
        h_x_mean = h_x / (B * T)
        pack_dense_key(f"{p}.attention.wq.weight", wq, h_x_mean)
        pack_dense_key(f"{p}.attention.wk.weight", wk, h_x_mean)
        pack_dense_key(f"{p}.attention.wv.weight", wv, h_x_mean)
        pack_dense_key(f"{p}.attention.wo.weight", wo, h_wo / (B * T))
        if ch == "M":
            pack_dense_key(f"{p}.attention.wo_gate.weight", wg, h_x_mean)
        if has_moe:
            pack_dense_key(f"{p}.routed_expert_down_proj.weight", down_w, h_routed_in / (B * T))
            pack_dense_key(f"{p}.routed_expert_up_proj.weight", up_w, h_lat / (B * T))
            pack_dense_key(f"{p}.shared_experts.w1.weight", sh_w1, h_xf / (B * T))
            pack_dense_key(f"{p}.shared_experts.w2.weight", sh_w2, h_sh_w2 / (B * T))
            # Compute h_e2 in one GPU matmul per expert (eliminates 98k x 64MB PCIe transfers)
            h_e2 = torch.zeros((E, w2_3d.shape[2], w2_3d.shape[2]), device="cpu", dtype=torch.float32)
            for ei in range(E):
                if he_chunks[ei]:
                    h_all = torch.cat(he_chunks[ei], dim=0).to(dev, dtype=torch.float32)
                    h_e2[ei] = (h_all.T @ h_all).cpu()
                    del h_all
                    he_chunks[ei].clear()
            del he_chunks
            h_e1 = h_e1.cpu()
            # Normalize per-expert Hessians (fallback to mean over active experts for any unseen expert)
            mean_e1 = h_e1.sum(0) / max(1, int(e_cnt.sum()))
            mean_e2 = h_e2.sum(0) / max(1, int(e_cnt.sum()))
            for ei in range(E):
                if e_cnt[ei] > 0:
                    h_e1[ei] /= float(e_cnt[ei])
                    h_e2[ei] /= float(e_cnt[ei])
                else:
                    h_e1[ei] = mean_e1
                    h_e2[ei] = mean_e2
            for mr, wr in zip(args.moe_rates, writers):
                wr.add_moe(f"{p}.experts.w1.weight", pack_moe_trellis2d(w1_3d, mr, dev, second_moment=h_e1, ridge=args.ridge))
                wr.add_moe(f"{p}.experts.w2.weight", pack_moe_trellis2d(w2_3d, mr, dev, second_moment=h_e2, ridge=args.ridge))
            for ei in range(E):
                written_keys.update((f"{p}.experts.{ei}.w1.weight", f"{p}.experts.{ei}.w1.weight_scale", f"{p}.experts.{ei}.w2.weight", f"{p}.experts.{ei}.w2.weight_scale"))
            del ffn_read, ffn_write, ffn_ret, ffn_norm, shortcut_read, shortcut_pre_norm, gate_w, down_w
            del router_bias, latent_norm, up_w, sh_w1, sh_w2, w1_3d, w2_3d, h_routed_in, h_xf, h_sh_w2, h_lat, h_e1, h_e2
        del attn_read, attn_write, attn_ret, attn_norm, wq, wk, wv, wo, h_x, h_wo
        if ch == "M":
            del wg, q_conv, k_conv, v_conv, wb_wd, a_log, dt_bias, o_norm
        print(f"block {i:2d} ({ch}{'+E' if has_moe else ''}): stats {t_stat:.1f}s, pack {time.time() - te:.1f}s", flush=True)

    # Copy all remaining passthrough tensors (embeddings, output head, norms, routers, vision, convs)
    for key in sorted(weight_map):
        if key in written_keys or (key.endswith("_scale") and ".experts." in key):
            continue
        t = get_t(key, to_dev=False)
        for wr in writers:
            wr.add_passthrough(key, t)

    for wr in writers:
        wr.finish(args.model_dir)
    print(f"[nemochonk-fb] ALL DONE in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
