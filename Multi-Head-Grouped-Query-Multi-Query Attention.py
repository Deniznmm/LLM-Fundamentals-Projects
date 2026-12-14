#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
پیاده‌سازی Multi-Head / Grouped-Query / Multi-Query Attention
و مقایسه سرعت و حافظه

Implementation of Multi-Head (MHA), Grouped-Query (GQA) and Multi-Query (MQA)
attention in PyTorch, with:
  * one unified module  (MHA: n_kv = n_heads | GQA: 1 < n_kv < n_heads | MQA: n_kv = 1)
  * optional RoPE, causal masking, KV-cache (for autoregressive decoding)
  * two kernels: "manual" (explicit matmul/softmax, no KV duplication)
                 and "sdpa"   (torch.nn.functional.scaled_dot_product_attention)
  * correctness tests (against nn.MultiheadAttention, between variants, cache vs full)
  * benchmarks: prefill + decode (latency, throughput, peak memory, KV-cache size)
  * CSV + PNG output

Usage examples
--------------
  python attention_benchmark.py                      # auto device, tests + benchmarks
  python attention_benchmark.py --full               # force full-size config even on CPU
  python attention_benchmark.py --impl both --rope   # compare manual vs sdpa, with RoPE
  python attention_benchmark.py --skip_tests --d_model 4096 --n_heads 32 --gqa_kv_heads 8
  python attention_benchmark.py --prefill_lens 512 2048 --decode_ctx 2048 8192 16384

Requires: torch >= 2.0   (matplotlib optional, for the plot)
"""

import argparse
import csv
import gc
import math
import os
import statistics
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def _check_enable_gqa() -> bool:
    """Does this PyTorch version support F.scaled_dot_product_attention(enable_gqa=...)?"""
    try:
        q = torch.zeros(1, 2, 1, 4)
        k = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except Exception:
        return False


HAS_ENABLE_GQA = _check_enable_gqa()

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def dtype_bytes(dtype: torch.dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


def kv_cache_bytes(batch: int, n_kv_heads: int, seq_len: int, head_dim: int,
                   dtype: torch.dtype, n_layers: int = 1) -> int:
    """Analytic KV-cache size: 2 (K and V) * B * Hkv * S * D * bytes * layers."""
    return 2 * batch * n_kv_heads * seq_len * head_dim * dtype_bytes(dtype) * n_layers


# ----------------------------------------------------------------------------
# Rotary position embedding (optional)
# ----------------------------------------------------------------------------
def precompute_rope(head_dim: int, max_len: int, base: float = 10000.0,
                    device=None) -> Tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv_freq)            # (max_len, head_dim/2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D); cos/sin: (T, D/2). Half-split ("rotate_half") convention."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    cos = cos[None, None]
    sin = sin[None, None]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


# ----------------------------------------------------------------------------
# KV cache
# ----------------------------------------------------------------------------
class KVCache:
    """Pre-allocated KV cache for ONE attention layer. Shape: (B, n_kv_heads, max_len, head_dim)."""

    def __init__(self, batch: int, n_kv_heads: int, max_len: int, head_dim: int,
                 dtype: torch.dtype, device):
        self.k = torch.zeros(batch, n_kv_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.length = 0

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = k_new.shape[2]
        assert self.length + t <= self.k.shape[2], "KV cache overflow"
        self.k[:, :, self.length:self.length + t] = k_new
        self.v[:, :, self.length:self.length + t] = v_new
        self.length += t
        return self.k[:, :, :self.length], self.v[:, :, :self.length]

    def reset(self):
        self.length = 0

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


# ----------------------------------------------------------------------------
# Unified attention: MHA / GQA / MQA
# ----------------------------------------------------------------------------
class Attention(nn.Module):
    """
    n_kv_heads == n_heads        -> Multi-Head Attention  (MHA)
    1 < n_kv_heads < n_heads     -> Grouped-Query Attention (GQA)
    n_kv_heads == 1              -> Multi-Query Attention (MQA)

    Query head h uses key/value head  h // (n_heads // n_kv_heads).
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: Optional[int] = None,
                 bias: bool = False, dropout: float = 0.0, causal: bool = True,
                 impl: str = "sdpa", use_rope: bool = False, max_seq_len: int = 8192,
                 rope_base: float = 10000.0):
        super().__init__()
        n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert impl in ("sdpa", "manual")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dropout = dropout
        self.causal = causal
        self.impl = impl
        self.use_rope = use_rope

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

        if use_rope:
            cos, sin = precompute_rope(self.head_dim, max_seq_len, rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    # ---- kind name -------------------------------------------------------
    @property
    def kind(self) -> str:
        if self.n_kv_heads == self.n_heads:
            return "MHA"
        if self.n_kv_heads == 1:
            return "MQA"
        return "GQA"

    # ---- kernels ---------------------------------------------------------
    def _mask(self, T: int, S: int, start_pos: int, device) -> torch.Tensor:
        """Boolean mask (T, S); True = may attend. Query i sits at absolute pos start_pos+i."""
        q_pos = torch.arange(start_pos, start_pos + T, device=device)[:, None]
        k_pos = torch.arange(S, device=device)[None, :]
        return k_pos <= q_pos

    def _attn_manual(self, q, k, v, start_pos):
        """
        Explicit attention. K/V are NOT duplicated: the n_rep query heads that share
        one KV head are folded into the query-length axis, so each KV head is used in a
        single regular GEMM:  (B,Hkv,g*T,D) @ (B,Hkv,D,S).
        """
        B, H, T, D = q.shape
        Hkv, S = k.shape[1], k.shape[2]
        g = self.n_rep
        qg = q.reshape(B, Hkv, g * T, D)                                   # row index = r*T + t
        scores = torch.matmul(qg, k.transpose(-1, -2)) * self.scale        # (B,Hkv,g*T,S)
        if self.causal and T > 1:
            mask = self._mask(T, S, start_pos, q.device)                   # (T,S)
            scores = scores.view(B, Hkv, g, T, S).masked_fill(~mask, float("-inf")).view(B, Hkv, g * T, S)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.dropout > 0.0 and self.training:
            probs = F.dropout(probs, p=self.dropout)
        out = torch.matmul(probs, v)                                       # (B,Hkv,g*T,D)
        return out.reshape(B, H, T, D)

    def _attn_sdpa(self, q, k, v, start_pos):
        T, S = q.shape[2], k.shape[2]
        kwargs = {}
        if self.n_rep > 1:
            if HAS_ENABLE_GQA:
                kwargs["enable_gqa"] = True
            else:  # older torch: materialise the repeated K/V (extra memory!)
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
        mask, is_causal = None, False
        if self.causal and T > 1:
            if start_pos == 0 and T == S:
                is_causal = True
            else:
                mask = self._mask(T, S, start_pos, q.device)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0, **kwargs)

    # ---- forward ---------------------------------------------------------
    def forward(self, x: torch.Tensor, cache: Optional[KVCache] = None) -> torch.Tensor:
        B, T, _ = x.shape
        start_pos = cache.length if cache is not None else 0

        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)     # (B,H,T,D)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hkv,T,D)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos = self.rope_cos[start_pos:start_pos + T]
            sin = self.rope_sin[start_pos:start_pos + T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if cache is not None:
            k, v = cache.update(k, v)

        if self.impl == "sdpa":
            out = self._attn_sdpa(q, k, v, start_pos)
        else:
            out = self._attn_manual(q, k, v, start_pos)

        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return self.wo(out)


def make_attention(kind: str, d_model: int, n_heads: int, gqa_kv_heads: int, **kw) -> Attention:
    n_kv = {"MHA": n_heads, "GQA": gqa_kv_heads, "MQA": 1}[kind]
    return Attention(d_model, n_heads, n_kv, **kw)


# ----------------------------------------------------------------------------
# Correctness tests
# ----------------------------------------------------------------------------
def _ok(name: str, a: torch.Tensor, b: torch.Tensor, atol: float = 1e-4) -> bool:
    err = (a - b).abs().max().item()
    status = "PASS" if err <= atol else "FAIL"
    print(f"  [{status}] {name:<62s} max|diff| = {err:.2e}")
    return err <= atol


def run_tests(device: str = "cpu") -> bool:
    print("\n=== Correctness tests (float32) ===")
    torch.manual_seed(0)
    d, H, G, B, T = 64, 8, 2, 2, 16
    x = torch.randn(B, T, d, device=device)
    all_ok = True

    # 1) MHA vs torch.nn.MultiheadAttention
    mha = Attention(d, H, H, impl="manual", causal=True).to(device).eval()
    ref = nn.MultiheadAttention(d, H, bias=False, batch_first=True).to(device).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mha.wq.weight, mha.wk.weight, mha.wv.weight], 0))
        ref.out_proj.weight.copy_(mha.wo.weight)
        mask = nn.Transformer.generate_square_subsequent_mask(T).to(device)
        y_ref, _ = ref(x, x, x, attn_mask=mask, need_weights=False)
        all_ok &= _ok("MHA(manual) == nn.MultiheadAttention", mha(x), y_ref)
        mha.impl = "sdpa"
        all_ok &= _ok("MHA(sdpa)   == nn.MultiheadAttention", mha(x), y_ref)

    # 2) manual == sdpa for all variants (with RoPE, to also test RoPE path)
    for kind in ("MHA", "GQA", "MQA"):
        m = make_attention(kind, d, H, G, use_rope=True, max_seq_len=64).to(device).eval()
        with torch.no_grad():
            m.impl = "manual"; y1 = m(x)
            m.impl = "sdpa";   y2 = m(x)
        all_ok &= _ok(f"{kind}: manual == sdpa (RoPE on)", y1, y2)

    # 3) GQA / MQA == MHA whose K/V weights are replicated per group
    for kind in ("GQA", "MQA"):
        g = make_attention(kind, d, H, G, impl="manual", use_rope=True, max_seq_len=64).to(device).eval()
        m = Attention(d, H, H, impl="manual", use_rope=True, max_seq_len=64).to(device).eval()
        D = g.head_dim
        with torch.no_grad():
            m.wq.weight.copy_(g.wq.weight)
            m.wo.weight.copy_(g.wo.weight)
            for src, dst in ((g.wk, m.wk), (g.wv, m.wv)):
                w = src.weight.view(g.n_kv_heads, D, d).repeat_interleave(g.n_rep, dim=0)
                dst.weight.copy_(w.reshape(H * D, d))
            all_ok &= _ok(f"{kind} == MHA with replicated K/V weights", g(x), m(x))

    # 4) KV-cache incremental decoding == full forward
    for kind in ("MHA", "GQA", "MQA"):
        for impl in ("manual", "sdpa"):
            m = make_attention(kind, d, H, G, impl=impl, use_rope=True, max_seq_len=64).to(device).eval()
            with torch.no_grad():
                full = m(x)
                cache = KVCache(B, m.n_kv_heads, T, m.head_dim, x.dtype, device)
                t0 = T // 2
                outs = [m(x[:, :t0], cache)]                 # chunked prefill (T0 > 1)
                for t in range(t0, T):                       # token-by-token decode
                    outs.append(m(x[:, t:t + 1], cache))
                inc = torch.cat(outs, dim=1)
            all_ok &= _ok(f"{kind}/{impl}: prefill+decode with cache == full forward", inc, full)

    # 5) parameter counts follow the expected formula
    for kind in ("MHA", "GQA", "MQA"):
        m = make_attention(kind, d, H, G)
        D = d // H
        expected = d * H * D * 2 + d * m.n_kv_heads * D * 2
        got = sum(p.numel() for p in m.parameters())
        s = "PASS" if got == expected else "FAIL"
        all_ok &= got == expected
        print(f"  [{s}] {kind}: #params = {got} (expected {expected})")

    print("ALL TESTS PASSED" if all_ok else "SOME TESTS FAILED")
    return all_ok


# ----------------------------------------------------------------------------
# Benchmark helpers
# ----------------------------------------------------------------------------
def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device: str, warmup: int, iters: int) -> float:
    """Median latency in milliseconds."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    if device == "cuda":
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def cleanup(device: str):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def bench_prefill(kind, impl, args, dtype, device, seq_len) -> Dict:
    cleanup(device)
    model = make_attention(kind, args.d_model, args.n_heads, args.gqa_kv_heads,
                           impl=impl, use_rope=args.rope, max_seq_len=max(seq_len, 16)).to(device, dtype).eval()
    x = torch.randn(args.batch, seq_len, args.d_model, device=device, dtype=dtype)
    row = dict(bench="prefill", kind=kind, impl=impl, n_heads=args.n_heads, n_kv_heads=model.n_kv_heads,
               batch=args.batch, seq=seq_len, ms=None, tokens_per_s=None, peak_mem_mb=None,
               kv_cache_mb=kv_cache_bytes(args.batch, model.n_kv_heads, seq_len, model.head_dim, dtype) / 2**20,
               params_m=sum(p.numel() for p in model.parameters()) / 1e6)
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            ms = time_fn(lambda: model(x), device, args.warmup, args.iters)
        row["ms"] = ms
        row["tokens_per_s"] = args.batch * seq_len / (ms / 1e3)
        if device == "cuda":
            row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    except torch.cuda.OutOfMemoryError:
        row["ms"] = "OOM"
    del model, x
    cleanup(device)
    return row


def bench_decode(kind, impl, args, dtype, device, ctx) -> Dict:
    """Latency of generating ONE token given a KV-cache that already holds `ctx` tokens."""
    cleanup(device)
    B = args.decode_batch
    model = make_attention(kind, args.d_model, args.n_heads, args.gqa_kv_heads,
                           impl=impl, use_rope=args.rope, max_seq_len=ctx + 8).to(device, dtype).eval()
    row = dict(bench="decode", kind=kind, impl=impl, n_heads=args.n_heads, n_kv_heads=model.n_kv_heads,
               batch=B, seq=ctx, ms=None, tokens_per_s=None, peak_mem_mb=None,
               kv_cache_mb=kv_cache_bytes(B, model.n_kv_heads, ctx, model.head_dim, dtype) / 2**20,
               params_m=sum(p.numel() for p in model.parameters()) / 1e6)
    try:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        cache = KVCache(B, model.n_kv_heads, ctx + 1, model.head_dim, dtype, device)
        cache.k.normal_()
        cache.v.normal_()
        x1 = torch.randn(B, 1, args.d_model, device=device, dtype=dtype)

        def step():
            cache.length = ctx           # keep the context length constant for every timed step
            return model(x1, cache)

        with torch.inference_mode():
            ms = time_fn(step, device, args.warmup, args.iters)
        row["ms"] = ms
        row["tokens_per_s"] = B / (ms / 1e3)
        if device == "cuda":
            row["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        del cache, x1
    except torch.cuda.OutOfMemoryError:
        row["ms"] = "OOM"
    del model
    cleanup(device)
    return row


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def fmt(v, spec=".3f"):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    return format(v, spec)


def print_table(rows: List[Dict], title: str):
    print(f"\n=== {title} ===")
    hdr = f"{'kind':<5}{'impl':<8}{'Hkv':>4}{'batch':>6}{'seq/ctx':>9}{'ms':>11}{'tok/s':>13}" \
          f"{'peakMB':>10}{'KV-MB':>10}{'params(M)':>11}{'speedup':>9}"
    print(hdr)
    print("-" * len(hdr))
    # speedup is relative to MHA with the same (impl, batch, seq)
    base = {(r["impl"], r["batch"], r["seq"]): r["ms"]
            for r in rows if r["kind"] == "MHA" and isinstance(r["ms"], (int, float))}
    last_key = None
    for r in sorted(rows, key=lambda r: (r["seq"], r["impl"], ["MHA", "GQA", "MQA"].index(r["kind"]))):
        key = (r["seq"], r["impl"])
        if last_key is not None and key != last_key:
            print()
        last_key = key
        b = base.get((r["impl"], r["batch"], r["seq"]))
        sp = (b / r["ms"]) if (b and isinstance(r["ms"], (int, float))) else None
        print(f"{r['kind']:<5}{r['impl']:<8}{r['n_kv_heads']:>4}{r['batch']:>6}{r['seq']:>9}"
              f"{fmt(r['ms']):>11}{fmt(r['tokens_per_s'], ',.0f'):>13}{fmt(r['peak_mem_mb'], '.1f'):>10}"
              f"{fmt(r['kv_cache_mb'], '.1f'):>10}{fmt(r['params_m'], '.2f'):>11}"
              f"{(fmt(sp, '.2f') + 'x') if sp else 'n/a':>9}")


def print_kv_projection(args, dtype):
    """Analytic KV-cache size for a full model (n_layers) — what really matters in serving."""
    D = args.d_model // args.n_heads
    print(f"\n=== Analytic KV-cache size for the whole model "
          f"(layers={args.n_layers}, batch={args.decode_batch}, dtype={dtype}) ===")
    print(f"{'ctx':>8}" + "".join(f"{k + f' (Hkv={n})':>20}" for k, n in
                                 (("MHA", args.n_heads), ("GQA", args.gqa_kv_heads), ("MQA", 1))))
    for ctx in args.decode_ctx:
        cells = []
        for n_kv in (args.n_heads, args.gqa_kv_heads, 1):
            gb = kv_cache_bytes(args.decode_batch, n_kv, ctx, D, dtype, args.n_layers) / 2**30
            cells.append(f"{gb:>17.2f} GB")
        print(f"{ctx:>8}" + "".join(cells))


def save_csv(rows: List[Dict], path: str):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {path}")


def save_plot(prefill: List[Dict], decode: List[Dict], path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipping plot")
        return

    def series(rows, kind, impl, field):
        pts = sorted((r["seq"], r[field]) for r in rows
                     if r["kind"] == kind and r["impl"] == impl and isinstance(r[field], (int, float)))
        return [p[0] for p in pts], [p[1] for p in pts]

    impls = sorted({r["impl"] for r in prefill + decode})
    impl = "sdpa" if "sdpa" in impls else impls[0]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    panels = [(prefill, "ms", "Prefill latency (ms) vs sequence length", "seq length"),
              (decode, "ms", "Decode latency / token (ms) vs context", "context length"),
              (decode, "kv_cache_mb", "KV-cache size (MB, 1 layer) vs context", "context length")]
    for a, (rows, field, title, xl) in zip(ax, panels):
        for kind, mk in (("MHA", "o"), ("GQA", "s"), ("MQA", "^")):
            xs, ys = series(rows, kind, impl, field)
            if xs:
                a.plot(xs, ys, marker=mk, label=kind)
        a.set_title(f"{title}  [{impl}]", fontsize=10)
        a.set_xlabel(xl)
        a.set_xscale("log", base=2)
        a.grid(alpha=0.3)
        a.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    print(f"Saved: {path}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="MHA vs GQA vs MQA: correctness, speed and memory")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    p.add_argument("--d_model", type=int, default=2048)
    p.add_argument("--n_heads", type=int, default=32)
    p.add_argument("--gqa_kv_heads", type=int, default=8, help="number of KV heads used for GQA")
    p.add_argument("--n_layers", type=int, default=32, help="only for the analytic whole-model KV-cache table")
    p.add_argument("--batch", type=int, default=4, help="batch size for prefill benchmark")
    p.add_argument("--decode_batch", type=int, default=8, help="batch size for decode benchmark")
    p.add_argument("--prefill_lens", type=int, nargs="+", default=[512, 1024, 2048])
    p.add_argument("--decode_ctx", type=int, nargs="+", default=[1024, 4096, 8192])
    p.add_argument("--impl", default="sdpa", choices=["sdpa", "manual", "both"])
    p.add_argument("--rope", action="store_true", help="enable rotary position embedding")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--full", action="store_true", help="do not shrink the config on CPU")
    p.add_argument("--skip_tests", action="store_true")
    p.add_argument("--out_dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    if args.dtype == "auto":
        dtype = torch.float16 if device == "cuda" else torch.float32
    else:
        dtype = DTYPES[args.dtype]

    if device == "cpu" and not args.full:
        # Shrink workload so the script finishes in reasonable time on CPU.
        args.d_model, args.n_heads, args.gqa_kv_heads = 512, 8, 2
        args.batch, args.decode_batch = 2, 4
        args.prefill_lens, args.decode_ctx = [128, 256, 512], [256, 1024, 2048]
        args.warmup, args.iters = 2, 5
        print("[info] CPU detected -> using a reduced config (use --full to override)")

    assert args.d_model % args.n_heads == 0 and args.n_heads % args.gqa_kv_heads == 0

    print(f"torch {torch.__version__} | device={device} | dtype={dtype} | "
          f"SDPA enable_gqa={'yes' if HAS_ENABLE_GQA else 'no (K/V get repeated -> more memory)'}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"d_model={args.d_model}  heads={args.n_heads}  head_dim={args.d_model // args.n_heads}  "
          f"GQA kv_heads={args.gqa_kv_heads}  MQA kv_heads=1  rope={args.rope}")

    if not args.skip_tests:
        if not run_tests("cpu"):
            raise SystemExit("Correctness tests failed -> aborting benchmark")

    impls = ["sdpa", "manual"] if args.impl == "both" else [args.impl]
    kinds = ["MHA", "GQA", "MQA"]
    torch.manual_seed(0)

    prefill_rows, decode_rows = [], []
    for impl in impls:
        for L in args.prefill_lens:
            for kind in kinds:
                prefill_rows.append(bench_prefill(kind, impl, args, dtype, device, L))
        for ctx in args.decode_ctx:
            for kind in kinds:
                decode_rows.append(bench_decode(kind, impl, args, dtype, device, ctx))

    print_table(prefill_rows, f"PREFILL / full forward pass  (batch={args.batch})")
    print_table(decode_rows, f"DECODE / one new token with a KV-cache of length ctx  (batch={args.decode_batch})")
    print_kv_projection(args, dtype)
    if device == "cpu":
        print("\n[note] peak memory is only measured on CUDA; on CPU rely on the KV-cache columns.")

    os.makedirs(args.out_dir, exist_ok=True)
    save_csv(prefill_rows + decode_rows, os.path.join(args.out_dir, "benchmark_results.csv"))
    save_plot(prefill_rows, decode_rows, os.path.join(args.out_dir, "benchmark_plot.png"))


if __name__ == "__main__":
    main()
