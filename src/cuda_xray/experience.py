"""Local hardware optimization experience library (`cuda-xray experience`).

Inspired by CUDA-L1 and EvoEngineer without any vector-database bloat: stores
verified GPU optimization lessons in local JSONL and ranks matches using
deterministic BM25 + architecture/bottleneck/family tag scoring.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Sequence

from .chip_profiles import base_arch, normalize_arch

EXPERIENCE_SCHEMA = "cuda-xray-experience/1"

VALID_BOTTLENECKS: tuple[str, ...] = (
    "memory_bound",
    "compute_bound",
    "latency_bound",
    "sync_bound",
)

VALID_FAMILIES: tuple[str, ...] = (
    "gqa",
    "gemv",
    "gemm",
    "moe",
    "norm",
    "rope",
    "quant",
    "elementwise",
    "general",
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def default_experience_db_path() -> Path:
    """Return the default user-appendable JSONL experience DB path."""
    env_override = os.environ.get("CUDA_XRAY_EXPERIENCE_DB", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".local" / "share" / "cuda-xray" / "experience.jsonl"


BUILTIN_EXPERIENCES: tuple[dict[str, Any], ...] = (
    {
        "id": "bw-pdl-wait-overlap",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["latency_bound", "sync_bound"],
        "families": ["gqa", "gemv", "moe", "norm", "rope", "quant", "general"],
        "title": "Blackwell PDL griddepcontrol.wait critical-path hiding",
        "do": (
            "Defer cudaGridDependencySynchronize() / griddepcontrol.wait until after "
            "CTA prologue address setup, scale loads, and independent weight prefetches; "
            "emit griddepcontrol.launch_dependents as soon as output writes complete."
        ),
        "avoid": (
            "Placing pdl_wait() at line 1 of the kernel before prologue work or omitting "
            "launch_dependents, which serializes consecutive kernels on the same stream."
        ),
        "gain_pct": 12.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a decode graphs: hiding dependent prologue "
            "behind predecessor epilogue cuts inter-kernel critical-path stalls by 8-15%."
        ),
        "tags": ["pdl", "griddepcontrol", "blackwell", "overlap", "prologue", "epilogue"],
        "source": "builtin",
    },
    {
        "id": "bw-vec4-ldst-coalesced",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89", "sm_86"],
        "bottlenecks": ["memory_bound", "latency_bound"],
        "families": ["gemv", "gqa", "moe", "norm", "rope", "quant", "elementwise", "general"],
        "title": "128-bit .v4.u32 / uint4 coalesced global loads and stores",
        "do": (
            "Vectorize contiguous global memory accesses to 128-bit uint4/float4 "
            "(ld.global.v4.u32 / st.global.v4.u32) with aligned base pointers and "
            "explicit scalar tail handling only for unaligned remainders."
        ),
        "avoid": (
            "Issuing per-element scalar ld.global.b16/b32 loops across warps, which "
            "quadruples LSU issue pressure and triggers LG throttle stalls."
        ),
        "gain_pct": 35.0,
        "evidence": (
            "Production GEMV/norm/quant kernels on sm_120a/sm_121a/sm_89: upgrading scalar "
            "loads to .v4.u32 removes 4x LSU instructions and improves DRAM SOL by 25-45%."
        ),
        "tags": ["vectorized", "v4", "uint4", "float4", "coalesced", "lsu", "bandwidth"],
        "source": "builtin",
    },
    {
        "id": "bw-gqa-qrows4-batched",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89"],
        "bottlenecks": ["memory_bound", "latency_bound"],
        "families": ["gqa"],
        "title": "Q_ROWS=4 batched GQA decode to amortize KV reads",
        "do": (
            "Tile 4 (or full GQA group) query heads per CTA (Q_ROWS=4) sharing a single "
            "KV tile load in registers/SMEM to multiply arithmetic intensity and raise "
            "active warp occupancy during decode."
        ),
        "avoid": (
            "Assigning 1 query head per CTA in GQA decode, which re-streams identical KV "
            "cache pages G times from DRAM/LPDDR5X and starves SM warps."
        ),
        "gain_pct": 45.0,
        "evidence": (
            "GQA decode attention on Blackwell sm_120a & GB10 sm_121a: batching Q_ROWS=4 "
            "cuts KV DRAM traffic up to 4x and delivers 30-60% decode latency reduction."
        ),
        "tags": ["gqa", "q_rows", "kv_cache", "decode", "occupancy", "attention"],
        "source": "builtin",
    },
    {
        "id": "bw-zero-spill-launch-bounds",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89", "sm_86"],
        "bottlenecks": ["latency_bound", "compute_bound", "memory_bound"],
        "families": ["gqa", "gemv", "gemm", "moe", "norm", "rope", "quant", "general"],
        "title": "Zero-spill __launch_bounds__ aligned to 64K-reg SM cliffs",
        "do": (
            "Match __launch_bounds__(THREADS, MIN_CTAS) to exact register allocation cliffs "
            "(32/40/48/64/80/96/128 regs/thread) while verifying 0 bytes spill loads/stores "
            "and 0 bytes hidden stack frame LMEM via ptxas -v."
        ),
        "avoid": (
            "Forcing aggressive __launch_bounds__ that trigger ld.local/st.local spills, "
            "or dynamically indexing thread-local arrays (which silently allocates stack LMEM)."
        ),
        "gain_pct": 22.0,
        "evidence": (
            "Across sm_86/sm_89/sm_120a/sm_121a kernels: eliminating local-memory spills "
            "and dynamic local array indexing recovers 15-35% wall-time immediately."
        ),
        "tags": ["launch_bounds", "registers", "spills", "lmem", "occupancy", "cliffs"],
        "source": "builtin",
    },
    {
        "id": "gb10-uma-bandwidth-first",
        "archs": ["sm_121a", "sm_121"],
        "bottlenecks": ["memory_bound", "latency_bound"],
        "families": ["gemv", "gqa", "moe", "norm", "rope", "quant", "elementwise", "general"],
        "title": "GB10 273 GB/s UMA bandwidth-first fusion and L2 residency",
        "do": (
            "Treat every off-L2 byte as precious on GB10 (~273 GB/s unified LPDDR5X): "
            "fuse adjacent pointwise/norm/quant stages into single-pass CTAs, pack weights "
            "as FP4/FP8, and mark streaming weight loads evict_first while keeping activations in L2."
        ),
        "avoid": (
            "Materializing intermediate BF16/FP32 tensors between tiny ops or spending "
            "effort on ALU micro-tuning when lts__d_sectors_fill_sysmem already saturates BW."
        ),
        "gain_pct": 38.0,
        "evidence": (
            "DGX Spark / GB10 sm_121a production decode profiling: eliminating intermediate "
            "UMA round-trips yields 20-50% gains whereas pure compute tuning yields <2%."
        ),
        "tags": ["gb10", "uma", "lpddr5x", "bandwidth", "fusion", "l2", "sm_121a"],
        "source": "builtin",
    },
    {
        "id": "bw-fp4-fp8-fused-dequant-gemv",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["memory_bound", "compute_bound"],
        "families": ["gemv", "gemm", "quant", "moe"],
        "title": "Blackwell FP4/FP8 fused in-register dequantization + GEMV/MMA epilogue",
        "do": (
            "Keep weights packed in NVFP4 (E2M1 + UE4M3 block scales) or FP8 (E4M3) all "
            "the way from DRAM into registers, using cvt.rn.f16x2.e2m1x2 or native "
            "mma.sync.aligned.m16n8k64.kind::mxf4nvf4 with fused bias/activation epilogue."
        ),
        "avoid": (
            "Running a standalone dequantize-to-BF16 kernel before GEMV/GEMM, which "
            "multiplies DRAM traffic 2-4x and destroys quantized decode speedup."
        ),
        "gain_pct": 65.0,
        "evidence": (
            "Blackwell sm_120a/sm_121a NVFP4 & FP8 decode benchmarks: fused in-register "
            "dequant+GEMV achieves 40-90% speedup over unpacked BF16 paths."
        ),
        "tags": ["fp4", "nvfp4", "fp8", "dequant", "gemv", "mma", "epilogue", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-splitk-merge-overhead",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89"],
        "bottlenecks": ["sync_bound", "latency_bound"],
        "families": ["gemv", "gqa", "moe", "gemm"],
        "title": "Minimize split-K reduction merge overhead via warp shuffle or single-pass reduce",
        "do": (
            "Keep split_k modest (4-16) so each CTA does meaningful K-work, reduce inside "
            "warps via __shfl_xor_sync first, and fuse small-output reduction merges with "
            "a lightweight deterministic reduce or atomicAdd on the final tile."
        ),
        "avoid": (
            "Over-splitting K into tiny per-CTA slices that launch an expensive second "
            "reduction kernel or contend heavily on global atomics."
        ),
        "gain_pct": 18.0,
        "evidence": (
            "Split-K GEMV and FlashDecoding split-KV tuning on sm_120a/sm_121a: pruning "
            "excess split-K merge launches saves 12-25% on short-context decode."
        ),
        "tags": ["split_k", "reduction", "warp_shuffle", "shfl", "merge", "atomics"],
        "source": "builtin",
    },
    {
        "id": "bw-tma-mbarrier-pipeline",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["memory_bound", "latency_bound", "compute_bound"],
        "families": ["gemm", "gqa", "moe"],
        "title": "Multi-stage TMA + mbarrier ring pipeline on Blackwell",
        "do": (
            "Stage 2-3 SMEM buffers with 1D/2D TMA (cp.async.bulk.tensor) and phase-flipped "
            "mbarrier arrive/wait to overlap global fetches with Tensor Core MMA; verify "
            "barrier count <= 24/SM occupancy budget."
        ),
        "avoid": (
            "Single-buffered synchronous bar.sync loads or allocating >48 KiB static SMEM "
            "without opt-in cudaFuncAttributeMaxDynamicSharedMemorySize."
        ),
        "gain_pct": 26.0,
        "evidence": (
            "Blackwell sm_120a/sm_121a tiled MMA & attention kernels: 2-3 stage TMA rings "
            "hide long-scoreboard DRAM latency for 18-35% throughput uplift."
        ),
        "tags": ["tma", "mbarrier", "pipeline", "cp_async_bulk", "smem", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-warp-shuffle-smem-free-norm",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89", "sm_86"],
        "bottlenecks": ["sync_bound", "memory_bound"],
        "families": ["norm", "rope", "quant"],
        "title": "Warp-shuffle register reduction for RMSNorm and quant scale extraction",
        "do": (
            "Accumulate sum-of-squares or absmax in FP32 registers per thread, reduce "
            "across lanes with __shfl_xor_sync, and use at most one 32-float SMEM scratch "
            "slot + one __syncthreads() per CTA."
        ),
        "avoid": (
            "Multi-stage shared-memory reduction trees with repeated bar.sync barriers "
            "and 32-way bank conflicts inside inner row loops."
        ),
        "gain_pct": 21.0,
        "evidence": (
            "RMSNorm & per-token quant kernels across sm_86..sm_121a: replacing SMEM tree "
            "reductions with warp shuffles reduces barrier stalls and improves speed 15-30%."
        ),
        "tags": ["warp_shuffle", "rmsnorm", "layernorm", "bar_sync", "reduction", "quant"],
        "source": "builtin",
    },
    {
        "id": "bw-fused-rmsnorm-rope-quant",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89", "sm_86"],
        "bottlenecks": ["memory_bound", "latency_bound"],
        "families": ["norm", "rope", "quant", "elementwise"],
        "title": "Single-CTA fusion of residual + RMSNorm + RoPE + FP8/FP4 quant",
        "do": (
            "Fuse consecutive short (<15 us) memory-bound pointwise/reduction ops such as "
            "add_residual -> rmsnorm -> quantize or rmsnorm -> rope -> kv_store in one CTA "
            "so the hidden vector stays in registers and eliminates intermediate DRAM writes."
        ),
        "avoid": (
            "Launching back-to-back <15 us memory-bound kernels separated by 3-8 us launch "
            "gaps, which pays 2-3x DRAM traffic plus repeated dispatch latency."
        ),
        "gain_pct": 48.0,
        "evidence": (
            "Transformer decode traces on Blackwell & Ada: fusing norm+quant or residual+norm "
            "removes 2-3 DRAM passes and 1-2 launch gaps for 35-70% chain speedup."
        ),
        "tags": ["fusion", "rmsnorm", "rope", "quant", "residual", "ugraph", "launch_gap"],
        "source": "builtin",
    },
    {
        "id": "bw-l2-cache-policy-streaming",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89"],
        "bottlenecks": ["memory_bound"],
        "families": ["gemv", "moe", "gqa"],
        "title": "Streaming weight L2::evict_first vs hot activation L2::evict_last",
        "do": (
            "Tag one-shot weight matrix loads with L2::evict_first (createpolicy / "
            "__ldcs-style streaming hint) while pinning small reused activation vectors, "
            "router tables, and block scales with L2::evict_last."
        ),
        "avoid": (
            "Letting multi-gigabyte streaming weight reads evict hot activations and KV "
            "metadata from L2 during decode."
        ),
        "gain_pct": 9.0,
        "evidence": (
            "Ada (large L2) and Blackwell (sm_120a/sm_121a) decode benchmarks: streaming "
            "evict_first hints preserve L2 hit rate on activations for 6-14% speedup."
        ),
        "tags": ["l2", "evict_first", "evict_last", "cache_policy", "streaming", "gemv"],
        "source": "builtin",
    },
    {
        "id": "bw-moe-persistent-grouped-cta",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121", "sm_89"],
        "bottlenecks": ["latency_bound", "sync_bound"],
        "families": ["moe", "gemm"],
        "title": "Persistent grouped-CTA scheduling for sparse MoE experts",
        "do": (
            "Launch one persistent grid sized to SM count * resident CTAs that loops over "
            "non-empty expert tile descriptors in device memory, eliminating per-expert "
            "kernel launches and host-device synchronization."
        ),
        "avoid": (
            "Dispatching one tiny CUDA kernel per active MoE expert on the host loop or "
            "synchronizing token counts back to CPU before launching experts."
        ),
        "gain_pct": 32.0,
        "evidence": (
            "MoE decode and prefill traces on sm_120a/sm_121a: persistent grouped MoE "
            "eliminates launch-gap bubbles for 20-45% end-to-end MoE speedup."
        ),
        "tags": ["moe", "persistent_cta", "grouped_gemm", "launch_overhead", "experts"],
        "source": "builtin",
    },
    {
        "id": "gb10-planar-v8-streaming-bw",
        "archs": ["sm_121a", "sm_121"],
        "bottlenecks": ["memory_bound"],
        "families": ["gemv", "quant", "moe"],
        "title": "Planar 32B-aligned layout + 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.u32 on GB10 UMA",
        "do": (
            "Pack streaming quantized weights (planar MXFP8/MXFP4) into 32-byte-aligned planar arrays "
            "and issue 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.u32 (or .v8.b32) loads directly "
            "into registers on sm_121a GB10 UMA to saturate LPDDR5X peak bandwidth without polluting L1/L2."
        ),
        "avoid": (
            "Staging streaming weight matrices through 128-bit cp.async into SMEM on GB10 UMA, which "
            "caps memory throughput near ~60% of peak LPDDR5X bandwidth and wastes SMEM/barrier cycles."
        ),
        "gain_pct": 65.0,
        "evidence": (
            "Verified on sm_121a GB10 UMA planar MXFP8 streaming kernels: 256-bit L1::no_allocate + "
            "L2::evict_first .v8.u32 achieves ~99% of LPDDR5X peak BW vs ~60% on 128-bit cp.async "
            "(measured via lts__d_sectors_fill_sysmem.sum * 32)."
        ),
        "tags": ["gb10", "sm_121a", "uma", "planar", "mxfp8", "v8", "256bit", "evict_first", "no_allocate", "bandwidth"],
        "source": "builtin",
    },
    {
        "id": "bw-mxfp4-block-scale-grouped-moe",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["compute_bound", "memory_bound"],
        "families": ["moe", "gemm", "quant"],
        "title": "Native Blackwell mma.sync.aligned.kind::mxf8f6f4.block_scale (e2m1 x e4m3) grouped MoE",
        "do": (
            "Keep MXFP4 weights packed as e2m1 nibbles and feed Blackwell native "
            "mma.sync.aligned.kind::mxf8f6f4.block_scale (e2m1 x e4m3 with ue8m0 block scales) "
            "in-place using a 2-instruction nibble unpack directly in registers for grouped MoE GEMMs."
        ),
        "avoid": (
            "Expanding MXFP4 nibbles via shared-memory lookup tables (LUTs) or converting weights "
            "to BF16/FP16 before MMA, which multiplies ALU instructions and register/SMEM pressure."
        ),
        "gain_pct": 80.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a grouped MXFP4 MoE kernels: native block-scaled "
            "e2m1 x e4m3 MMA with 2-instruction nibble unpack and zero LUT/BF16 conversion delivers 1.75-1.88x speedup."
        ),
        "tags": ["mxfp4", "mxf8f6f4", "block_scale", "e2m1", "e4m3", "moe", "grouped_gemm", "nibble_unpack", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-sparse-gqa-mma-splitk-2bar",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["compute_bound", "latency_bound"],
        "families": ["gqa", "general"],
        "title": "128-thread 2-barrier 256-bit mma.m16n8k16 split-K sparse GQA with SM-wave-aligned splits",
        "do": (
            "Use a compact 128-thread CTA with 2 barriers, 256-bit vectorized loads, and Tensor Core "
            "mma.sync.aligned.m16n8k16 for sparse GQA decode, sizing split-K partitions to integer "
            "multiples of the target SM count for full wave occupancy."
        ),
        "avoid": (
            "Running scalar FP32 dot-product attention loops or choosing arbitrary split-K counts "
            "that leave tail waves underfilling SMs and trigger excessive __syncthreads barriers."
        ),
        "gain_pct": 95.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a sparse GQA decode kernels: 128-thread 2-barrier "
            "256-bit mma.m16n8k16 with SM-wave-aligned split-K yields 3.39x-7.55x speedup over scalar paths."
        ),
        "tags": ["sparse_gqa", "gqa", "mma", "m16n8k16", "split_k", "wave_aligned", "256bit", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-tc-fp8-sparse-mqa-indexer",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["compute_bound", "latency_bound"],
        "families": ["gqa", "gemm"],
        "title": "Tensor-Core FP8 Flash sparse MQA + Tensor-Core FP8 indexer scoring",
        "do": (
            "Execute both sparse MQA attention tiles and sparse token-indexer relevance scoring on "
            "FP8 (e4m3) Tensor Cores with Flash online-softmax register accumulation, fusing "
            "block-max/top-k filtering before global writeback."
        ),
        "avoid": (
            "Computing sparse attention indexer scores or MQA QK^T dot products on FP32/FP16 SIMT "
            "cores or materializing full dense score matrices to global memory."
        ),
        "gain_pct": 98.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a sparse attention stacks: Tensor-Core FP8 Flash "
            "sparse MQA plus TC FP8 indexer scoring achieves 2.6x-10.4x speedup over SIMT baselines."
        ),
        "tags": ["fp8", "mqa", "sparse_attention", "indexer", "flash_attention", "tensor_core", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-2row-ilp-smem-recurrence-prefill",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["latency_bound", "compute_bound"],
        "families": ["general", "elementwise"],
        "title": "2-row-ILP SMEM-tiled recurrence prefill hiding serial state dependency",
        "do": (
            "Tile recurrent/state-space prefill chunks into SMEM and interleave 2 independent state "
            "rows per thread (2-row ILP) so FMA pipeline latency and bank-conflict-free SMEM loads "
            "from row B hide the serial state-update dependency chain of row A."
        ),
        "avoid": (
            "Updating a single recurrent state lane per thread in sequence, which exposes full FMA "
            "dependent-instruction latency stalls every timestep and underutilizes SM math pipes."
        ),
        "gain_pct": 70.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a recurrent prefill kernels: 2-row ILP over "
            "SMEM-tiled chunk states hides serial recurrence dependency for a 1.70x speedup."
        ),
        "tags": ["recurrence", "ssm", "ilp", "2row", "smem_tiling", "prefill", "latency_hiding", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-cuda-graph-conditional-if",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["sync_bound", "latency_bound"],
        "families": ["general", "moe", "gqa"],
        "title": "Blackwell CUDA Graph Conditional IF (cudaGraphNodeTypeConditional) zero-host-sync dynamic pruning",
        "do": (
            "Use cudaGraphNodeTypeConditional IF nodes with device-side cudaGraphSetConditional() "
            "inside captured CUDA Graphs to skip inactive experts, pruned layers, or early-exit "
            "draft branches entirely on the GPU with zero host-device synchronization."
        ),
        "avoid": (
            "Breaking CUDA Graph capture with cudaStreamSynchronize + host D2H branch checks or "
            "unconditionally launching zero-work kernels on pruned branches."
        ),
        "gain_pct": 25.0,
        "evidence": (
            "Verified on Blackwell sm_120a/sm_121a dynamic decode graphs: device-controlled "
            "cudaGraphSetConditional IF pruning removes host sync stalls and wasted branch launches."
        ),
        "tags": ["cuda_graph", "conditional_if", "cudaGraphNodeTypeConditional", "cudaGraphSetConditional", "pruning", "zero_host_sync", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "bw-l2-budget-pinning-lowbit-proj",
        "archs": ["sm_120a", "sm_120", "sm_121a", "sm_121"],
        "bottlenecks": ["memory_bound"],
        "families": ["gemv", "quant", "general"],
        "title": "L2-budget-aware <=50% L2 pinning for repeated low-bit projection matrices on 96-128 MiB L2 GPUs",
        "do": (
            "Pin hot repeated low-bit projection/screening matrices (e.g. 2-bit LM screen or small "
            "shared projections) in L2 via access-policy persisting windows ONLY when their total "
            "footprint fits within <=50% of the GPU's 96-128 MiB L2 cache, leaving >=50% headroom "
            "for streaming weights and activations."
        ),
        "avoid": (
            "Over-committing L2 persisting windows above 50% of L2 capacity, which induces thrashing "
            "and slows down untouched neighbor kernels sharing the same decode graph."
        ),
        "gain_pct": 30.0,
        "evidence": (
            "Verified on 96-128 MiB L2 Blackwell sm_120a GPUs: capping persistent L2 pinning at "
            "<=50% of L2 capacity accelerates repeated 2-bit projection/screening steps without "
            "L2 thrashing regressions on adjacent layers."
        ),
        "tags": ["l2_pinning", "l2_budget", "2bit", "lm_screen", "projection", "persisting", "blackwell"],
        "source": "builtin",
    },
    {
        "id": "ampere-ada-cpasync-swizzle",
        "archs": ["sm_86", "sm_89"],
        "bottlenecks": ["memory_bound", "compute_bound"],
        "families": ["gemm", "gqa", "gemv"],
        "title": "16B cp.async.cg + XOR-swizzled SMEM for Ampere/Ada Tensor Cores",
        "do": (
            "Feed mma.sync via 16-byte cp.async.cg.shared.global (bypassing L1) into "
            "XOR-swizzled SMEM tiles so ldmatrix.sync.aligned loads are bank-conflict-free."
        ),
        "avoid": (
            "Staging tiles through registers before st.shared or using unswizzled row-major "
            "SMEM layouts that incur 8-way/16-way shared-memory bank conflicts."
        ),
        "gain_pct": 24.0,
        "evidence": (
            "Ampere sm_86 and Ada sm_89 GEMM/attention kernels: cp.async.cg + XOR swizzle "
            "eliminates MIO throttle and bank conflicts for 15-30% speedup."
        ),
        "tags": ["cp_async", "swizzle", "bank_conflict", "ldmatrix", "sm_86", "sm_89"],
        "source": "builtin",
    },
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _normalize_entry_archs(raw_arch: str | Sequence[str]) -> list[str]:
    if isinstance(raw_arch, str):
        parts = [p.strip() for p in re.split(r"[,;\s]+", raw_arch) if p.strip()]
    else:
        parts = [str(p).strip() for p in raw_arch if str(p).strip()]
    out: list[str] = []
    for p in parts:
        if p.lower() == "all":
            out.append("all")
        else:
            out.append(normalize_arch(p))
    if not out:
        raise ValueError("At least one valid target architecture is required")
    return out


def _normalize_bottleneck(raw: str) -> str:
    val = str(raw or "").strip().lower()
    if val not in VALID_BOTTLENECKS:
        raise ValueError(
            f"Unsupported bottleneck {raw!r}; expected one of {', '.join(VALID_BOTTLENECKS)}"
        )
    return val


def _normalize_family(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    val = str(raw).strip().lower()
    if val not in VALID_FAMILIES:
        raise ValueError(
            f"Unsupported kernel family {raw!r}; expected one of {', '.join(VALID_FAMILIES)}"
        )
    return val


def load_user_experiences(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load user-contributed experience entries from a local JSONL file."""
    path = Path(db_path).expanduser() if db_path is not None else default_experience_db_path()
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSONL in experience DB {path}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            entry = dict(obj)
            entry.setdefault("source", "user")
            entries.append(entry)
    return entries


def load_all_experiences(
    *,
    db_path: Path | str | None = None,
    include_builtin: bool = True,
) -> list[dict[str, Any]]:
    """Return merged list of built-in seed catalog + user-appended experience entries."""
    out: list[dict[str, Any]] = []
    if include_builtin:
        out.extend(dict(e) for e in BUILTIN_EXPERIENCES)
    out.extend(load_user_experiences(db_path))
    return out


def add_experience(
    *,
    arch: str,
    bottleneck: str,
    family: str,
    title: str,
    do_text: str,
    avoid_text: str,
    gain_pct: float,
    evidence: str = "",
    tags: Sequence[str] | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and append a new optimization experience entry to local JSONL."""
    archs = _normalize_entry_archs(arch)
    bn = _normalize_bottleneck(bottleneck)
    fam = _normalize_family(family) or "general"
    clean_title = str(title or "").strip()
    clean_do = str(do_text or "").strip()
    clean_avoid = str(avoid_text or "").strip()
    clean_evidence = str(evidence or "").strip()
    if not clean_title:
        raise ValueError("--title must be non-empty")
    if not clean_do:
        raise ValueError("--do must be non-empty")
    if not clean_avoid:
        raise ValueError("--avoid must be non-empty")
    gain = float(gain_pct)
    if not math.isfinite(gain):
        raise ValueError(f"--gain-pct must be a finite number, got {gain_pct!r}")

    path = Path(db_path).expanduser() if db_path is not None else default_experience_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    slug = re.sub(r"[^a-z0-9]+", "-", clean_title.lower()).strip("-")[:36] or "lesson"
    digest = hashlib.sha256(
        f"{archs}|{bn}|{fam}|{clean_title}|{clean_do}|{clean_avoid}".encode("utf-8")
    ).hexdigest()[:8]
    entry_id = f"usr-{slug}-{digest}"

    clean_tags = sorted(
        {
            *(str(t).strip().lower() for t in (tags or []) if str(t).strip()),
            fam,
            bn,
            *archs,
        }
    )

    entry: dict[str, Any] = {
        "schema": EXPERIENCE_SCHEMA,
        "id": entry_id,
        "archs": archs,
        "bottlenecks": [bn],
        "families": [fam],
        "title": clean_title,
        "do": clean_do,
        "avoid": clean_avoid,
        "gain_pct": round(gain, 2),
        "evidence": clean_evidence,
        "tags": clean_tags,
        "source": "user",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")

    return {
        "schema": EXPERIENCE_SCHEMA,
        "ok": True,
        "db_path": str(path),
        "entry": entry,
    }


def _entry_doc_tokens(entry: dict[str, Any]) -> list[str]:
    fields = [
        str(entry.get("id", "")),
        str(entry.get("title", "")),
        str(entry.get("do", "")),
        str(entry.get("avoid", "")),
        str(entry.get("evidence", "")),
        " ".join(str(x) for x in (entry.get("archs") or [])),
        " ".join(str(x) for x in (entry.get("bottlenecks") or [])),
        " ".join(str(x) for x in (entry.get("families") or [])),
        " ".join(str(x) for x in (entry.get("tags") or [])),
    ]
    return _tokenize(" ".join(fields))


def _bm25_scores(
    docs_tokens: list[list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    n_docs = len(docs_tokens)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs
    avgdl = sum(len(d) for d in docs_tokens) / float(n_docs)
    if avgdl <= 0.0:
        return [0.0] * n_docs

    df: dict[str, int] = {}
    for q in set(query_tokens):
        df[q] = sum(1 for d in docs_tokens if q in d)

    scores: list[float] = []
    for doc in docs_tokens:
        dl = len(doc)
        tf: dict[str, int] = {}
        for tok in doc:
            tf[tok] = tf.get(tok, 0) + 1
        s = 0.0
        for q in query_tokens:
            freq = tf.get(q, 0)
            if freq <= 0:
                continue
            n_q = df.get(q, 0)
            idf = math.log(1.0 + (n_docs - n_q + 0.5) / (n_q + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            s += idf * (freq * (k1 + 1.0)) / denom
        scores.append(s)
    return scores


def query_experiences(
    *,
    arch: str,
    bottleneck: str,
    family: str | None = None,
    query_text: str | None = None,
    top_k: int = 5,
    db_path: Path | str | None = None,
    include_builtin: bool = True,
) -> dict[str, Any]:
    """Rank built-in + local user experience entries by arch/bottleneck/family tags + BM25."""
    norm_arch = normalize_arch(arch)
    req_base = base_arch(norm_arch)
    bn = _normalize_bottleneck(bottleneck)
    fam = _normalize_family(family)
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    entries = load_all_experiences(db_path=db_path, include_builtin=include_builtin)
    docs_tokens = [_entry_doc_tokens(e) for e in entries]

    q_parts = [norm_arch, req_base, bn]
    if fam:
        q_parts.append(fam)
    if query_text:
        q_parts.append(query_text)
    if req_base == "sm_121":
        q_parts.extend(["gb10", "uma", "lpddr5x"])
    elif req_base == "sm_120":
        q_parts.append("blackwell")
    query_tokens = _tokenize(" ".join(q_parts))

    bm25_list = _bm25_scores(docs_tokens, query_tokens)

    scored: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        entry_archs = [str(a).lower() for a in (entry.get("archs") or [])]
        entry_bases = {base_arch(a) for a in entry_archs if a != "all"}
        entry_bns = [str(x).lower() for x in (entry.get("bottlenecks") or [])]
        entry_fams = [str(x).lower() for x in (entry.get("families") or [])]

        # Structured tag match score (strictly deterministic)
        arch_score = 0.0
        arch_match = "none"
        if norm_arch in entry_archs:
            arch_score = 5.0
            arch_match = "exact"
        elif req_base in entry_bases:
            arch_score = 4.0
            arch_match = "base"
        elif "all" in entry_archs:
            arch_score = 2.0
            arch_match = "all"
        else:
            # Penalize entries targeting a different architecture generation
            arch_score = -4.0

        # Boost GB10-specific UMA lessons when targeting sm_121/sm_121a
        if req_base == "sm_121" and entry_bases == {"sm_121"}:
            arch_score += 2.0

        bn_score = 4.5 if bn in entry_bns else 0.0
        fam_score = 0.0
        if fam is not None:
            if fam in entry_fams:
                fam_score = 4.5
                if len(entry_fams) <= 2:
                    fam_score += 1.25  # Prefer specialized family lessons over generic ones
            elif "general" in entry_fams:
                fam_score = 1.0

        bm25_val = bm25_list[idx]
        gain_bonus = min(2.0, max(0.0, float(entry.get("gain_pct", 0.0)) / 50.0))
        total_score = round(arch_score + bn_score + fam_score + bm25_val + gain_bonus, 4)

        rec = dict(entry)
        rec["score"] = total_score
        rec["score_breakdown"] = {
            "arch_score": round(arch_score, 3),
            "arch_match": arch_match,
            "bottleneck_score": round(bn_score, 3),
            "family_score": round(fam_score, 3),
            "bm25_score": round(bm25_val, 3),
            "gain_bonus": round(gain_bonus, 3),
        }
        scored.append(rec)

    scored.sort(
        key=lambda r: (
            -float(r["score"]),
            -float(r.get("gain_pct", 0.0)),
            str(r.get("id", "")),
        )
    )

    top_results = scored[:top_k]
    resolved_db = Path(db_path).expanduser() if db_path is not None else default_experience_db_path()
    return {
        "schema": EXPERIENCE_SCHEMA,
        "ok": True,
        "query": {
            "arch": norm_arch,
            "base_arch": req_base,
            "bottleneck": bn,
            "family": fam,
            "query_text": query_text,
            "top_k": top_k,
        },
        "db_path": str(resolved_db),
        "total_catalog_entries": len(entries),
        "results": top_results,
    }


def format_experience_query_text(report: dict[str, Any]) -> str:
    """Render concise plain-text output for `cuda-xray experience query`."""
    q = report.get("query") or {}
    lines = [
        f"Experience Library ({q.get('arch')} | {q.get('bottleneck')}"
        + (f" | family={q.get('family')}" if q.get("family") else "")
        + f") — top {len(report.get('results') or [])} of {report.get('total_catalog_entries', 0)}:"
    ]
    for idx, item in enumerate(report.get("results") or [], start=1):
        lines.append(
            f"  {idx}. [{item.get('id')}] {item.get('title')} "
            f"(+{item.get('gain_pct', 0):.1f}% typ, score={item.get('score', 0):.2f}, src={item.get('source')})"
        )
        lines.append(f"     DO:    {item.get('do')}")
        lines.append(f"     AVOID: {item.get('avoid')}")
    return "\n".join(lines)
