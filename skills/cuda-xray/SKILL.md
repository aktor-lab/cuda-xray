---
name: cuda-xray
description: >-
  Make local AI, inference engines, distributed RoCEv2/NCCL workloads, and CUDA
  kernels run faster on NVIDIA GPUs (sm_86, sm_89, sm_120/120a, sm_121/121a).
  Use for GPU preflight, RoCEv2/RDMA fabric & comm roofline, multi-rank
  overlap/straggler analysis, fleet orchestration, cross-arch portability
  (sm_120 x86_64 <-> sm_121 aarch64), offline SASS/PTX forensics, Nsight
  profiling, pre-gated <15 KB dossiers, dual-canary diff-testing, cold-L2 ABBA
  picking, and E2E engine verification.
---

# CUDA X-Ray Optimization Runbook

Use [`./scripts/cuda-xray`](./scripts/cuda-xray) for every command (symlink-safe, prefers repo `.venv`).

Supported: **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell (`sm_120`/`120a`, live-verified on RTX PRO 6000 Blackwell & RTX PRO 4500 Blackwell)**, **GB10 (`sm_121`/`121a`)** across **111 primary-source SKUs**. `sm_80`/`sm_90`/`sm_100`/`sm_103`/`sm_75` fail closed.

> **Read references on demand:**
> - [`references/WORKFLOWS.md`](./references/WORKFLOWS.md) -- Engine loops (`llama.cpp`/`vLLM`/`SGLang`/Triton), manual `nsys`/`ncu`, WSL2, capture/replay.
> - [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) -- `fabric-info`, `comm-bench`, `analyze-comm`, `fleet`, RoCEv2/NCCL/`ibverbs` & clock-sync gate.
> - [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) -- `topo-info`, `parallel-plan`, single-host `analyze-comm`, TP/PP/EP & `fleet topo`/`discover`.
> - [`references/PORTABILITY.md`](./references/PORTABILITY.md) -- `sm_120*` <-> `sm_121*` matrix, host ELF ISA, roofline/L2/wave shifts, GB10 UMA & receipts.
> - [`references/LACHESIS.md`](./references/LACHESIS.md) -- CPU-only `verify-sync` (`lachesis-check`) PTX decode & sync-litmus pre-gate (zero Lean).
> - [`references/PLAYBOOK.md`](./references/PLAYBOOK.md) -- Occupancy cliffs, stall menu, 88% SOL pivots, Linux `ERR_NVGPUCTRPERM`, capture caveats.
> - [`references/RUNNER_CONTRACT.md`](./references/RUNNER_CONTRACT.md) -- `runner_spec.json`, `diff_spec.json`, generic runner, wall receipt, telemetry & exit codes.

## Role Split: Optimizing Agent vs. Independent Verification

| Role | Hard Rules |
|---|---|
| **Optimizing Agent** | Preflights, profiles hotspots, reads `< 15 KB` pre-gated `dossier`, tests **one bounded hypothesis/turn** grounded in SASS/PTX, stalls, or verified comm regimes. Obeys **88% SOL veto** and **hard 2-attempt structural cap**. |
| **Independent Verifier** | Audits diff, `analyze`/`arch-check`/`analyze-comm`, `diff-test` receipt, `pick` raw samples/telemetry/CIs, `world-model`, and E2E `llmprobe` before accepting wins. |

---

## Core Single-Node Workflow

### 1. Preflight GPU, Hardware & Toolchain

Never dump raw `chip-info --list` (362 KB) or `--arch` (117 KB) into context; use `--live`, `--brief`, `--chip <sku>`, and `--out <file>` (writes full JSON, prints concise summary).

```bash
./scripts/cuda-xray worker-status --strict-inventory          # Headless strict default (or add --allow-gui-procs / --host-diagnostics on workstations)
./scripts/cuda-xray chip-info --live
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --chip rtx_5090
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray toolchain --arch sm_120a
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray toolchain --compare-parent parent_tc.json --compare-candidate cand_tc.json
```

### 2. Profile Hotspots & Map to Source (`profile`, `analyze-trace`)

```bash
./scripts/cuda-xray profile --chip rtx_5090 --emit-wall-receipt wall_receipt.json \
  --keep-sqlite trace.sqlite --launch-skip 10 --launch-count 20 \
  --out profile.json -- ./my_engine --prompt-len 512 --gen-len 128
./scripts/cuda-xray analyze-trace --profile-json profile.json --src-dir ./src --top-n 5 --out trace_map.json
```

- Manual `nsys`/`ncu`, non-root Linux (`ERR_NVGPUCTRPERM`), WSL2, zero-admin `--fallback-cmd`/`cuda_xray_hook.h`, and `capture --from-nsys-sqlite`/`replay`: see [`references/WORKFLOWS.md`](./references/WORKFLOWS.md).

### 3. Offline Forensics & Sync Pre-Gate (`analyze`, `verify-sync`)

```bash
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray analyze kernel.cu --arch sm_120a --block-threads 256 --out analyze.json
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --from-ptx kernel.ptx --entry my_kernel --out sync.json
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --cu kernel.cu --arch sm_120a --entry my_kernel --extract-templates
```

- Zero GPU calls. `analyze` models 1,024 B SMEM/CTA, CC 12.x barriers, `256b` loads, cache hints, spills (`null` in `unavailable_fields`) & `verify_sync_gate` (`applicable: false` skips pure ALU; `true` recommends `--from-ptx`). `verify-sync --from-ptx` ([`references/LACHESIS.md`](./references/LACHESIS.md)) runs Mode A decode + auto-extracted templates (`cta-barsync`, `cpasync-ring`, `tma-mbarrier-ring`, `splitkv-cross-cta`); never replaces `diff-test`.

### 4. Pre-Gate & Dossier (`dossier`, `world-model`)

```bash
./scripts/cuda-xray dossier --kernel my_kernel --chip rtx_5090 --source path/to/kernel.cu \
  --analysis-json analyze.json --profile-json profile.json --world-model world_model.json \
  --hypothesis "vectorize weight loads to 128-bit ld.global.nc.v4" --hypothesis-class structural \
  --json-out dossier.json --out dossier.md
./scripts/cuda-xray world-model add --file world_model.json --target my_kernel --dossier-json dossier.json \
  --id a1 --kind structural --hypothesis "vectorize loads" --status KEEP --arch sm_120a --delta "+11.2%"
```

- `--chip` auto-derives `--arch` (fails closed on conflict). Use `--ncu-launch-id <id>` for repeated launches.
- **Pre-gate (exit `3`):** Needs NCU SOL headroom (`>= 15%`, `> 15%` with `--strict-sol-headroom`) **OR** same-run whole-app E2E share `>= 2%`. **88% SOL veto** blocks `structural` edits (pivot to `byte_volume`, `fusion`, `algorithmic`, or `comm_opt`/`topology` with verified `--comm-json`). **2-attempt cap** blocks after 2 failed `structural` edits. Degraded/manual modes never authorize.

### 5. Differential Test, Cold-L2 ABBA & E2E Proof (`diff-test`, `pick`, `read-pick`, `llmprobe`)

```bash
./scripts/cuda-xray diff-test --spec diff_spec.json --expected-host-isa x86_64 --expected-chip rtx_5090 --out diff_receipt.json
./scripts/cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json \
  --expected-host-isa x86_64 --expected-chip rtx_5090 --auto-telemetry --rotate-schedule \
  --rounds 3 --warmup 2 --l2-flush-mib 192 --cache ~/.cuda-xray/pick.json --out pick_result.json
./scripts/cuda-xray read-pick --spec-id my_kernel.n1048576 --sm sm_120a --spec diff_spec.json \
  --workload-digest "<digest>" --expected-sha256 "<sha256>" --expected-host-isa x86_64 --expected-chip rtx_5090
./scripts/cuda-xray llmprobe --baseline-cmd "<base_cmd>" --candidate-cmd "<cand_cmd>" --rounds 3 --out llmprobe.json
```

---

## Multi-GPU Topology, Distributed RoCEv2/NCCL, Fleet & Portability (v0.4.0)

### 6. Intra-Node Topology, Parallelism Plan & Comm Analysis (`topo-info`, `parallel-plan`, `fabric-info`, `comm-bench`, `analyze-comm`)

See [`references/multi_gpu_tp_pp.md`](./references/multi_gpu_tp_pp.md) and [`references/DISTRIBUTED.md`](./references/DISTRIBUTED.md) for TP=N/PP/EP diagnostics, unusual multi-GPU configs, and clock-sync receipts.

```bash
./scripts/cuda-xray topo-info --nccl-log nccl_run.log --out topo.json
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray parallel-plan --topo-file topo.json \
  --layers 80 --hidden-size 8192 --kv-heads 8 --params-b 70 --quant-bits 4 --out plan.json
./scripts/cuda-xray fabric-info --chip gb10 --require-roce --policy-mode auto --out fabric.json
./scripts/cuda-xray comm-bench --tool nccl-allreduce --ranks 2 --fabric-json fabric.json \
  --nccl-log nccl_run.log --out comm_bench.json
./scripts/cuda-xray analyze-comm --single-host-sqlite multi_gpu.sqlite --topo-json topo.json --out comm.json
./scripts/cuda-xray analyze-comm --rank-trace rank0=r0.sqlite --rank-trace rank1=r1.sqlite \
  --clock-sync-receipt clock_sync.json --fabric-json fabric.json --comm-bench-json comm_bench.json \
  --out comm_analysis.json
```

- `topo-info` flags ACS P2P blocks, SHM fallback, x1/x4 risers, downgraded links, non-power-of-two GPUs, heterogeneous VRAM/CC, cross-NUMA, MIG/MPS/WSL2/vGPU/UMA. `parallel-plan` (`runtime_verified: false`) models TP/PP/hybrid/EP VRAM, crossover, `CUDA_VISIBLE_DEVICES` ordering & KV-head divisibility.
- `analyze-comm` admits single-host monotonic clocks (`clock_sync_mode: "single_host_monotonic"`) while keeping multi-host clock sync fail-closed (exit `2`). Surfaces small `<= 64 KiB` P2P AllReduce, PP bubbles/skew/handoffs & MoE EP load skew. Pass `--comm-json` + `--fabric-json` into `dossier` with `--hypothesis-class comm_opt|topology`.

### 7. Multi-Host & Multi-GPU Fleet Orchestration (`fleet`)

```bash
./scripts/cuda-xray fleet discover --host worker-0.example.internal --host worker-1.example.internal --out fleet.json
./scripts/cuda-xray fleet validate --fleet fleet.json
./scripts/cuda-xray fleet topo --fleet fleet.json --site site_a --out-dir fleet_topo
./scripts/cuda-xray fleet plan --fleet fleet.json --cluster ws_4gpu --tp 2 --pp 2 --probed-rtt-ms 0.0
./scripts/cuda-xray fleet status --fleet fleet.json --site site_a --out-dir fleet_status
./scripts/cuda-xray fleet comm-bench --fleet fleet.json --cluster spark_roce_pair --tool nccl-allreduce --out-dir fleet_comm
```

- Supports per-node `devices`, `node:gpu_index` intra-node `pcie`/`nvlink` clusters, opt-in workstation `allow_gui_procs`/`max_gui_mib`, safe `-J proxy_jump`/`-i identity_file`, and N-rank placement metadata.
- Cross-site, WAN/TCP/overlay, or high-RTT collectives fail closed **before SSH** (`CROSS_SITE_COLLECTIVE_BLOCKED`, exit `3`). Managed runs enforce ordered `prepare` -> `execute` -> verified PGID `cleanup` (`QUARANTINED`, exit `2`, on unconfirmed cleanup).

### 8. Cross-Arch & Host ISA Portability (`arch-check`)

See [`references/PORTABILITY.md`](./references/PORTABILITY.md) for the `sm_120*` <-> `sm_121*` matrix and GB10 unified-memory checks.

```bash
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray arch-check \
  --input build/kernel.ptx --entry my_kernel \
  --source-chip rtx_5090 --source-host-isa x86_64 \
  --target-chip gb10 --target-arch sm_121a --target-host-isa aarch64 \
  --grid-ctas 192 --dynamic-smem-bytes 49152 --out arch_check.json
```

- Offline only (`runtime_verified: false`); flags `requires_target_reverification: true` across hardware changes. Re-run `diff-test` and `pick` on target hardware before accepting winners.

---

## Exit Codes & Independent Verification Checklist

| Code | Meaning |
|---:|---|
| `0` | Pass / healthy / authorized / valid match |
| `1` | Runtime, argument, usage, or cache-miss error |
| `2` | Diff/sync bug (`verify-sync` refused/race/hang), telemetry, drift, toolchain, fabric/TCP, clock-skew, reservation, quarantine, or cross-arch mismatch |
| `3` | Policy / physics pre-gate block (`dossier` even with `--force`, or `CROSS_SITE_COLLECTIVE_BLOCKED`) |

Verify before accepting any optimization PR or cached winner:
1. **Pre-gate:** `dossier` exit `0` (`authorized: true`), locked `world_model.json` (`failed_structural_attempts < 2`), SOL/E2E or verified `comm_analysis` (`authorized_for_dossier: true`).
2. **Static & portability:** `analyze`/`arch-check` `ok: true`, matching SM + host ISA, zero unexpected spills, valid SMEM/barrier occupancy.
3. **Correctness receipt:** `diff_receipt.json` (`cuda-xray-diff-receipt/3`) `ok` & `eligible_for_pick: true`, valid digests, matching `observed_host_isa`/`observed_chip`, aligned + odd-tail coverage, intact canaries, input readback.
4. **Measurement & fabric:** `worker-status` clear (no reservation block), `pick` `>= 2` ABBA rounds with cold-L2 flush, UUID-matched telemetry, `drift.ok: true`, Holm-Bonferroni significance; distributed runs verified RDMA and bounded clock sync.
5. **E2E honesty:** Require `llmprobe` proof for engine speedup claims; report all `unavailable_fields`/`missing_metrics`.
