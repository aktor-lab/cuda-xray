---
name: cuda-xray
description: >-
  Engine-independent CUDA kernel optimization and verification runbook for NVIDIA GPUs
  (sm_86, sm_89, sm_120/120a, sm_121/121a). Use for offline compiler/SASS/PTX forensics,
  Nsight Compute/Systems profiling with explicit ERR_NVGPUCTRPERM fallback, pre-gated <15 KB
  kernel dossiers for Gemini 4 Neon High optimization, dual-canary differential testing,
  warm palindromic ABBA variant picking with cold-L2 flushes, and independent Codex
  gpt-6.3-astra xhigh verification audits.
---

# CUDA X-Ray Optimization & Audit Runbook

Use [`./scripts/cuda-xray`](./scripts/cuda-xray) (resolves symlinks physically via `readlink -f`, working on a clean `PATH`) as the engine-independent forensics, profiling, verification, and variant-selection gate across **Ampere (`sm_86`)**, **Ada (`sm_89`)**, **Blackwell consumer/workstation (`sm_120`/`sm_120a`)**, and **Blackwell GB10 unified memory (`sm_121`/`sm_121a`)**.

Concept and MIT license adapted from and crediting [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus.

---

## Role Split: Optimization vs. Independent Audit

| Role | Model / Effort | Scope & Hard Rules |
|---|---|---|
| **Kernel Optimizer** | **Gemini 4 Neon High** | Consumes `< 15 KB` (`<= 14,999` B) `cuda-xray dossier` only. Tests **one bounded structural hypothesis per turn** grounded in SASS/PTX cliffs and `STALL_TO_TRANSFORM_MENU`. Respects the persistent **hard 2-attempt cap** and **88% SOL structural saturation veto**. |
| **Independent Auditor** | **Codex gpt-6.3-astra xhigh** | Independently audits the optimizer's diff, static `analyze` report, `diff-test` canonical manifest & receipt, `pick` ABBA raw samples/telemetry/CIs, and `world-model` log. Verifies no bypassed pre-gate, no stale receipt, no missing odd-tail coverage, no warm-L2 bias, no missing telemetry or clock/thermal/across-round drift, and matching A/B toolchains. |

---

## Step-by-Step Workflow (Engine-Independent)

### 1. Ground Target Hardware & Toolchain (Offline Safe)

```bash
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --list
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --arch sm_120a
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --chip rtx_pro_5000_blackwell_72gb
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --chip rtx_pro_6000_blackwell_workstation
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray chip-info --chip gb10
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray toolchain --arch sm_120a
```

- Use `--arch` for `cuda_occupancy.h`-aligned architecture limits (`sm_86`, `sm_89`, `sm_120`, `sm_120a`, `sm_121`, `sm_121a`) and `--chip` with exact explicit curated SKU keys (**111 supported SKUs** across Ampere `sm_86`, Ada `sm_89`, and Blackwell `sm_120`/`sm_121`, strictly NVIDIA-primary only — never equating vGPU framebuffers or non-NVIDIA cloud specs to curated hardware facts). Ambiguous multi-variant names (e.g., `rtx_pro_5000_blackwell`, `rtx_pro_6000_blackwell`, `rtx_5060_ti`, `rtx_4070`, `rtx_3080`, `rtx_3080_laptop_gpu`, `rtx_3060_ti`) and bare `sm_XX` strings are rejected by `--chip`.
- **Supported-only scope & fail-closed rejection (`v0.1.0`):** `v0.1.0` ships **zero** reference-only datacenter stubs. Unsupported architectures (`sm_80`, `sm_90`, `sm_100`, `sm_103`) and unsupported datacenter cards (`a100`, `a30`, `h100`, `h200`, `b200`, `gb200`, `b300`, `gb300`, etc.) fail closed across `chip-info`, `toolchain`, `analyze`, `profile`, `dossier`, and `pick` so unsupported SM defaults are never projected.
- **Verification scope (`v0.1.0`):** Offline compiler/SASS/PTX/occupancy forensics and tests are verified across `sm_86`, `sm_89`, `sm_120`/`sm_120a`, and `sm_121`/`sm_121a` (including workstation/PCIe SKUs sharing those exact SM ISAs). Live end-to-end GPU timing, NVML telemetry, dual-canary differential verification, and drift-gate validation so far are verified on **`sm_120` (RTX PRO 6000 Blackwell)**; `sm_86`, `sm_89`, and `sm_121` have offline compiler/SASS verification only so far.
- **No guesses & conservative live resolution:** Unpublished datasheet fields remain `null` in `unknown_fields` (per-GPU vs. board totals are separated on multi-GPU boards such as `a16`). Curated specs (`curated_reference`) and `--live` NVML/CUDA queries (`live_query`) are strictly separated; live matching validates GPU ordinal, name, single-minor-digit compute capability (`X.Y`), requested CSV schema width (`5..9` columns, rejecting shifted/excess columns and non-decimal numeric literals), and all supplied native CUDA/NVML property types and domains across `nvidia-smi` and CUDA helpers (distinguishing documented unavailable markers from corrupted values, retaining malformed rows in `invalid_devices` for diagnostics, and propagating conflicts to `analysis_supported: false` and `target_consistency.consistent: false`), reconciles all redundant fields before matching, uses VRAM (allowing realistic ECC/OS reservations), bus width, memory type (required for 4070 / 3060 Ti even with one survivor), SM count, and L2 where available, never forces ambiguous, conflicting, laptop, OEM, suffix, or unlisted devices onto a nearest profile, and preserves raw live properties without inventing values.
- Compare A/B build toolchains (`cuda-xray toolchain --compare-parent parent_tc.json --compare-candidate cand_tc.json`); `pick` requires known, matching, target-compatible toolchains on every variant (empty, missing, or cross-SM toolchains are refused).

### 2. Rank Real Hotspots & Capture Shapes (`profile`, `capture`, `replay`)

```bash
# Offline ingestion of Nsight Compute (labels, metric names, or raw page) + Nsight Systems SQLite (with same-run whole-app wall ms)
./scripts/cuda-xray profile --ncu-csv ncu.csv --nsys-sqlite trace.sqlite --app-wall-ms 420.5 --chip rtx_5090 --ideal-bytes 67108864 --out profile.json

# Capture from Nsight Systems cuda_gpu_trace CSV (recommended for CUDA 13.1+; LD_PRELOAD does not support CUDA 13.1+ shared <<<...>>> __cudaLaunchKernel)
./scripts/cuda-xray capture --from-nsys trace.csv --out capture.json
./scripts/cuda-xray replay capture.json -- ./my_replay_harness --kernel {kernel} --grid {grid} --block {block}
```

- `timeline.top_kernels` uses a **per-device interval sweep** for exclusive share on single-device traces (`gpu_trace_span_established: true`; GPU-only trace span `gpu_span_share_pct` is **diagnostic only** and NEVER authorizes dossier gating). Pass `--nsys-sqlite <file.sqlite> --app-wall-ms <ms>` (with whole-process wall time including startup/host work from the **same run**) to join `CUPTI_ACTIVITY_KIND_KERNEL` + `StringIds` (`mangledName` ↔ `demangledName`, per-geometry breakdown) and establish verified `whole_application_e2e_established: true` (`app_e2e_share_pct`). Summary CSVs and multi-device summed spans set `gpu_trace_span_established: false` and cannot authorize dossier gating; graph usage is reported as `null` (`available: false`) unless graph columns exist in the trace.
- **CUDA 13.1+ `LD_PRELOAD` limitation:** `nvcc --cudart=shared` `<<<...>>>` emits symbol-versioned `__cudaLaunchKernel@libcudart.so.13` taking opaque `cudaKernel_t` and is **unsupported** by `LD_PRELOAD` interposition (as are static `cudart_static` binaries). Use `nsys` (`capture --from-nsys` / `profile --nsys-sqlite`) or compile-time `native/cuda_xray_hook.h`.
- Capture ingestion (`--from-jsonl` / `--from-nsys`) requires explicit 3-axis `grid`/`block` and dynamic SMEM bytes with zero defaults or truncation, reconciles EVERY recognized Nsight Systems CSV dimension (`GrdX..BlkZ`) and SMEM (`DymSMem`/`DynSMem`/`StcSMem`) column after unit conversion (rejecting duplicate or cross-column conflicts), and reconciles `block` vs `threads` and all dynamic SMEM aliases consistently across capture, manifest validation, and replay.
- On `ERR_NVGPUCTRPERM` (or any non-zero `ncu` exit), partial CSV counters are discarded and `profile` falls back **only** to an explicit validated `--fallback-cmd` returning JSON `{"ok": true, "duration_us": <positive>}`, listing every unmeasured counter per kernel in `missing_metrics`. Split DRAM read/write counters require both read and write to synthesize `dram_bytes` (note: specific DRAM metric availability varies across board Nsight catalogs). **Never treat missing metrics as zero.**

### 3. Run Offline Compiler / SASS / PTX Forensics (`analyze`)

```bash
./scripts/cuda-xray analyze path/to/kernel.cu --arch sm_120a --block-threads 256 --out analyze.json
```

- Works on `.cu`, `.ptx`, and `.cubin` with zero GPU calls and without assuming `nvdisasm` is installed.
- Checks cubin ELF target agreement (`cuobjdump --dump-elf`), normalizes `sm_120*`/`sm_121*` 1 KiB reserved SMEM once, models `cuda_occupancy.h` 1,024 B runtime SMEM reservation + CC 12.x barrier caps (`24 / barriers_used`), and reports unavailable counts explicitly as `null` in `unavailable_fields`.
- **ISA notes:** FP8 `mma.sync` k32 and basic 1D TMA (`cp.async.bulk.tensor`) assemble on base `sm_120`/`sm_121`; block-scaled NVFP4 (`kind::mxf4nvf4`) requires `sm_120a`/`sm_121a`. Neither `sm_120` nor `sm_121` supports Hopper `wgmma` or datacenter `sm_100` `tcgen05`/TMEM.

### 4. Enforce the Pre-Gate & Assemble the Neon High Dossier (`dossier`)

```bash
./scripts/cuda-xray dossier \
  --kernel my_kernel \
  --arch sm_120a \
  --chip rtx_5090 \
  --source path/to/kernel.cu \
  --analysis-json analyze.json \
  --profile-json profile.json \
  --world-model world_model.json \
  --hypothesis "double-buffer weight tile into shared memory" \
  --json-out dossier.json \
  --out dossier.md
```

- **Pre-Gate Rules (unrounded comparisons, fail closed with exit code 3; downstream enforcement before code edits is procedural in the caller harness):**
  - `--world-model` is **required** (transactionally lock-protected with `fcntl.flock` under a single stable lock so concurrent initialization and appends never lose writes, strictly validated on schema/enums/canonical_target/`proven_alias_map`, and never silently reset).
  - Missing, failed, unnamed, or non-exclusive/multi-device profile evidence blocks (`BLOCK_MISSING_EVIDENCE`).
  - Kernel matching resolves **one unified lossless full C++ identity** across analysis, Nsight Compute, Nsight Systems, replay, and persistent attempt history (`world_model.json`), preserving anonymous/spaced/named namespaces, NVCC anonymous translation-unit tags (`_GLOBAL__N__<tu_tag>`), templates, complete overload parameter signatures, exact case, SQLite/ELF-verified `mangledName` ↔ `demangledName` bindings (`verified_symbol_map`), reconciling unique complete global/namespace/template heads and transitive explicit alias chains in both directions, persisting ONLY explicitly proven aliases in `proven_alias_map` (keeping local shorthand queries local so exact overloads and distinct anonymous TUs remain independent), counting failed structural attempts symmetrically across verified spellings, and reconciling all equivalent source rows before selecting metrics (failing closed on duplicate/conflicting rows, alias cycles, ambiguity, uncertain parameterless adds, or cross-source conflicts).
  - Requires measured Nsight Compute SOL headroom (`>= 15%` general threshold; pass `--strict-sol-headroom` for strict `> 15%` campaign policy) **OR** verified same-run whole-application E2E share `>= 2%` (`e2e_share_pct`, recomputed directly from `exclusive_us / app_wall_us`, never falling back to GPU span; pass `--require-same-run-e2e` to require bound external `app_wall_receipt` provenance joined per-launch to child PID, order-independent unambiguous GPU UUID mapping, and per-launch per-geometry containment within `+/- 0.1 ms` launch / `+/- 1.0 ms` activity local-host clock tolerance with zero disjoint tolerance while rejecting bare denominators, manual `--e2e-share-pct`, dual-stream contradictory/competing-error/child-failure NCU output, and unmatched NCU rows; pass repeatable `--required-geometry grid=...,block=...,smem=...,calls=...,role=target|companion` or `--target-grid/--target-block/--target-smem/--target-calls` to verify all expected launch shapes while keeping target attribution separate). GPU-only trace span share (`gpu_span_share_pct`) is **diagnostic only** and NEVER authorizes optimization (`BLOCK_MISSING_EVIDENCE` when neither measured SOL nor verified application E2E is present). Legacy pre-TU anonymous-namespace ledgers migrate safely via original mangled `requested_target` symbols or fail closed (`BLOCK_AMBIGUOUS_KERNEL`) when uncertain.
  - **88% SOL saturation veto:** `max_sol = max(sol_bw_pct, sol_memory_pct, sol_compute_pct) >= 88%` (covering DRAM, memory subsystem, and SM compute SOL) blocks `structural` tweaks (`BLOCK_SOL_SATURATED`); switch to `byte_volume`, `fusion`, or `algorithmic`.
  - **Persistent hard 2-attempt cap:** `failed_structural_attempts >= 2` blocks (`BLOCK_HARD_STOP_ATTEMPTS`). `--force` prints diagnostics only and still exits `3`. Variable dossier fields are budgeted separately so all 5 required sections survive within `< 15 KB`.
- Record every completed attempt bound to its current resolved target using `--dossier-json`, `--profile-json`, `--analysis-json`, or the exact full overload signature (plain bare/parameterless targets are rejected with actionable instructions whenever overload-qualified targets exist in `world_model.json`; never use unquoted `KEEP|REJECT`):
  ```bash
  ./scripts/cuda-xray world-model add --file world_model.json --target my_kernel --dossier-json dossier.json --id a1 \
    --kind structural --hypothesis "double-buffer tile" --status KEEP --delta "+9.1%" --why "reduced long_scoreboard"
  # Or on failure (binding via --profile-json or exact full overload signature):
  ./scripts/cuda-xray world-model add --file world_model.json --target my_kernel --profile-json profile.json --id a2 \
    --kind structural --hypothesis "unroll 8x" --status REJECT --delta "-1.4%" --why "register cliff 40->48"
  ```

### 5. Mandatory Differential Verification Before Benchmarking (`diff-test`)

```bash
./scripts/cuda-xray diff-test --spec spec.json --out diff_receipt.json
```

- Tests the exact deployment `base_shape`, a warp-aligned case (`% 32 == 0`), and every missing mod-4 residue `{1, 2, 3}` (`% 32 != 0`) per relevant dimension (metadata keys like `batch=1` never suppress spatial tails).
- Wraps outputs in leading + trailing guard canaries (`0xDEADBEEF` / `0xCAFEBABE`) and interior poison (with fully validated dual-poison disambiguation for integer `u8` `0xA5`, checking inputs, canaries, and output determinism on every rerun). Selection (`eligible_for_pick`) strictly requires bitwise equality and zero non-finites.
- Requires affirmative JSON verification metadata (`ok`, `mode`, `variant`, `sm_arch`, `device`, exact integer `device_index`, `device_uuid`, `dtype`, exact integer element count, `inputs_immutable: true`) from subprocess diff runners, enforces identical `(device, device_index, device_uuid)` across all arms/cases, and verifies EVERY read-only input post-image is present and unchanged (`cuda_xray_runner.cu` requires explicit `--n` in both `diff` and `bench` modes, emits `device_index` and `device_uuid`, copies `d_a` and `d_b` back from device, and uses checked 64-bit launch math).
- Emits an unkeyed SHA-256 canonical manifest and full-receipt integrity checksum (`manifest_sha256`, `receipt_sha256`) covering rehashed on-disk binaries, POSIX `PATH`-resolved `argv[0]` executables, literal and shape-expanded invoked runner scripts (rejecting dynamic/unresolved executable paths), ordered roles, functions, argv, exact deployment workload (`base_shape`, `dtype`, `base_output_elements`), policy, device, and toolchain. (Stale-edit detection only; wrap externally with HMAC if defending against hostile local actors.)

### 6. Warm Palindromic ABBA Selection (`pick`, `read-pick`)

```bash
./scripts/cuda-xray pick \
  --spec spec.json \
  --diff-receipt diff_receipt.json \
  --rounds 3 --warmup 2 \
  --l2-flush-mib 192 \
  --cache ~/.cuda-xray/pick.json \
  --out pick_result.json
```

- Verifies current-version `diff_receipt.json` (`cuda-xray-diff-receipt/3`, rejecting older incomplete receipts, malformed/missing CUDA UUID or ordinal, any conflicting or invalid device identity synonyms such as `device_index`/`index` or `device_uuid`/`uuid` across spec/receipt/cache, any redundant top-level receipt copy/digest mismatch, and any missing/inconsistent per-variant or per-case shapes, roles, manifest-derived input hashes, cross-arm baseline output consistency, canaries, finite zero error maxima, parity, or derived eligibility against `canonical_manifest` **before warmup** with zero runner calls) AND re-verifies **before cache write** using the exact POSIX `PATH`-resolved `argv[0]` executable (zero warmup/benchmark calls and zero cache writes on any mismatch).
- Requires full normalized runner identity (`mode="bench"`, `variant`, `sm_arch`, identical `(device, exact integer device_index, strict CUDA GPU/MIG device_uuid)` across diff, bench, and telemetry, `dtype`, explicit exact integer `output_elements == base_output_elements`, exact integer case-insensitive `base_shape` dims, mandatory `slot`, mandatory per-slot `run_nonce`, strictly positive non-overlapping `[measurement_start_s, measurement_end_s]` wholly contained within the controller invocation window with `+/- 5 ms` clock-precision tolerance, exact integer `warmup`, mandatory exact integer `iters == len(raw_samples_us)`, and positive finite `raw_samples_us`). All drift and statistical inference are recomputed **solely from `raw_samples_us`**; conflicting reported `median_us` is refused with zero winner and zero cache write.
- Tied, near-tied, or inconclusive runs return explicit `NO_WINNER` (`winner_label: null`, `cache_written: false`) and NEVER create or overwrite `pick.json` (preserving any prior cached winner byte-for-byte).
- Requires consistent exact-integer measured `l2_cache_bytes` (`l2_flushed_bytes > max(128 MiB, measured L2)`) and fresh finite hardware telemetry (`clock_sm_mhz`, `power_w`, `temp_c`) matched by strict CUDA `telemetry_device_uuid == device_uuid` (accounting for `CUDA_VISIBLE_DEVICES` mapping) with EVERY acquisition interval `[t_req, t_ack]` in `telemetry_sample_intervals_s` and every validated reading in `telemetry_samples` wholly inside BOTH `[measurement_start_s, measurement_end_s]` AND the controller invocation window on every timed slot, deriving summaries and drift directly from validated raw readings (pass `--require-raw-telemetry` to enforce non-empty `telemetry_samples` and `binary_sha256` on every slot, and bind exact deployment tensor hashes across `diff-test`, `pick`, and loops), rejecting clock, power, thermal, within-round, or across-round baseline drift using unrounded comparisons (`REFUSED_MISSING_TELEMETRY` / `REJECTED_DRIFT`). Retains raw per-reading telemetry (`telemetry_samples`), raw intervals/timestamps, controller invocation windows (`controller_start_s`/`controller_end_s`), `warmup_requested`/`warmup_executed`/`prewarm_iters_executed`, and emits immutable provenance digests (`manifest_sha256`, `workload_digest`, `shapes_digest`, `diff_receipt_sha256`, `variant_hashes`, and pre/post cache SHA-256 hashes + `cache_preserved_byte_for_byte`) on **all** returns including `REJECTED_DRIFT`, `NO_WINNER`, `REFUSED_*`, and `WARMUP_FAILED`.
- Uses fixed-horizon log-space paired Student-t 95% CIs (exact regularized-beta p-values) with Holm-Bonferroni multiplicity correction across multiple candidates (empirical coverage under dependent live GPU timings remains subject to Phase 2 hardware validation).
- Engine-side verified lookup requires `--manifest-sha256` (or `--spec`; when `--spec` is supplied, its manifest is always recomputed and any conflict with `--manifest-sha256` is rejected), `--workload-digest`, and `--expected-sha256`, and validates cache `entry_sha256`, `spec_id`, `sm_arch`, embedded `device`/`toolchain`, and `winner_label` membership:
  ```bash
  ./scripts/cuda-xray read-pick --spec-id my_kernel.n1048576 --sm sm_120a \
    --spec spec.json --workload-digest "<workload_digest>" --expected-sha256 "<winner_binary_sha256>" \
    --cache ~/.cuda-xray/pick.json
  ```

---

## Independent Audit Checklist (Codex gpt-6.3-astra xhigh)

Before accepting any optimization PR or cached winner, independently verify:

1. **Pre-gate integrity:** `dossier` exited `0` with `authorized == true`, locked `world_model.json` reflects all attempts symmetrically across verified spellings (`failed_structural_attempts < 2`), and matched target metrics cleared measured SOL headroom (`>= 15%` general / strict `> 15%` with `--strict-sol-headroom`) OR verified same-run whole-application E2E share `>= 2%` (GPU-only trace span diagnostic only, and `< 88%` SOL for structural edits).
2. **Static soundness:** `analyze` shows `ok == true`, matching ELF SM target, zero unexpected register spills, valid `cuda_occupancy.h`-aligned launch resources (including 1 KiB reserved SMEM and CC 12.x barrier caps), and legal ISA for the target SM.
3. **Correctness receipt:** `diff_receipt.json` has `ok == true`, `eligible_for_pick == true`, valid `receipt_sha256` & `manifest_sha256`, deployment + aligned + odd/vector-residue tail coverage, intact dual canaries, zero unwritten poison, zero NaN/Inf, verified read-only input readback, and rehashed on-disk binaries/runners.
4. **Measurement validity:** `pick` ran `>= 2` warm palindromic ABBA rounds with verified `l2_flushed_bytes > max(128 MiB, observed L2)`, complete hardware telemetry (`telemetry_complete == true`), `drift.ok == true` (both within-round and across-round), matching A/B toolchains, and multiplicity-adjusted log-space paired Student-t significance.
5. **Scope & honesty:** State exact SM targets measured on hardware vs. CPU-only, report explicit `missing_metrics` when `ERR_NVGPUCTRPERM` occurred, and never claim isolated kernel timings as end-to-end engine gains without E2E verification.
