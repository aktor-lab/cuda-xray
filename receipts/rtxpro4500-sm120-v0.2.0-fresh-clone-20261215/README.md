# CUDA X-Ray v0.2.0 Fresh-Clone Verification Receipt — NVIDIA RTX PRO 4500 Blackwell (`sm_120`)

- **Repository:** [`aktor-lab/cuda-xray`](https://github.com/aktor-lab/cuda-xray)
- **Receipt Path:** `receipts/rtxpro4500-sm120-v0.2.0-fresh-clone-20261215/README.md`
- **Commit SHA:** `1286b00210377e3ce4a06551972bbf3dcb80d3ea` (`v0.2.0` on `main`)
- **Date:** 2026-12-15
- **Authors:** Lasse ([`Maxrio9`](https://github.com/Maxrio9) / [`@lasse_ai`](https://x.com/lasse_ai)) and Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / [`@niklaslenz_ai`](https://x.com/niklaslenz_ai)) — equal co-authors
- **Credit:** Concept, workflow structure, and verification philosophy adapted from [Metal X-Ray (`jasontitus/metal-xray`)](https://github.com/jasontitus/metal-xray) by Jason Titus (`Copyright (c) 2026 Jason Titus`).

```text
Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>
```

---

## Hardware & Toolchain Environment

| Field | Value |
|---|---|
| GPU | NVIDIA RTX PRO 4500 Blackwell (32,623 MiB VRAM, Compute Capability `12.0`, `sm_120` / `sm_120a`) |
| Driver | `620.85.02` |
| CUDA Toolkit | `13.4` (`V13.4.92`, `nvcc`, `ptxas`) |
| Host C++ Compiler | GNU `g++` `16.2.1` |
| Profilers Installed | `nsys` present; `ncu`, `cuobjdump`, `nvdisasm` not installed on this workstation |
| Workstation State | Active desktop session (unlocked boost clocks; desktop GUI processes present on GPU 0) |

### Live `nvidia-smi` Telemetry Snapshots

| Phase | SM Clock | Memory Clock | Power Draw | GPU Temp | P-State |
|---|---:|---:|---:|---:|---|
| Pre-run (idle desktop) | 1935 MHz | 7001 MHz | 55.89 W | 40.24 C | P3 |
| Pre-profile | 1395 MHz | 7001 MHz | 49.21 W | 40.56 C | P3 |
| Post-pick (under load) | 2565 MHz | 14001 MHz | 62.85 W | 42.13 C | P0 |

---

## Verification Summary (Pass / Fail Table)

| Step | Command | Exit Code | Status | Key Observations |
|---|---|---:|---|---|
| 1. Offline CPU test suite | `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -m unittest discover -s tests -v` | `1` | Partial (183/197 pass, 9 skip, 5 fail) | All 5 failures require `cuobjdump` in `PATH` (`cuobjdump` is not installed on this workstation). |
| 2. GPU guard check | `./skills/cuda-xray/scripts/cuda-xray worker-status` | `2` | Expected fail-closed | Correctly detected active desktop GPU processes (`busy: true`, `safe_to_benchmark: false`). |
| 3. Live GPU catalog match | `./skills/cuda-xray/scripts/cuda-xray chip-info --live` | `0` | Pass | Matched `NVIDIA RTX PRO 4500 Blackwell` (`sm_120`, CC `12.0`, 32,623 MiB, `analysis_supported: true`); conservatively flagged `ambiguous` between `rtx_pro_4500_blackwell_workstation` and `rtx_pro_4500_blackwell_server` without guessing. |
| 4. Toolchain check | `CUDA_VISIBLE_DEVICES="" ./skills/cuda-xray/scripts/cuda-xray toolchain --arch sm_120a` | `0` | Pass | Detected CUDA `13.4.92`, `nvcc`, `ptxas`, `nsys`, GNU `g++ 16.2.1`; reported `cuobjdump`, `nvdisasm`, `ncu` as `null`. |
| 5. Offline compiler forensics | `CUDA_VISIBLE_DEVICES="" ./skills/cuda-xray/scripts/cuda-xray analyze src/cuda_xray/native/cuda_xray_runner.cu --arch sm_120a --block-threads 256 --out analyze_out.json` | `0` | Pass | `ok: true`, `kernel_count: 3`, registers `18 / 12 / 12`, `0 B` SMEM, `100.0%` theoretical occupancy (`6` active blocks/SM). |
| 6. Live `profile` | `./skills/cuda-xray/scripts/cuda-xray profile --emit-wall-receipt wall_receipt.json --keep-sqlite trace.sqlite --out profile_out.json -- ./cuda_xray_runner --mode bench --variant base --n 16777216 --iters 20` | `0` | Pass (nsys + wall receipt) | `ok: true`, `top_kernel_count: 2`, `whole_application_e2e_established: true`, `gpu_trace_span_established: true`. `ncu` hardware counter metrics (`sol_*`, `top_stalls`, `achieved_occupancy_pct`, `l1_hit_pct`, `l2_hit_pct`, `dram_bytes`) reported in `missing_metrics` because `ncu` is not installed. |
| 7. Source-mapped `analyze-trace` | `CUDA_VISIBLE_DEVICES="" ./skills/cuda-xray/scripts/cuda-xray analyze-trace --nsys-sqlite trace.sqlite --source-root src --out trace_out.json` | `0` | Pass | `ok: true`, `hotspot_count: 2`, `matched_hotspot_count: 2` (`example_axpy_base` 26.3289% GPU span share; `cuda_xray_l2_flush_kernel` 18.2026% GPU span share). |
| 8. Fail-closed `dossier` | `CUDA_VISIBLE_DEVICES="" ./skills/cuda-xray/scripts/cuda-xray dossier --kernel example_axpy_base --arch sm_120a --analysis-json analyze_out.json --profile-json profile_out.json --world-model world_model.json --hypothesis "vectorize loads to 128-bit float4" --hypothesis-class structural --json-out dossier.json --out dossier.md` | `3` | Expected fail-closed | Blocked by `BLOCK_INSUFFICIENT_ROI`: `sol_headroom` unmeasured (no `ncu`) and verified app E2E share `0.2239% < 2.0%` (app wall `3139.149 ms`, GPU span `26.697 ms`). Static PTX coalescing heuristic still emitted `float4` vectorization hint. |
| 9. Live `diff-test` | `./skills/cuda-xray/scripts/cuda-xray diff-test --spec diff_spec.json --out diff_receipt.json` | `0` | Pass | `ok: true`, `eligible_for_pick: true`, `bug_category: NONE` for `example_axpy_base` vs `example_axpy_vec4` (`N=16777216`, `f32`, `bit_exact`, `canary_bytes=256`). |
| 10a. Live `pick` (strict defaults) | `./skills/cuda-xray/scripts/cuda-xray pick --spec diff_spec.json --diff-receipt diff_receipt.json --auto-telemetry --rotate-schedule --require-raw-telemetry --rounds 3 --warmup 2 --l2-flush-mib 192 --cache ./pick_cache.json --out pick_result.json` | `2` | Expected fail-closed | `REJECTED_DRIFT`: SM clock drift `5.9172%` (`2467-2617 MHz`) exceeded default `2.0%` ceiling on unlocked desktop GPU (`--warmup 5` also tripped `5.5925%` SM clock drift and `11.4871%` power drift `57.8-64.9 W`). |
| 10b. Live `pick` (desktop drift tolerance) | Same as 10a with `--warmup 5 --max-clock-drift-pct 10.0 --max-power-drift-pct 20.0` | `0` | Pass (`NO_WINNER`) | `ok: true`, `cold_l2_verified: true`, `base` median `276.368 us` vs `vec4` median `276.152 us` (`+0.078%`, 95% CI `[-2.428%, +2.505%]`, `t=0.0134`). Correctly returned `NO_WINNER` (`cache_written: false`) rather than promoting noise. |
| 11. Cache lookup `read-pick` | `CUDA_VISIBLE_DEVICES="" ./skills/cuda-xray/scripts/cuda-xray read-pick --spec-id example_axpy.n16777216 --sm sm_120a --spec diff_spec.json --workload-digest <digest> --expected-sha256 <sha256> --cache ./pick_cache.json` | `1` | Expected cache miss | Returned `{"found": false, "entry": null}` since `pick` wrote no winner to cache. |

---

## Measured Runner & Kernel Pair Scope

- **Runner:** Bundled `src/cuda_xray/native/cuda_xray_runner.cu` compiled with `nvcc -std=c++17 -O3 -arch=sm_120a`.
- **Kernel Pair:** `example_axpy_base` (scalar `float` loads/stores) vs `example_axpy_vec4` (vectorized `float4` loads/stores) at `N = 16,777,216` (`f32`, 192 MiB total working set) with 192 MiB cold-L2 scrub and warm palindromic ABBA scheduling.
- **No engine-wide speedup is claimed** from this bundled microbenchmark pair; on this workstation GPU, both variants are DRAM-bandwidth-saturated at ~276 us (`+0.078%`, statistically indistinguishable), and `cuda-xray pick` correctly refused to declare a false-positive winner.

---

## Honest Disclosures

1. **Nsight Compute (`ncu`) / `ERR_NVGPUCTRPERM`:** `ncu` was not installed on this workstation, so hardware performance counters (`sol_bw_pct`, `sol_memory_pct`, `sol_compute_pct`, warp stalls, achieved occupancy, L1/L2 hit rates, DRAM bytes) were not collected. `cuda-xray profile` cleanly captured the Nsight Systems SQLite trace and verified same-run `cuda-xray-app-wall-receipt/1` wall receipt, and `cuda-xray dossier` failed closed (`Exit 3`, `BLOCK_INSUFFICIENT_ROI`) as designed when SOL headroom is unmeasured and app E2E share is below 2%.
2. **`cuobjdump` Absence:** 5 of 197 offline unit tests failed specifically because `cuobjdump` was not installed in `PATH` on this workstation (183 passed, 9 skipped).
3. **Desktop Clock/Power Drift:** Because the GPU was running an unlocked desktop session, default strict `pick` drift gates (`<= 2%` SM clock drift, `<= 10%` power drift) properly rejected the run with `REJECTED_DRIFT` (Exit 2) until explicit desktop drift tolerances (`--max-clock-drift-pct 10.0 --max-power-drift-pct 20.0`) were supplied.
