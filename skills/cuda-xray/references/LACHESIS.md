# CPU-Only Formal Sync Pre-Gate (`verify-sync` / Lachesis + `evtchk`)

`cuda-xray verify-sync` (alias `lachesis-check`) integrates the Lean 4 PTX formal model
([Lachesis](https://github.com/builtin-pb/Lachesis)) and its `evtchk` checker as an
optional, **100% CPU-only** pre-GPU gate (`CUDA_VISIBLE_DEVICES=""`).

No hand-written Lean proofs or raw `.litmus` authoring are required.

---

## What It Verifies vs. What It Does NOT Replace

| Verifies (Offline on CPU, Zero GPU) | Does NOT Replace |
|---|---|
| Single-entry PTX decode soundness on `sm_86`, `sm_89`, `sm_120a`, `sm_121a` | `cuda-xray diff-test` (floating-point / numerical / KL parity, canary & odd-tail checks) |
| Shared/global data races, uninitialized (`leftover`) reads, `mbarrier` window/invalid faults, and deadlocks (`hang`) on sync skeletons | `cuda-xray pick` (cold-L2 ABBA runtime timing and telemetry drift) |
| Fence-scope bugs (`membar.cta` vs `membar.gl`/`membar.sys`), `cp.async.wait_group` off-by-one bugs, missing `bar.sync`/`bar.warp.sync`, TMA+`mbarrier` phase/parity/`expect_tx` bugs | `cuda-xray llmprobe` (end-to-end engine throughput and accuracy) |
| `D-UNI` (`bra.uni` warp-uniformity risks) and `D-UNF` (unfused float rounding assumptions) | Exact numerical semantics of block-scaled Blackwell (`mxf8f6f4`/`mxf4nvf4`) or INT8 MMA ops |

Every JSON receipt (`cuda-xray-verify-sync/1`) explicitly sets:
- `"verification_scope": "sync_and_decode_only"`
- `"numerical_equivalence_verified": false`
- `"runtime_verified": false`
- `"extraction_scope": "heuristic_ptx_pattern_to_litmus"` (on `--from-ptx` / `--extract-templates` runs)

---

## Smart Auto-Applicability in `cuda-xray analyze`

`cuda-xray analyze` inspects each kernel's PTX (falling back to `.cu` source or SASS if PTX is unavailable) for synchronization primitives (`bar.sync`, `bar.red`/`barrier.red`, `bar.warp.sync`, `cp.async`, `cp.async.wait_group`, `cp.async.bulk`, `mbarrier.*`, `membar.*`/`fence.*`, `atom.global`, guarded `bra.uni`, and unguarded `st.shared`+`ld.shared`) and emits a structured `verify_sync_gate` / `verify_sync_applicable` block (both per kernel and aggregated at top level in `analyze.json`):

- **`applicable: false`** (pure ALU/register kernels with none of the above primitives): skip `verify-sync` so agents do not waste cycles on pure math edits.
- **`applicable: true`**: lists `detected_primitives`, `recommended_templates` (`cta-barsync`, `cpasync-ring`, `tma-mbarrier-ring`, `splitkv-cross-cta`), and exact copy-pasteable `recommended_commands` (including `--from-ptx` for `.ptx` inputs and `--cu ... --extract-templates` for `.cu` inputs).

---

## Automatic PTX-to-Template Extraction (`--from-ptx` / `--extract-templates`)

To prevent parameter drift or typos between a real `.cu`/`.ptx` kernel and Mode B templates, run `--from-ptx` (or `--cu ... --extract-templates`):

```bash
# Slice single .entry, extract real sync params from PTX, run Mode A decode + matched Mode B templates
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync \
  --from-ptx build/mla.sm_120a.ptx \
  --entry attend_kernel \
  --out verify_sync.json

# Compile .cu to PTX on CPU and run the same Mode A + extracted Mode B pipeline
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync \
  --cu src/kernel.cu --arch sm_120a --entry my_kernel --extract-templates
```

What `--from-ptx` deterministically extracts from the sliced PTX entry:
- **`cta-barsync`**: shared-memory store/load pairs + presence/placement/ID of `bar.sync`/`bar.red` -> `barrier=true|false`, `placement`.
- **`cpasync-ring`**: `cp.async.ca`/`cp.async.cg`, `cp.async.commit_group`, `cp.async.wait_group N`, and `bar.warp.sync`/`bar.sync` -> exact `wait_group=N`, inferred `stages`, `warp_sync`, `commit_stage0` (honestly tagged `confidence: "exact" | "inferred"` with `extraction_notes`).
- **`tma-mbarrier-ring`**: `cp.async.bulk`, `mbarrier.init`, post-init `bar.sync`, `mbarrier.arrive.expect_tx`, `mbarrier.try_wait.parity`, and `.relaxed`/default `.release`/`.acquire` modifiers.
- **`splitkv-cross-cta`**: `atom.global` + producer/consumer `membar.cta`/`membar.gl`/`membar.sys` (or `fence.*`) + counter reset `st.global [addr], 0` ordering -> `fence_scope`, `consumer_fence_scope`, `reset_order` (`before_fence`/`after_fence`/`racy_early`/`none`).

Safety & honesty guarantees:
- Hand-typed `--param` / `--params-json` overrides are **refused by default** (`PARAM_OVERRIDE_REFUSED`, exit `1`) alongside `--from-ptx`/`--extract-templates` so agents cannot hide PTX bugs behind hand-typed clean parameters; pass `--allow-param-overrides` only when explicitly requested (recorded transparently in `param_overrides_applied`).
- Exits `2` if Mode A refuses/flags `--strict-bra-uni` OR if any extracted Mode B litmus check finds a `race`, `hang`, `leftover`, `window`, or `invalid` fault.
- Records `"extraction_scope": "heuristic_ptx_pattern_to_litmus"` and `"numerical_equivalence_verified": false` so no agent overclaims whole-kernel equivalence proof.

---

## Mode A: PTX Static Sync & Decode Audit

Mechanically slices one `.entry` (plus module declarations and any transitively called `.func`
helpers) out of multi-entry `.ptx` modules without mutating user files, or compiles `.cu` to
PTX on CPU first.

```bash
# List .entry kernel symbols in a multi-entry PTX module (no evtchk required)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --ptx build/kernel.ptx --list-entries

# Decode-audit a single entry from a multi-entry PTX module
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync \
  --ptx build/fp8_gemm.sm_120a.ptx \
  --entry gemm_kernel \
  --out verify_sync.json

# Compile .cu to PTX on CPU and decode-audit directly
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync \
  --cu src/kernel.cu --arch sm_120a --entry my_kernel --strict-bra-uni

# Unpatched upstream evtchk: opt-in dependency-preserving Blackwell/INT8 shims
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync \
  --ptx build/fp4_dense.sm_120a.ptx \
  --entry kernel \
  --allow-blackwell-shims
```

### Native Patched `evtchk` vs. `--allow-blackwell-shims`

- **Patched `evtchk` (`patches/lachesis-sm120.patch`):** Adds CLI `--entry <name>`, accepts
  `.L1::no_allocate` / `.L1::evict_*` / `.L2::evict_*` performance-only cache hints, and
  decodes `bar.red`/`barrier.red`, Blackwell block-scaled MMA (`kind::mxf8f6f4`,
  `kind::mxf4nvf4`, `kind::mxf4`), and INT8 MMA (`m16n8k32...s32.{u8|s8}.{u8|s8}.s32`) natively
  into Lachesis's existing dependency-preserving `Instr.havoc` / `Instr.bar` IR without
  modifying any files under `Model/` or `Proofs/`. Build reproducibly on CPU with
  `CUDA_VISIBLE_DEVICES="" ./patches/build-lachesis-evtchk.sh`.
- **Unpatched upstream `evtchk` with `--allow-blackwell-shims`:** Applies transparent
  Python-side dependency-preserving shims (strips cache hints, rewrites `bar.red` to
  `bar.sync` + predicate op, rewrites unsupported MMA to `.b32` register-dependency chains)
  and records exact `shims_applied`, `normalized_ops`, `opaque_mma_count`,
  `stripped_cache_hints`, and `bar_red_mode` fields in the JSON receipt.

---

## Mode B: Parameterized Sync-Litmus Templates

Check high-risk synchronization protocols offline in milliseconds and get Lean-checked
counterexample witnesses (`race thread 0 instruction ... / thread 1 instruction ...`):

```bash
# Discover built-in templates and parameters (no evtchk required)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --list-templates

# 1. CTA shared-memory reduction (clean vs missing bar.sync)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template cta-barsync
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template cta-barsync --param barrier=false

# 2. Multi-stage cp.async ring (clean wait_group=stages-1 vs off-by-one wait_group=stages)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template cpasync-ring --param stages=3 --param wait_group=2
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template cpasync-ring --param stages=2 --param wait_group=2

# 3. Blackwell SM120/SM121 TMA (cp.async.bulk) + mbarrier ring
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template tma-mbarrier-ring
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template tma-mbarrier-ring --param consumer_parity=1
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template tma-mbarrier-ring --param expect_tx_bytes=0

# 4. Cross-CTA split-KV publish/arrival counter handoff
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template splitkv-cross-cta --param fence_scope=gl --param reset_order=before_fence
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --template splitkv-cross-cta --param fence_scope=cta

# Run an existing custom .litmus file (optional --audit cross-checks against Lean definitions)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray verify-sync --litmus path/to/custom.litmus --audit
```

---

## Binary Discovery & Exit Codes

`evtchk` is strictly optional; existing `cuda-xray` subcommands never require it.
Discovery order:
1. `--evtchk-bin <path>`
2. `CUDA_XRAY_EVTCHK` environment variable
3. `evtchk` on `PATH`
4. Default local build paths (`/scratch/lachesis-sm120-patch/Lachesis/.lake/build/bin/evtchk`,
   `/scratch/lachesis-eval/Lachesis/Lachesis/.lake/build/bin/evtchk`,
   `/scratch/lachesis-eval/.lake/build/bin/evtchk`)

| Exit Code | Meaning |
|---:|---|
| `0` | `DECODED` (Mode A) or `clean` (Mode B) |
| `1` | Usage/argument error, missing file, ambiguous/missing entry, or `EVTCHK_NOT_FOUND` / `NVCC_NOT_FOUND` |
| `2` | `REFUSED` / `NOTCOV`, `--strict-bra-uni` violation, sync bug (`bad [race|hang|leftover|window|invalid|undefined]`), compile failure, or timeout |
