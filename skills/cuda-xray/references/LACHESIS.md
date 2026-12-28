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
4. Portable user-local paths (`~/.local/bin/evtchk`, `~/.local/opt/lachesis/bin/evtchk`,
   `~/.local/opt/lachesis/Lachesis/.lake/build/bin/evtchk`,
   `~/.local/share/cuda-xray/lachesis-sm120/Lachesis/.lake/build/bin/evtchk`) and legacy local build paths

| Exit Code | Meaning |
|---:|---|
| `0` | `DECODED` (Mode A) or `clean` (Mode B) |
| `1` | Usage/argument error, missing file, ambiguous/missing entry, or `EVTCHK_NOT_FOUND` / `NVCC_NOT_FOUND` |
| `2` | `REFUSED` / `NOTCOV`, `--strict-bra-uni` violation, sync bug (`bad [race|hang|leftover|window|invalid|undefined]`), compile failure, or timeout |

---

## Auto-Gated Lean 4 Graduation Proofs (`lean-proof`)

For **graduating/shipping** production kernels of high formal-verification payoff on **frontier-tier** agents, `cuda-xray lean-proof` provides a **100% CPU-only** (`CUDA_VISIBLE_DEVICES=""`) agent-authored Lean 4 proof workflow reusing a pre-built Lachesis `.olean` cache read-only. Inner-loop edits, pure ALU kernels, and standard/small/flash agents automatically skip it and stay on `verify-sync + diff-test`.

### 1. Automatic 4-Check Eligibility Gate (`lean-proof gate`)

```bash
# Graduation via verified pick + diff-test receipts (or explicit --graduation)
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray lean-proof gate \
  --ptx build/mla.sm_120a.ptx --entry attend_kernel \
  --pick-json pick_result.json --diff-receipt diff_receipt.json \
  --agent-tier auto --out lean_gate.json
```

Evaluates 4 deterministic checks (`cuda-xray-lean-proof-gate/1`):
1. **Lifecycle Stage (`stage_ok`):** Passes ONLY with `--graduation` OR both a winning `--pick-json` (`ok: true`, `winner_selected: true` / `status: "PICKED"`) and a clean `--diff-receipt` (`ok: true`). Rejects inner-loop edits with `SKIP_INNER_LOOP`.
2. **High-Payoff Kernel Class (`kernel_class_ok`):** Inspects sliced PTX for:
   - `complex_sync_oob`: multi-CTA split-KV (`atom.global` + `membar.gl`/GPU fence), Blackwell TMA + `mbarrier` persistent rings (`cp.async.bulk` + `mbarrier`), or multi-stage `cp.async` pipelines.
   - `fused_fp_bound`: online softmax / FlashAttention (`ex2.approx` + reduction), split-KV LSE merge, or fused RMSNorm/RoPE (`rsqrt.approx` + reduction).
   - `discrete_exact`: top-k routing / argmax / ballot (`vote.ballot`, `redux.sync.max/min`, butterfly argmax) or bit-unpacking / discrete index mapping (`bfe`/`bfi`/`prmt`/`lop3`/`popc`/`clz`/`brev`/`fns`).
   Pure elementwise ALU / register-tiling kernels return `SKIP_LOW_PAYOFF_KERNEL`. `cuda-xray analyze` also emits a lightweight additive `lean_proof_eligible` hint (`graduation_only: true`).
3. **Model Tier & Toolchain (`agent_tier_ok`, `toolchain_ok`):** Resolves `--agent-tier` / `CUDA_XRAY_AGENT_TIER` / `ORCA_AGENT_MODEL` (recognizing frontier reasoning models while defaulting unknown, small, or flash models to `standard` -> `SKIP_MODEL_TIER`), and verifies a pre-built Lachesis `.olean` cache + `lake`/`lean` toolchain is reachable (else `LEAN_TOOLCHAIN_NOT_FOUND`).
4. **Circuit Breaker Policy (`budget`):** Enforces `max_attempts: 3`, `max_wall_seconds: 300`, `require_zero_sorry: true`, zero escape hatches, and `fallback: "verify-sync + diff-test"`.

### 2. Scaffold & Fast Single-File Check (`lean-proof scaffold`, `lean-proof check`)

```bash
# Scaffold a compiling Lean 4 skeleton with verified Lachesis imports + budget state.json
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray lean-proof scaffold \
  --ptx build/mla.sm_120a.ptx --entry attend_kernel --kind auto \
  --out proofs/attend_proof.lean

# After replacing the tactic body with a complete zero-sorry proof, verify via fast single-file `lake env lean`
CUDA_VISIBLE_DEVICES="" ./scripts/cuda-xray lean-proof check \
  --lean proofs/attend_proof.lean \
  --state proofs/attend_proof.lean.state.json \
  --out lean_proof_receipt.json
```

- `scaffold` inspects the discovered Lachesis `.olean` cache (read-only) to emit compiling imports (`Lachesis`, `Model.Syntax`, `Front.Prog`, plus kind-specific `Front.Kernel`, `Model.Model`/`Tools.Check`, `Tools.Exact`, or `Model.Approx`/`Model.Numerics`) and writes `<out>.state.json` (`attempts: 0`, `max_attempts: 3`, `max_wall_seconds: 300`).
- `check` enforces the hard 3-attempt / 5-minute circuit breaker **before** invoking Lean (`LEAN_BUDGET_EXCEEDED`, exit `2`, recommending `verify-sync + diff-test`), statically rejects `sorry` (`SORRY_REMAINING`) and forbidden escape hatches (`admit`, `axiom`, `unsafe`, `implemented_by`, `sorryAx` -> `FORBIDDEN_ESCAPE_HATCH`, exit `2`), and runs fast single-file `lake env lean <proof.lean>` inside `--lachesis-root` (never `lake build`), emitting `cuda-xray-lean-proof-receipt/1` (`PROVED` exit `0`, failures/budget exit `2`, usage/missing toolchain exit `1`).

---

## Portable ARM64 (`aarch64`, e.g. GB10) & `x86_64` `evtchk` Installation

If `verify-sync` or `check` reports `EVTCHK_NOT_FOUND` on an ARM64 or `x86_64` CUDA host, print reproducible CPU-only build steps or run the portable installer directly:

```bash
# Print reproducible build steps for the current host architecture
CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --install-hint

# Automated CPU-only ARM64 / x86_64 installer (installs elan + builds patched evtchk -> ~/.local/bin/evtchk)
CUDA_VISIBLE_DEVICES="" ./scripts/install_lachesis_arm64.sh
```

Manual equivalent:

```bash
curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --no-modify-path
export PATH="$HOME/.elan/bin:$PATH"
CUDA_VISIBLE_DEVICES="" ./patches/build-lachesis-evtchk.sh "$HOME/.local/share/cuda-xray/lachesis-sm120"
export CUDA_XRAY_EVTCHK="$HOME/.local/share/cuda-xray/lachesis-sm120/Lachesis/.lake/build/bin/evtchk"
```
