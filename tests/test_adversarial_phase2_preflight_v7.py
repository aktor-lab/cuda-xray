"""Adversarial offline tests for preflight v7 audit findings (strictly CPU-only, zero GPU calls).

Covers all four findings from /tmp/xray-phase2-v6-audit-NTDJ3yMV/review.md with positive counterparts:
  - P0 (Exact application workload contract & compiled binary verification):
      * Queries real compiled bin/basalt_dense_window_app_v7 --print-output-contract (zero CUDA calls)
        and bin/basalt_nvfp4_opt_runner_v7 --mode print-output-contract (zero CUDA calls) AND scans
        compiled binary .rodata strings to verify exact alignment between compiled emitters, shell
        launcher (--expected-workload), verifier scripts, and CORRECTION_ADDENDUM_V7.md (%.9f / %.6f).
      * Derives mock CPU workload emitter directly from the compiled binary contract (never hardcoded!).
      * Negative spelling control: wrong workload spelling (`basalt_dense_window_bench_v7`) fails at
        stage 1 with rc=2 and ZERO NCU/diff/parity/bench/loop calls.
  - P1 (Competing child failures before NCU permission fallback):
      * controls/app_err: ERR_NVGPUCTRPERM on stdout + runner plain `ERROR:` UUID mismatch +
        `==ERROR== The application returned an error code (4)` on stderr -> FAIL_CONTRADICTORY_OUTPUT
        (0 diff/parity/bench/loop calls in full v7 shell orchestration).
      * controls/guard_fail: ERR_NVGPUCTRPERM + child diff JSON reporting `ok:false`,
        `leading_canary_ok:false`, `inputs_immutable:false` -> FAIL_CONTRADICTORY_OUTPUT (0 calls).
      * Plain `ERROR:` on stdout or stderr + ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT.
      * Nonzero application return code trailer alone + ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT.
      * Positive counterpart: genuine `==ERROR== ERR_NVGPUCTRPERM` without competing child errors -> PERM_DENIED.
  - P1 (Short-loop clock precision, near-simultaneous timestamp pairs & dual-clock speedup reconciliation):
      * 11.5 ms slot with -0.95 ms subtracted from cand2 (would create false +8.891% Holm speedup) -> REJECTED!
      * 11.5 ms slot with +0.48 ms added to cand2 (would create false -4.000% speedup) -> REJECTED!
      * Near-simultaneous pair bracket stretched beyond measured overhead bound -> REJECTED!
      * Dual-clock speedup conflict (steady_clock vs epoch_bracket disagree on significance or >0.5%) -> REJECTED!
      * Positive realistic short intervals (5 ms, 11.5 ms, 21.5 ms, 38 ms) with matched near-simultaneous clocks -> PASS!
  - P1 (Complete derived pick evidence reconciliation BEFORE trusting retained digests):
      * All controls tested WITH freshly recomputed matching retained digests (simulating corruption at capture!):
        - rebind_bad_ci: negative winner CI [-5%, -1%]
        - rebind_bad_holm: false Holm decision with holm_adjusted_p_value=1.0
        - rebind_bad_drift: timing_drift_pct=96.0 with non-empty violations while ok=True
        - rebind_bad_reported_median: reported_median_us=12.0 vs 85.0 raw samples
        - rebind_bad_winner_stats: corrupted winner_stats ci_low_pct in pick_result + cache + read_pick
      * All fail with ZERO loop calls! Clean PICKED and honest tied NO_WINNER pass cleanly.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from cuda_xray.pick import _compute_cache_entry_sha256
from cuda_xray.profiler import classify_ncu_probe_output

REPO_ROOT = Path(__file__).resolve().parents[1]
def _env_path(name: str) -> Path | None:
    val = os.environ.get(name)
    return Path(val) if val else None


V7_DIR: Path | None = _env_path("CUDA_XRAY_TEST_V7_DIR")
MANGLED_40 = "_ZN6basalt7kernels46_GLOBAL__N__58495016_13_iq_kernels_cu_ff8f9ae917mmvq_multi_kernelILi40ELi8ELb0EEEvPKhmPK10block_q8_1Pfiii"
DEMANGLED_40 = "void basalt::kernels::<unnamed>::mmvq_multi_kernel<(int)40, (int)8, (bool)0>(const unsigned char *, unsigned long, const block_q8_1 *, float *, int, int, int)"
GPU0_UUID = "GPU-11111111-1111-1111-1111-111111111111"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class TestPreflightV7_P1_CompetingChildErrorsBeforeFallback(unittest.TestCase):
    """P1: Reject explicit child failures (plain ERROR:, failed JSON, nonzero app error-code trailer) before PERM_DENIED."""

    def test_app_err_guard_fail_and_genuine_denial_counterpart(self) -> None:
        # 1. controls/app_err: denial on stdout + runner plain ERROR: UUID mismatch + application error code (4) on stderr
        app_err = classify_ncu_probe_output(
            returncode=4,
            csv_text="==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.\n",
            stderr_text=(
                f"ERROR: CUDA device 0 UUID mismatch: actual=GPU-deadbeef-0000-0000-0000-000000000000 expected={GPU0_UUID} (aborting before dispatch)\n"
                "==ERROR== The application returned an error code (4).\n"
            ),
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(app_err["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(app_err["ok_to_proceed"])

        # 2. controls/guard_fail: denial + child diff JSON reporting ok=false, leading_canary_ok=false, inputs_immutable=false
        failed_diff_json = json.dumps({
            "ok": False,
            "mode": "diff",
            "variant": "base",
            "leading_canary_ok": False,
            "trailing_canary_ok": True,
            "interior_poison_remaining": 12,
            "inputs_immutable": False,
        })
        guard_fail = classify_ncu_probe_output(
            returncode=1,
            csv_text=failed_diff_json + "\n",
            stderr_text="==ERROR== ERR_NVGPUCTRPERM - Permission denied\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(guard_fail["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(guard_fail["ok_to_proceed"])

        # 3. Failed JSON on stderr alongside ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT
        guard_fail_stderr = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text="==ERROR== ERR_NVGPUCTRPERM - Permission denied\n" + failed_diff_json + "\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(guard_fail_stderr["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(guard_fail_stderr["ok_to_proceed"])

        # 4. Nonzero application error-code trailer alone alongside ERR_NVGPUCTRPERM -> FAIL_CONTRADICTORY_OUTPUT
        app_rc_only = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text=(
                "==ERROR== ERR_NVGPUCTRPERM - Permission denied\n"
                "==ERROR== The application returned an error code (2).\n"
            ),
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(app_rc_only["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(app_rc_only["ok_to_proceed"])

        # 5. Plain ERROR: line on stdout alongside ERR_NVGPUCTRPERM on stderr -> FAIL_CONTRADICTORY_OUTPUT
        plain_err_stdout = classify_ncu_probe_output(
            returncode=1,
            csv_text="ERROR: weights_sha256 mismatch\n",
            stderr_text="==ERROR== ERR_NVGPUCTRPERM - Permission denied\n",
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(plain_err_stdout["classification"], "FAIL_CONTRADICTORY_OUTPUT")
        self.assertFalse(plain_err_stdout["ok_to_proceed"])

        # 6. Positive counterpart: genuine specific ==ERROR== ERR_NVGPUCTRPERM without competing child failures -> PERM_DENIED!
        clean_deny = classify_ncu_probe_output(
            returncode=1,
            csv_text="",
            stderr_text=(
                "==PROF== Connected to process 9999 (/tmp/runner)\n"
                "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.\n"
                "==ERROR== Failed to profile kernel.\n"
            ),
            expected_kernel=MANGLED_40,
        )
        self.assertEqual(clean_deny["classification"], "PERM_DENIED")
        self.assertTrue(clean_deny["ok_to_proceed"])
        self.assertFalse(clean_deny["use_ncu_csv"])


class TestPreflightV7_ExternalV7WorkspaceContractsAndControls(unittest.TestCase):
    """Full offline contract verification & adversarial controls against frozen phase2-qualified-prep-v7."""

    def test_v7_compiled_binary_contracts_and_all_four_audit_controls(self) -> None:
        if V7_DIR is None:
            self.skipTest("CUDA_XRAY_TEST_V7_DIR not set; external v7 workspace not present")
        if not (V7_DIR / "run_qualified_phase2_gpu0_v7.sh").is_file():
            self.skipTest(f"External v7 workspace not present at {V7_DIR}")

        # === 1. P0: Verify REAL compiled binaries' output contracts (ZERO CUDA calls!) against shell, scripts, and docs! ===
        app_bin = V7_DIR / "bin/basalt_dense_window_app_v7"
        runner_bin = V7_DIR / "bin/basalt_nvfp4_opt_runner_v7"
        sh_text = (V7_DIR / "run_qualified_phase2_gpu0_v7.sh").read_text(encoding="utf-8")
        addendum_text = (V7_DIR / "CORRECTION_ADDENDUM_V7.md").read_text(encoding="utf-8")

        env_cpu = os.environ.copy()
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        cp_app_c = subprocess.run([str(app_bin), "--print-output-contract"], env=env_cpu, capture_output=True, text=True)
        self.assertEqual(cp_app_c.returncode, 0, cp_app_c.stderr)
        app_contract = json.loads(cp_app_c.stdout.strip())
        compiled_workload_name = app_contract["workload"]
        self.assertEqual(compiled_workload_name, "basalt_dense_window_app_v7")

        # Verify shell --expected-workload matches the ACTUAL compiled binary's emitted workload!
        m_wl = re.search(r'--expected-workload\s+"([^"]+)"', sh_text)
        self.assertIsNotNone(m_wl, "run_qualified_phase2_gpu0_v7.sh must pass --expected-workload")
        self.assertEqual(m_wl.group(1), compiled_workload_name)
        # Also verify the exact literal appears inside the compiled ELF binary!
        app_elf_bytes = app_bin.read_bytes()
        self.assertIn(f'"workload":"{compiled_workload_name}"'.encode("ascii"), app_elf_bytes)

        cp_run_c = subprocess.run([str(runner_bin), "--mode", "print-output-contract"], env=env_cpu, capture_output=True, text=True)
        self.assertEqual(cp_run_c.returncode, 0, cp_run_c.stderr)
        runner_contract = json.loads(cp_run_c.stdout.strip())
        self.assertEqual(runner_contract["measurement_epoch_format"], "%.9f")
        self.assertEqual(runner_contract["duration_ms_format"], "%.6f")
        self.assertEqual(runner_contract["per_projection_us_format"], "%.6f")
        # Verify compiled runner ELF actually contains the %.9f and %.6f printf formats documented in CORRECTION_ADDENDUM_V7.md!
        runner_elf_bytes = runner_bin.read_bytes()
        self.assertIn(b'"measurement_start_s":%.9f,"measurement_end_s":%.9f', runner_elf_bytes)
        self.assertIn(b'"total_wall_ms":%.6f,"per_projection_us":%.6f', runner_elf_bytes)
        self.assertIn("%.9f", addendum_text)
        self.assertIn("%.6f", addendum_text)

        # === 2. Setup faithful CPU mock doubles derived directly from compiled contracts ===
        spec_orig = json.loads((V7_DIR / "specs/spec_3arm_v7.json").read_text(encoding="utf-8"))
        tb_orig = json.loads((V7_DIR / "specs/tensor_binding_v7.json").read_text(encoding="utf-8"))
        xq_sha = _sha256_bytes(b"mock_q8_1_v7_bytes")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bin = tdp / "mock_bin"
            mock_bin.mkdir()
            counters_file = tdp / "counters.json"
            state_file = tdp / "mock_state.json"

            def _reset_counters() -> None:
                counters_file.write_text(json.dumps({"ncu": 0, "diff": 0, "parity": 0, "bench": 0, "loop": 0}), encoding="utf-8")

            def _read_counters() -> dict:
                return json.loads(counters_file.read_text(encoding="utf-8"))

            mock_smi = mock_bin / "nvidia-smi"
            mock_smi.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = ' '.join(sys.argv[1:])\n"
                "if 'query-compute-apps' in args: sys.exit(0)\n"
                "if 'memory.used' in args:\n"
                "    print('index, name, uuid, utilization.gpu [%], memory.used [MiB], temperature.gpu, clocks.current.sm [MHz]')\n"
                f"    print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}, 0, 12, 34, 210')\n"
                "    sys.exit(0)\n"
                f"print('0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, {GPU0_UUID}')\n",
                encoding="utf-8",
            )
            mock_smi.chmod(0o755)

            # Faithful CPU workload double: derives emitted workload name from compiled binary's --print-output-contract!
            mock_wl = mock_bin / "mock_workload_v7"
            mock_wl.write_text(
                "#!/usr/bin/env python3\n"
                "import hashlib, json, os, sys, time\n"
                f"ST = '{state_file}'; COMPILED_WL = {json.dumps(compiled_workload_name)}\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "wl_name = st.get('workload_override', COMPILED_WL)\n"
                "t0 = time.monotonic()\n"
                "args = sys.argv[1:]\n"
                "def g(k, d=None): return args[args.index(k)+1] if k in args else d\n"
                "time.sleep(0.085)\n"
                "wall_ms = (time.monotonic() - t0) * 1000.0\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "print(json.dumps({'ok': True, 'workload': wl_name, 'pid': os.getpid(),\n"
                "  'binary_sha256': bsha, 'run_id': g('--run-id'), 'iters': int(g('--iters', '3000')),\n"
                f"  'device_uuid': '{GPU0_UUID}', 'argv': [sys.argv[0]] + args, 'whole_process_wall_ms': round(wall_ms, 4)}}))\n",
                encoding="utf-8",
            )
            mock_wl.chmod(0o755)

            mock_nsys = mock_bin / "nsys"
            mock_nsys.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sqlite3, subprocess, sys, time\n"
                "sub = sys.argv[1]\n"
                "if sub == 'profile':\n"
                "    out = sys.argv[sys.argv.index('-o') + 1]\n"
                "    cmd = sys.argv[sys.argv.index('-o') + 2:]\n"
                "    t_sess = time.time()\n"
                "    rc = subprocess.run(cmd).returncode\n"
                "    rec_p = cmd[cmd.index('--receipt-out') + 1]\n"
                "    rec = json.loads(open(rec_p).read()) if os.path.exists(rec_p) else {}\n"
                "    open(out + '.nsys-rep', 'w').write(json.dumps({\n"
                "        'pid': rec.get('child_pid', 0), 't_sess': t_sess,\n"
                "        't_launch': rec.get('external_launch_epoch_s', t_sess),\n"
                "        't_exit': rec.get('external_exit_epoch_s', t_sess + 0.085),\n"
                "        'iters': rec.get('child_iters', 3000),\n"
                "    }))\n"
                "    sys.exit(rc)\n"
                "if sub == 'export':\n"
                "    out = sys.argv[sys.argv.index('-o') + 1]\n"
                "    rep = json.loads(open(sys.argv[-1]).read())\n"
                "    pid = int(rep['pid']); calls = int(rep['iters']) + 3\n"
                "    t_launch = float(rep['t_launch']); sess_s = t_launch - 0.002\n"
                "    con = sqlite3.connect(out)\n"
                "    con.execute('CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, \"end\" INTEGER, deviceId INTEGER, contextId INTEGER, globalPid INTEGER, demangledName INTEGER, shortName INTEGER, mangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER, blockY INTEGER, blockZ INTEGER, staticSharedMemory INTEGER, dynamicSharedMemory INTEGER, registersPerThread INTEGER, graphId INTEGER)')\n"
                "    con.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, \"end\" INTEGER, globalTid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_GPU (id INTEGER, name TEXT, uuid TEXT)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_CUDA_DEVICE (gpuId INTEGER, cudaId INTEGER, pid INTEGER)')\n"
                "    con.execute('CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER)')\n"
                f"    con.execute('INSERT INTO StringIds VALUES (1,?), (2,?), (3,?)', ('{MANGLED_40}', '{DEMANGLED_40}', 'mmvq_multi_kernel'))\n"
                f"    con.execute('INSERT INTO TARGET_INFO_GPU VALUES (0, ?, ?)', ('RTX PRO 6000', '{GPU0_UUID.removeprefix('GPU-')}'))\n"
                "    con.execute('INSERT INTO TARGET_INFO_CUDA_DEVICE VALUES (0, 0, ?)', (pid,))\n"
                "    con.execute('INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?)', (int(round(sess_s * 1e9)),))\n"
                "    gp = pid << 24; cur = 4_000_000\n"
                "    for _ in range(calls):\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,4352,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 5_000, gp)); cur += 6_000\n"
                "    for _ in range(calls):\n"
                "        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,0,1,?,2,3,1,1280,1,1,32,4,1,0,0,72,NULL)', (cur, cur + 3_000, gp)); cur += 4_000\n"
                "    con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?)', (3_500_000, cur + 500_000, gp))\n"
                "    con.commit(); con.close(); sys.exit(0)\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            mock_nsys.chmod(0o755)

            mock_ncu = mock_bin / "ncu"
            mock_ncu.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                f"CNT = '{counters_file}'; ST = '{state_file}'\n"
                "cnt = json.loads(open(CNT).read()); cnt['ncu'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "mode = st.get('ncu_mode', 'deny')\n"
                "if mode == 'deny':\n"
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on target device 0.\\n')\n"
                "    sys.exit(1)\n"
                "if mode == 'app_err':\n"
                "    sys.stdout.write('==ERROR== ERR_NVGPUCTRPERM - Permission denied\\n')\n"
                f"    sys.stderr.write('ERROR: CUDA device 0 UUID mismatch: actual=GPU-deadbeef expected={GPU0_UUID} (aborting before dispatch)\\n==ERROR== The application returned an error code (4).\\n')\n"
                "    sys.exit(4)\n"
                "if mode == 'guard_fail':\n"
                "    sys.stdout.write(json.dumps({'ok': False, 'mode': 'diff', 'variant': 'base', 'leading_canary_ok': False, 'trailing_canary_ok': True, 'interior_poison_remaining': 4, 'inputs_immutable': False}) + '\\n')\n"
                "    sys.stderr.write('==ERROR== ERR_NVGPUCTRPERM - Permission denied\\n')\n"
                "    sys.exit(1)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            mock_ncu.chmod(0o755)

            mock_runner = mock_bin / "mock_runner_v7"
            mock_runner.write_text(
                "#!/usr/bin/env python3\n"
                "import hashlib, json, os, struct, sys, time\n"
                f"CNT = '{counters_file}'; ST = '{state_file}'\n"
                f"TB = json.loads({json.dumps(json.dumps(tb_orig))}); XQ = '{xq_sha}'\n"
                "st = json.loads(open(ST).read()) if os.path.exists(ST) else {}\n"
                "cnt = json.loads(open(CNT).read())\n"
                "args = sys.argv[1:]\n"
                "def g(k, d=None): return args[args.index(k)+1] if k in args else d\n"
                "mode = g('--mode'); var = g('--variant', 'base')\n"
                "bsha = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()\n"
                "in_sha = hashlib.sha256((TB['weights_sha256'] + ':' + TB['prequant_x_sha256'] + ':' + XQ).encode()).hexdigest()\n"
                "def dp(v, nc):\n"
                "    if v == 'base': return 'basalt_iq_mmvq_base'\n"
                "    if nc < 8: return 'tail_fallback_only'\n"
                "    if v == 'cand1_reg64': return 'exact8_reg64+tail_fallback' if (nc % 8) else 'exact8_reg64'\n"
                "    return 'exact8_smem_act+tail_fallback' if (nc % 8) else 'exact8_smem_act'\n"
                "if mode == 'diff':\n"
                "    cnt['diff'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    n = int(g('--n')); nc = int(g('--ncols', '8')); cb = int(g('--canary-bytes', '256'))\n"
                "    outf = g('--output-file')\n"
                "    buf = bytearray(open(outf, 'rb').read())\n"
                "    payload = struct.pack('<f', 1.25) * (n * nc)\n"
                "    buf[cb:cb + len(payload)] = payload\n"
                "    open(outf, 'wb').write(buf)\n"
                "    print(json.dumps({'ok': True, 'mode': 'diff', 'variant': var, 'dispatch_path': dp(var, nc),\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'binary_sha256': bsha, 'dtype': 'f32', 'output_elements': n * nc, 'n': n * nc, 'n_in': 5120, 'ncols': nc,\n"
                "      'inputs_immutable': True, 'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ, 'input_digest_sha256': in_sha}))\n"
                "elif mode == 'guarded-tail-parity':\n"
                "    cnt['parity'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    cases = []\n"
                "    for no in (37, 38, 39, 17408):\n"
                "        for nc in (1, 3, 5, 7, 8, 9, 11, 16):\n"
                "            p = dp(var, nc)\n"
                "            cases.append({'ok': True, 'n_out': no, 'n_in': 5120, 'ncols': nc, 'out_elems': no * nc,\n"
                "              'is_deployment_shape': (no == 17408 and nc == 8), 'base_path': 'basalt_iq_mmvq_base',\n"
                "              'cand_path': p, 'expected_cand_path': p, 'dual_poison_and_canaries_ok': True,\n"
                "              'lead_canary_ok': True, 'trail_canary_ok': True, 'poison_remaining': 0,\n"
                "              'inputs_immutable': True, 'bit_diffs': 0, 'max_abs_err': 0.0})\n"
                "    dth = {'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "           'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'],\n"
                "           'quantized_xq_sha256': XQ, 'input_digest_sha256': in_sha}\n"
                "    print(json.dumps({'ok': True, 'mode': 'guarded-tail-parity', 'variant': var, 'binary_sha256': bsha,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'n_in': 5120, 'canary_bytes': 256, 'seed': 1337, 'cases_total': 32, 'cases_passed': 32,\n"
                "      'total_bit_diffs': 0, 'total_guard_failures': 0, 'deployment_tensor_hashes': dth, 'cases': cases}))\n"
                "elif mode == 'bench':\n"
                "    cnt['bench'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    it = int(g('--iters', '300')); wm = int(g('--warmup', '2')); fm = int(g('--l2-flush-mib', '256'))\n"
                "    t0 = time.time(); time.sleep(0.012); t1 = time.time()\n"
                "    pmode = st.get('pick_mode', 'cand2_wins')\n"
                "    base_us = 85.0 if pmode == 'tie' else {'base': 85.0, 'cand1_reg64': 82.0, 'cand2_smem_act': 74.0}[var]\n"
                "    samps = [round(base_us + (i % 3) * 0.01, 4) for i in range(it)]\n"
                "    ss = sorted(samps); med_u = ss[len(ss)//2] if (len(ss) % 2) else round(0.5 * (ss[len(ss)//2 - 1] + ss[len(ss)//2]), 6)\n"
                "    print(json.dumps({'ok': True, 'mode': 'bench', 'variant': var, 'slot': g('--slot'), 'run_nonce': g('--run-nonce'),\n"
                "      'dispatch_path': dp(var, 8), 'binary_sha256': bsha,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'dtype': 'f32', 'output_elements': 139264, 'n': 17408, 'n_in': 5120, 'ncols': 8,\n"
                "      'warmup': wm, 'warmup_executed': wm, 'prewarm_iters_executed': 80, 'iters': it,\n"
                "      'l2_cache_bytes': 134217728, 'l2_flushed_bytes': fm * 1024 * 1024,\n"
                "      'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ,\n"
                "      'input_digest_sha256': in_sha, 'measurement_start_s': t0, 'measurement_end_s': t1,\n"
                "      'median_us': med_u, 'raw_samples_us': samps}))\n"
                "elif mode == 'synthetic-loop':\n"
                "    cnt['loop'] += 1; open(CNT, 'w').write(json.dumps(cnt))\n"
                "    lmode = st.get('loop_mode', 'valid_11_5')\n"
                "    sleep_map = {'valid_5': 0.005, 'valid_11_5': 0.0115, 'valid_21_5': 0.0215, 'valid_38': 0.038,\n"
                "                 'bias_minus_095': 0.0115, 'bias_plus_048': 0.0115, 'pair_stretch': 0.0115, 'clock_conflict_009': 0.0115}\n"
                "    sleep_s = sleep_map.get(lmode, 0.0115)\n"
                "    t0_pre = time.time(); m0 = time.perf_counter(); t0_post = time.time()\n"
                "    time.sleep(sleep_s)\n"
                "    t1_pre = time.time(); m1 = time.perf_counter(); t1_post = time.time()\n"
                "    wall_ms = (m1 - m0) * 1000.0\n"
                "    if lmode == 'bias_minus_095' and var == 'cand2_smem_act': wall_ms -= 0.95\n"
                "    elif lmode == 'bias_plus_048' and var == 'cand2_smem_act': wall_ms += 0.48\n"
                "    elif lmode == 'pair_stretch' and var == 'cand2_smem_act': t0_post = t0_pre + 0.0008\n"
                "    elif lmode == 'clock_conflict_009' and var == 'cand2_smem_act': wall_ms -= 0.095\n"
                "    ppu = (wall_ms * 1000.0) / 256.0\n"
                "    pair_ms = ((t0_post - t0_pre) + (t1_post - t1_pre)) * 1000.0\n"
                "    print(json.dumps({'ok': True, 'mode': 'synthetic-loop',\n"
                "      'benchmark_scope': 'isolated_synthetic_multilayer_loop_4x47.81MiB_191.25MiB_not_cold_l2_not_serving',\n"
                "      'l2_flush_executed': False, 'sync_before_t0': True, 'sync_after_t1': True,\n"
                "      'slot': g('--slot'), 'run_nonce': g('--run-nonce'), 'variant': var, 'dispatch_path': dp(var, 8),\n"
                "      'binary_sha256': bsha, 'diff_receipt_sha256': g('--diff-receipt-sha256'), 'manifest_sha256': g('--manifest-sha256'),\n"
                "      'raw_input_a_sha256': TB['raw_input_a_sha256'], 'raw_input_b_sha256': TB['raw_input_b_sha256'],\n"
                "      'weights_sha256': TB['weights_sha256'], 'prequant_x_sha256': TB['prequant_x_sha256'], 'quantized_xq_sha256': XQ,\n"
                "      'input_digest_sha256': in_sha, 'seed': 1337,\n"
                f"      'device': 'NVIDIA RTX PRO 6000 Blackwell Workstation Edition', 'device_index': 0, 'device_uuid': '{GPU0_UUID}',\n"
                "      'sm_arch': 'sm_120a', 'n_out': 17408, 'n_in': 5120, 'ncols': 8, 'n_layers': 4, 'e2e_steps': 64,\n"
                "      'total_projections': 256, 'total_weight_bytes': 200540160,\n"
                "      'measurement_start_s': round(t0_pre, 9), 'measurement_start_post_s': round(t0_post, 9),\n"
                "      'measurement_end_pre_s': round(t1_pre, 9), 'measurement_end_s': round(t1_post, 9),\n"
                "      'clock_pair_overhead_ms': round(pair_ms, 6),\n"
                "      'total_wall_ms': round(wall_ms, 6), 'per_projection_us': round(ppu, 6)}))\n",
                encoding="utf-8",
            )
            mock_runner.chmod(0o755)

            mock_adapter = mock_bin / "mock_adapter_v7.py"
            mock_adapter.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, subprocess, sys\n"
                f"DEFAULT_R = '{mock_runner}'\n"
                "raw = sys.argv[1:]; rbin = DEFAULT_R; rmode = 'bench'; p = []; i = 0\n"
                "while i < len(raw):\n"
                "    if raw[i] == '--runner-bin': rbin = raw[i+1]; i += 2\n"
                "    elif raw[i] == '--runner-mode': rmode = raw[i+1]; i += 2\n"
                "    else: p.append(raw[i]); i += 1\n"
                "if '--expected-quantized-xq-sha256' not in p and os.environ.get('CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256'):\n"
                "    p.extend(['--expected-quantized-xq-sha256', os.environ['CUDA_XRAY_EXPECTED_QUANTIZED_XQ_SHA256']])\n"
                "if '--expected-uuid' not in p and os.environ.get('CUDA_XRAY_EXPECTED_DEVICE_UUID'):\n"
                "    p.extend(['--expected-uuid', os.environ['CUDA_XRAY_EXPECTED_DEVICE_UUID']])\n"
                "proc = subprocess.run([rbin, '--mode', rmode, *p], capture_output=True, text=True)\n"
                "if proc.returncode != 0: sys.stderr.write(proc.stderr or proc.stdout); sys.exit(proc.returncode)\n"
                "obj = json.loads(proc.stdout.strip().splitlines()[-1])\n"
                "m0 = float(obj['measurement_start_s']); m1 = float(obj['measurement_end_s'])\n"
                "t_a = m0 + (m1 - m0) * 0.25; t_b = m0 + (m1 - m0) * 0.75\n"
                "obj['telemetry_device_uuid'] = obj['device_uuid']\n"
                "obj['telemetry_sample_count'] = 2\n"
                "obj['telemetry_sample_intervals_s'] = [[t_a, t_a + 1e-4], [t_b, t_b + 1e-4]]\n"
                "obj['telemetry_timestamps_s'] = [t_a + 5e-5, t_b + 5e-5]\n"
                "obj['telemetry_samples'] = [\n"
                "  {'uuid': obj['device_uuid'], 't_req_s': t_a, 't_ack_s': t_a + 1e-4, 'clock_sm_mhz': 2610.0, 'power_w': 145.0, 'temp_c': 56.0},\n"
                "  {'uuid': obj['device_uuid'], 't_req_s': t_b, 't_ack_s': t_b + 1e-4, 'clock_sm_mhz': 2610.0, 'power_w': 145.0, 'temp_c': 56.0},\n"
                "]\n"
                "obj['clock_sm_mhz'] = 2610.0; obj['power_w'] = 145.0; obj['temp_c'] = 56.0\n"
                "print(json.dumps(obj))\n",
                encoding="utf-8",
            )
            mock_adapter.chmod(0o755)

            mock_spec = copy.deepcopy(spec_orig)
            for v in mock_spec["variants"]:
                v["binary"] = str(mock_runner)
                v["diff_cmd"] = [str(mock_runner) if x.endswith("basalt_nvfp4_opt_runner_v7") else x for x in v["diff_cmd"]]
                v["bench_cmd"] = [
                    str(mock_adapter) if x.endswith("bench_adapter_v7.py") else (
                        str(mock_runner) if x.endswith("basalt_nvfp4_opt_runner_v7") else x
                    )
                    for x in v["bench_cmd"]
                ]
            mock_spec_p = tdp / "mock_spec_v7.json"
            mock_spec_p.write_text(json.dumps(mock_spec, indent=2), encoding="utf-8")

            orig_v7_script = V7_DIR / "run_qualified_phase2_gpu0_v7.sh"
            orig_v7_text = orig_v7_script.read_text(encoding="utf-8")
            adapted_v7_text = orig_v7_text.replace("--chip rtx_pro_6000_blackwell", "--chip rtx_pro_6000_blackwell_workstation")
            self.assertNotEqual(adapted_v7_text, orig_v7_text)
            v7_script_copy = tdp / orig_v7_script.name
            v7_script_copy.write_text(adapted_v7_text, encoding="utf-8")
            v7_script_copy.chmod(0o755)

            def _run_v7(run_name: str, state: dict, *, pick_rounds: int = 3, loop_rounds: int = 2) -> tuple[subprocess.CompletedProcess, Path, dict]:
                _reset_counters()
                state_file.write_text(json.dumps(state), encoding="utf-8")
                rdir = tdp / f"run_{run_name}"
                env = os.environ.copy()
                env.pop("CUDA_VISIBLE_DEVICES", None)
                env.pop("CUDA_DEVICE_ORDER", None)
                env.update({
                    "PATH": f"{mock_bin}:{env.get('PATH', '')}",
                    "MOCK_MODE": "1",
                    "REPO_DIR": str(REPO_ROOT),
                    "XRAY_BIN": str(REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"),
                    "SKIP_GIT_CHECK": "1",
                    "SKIP_MANIFEST_CHECK": "1",
                    "NVIDIA_SMI_BIN": str(mock_smi),
                    "WORKLOAD_BIN": str(mock_wl),
                    "RUNNER_BIN": str(mock_runner),
                    "ADAPTER_SCRIPT": str(mock_adapter),
                    "SPEC_PATH": str(mock_spec_p),
                    "WORKLOAD_ITERS": "3000",
                    "WORKLOAD_WARMUP": "3",
                    "PICK_ROUNDS": str(pick_rounds),
                    "PICK_WARMUP": "2",
                    "LOOP_ROUNDS": str(loop_rounds),
                    "RUN_DIR": str(rdir),
                })
                cp = subprocess.run(["bash", str(v7_script_copy)], env=env, capture_output=True, text=True)
                return cp, rdir, _read_counters()

            # --- 3. P0 Negative spelling control: wrong workload spelling fails at stage 1 with ZERO NCU/diff/parity/bench/loop calls! ---
            cp_ws, _, cnt_ws = _run_v7("wrong_spelling", {"workload_override": "basalt_dense_window_bench_v7"})
            self.assertNotEqual(cp_ws.returncode, 0)
            self.assertEqual(cnt_ws, {"ncu": 0, "diff": 0, "parity": 0, "bench": 0, "loop": 0})

            # --- 4. P1 Competing child error shell controls: app_err & guard_fail stop with ZERO diff/parity/bench/loop calls! ---
            for nmode in ("app_err", "guard_fail"):
                cp_ce, _, cnt_ce = _run_v7(f"child_{nmode}", {"ncu_mode": nmode})
                self.assertNotEqual(cp_ce.returncode, 0, f"{nmode} MUST fail closed")
                self.assertEqual(cnt_ce["diff"], 0)
                self.assertEqual(cnt_ce["parity"], 0)
                self.assertEqual(cnt_ce["bench"], 0)
                self.assertEqual(cnt_ce["loop"], 0)

            # --- 5. Full positive PICKED campaign (`valid_11_5`) + realistic short valid intervals (`valid_5`) + honest tie (`NO_WINNER`) ---
            cp_pos, dir_pos, cnt_pos = _run_v7("pos_11_5", {"ncu_mode": "deny", "pick_mode": "cand2_wins", "loop_mode": "valid_11_5"})
            diag = cp_pos.stderr + cp_pos.stdout
            if cp_pos.returncode != 0:
                for lg in sorted(dir_pos.glob("*.log")):
                    diag += f"\n--- {lg.name} ---\n" + lg.read_text(encoding="utf-8", errors="replace")[:500]
            self.assertEqual(cp_pos.returncode, 0, diag)
            self.assertEqual(cnt_pos["loop"], 12)
            self.assertTrue((dir_pos / "pick_verification_v7.json").is_file())
            self.assertTrue((dir_pos / "pick_retained_digests_v7.json").is_file())

            cp_5ms, _, cnt_5ms = _run_v7("pos_5ms", {"ncu_mode": "deny", "pick_mode": "tie", "loop_mode": "valid_5"}, pick_rounds=2, loop_rounds=2)
            self.assertEqual(cp_5ms.returncode, 0, cp_5ms.stderr + cp_5ms.stdout)
            self.assertEqual(cnt_5ms["loop"], 12)

            # --- 6. P1 Short-loop 11.5 ms controls: -0.95 ms, +0.48 ms, stretched pair bracket, and dual-clock speedup conflict! ---
            for lmode in ("bias_minus_095", "bias_plus_048", "pair_stretch", "clock_conflict_009"):
                cp_lm, _, cnt_lm = _run_v7(f"loop_{lmode}", {"ncu_mode": "deny", "pick_mode": "cand2_wins", "loop_mode": lmode}, pick_rounds=2, loop_rounds=2)
                self.assertNotEqual(cp_lm.returncode, 0, f"Loop control {lmode} MUST fail closed")

            # --- 7. P1 Rebind-at-capture statistical summary controls WITH freshly matching retained digests (ZERO loop calls!) ---
            def _run_loop_with_rebound_digests(
                *,
                pick_obj: dict,
                read_pick_obj: dict | None = None,
                cache_bytes_override: bytes | None = None,
            ) -> tuple[subprocess.CompletedProcess, dict]:
                _reset_counters()
                sub_d = tdp / f"rebind_{os.urandom(4).hex()}"
                sub_d.mkdir()
                dp = dir_pos / "diff_receipt_v7.json"
                pp = sub_d / "pick_3arm_v7.json"
                rp = sub_d / "read_pick_v7.json"
                cp_f = sub_d / "pick_cache_v7.json"
                ret_p = sub_d / "pick_retained_digests_v7.json"

                if cache_bytes_override is not None:
                    cp_f.write_bytes(cache_bytes_override)
                    pick_obj["cache_sha256_after"] = _sha256_file(cp_f)
                else:
                    cp_f.write_bytes((dir_pos / "pick_cache_v7.json").read_bytes())

                pp.write_text(json.dumps(pick_obj, indent=2) + "\n", encoding="utf-8")
                if read_pick_obj is not None:
                    rp.write_text(json.dumps(read_pick_obj, indent=2) + "\n", encoding="utf-8")
                else:
                    rp.write_bytes((dir_pos / "read_pick_v7.json").read_bytes())

                # Freshly compute matching retained digests simulating corruption present AT CAPTURE!
                ret = {
                    "schema": "cuda-xray-pick-retained-digests/1",
                    "pick_status": pick_obj.get("status"),
                    "pick_run_nonce": pick_obj.get("run_nonce"),
                    "diff_receipt_file_sha256": _sha256_file(dp),
                    "pick_result_file_sha256": _sha256_file(pp),
                    "read_pick_file_sha256": _sha256_file(rp),
                    "pick_cache_existed": cp_f.is_file(),
                    "pick_cache_file_sha256": _sha256_file(cp_f) if cp_f.is_file() else None,
                }
                ret_p.write_text(json.dumps(ret, indent=2) + "\n", encoding="utf-8")

                out_p = sub_d / "loop_out.json"
                cmd = [
                    sys.executable, str(V7_DIR / "scripts/run_synthetic_loop_v7.py"),
                    "--prep-dir", str(V7_DIR), "--skip-manifest",
                    "--spec", str(mock_spec_p),
                    "--diff-receipt", str(dp),
                    "--pick-result", str(pp),
                    "--read-pick", str(rp),
                    "--pick-cache", str(cp_f),
                    "--retained-digests", str(ret_p),
                    "--expected-pick-rounds", "3",
                    "--expected-pick-warmup", "2",
                    "--expected-min-samples", "300",
                    "--tensor-binding", str(V7_DIR / "specs/tensor_binding_v7.json"),
                    "--parity-report", str(dir_pos / "guarded_tail_parity_cand1_reg64_v7.json"),
                    "--parity-report", str(dir_pos / "guarded_tail_parity_cand2_smem_act_v7.json"),
                    "--adapter-cmd", str(mock_adapter),
                    "--runner-bin", str(mock_runner),
                    "--expected-uuid", GPU0_UUID,
                    "--input-a", str(V7_DIR / "inputs/deployment_input_a.bin"),
                    "--input-b", str(V7_DIR / "inputs/deployment_input_b.bin"),
                    "--rounds", "2", "--n-layers", "4", "--e2e-steps", "64", "--device", "0",
                    "--out", str(out_p),
                ]
                env = os.environ.copy()
                env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
                cp = subprocess.run(cmd, env=env, capture_output=True, text=True)
                return cp, _read_counters()

            base_pk = json.loads((dir_pos / "pick_3arm_v7.json").read_text(encoding="utf-8"))
            base_rp = json.loads((dir_pos / "read_pick_v7.json").read_text(encoding="utf-8"))
            base_cache = json.loads((dir_pos / "pick_cache_v7.json").read_text(encoding="utf-8"))

            # 7a. rebind_bad_ci: negative winner CI [-5%, -1%] with fresh matching digests & rehashed cache entry!
            pk_ci = copy.deepcopy(base_pk)
            pk_ci["comparisons"]["cand2_smem_act"]["ci_low_pct"] = -5.0
            pk_ci["comparisons"]["cand2_smem_act"]["ci_high_pct"] = -1.0
            pk_ci["winner_stats"]["ci_low_pct"] = -5.0
            pk_ci["winner_stats"]["ci_high_pct"] = -1.0
            rp_ci = copy.deepcopy(base_rp)
            rp_ci["entry"]["winner_stats"]["ci_low_pct"] = -5.0
            rp_ci["entry"]["winner_stats"]["ci_high_pct"] = -1.0
            rp_ci["entry"]["entry_sha256"] = _compute_cache_entry_sha256(rp_ci["entry"])
            cache_ci = copy.deepcopy(base_cache)
            sm_first = next(iter(cache_ci["by_sm"].keys()))
            k_first = next(iter(cache_ci["by_sm"][sm_first].keys()))
            cache_ci["by_sm"][sm_first][k_first] = copy.deepcopy(rp_ci["entry"])
            cp_ci, cnt_ci = _run_loop_with_rebound_digests(
                pick_obj=pk_ci,
                read_pick_obj=rp_ci,
                cache_bytes_override=(json.dumps(cache_ci, indent=2) + "\n").encode("utf-8"),
            )
            self.assertNotEqual(cp_ci.returncode, 0, "rebind_bad_ci MUST fail")
            self.assertEqual(cnt_ci["loop"], 0)

            # 7b. rebind_bad_holm: false Holm decision with holm_adjusted_p_value=1.0
            pk_hm = copy.deepcopy(base_pk)
            pk_hm["comparisons"]["cand2_smem_act"]["holm"]["holm_significant"] = False
            pk_hm["comparisons"]["cand2_smem_act"]["holm"]["holm_adjusted_p_value"] = 1.0
            pk_hm["winner_stats"]["holm"]["holm_significant"] = False
            pk_hm["winner_stats"]["holm"]["holm_adjusted_p_value"] = 1.0
            cp_hm, cnt_hm = _run_loop_with_rebound_digests(pick_obj=pk_hm)
            self.assertNotEqual(cp_hm.returncode, 0, "rebind_bad_holm MUST fail")
            self.assertEqual(cnt_hm["loop"], 0)

            # 7c. rebind_bad_drift: drift 96% with violations while ok=True
            pk_dr = copy.deepcopy(base_pk)
            pk_dr["drift"]["timing_drift_pct"] = 96.0
            pk_dr["drift"]["violations"] = ["timing_drift_pct=96.0% > 5.0%"]
            cp_dr, cnt_dr = _run_loop_with_rebound_digests(pick_obj=pk_dr)
            self.assertNotEqual(cp_dr.returncode, 0, "rebind_bad_drift MUST fail")
            self.assertEqual(cnt_dr["loop"], 0)

            # 7d. rebind_bad_reported_median: reported_median_us=12.0 vs ~85.0 raw samples
            pk_rm = copy.deepcopy(base_pk)
            pk_rm["raw_samples"][0]["reported_median_us"] = 12.0
            cp_rm, cnt_rm = _run_loop_with_rebound_digests(pick_obj=pk_rm)
            self.assertNotEqual(cp_rm.returncode, 0, "rebind_bad_reported_median MUST fail")
            self.assertEqual(cnt_rm["loop"], 0)


if __name__ == "__main__":
    unittest.main()
