"""CPU-only portability and v3 receipt regression tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cuda_xray.arch_check import (
    check_arch_portability, compute_hardware_shifts, inspect_cuda_artifact,
    inspect_host_elf, normalize_host_isa, verify_receipt_for_target,
)
from cuda_xray.diff_tester import compute_receipt_sha256, run_diff_test, verify_diff_receipt
from cuda_xray.pick import _compute_cache_entry_sha256, read_pick, run_pick
from test_adversarial_recheck1 import _good_bench_slot, _make_recheck_spec, _write_affirmative_runner
from test_diff_pick_stats import _good_exec, _make_spec


def codes(result):
    return {f["code"] for f in result["findings"]}


def ptx(arch, symbol="A"):
    return f".version 9.1\n.target {arch}\n.visible .entry {symbol}() {{ ret; }}\n"


def elf(machine):
    return b"\x7fELF\x02\x01" + bytes(12) + machine.to_bytes(2, "little")


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Images(Workspace):
    def check(self, arch, target, **kwargs):
        path = self.root / "probe.ptx"
        path.write_text(ptx(arch))
        return check_arch_portability(input_path=path, target_arch=target, **kwargs)

    def test_base_forward(self):
        result = self.check("sm_120", "sm_121a")
        self.assertEqual(result["exit_code"], 0)
        self.assertFalse(result["runtime_verified"])
        self.assertTrue(result["requires_target_reverification"])
        self.assertEqual(result["images"][0]["entries"], ["A"])

    def test_downgrade(self):
        self.assertIn("ARCH_DOWNGRADE_INCOMPATIBLE", codes(self.check("sm_121", "sm_120f")))

    def test_accelerated_to_base(self):
        # sm_121a runs natively on sm_121 (gb10) and sm_120a on sm_120 (RTX PRO 6000 / 5090 / 4500)
        self.assertTrue(self.check("sm_121a", "sm_121")["ok"])
        self.assertTrue(self.check("sm_120a", "sm_120")["ok"])
        # Cross-minor accelerated still fails closed with ARCH_ACCEL_INCOMPATIBLE
        self.assertIn("ARCH_ACCEL_INCOMPATIBLE", codes(self.check("sm_121a", "sm_120")))
        self.assertIn("ARCH_ACCEL_INCOMPATIBLE", codes(self.check("sm_120a", "sm_121")))

    def test_accelerated_cross(self):
        self.assertEqual(self.check("sm_120a", "sm_121a")["exit_code"], 2)

    def test_family(self):
        result = self.check("sm_120f", "sm_121a")
        self.assertTrue(result["portable"])
        self.assertIn("FAMILY_PTX_DETECTED", codes(result))
        self.assertEqual(result["images"][0]["target"], "sm_120f")

    def test_missing_entry(self):
        self.assertIn("ENTRY_NOT_FOUND", codes(self.check("sm_120", "sm_120", entry="B")))

    def test_unknown_ptx_version(self):
        path = self.root / "probe.ptx"
        path.write_text(ptx("sm_120").replace("9.1", "99.0"))
        self.assertFalse(check_arch_portability(input_path=path, target_arch="sm_120")["ok"])

    def fat(self, entry=None, sm="120a", **kwargs):
        path = self.root / "renamed"
        path.write_bytes(elf(190) + bytes(28) + (0x6007802).to_bytes(4, "little"))
        def run(cmd):
            outputs = {"-lelf": "ELF file 1: a.cubin\nPTX file 1: b.ptx",
                       "--dump-elf": f"64-bit ELF: sm={sm}, flags=0x6007802\n .text.A\n",
                       "-ptx": "// .entry A()\n" + ptx("sm_120", "B")}
            return 0, outputs[cmd[1]], ""
        return check_arch_portability(input_path=path, entry=entry, target_arch="sm_121a",
                                      run_fn=run, **kwargs)

    def test_isolated_cubin(self):
        self.assertIn("ARCH_ACCEL_INCOMPATIBLE", codes(self.fat("A")))

    def test_isolated_ptx(self):
        self.assertTrue(self.fat("B")["ok"])

    def test_all_entries(self):
        self.assertFalse(self.fat()["portable"])

    def test_minor_cubin(self):
        self.assertIn("CUBIN_MINOR_MISMATCH_RECOMPILE", codes(self.fat(sm="120")))

    def test_family_build_metadata(self):
        result = self.fat(sm="120", source_arch="sm_120f")
        self.assertIn("FAMILY_PROVENANCE_UNVERIFIED", codes(result))

    def test_flags_alone(self):
        path = self.root / "probe.cubin"
        path.write_bytes(elf(190))
        result = check_arch_portability(input_path=path, target_arch="sm_121a",
            run_fn=lambda cmd: (0, "flags=0x6007802", ""))
        self.assertFalse(result["ok"])

    def test_host_header(self):
        path = self.root / "runner"
        for number, name in ((62, "x86_64"), (183, "aarch64"), (190, "cuda_cubin")):
            path.write_bytes(elf(number))
            self.assertEqual(inspect_host_elf(path)["host_isa"], name)
        path.write_bytes(elf(62)[:19])
        self.assertFalse(inspect_host_elf(path)["ok"])

    def test_host_mismatch_even_with_valid_image(self):
        path = self.root / "plugin.so"
        path.write_bytes(elf(62))
        result = check_arch_portability(input_path=path, target_arch="sm_121a", target_host_isa="ARM64",
            run_fn=lambda cmd: (0, "sm=121a\n.text.A" if cmd[1] == "--dump-elf" else "", ""))
        self.assertEqual(codes(result), {"HOST_ISA_MISMATCH"})

    def test_host_aliases(self):
        self.assertEqual([normalize_host_isa(s) for s in ("AMD64", "arm64", "RISCV", None)],
                         ["x86_64", "aarch64", "riscv", None])

    def test_source_features(self):
        path = self.root / "probe.cu"
        path.write_text("#include <immintrin.h>\n__rdtsc(); sm_120a sm_121a tcgen05 mxf4nvf4 -march=native")
        self.assertEqual(len(inspect_cuda_artifact(path)["features"]), 6)
        result = check_arch_portability(input_path=path, target_host_isa="aarch64")
        self.assertIn("HOST_ISA_MISMATCH", codes(result))

    @unittest.skipUnless(all(shutil.which(x) for x in ("nvcc", "ptxas", "cuobjdump")), "CUDA tools absent")
    def test_cuda_131_matrix_and_cubins(self):
        def run(*cmd, check=True):
            return subprocess.run(cmd, cwd=self.root, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                                  check=check, capture_output=True, text=True)
        if "release 13.1," not in run("nvcc", "--version").stdout:
            self.skipTest("matrix pinned to CUDA 13.1")
        (self.root / "probe.cu").write_text('extern "C" __global__ void A() {}')
        targets = ["sm_120", "sm_120a", "sm_120f", "sm_121", "sm_121a"]
        ptxas_rows = ("11111", "01000", "11111", "00011", "00001")
        hw_run_rows = ("11111", "11000", "11111", "00011", "00011")
        for src, ptxas_row, hw_row in zip(targets, ptxas_rows, hw_run_rows):
            run("nvcc", "-arch=" + src, "-ptx", "probe.cu", "-o", "probe.ptx")
            for dst, ptxas_cell, hw_cell in zip(targets, ptxas_row, hw_row):
                with self.subTest(src=src, dst=dst):
                    built = run("ptxas", "-arch=" + dst, "probe.ptx", "-o", "probe.cubin", check=False)
                    self.assertEqual(built.returncode == 0, ptxas_cell == "1", built.stderr)
                    result = check_arch_portability(input_path=self.root / "probe.ptx", entry="A", target_arch=dst)
                    self.assertEqual(result["ok"], hw_cell == "1", result)
                    self.assertFalse(result["runtime_verified"])
            if src.startswith("sm_120"):
                run("nvcc", "-arch=" + src, "-cubin", "probe.cu", "-o", "probe.cubin")
                binary = self.root / "probe.cubin"
                self.assertEqual(int.from_bytes(binary.read_bytes()[48:52], "little"), 0x6007802)
                if src == "sm_120a":
                    self.assertIn("ARCH_ACCEL_INCOMPATIBLE", codes(check_arch_portability(
                        input_path=binary, target_arch="sm_121a", entry="A")))
        run("nvcc", "-arch=sm_120a", "-c", "probe.cu", "-o", "probe.o")
        result = check_arch_portability(input_path=self.root / "probe.o", entry="A", target_arch="sm_121a")
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(result["images"]), 3)


class Hardware(unittest.TestCase):
    def shifts(self, **kwargs):
        return compute_hardware_shifts("rtx_5090", "gb10", **kwargs)

    def test_ratios(self):
        shifts = self.shifts()
        self.assertAlmostEqual(shifts["ridge_point_multiplier"], (1792 / 170) / (273 / 48))
        self.assertEqual(shifts["l2_capacity_ratio"], 0.25)
        self.assertEqual(shifts["memory_model_shift"], "discrete_gddr7 -> unified_lpddr5x")
        self.assertEqual(codes(shifts), {"ROOFLINE_REGIME_FLIP", "L2_WORKING_SET_CLIFF", "UNIFIED_MEMORY_CONTENTION"})

    def test_arch_only(self):
        result = check_arch_portability(source_arch="sm_120a", target_arch="sm_121")
        self.assertIsNone(result["shifts"]["dram_bw_ratio"])
        self.assertIn("source.sm_count", result["unavailable_fields"])

    def test_192_ctas(self):
        wave = self.shifts(grid_ctas=192)["wave_quantization"]
        self.assertAlmostEqual(wave["source_eff_pct"], 19200 / 340)
        self.assertEqual(wave["target_eff_pct"], 100)

    def test_170_ctas(self):
        wave = self.shifts(grid_ctas=170)["wave_quantization"]
        self.assertEqual(wave["source_eff_pct"], 100)
        self.assertAlmostEqual(wave["target_eff_pct"], 17000 / 192)

    def test_zero_residency(self):
        self.assertIn("INFEASIBLE_LAUNCH_CONFIG", codes(self.shifts(resident_ctas_per_sm_target=0)))

    def test_smem_limit(self):
        self.assertNotIn("INFEASIBLE_LAUNCH_CONFIG", codes(self.shifts(dynamic_smem_bytes=101376)))
        result = check_arch_portability(target_arch="sm_121a", analyze_json={"dynamic_smem_bytes": 101377})
        self.assertFalse(result["ok"])

    def test_cgroup_budget(self):
        result = check_arch_portability(target_chip="gb10", mem_pressure={
            "cgroup_remaining_mib": 200, "flush_mib": 192, "workspace_mib": 32})
        self.assertFalse(result["ok"])

    def test_swap(self):
        self.assertFalse(check_arch_portability(target_chip="gb10", mem_pressure={"swap_in_bytes": 1})["ok"])


def rehash(receipt):
    receipt["receipt_sha256"] = receipt["receipt_digest"] = compute_receipt_sha256(receipt)


class Receipts(Workspace):
    def setUp(self):
        super().setUp()
        self.spec = _make_spec(self.root)
        self.spec["device"].update(host_isa="AMD64", chip="rtx_5090")
        self.target = dict(target_chip="rtx_5090", target_arch="sm_120a",
                           target_device_uuid=self.spec["device"]["device_uuid"], target_host_isa="x86_64")

    def diff(self):
        with patch("platform.machine", return_value="x86_64"):
            return run_diff_test(self.spec, exec_fn=_good_exec)

    def test_exact(self):
        receipt = self.diff()
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["canonical_manifest"]["device"]["host_isa"], "x86_64")
        self.assertEqual(verify_receipt_for_target(receipt, **self.target), [])

    def test_dossier(self):
        dossier = {"schema": "cuda-xray-dossier/1", "arch": "sm_120a", "chip": "rtx_5090",
                   "host_isa": "AMD64", "device_uuid": self.target["target_device_uuid"]}
        self.assertFalse(verify_receipt_for_target(dossier, **self.target))
        del dossier["host_isa"]
        self.assertEqual(verify_receipt_for_target(dossier, **self.target)[0]["code"],
                         "RECEIPT_TARGET_BINDING_MISSING")

    def test_cross_target(self):
        result = check_arch_portability(receipt_json=self.diff(), target_chip="gb10", target_arch="sm_121a",
                                        target_host_isa="arm64", target_device_uuid="other")
        self.assertIn("CROSS_ARCH_RECEIPT_REJECTED", codes(result))
        self.assertTrue(result["requires_target_reverification"])

    def test_declared_host_mismatch(self):
        self.spec["device"]["host_isa"] = "arm64"
        result = self.diff()
        self.assertFalse(result["ok"])
        self.assertIn("HOST_ISA_MISMATCH", str(result["errors"]))

    def test_declared_chip_mismatch(self):
        self.spec["device"]["chip"] = "gb10"
        self.assertFalse(self.diff()["eligible_for_pick"])

    def test_rehashed_host_mismatch(self):
        receipt = self.diff()
        receipt["observed_host_isa"] = "aarch64"
        rehash(receipt)
        self.assertFalse(verify_diff_receipt(receipt, spec=self.spec)[0])

    def test_legacy_diff(self):
        for key in ("host_isa", "chip"):
            del self.spec["device"][key]
        receipt = self.diff()
        del receipt["observed_host_isa"]
        rehash(receipt)
        self.assertTrue(verify_diff_receipt(receipt, spec=self.spec)[0])
        for arg in ({"expected_host_isa": "amd64"}, {"expected_chip": "rtx_5090"}):
            self.assertFalse(verify_diff_receipt(receipt, spec=self.spec, **arg)[0])

    def test_runner_overrides_platform(self):
        runner = _write_affirmative_runner(self.root / "runner.py")
        runner.write_text(runner.read_text().replace('print(json.dumps(rec))',
            'print(json.dumps(dict(rec, host_isa="ARM64", chip="rtx_5090")))'))
        spec = _make_recheck_spec(self.root, runner)
        with patch("platform.machine", return_value="x86_64"):
            receipt = run_diff_test(spec)
        self.assertTrue(receipt["ok"])
        self.assertEqual(receipt["observed_host_isa"], "aarch64")
        self.assertEqual(receipt["observed_chip"], "rtx_5090")


class Pick(Workspace):
    def setUp(self):
        super().setUp()
        machine = patch("platform.machine", return_value="amd64")
        machine.start()
        self.addCleanup(machine.stop)
        self.cache = self.root / "cache.json"
        self.spec = _make_recheck_spec(self.root, _write_affirmative_runner(self.root / "runner.py"))
        self.spec["device"].update(device_index=0, device_uuid="GPU-1ab00000-0000-0000-0000-000000000000")
        self.spec["device"]["chip"] = "rtx_5090"
        self.calls = []

    def bench(self, *args):
        self.calls.append(args[1])
        return _good_bench_slot(*args)

    def pick(self, **kwargs):
        receipt = run_diff_test(self.spec, exec_fn=_good_exec)
        self.assertTrue(receipt["ok"])
        return run_pick(self.spec, diff_receipt=receipt, rounds=2, cache_path=self.cache,
                        bench_fn=kwargs.pop("bench_fn", self.bench), **kwargs)

    def read(self, pick, **kwargs):
        return read_pick(spec_id=self.spec["id"], sm_arch="sm_120a", workload_digest=pick["workload_digest"],
                         expected_winner_sha256=pick["winner_binary_sha256"], spec=self.spec,
                         cache_path=self.cache, **kwargs)

    mismatches = ({"expected_host_isa": "aarch64"}, {"expected_chip": "gb10"},
                  {"expected_arch": "sm_121a"}, {"expected_arch": "sm_120"}, {"expected_device_uuid": "other"})

    def test_refused_before_warmup(self):
        self.cache.write_bytes(b"untouched")
        for kwargs in self.mismatches:
            self.assertFalse(self.pick(**kwargs)["ok"])
            self.assertEqual(self.calls, [])
            self.assertEqual(self.cache.read_bytes(), b"untouched")

    def test_read(self):
        pick = self.pick()
        self.assertTrue(pick["ok"], pick.get("errors"))
        self.assertEqual(pick["host_isa"], "x86_64")
        self.assertEqual(pick["chip"], "rtx_5090")
        original = self.cache.read_bytes()
        self.assertIsNotNone(self.read(pick, expected_host_isa="AMD64", expected_chip="rtx_5090"))
        for kwargs in self.mismatches:
            self.assertIsNone(self.read(pick, **kwargs))
            self.assertEqual(original, self.cache.read_bytes())

    def test_legacy_cache(self):
        pick = self.pick()
        cache = json.loads(self.cache.read_text())
        entry = next(iter(cache["by_sm"]["sm_120a"].values()))
        del entry["host_isa"], entry["chip"]
        self.assertEqual(entry["device"]["chip"], "rtx_5090")
        entry["entry_sha256"] = _compute_cache_entry_sha256(entry)
        self.cache.write_text(json.dumps(cache))
        self.assertIsNotNone(self.read(pick))
        self.assertIsNone(self.read(pick, expected_host_isa="amd64"))
        self.assertIsNone(self.read(pick, expected_chip="rtx_5090"))

    def test_swap_during_b(self):
        result = self.pick(mem_pressure_check=lambda: {"swap_in_pages": int("r0_s1_B" in self.calls)})
        self.assertFalse(result["ok"])
        self.assertIn("swap_in_pages", str(result["errors"]))
        self.assertFalse(self.cache.exists())

    def test_device_switch(self):
        def bench(*args):
            result = self.bench(*args)
            if args[1] == "r0_s1_B":
                result["device_uuid"] = "GPU-1ab00000-0000-0000-0000-000000000001"
            return result
        self.assertFalse(self.pick(bench_fn=bench)["ok"])
        self.assertEqual(self.calls[-1], "r0_s1_B")
        self.assertFalse(self.cache.exists())

    def test_isa_switch(self):
        def bench(*args):
            return dict(self.bench(*args), host_isa="arm64")
        self.assertFalse(self.pick(bench_fn=bench)["ok"])
        self.assertFalse(self.cache.exists())
