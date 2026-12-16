"""Permanent adversarial regression tests for adversarial recheck #12 findings (689a2306).

Covers P0 and P1 together with representation invariance and real offline CUDA analysis:
  - P0: Competing overload reported under a direct or two-link chained proven alias in EITHER row order
        must NEVER disappear from bare shorthand (`foo`) decisions (4/4 exact reproduction cases + full
        3x3x2 representation-invariance matrix substituting mangled, direct, and chained spellings for
        either or both competing overloads across profile, analysis, and dossier).
  - P1: All 12/12 ambiguous `world-model add --target foo` writes across profile, analysis fixture, and
        resulting dossier exit 2 with byte-for-byte identical contents and unchanged nanosecond mtime.
  - Real offline CUDA analysis (`nvcc` + `cuda-xray analyze`, zero GPU): competing-alias `.cu`
        (`foo(int*)` + `extern "C" flt_name` / `flt_chain`) and two-full-signature `.cu` refuse bare `foo`
        without mutation, while one-signature (+ unrelated) and exact-signature controls persist cleanly.
  - Positive controls: single viable overload (mangled, direct alias, chained alias), unrelated-name rows,
        exact signatures, and valid profile/analysis/dossier adds.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from cuda_xray.toolchain import discover_cuda_tool

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"


def _cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [str(WRAPPER), *args],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
        env=env,
    )


def _import_ncu_csv(td: Path, stem: str, rows: list[tuple[str, float]]) -> Path:
    hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
    csv_p = td / f"{stem}.csv"
    prof_p = td / f"{stem}.json"
    lines = [hdr] + [
        f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{sol}\n'
        for i, (k, sol) in enumerate(rows)
    ]
    csv_p.write_text("".join(lines), encoding="utf-8")
    p = _cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)])
    assert p.returncode == 0, p.stderr or p.stdout
    return prof_p


def _write_analysis_fixture(td: Path, stem: str, kernel_names: list[str]) -> Path:
    path = td / f"{stem}_analysis.json"
    payload = {
        "schema": "cuda-xray-analyze/1",
        "ok": True,
        "arch": "sm_120a",
        "kernels": [
            {
                "kernel": kn,
                "short_name": kn,
                "registers": 32,
                "smem_bytes": 0,
                "bar_sync_count": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "stack_bytes": 0,
                "instructions": {"source": "sass", "total_instructions": 32},
                "occupancy": {"theoretical_occupancy_pct": 100.0, "active_blocks_per_sm": 6},
                "heuristics": [],
                "fp8_nvfp4_isa_notes": [],
            }
            for kn in kernel_names
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _seed_wm_with_direct_and_chained_aliases(wm_p: Path) -> None:
    """Seed KEEP on foo(int*) and 2 REJECTs on foo(float*) with both direct and two-link chained aliases."""
    # KEEP on foo(int*) + direct (`int_name`) + two-link chained (`int_chain -> int_mid -> foo(int*)`)
    assert (
        _cli([
            "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
            "--id", "k_int", "--kind", "structural", "--hypothesis", "keep_int", "--status", "KEEP",
        ]).returncode
        == 0
    )
    # Two REJECTs on foo(float*) + direct (`flt_name`) + two-link chained (`flt_chain -> flt_mid -> foo(float*)`)
    for aid in ("r_flt_1", "r_flt_2"):
        assert (
            _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo(float*)",
                "--id", aid, "--kind", "structural", "--hypothesis", f"fail_{aid}", "--status", "REJECT",
            ]).returncode
            == 0
        )
    # Persist proven direct & two-link chained alias mappings cleanly in proven_alias_map
    data = json.loads(wm_p.read_text(encoding="utf-8"))
    data["proven_alias_map"] = {
        "int_name": ["foo(int*)"],
        "int_mid": ["foo(int*)"],
        "int_chain": ["int_mid"],
        "flt_name": ["foo(float*)"],
        "flt_mid": ["foo(float*)"],
        "flt_chain": ["flt_mid"],
    }
    wm_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class TestRecheck12_SourceRowFirstResolutionAndRepresentationInvariance(unittest.TestCase):
    """P0 + P1: Resolve every source row before narrowing shorthand; representation invariance & real CUDA analysis."""

    def test_p0_and_p1_exact_4_cases_12_writes_and_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm.json"
            _seed_wm_with_direct_and_chained_aliases(wm_p)
            before_bytes = wm_p.read_bytes()
            before_mtime = wm_p.stat().st_mtime_ns

            # Baseline two-full-signature control MUST block bare `foo`
            prof_full = _import_ncu_csv(td_p, "ctrl_full", [("_Z3fooPi", 30.0), ("_Z3fooPf", 95.0)])
            p_full_bare = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_full), "--world-model", str(wm_p), "--json",
            ])
            self.assertEqual(p_full_bare.returncode, 3)
            self.assertEqual(json.loads(p_full_bare.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Exact 4/4 reproduction cases (direct & two-link chained alias for foo(float*), both row orders)
            cases = [
                ("direct_0", [("_Z3fooPi", 30.0), ("flt_name", 95.0)], "flt_name"),
                ("direct_1", [("flt_name", 95.0), ("_Z3fooPi", 30.0)], "flt_name"),
                ("chain_0", [("_Z3fooPi", 30.0), ("flt_chain", 95.0)], "flt_chain"),
                ("chain_1", [("flt_chain", 95.0), ("_Z3fooPi", 30.0)], "flt_chain"),
            ]
            refused_writes = 0
            for tag, rows, alias_q in cases:
                prof_p = _import_ncu_csv(td_p, tag, rows)
                ana_p = _write_analysis_fixture(td_p, tag, [r[0] for r in rows])
                dos_p = td_p / f"{tag}_bare_dossier.json"

                # P0: Bare `foo` query MUST block as BLOCK_AMBIGUOUS_KERNEL (never authorize foo(int*) at 30%!)
                p_bare = _cli([
                    "dossier", "--kernel", "foo", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p),
                    "--json-out", str(dos_p), "--json",
                ])
                self.assertEqual(p_bare.returncode, 3, f"{tag} bare foo must block: {p_bare.stdout}")
                out_bare = json.loads(p_bare.stdout)
                self.assertEqual(out_bare["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
                self.assertFalse(out_bare["authorized"])

                # Same profile queried by alias (`flt_name` / `flt_chain`) resolves to foo(float*) and stops at 2!
                p_al = _cli([
                    "dossier", "--kernel", alias_q, "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_al.returncode, 3, f"{tag} alias query {alias_q}: {p_al.stdout}")
                out_al = json.loads(p_al.stdout)
                self.assertEqual(out_al["canonical_kernel"], "foo(float*)")
                self.assertEqual(out_al["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
                self.assertEqual(out_al["gate"]["failed_structural_attempts"], 2)

                # Exact full-signature controls on the SAME profile: foo(int*) PASSES, foo(float*) STOPS at 2!
                p_ex_int = _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_ex_int.returncode, 0, f"{tag} exact foo(int*) failed: {p_ex_int.stdout}")
                self.assertEqual(json.loads(p_ex_int.stdout)["canonical_kernel"], "foo(int*)")

                p_ex_flt = _cli([
                    "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_ex_flt.returncode, 3, f"{tag} exact foo(float*) failed: {p_ex_flt.stdout}")
                out_ef = json.loads(p_ex_flt.stdout)
                self.assertEqual(out_ef["canonical_kernel"], "foo(float*)")
                self.assertEqual(out_ef["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

                # P1: ALL 3 adds per case (profile, analysis, resulting dossier) = 12/12 MUST exit 2 without mutation!
                for src_lbl, src_flag, src_path in (
                    ("profile", "--profile-json", prof_p),
                    ("analysis", "--analysis-json", ana_p),
                    ("dossier", "--dossier-json", dos_p),
                ):
                    p_add = _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", "foo",
                        src_flag, str(src_path), "--id", f"bad_{tag}_{src_lbl}",
                        "--kind", "structural", "--hypothesis", "must_not_write", "--status", "REJECT",
                    ])
                    self.assertEqual(p_add.returncode, 2, f"{tag}/{src_lbl} add must exit 2: {p_add.stdout} {p_add.stderr}")
                    self.assertEqual(wm_p.read_bytes(), before_bytes, f"{tag}/{src_lbl} mutated world_model bytes!")
                    self.assertEqual(wm_p.stat().st_mtime_ns, before_mtime, f"{tag}/{src_lbl} changed world_model mtime!")
                    refused_writes += 1

            self.assertEqual(refused_writes, 12)

            # Clean controls: single viable overload (mangled, direct alias, chained alias) + unrelated-name row!
            for ctrl_tag, ctrl_rows in (
                ("single_mangled", [("_Z3fooPi", 30.0)]),
                ("single_direct_alias", [("int_name", 30.0)]),
                ("single_chained_alias", [("int_chain", 30.0)]),
                ("unrelated_with_mangled", [("_Z3fooPi", 30.0), ("unrelated_kernel", 95.0)]),
                ("unrelated_with_alias", [("int_chain", 30.0), ("unrelated_kernel", 95.0)]),
            ):
                prof_c = _import_ncu_csv(td_p, ctrl_tag, ctrl_rows)
                p_c = _cli([
                    "dossier", "--kernel", "foo", "--arch", "sm_120a",
                    "--profile-json", str(prof_c), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_c.returncode, 0, f"positive control {ctrl_tag} failed: {p_c.stdout}")
                out_c = json.loads(p_c.stdout)
                self.assertEqual(out_c["canonical_kernel"], "foo(int*)")
                self.assertEqual(out_c["gate"]["failed_structural_attempts"], 0)

            # Valid add via single-overload profile + exact-signature add via ambiguous profile both persist cleanly!
            prof_single_ok = _import_ncu_csv(td_p, "valid_add_single", [("int_name", 30.0)])
            p_ok1 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                "--profile-json", str(prof_single_ok), "--id", "ok_short",
                "--kind", "structural", "--hypothesis", "valid_short", "--status", "KEEP",
            ])
            self.assertEqual(p_ok1.returncode, 0, p_ok1.stderr or p_ok1.stdout)
            self.assertEqual(json.loads(p_ok1.stdout)["canonical_target"], "foo(int*)")

            prof_amb_ok = _import_ncu_csv(td_p, "valid_add_exact", [("flt_chain", 95.0), ("int_chain", 30.0)])
            p_ok2 = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                "--profile-json", str(prof_amb_ok), "--id", "ok_exact",
                "--kind", "structural", "--hypothesis", "valid_exact", "--status", "KEEP",
            ])
            self.assertEqual(p_ok2.returncode, 0, p_ok2.stderr or p_ok2.stdout)
            self.assertEqual(json.loads(p_ok2.stdout)["canonical_target"], "foo(int*)")

    def test_representation_invariance_matrix_either_or_both_overloads_both_orders(self) -> None:
        """Substitute mangled, direct alias, and chained alias for EITHER or BOTH competing overloads in EITHER order."""
        int_reps = ("_Z3fooPi", "int_name", "int_chain")
        flt_reps = ("_Z3fooPf", "flt_name", "flt_chain")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_inv.json"
            _seed_wm_with_direct_and_chained_aliases(wm_p)
            before_bytes = wm_p.read_bytes()
            before_mtime = wm_p.stat().st_mtime_ns

            checked_pairs = 0
            for i_rep in int_reps:
                for f_rep in flt_reps:
                    for ord_idx, rows in enumerate([[(i_rep, 30.0), (f_rep, 95.0)], [(f_rep, 95.0), (i_rep, 30.0)]]):
                        checked_pairs += 1
                        tag = f"inv_{checked_pairs}_{ord_idx}"
                        prof_p = _import_ncu_csv(td_p, tag, rows)
                        ana_p = _write_analysis_fixture(td_p, tag, [r[0] for r in rows])
                        dos_p = td_p / f"{tag}_dos.json"

                        # 1. Bare `foo` dossier MUST block identically across ALL 18 representations!
                        p_d = _cli([
                            "dossier", "--kernel", "foo", "--arch", "sm_120a",
                            "--profile-json", str(prof_p), "--world-model", str(wm_p),
                            "--json-out", str(dos_p), "--json",
                        ])
                        self.assertEqual(p_d.returncode, 3, f"{rows} bare foo must block: {p_d.stdout}")
                        self.assertEqual(json.loads(p_d.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                        # 2. Ambiguous `world-model add --target foo` across profile, analysis, and dossier MUST exit 2 without mutation!
                        for src_lbl, src_flag, src_path in (
                            ("profile", "--profile-json", prof_p),
                            ("analysis", "--analysis-json", ana_p),
                            ("dossier", "--dossier-json", dos_p),
                        ):
                            p_w = _cli([
                                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                                src_flag, str(src_path), "--id", f"w_{tag}_{src_lbl}",
                                "--kind", "structural", "--hypothesis", "no_write", "--status", "REJECT",
                            ])
                            self.assertEqual(p_w.returncode, 2, f"{rows}/{src_lbl} must exit 2: {p_w.stdout} {p_w.stderr}")
                            self.assertEqual(wm_p.read_bytes(), before_bytes)
                            self.assertEqual(wm_p.stat().st_mtime_ns, before_mtime)

            self.assertEqual(checked_pairs, 18)

            # Spot-check both-aliased pair `[int_chain (30%), flt_chain (95%)]` under exact & alias queries:
            prof_both = _import_ncu_csv(td_p, "both_chained", [("int_chain", 30.0), ("flt_chain", 95.0)])
            for q_int in ("foo(int*)", "_Z3fooPi", "int_name", "int_chain"):
                p_qi = _cli([
                    "dossier", "--kernel", q_int, "--arch", "sm_120a",
                    "--profile-json", str(prof_both), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_qi.returncode, 0, f"both_chained query {q_int} failed: {p_qi.stdout}")
                self.assertEqual(json.loads(p_qi.stdout)["canonical_kernel"], "foo(int*)")
            for q_flt in ("foo(float*)", "_Z3fooPf", "flt_name", "flt_chain"):
                p_qf = _cli([
                    "dossier", "--kernel", q_flt, "--arch", "sm_120a",
                    "--profile-json", str(prof_both), "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_qf.returncode, 3, f"both_chained query {q_flt} failed: {p_qf.stdout}")
                out_qf = json.loads(p_qf.stdout)
                self.assertEqual(out_qf["canonical_kernel"], "foo(float*)")
                self.assertEqual(out_qf["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

    def test_real_offline_cuda_analysis_competing_alias_and_controls(self) -> None:
        """Real offline nvcc + cuda-xray analyze (zero GPU): competing alias, two-full-sig, and one-sig controls."""
        if not discover_cuda_tool("nvcc"):
            self.skipTest("nvcc not available")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_real.json"
            _seed_wm_with_direct_and_chained_aliases(wm_p)
            before_bytes = wm_p.read_bytes()
            before_mtime = wm_p.stat().st_mtime_ns

            # 1. Real CUDA file with foo(int*) + competing proven alias `flt_name` (and chained `flt_chain`)
            cu_direct = td_p / "competing_direct.cu"
            cu_direct.write_text(
                '__global__ void foo(int* x) { int i = threadIdx.x; x[i] += 1; }\n'
                'extern "C" __global__ void flt_name(float* x) { int i = threadIdx.x; x[i] *= 2.0f; }\n',
                encoding="utf-8",
            )
            ana_direct = td_p / "ana_direct.json"
            self.assertEqual(
                _cli(["analyze", str(cu_direct), "--arch", "sm_120a", "--out", str(ana_direct)]).returncode,
                0,
            )

            cu_chain = td_p / "competing_chain.cu"
            cu_chain.write_text(
                '__global__ void foo(int* x) { int i = threadIdx.x; x[i] += 1; }\n'
                'extern "C" __global__ void flt_chain(float* x) { int i = threadIdx.x; x[i] *= 2.0f; }\n',
                encoding="utf-8",
            )
            ana_chain = td_p / "ana_chain.json"
            self.assertEqual(
                _cli(["analyze", str(cu_chain), "--arch", "sm_120a", "--out", str(ana_chain)]).returncode,
                0,
            )

            # 2. Real CUDA two-full-signature control: foo(int*) + foo(float*)
            cu_two = td_p / "two_full.cu"
            cu_two.write_text(
                '__global__ void foo(int* x) { int i = threadIdx.x; x[i] += 1; }\n'
                '__global__ void foo(float* x) { int i = threadIdx.x; x[i] *= 2.0f; }\n',
                encoding="utf-8",
            )
            ana_two = td_p / "ana_two.json"
            self.assertEqual(
                _cli(["analyze", str(cu_two), "--arch", "sm_120a", "--out", str(ana_two)]).returncode,
                0,
            )

            # 3. Real CUDA one-signature (+ unrelated) control: foo(int*) + unrelated_helper
            cu_one = td_p / "one_sig.cu"
            cu_one.write_text(
                '__global__ void foo(int* x) { int i = threadIdx.x; x[i] += 1; }\n'
                'extern "C" __global__ void unrelated_helper(float* x) { int i = threadIdx.x; x[i] += 3.0f; }\n',
                encoding="utf-8",
            )
            ana_one = td_p / "ana_one.json"
            self.assertEqual(
                _cli(["analyze", str(cu_one), "--arch", "sm_120a", "--out", str(ana_one)]).returncode,
                0,
            )

            # ALL THREE ambiguous real CUDA analyses MUST block dossier AND refuse bare `foo` add with exit 2 & zero mutation!
            for tag, ana_p in (("direct_alias", ana_direct), ("chained_alias", ana_chain), ("two_full", ana_two)):
                p_dos = _cli([
                    "dossier", "--kernel", "foo", "--arch", "sm_120a",
                    "--analysis-json", str(ana_p), "--sol-bw-pct", "30",
                    "--world-model", str(wm_p), "--json",
                ])
                self.assertEqual(p_dos.returncode, 3, f"real {tag} dossier must block: {p_dos.stdout}")
                self.assertEqual(json.loads(p_dos.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                p_add = _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo",
                    "--analysis-json", str(ana_p), "--id", f"real_bad_{tag}",
                    "--kind", "structural", "--hypothesis", "must_refuse", "--status", "REJECT",
                ])
                self.assertEqual(p_add.returncode, 2, f"real {tag} add must exit 2: {p_add.stdout} {p_add.stderr}")
                self.assertEqual(wm_p.read_bytes(), before_bytes)
                self.assertEqual(wm_p.stat().st_mtime_ns, before_mtime)

            # Exact-signature add on competing-alias real CUDA analysis MUST persist cleanly to foo(int*)!
            p_ex_add = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                "--analysis-json", str(ana_direct), "--id", "real_exact_ok",
                "--kind", "structural", "--hypothesis", "exact_ok", "--status", "KEEP",
            ])
            self.assertEqual(p_ex_add.returncode, 0, p_ex_add.stderr or p_ex_add.stdout)
            self.assertEqual(json.loads(p_ex_add.stdout)["canonical_target"], "foo(int*)")

            # One-signature (+ unrelated) real CUDA analysis MUST allow bare `foo` add and bind cleanly to foo(int*)!
            p_one_add = _cli([
                "world-model", "add", "--file", str(wm_p), "--target", "foo",
                "--analysis-json", str(ana_one), "--id", "real_one_ok",
                "--kind", "structural", "--hypothesis", "one_ok", "--status", "KEEP",
            ])
            self.assertEqual(p_one_add.returncode, 0, p_one_add.stderr or p_one_add.stdout)
            self.assertEqual(json.loads(p_one_add.stdout)["canonical_target"], "foo(int*)")


if __name__ == "__main__":
    unittest.main()
