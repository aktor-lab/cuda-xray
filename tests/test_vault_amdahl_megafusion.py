"""Comprehensive offline CPU tests for Kernel Vault CLI, Amdahl E2E Gate, and Megakernel Detector.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU calls, Python 3.9+ compatible.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from cuda_xray import agent_workflow, cli, vault


REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_VAULT_FIELDS = (
    "id",
    "title",
    "source_kind",
    "engines",
    "ops",
    "arch_constraints",
    "patch_or_source_path",
    "symbol_signature",
    "preconditions",
    "anti_patterns",
    "donor_status",
    "measured_donor_gains",
)


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def _create_synthetic_seed_tree(root: Path) -> tuple[Path, Path, Path]:
    """Create synthetic read-only seed fixtures for all 3 vault sources."""
    exp_file = root / "experience.jsonl"
    exp_rows = [
        {
            "id": "usr-synth-gb10-moe-v8",
            "title": "GB10 sm_121a EXL3 MoE v8.u32 3-kt K5 with __launch_bounds__(256, 2)",
            "archs": ["sm_121a"],
            "bottlenecks": ["memory_bound"],
            "families": ["moe"],
            "tags": ["exl3", "v8_u32", "gb10"],
            "gain_pct": 38.3,
            "do": "Use 256-bit v8.u32 streaming and __launch_bounds__(256, 2) on sm_121a.",
            "avoid": "Do not force __launch_bounds__(256, 3) on GB10 CUDA 13.0 (spills 4-20 B).",
            "evidence": "Synthetic GB10 CUDA 13.0 receipt: +38.3% GRADUATED in hyperflare exl3_moe.cu.",
            "source": "user",
        },
        {
            "id": "usr-synth-rtx-tiled4-moe",
            "title": "RTX sm_120a EXL3 Stage-1 tiled4 exact-order cooperative SMEM (48 regs)",
            "archs": ["sm_120a"],
            "bottlenecks": ["memory_bound"],
            "families": ["moe"],
            "tags": ["exl3", "tiled4"],
            "gain_pct": 61.32,
            "do": "Use 48-reg M_TILE=4 cooperative SMEM on 188-SM sm_120a.",
            "avoid": "Do not widen Stage-1 to M_TILE=8 on 188-SM sm_120a.",
            "evidence": "GRADUATED +61.32% in hyperflare exl3_latent_moe_mixed.cu.",
            "source": "user",
        },
    ]
    exp_file.write_text("\n".join(json.dumps(r) for r in exp_rows) + "\n", encoding="utf-8")

    rosetta_dir = root / "rosetta"
    patch_dir = rosetta_dir / "draft_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    patch_file = patch_dir / "03_basalt_nvfp4_moe_final_tile_pdl.patch"
    patch_file.write_text(
        "diff --git a/src/kernels/cuda/nvfp4_grouped_mma.cuh b/src/kernels/cuda/nvfp4_grouped_mma.cuh\n"
        "--- a/src/kernels/cuda/nvfp4_grouped_mma.cuh\n"
        "+++ b/src/kernels/cuda/nvfp4_grouped_mma.cuh\n"
        "@@ -10,2 +10,3 @@ __global__ void nvfp4_grouped_moe_kernel()\n"
        "+    if (is_last_tile) pdl_launch_dependents();\n",
        encoding="utf-8",
    )
    (rosetta_dir / "ROSETTA_STONE.md").write_text(
        "| Patch | Target Repo | Apply | CPU Static / Unit Check | Spark CUDA 13.0 Spill Risk |\n"
        "|---|---|---|---|---|\n"
        "| `03_basalt_nvfp4_moe_final_tile_pdl.patch` | `basalt-lab` | PASS | max 125 regs, 0 B spills | **YES (sm_121a 125 regs >= 72)** |\n",
        encoding="utf-8",
    )
    tm = {
        "schema": "kernel-rosetta-stone/1",
        "toolchain_caveat": {
            "x86_64_static_nvcc": "CUDA 13.1 V13.1.115",
            "spark_gb10_runtime_nvcc": "CUDA 13.0 V13.0.88",
            "spill_skew_note": "x86_64 sm_120a host CUDA 13.1 static ptxas can report 0 spills where DGX Spark GB10 CUDA 13.0 spills 4-32 B at tight register cliffs.",
        },
        "transfers": [
            {
                "transfer_id": "XFER-05",
                "roi_rank": 5,
                "title": "Grouped NVFP4 MoE Final-Tile pdl_launch_dependents() Deferral",
                "category": "persistent_moe_pdl",
                "donor_engine": "Basalt",
                "donor_location": "basalt-lab/src/kernels/cuda/nvfp4_grouped_mma.cuh:10-40",
                "recipient_engine": "Basalt",
                "recipient_refs": ["basalt-lab/src/kernels/cuda/nvfp4_grouped_mma.cuh:10-40"],
                "sm_120a_applicable": True,
                "sm_121a_applicable": True,
                "arch_applicability": {
                    "sm_120a": "Prevents dependent CTAs from spinning across MoE tiles.",
                    "sm_121a": "Critical on 48-SM GB10.",
                },
                "numerical_parity_risk": "EXACT (0-ULP KL=0.0).",
                "bottleneck": "Premature PDL launch stalls active MoE CTAs.",
                "donor_measured_evidence": "Experience row 22 (+18.0% measured GPU gain, 0-ULP KL=0.0).",
                "experience_row_ids": ["usr-synth-gb10-moe-v8"],
                "draft_patch": "draft_patches/03_basalt_nvfp4_moe_final_tile_pdl.patch",
            },
            {
                "transfer_id": "XFER-03",
                "roi_rank": 3,
                "title": "Prefill Early Cancel StreamDrain RAII Sync Guard",
                "category": "correctness_sync_hygiene",
                "donor_engine": "Basalt",
                "donor_location": "basalt-lab/src/models/qwen4exp/prefill/run.cpp:1-20",
                "recipient_engine": "Basalt",
                "recipient_refs": [],
                "sm_120a_applicable": True,
                "sm_121a_applicable": True,
                "arch_applicability": {
                    "sm_120a": "Applicable.",
                    "sm_121a": "Applicable.",
                    "host_cpu": "Host C++ RAII guard.",
                },
                "numerical_parity_risk": "Correctness only.",
                "bottleneck": "Host-device stream drain on cancel.",
                "donor_measured_evidence": "Verified in prefill_cancel_sync_test (CPU unit test only).",
                "experience_row_ids": [],
                "draft_patch": None,
            },
        ],
    }
    (rosetta_dir / "transfer_matrix.json").write_text(json.dumps(tm, indent=2), encoding="utf-8")

    evo_dir = root / "evo_manifests"
    (evo_dir / "sm_120a").mkdir(parents=True, exist_ok=True)
    (evo_dir / "sm_121a").mkdir(parents=True, exist_ok=True)
    m120 = {
        "schema": "cuda-xray-gpu-race-manifest/3",
        "status": "READY_FOR_FUTURE_GPU_RACE_NOT_YET_RUN",
        "rank": 1,
        "arch": "sm_120a",
        "target_sku_class": "RTX PRO 6000 Blackwell (sm_120a)",
        "variant_id": "f1_g2_sm120a_exl3_s2_k4_lds64_dp4a_unroll4",
        "family": "f1_moe_gemm",
        "source_candidate_entry": "f1_exl3_s2_k4_pareto_sm120a",
        "param_types": ["const float*", "const uint32_t*", "int"],
        "block_threads": 256,
        "l2_flush_mib": 256,
        "require_clean_eviction": True,
        "shapes": "M=4,N=1536,K=1536",
        "numerical_risk": "EXACT_FP32",
        "cuda130_spill_risk_warning": False,
        "cpu_verified_static_metrics": {
            "registers": 45,
            "smem_bytes": 4096,
            "zero_spill": True,
            "hazard_status": "VERIFIED_LITMUS_CLEAN",
            "cuda_xray_check_verdict": "GO_TO_GPU",
        },
        "unverified_gpu_hypothesis": "Targets 48-reg cliff on sm_120a.",
        "experience_ids": ["usr-synth-rtx-tiled4-moe"],
    }
    m121 = {
        "schema": "cuda-xray-gpu-race-manifest/3",
        "status": "READY_FOR_FUTURE_GPU_RACE_NOT_YET_RUN",
        "rank": 1,
        "arch": "sm_121a",
        "target_sku_class": "DGX Spark GB10 (sm_121a)",
        "variant_id": "f1_g2_sm121a_exl3_s1_v8_smemx_exact0",
        "family": "f1_moe_gemm",
        "source_candidate_entry": "f1_exl3_s1_v8_pareto_sm121a",
        "param_types": ["const float*", "const uint32_t*", "int"],
        "block_threads": 256,
        "l2_flush_mib": 256,
        "require_clean_eviction": True,
        "shapes": "M=4,N=1536,K=1536",
        "numerical_risk": "EXACT_FP32",
        "cuda130_spill_risk_warning": True,
        "cpu_verified_static_metrics": {
            "registers": 43,
            "smem_bytes": 2048,
            "zero_spill": True,
            "hazard_status": "VERIFIED_LITMUS_CLEAN",
            "cuda_xray_check_verdict": "GO_TO_GPU",
        },
        "unverified_gpu_hypothesis": "256-bit v8.u32 streaming for GB10 LPDDR5X.",
        "experience_ids": ["usr-synth-gb10-moe-v8"],
    }
    (evo_dir / "sm_120a" / "01_f1_sm120a.race_manifest.json").write_text(
        json.dumps(m120, indent=2), encoding="utf-8"
    )
    (evo_dir / "sm_121a" / "01_f1_sm121a.race_manifest.json").write_text(
        json.dumps(m121, indent=2), encoding="utf-8"
    )
    return exp_file, rosetta_dir, evo_dir


def _build_sqlite_trace(
    db_path: Path,
    *,
    num_layers: int = 16,
    kernel_dur_ns: int = 8_000,
    gap_ns: int = 2_000,
    with_pdl_overlap: bool = False,
) -> None:
    """Create a synthetic nsys SQLite trace for megakernel / PDL overlap detector tests."""
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        cur.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        cur.execute(
            """
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER,
                end INTEGER,
                deviceId INTEGER,
                contextId INTEGER,
                streamId INTEGER,
                mangledName INTEGER,
                demangledName INTEGER,
                shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER,
                blockX INTEGER, blockY INTEGER, blockZ INTEGER,
                staticSharedMemory INTEGER,
                dynamicSharedMemory INTEGER,
                graphId INTEGER,
                graphNodeId INTEGER,
                registersPerThread INTEGER,
                localMemoryPerThread INTEGER,
                localMemoryTotal INTEGER
            )
            """
        )
        strings = {
            1: "_Z14rmsnorm_kernelPKfPfi",
            2: "rmsnorm_kernel",
            3: "_Z16exl3_moe_gemv_k4PKfPfi",
            4: "exl3_moe_gemv_k4",
            5: "_Z17swiglu_epilogue_kPKfPfi",
            6: "swiglu_epilogue_k",
        }
        cur.executemany("INSERT INTO StringIds (id, value) VALUES (?, ?)", list(strings.items()))

        rows: list[tuple] = []
        t = 1_000_000
        for _ in range(num_layers):
            # Kernel 1: rmsnorm
            s1 = t
            e1 = s1 + kernel_dur_ns
            rows.append((s1, e1, 0, 1, 7, 1, 2, 2, 64, 1, 1, 256, 1, 1, 0, 0, 1, 10, 32, 0, 0))
            # Kernel 2: moe gemv (overlaps same stream if with_pdl_overlap=True)
            s2 = (e1 - kernel_dur_ns // 2) if with_pdl_overlap else (e1 + gap_ns)
            e2 = s2 + kernel_dur_ns * 2
            rows.append((s2, e2, 0, 1, 7, 3, 4, 4, 128, 1, 1, 256, 1, 1, 0, 0, 1, 11, 48, 0, 0))
            # Kernel 3: swiglu epilogue
            s3 = (e2 - kernel_dur_ns // 2) if with_pdl_overlap else (e2 + gap_ns)
            e3 = s3 + kernel_dur_ns
            rows.append((s3, e3, 0, 1, 7, 5, 6, 6, 64, 1, 1, 256, 1, 1, 0, 0, 1, 12, 32, 0, 0))
            t = e3 + gap_ns

        cur.executemany(
            """
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        con.commit()
    finally:
        con.close()


class TestKernelVault(unittest.TestCase):
    def test_bundled_offline_vault_schema_counts_and_honest_donor_status(self) -> None:
        idx = vault.load_vault_index()
        self.assertEqual(idx["schema"], vault.VAULT_INDEX_SCHEMA)
        self.assertEqual(idx["counts_by_source"]["experience_jsonl"], 48)
        self.assertEqual(idx["counts_by_source"]["rosetta_stone"], 20)
        self.assertEqual(idx["counts_by_source"]["cuda_evo_factory"], 30)
        self.assertEqual(idx["entry_count"], 98)

        entries = idx["entries"]
        ids = [e["id"] for e in entries]
        self.assertEqual(ids, sorted(set(ids)), "Vault IDs must be unique and sorted")

        for e in entries:
            for field in REQUIRED_VAULT_FIELDS:
                self.assertIn(field, e, f"Missing required field {field!r} in {e.get('id')}")
            self.assertIn(e["source_kind"], vault.VALID_SOURCE_KINDS)
            self.assertIn(e["donor_status"], vault.VALID_STATUSES)
            if e["source_kind"] == "cuda_evo_factory":
                self.assertEqual(
                    e["donor_status"],
                    "cpu_verified_only",
                    f"Evo manifest {e['id']} must NEVER be mislabeled as measured_gpu",
                )
                self.assertIsNone(e["measured_donor_gains"])
            if e["donor_status"] == "cpu_verified_only":
                self.assertIsNone(e["measured_donor_gains"])
            else:
                self.assertIsInstance(e["measured_donor_gains"], dict)

    def test_vault_list_show_and_match_cli_offline(self) -> None:
        # list with filters
        rc, out, err = _run_cli([
            "vault", "list", "--arch", "sm_121a", "--engine", "hyperflare",
            "--status", "cpu_verified_only", "--json",
        ])
        self.assertEqual(rc, 0, err)
        res = json.loads(out)
        self.assertTrue(res["ok"])
        self.assertGreater(res["count"], 0)
        for e in res["entries"]:
            self.assertEqual(e["donor_status"], "cpu_verified_only")
            self.assertIn("hyperflare", e["engines"])
            self.assertIn("sm_121a", e["arch_constraints"]["supported_archs"])

        # list plain-text
        rc_t, out_t, _ = _run_cli(["vault", "list", "--arch", "sm_120a", "--status", "measured_gpu"])
        self.assertEqual(rc_t, 0)
        self.assertIn("CUDA X-Ray Kernel Vault", out_t)

        # show existing + missing
        rc_s, out_s, err_s = _run_cli(["vault", "show", "rosetta-xfer-11", "--json"])
        self.assertEqual(rc_s, 0, err_s)
        sh = json.loads(out_s)
        self.assertTrue(sh["ok"])
        self.assertEqual(sh["entry"]["id"], "rosetta-xfer-11")
        anti_blob = " ".join(sh["entry"]["anti_patterns"]).lower()
        self.assertIn("tiled4", anti_blob)
        self.assertIn("gb10", anti_blob)

        rc_miss, out_miss, _ = _run_cli(["vault", "show", "nonexistent-id-xyz", "--json"])
        self.assertEqual(rc_miss, 1)
        self.assertFalse(json.loads(out_miss)["ok"])

        # match on sm_121a surfaces CUDA 13.1 vs GB10 CUDA 13.0 spill warning and tiled4 anti-pattern
        rc_m, out_m, err_m = _run_cli([
            "vault", "match", "--arch", "sm_121a", "--ops", "moe,exl3,tiled4",
            "--engine", "hyperflare", "--top", "5", "--json",
        ])
        self.assertEqual(rc_m, 0, err_m)
        m_res = json.loads(out_m)
        self.assertTrue(m_res["ok"])
        self.assertGreater(len(m_res["matches"]), 0)
        warn_blob = " ".join(m_res["warnings"])
        self.assertIn("CUDA 13.1", warn_blob)
        self.assertIn("CUDA 13.0", warn_blob)
        self.assertIn("tiled4", warn_blob)
        # Top match must be measured_gpu (prioritized above cpu_verified_only)
        self.assertEqual(m_res["matches"][0]["donor_status"], "measured_gpu")
        # Strictly sm_120a-only entries must not be returned for sm_121a
        for item in m_res["matches"]:
            self.assertIn("sm_121a", item["arch_constraints"]["supported_archs"])

        # match plain-text output prints warnings and anti-patterns
        rc_mt, out_mt, _ = _run_cli([
            "vault", "match", "--arch", "sm_121a", "--ops", "moe,exl3", "--engine", "hyperflare", "--top", "3",
        ])
        self.assertEqual(rc_mt, 0)
        self.assertIn("[WARNING]", out_mt)
        self.assertIn("CUDA 13.1", out_mt)
        self.assertIn("Anti-pattern:", out_mt)

    def test_vault_sync_index_determinism_readonly_and_ranking_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exp_p, ros_d, evo_d = _create_synthetic_seed_tree(root)

            # Capture read-only baseline hashes of seed files
            seed_files = [
                exp_p,
                ros_d / "transfer_matrix.json",
                ros_d / "ROSETTA_STONE.md",
                ros_d / "draft_patches" / "03_basalt_nvfp4_moe_final_tile_pdl.patch",
                evo_d / "sm_120a" / "01_f1_sm120a.race_manifest.json",
                evo_d / "sm_121a" / "01_f1_sm121a.race_manifest.json",
            ]
            before_hashes = {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in seed_files
            }

            out1 = root / "index1.json"
            out2 = root / "index2.json"
            rc1, s1, e1 = _run_cli([
                "vault", "sync-index",
                "--experience", str(exp_p),
                "--rosetta-dir", str(ros_d),
                "--evo-dir", str(evo_d),
                "--output", str(out1),
                "--json",
            ])
            self.assertEqual(rc1, 0, e1)
            rc2, s2, e2 = _run_cli([
                "vault", "sync-index",
                "--experience", str(exp_p),
                "--rosetta-dir", str(ros_d),
                "--evo-dir", str(evo_d),
                "--output", str(out2),
                "--json",
            ])
            self.assertEqual(rc2, 0, e2)

            # Strict byte-for-byte determinism
            b1 = out1.read_bytes()
            b2 = out2.read_bytes()
            self.assertEqual(b1, b2)

            # Zero U+2013 / U+2014 in generated JSON
            t1 = b1.decode("utf-8")
            self.assertNotIn("\u2013", t1)
            self.assertNotIn("\u2014", t1)

            # Strictly read-only on all seed files
            after_hashes = {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in seed_files
            }
            self.assertEqual(before_hashes, after_hashes)

            # Verify counts and honest classification
            sync_info = json.loads(s1)
            self.assertEqual(sync_info["entry_count"], 6)
            self.assertEqual(sync_info["counts_by_source"], {
                "experience_jsonl": 2,
                "rosetta_stone": 2,
                "cuda_evo_factory": 2,
            })
            # 2 experience_jsonl + 1 rosetta measured (XFER-05) = 3 measured_gpu
            # 1 rosetta CPU-only (XFER-03) + 2 evo manifests = 3 cpu_verified_only
            self.assertEqual(sync_info["counts_by_status"], {
                "measured_gpu": 3,
                "cpu_verified_only": 3,
            })

            # Verify measured_gpu ranks strictly ahead of cpu_verified_only on sm_121a moe,exl3
            m_res = vault.match_vault(
                arch="sm_121a",
                ops="moe,exl3",
                engine="hyperflare",
                top_n=5,
                index_path=out1,
            )
            self.assertGreaterEqual(len(m_res["matches"]), 2)
            self.assertEqual(m_res["matches"][0]["id"], "usr-synth-gb10-moe-v8")
            self.assertEqual(m_res["matches"][0]["donor_status"], "measured_gpu")
            evo_match = next(x for x in m_res["matches"] if x["source_kind"] == "cuda_evo_factory")
            self.assertEqual(evo_match["donor_status"], "cpu_verified_only")
            self.assertIsNone(evo_match["measured_donor_gains"])
            self.assertGreater(m_res["matches"][0]["score"], evo_match["score"])
            self.assertTrue(evo_match["arch_constraints"]["cuda131_vs_gb10_cuda130_spill_warning"])


class TestAmdahlE2EImpactGate(unittest.TestCase):
    def test_amdahl_formula_accuracy_and_clamping(self) -> None:
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(-10.0), 0.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(0.0), 0.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(50.0), 33.333333, places=4)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(100.0), 100.0, places=6)
        self.assertAlmostEqual(agent_workflow.compute_max_e2e_gain_2x_pct(150.0), 100.0, places=6)

        # Threshold boundary: 5.825% -> <3.0%; 5.826% -> >=3.0%
        below = agent_workflow.compute_max_e2e_gain_2x_pct(5.825)
        above = agent_workflow.compute_max_e2e_gain_2x_pct(5.826)
        self.assertLess(below, 3.0)
        self.assertGreaterEqual(above, 3.0)

    def test_inspect_amdahl_gate_tagging_structural_levers_and_backcompat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            trace_json = root / "amdahl_trace.json"
            payload = {
                "chip": "rtx_pro_6000_blackwell_workstation",
                "wall_span_us": 10000.0,
                "gpu_busy_us": 10000.0,
                "kernels": [
                    {"kernel": "heavy_moe_gemm", "short_name": "heavy_moe_gemm", "calls": 2, "total_us": 8500.0, "exclusive_us": 8500.0},
                    {"kernel": "borderline_above", "short_name": "borderline_above", "calls": 2, "total_us": 600.0, "exclusive_us": 600.0},
                    {"kernel": "micro_mid_4pct", "short_name": "micro_mid_4pct", "calls": 2, "total_us": 400.0, "exclusive_us": 400.0},
                    {"kernel": "micro_small_3pct", "short_name": "micro_small_3pct", "calls": 2, "total_us": 300.0, "exclusive_us": 300.0},
                    {"kernel": "tiny_2pct", "short_name": "tiny_2pct", "calls": 2, "total_us": 200.0, "exclusive_us": 200.0},
                ],
            }
            trace_json.write_text(json.dumps(payload), encoding="utf-8")

            rc, out, err = _run_cli(["inspect", str(trace_json), "--json"])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)

            # Existing default keys strictly preserved
            for key in (
                "schema", "ok", "summary", "bottleneck", "tier", "diagnosis",
                "rewrite_hint", "top_kernels", "roi_ranked_kernels",
                "phase_breakdown", "coach", "recommended_next_command", "action_card",
            ):
                self.assertIn(key, res)

            by_name = {k["short_name"]: k for k in res["top_kernels"]}

            # 85% -> 100*(1/(1-0.425)-1) = 73.913% -> NOT skipped
            self.assertAlmostEqual(by_name["heavy_moe_gemm"]["max_e2e_gain_2x_pct"], 73.913, places=2)
            self.assertFalse(by_name["heavy_moe_gemm"]["amdahl_skip_micro"])
            self.assertIsNone(by_name["heavy_moe_gemm"]["amdahl_tag"])

            # 6.0% -> 3.0928% >= 3.0% -> NOT skipped
            self.assertAlmostEqual(by_name["borderline_above"]["max_e2e_gain_2x_pct"], 3.0928, places=3)
            self.assertFalse(by_name["borderline_above"]["amdahl_skip_micro"])
            self.assertIsNone(by_name["borderline_above"]["amdahl_tag"])

            # 4.0% -> 2.0408% < 3.0% -> tagged PRIORITY: AMDAHL_SKIP_MICRO
            self.assertAlmostEqual(by_name["micro_mid_4pct"]["max_e2e_gain_2x_pct"], 2.0408, places=3)
            self.assertTrue(by_name["micro_mid_4pct"]["amdahl_skip_micro"])
            self.assertEqual(by_name["micro_mid_4pct"]["amdahl_tag"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertEqual(by_name["micro_mid_4pct"]["priority"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertIn("megakernel fusion", by_name["micro_mid_4pct"]["amdahl_advice"].lower())

            # 2.0% -> 1.0101% < 3.0% -> tagged amdahl_skip_micro AND keeps back-compat LOW_SHARE_ROTATE
            self.assertAlmostEqual(by_name["tiny_2pct"]["max_e2e_gain_2x_pct"], 1.0101, places=3)
            self.assertTrue(by_name["tiny_2pct"]["amdahl_skip_micro"])
            self.assertEqual(by_name["tiny_2pct"]["amdahl_tag"], "PRIORITY: AMDAHL_SKIP_MICRO")
            self.assertEqual(by_name["tiny_2pct"]["priority"], "PRIORITY: LOW_SHARE_ROTATE")

            # Gate summary & elevated structural levers
            ag = res["amdahl_gate"]
            self.assertEqual(ag["threshold_max_e2e_gain_2x_pct"], 3.0)
            self.assertEqual(ag["skipped_micro_count"], 3)
            lever_ids = [lv["id"] for lv in ag["elevated_structural_levers"]]
            self.assertEqual(
                lever_ids,
                [
                    "megakernel_fusion",
                    "pdl_overlap",
                    "speculative_tau_hybrid_suffix_drafter",
                    "pcie_offload_staging",
                ],
            )
            self.assertIn("PRIORITY: AMDAHL_SKIP_MICRO", res["action_card"])
            self.assertIn("megakernel fusion", res["action_card"])
            self.assertIn("PDL overlap", res["action_card"])
            self.assertIn("hybrid suffix drafter", res["action_card"])
            self.assertIn("PCIe offload staging", res["action_card"])


class TestMegaFusionDetector(unittest.TestCase):
    def test_triggers_on_high_launch_density_and_zero_pdl_with_vault_crossref(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "dense_no_pdl.sqlite"
            # 20 layers * 3 kernels = 60 launches in ~0.76 ms => >75 launches/ms AND pdl_overlap == 0
            _build_sqlite_trace(db, num_layers=20, kernel_dur_ns=8_000, gap_ns=2_000, with_pdl_overlap=False)

            rc, out, err = _run_cli(["inspect", str(db), "--chip", "gb10", "--json"])
            self.assertEqual(rc, 0, err)
            res = json.loads(out)
            det = res["mega_fusion_detector"]
            self.assertTrue(det["triggered"])
            self.assertEqual(det["code"], "MEGA_FUSION_CANDIDATE")
            self.assertGreater(det["launches_per_ms"], 50.0)
            self.assertEqual(det["pdl_overlap_kernels_detected"], 0)
            self.assertIn("high_launch_density", det["triggers"])
            self.assertIn("zero_pdl_repeated_layers", det["triggers"])

            cands = res["mega_fusion_candidates"]
            self.assertEqual(len(cands), 1)
            c0 = cands[0]
            self.assertEqual(c0["code"], "MEGA_FUSION_CANDIDATE")
            self.assertGreater(len(c0["vault_matches"]), 0)
            for vm in c0["vault_matches"]:
                for k in ("id", "donor_status", "arch_constraints", "anti_patterns", "measured_donor_gains"):
                    self.assertIn(k, vm)

            # Plain-text Action Card also shows MEGA_FUSION_CANDIDATE and Vault Cross-Ref
            self.assertIn("[MEGA_FUSION_CANDIDATE]", res["action_card"])
            self.assertIn("Vault Cross-Ref:", res["action_card"])

    def test_triggers_on_high_launch_density_even_with_pdl_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "dense_with_pdl.sqlite"
            # 20 layers * 3 kernels = 60 launches in ~0.64 ms (>50 launches/ms) WITH PDL overlap > 0
            _build_sqlite_trace(db, num_layers=20, kernel_dur_ns=8_000, gap_ns=2_000, with_pdl_overlap=True)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            det = res["mega_fusion_detector"]
            self.assertGreater(res["summary"]["pdl_overlap_kernels_detected"], 0)
            self.assertGreater(det["launches_per_ms"], 50.0)
            self.assertTrue(det["triggered"])
            self.assertEqual(det["triggers"], ["high_launch_density"])
            self.assertEqual(len(res["mega_fusion_candidates"]), 1)

    def test_triggers_on_zero_pdl_repeated_layers_even_at_low_launch_density(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "slow_repeated_no_pdl.sqlite"
            # 12 layers * 3 kernels = 36 launches over ~4.8 ms => ~7.5 launches/ms (<=50), pdl == 0
            _build_sqlite_trace(db, num_layers=12, kernel_dur_ns=100_000, gap_ns=10_000, with_pdl_overlap=False)

            res = agent_workflow.run_next(db, chip="rtx_pro_6000_blackwell_workstation")
            det = res["mega_fusion_detector"]
            self.assertLessEqual(det["launches_per_ms"], 50.0)
            self.assertEqual(det["pdl_overlap_kernels_detected"], 0)
            self.assertTrue(det["repeated_layer_blocks_detected"])
            self.assertTrue(det["triggered"])
            self.assertEqual(det["triggers"], ["zero_pdl_repeated_layers"])
            self.assertGreater(len(res["mega_fusion_candidates"][0]["vault_matches"]), 0)

    def test_non_trigger_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Case A: low launch density + active PDL overlap across repeated blocks -> NO trigger
            db_ok = root / "slow_repeated_with_pdl.sqlite"
            _build_sqlite_trace(db_ok, num_layers=12, kernel_dur_ns=100_000, gap_ns=10_000, with_pdl_overlap=True)
            res_ok = agent_workflow.run_next(db_ok, chip="rtx_pro_6000_blackwell_workstation")
            self.assertGreater(res_ok["summary"]["pdl_overlap_kernels_detected"], 0)
            self.assertLessEqual(res_ok["mega_fusion_detector"]["launches_per_ms"], 50.0)
            self.assertFalse(res_ok["mega_fusion_detector"]["triggered"])
            self.assertEqual(res_ok["mega_fusion_candidates"], [])
            self.assertNotIn("[MEGA_FUSION_CANDIDATE]", res_ok["action_card"])

            # Case B: non-repeated single/small kernel trace with low launch density -> NO trigger
            trace_json = root / "simple_trace.json"
            trace_json.write_text(
                json.dumps({
                    "chip": "rtx_pro_6000_blackwell_workstation",
                    "wall_span_us": 10000.0,
                    "gpu_busy_us": 10000.0,
                    "kernels": [
                        {"kernel": "single_gemm", "short_name": "single_gemm", "calls": 2, "total_us": 10000.0, "exclusive_us": 10000.0},
                    ],
                }),
                encoding="utf-8",
            )
            res_simple = agent_workflow.run_next(trace_json)
            self.assertFalse(res_simple["mega_fusion_detector"]["triggered"])
            self.assertEqual(res_simple["mega_fusion_candidates"], [])
            self.assertNotIn("[MEGA_FUSION_CANDIDATE]", res_simple["action_card"])


if __name__ == "__main__":
    unittest.main()
