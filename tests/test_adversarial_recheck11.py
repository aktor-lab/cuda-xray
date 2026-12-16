"""Permanent adversarial regression tests for adversarial recheck #11 findings (c3a3066b).

Covers paired positive and negative CLI controls for both findings:
  - P0 (`extended.log`): Preserving original requested spelling `bar` through reconciliation against
          full rows `[_Z3barPi (30%), _Z3fooPi (95%)]` in BOTH CSV row orders, with omitted vs repeated
          alias metadata, across direct (`bar -> foo(int*)`), transitive (`bar -> mid_name -> foo(int*)`),
          and cyclic (`bar <-> stable_name`) aliases; plus exact signature isolation and valid no-conflict
          shorthand positive control.
  - P1 (`binding.log`): Pre-mutation validation under the world-model lock for every source (profile,
          analysis, dossier, and plain); unresolved adds exit 2 with ZERO state mutation (alias map,
          file contents, AND mtime_ns byte-for-byte unchanged) and leave exact `foo(int*)` eligible,
          while valid exact, profile, and dossier adds succeed cleanly.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "skills" / "cuda-xray" / "scripts" / "cuda-xray"


def _cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [str(WRAPPER), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )


def _make_profile(rows: list[tuple[str, float, list[str] | None]], *, share_pct: float = 40.0) -> dict:
    ncu_k = []
    tl_k = []
    for kname, sol, aliases in rows:
        kn: dict = {
            "kernel": kname,
            "sol_bw_pct": sol,
            "sol_memory_pct": sol,
            "sol_compute_pct": sol,
            "top_stalls": [{"stall": "long_scoreboard", "value": 40.0, "unit": "%"}],
        }
        kt: dict = {
            "kernel": kname,
            "exclusive_share_pct": share_pct,
            "gpu_span_share_pct": share_pct,
            "e2e_share_pct": None,
            "duration_us": 100.0,
        }
        if aliases is not None:
            kn["proven_aliases"] = list(aliases)
            kt["proven_aliases"] = list(aliases)
        ncu_k.append(kn)
        tl_k.append(kt)
    return {
        "ok": True,
        "kernel_metrics": {"ok": True, "kernels": ncu_k},
        "timeline": {
            "ok": True,
            "gpu_trace_span_established": True,
            "whole_application_e2e_established": False,
            "e2e_share_established": False,
            "top_kernels": tl_k,
        },
    }


class TestRecheck11_RequestedQueryPreservationAndPreWriteValidation(unittest.TestCase):
    """P0 (preserve requested query across full rows) and P1 (validate attempts before any world-model mutation)."""

    def test_p0_full_rows_in_both_orders_preserve_ambiguous_or_cyclic_requested_query(self) -> None:
        hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # Build both CSV row orders for `[_Z3barPi (30%), _Z3fooPi (95%)]` (NO repeated alias metadata!)
            full_profs: list[tuple[str, Path]] = []
            for o_tag, rows in (
                ("bar_first", [("_Z3barPi", 30), ("_Z3fooPi", 95)]),
                ("foo_first", [("_Z3fooPi", 95), ("_Z3barPi", 30)]),
            ):
                csv_p = td_p / f"{o_tag}.csv"
                prof_p = td_p / f"{o_tag}.json"
                csv_p.write_text(
                    hdr + "".join(
                        f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{v}\n'
                        for i, (k, v) in enumerate(rows)
                    ),
                    encoding="utf-8",
                )
                self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)]).returncode, 0)
                full_profs.append((o_tag, prof_p))

            # Also build both row orders WITH repeated `proven_aliases: ["bar"]` on `_Z3fooPi`
            rep_profs: list[tuple[str, Path]] = []
            for o_tag, rows in (
                ("rep_bar_first", [("_Z3barPi", 30.0, None), ("_Z3fooPi", 95.0, ["bar"])]),
                ("rep_foo_first", [("_Z3fooPi", 95.0, ["bar"]), ("_Z3barPi", 30.0, None)]),
            ):
                rp = td_p / f"{o_tag}.json"
                rp.write_text(json.dumps(_make_profile(rows)), encoding="utf-8")
                rep_profs.append((o_tag, rp))

            # 1. DIRECT ALIAS COLLISION (`bar -> foo(int*)` with 2 REJECTs + KEEP on `bar(int*)`)
            wm_dir = td_p / "wm_direct.json"
            prof_foo_bar = td_p / "prof_foo_bar.json"
            prof_foo_bar.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["bar"])])), encoding="utf-8")
            for aid in ("r1", "r2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_dir), "--target", "foo(int*)",
                        "--profile-json", str(prof_foo_bar), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"h_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_dir), "--target", "bar(int*)",
                    "--id", "bk1", "--kind", "structural", "--hypothesis", "keep_bar", "--status", "KEEP",
                ]).returncode,
                0,
            )

            # Querying `bar` MUST block on BOTH omitted-metadata CSV orders AND BOTH repeated-metadata orders!
            for tag, pf in full_profs + rep_profs:
                pb = _cli([
                    "dossier", "--kernel", "bar", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_dir), "--json",
                ])
                self.assertEqual(pb.returncode, 3, f"direct {tag}: bare `bar` must block: {pb.stdout}")
                self.assertEqual(json.loads(pb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

                # Exact signatures stay independent!
                p_bar_ex = _cli([
                    "dossier", "--kernel", "bar(int*)", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_dir), "--json",
                ])
                self.assertEqual(p_bar_ex.returncode, 0, f"direct {tag}: exact bar(int*) must pass: {p_bar_ex.stdout}")
                self.assertEqual(json.loads(p_bar_ex.stdout)["gate"]["failed_structural_attempts"], 0)
                p_foo_ex = _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_dir), "--json",
                ])
                self.assertEqual(p_foo_ex.returncode, 3)
                self.assertEqual(json.loads(p_foo_ex.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # 2. TRANSITIVE ALIAS COLLISION (`bar -> mid_name -> foo(int*)` + KEEP on `bar(int*)`)
            wm_tr = td_p / "wm_trans.json"
            prof_foo_mid = td_p / "prof_foo_mid.json"
            prof_bar_mid = td_p / "prof_bar_mid.json"
            prof_foo_mid.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["mid_name"])])), encoding="utf-8")
            prof_bar_mid.write_text(json.dumps(_make_profile([("mid_name", 30.0, ["bar"])])), encoding="utf-8")
            for aid in ("tr1", "tr2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_tr), "--target", "foo(int*)",
                        "--profile-json", str(prof_foo_mid), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"t_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            _cli([
                "dossier", "--kernel", "mid_name", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_mid), "--world-model", str(wm_tr), "--json",
            ])
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_tr), "--target", "bar(int*)",
                    "--id", "tbk1", "--kind", "structural", "--hypothesis", "keep_bar", "--status", "KEEP",
                ]).returncode,
                0,
            )
            for tag, pf in full_profs:
                pb = _cli([
                    "dossier", "--kernel", "bar", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_tr), "--json",
                ])
                self.assertEqual(pb.returncode, 3, f"transitive {tag}: bare `bar` must block: {pb.stdout}")
                self.assertEqual(json.loads(pb.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
                # Exact `bar(int*)` stays eligible!
                self.assertEqual(
                    _cli([
                        "dossier", "--kernel", "bar(int*)", "--arch", "sm_120a",
                        "--profile-json", str(pf), "--world-model", str(wm_tr), "--json",
                    ]).returncode,
                    0,
                )

            # 3. CYCLE INVOLVING `bar` (`bar <-> stable_name`) WITH FULL ROWS `[_Z3barPi, _Z3fooPi]`!
            wm_cyc = td_p / "wm_cyc.json"
            wm_cyc.write_text(json.dumps({
                "schema": "cuda-xray-world-model/1",
                "target": "bar(int*)",
                "canonical_target": "bar(int*)",
                "arch": "sm_120a",
                "proven_alias_map": {"bar": ["stable_name"], "stable_name": ["bar"]},
                "attempts": [
                    {"id": "k1", "target": "bar(int*)", "canonical_target": "bar(int*)", "kind": "structural", "hypothesis": "h", "status": "KEEP"},
                ],
            }), encoding="utf-8")
            for tag, pf in full_profs:
                pc = _cli([
                    "dossier", "--kernel", "bar", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_cyc), "--json",
                ])
                self.assertEqual(pc.returncode, 3, f"cycle {tag}: bare `bar` must block: {pc.stdout}")
                self.assertEqual(json.loads(pc.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
                # Exact `bar(int*)` stays independent & passes!
                self.assertEqual(
                    _cli([
                        "dossier", "--kernel", "bar(int*)", "--arch", "sm_120a",
                        "--profile-json", str(pf), "--world-model", str(wm_cyc), "--json",
                    ]).returncode,
                    0,
                )

            # 4. POSITIVE CONTROL (no alias conflict): same full rows -> bare `bar` passes cleanly as `bar(int*)`!
            wm_clean = td_p / "wm_clean.json"
            for tag, pf in full_profs:
                p_ok = _cli([
                    "dossier", "--kernel", "bar", "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_clean), "--json",
                ])
                self.assertEqual(p_ok.returncode, 0, f"clean {tag}: bare `bar` should pass: {p_ok.stdout}")
                self.assertEqual(json.loads(p_ok.stdout)["canonical_kernel"], "bar(int*)")

    def test_p1_unresolved_adds_exit_2_without_mutating_state_aliases_contents_or_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wm_p = td_p / "wm_bind.json"
            prof_int = td_p / "prof_int.json"
            prof_flt = td_p / "prof_flt.json"
            prof_bare = td_p / "prof_bare.json"
            prof_bare_poison = td_p / "prof_bare_poison.json"
            ana_bare = td_p / "ana_bare.json"
            amb_dos_p = td_p / "amb_dos.json"
            amb_dos_stripped_p = td_p / "amb_dos_stripped.json"
            valid_dos_int_p = td_p / "valid_dos_int.json"

            prof_int.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, None)])), encoding="utf-8")
            prof_flt.write_text(json.dumps(_make_profile([("foo(float*)", 30.0, None)])), encoding="utf-8")
            prof_bare.write_text(json.dumps(_make_profile([("foo", 30.0, None)])), encoding="utf-8")
            prof_bare_poison.write_text(
                json.dumps(_make_profile([("foo", 30.0, ["poison_alias"])])),
                encoding="utf-8",
            )
            ana_bare.write_text(
                json.dumps({"ok": True, "kernels": [{"kernel": "foo", "proven_aliases": ["poison_ana"]}]}),
                encoding="utf-8",
            )

            # Seed KEEP for `foo(int*)` and two REJECTs for `foo(float*)`
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_p), "--target", "foo(int*)",
                    "--id", "k1", "--kind", "structural", "--hypothesis", "keep_int", "--status", "KEEP",
                ]).returncode,
                0,
            )
            for aid in ("f1", "f2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", "foo(float*)",
                        "--id", aid, "--kind", "structural", "--hypothesis", f"flt_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )

            # Snapshot bytes and mtime_ns BEFORE ambiguous dossier + ambiguous add attempts!
            orig_bytes = wm_p.read_bytes()
            orig_mtime_ns = wm_p.stat().st_mtime_ns
            time.sleep(0.02)

            # Ambiguous dossier (even with --force --json-out) MUST NOT mutate existing wm_p!
            p_amb_d = _cli([
                "dossier", "--kernel", "foo", "--arch", "sm_120a",
                "--profile-json", str(prof_bare_poison), "--world-model", str(wm_p),
                "--force", "--json-out", str(amb_dos_p), "--json",
            ])
            self.assertEqual(p_amb_d.returncode, 3)
            self.assertEqual(json.loads(p_amb_d.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            self.assertEqual(wm_p.read_bytes(), orig_bytes)
            self.assertEqual(wm_p.stat().st_mtime_ns, orig_mtime_ns)

            # Also create a stripped copy of the ambiguous dossier (without `gate`) to test resolver catch
            amb_obj = json.loads(amb_dos_p.read_text(encoding="utf-8"))
            amb_obj.pop("gate", None)
            amb_dos_stripped_p.write_text(json.dumps(amb_obj), encoding="utf-8")

            # ALL unresolved adds MUST exit 2 with ZERO mutation to bytes, alias map, AND mtime_ns!
            bad_add_cmds = [
                ("profile_bare", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--profile-json", str(prof_bare), "--id", "b1", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
                ("profile_bare_poison_alias", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--profile-json", str(prof_bare_poison), "--id", "b2", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
                ("ambiguous_dossier", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--dossier-json", str(amb_dos_p), "--id", "b3", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
                ("stripped_ambiguous_dossier", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--dossier-json", str(amb_dos_stripped_p), "--id", "b4", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
                ("analysis_bare", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--analysis-json", str(ana_bare), "--id", "b5", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
                ("plain_bare", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--id", "b6", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT"]),
            ]
            for tag, cmd in bad_add_cmds:
                time.sleep(0.01)
                res = _cli(cmd)
                self.assertEqual(res.returncode, 2, f"{tag} must exit 2, got {res.returncode}: {res.stdout} {res.stderr}")
                self.assertEqual(wm_p.read_bytes(), orig_bytes, f"{tag} modified world-model bytes!")
                self.assertEqual(wm_p.stat().st_mtime_ns, orig_mtime_ns, f"{tag} modified world-model mtime!")
                self.assertEqual(json.loads(wm_p.read_text(encoding="utf-8")).get("proven_alias_map", {}), {})

            # Exact integer query MUST STILL PASS with 0 failures!
            p_int_ok = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_int), "--world-model", str(wm_p),
                "--json-out", str(valid_dos_int_p), "--json",
            ])
            self.assertEqual(p_int_ok.returncode, 0, p_int_ok.stdout)
            self.assertEqual(json.loads(p_int_ok.stdout)["gate"]["failed_structural_attempts"], 0)

            # Positive controls: valid exact, profile-bound shorthand, and dossier-bound shorthand adds ALL succeed!
            for tag, cmd in (
                ("valid_exact", ["world-model", "add", "--file", str(wm_p), "--target", "foo(int*)", "--id", "ok1", "--kind", "structural", "--hypothesis", "h", "--status", "KEEP"]),
                ("valid_profile_shorthand", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--profile-json", str(prof_int), "--id", "ok2", "--kind", "structural", "--hypothesis", "h", "--status", "KEEP"]),
                ("valid_dossier_shorthand", ["world-model", "add", "--file", str(wm_p), "--target", "foo", "--dossier-json", str(valid_dos_int_p), "--id", "ok3", "--kind", "structural", "--hypothesis", "h", "--status", "KEEP"]),
            ):
                res = _cli(cmd)
                self.assertEqual(res.returncode, 0, f"{tag} failed: {res.stderr}")
                out = json.loads(res.stdout)
                self.assertEqual(out["canonical_target"], "foo(int*)")
                self.assertEqual(out["failed_structural_attempts"], 0)

            # Float overload still blocked at 2; integer overload still passes at 0!
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(float*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_flt), "--world-model", str(wm_p), "--json",
                ]).returncode,
                3,
            )
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_int), "--world-model", str(wm_p), "--json",
                ]).returncode,
                0,
            )


if __name__ == "__main__":
    unittest.main()
