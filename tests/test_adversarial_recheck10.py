"""Permanent adversarial regression tests for adversarial recheck #10 findings (a517256a).

Covers paired positive/negative controls and table-driven invariants for both P0s:
  - P0-1 (`matrix.log`): ALL 16/16 conflicting `[alias, head]` pairs across global, namespace, template,
          and qualified template forms (both row orders x both 30/95 assignments), ALL 12/12 single-row
          controls, plus table-driven spelling & order-independence invariants across `[full, head]`,
          `[alias, full]`, and `[alias, head]`.
  - P0-2 (`matrix.log` & `indirect.log`): Direct (`bar -> foo(int*)`) and indirect
          (`bar -> mid_name -> foo(int*)`) collisions with `bar(int*)` across target transitions,
          cycles with a known overload (`foo <-> stable_name` + `foo(int*)`), and exact-overload isolation.
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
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


class TestRecheck10_UnifiedShorthandAndRowResolver(unittest.TestCase):
    """P0-1 (16/16 matrix + 12/12 single-row + table-driven invariants) & P0-2 (direct/indirect collisions & cycles)."""

    def test_p0_1_all_16_matrix_pairs_12_single_row_controls_and_table_invariants(self) -> None:
        forms = [
            ("global", "foo(int*)", "foo", "stable_global"),
            ("ns", "one::foo(int*)", "one::foo", "stable_ns"),
            ("tmpl", "foo<float>(float*)", "foo<float>", "stable_tmpl"),
            ("qtmpl", "one::foo<float>(float*)", "one::foo<float>", "stable_qtmpl"),
        ]
        hdr = "ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            pair_count = 0
            single_count = 0

            for f_tag, full_sig, head, alias in forms:
                wm_p = td_p / f"wm_{f_tag}.json"
                prof_init = td_p / f"prof_init_{f_tag}.json"
                dos_init = td_p / f"dos_init_{f_tag}.json"
                prof_init.write_text(json.dumps(_make_profile([(full_sig, 30.0, [alias])])), encoding="utf-8")

                # Dossier-bound KEEP for `full_sig` with explicit alias `alias`
                p_d0 = _cli([
                    "dossier", "--kernel", full_sig, "--arch", "sm_120a",
                    "--profile-json", str(prof_init), "--world-model", str(wm_p),
                    "--json-out", str(dos_init), "--json",
                ])
                self.assertEqual(p_d0.returncode, 0, p_d0.stdout)
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_p), "--target", full_sig,
                        "--dossier-json", str(dos_init), "--id", "k1",
                        "--kind", "structural", "--hypothesis", "keep_base", "--status", "KEEP",
                    ]).returncode,
                    0,
                )

                # 1. Single-row controls (3 per form = 12/12 total): ALL MUST PASS!
                for s_tag, single_name in (("alias", alias), ("head", head), ("full", full_sig)):
                    single_count += 1
                    csv_s = td_p / f"single_{f_tag}_{s_tag}.csv"
                    prof_s = td_p / f"single_{f_tag}_{s_tag}.json"
                    csv_s.write_text(
                        hdr + f'0,"{single_name}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,30\n',
                        encoding="utf-8",
                    )
                    self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_s), "--out", str(prof_s)]).returncode, 0)
                    pq = _cli([
                        "dossier", "--kernel", single_name, "--arch", "sm_120a",
                        "--profile-json", str(prof_s), "--world-model", str(wm_p), "--json",
                    ])
                    self.assertEqual(pq.returncode, 0, f"single control {f_tag}/{s_tag} failed: {pq.stdout}")
                    self.assertEqual(json.loads(pq.stdout)["canonical_kernel"], full_sig)

                # 2. ALL 16/16 conflicting `[alias, head]` pairs (4 forms x 2 row orders x 2 SOL assignments)!
                for sol_a, sol_b in ((30, 95), (95, 30)):
                    for r_idx, row_pair in enumerate([[(alias, sol_a), (head, sol_b)], [(head, sol_b), (alias, sol_a)]]):
                        pair_count += 1
                        csv_p = td_p / f"pair_{f_tag}_{sol_a}_{sol_b}_{r_idx}.csv"
                        prof_p = td_p / f"pair_{f_tag}_{sol_a}_{sol_b}_{r_idx}.json"
                        lines = [hdr] + [
                            f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{v}\n'
                            for i, (k, v) in enumerate(row_pair)
                        ]
                        csv_p.write_text("".join(lines), encoding="utf-8")
                        self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_p), "--out", str(prof_p)]).returncode, 0)

                        # BOTH `alias` AND `head` queries MUST reject the conflict consistently (exit 3, BLOCK_AMBIGUOUS_KERNEL)!
                        for qk in (alias, head):
                            pq = _cli([
                                "dossier", "--kernel", qk, "--arch", "sm_120a",
                                "--profile-json", str(prof_p), "--world-model", str(wm_p), "--json",
                            ])
                            self.assertEqual(
                                pq.returncode, 3, f"matrix {f_tag} {row_pair} query={qk} should block: {pq.stdout}"
                            )
                            self.assertEqual(json.loads(pq.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            self.assertEqual(pair_count, 16)
            self.assertEqual(single_count, 12)

            # 3. Table-driven order & spelling invariance across ALL conflicting equivalent pairs
            #    including known signatures with shortened heads (`[full, head]` and `[alias, full]`)!
            wm_inv = td_p / "wm_global.json"
            for pair_kind, k1, k2 in (
                ("full_vs_head", "foo(int*)", "foo"),
                ("alias_vs_full", "stable_global", "foo(int*)"),
                ("alias_vs_head", "stable_global", "foo"),
            ):
                verdicts: set[tuple[int, str]] = set()
                for sol_pair in ((30, 95), (95, 30)):
                    for row_order in itertools.permutations([(k1, sol_pair[0]), (k2, sol_pair[1])]):
                        csv_i = td_p / f"inv_{pair_kind}_{sol_pair}_{row_order[0][0]}.csv"
                        prof_i = td_p / f"inv_{pair_kind}_{sol_pair}_{row_order[0][0]}.json"
                        lines = [hdr] + [
                            f'{i},"{k}",sm__throughput.avg.pct_of_peak_sustained_elapsed,%,{v}\n'
                            for i, (k, v) in enumerate(row_order)
                        ]
                        csv_i.write_text("".join(lines), encoding="utf-8")
                        self.assertEqual(_cli(["profile", "--ncu-csv", str(csv_i), "--out", str(prof_i)]).returncode, 0)
                        for qk in (k1, k2):
                            pq = _cli([
                                "dossier", "--kernel", qk, "--arch", "sm_120a",
                                "--profile-json", str(prof_i), "--world-model", str(wm_inv), "--json",
                            ])
                            verdicts.add((pq.returncode, json.loads(pq.stdout)["gate"]["status"]))
                # Strict invariance: EVERY spelling, row order, and SOL assignment yields the exact same block!
                self.assertEqual(verdicts, {(3, "BLOCK_AMBIGUOUS_KERNEL")}, f"non-invariant {pair_kind}: {verdicts}")

    def test_p0_2_direct_and_indirect_alias_overload_collisions_cycles_and_exact_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            prof_foo_bar = td_p / "prof_foo_bar.json"
            prof_foo = td_p / "prof_foo.json"
            prof_bar_bare = td_p / "prof_bar_bare.json"
            prof_bar_exact = td_p / "prof_bar_exact.json"
            prof_mid = td_p / "prof_mid.json"
            prof_foo_mid = td_p / "prof_foo_mid.json"
            prof_bar_mid = td_p / "prof_bar_mid.json"

            prof_foo_bar.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["bar"])])), encoding="utf-8")
            prof_foo.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, None)])), encoding="utf-8")
            prof_bar_bare.write_text(json.dumps(_make_profile([("bar", 30.0, None)])), encoding="utf-8")
            prof_bar_exact.write_text(json.dumps(_make_profile([("bar(int*)", 30.0, None)])), encoding="utf-8")
            prof_mid.write_text(json.dumps(_make_profile([("mid_name", 30.0, None)])), encoding="utf-8")
            prof_foo_mid.write_text(json.dumps(_make_profile([("foo(int*)", 30.0, ["mid_name"])])), encoding="utf-8")
            prof_bar_mid.write_text(json.dumps(_make_profile([("mid_name", 30.0, ["bar"])])), encoding="utf-8")

            # 1. DIRECT COLLISION + TARGET TRANSITION: `bar -> foo(int*)` (2 REJECTs), then KEEP on `bar(int*)`!
            wm_dir = td_p / "wm_dir.json"
            for aid in ("r1", "r2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_dir), "--target", "foo(int*)",
                        "--profile-json", str(prof_foo_bar), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"h_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            # Before `bar(int*)` exists, bare `bar` blocks at 2 via `foo(int*)`
            p_pre = _cli([
                "dossier", "--kernel", "bar", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_bare), "--world-model", str(wm_dir), "--json",
            ])
            self.assertEqual(p_pre.returncode, 3)
            self.assertEqual(json.loads(p_pre.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Introduce distinct `bar(int*)` with a KEEP
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_dir), "--target", "bar(int*)",
                    "--profile-json", str(prof_bar_exact), "--id", "bk1",
                    "--kind", "structural", "--hypothesis", "keep_bar", "--status", "KEEP",
                ]).returncode,
                0,
            )
            # Identical bare `bar` query MUST NOW block as AMBIGUOUS (NEVER silently switch target & pass at 0!)
            p_post = _cli([
                "dossier", "--kernel", "bar", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_bare), "--world-model", str(wm_dir), "--json",
            ])
            self.assertEqual(p_post.returncode, 3, f"direct collision `bar` must block: {p_post.stdout}")
            self.assertEqual(json.loads(p_post.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            # Plain `world-model add --target bar` rejected (exit 2)
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_dir), "--target", "bar",
                    "--id", "bad1", "--kind", "structural", "--hypothesis", "h", "--status", "REJECT",
                ]).returncode,
                2,
            )
            # Exact overloads retain their own independent counts!
            p_foo_ex = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_foo), "--world-model", str(wm_dir), "--json",
            ])
            self.assertEqual(p_foo_ex.returncode, 3)
            self.assertEqual(json.loads(p_foo_ex.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            p_bar_ex = _cli([
                "dossier", "--kernel", "bar(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_exact), "--world-model", str(wm_dir), "--json",
            ])
            self.assertEqual(p_bar_ex.returncode, 0, p_bar_ex.stdout)
            self.assertEqual(json.loads(p_bar_ex.stdout)["gate"]["failed_structural_attempts"], 0)

            # 2. INDIRECT COLLISION (`bar -> mid_name -> foo(int*)` via dossier-bound attempts, then `bar(int*)`!)
            wm_ind = td_p / "wm_ind.json"
            dos_foo_mid = td_p / "dos_foo_mid.json"
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_foo_mid), "--world-model", str(wm_ind),
                    "--json-out", str(dos_foo_mid), "--json",
                ]).returncode,
                0,
            )
            for aid in ("ir1", "ir2"):
                self.assertEqual(
                    _cli([
                        "world-model", "add", "--file", str(wm_ind), "--target", "foo(int*)",
                        "--dossier-json", str(dos_foo_mid), "--id", aid,
                        "--kind", "structural", "--hypothesis", f"ih_{aid}", "--status", "REJECT",
                    ]).returncode,
                    0,
                )
            # Persist `bar -> mid_name` link
            _cli([
                "dossier", "--kernel", "mid_name", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_mid), "--world-model", str(wm_ind), "--json",
            ])
            # Before `bar(int*)`, bare `bar` blocks at 2 via transitive chain `bar -> mid_name -> foo(int*)`
            p_ind_pre = _cli([
                "dossier", "--kernel", "bar", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_bare), "--world-model", str(wm_ind), "--json",
            ])
            self.assertEqual(p_ind_pre.returncode, 3)
            self.assertEqual(json.loads(p_ind_pre.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")

            # Introduce distinct `bar(int*)` KEEP
            self.assertEqual(
                _cli([
                    "world-model", "add", "--file", str(wm_ind), "--target", "bar(int*)",
                    "--profile-json", str(prof_bar_exact), "--id", "ibk1",
                    "--kind", "structural", "--hypothesis", "keep_bar", "--status", "KEEP",
                ]).returncode,
                0,
            )
            # Bare `bar` MUST NOW block as AMBIGUOUS!
            p_ind_post = _cli([
                "dossier", "--kernel", "bar", "--arch", "sm_120a",
                "--profile-json", str(prof_bar_bare), "--world-model", str(wm_ind), "--json",
            ])
            self.assertEqual(p_ind_post.returncode, 3, f"indirect collision `bar` must block: {p_ind_post.stdout}")
            self.assertEqual(json.loads(p_ind_post.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")
            # `mid_name` still uniquely blocks at 2 via `foo(int*)`, exact `foo(int*)` blocks at 2, exact `bar(int*)` PASSES at 0!
            p_mid_q = _cli([
                "dossier", "--kernel", "mid_name", "--arch", "sm_120a",
                "--profile-json", str(prof_mid), "--world-model", str(wm_ind), "--json",
            ])
            self.assertEqual(p_mid_q.returncode, 3)
            self.assertEqual(json.loads(p_mid_q.stdout)["gate"]["status"], "BLOCK_HARD_STOP_ATTEMPTS")
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "bar(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_bar_exact), "--world-model", str(wm_ind), "--json",
                ]).returncode,
                0,
            )

            # 3. CYCLE WITH KNOWN OVERLOAD (`foo <-> stable_name` + known `foo(int*)`)
            wm_cyc = td_p / "wm_cyc_known.json"
            wm_cyc.write_text(json.dumps({
                "schema": "cuda-xray-world-model/1",
                "target": "foo(int*)",
                "canonical_target": "foo(int*)",
                "arch": "sm_120a",
                "proven_alias_map": {
                    "foo": ["stable_name"],
                    "stable_name": ["foo"],
                },
                "attempts": [
                    {"id": "k1", "target": "foo(int*)", "canonical_target": "foo(int*)", "kind": "structural", "hypothesis": "h", "status": "KEEP"},
                ],
            }), encoding="utf-8")
            prof_foo_bare = td_p / "prof_foo_bare.json"
            prof_st = td_p / "prof_st.json"
            prof_foo_bare.write_text(json.dumps(_make_profile([("foo", 30.0, None)])), encoding="utf-8")
            prof_st.write_text(json.dumps(_make_profile([("stable_name", 30.0, None)])), encoding="utf-8")

            # BOTH `foo` AND `stable_name` MUST block as AMBIGUOUS (cyclic)!
            for qk, pf in (("foo", prof_foo_bare), ("stable_name", prof_st)):
                pc = _cli([
                    "dossier", "--kernel", qk, "--arch", "sm_120a",
                    "--profile-json", str(pf), "--world-model", str(wm_cyc), "--json",
                ])
                self.assertEqual(pc.returncode, 3, f"cyclic {qk} must block: {pc.stdout}")
                self.assertEqual(json.loads(pc.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")

            # Exact `foo(int*)` stays independent & PASSES when no attempts exist under `foo` or `stable_name`
            self.assertEqual(
                _cli([
                    "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                    "--profile-json", str(prof_foo), "--world-model", str(wm_cyc), "--json",
                ]).returncode,
                0,
            )
            # Once a historical attempt exists under cyclic `stable_name`, exact `foo(int*)` fails closed conservatively!
            wm_cyc_att = json.loads(wm_cyc.read_text(encoding="utf-8"))
            wm_cyc_att["attempts"].append({
                "id": "ca1",
                "target": "stable_name",
                "canonical_target": "stable_name",
                "kind": "structural",
                "hypothesis": "old",
                "status": "REJECT",
            })
            wm_cyc.write_text(json.dumps(wm_cyc_att), encoding="utf-8")
            p_ex_cyc = _cli([
                "dossier", "--kernel", "foo(int*)", "--arch", "sm_120a",
                "--profile-json", str(prof_foo), "--world-model", str(wm_cyc), "--json",
            ])
            self.assertEqual(p_ex_cyc.returncode, 3)
            self.assertEqual(json.loads(p_ex_cyc.stdout)["gate"]["status"], "BLOCK_AMBIGUOUS_KERNEL")


if __name__ == "__main__":
    unittest.main()
