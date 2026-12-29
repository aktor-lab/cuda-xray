import json

import pytest

from cuda_xray.agent_workflow import run_graduate
from graduate_support import linked_receipts


@pytest.fixture
def inputs(tmp_path):
    ptx = tmp_path / "k.ptx"
    ptx.write_text(".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry my_k() { ret; }\n")
    binary = tmp_path / "cand.bin"
    binary.write_bytes(b"winner")
    pick, diff = tmp_path / "pick.json", tmp_path / "diff.json"
    linked_receipts(binary, "my_k", pick, diff)
    return dict(ptx_path=ptx, arch="sm_120a", entry="my_k", pick_json=pick, diff_receipt=diff, binary_path=binary)


def test_graduation_binds_the_current_binary(inputs):
    assert run_graduate(**inputs)["ok"]
    inputs["binary_path"].write_bytes(b"replaced")
    result = run_graduate(**inputs)
    assert not result["ok"]
    assert not result["gates"]["receipt_binding"]["ok"]


@pytest.mark.parametrize("mutation", ["binary", "altered_case", "other_diff", "wrong_label", "wrong_entry",
                                      "device", "missing_gain", "nan_gain", "small_exact", "raw_timing"])
def test_unlinked_evidence_is_blocked(inputs, mutation):
    pick_path, diff_path = inputs["pick_json"], inputs["diff_receipt"]
    pick, diff = json.loads(pick_path.read_text()), json.loads(diff_path.read_text())
    if mutation == "binary":
        del inputs["binary_path"]
    elif mutation == "altered_case":
        diff["cases_passed"] = 0
    elif mutation == "other_diff":
        pick["diff_receipt_sha256"] = "a" * 64
    elif mutation == "wrong_label":
        pick["winner_label"] = "base"
    elif mutation == "wrong_entry":
        inputs["entry"] = "unrelated"
    elif mutation == "device":
        pick["observed_device_uuid"] = "GPU-22222222-2222-2222-2222-222222222222"
    elif mutation == "raw_timing":
        pick["raw_samples"][0]["median_us"] *= 2
    else:
        for stats in (pick["winner_stats"], pick["comparisons"]["cand"]):
            stats["geom_speedup_pct_exact"] = {"nan_gain": float("nan"), "small_exact": 2.9999,
                                                "missing_gain": None}[mutation]
    pick_path.write_text(json.dumps(pick))
    diff_path.write_text(json.dumps(diff))
    result = run_graduate(**inputs)
    assert result["verdict"] == "BLOCKED_FROM_GRADUATION"
    if mutation in ("missing_gain", "nan_gain", "small_exact"):
        assert not result["gates"]["abba_timing"]["ok"]


@pytest.mark.parametrize(("field", "value"), [
    ("runner_raw_samples_us", [300.0] * 3), ("iters", 2), ("temp_c", 150.0),
    ("binary_sha256", "f" * 64), ("device_uuid", "GPU-wrong"),
    ("telemetry_device_uuid", "GPU-wrong"), ("slot", "r0_s1_base"),
])
def test_contradictory_slot_evidence(inputs, field, value):
    path = inputs["pick_json"]
    pick = json.loads(path.read_text())
    pick["raw_samples"][0][field] = value
    path.write_text(json.dumps(pick))
    assert not run_graduate(**inputs)["gates"]["receipt_binding"]["ok"]


def test_significant_runner_up_is_not_the_winner(inputs):
    path = inputs["pick_json"]
    linked_receipts(inputs["binary_path"], "my_k", path, inputs["diff_receipt"], faster=True)
    pick = json.loads(path.read_text())
    assert pick["winner_label"] == "fast"
    assert pick["comparisons"]["cand"]["multiplicity_adjusted_significant"]
    pick.update(winner_label="cand", winner_stats=pick["comparisons"]["cand"],
                winner_binary_sha256=pick["variant_hashes"]["cand"])
    path.write_text(json.dumps(pick))
    assert not run_graduate(**inputs)["gates"]["receipt_binding"]["ok"]


def test_linked_non_bitwise_kl_win(inputs):
    linked_receipts(inputs["binary_path"], "my_k", inputs["pick_json"], inputs["diff_receipt"], perturb=True)
    assert json.loads(inputs["diff_receipt"].read_text())["all_bitwise_equal"] is False
    assert run_graduate(**inputs)["ok"]


@pytest.mark.parametrize("bad_case", [False, True])
def test_kl_must_match_cases_and_bound(inputs, bad_case):
    from cuda_xray.diff_tester import compute_receipt_sha256

    path, evidence = inputs["pick_json"], inputs["diff_receipt"]
    linked_receipts(inputs["binary_path"], "my_k", path, evidence, perturb=True)
    pick, diff = json.loads(path.read_text()), json.loads(evidence.read_text())
    delta = diff["tolerance"]["max_kl"] + 1
    diff["kl_delta"] = delta
    if bad_case:
        diff["variants"][0]["cases"][0]["comparison"]["kl_delta"] = delta
    digest = compute_receipt_sha256(diff)
    diff.update(receipt_sha256=digest, receipt_digest=digest)
    pick.update(diff_receipt_sha256=digest, diff_receipt_digest=digest)
    path.write_text(json.dumps(pick))
    evidence.write_text(json.dumps(diff))
    # A looser caller cap cannot override the bound recorded by diff-test.
    result = run_graduate(**inputs, max_kl=2.0)
    assert not result["ok"]
    assert any("KL" in issue for issue in result["gates"]["receipt_binding"]["issues"])


@pytest.mark.parametrize("change", ["base_shape", "tolerance", "missed_comparison", "case_count"])
def test_graduation_reconciles_workload_and_completed_cases(inputs, change):
    from cuda_xray.diff_tester import compute_receipt_sha256

    path, evidence = inputs["pick_json"], inputs["diff_receipt"]
    pick, diff = json.loads(path.read_text()), json.loads(evidence.read_text())
    if change == "base_shape":
        pick["base_shape"] = {"N": 512}
    elif change == "tolerance":
        pick["tolerance"]["max_kl"] = 1
    elif change == "missed_comparison":
        diff["variants"][0]["cases"][0]["comparison_executed"] = False
    else:
        diff.update(cases_executed=0, cases_passed=0)
    digest = compute_receipt_sha256(diff)
    diff.update(receipt_sha256=digest, receipt_digest=digest)
    pick.update(diff_receipt_sha256=digest, diff_receipt_digest=digest)
    path.write_text(json.dumps(pick))
    evidence.write_text(json.dumps(diff))
    assert not run_graduate(**inputs)["gates"]["receipt_binding"]["ok"]


@pytest.mark.parametrize("change", ["copy", "overlap", "nonce", "interval", "provenance", "flush",
                                    "warmup", "rounds", "outside"])
def test_graduation_requires_distinct_valid_observations(inputs, change):
    path = inputs["pick_json"]
    pick = json.loads(path.read_text())
    first, second = pick["raw_samples"][1:3]
    if change in ("copy", "overlap"):
        # Consecutive observations of the same arm have identical timings here.
        second.update(first, slot=second["slot"],
                      run_nonce=first["run_nonce"] if change == "copy" else second["run_nonce"])
    elif change == "nonce":
        second["run_nonce"] = first["run_nonce"]
    elif change == "interval":
        first["telemetry_sample_intervals_s"] = [[0, 0.1]]
    elif change == "outside":
        first["measurement_start_s"] = 0
    elif change == "provenance":
        first["telemetry_provenance_ok"] = False
    elif change == "flush":
        first["l2_flushed_bytes"] = 0
    elif change == "warmup":
        first["warmup"] = 0
    else:
        pick["per_round_variant_us"]["cand"][0] = 300
    path.write_text(json.dumps(pick))
    assert not run_graduate(**inputs)["gates"]["receipt_binding"]["ok"]


def test_bit_exact_receipts_are_still_eligible(inputs):
    linked_receipts(inputs["binary_path"], "my_k", inputs["pick_json"], inputs["diff_receipt"],
                    mode="bit_exact")
    result = run_graduate(**inputs, parity_mode="bit_exact")
    assert result["ok"], result["failed_gates"]
