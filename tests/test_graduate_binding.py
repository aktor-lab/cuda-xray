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
