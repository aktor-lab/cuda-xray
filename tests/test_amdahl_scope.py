import json

import pytest

from cuda_xray.agent_workflow import run_next


def inspect_profile(tmp_path, **metadata):
    trace = tmp_path / "profile.json"
    timeline = {"wall_span_us": 30000, "top_kernels": [
        {"kernel": "large", "total_us": 16000},
        {"kernel": "small", "total_us": 4000},
    ], **metadata}
    trace.write_text(json.dumps({"timeline": timeline}))
    return run_next(trace)


@pytest.mark.parametrize("metadata", [
    {}, {"app_wall_us": 100000},
    {"whole_application_e2e_established": True, "app_wall_us": 1000,
     "app_e2e_denominator": "same_run_process_wall_us"},
])
def test_trace_span_cannot_substitute_for_process_wall(tmp_path, metadata):
    report = inspect_profile(tmp_path, **metadata)
    row = report["top_kernels"][1]
    assert row["max_e2e_gain_2x_pct"] is None
    assert row["max_kernel_gain_2x_pct"] == 11.1111
    assert not row["amdahl_skip_micro"]
    assert "GPU" in row["roi_note"]


def test_process_wall_and_kernel_shares_have_distinct_ceilings(tmp_path):
    report = inspect_profile(tmp_path, whole_application_e2e_established=True,
                             app_wall_us=100000, app_e2e_denominator="same_run_process_wall_us")
    row = report["top_kernels"][1]
    assert row["max_kernel_gain_2x_pct"] == 11.1111
    assert row["app_e2e_share_pct"] == 4
    assert row["max_e2e_gain_2x_pct"] == 2.0408
    assert row["amdahl_skip_micro"]
    assert "2.04% E2E" in report["action_card"]


def test_zero_exclusive_time_and_unrounded_gate(tmp_path):
    trace = tmp_path / "edge.json"
    trace.write_text(json.dumps({"kernels": [
        {"kernel": "large", "total_us": 941748},
        {"kernel": "borderline", "total_us": 58252},
        {"kernel": "overlapped", "total_us": 10000, "exclusive_us": 0},
    ]}))
    result = run_next(trace)
    rows = {r["short_name"]: r for r in result["top_kernels"]}
    assert rows["overlapped"]["kernel_share_pct"] == 0
    assert rows["borderline"]["max_kernel_gain_2x_pct"] == 3.0
    assert rows["borderline"]["amdahl_skip_micro"]
