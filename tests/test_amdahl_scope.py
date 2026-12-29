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


def test_kernel_estimate_is_independent_of_profile_row_limit(tmp_path):
    from cuda_xray.profiler import parse_nsys_sqlite
    from test_multi_kernel_experiments import _create_synthetic_nsys_sqlite

    path = tmp_path / "trace.sqlite"
    _create_synthetic_nsys_sqlite(path, [
        (i * 4000000, (i + 1) * 4000000, 1, name, name, name)
        for i, name in enumerate("abcdefgh")
    ])
    for limit in (1, 8):
        timeline = parse_nsys_sqlite(path, top_n=limit, app_wall_us=100000)
        trace = tmp_path / "profile.json"
        trace.write_text(json.dumps({"timeline": timeline}))
        row = run_next(trace)["top_kernels"][0]
        assert row["kernel_share_pct"] == 12.5
        assert row["max_kernel_gain_2x_pct"] == 6.6667
        assert row["max_e2e_gain_2x_pct"] == 2.0408


def test_external_wall_time_requires_positive_provenance(tmp_path):
    metadata = dict(whole_application_e2e_established=True, app_wall_us=100000,
                    app_e2e_denominator="verified_external_process_wall_receipt_us")
    for verified, bound in ((True, True), (False, True), (True, False), (False, False)):
        report = inspect_profile(tmp_path, **metadata, app_wall_receipt_verified=verified,
                                 provenance_bound=bound)
        expected = 2.0408 if verified and bound else None
        assert report["top_kernels"][1]["max_e2e_gain_2x_pct"] == expected


def test_skip_micro_keeps_checked_target_out_of_race(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"checked_kernels": {"gemv_a": "GO_TO_GPU"}}))
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"timeline": {
        "top_kernels": [{"kernel": "gemv_a", "total_us": 4000, "calls": 10}],
        "wall_span_us": 4000, "whole_application_e2e_established": True,
        "app_wall_us": 100000, "app_e2e_denominator": "same_run_process_wall_us",
    }}))
    report = run_next(trace, state_file=state)
    assert report["top_kernels"][0]["amdahl_skip_micro"]
    assert report["coach"]["recommended_verb"] != "race"
    assert "cuda-xray race" not in (report["recommended_next_command"] or "")


def test_format_next_action_card_handles_legacy_amdahl_gate_without_basis():
    from cuda_xray.agent_workflow import format_next_action_card

    legacy_next = {
        "ok": True,
        "input_path": "/tmp/legacy_trace.json",
        "summary": {
            "gpu_busy_pct": 95.0,
            "gpu_idle_pct": 5.0,
            "total_launches": 100,
            "host_sync_calls": 0,
            "top3_kernel_share_pct": 96.0,
            "top3_max_theoretical_speedup": 25.0,
        },
        "bottleneck": {
            "short_name": "main_gemm",
            "exclusive_ms": 96.0,
            "kernel_share_pct": 96.0,
            "calls": 50,
            "avg_us": 1920.0,
            "graph_calls": 0,
            "eager_calls": 50,
            "max_theoretical_speedup": 25.0,
        },
        "tier": "TIER 1 MEMORY/L2",
        "diagnosis": "Memory bound",
        "rewrite_hint": "Vectorize loads",
        "amdahl_gate": {
            "skipped_micro_count": 2,
            "skipped_micro_kernels": [
                {
                    "short_name": "micro_legacy",
                    "kernel_share_pct": 4.0,
                    "max_e2e_gain_2x_pct": 2.0408,
                },
                {
                    "short_name": "micro_no_gain",
                    "kernel_share_pct": 1.0,
                },
            ],
        },
    }
    card = format_next_action_card(legacy_next)
    assert "Amdahl GPU kernel time Gate (PRIORITY: AMDAHL_SKIP_MICRO" in card
    assert "micro_legacy (4.00% -> <=+2.04% GPU kernel time)" in card
    assert "micro_no_gain (1.00% -> n/a GPU kernel time)" in card
