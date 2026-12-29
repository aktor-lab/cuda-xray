"""Summary-only runners need real evidence for the selected parity mode."""
import json
import subprocess

import pytest

from cuda_xray.bench_kernel import run_bench_kernel
from cuda_xray.tournament import run_bench_tournament


def screen(tmp_path, mode, metrics, tournament):
    base, cand = tmp_path / "base.bin", tmp_path / "cand.bin"
    for path in (base, cand):
        path.touch()

    def runner(cmd, **kwargs):
        us = 100 if cmd[0] == str(base) else 60
        payload = {"median_us": us, **metrics}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    opts = dict(baseline=base, shapes=["N=4"], run_fn=runner, parity_mode=mode, skip_dev_check=True)
    if tournament:
        return run_bench_tournament(variants=[str(cand)], **opts)
    return run_bench_kernel(candidate=cand, **opts)


@pytest.mark.parametrize("tournament", [False, True])
@pytest.mark.parametrize("mode", ["kl_tol", "bit_exact"])
def test_empty_metrics_cannot_win(tmp_path, tournament, mode):
    result = screen(tmp_path, mode, {"parity_ok": True}, tournament)
    assert result["ok"] is False
    assert result.get("winner") != "cand"


@pytest.mark.parametrize("tournament", [False, True])
def test_reported_parity_is_mode_specific(tmp_path, tournament):
    metrics = {"max_abs": 0.0, "nonfinite_count": 0}
    for mode, extra, valid in (
        ("kl_tol", {}, False),
        ("kl_tol", {"kl_divergence": 1e-5}, True),
        ("kl_tol", {"kl_delta": 0, "kl_divergence": 1}, False),
        ("kl_tol", {"kl_delta": -1}, False),
        ("kl_tol", {"kl_delta": float("nan")}, False),
        ("kl_tol", {"kl_delta": 0, "nonfinite_count": 2}, False),
        ("kl_tol", {"kl_delta": 0, "parity_ok": False}, False),
        ("bit_exact", {}, False),
        ("bit_exact", {"all_bitwise_equal": True}, True),
        ("bit_exact", {"bitwise_match": True, "bit_exact": False}, False),
        ("bit_exact", {"bitwise_match": "true"}, False),
        ("bit_exact", {"bitwise_match": True, "max_abs": 1e-9}, False),
        ("bit_exact", {"bitwise_match": True, "nonfinite_count": None}, False),
        ("bit_exact", {"bitwise_match": True, "rel_l2": 0.1}, False),
    ):
        result = screen(tmp_path, mode, {**metrics, **extra}, tournament)
        assert result["ok"] is valid, (mode, extra, result)
