"""A graduation plan must never fall through to a benchmark or scaffold."""
from contextlib import redirect_stderr
from io import StringIO

from cuda_xray.cli import main


def test_dry_run_plan_requires_graduation_before_any_work(tmp_path):
    for command in ("bench-kernel", "race"):
        for mode in ([], ["--tournament"], ["--scaffold", str(tmp_path / "kernel.cu")]):
            err = StringIO()
            with redirect_stderr(err):
                status = main([command, "--dry-run-plan", *mode])
            assert status == 1
            assert "--dry-run-plan requires --graduate" in err.getvalue()
            assert not (tmp_path / "kernel.cu").exists()


def test_dry_run_plan_cannot_write_a_scaffold(tmp_path):
    path = tmp_path / "bench.cu"
    err = StringIO()
    with redirect_stderr(err):
        status = main(["race", "--graduate", "--dry-run-plan", "--scaffold", "bench", "--out", str(path)])
    assert status == 1
    assert "--scaffold" in err.getvalue()
    assert not path.exists()
