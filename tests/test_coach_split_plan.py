"""Run coach suggestions through the CLI, including paths that need shell quoting."""
import json
import shlex

from cuda_xray.agent_workflow import run_next
from cuda_xray.cli import main


def test_profile_split_uses_the_saved_ranking(tmp_path):
    trace = tmp_path / "raw profile.json"
    trace.write_text(json.dumps({"kernels": [
        {"kernel": name, "calls": 10, "total_us": 1000}
        for name in ("gemv_a", "attention_b", "router_c")
    ]}))
    report = tmp_path / "agent's ranking.json"
    result = run_next(trace, out_path=report)
    steps = result["coach"]["batch_workflow"]["steps"]
    command = shlex.split(steps[0]["commands"][0])
    assert command[1:3] == ["cuda-xray", "split-plan"]
    assert command[3:5] == ["--next-json", str(report)]
    assert main(command[2:]) == 0
    assert not any("--baseline" in cmd for cmd in steps[2]["commands"])
    assert "attribute_nsys" not in steps[2]["name"]
    assert "attribute-nsys" not in result["coach"]["rationale"]


def test_csv_split_generates_missing_report(tmp_path, capsys):
    trace = tmp_path / "summary with spaces.csv"
    trace.write_text("Time (%),Total Time (ns),Instances,Name\n"
                     "40,4000000,4,gemv_a\n35,3500000,7,attention_b\n25,2500000,2,router_c\n")
    result = run_next(trace, chip="rtx_4090")
    steps = result["coach"]["batch_workflow"]["steps"]
    prepare, split = (shlex.split(cmd)[2:] for cmd in steps[0]["commands"][:2])
    assert prepare[0] == "inspect"
    assert main(prepare) == 0
    capsys.readouterr()
    assert split[0] == "split-plan"
    assert main(split) == 0
    assert json.loads(capsys.readouterr().out)["arch"] == "sm_89"


def test_sqlite_split_keeps_a_quoted_path_and_attribution(tmp_path):
    from test_multi_kernel_experiments import _create_synthetic_nsys_sqlite

    trace = tmp_path / "GPU's trace.sqlite"
    _create_synthetic_nsys_sqlite(trace, [
        (i * 1000000, (i + 1) * 1000000, 1, name, name, name)
        for i, name in enumerate(("gemv_a", "attention_b", "router_c"))
    ])
    steps = run_next(trace)["coach"]["batch_workflow"]["steps"]
    split = shlex.split(steps[0]["commands"][0])[2:]
    assert split[1:3] == ["--sqlite", str(trace)]
    assert main(split) == 0
    assert shlex.split(steps[2]["commands"][1])[3:5] == ["--baseline", str(trace)]


def test_split_preserves_window_and_gpu_with_or_without_saved_report(tmp_path, capsys):
    from test_multi_kernel_experiments import _create_synthetic_nsys_sqlite

    trace = tmp_path / "device's trace.sqlite"
    _create_synthetic_nsys_sqlite(trace, [(0, 100000000, 1, "startup", "startup", "startup")] + [
        ((100+i)*1000000, (101+i)*1000000, 1, name, name, name)
        for i, name in enumerate(("gemv_a", "attention_b", "router_c"))
    ])
    for out in (None, tmp_path / "saved report.json"):
        report = run_next(trace, chip="rtx_4090", min_ts_ms=100, out_path=out)
        commands = report["coach"]["batch_workflow"]["steps"][0]["commands"]
        for cmd in commands:
            argv = shlex.split(cmd)[2:]
            assert main(argv) == 0
            stdout = capsys.readouterr().out
            if argv[0] == "split-plan":
                plan = json.loads(stdout)
                assert plan["arch"] == "sm_89"
                assert plan["chip"] == "rtx_4090"
                assert plan["slices"][0]["short_name"] == report["top_kernels"][0]["short_name"] == "gemv_a"
                if out:
                    assert argv[1:3] == ["--next-json", str(out)]
                break
        else:
            raise AssertionError("No split command generated")


def test_mapped_source_remains_one_argument(tmp_path):
    source = tmp_path / "kernel's file.cu"
    source.write_text("__global__ void gemv_a(int* a) { a[0] = 1; }\n")
    trace = tmp_path / "profile.json"
    trace.write_text(json.dumps({"kernels": [{"kernel": "gemv_a", "calls": 1, "total_us": 1000}]}))
    report = run_next(trace, src_dir=tmp_path)
    assert str(source) in shlex.split(report["recommended_next_command"])
    assert str(source) in shlex.split(report["next_command"])
