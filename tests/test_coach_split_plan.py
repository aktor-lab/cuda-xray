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


def test_csv_split_generates_missing_report(tmp_path):
    trace = tmp_path / "summary with spaces.csv"
    trace.write_text("Time (%),Total Time (ns),Instances,Name\n"
                     "40,4000000,4,gemv_a\n35,3500000,7,attention_b\n25,2500000,2,router_c\n")
    result = run_next(trace)
    steps = result["coach"]["batch_workflow"]["steps"]
    prepare, split = (shlex.split(cmd)[2:] for cmd in steps[0]["commands"][:2])
    assert prepare[0] == "inspect"
    assert main(prepare) == 0
    assert split[0] == "split-plan"
    assert main(split) == 0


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
