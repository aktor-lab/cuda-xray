# Contributing to CUDA X-Ray

Search existing issues and pull requests for the command or verdict you want
to change. If a report already covers it, add a small example or new evidence
there. Otherwise, open a focused issue or propose a focused patch.

## Reporting a problem

A useful report answers four questions.

1. **Where did you see it?** Include the commit or package version, command,
   Python version and OS. Add the GPU, driver and CUDA version when relevant.
2. **How can someone reproduce it?** Give the smallest command and fixture
   that show the problem. Use a temporary directory for examples that write files.
3. **What happened?** Include the observed result and the expected output or
   exit code. Label observations from source review if you have not run the command.
4. **Why does it matter?** Explain which decision, result or workflow it affects.

Remove credentials, private paths, inputs and identifying data. Synthetic
profiles and short log excerpts are often enough. Check traces and receipts
for embedded command lines and environment data before sharing them.

## Preparing a change

Start a branch from current main. Keep each patch focused. For a bug fix,
include a regression test at the public interface and a passing control.
Explain any compatibility changes, particularly for machine-readable reports.
Link the issue if one exists and include the checks you ran, their results
and anything you could not verify.

For changes to flags, verdicts or runner output, update the relevant
[reference](skills/cuda-xray/references/VERDICTS_AND_GATES.md) and follow
the [skill design contract](docs/SKILL_DESIGN_CONTRACT.md).

## Running the CPU checks

The [CI workflow](.github/workflows/tests.yml) runs pytest on Linux with
Python 3.10 and 3.12. From the repository root in a clean virtual environment,
install the package and test runner, then run the checks with CUDA hidden.

```sh
python -m pip install pytest -e .
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
bash -n skills/cuda-xray/scripts/cuda-xray
cuda-xray --help >/dev/null
./skills/cuda-xray/scripts/cuda-xray --help >/dev/null
python -m pytest -q
```

## Reporting performance

If a patch makes a performance claim, give the baseline and candidate
revisions, workload and shapes, device and software versions, correctness
criteria, warmup, trial order and spread. Report kernel timing separately
from application throughput. Say what was measured and what was estimated.
Include regressions and inconclusive runs along with wins.
