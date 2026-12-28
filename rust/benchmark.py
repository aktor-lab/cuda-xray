"""Reproducible, warm in-memory Python/Rust parser measurements on Linux."""
import json
from pathlib import Path
import sys


def cpu_ns():
    return int(Path("/proc/self/schedstat").read_text().split()[0])


def worker(kind, path, iterations):
    from cuda_xray.analyzer import parse_ptx, parse_sass

    parse = {"ptx": parse_ptx, "sass": parse_sass}[kind]
    text = Path(path).read_text(encoding="utf-8")
    reference = parse(text)
    start = cpu_ns()
    for _ in range(int(iterations)):
        parse(text)
    elapsed = cpu_ns() - start
    status = Path("/proc/self/status").read_text()
    peak_kib = int(next(line.split()[1] for line in status.splitlines() if line.startswith("VmHWM:")))
    print(json.dumps([elapsed, peak_kib, reference]))


def benchmark():
    import hashlib
    import statistics
    import subprocess
    import tempfile

    from fixtures import fixture

    iterations = 5
    trials = 6
    commands = {
        "python": [sys.executable, __file__, "--worker"],
        "rust": [Path(__file__).parent / "target/release/examples/measure"],
    }
    with tempfile.TemporaryDirectory() as directory:
        for kind in ("ptx", "sass"):
            path = Path(directory) / kind
            data = fixture(kind).encode()
            path.write_bytes(data)
            rows = {name: [] for name in commands}
            reference = None
            for i in range(trials):
                for name in (list(commands) if i % 2 == 0 else list(reversed(commands))):
                    cmd = [*commands[name], kind, path, str(iterations)]
                    ns, kib, result = json.loads(subprocess.check_output(cmd, timeout=30))
                    if reference is None:
                        reference = result
                    if result != reference:
                        raise ValueError(f"{name} {kind} output changed in trial {i}")
                    rows[name].append((ns / iterations / 1e6, kib))
            print(kind, len(data), hashlib.sha256(data).hexdigest(),
                  sum(st["total_instructions"] for st in reference[1].values()), "instructions")
            for name, samples in rows.items():
                cpu, peak = zip(*samples)
                print(name, "ms/parse", [round(x, 3) for x in cpu], "peak KiB", list(peak),
                      "medians", round(statistics.median(cpu), 3), statistics.median(peak))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    else:
        benchmark()
