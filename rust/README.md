# CPU PTX and SASS parser

The optional `cuda-xray-parser` crate provides `parse_ptx(&str)` and
`parse_sass(&str)`. Both return an optional architecture and a sorted map
of function names to instruction statistics. Their JSON output matches
the corresponding functions in `cuda_xray.analyzer`. The library, CLI and
benchmark worker forbid unsafe Rust. The Python package runs independently.

## Build and compare

From the repository root, use a local Cargo registry cache with the locked
dependencies for an offline build. Use the default `rust/target` directory
for the tests and benchmark.

```sh
export CUDA_VISIBLE_DEVICES="" CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=1
export PYTHONPATH="$PWD/src"
(
    set -e
    cd rust
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    cargo test
    cargo build --release --locked
    cargo build --release --locked --example measure
)
python3 -m unittest discover -s tests -p test_rust_parity.py -v
```

The two differential tests skip when the release binary is absent.
They compare the complete architecture, symbol set and nested statistics
on seeded inputs, malformed text and literal samples from the Python tests.
Rebuild the binary after changing Rust sources.

```sh
rust/target/release/cuda-xray-parser ptx < kernel.ptx
rust/target/release/cuda-xray-parser sass < dump.sass
```

The CLI reads UTF-8 and writes one JSON array `[architecture, functions]`.
Bad arguments and invalid UTF-8 fail with diagnostics on stderr. These
are tolerant text parsers. Incomplete PTX bodies and prototypes are skipped,
the last definition wins for duplicate names, and SASS instructions before
a function header appear under `<anonymous>`. Dynamic barrier operands
count as instructions without contributing a literal barrier ID.
Use the Python workflow for compilation, occupancy and synchronization checks.

## Reproduce the Linux benchmark

Use the build above and choose one CPU from the process affinity mask.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
nice -n 10 ionice -c2 -n7 taskset -c "$cpu" python3 rust/benchmark.py
```

`fixtures.py` generates synthetic text with seed 417, eight functions and
2,048 instructions per function. The driver prints the byte counts,
SHA-256 hashes and instruction totals, then checks the warm-up result of
every worker against the first Python result. Each language runs in six
fresh processes per format, alternating the starting language. Each worker
reads the same input once, keeps one warm-up result and times five parses.

CPU milliseconds per parse come from the single thread's scheduled runtime
in `/proc/self/schedstat`. Timing excludes startup, file reads, the warm-up
and JSON transport. Peak RSS is Linux `VmHWM` in KiB before serialization and
includes runtime, imports, input and retained results. Compare medians and
inspect all samples for variability. CPU frequency, interpreter and allocator
can change the result. The samples measure only text processing.
