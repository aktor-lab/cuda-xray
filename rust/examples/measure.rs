#![forbid(unsafe_code)]

//! Single-threaded Linux worker for benchmark.py.
use cuda_xray_parser::{parse_ptx, parse_sass};
use std::fs;
use std::hint::black_box;

fn cpu_ns() -> u64 {
    fs::read_to_string("/proc/self/schedstat")
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [kind, path, count] = &args[..] else {
        return Err("expected format, path, iterations".into());
    };
    let parse = match kind.as_str() {
        "ptx" => parse_ptx,
        "sass" => parse_sass,
        _ => return Err("invalid format".into()),
    };
    let text = fs::read_to_string(path)?;
    let iterations: usize = count.parse()?;
    let reference = parse(&text);
    let start = cpu_ns();
    for _ in 0..iterations {
        black_box(parse(black_box(&text)));
    }
    let elapsed = cpu_ns() - start;
    let status = fs::read_to_string("/proc/self/status")?;
    let peak_kib: u64 = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .ok_or("no peak RSS")?
        .parse()?;
    serde_json::to_writer(std::io::stdout().lock(), &(elapsed, peak_kib, reference))?;
    Ok(())
}
