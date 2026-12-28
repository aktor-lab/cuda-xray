#![forbid(unsafe_code)]

use cuda_xray_parser::{parse_ptx, parse_sass};
use std::io::{self, Read};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let parser = match (args.next().as_deref().and_then(|s| s.to_str()), args.next()) {
        (Some("ptx"), None) => parse_ptx,
        (Some("sass"), None) => parse_sass,
        _ => return Err("Usage: cuda-xray-parser <ptx|sass> < input".into()),
    };
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    serde_json::to_writer(io::stdout().lock(), &parser(&text))?;
    println!();
    Ok(())
}
