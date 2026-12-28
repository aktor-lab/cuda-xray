#![forbid(unsafe_code)]
//! CPU-only statistics for PTX entry bodies and cuobjdump SASS functions.
//! These are instruction observations, not assembler or verification results.

use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

mod ptx;
mod sass;
pub use ptx::parse_ptx;
pub use sass::parse_sass;

pub type Analysis = (Option<String>, BTreeMap<String, Stats>);

#[derive(Default, Debug, Serialize)]
pub struct Stats {
    pub source: &'static str,
    pub total_instructions: usize,
    pub bar_sync_count: usize,
    pub distinct_barriers_used: usize,
    pub allocated_barriers_est: u64,
    pub bsync_count: usize,
    pub depbar_count: usize,
    pub warpsync_count: usize,
    pub membar_count: usize,
    pub local_loads: usize,
    pub local_stores: usize,
    pub global_loads: Widths,
    pub global_stores: Widths,
    pub shared_loads: Widths,
    pub shared_stores: Widths,
    pub cache_policy_hints: CacheHints,
    pub async_copy_count: usize,
    pub tma_count: usize,
    pub tma_control_count: usize,
    pub pdl_count: usize,
    pub shfl_count: usize,
    pub atomic_count: usize,
    pub tensor_ops: TensorOps,
    pub fp8_ops: usize,
    pub nvfp4_ops: usize,
    #[serde(skip)]
    barrier_ids: BTreeSet<u32>,
}

#[derive(Default, Debug, Serialize)]
pub struct Widths {
    #[serde(rename = "256b")]
    pub b256: usize,
    #[serde(rename = "128b")]
    pub b128: usize,
    #[serde(rename = "64b")]
    pub b64: usize,
    #[serde(rename = "32b")]
    pub b32: usize,
    #[serde(rename = "16b")]
    pub b16: usize,
    #[serde(rename = "8b")]
    pub b8: usize,
    pub other: usize,
    pub total: usize,
}

#[derive(Default, Debug, Serialize)]
pub struct CacheHints {
    pub l2_evict_first: usize,
    pub l2_evict_last: usize,
    pub l1_no_allocate: usize,
    pub createpolicy_evict_first: usize,
    pub createpolicy_evict_last: usize,
}

#[derive(Default, Debug, Serialize)]
pub struct TensorOps {
    pub hmma: usize,
    pub imma: usize,
    pub qmma: usize,
    pub omma: usize,
    pub dmma: usize,
    pub mma_sync: usize,
    pub wgmma: usize,
    pub tcgen05: usize,
}

impl Widths {
    fn record(&mut self, bits: usize) {
        self.total += 1;
        let bucket = match bits {
            256.. => &mut self.b256,
            128.. => &mut self.b128,
            64 => &mut self.b64,
            32 => &mut self.b32,
            16 => &mut self.b16,
            8 => &mut self.b8,
            _ => &mut self.other,
        };
        *bucket += 1;
    }
}

impl Stats {
    fn new(source: &'static str) -> Self {
        Self {
            source,
            ..Self::default()
        }
    }

    fn barrier(&mut self, operands: &str) {
        self.bar_sync_count += 1;
        let token = operands.split(',').next().unwrap_or_default().trim();
        let (digits, radix) = match token
            .strip_prefix("0x")
            .or_else(|| token.strip_prefix("0X"))
        {
            Some(hex) => (hex, 16),
            None => (token, 10),
        };
        if digits.starts_with('+') {
            return;
        }
        if let Ok(id) = u32::from_str_radix(digits, radix) {
            self.barrier_ids.insert(id);
            self.distinct_barriers_used = self.barrier_ids.len();
            self.allocated_barriers_est = self.allocated_barriers_est.max(u64::from(id) + 1);
        }
    }
}

fn contains_any(op: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| op.contains(needle))
}
fn starts_any(op: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|prefix| op.starts_with(prefix))
}
