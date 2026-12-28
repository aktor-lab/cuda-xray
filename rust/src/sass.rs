use super::{contains_any, starts_any, Analysis, Stats};
use regex::Regex;
use std::collections::BTreeMap;
use std::sync::LazyLock;

static ARCH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)code\s+for\s+(sm_\d+[a-z]?)").unwrap());
static TARGET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*\.target\s+(sm_\d+[a-z]?)").unwrap());
static FUNCTION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*Function\s*:\s*(\S+)").unwrap());
static INST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P(?:[0-9]+|T)\s+)?([A-Z][A-Z0-9_.]+)([^;]*)")
        .unwrap()
});

/// Parse cuobjdump text. Instructions before the first function are anonymous.
pub fn parse_sass(text: &str) -> Analysis {
    let mut arch = None;
    let mut functions = BTreeMap::new();
    let mut current = None;
    for line in text.split([
        '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
    ]) {
        if arch.is_none() {
            if let Some(cap) = ARCH.captures(line).or_else(|| TARGET.captures(line)) {
                arch = Some(cap[1].to_lowercase());
                continue;
            }
        }
        if let Some(cap) = FUNCTION.captures(line) {
            let name = cap[1].to_owned();
            functions.insert(name.clone(), Stats::new("sass"));
            current = functions.get_mut(&name);
            continue;
        }
        if let Some(cap) = INST.captures(line) {
            if current.is_none() {
                current = Some(
                    functions
                        .entry("<anonymous>".to_string())
                        .or_insert_with(|| Stats::new("sass")),
                );
            }
            count(current.as_mut().unwrap(), &cap[1], &cap[2]);
        }
    }
    (arch, functions)
}

fn width(op: &str) -> usize {
    if contains_any(op, &[".256", ".V8"]) {
        256
    } else if contains_any(op, &[".128", ".V4"]) {
        128
    } else if contains_any(op, &[".64", ".V2"]) {
        64
    } else if contains_any(op, &[".U16", ".S16", ".16"]) {
        16
    } else if contains_any(op, &[".U8", ".S8", ".8"]) {
        8
    } else {
        32
    }
}

fn count(st: &mut Stats, op: &str, operands: &str) {
    st.total_instructions += 1;
    if starts_any(op, &["BAR.SYNC", "BAR.CTA.SYNC"]) || op == "BAR" {
        st.barrier(operands);
    } else if op.starts_with("BSYNC") {
        st.bsync_count += 1;
    } else if op.starts_with("DEPBAR") {
        st.depbar_count += 1;
    } else if op.starts_with("WARPSYNC") {
        st.warpsync_count += 1;
    } else if starts_any(op, &["MEMBAR", "FENCE"]) {
        st.membar_count += 1;
    }

    if op.starts_with("LDL") {
        st.local_loads += 1;
    } else if op.starts_with("STL") {
        st.local_stores += 1;
    }

    let tma = op.contains("TMA");
    if op.starts_with("LDGSTS") {
        st.async_copy_count += 1;
    } else if tma {
        if contains_any(
            op,
            &["FLUSH", "FENCE", "CCTL", "PF", "PREFETCH", "COMMIT", "WAIT"],
        ) {
            st.tma_control_count += 1;
        } else {
            st.tma_count += 1;
        }
    } else if op.starts_with("LDG") {
        st.global_loads.record(width(op));
    } else if op.starts_with("STG") {
        st.global_stores.record(width(op));
    }
    if starts_any(op, &["LDG", "STG"]) || tma {
        let hints = &mut st.cache_policy_hints;
        let has = |part| op.split('.').any(|p| p == part);
        if has("EF") || op.contains("EVICT_FIRST") {
            hints.l2_evict_first += 1;
        }
        if has("EL") || op.contains("EVICT_LAST") {
            hints.l2_evict_last += 1;
        }
        if has("NA") || has("CS") || op.contains("NO_ALLOCATE") {
            hints.l1_no_allocate += 1;
        }
    }

    if op.starts_with("LDS") {
        st.shared_loads.record(width(op));
    } else if op.starts_with("STS") {
        st.shared_stores.record(width(op));
    }
    if op.starts_with("SHFL") {
        st.shfl_count += 1;
    }
    if starts_any(op, &["ATOM", "RED"]) {
        st.atomic_count += 1;
    }
    if op.contains("GRIDDEPCONTROL") {
        st.pdl_count += 1;
    }

    let tensor = &mut st.tensor_ops;
    if op.starts_with("HMMA") {
        tensor.hmma += 1;
    } else if op.starts_with("IMMA") {
        tensor.imma += 1;
    } else if op.starts_with("QMMA") {
        tensor.qmma += 1;
        st.fp8_ops += 1;
    } else if op.starts_with("OMMA") {
        tensor.omma += 1;
        // UE4M3 in a block-scaled FP4 operation describes the scale.
        if contains_any(op, &["E2M1", "FP4", "F4"]) {
            st.nvfp4_ops += 1;
        } else if contains_any(op, &["E4M3", "E5M2", "FP8"]) {
            st.fp8_ops += 1;
        }
    } else if op.starts_with("DMMA") {
        tensor.dmma += 1;
    } else if starts_any(op, &["GMMA", "WGMMA"]) {
        tensor.wgmma += 1;
    } else if starts_any(op, &["TCGEN05", "UTCMMA"]) {
        tensor.tcgen05 += 1;
    }

    if contains_any(op, &["E2M1", "NVF4", "MXF4", "FP4"]) {
        if !op.starts_with("OMMA") {
            st.nvfp4_ops += 1;
        }
    } else if contains_any(op, &["E4M3", "E5M2", "FP8", "F2FP.F8"])
        && !starts_any(op, &["QMMA", "OMMA"])
    {
        st.fp8_ops += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anonymous_and_named() {
        let (arch, f) = parse_sass("code for sm_121a\n/*00*/ @!UP1 LDG.E.128.EF R0, [R1];\nFunction : k\n/*10*/ OMMA.SF.E2M1.UE4M3 R0;\n/*20*/ UTMACMDFLUSH;");
        assert_eq!(arch.as_deref(), Some("sm_121a"));
        assert_eq!(f["<anonymous>"].global_loads.b128, 1);
        assert_eq!(f["k"].fp8_ops, 0);
        assert_eq!(f["k"].nvfp4_ops, 1);
        assert_eq!(f["k"].tma_control_count, 1);
        assert_eq!(f["k"].tma_count, 0);
    }

    #[test]
    fn unresolved_ids_do_not_invent_zero() {
        let (_, f) = parse_sass("Function : k\n/*ff*/ BAR.SYNC R1;\n/*100*/ BAR.SYNC 0xffffffff;");
        assert_eq!(f["k"].bar_sync_count, 2);
        assert_eq!(f["k"].distinct_barriers_used, 1);
        assert_eq!(f["k"].allocated_barriers_est, 1u64 << 32);
    }
}
