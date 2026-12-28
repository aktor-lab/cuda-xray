use super::{contains_any, starts_any, Analysis, Stats};
use regex::Regex;
use std::borrow::Cow;
use std::sync::LazyLock;

static TRIVIA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)//[^\r\n]*|/\*.*?(?:\*/|\z)|"(?:\\[^\r\n]|[^"\\\r\n])*"?"#).unwrap()
});
static TARGET: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?im)^\s*\.target\s+(sm_[0-9]+[a-z]?)").unwrap());
static ENTRY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|[^\w$.])\.entry\s+([A-Za-z0-9_$.]+)").unwrap());
static LOCATION: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^[ \t]*\.(?:loc|file)\b[^;\r\n]*").unwrap());
static INST: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)^(?:[A-Za-z0-9_$.]+\s*:\s*)*(?:@!?%?[A-Za-z0-9_$]+\s+)?([A-Za-z][A-Za-z0-9_.:]+)(?:\s+(.*))?\z").unwrap()
});

fn mask(text: &str) -> Cow<'_, str> {
    TRIVIA.replace_all(text, |cap: &regex::Captures| {
        let mut space = String::from(" ");
        space.extend(cap[0].matches('\n').map(|_| '\n'));
        space
    })
}

/// Return the first target and per-entry statistics. Forward declarations and
/// incomplete bodies are ignored. Duplicate symbols retain the last body.
pub fn parse_ptx(text: &str) -> Analysis {
    let code = mask(text);
    let arch = TARGET.captures(&code).map(|cap| cap[1].to_lowercase());
    let mut entries = std::collections::BTreeMap::new();
    let mut offset: usize = 0;
    while let Some(cap) = ENTRY.captures_at(&code, offset.saturating_sub(1)) {
        let name = cap.get(1).unwrap();
        let tail = &code[name.end()..];
        let Some(pos) = tail.find(['{', '}', ';']) else {
            break;
        };
        offset = name.end() + pos + 1;
        if tail.as_bytes()[pos] != b'{' {
            continue;
        }
        let start = offset;
        let mut depth: usize = 1;
        for (i, ch) in code[start..].match_indices(['{', '}']) {
            if ch == "{" {
                depth += 1;
            } else {
                depth -= 1;
                if depth == 0 {
                    entries.insert(
                        name.as_str().to_owned(),
                        body_stats(&code[start..start + i]),
                    );
                    offset = start + i + 1;
                    break;
                }
            }
        }
        if depth != 0 {
            break;
        }
    }
    (arch, entries)
}

fn body_stats(body: &str) -> Stats {
    let mut st = Stats::new("ptx");
    let body = LOCATION.replace_all(body, "");
    for stmt in body.split(';') {
        let stmt = stmt
            .trim_start_matches(|c: char| {
                c.is_ascii_whitespace() || matches!(c, '{' | '}' | '\x0b')
            })
            .trim_end();
        if let Some(cap) = INST.captures(stmt) {
            let op = &cap[1];
            let operands = cap.get(2).map_or("", |v| v.as_str().trim());
            if op.bytes().any(|b| b.is_ascii_uppercase()) {
                count(&mut st, &op.to_ascii_lowercase(), operands);
            } else {
                count(&mut st, op, operands);
            }
        }
    }
    st
}

fn width(op: &str) -> usize {
    let lanes = if op.contains(".v8.") {
        8
    } else if op.contains(".v4.") {
        4
    } else if op.contains(".v2.") {
        2
    } else {
        1
    };
    let bits = if op.contains(".b256") {
        256
    } else if op.contains(".b128") {
        128
    } else if contains_any(op, &[".b64", ".u64", ".s64", ".f64"]) {
        64
    } else if contains_any(op, &[".b16", ".u16", ".s16", ".f16", ".bf16"]) {
        16
    } else if contains_any(op, &[".b8", ".u8", ".s8"]) {
        8
    } else {
        32
    };
    lanes * bits
}

fn count(st: &mut Stats, op: &str, operands: &str) {
    st.total_instructions += 1;
    if starts_any(
        op,
        &[
            "bar.sync",
            "barrier.sync",
            "bar.cta.sync",
            "barrier.cta.sync",
        ],
    ) {
        st.barrier(operands);
    } else if starts_any(op, &["bar.warp.sync", "barrier.warp.sync"]) {
        st.warpsync_count += 1;
    } else if starts_any(op, &["membar", "fence"]) {
        st.membar_count += 1;
    }

    let hints = &mut st.cache_policy_hints;
    let policy = op.starts_with("createpolicy");
    if op.contains("l2::evict_first") {
        hints.l2_evict_first += 1;
        hints.createpolicy_evict_first += usize::from(policy);
    }
    if op.contains("l2::evict_last") {
        hints.l2_evict_last += 1;
        hints.createpolicy_evict_last += usize::from(policy);
    }
    if !policy && op.contains("l1::no_allocate") {
        hints.l1_no_allocate += 1;
    }

    if starts_any(op, &["ld.", "st."]) {
        let load = op.starts_with("ld.");
        let space = op
            .split('.')
            .find(|p| matches!(*p, "local" | "global" | "shared") || p.starts_with("shared::"));
        match (space, load) {
            (Some("local"), true) => st.local_loads += 1,
            (Some("local"), false) => st.local_stores += 1,
            (Some("global"), true) => st.global_loads.record(width(op)),
            (Some("global"), false) => st.global_stores.record(width(op)),
            (Some(_), true) => st.shared_loads.record(width(op)),
            (Some(_), false) => st.shared_stores.record(width(op)),
            (None, _) => (),
        }
    } else if op.starts_with("cp.async.bulk") {
        if contains_any(op, &[".commit_group", ".wait_group", ".prefetch"]) {
            st.tma_control_count += 1;
        } else {
            st.tma_count += 1;
        }
    } else if op.starts_with("cp.async") {
        if !contains_any(op, &[".commit_group", ".wait_group", ".wait_all"]) {
            st.async_copy_count += 1;
        }
    } else if op.starts_with("shfl") {
        st.shfl_count += 1;
    } else if starts_any(op, &["atom.", "red."]) {
        st.atomic_count += 1;
    } else if op.starts_with("griddepcontrol") {
        st.pdl_count += 1;
    } else if op.starts_with("mma.sync") {
        st.tensor_ops.mma_sync += 1;
    } else if op.starts_with("wgmma") {
        st.tensor_ops.wgmma += 1;
    } else if op.starts_with("tcgen05") {
        st.tensor_ops.tcgen05 += 1;
    }

    if contains_any(op, &["e2m1", "mxf4", "nvf4"]) {
        st.nvfp4_ops += 1;
    } else if contains_any(op, &["e4m3", "e5m2"]) {
        st.fp8_ops += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn declarations_vectors_and_comments() {
        let (arch, f) = parse_ptx(".target SM_120a\n.extern .entry proto();\n.entry k(){ /* } */ L: @!%p0 ld.global.v2.b64 {%a,%b}, [p]; bar.sync 0x3; bar.sync 3; ret; }");
        assert_eq!(arch.as_deref(), Some("sm_120a"));
        assert_eq!(f.len(), 1);
        assert_eq!(f["k"].global_loads.b128, 1);
        assert_eq!(f["k"].total_instructions, 4);
        assert_eq!(f["k"].distinct_barriers_used, 1);
        assert_eq!(f["k"].allocated_barriers_est, 4);
    }

    #[test]
    fn incomplete_body_is_not_a_definition() {
        assert!(parse_ptx("// .entry foo() {}\n.entry k() { ret;")
            .1
            .is_empty());
    }
}
