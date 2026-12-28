"""CPU-only formal PTX decode and synchronization verification via Lachesis + evtchk.

Zero hand-written Lean required:
- Mode A (PTX static sync & decode audit): compiles .cu -> .ptx on CPU (optional),
  mechanically slices a single `.entry` (+ transitively called `.func` helpers) from
  multi-entry PTX modules without mutating user files, optionally applies transparent
  dependency-preserving Blackwell/INT8 shims for unpatched evtchk binaries, and parses
  `DECODED` / `REFUSED` / `NOTCOV`, `D-UNI` (`bra.uni`), and `D-UNF` diagnostics.
- Mode B (Parameterized sync-litmus templates): generates and checks formal `.litmus`
  models for common GPU synchronization primitives (`cta-barsync`, `cpasync-ring`,
  `tma-mbarrier-ring`, `splitkv-cross-cta`) or runs user-supplied `.litmus` files,
  returning `clean` vs `bad [race|hang|leftover|...]` verdicts with exact witnesses.

100% CPU-only: always forces `CUDA_VISIBLE_DEVICES=""` in subprocesses.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from . import ptx_lex
from .chip_profiles import normalize_arch
from .ptx_cache import (
    compute_cu_cache_key,
    compute_ptx_sha256,
    lookup_cached_ptx,
    lookup_ptx_index,
    store_cached_ptx,
    store_ptx_index,
)
from .toolchain import discover_cuda_tool

VERIFY_SYNC_SCHEMA = "cuda-xray-verify-sync/1"
EXTRACTION_SCOPE = "heuristic_ptx_pattern_to_litmus"
EVTCHK_NOT_FOUND_CODE = "EVTCHK_NOT_FOUND"
NVCC_NOT_FOUND_CODE = "NVCC_NOT_FOUND"
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_CHECK_S = 5

DEFAULT_EVTCHK_CANDIDATES: tuple[Path, ...] = (
    Path("/scratch/lachesis-sm120-patch/Lachesis/.lake/build/bin/evtchk"),
    Path("/scratch/lachesis-eval/Lachesis/Lachesis/.lake/build/bin/evtchk"),
    Path("/scratch/lachesis-eval/.lake/build/bin/evtchk"),
)

# Regex patterns for Blackwell / SM120 / INT8 PTX instructions relevant to sync & decode audits.
_RE_CACHE_HINT = re.compile(
    r"\.(?:L1::no_allocate|L1::evict_(?:normal|first|last|unchanged)|L2::evict_(?:normal|first|last|unchanged))"
)
# A replacement ending in a line comment must never swallow another
# statement on the same line. Leave unsupported compound lines intact.
_RE_LD_ST_L2_CACHE_HINT = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"(?P<op>(?:ld|st)(?:\.[A-Za-z0-9_:]+)*)\.L2::cache_hint(?P<op_tail>(?:\.[A-Za-z0-9_:]+)*)\s+"
    r"(?P<operands>[^;\n]+),\s*%[A-Za-z0-9_$]+\s*;(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_L2_BULK_PREFETCH = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"cp\.async\.bulk\.prefetch(?:\.[A-Za-z0-9_:]+)*\s+[^\n;]*;"
    r"(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_CUDA_GRAPH_COND_PROTO = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:(?:\.extern|\.visible|\.weak)\s+)*"
    r"\.func\s+(?:\([^)]*\)\s+)?cudaGraphSetConditional\s*\([^;]*\)\s*;",
    re.MULTILINE,
)
_RE_CUDA_GRAPH_COND_CALL = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"call(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?cudaGraphSetConditional\b[^\n;]*;"
    r"(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_BLOCK_SCALED_MMA = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mma\.sync\.aligned\.kind::(?:mxf8f6f4|mxf4nvf4|mxf4)[^\n;]*;"
    r"(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_INT8_MMA = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mma\.sync\.aligned\.m16n8k(?:64|32|16)\.row\.col(?:\.satfinite)?\.s32\.(?:u8|s8|u4|s4)\.(?:u8|s8|u4|s4)\.s32[^\n;]*;"
    r"(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_FP8_MMA = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mma\.sync\.aligned\.m16n8k(?:32|16)\.row\.col(?:\.satfinite)?\.(?:f32|f16)\.(?:e4m3|e5m2)\.(?:e4m3|e5m2)\.(?:f32|f16)[^\n;]*;"
    r"(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_CVT_TF32 = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"cvt(?:\.[a-z0-9_]+)*\.tf32\.f32\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+)\s*,\s*"
    r"(?P<src>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_DP4A = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"dp4a\.(?:u32|s32)\.(?:u32|s32)\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+)\s*,\s*"
    r"(?P<a>[^,\n;]+)\s*,\s*"
    r"(?P<b>[^,\n;]+)\s*,\s*"
    r"(?P<c>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_CVT_FLOAT_INT_RND = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"cvt\.(?:rni|rzi|rmi|rpi)(?:\.ftz)?(?:\.sat)?\.(?P<fty>f32|f64|f16|bf16)\.(?P=fty)\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+)\s*,\s*"
    r"(?P<src>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_ABS_INT = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"abs\.(?P<sty>s16|s32|s64)\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+)\s*,\s*"
    r"(?P<src>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_CVT_FP4_PACKED = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"cvt(?:\.[a-z0-9_]+)*\.(?:e2m1x2|e2m3x2|e3m2x2|ue8m0x2)(?:\.[a-z0-9_]+)*\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+)\s*,\s*"
    r"(?P<rest>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_MOV_VEC4_UNPACK = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"mov\.b32\s+\{\s*(?P<d0>[^,\s}]+)\s*,\s*(?P<d1>[^,\s}]+)\s*,\s*(?P<d2>[^,\s}]+)\s*,\s*(?P<d3>[^,\s}]+)\s*\}\s*,\s*"
    r"(?P<src>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)
_RE_BAR_RED = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<guard>@!?%[A-Za-z0-9_$]+\s+)?"
    r"(?:bar|barrier)(?:\.cta)?\.red\.(?P<redop>and|or|popc)\.(?P<ty>pred|u32)(?:\.aligned)?\s+"
    r"(?P<dst>%[A-Za-z0-9_$]+|_)\s*,\s*"
    r"(?P<rest>[^;\n]+);(?=[ \t]*(?://[^\n]*)?\r?$)",
    re.MULTILINE,
)

_RE_TOP_DECL_START = re.compile(
    r"^(?:(?:\.visible|\.weak|\.extern)\s+)*\.(?P<kind>entry|func)\b"
)
_RE_ENTRY_NAME = re.compile(
    r"\.entry\s+(?P<name>[A-Za-z0-9_$.]+)\s*(?:\(|$)"
)
_RE_FUNC_NAME = re.compile(
    r"\.func\s+(?:\([^)]*\)\s+)?(?P<name>[A-Za-z0-9_$.]+)\s*(?:\(|$)"
)
_RE_CALL_TARGET = re.compile(
    r"\bcall(?:\.uni)?\s+(?:\([^)]*\)\s*,\s*)?(?P<callee>[A-Za-z0-9_$.]+)\s*(?:,|;|\()"
)
_RE_BRA_UNI_WARN = re.compile(
    r"warning:\s+(\d+)\s+(unguarded|guarded)\s+bra\.uni\b"
)
_RE_DUNF_WARN = re.compile(
    r"warning:\s+(\d+)\s+floating-point\s+add,\s+sub\s+or\s+mul\s+without\s+a\s+rounding\s+modifier"
)
_RE_BAD_FAULTS = re.compile(r"\bbad\s+\[([^\]]+)\]")
_RE_EXECS = re.compile(r"^execs\s+(\d+)$")
_RE_PROGS = re.compile(r"^programs\s+(\d+)$")
_RE_MS = re.compile(r"^(\d+)\s+ms$")


def _is_executable(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _cpu_only_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    merged = dict(os.environ if env is None else env)
    merged["CUDA_VISIBLE_DEVICES"] = ""
    return merged


def _portable_evtchk_candidates(env: Mapping[str, str] | None = None) -> list[Path]:
    """Return portable user-local evtchk candidate paths followed by legacy defaults."""
    cands: list[Path] = []
    # Honor tests that explicitly clear DEFAULT_EVTCHK_CANDIDATES and strip PATH/HOME
    if not DEFAULT_EVTCHK_CANDIDATES and env is not None and not str(env.get("PATH") or "").strip() and "HOME" not in env:
        return cands
    home: Path | None = None
    if env is not None and "HOME" in env:
        raw_home = str(env.get("HOME") or "").strip()
        if raw_home:
            home = Path(raw_home)
    else:
        try:
            home = Path.home()
        except RuntimeError:
            home = None
    if home is not None:
        cands.extend([
            home / ".local" / "bin" / "evtchk",
            home / ".local" / "opt" / "lachesis" / "bin" / "evtchk",
            home / ".local" / "opt" / "lachesis" / "Lachesis" / ".lake" / "build" / "bin" / "evtchk",
            home / ".local" / "share" / "cuda-xray" / "lachesis-sm120" / "Lachesis" / ".lake" / "build" / "bin" / "evtchk",
        ])
    if not (env is not None and "HOME" in env and not str(env.get("PATH") or "").strip()):
        cands.extend(DEFAULT_EVTCHK_CANDIDATES)
    return cands


def discover_evtchk(
    *,
    explicit: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    extra_candidates: Sequence[str | Path] = (),
) -> tuple[str | None, str | None]:
    """Locate the Lachesis `evtchk` binary.

    Discovery order:
      1. explicit `--evtchk-bin`
      2. `CUDA_XRAY_EVTCHK` environment variable
      3. `evtchk` on `PATH`
      4. `extra_candidates` and portable `Path.home()` / local build paths
    Returns `(binary_path, source_label)` or `(None, None)`.
    """
    if explicit:
        p = Path(explicit)
        return (str(p.absolute()), "cli_flag") if _is_executable(p) else (None, None)

    e = os.environ if env is None else env
    env_bin = e.get("CUDA_XRAY_EVTCHK")
    if env_bin:
        p = Path(env_bin)
        if _is_executable(p):
            return str(p.absolute()), "env_CUDA_XRAY_EVTCHK"
        return None, None

    on_path = shutil.which("evtchk", path=e.get("PATH"))
    if on_path and _is_executable(Path(on_path)):
        return str(Path(on_path).absolute()), "PATH"

    for cand in list(extra_candidates) + _portable_evtchk_candidates(env):
        p = Path(cand)
        if _is_executable(p):
            return str(p.absolute()), "default_search"

    return None, None


def _resolve_evtchk_cwd(evtchk_bin: str) -> str | None:
    """Return the Lachesis project root if `SURFACE.md` is adjacent to `.lake/build/bin/evtchk`."""
    p = Path(evtchk_bin).resolve()
    for parent in p.parents:
        if (parent / "SURFACE.md").is_file():
            return str(parent)
        if (parent / "Lachesis" / "SURFACE.md").is_file():
            return str(parent / "Lachesis")
    return None


def _strip_comments_for_scan(line: str, in_block_comment: bool) -> tuple[str, bool]:
    """Strip `//` and `/* ... */` comments on a single line while tracking multi-line state."""
    out: list[str] = []
    i = 0
    n = len(line)
    in_str = False
    while i < n:
        if in_block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), True
            in_block_comment = False
            i = end + 2
            continue
        ch = line[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(" ")
            i += 1
        elif ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        elif ch == "/" and i + 1 < n and line[i + 1] == "*":
            out.append(" ")
            in_block_comment = True
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out), in_block_comment


def _valid_index(data: Mapping[str, Any], count: int) -> bool:
    """Check all ranges and references before taking slices from a disk index."""
    if type(data.get("line_count")) is not int or data["line_count"] != count:
        return False
    if not all(isinstance(data.get(k), list) for k in ("entries", "header_ranges", "func_order")):
        return False
    if not all(isinstance(data.get(k), dict) for k in ("funcs", "func_protos")):
        return False
    ranges = list(data["header_ranges"]) + list(data["funcs"].values()) + list(data["func_protos"].values())
    for item in data["entries"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            return False
        if type(item.get("is_prototype")) is not bool:
            return False
        ranges.append([item.get("start"), item.get("end")])
    for span in ranges:
        if not isinstance(span, list) or len(span) != 2 or not all(type(v) is int for v in span):
            return False
        if not 0 <= span[0] < span[1] <= count:
            return False
    if data["func_order"] != sorted(data["funcs"], key=data["funcs"].get):
        return False
    ordered = sorted(ranges)
    return all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))


def _parse_ptx_top_level(
    ptx_text: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Parse PTX module into header lines, module declarations, `.entry` blocks, and `.func` blocks.

    Uses a content-hashed line-range index cache for large PTX modules (or whenever `cache_dir`
    is explicitly provided) so repeated per-entry slicing skips full-file rescanning.
    """
    lines = ptx_text.splitlines(keepends=True)
    use_disk_cache = cache_dir != "off" and (cache_dir is not None or len(ptx_text) >= 16384)
    ptx_sha = compute_ptx_sha256(ptx_text) if use_disk_cache else None
    if ptx_sha is not None:
        cached = lookup_ptx_index(ptx_sha, cache_dir=cache_dir)
        if cached is not None and _valid_index(cached, len(lines)):
            header_out: list[str] = []
            for s_ln, e_ln in cached.get("header_ranges") or []:
                header_out.extend(lines[s_ln:e_ln])
            entries_out: list[dict[str, Any]] = []
            for item in cached.get("entries") or []:
                entries_out.append({
                    "name": item["name"],
                    "lines": lines[item["start"]:item["end"]],
                    "is_prototype": bool(item.get("is_prototype", False)),
                })
            funcs_out: dict[str, list[str]] = {}
            for fn, rng in (cached.get("funcs") or {}).items():
                funcs_out[fn] = lines[rng[0]:rng[1]]
            func_protos_out: dict[str, list[str]] = {}
            for fn, rng in (cached.get("func_protos") or {}).items():
                func_protos_out[fn] = lines[rng[0]:rng[1]]
            return {
                "header": header_out,
                "entries": entries_out,
                "funcs": funcs_out,
                "func_order": list(cached.get("func_order") or []),
                "func_protos": func_protos_out,
                "index_cache_hit": True,
            }

    header: list[str] = []
    header_ranges: list[list[int]] = []
    entries: list[dict[str, Any]] = []
    entry_index: list[dict[str, Any]] = []
    funcs: dict[str, list[str]] = {}
    func_index: dict[str, list[int]] = {}
    func_order: list[str] = []
    func_protos: dict[str, list[str]] = {}
    func_proto_index: dict[str, list[int]] = {}

    def _append_header_range(start_idx: int, end_idx: int) -> None:
        if end_idx <= start_idx:
            return
        if header_ranges and header_ranges[-1][1] == start_idx:
            header_ranges[-1][1] = end_idx
        else:
            header_ranges.append([start_idx, end_idx])

    i = 0
    n = len(lines)
    in_block_comment = False
    seen_code_block = False
    error = "Unexpected NUL byte in PTX." if "\x00" in ptx_text else None

    while i < n:
        line = lines[i]
        code, in_block_comment = _strip_comments_for_scan(line, in_block_comment)
        stripped = code.lstrip()

        m = _RE_TOP_DECL_START.match(stripped)
        if m:
            seen_code_block = True
            kind = m.group("kind")
            blk_start = i
            block_lines = [line]
            sig_chunks = [code]
            depth = code.count("{") - code.count("}")
            seen_brace = "{" in code
            is_proto = (not seen_brace) and stripped.rstrip().endswith(";")
            i += 1
            while i < n and not is_proto:
                if seen_brace and depth <= 0:
                    break
                l2 = lines[i]
                c2, in_block_comment = _strip_comments_for_scan(l2, in_block_comment)
                if _RE_TOP_DECL_START.match(c2.lstrip()):
                    error = f"Nested or incomplete PTX definition at line {i + 1}."
                block_lines.append(l2)
                if not seen_brace:
                    sig_chunks.append(c2)
                if "{" in c2:
                    seen_brace = True
                depth += c2.count("{") - c2.count("}")
                if not seen_brace and c2.rstrip().endswith(";"):
                    is_proto = True
                i += 1
                if seen_brace and depth <= 0:
                    break
            blk_end = i
            if depth != 0 or not (seen_brace or is_proto):
                error = f"Unbalanced or incomplete PTX .{kind} starting at line {blk_start + 1}."
            if len(re.findall(r"\.(?:entry|func)\b", code)) > 1:
                error = "Multiple PTX definitions on one line cannot be isolated."

            sig_text = " ".join(s.strip() for s in sig_chunks)
            if kind == "entry":
                nm_m = _RE_ENTRY_NAME.search(sig_text)
                if not nm_m:
                    error = f"Malformed PTX .entry at line {blk_start + 1}."
                name = nm_m.group("name") if nm_m else f"<anonymous_entry_{len(entries)}>"
                entries.append({
                    "name": name,
                    "lines": block_lines,
                    "is_prototype": is_proto,
                })
                entry_index.append({
                    "name": name,
                    "start": blk_start,
                    "end": blk_end,
                    "is_prototype": is_proto,
                })
            else:
                nm_m = _RE_FUNC_NAME.search(sig_text)
                if nm_m:
                    fname = nm_m.group("name")
                    if is_proto:
                        if fname not in func_protos:
                            func_protos[fname] = block_lines
                            func_proto_index[fname] = [blk_start, blk_end]
                    else:
                        if fname not in funcs:
                            func_order.append(fname)
                        funcs[fname] = block_lines
                        func_index[fname] = [blk_start, blk_end]
        else:
            if not seen_code_block:
                header.append(line)
                _append_header_range(i, i + 1)
            else:
                # Preserve module-level variable declarations (including multi-line initializers)
                # while omitting unrelated debug .file/.loc noise.
                if stripped and not stripped.startswith((".file", ".loc", ".section")):
                    if stripped.startswith("."):
                        d_start = i
                        decl_lines = [line]
                        d_depth = code.count("{") - code.count("}")
                        d_done = stripped.rstrip().endswith(";") and d_depth <= 0
                        i += 1
                        while i < n and not d_done:
                            l2 = lines[i]
                            c2, in_block_comment = _strip_comments_for_scan(l2, in_block_comment)
                            decl_lines.append(l2)
                            d_depth += c2.count("{") - c2.count("}")
                            if c2.rstrip().endswith(";") and d_depth <= 0:
                                d_done = True
                            i += 1
                        header.extend(decl_lines)
                        _append_header_range(d_start, i)
                        continue
            i += 1

    if in_block_comment:
        error = "Unclosed PTX block comment."
    if error:
        return {"error": error, "entries": [], "funcs": {}, "func_order": [],
                "header": [], "func_protos": {}, "index_cache_hit": False}
    if ptx_sha is not None:
        store_ptx_index(
            ptx_sha,
            {
                "line_count": len(lines),
                "header_ranges": header_ranges,
                "entries": entry_index,
                "funcs": func_index,
                "func_order": func_order,
                "func_protos": func_proto_index,
            },
            cache_dir=cache_dir,
        )

    return {
        "header": header,
        "entries": entries,
        "funcs": funcs,
        "func_order": func_order,
        "func_protos": func_protos,
        "index_cache_hit": False,
    }


def parse_ptx_module(
    ptx_text: str,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Parse a PTX module once (or load its content-hashed index) for fast multi-entry slicing."""
    return _parse_ptx_top_level(ptx_text, cache_dir=cache_dir)


def list_ptx_entries(
    ptx_text: str,
    *,
    cache_dir: str | Path | None = None,
) -> list[str]:
    """Return ordered list of `.entry` kernel names in a PTX module."""
    parsed = _parse_ptx_top_level(ptx_text, cache_dir=cache_dir)
    return [e["name"] for e in parsed["entries"] if not e["is_prototype"]]


def slice_ptx_entry_from_parsed(parsed: Mapping[str, Any], entry: str | None = None) -> dict[str, Any]:
    """Mechanically extract a single `.entry` (+ transitively referenced `.func` helpers) from a pre-parsed module."""
    if parsed.get("error"):
        return {"ok": False, "code": "INVALID_PTX", "error": parsed["error"], "available_entries": []}
    defs = [e for e in parsed["entries"] if not e["is_prototype"]]
    names = [e["name"] for e in defs]

    if not defs:
        return {
            "ok": False,
            "code": "ENTRY_NOT_FOUND",
            "error": "No .entry kernel definitions found in PTX module.",
            "available_entries": [],
        }

    selected: dict[str, Any] | None = None
    if entry is None:
        if len(defs) == 1:
            selected = defs[0]
        else:
            return {
                "ok": False,
                "code": "MULTIPLE_ENTRIES",
                "error": (
                    f"PTX module contains {len(defs)} .entry kernels; pass --entry <name> "
                    "to select one."
                ),
                "available_entries": names[:50],
                "total_entries": len(names),
            }
    else:
        query = entry.strip()
        if not query.rstrip("("):
            return {
                "ok": False,
                "code": "ENTRY_NOT_FOUND",
                "error": "Empty --entry name supplied.",
                "available_entries": names[:50],
            }
        # 1. Exact symbol match
        exact = [e for e in defs if e["name"] == query]
        if len(exact) == 1:
            selected = exact[0]
        elif len(exact) > 1:
            return {
                "ok": False,
                "code": "AMBIGUOUS_ENTRY",
                "error": f"Duplicate .entry definitions named {query!r}.",
                "matches": [e["name"] for e in exact],
            }
        else:
            # 2. Unambiguous substring match (helpful for C++-mangled names)
            q_clean = query.rstrip("(")
            sub = [e for e in defs if q_clean in e["name"]]
            if len(sub) == 1:
                selected = sub[0]
            elif len(sub) > 1:
                # Try exact boundary match (e.g. `tf_fitq_dec_t3_1` vs `tf_fitq_dec_t3_10`)
                exact_tok = [
                    e for e in sub
                    if e["name"] == q_clean
                    or re.search(rf"(?:^|[0-9_]){re.escape(q_clean)}(?:$|E)", e["name"])
                ]
                if len(exact_tok) == 1:
                    selected = exact_tok[0]
                else:
                    return {
                        "ok": False,
                        "code": "AMBIGUOUS_ENTRY",
                        "error": (
                            f"--entry {entry!r} matched {len(sub)} kernels; specify an exact symbol."
                        ),
                        "matches": [e["name"] for e in sub[:30]],
                        "total_matches": len(sub),
                    }
            else:
                return {
                    "ok": False,
                    "code": "ENTRY_NOT_FOUND",
                    "error": f"Entry {entry!r} not found in PTX module ({len(names)} entries present).",
                    "available_entries": names[:50],
                    "total_entries": len(names),
                }

    # Transitively collect any `.func` helpers called by the selected `.entry`.
    funcs = parsed["funcs"]
    func_protos = parsed["func_protos"]
    needed_funcs: set[str] = set()
    queue: list[str] = ["".join(selected["lines"])]
    while queue:
        body_text = queue.pop()
        for m in _RE_CALL_TARGET.finditer(ptx_lex.mask_ptx(body_text)):
            callee = m.group("callee")
            if callee in needed_funcs:
                continue
            if callee in funcs or callee in func_protos:
                needed_funcs.add(callee)
                if callee in funcs:
                    queue.append("".join(funcs[callee]))

    ordered_funcs = [fn for fn in parsed["func_order"] if fn in needed_funcs]
    extra_protos = [fn for fn in sorted(needed_funcs) if fn not in funcs and fn in func_protos]

    out_parts: list[str] = []
    out_parts.extend(parsed["header"])
    if out_parts and not out_parts[-1].endswith("\n"):
        out_parts.append("\n")
    for fn in extra_protos:
        out_parts.extend(func_protos[fn])
        out_parts.append("\n")
    for fn in ordered_funcs:
        out_parts.extend(funcs[fn])
        out_parts.append("\n")
    out_parts.extend(selected["lines"])
    if out_parts and not out_parts[-1].endswith("\n"):
        out_parts.append("\n")

    return {
        "ok": True,
        "entry": selected["name"],
        "available_entries": names,
        "total_entries": len(names),
        "included_funcs": ordered_funcs + extra_protos,
        "ptx": "".join(out_parts),
    }


def slice_ptx_entry(
    ptx_text: str,
    entry: str | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Mechanically extract a single `.entry` (+ transitively referenced `.func` helpers).

    Never mutates any external file. Returns dict with keys:
      - `ok` (bool)
      - `entry` (resolved exact symbol name)
      - `available_entries` (list[str])
      - `included_funcs` (list[str])
      - `ptx` (sliced PTX text when ok=True)
      - `code` / `error` (when ok=False)
    """
    return slice_ptx_entry_from_parsed(_parse_ptx_top_level(ptx_text, cache_dir=cache_dir), entry=entry)


def _extract_brace_vectors(stmt: str) -> list[list[str]]:
    """Extract `{r0, r1, ...}` register/operand vectors from an MMA PTX statement."""
    vecs: list[list[str]] = []
    for m in re.finditer(r"\{([^}]*)\}", stmt):
        items = [tok.strip() for tok in m.group(1).split(",") if tok.strip()]
        vecs.append(items)
    return vecs


def _mma_dep_shim_lines(stmt: str, indent: str, guard: str, label: str) -> str:
    """Build dependency-preserving PTX instructions replacing an unsupported `mma.sync`.

    Preserves register read/write dataflow dependencies (every destination register
    depends on accumulator C, operand A, operand B, and optional scale factors)
    using only standard `.b32` register ops without allocating new registers.
    """
    vecs = _extract_brace_vectors(stmt)
    if len(vecs) < 4:
        return f"{indent}// cuda-xray opaque {label} shim (unparsed operands)"

    ds, as_, bs, cs = vecs[0], vecs[1], vecs[2], vecs[3]
    sfs: list[str] = []
    # Optional block-scale vectors: vecs[4] = {sfa}, vecs[6] = {sfb}
    if len(vecs) >= 5 and vecs[4]:
        sfs.append(vecs[4][0])
    if len(vecs) >= 7 and vecs[6]:
        sfs.append(vecs[6][0])

    d_set = set(ds)
    lines: list[str] = [f"{indent}// cuda-xray dependency-preserving opaque {label} shim"]
    for idx, d in enumerate(ds):
        c_src = cs[idx] if idx < len(cs) else d
        a_src = as_[idx % len(as_)] if as_ else c_src
        # Avoid reading a destination register that was already overwritten earlier in this loop
        if a_src in d_set and a_src != d:
            a_src = c_src
        lines.append(f"{indent}{guard}xor.b32 {d}, {c_src}, {a_src};")
        if bs:
            b_src = bs[idx % len(bs)]
            if b_src not in d_set or b_src == d:
                lines.append(f"{indent}{guard}xor.b32 {d}, {d}, {b_src};")
        if idx < len(sfs):
            sf_src = sfs[idx]
            if sf_src not in d_set or sf_src == d:
                lines.append(f"{indent}{guard}xor.b32 {d}, {d}, {sf_src};")
    return "\n".join(lines)


def inspect_blackwell_ops(ptx_text: str) -> dict[str, Any]:
    """Count Blackwell/INT8 MMA ops, `bar.red` ops, cache policy hints, L2 prefetches, and device-graph conditionals."""
    cache_hints: dict[str, int] = {}
    for m in _RE_CACHE_HINT.finditer(ptx_text):
        key = m.group(0).lstrip(".")
        cache_hints[key] = cache_hints.get(key, 0) + 1
    l2_cache_hint_cnt = len(_RE_LD_ST_L2_CACHE_HINT.findall(ptx_text))
    if l2_cache_hint_cnt:
        cache_hints["L2::cache_hint"] = cache_hints.get("L2::cache_hint", 0) + l2_cache_hint_cnt

    l2_bulk_prefetch_cnt = len(_RE_L2_BULK_PREFETCH.findall(ptx_text))
    cond_proto_cnt = len(_RE_CUDA_GRAPH_COND_PROTO.findall(ptx_text))
    cond_call_cnt = len(_RE_CUDA_GRAPH_COND_CALL.findall(ptx_text))
    block_scaled_mma = len(_RE_BLOCK_SCALED_MMA.findall(ptx_text))
    int8_mma = len(_RE_INT8_MMA.findall(ptx_text))
    fp8_mma = len(_RE_FP8_MMA.findall(ptx_text))
    cvt_tf32_cnt = len(_RE_CVT_TF32.findall(ptx_text))
    bar_red = len(_RE_BAR_RED.findall(ptx_text))
    dp4a_cnt = len(_RE_DP4A.findall(ptx_text))
    cvt_float_irnd_cnt = len(_RE_CVT_FLOAT_INT_RND.findall(ptx_text))
    abs_int_cnt = len(_RE_ABS_INT.findall(ptx_text))
    cvt_fp4_cnt = len(_RE_CVT_FP4_PACKED.findall(ptx_text))
    mov_vec4_cnt = len(_RE_MOV_VEC4_UNPACK.findall(ptx_text))
    return {
        "cache_hints": cache_hints,
        "l2_bulk_prefetch_count": l2_bulk_prefetch_cnt,
        "device_graph_conditional_proto_count": cond_proto_cnt,
        "device_graph_conditional_call_count": cond_call_cnt,
        "device_graph_conditional_count": cond_proto_cnt + cond_call_cnt,
        "block_scaled_mma_count": block_scaled_mma,
        "int8_mma_count": int8_mma,
        "fp8_mma_count": fp8_mma,
        "cvt_tf32_count": cvt_tf32_cnt,
        "opaque_mma_count": block_scaled_mma + int8_mma + fp8_mma,
        "bar_red_count": bar_red,
        "dp4a_count": dp4a_cnt,
        "cvt_float_irnd_count": cvt_float_irnd_cnt,
        "abs_int_count": abs_int_cnt,
        "cvt_fp4_packed_count": cvt_fp4_cnt,
        "mov_vec4_unpack_count": mov_vec4_cnt,
    }


def normalize_safe_blackwell_noops(ptx_text: str) -> tuple[str, dict[str, Any]]:
    """Transparently normalize strictly memory-consistency no-op Blackwell PTX constructs.

    Preserves every barrier, fence, atomic, shared-memory, MMA, and branch edge intact:
      1. Strips memory-consistency no-op load/store cache-policy hints
         (`.L1::no_allocate`, `.L1::evict_*`, `.L2::evict_*`, and `.L2::cache_hint` policy arg).
      2. Strips `cp.async.bulk.prefetch.*` L2 cache prefetch hints (zero memory writes/barriers).
      3. Strips `.func cudaGraphSetConditional` prototypes and `call[.uni] cudaGraphSetConditional`
         device-graph conditional handle updates (no intra-kernel barrier/memory-ordering edge).
    """
    stripped_hints: dict[str, int] = {}

    def _strip_l2_cache_hint_op(m: re.Match[str]) -> str:
        stripped_hints["L2::cache_hint"] = stripped_hints.get("L2::cache_hint", 0) + 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        op = m.group("op") + m.group("op_tail")
        operands = m.group("operands").strip()
        return f"{indent}{guard}{op} {operands}; // cuda-xray L2::cache_hint stripped"

    text = _RE_LD_ST_L2_CACHE_HINT.sub(_strip_l2_cache_hint_op, ptx_text)

    def _strip_hint(m: re.Match[str]) -> str:
        key = m.group(0).lstrip(".")
        stripped_hints[key] = stripped_hints.get(key, 0) + 1
        return ""

    text = _RE_CACHE_HINT.sub(_strip_hint, text)

    l2_prefetch_count = 0

    def _strip_l2_prefetch(m: re.Match[str]) -> str:
        nonlocal l2_prefetch_count
        l2_prefetch_count += 1
        indent = m.group("indent")
        return f"{indent}// cuda-xray cp.async.bulk.prefetch L2 hint normalized"

    text = _RE_L2_BULK_PREFETCH.sub(_strip_l2_prefetch, text)

    cond_proto_count = 0

    def _strip_cond_proto(m: re.Match[str]) -> str:
        nonlocal cond_proto_count
        cond_proto_count += 1
        indent = m.group("indent")
        return f"{indent}// cuda-xray device-graph conditional prototype (cudaGraphSetConditional) normalized\n"

    text = _RE_CUDA_GRAPH_COND_PROTO.sub(_strip_cond_proto, text)

    cond_call_count = 0

    def _strip_cond_call(m: re.Match[str]) -> str:
        nonlocal cond_call_count
        cond_call_count += 1
        indent = m.group("indent")
        return f"{indent}// cuda-xray device-graph conditional call (cudaGraphSetConditional) normalized"

    text = _RE_CUDA_GRAPH_COND_CALL.sub(_strip_cond_call, text)

    cvt_tf32_count = 0

    def _rewrite_cvt_tf32(m: re.Match[str]) -> str:
        nonlocal cvt_tf32_count
        cvt_tf32_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        dst = m.group("dst").strip()
        src = m.group("src").strip()
        return f"{indent}{guard}mov.b32 {dst}, {src}; // cuda-xray cvt.tf32.f32 dep shim"

    text = _RE_CVT_TF32.sub(_rewrite_cvt_tf32, text)

    fp8_mma_count = 0

    def _rewrite_fp8_mma(m: re.Match[str]) -> str:
        nonlocal fp8_mma_count
        fp8_mma_count += 1
        return _mma_dep_shim_lines(
            m.group(0), m.group("indent"), m.group("guard") or "", "fp8_mma"
        )

    text = _RE_FP8_MMA.sub(_rewrite_fp8_mma, text)

    normalized_ops: list[dict[str, Any]] = []
    if stripped_hints:
        normalized_ops.append({
            "kind": "cache_policy_hint",
            "count": sum(stripped_hints.values()),
            "hints": dict(stripped_hints),
            "strategy": "strip_noop_cache_hint",
        })
    if l2_prefetch_count:
        normalized_ops.append({
            "kind": "l2_bulk_prefetch",
            "count": l2_prefetch_count,
            "strategy": "strip_noop_l2_prefetch",
        })
    if cond_proto_count or cond_call_count:
        normalized_ops.append({
            "kind": "device_graph_conditional",
            "count": cond_call_count or cond_proto_count,
            "proto_count": cond_proto_count,
            "call_count": cond_call_count,
            "strategy": "strip_noop_device_graph_conditional",
        })
    if cvt_tf32_count:
        normalized_ops.append({
            "kind": "cvt_tf32",
            "count": cvt_tf32_count,
            "strategy": "dependency_preserving_mov_b32",
        })
    if fp8_mma_count:
        normalized_ops.append({
            "kind": "mma_fp8",
            "count": fp8_mma_count,
            "strategy": "dependency_preserving_opaque_b32",
        })

    meta = {
        "noops_normalized": bool(normalized_ops),
        "normalized_ops": normalized_ops,
        "stripped_cache_hints": stripped_hints,
        "l2_bulk_prefetch_count": l2_prefetch_count,
        "device_graph_conditional_count": cond_call_count or cond_proto_count,
        "device_graph_conditional_proto_count": cond_proto_count,
        "device_graph_conditional_call_count": cond_call_count,
        "cvt_tf32_count": cvt_tf32_count,
        "fp8_mma_count": fp8_mma_count,
    }
    return text, meta


def normalize_blackwell_ptx(ptx_text: str) -> tuple[str, dict[str, Any]]:
    """Apply explicit, dependency-preserving Blackwell/SM120 PTX shims for unpatched evtchk.

    Transforms:
      1. Applies `normalize_safe_blackwell_noops` (cache policy hints, `cp.async.bulk.prefetch.*`,
         and `cudaGraphSetConditional` device-graph conditional calls).
      2. Rewrites `bar.red` / `barrier.red` into `bar.sync` + predicate/u32 dependency op.
      3. Rewrites Blackwell block-scaled MMA (`mxf8f6f4`, `mxf4nvf4`, `mxf4`) and INT8 MMA
         (`m16n8k32...s32.{u8|s8}.{u8|s8}.s32`) into dependency-preserving `.b32` register ops.
    """
    text, noop_meta = normalize_safe_blackwell_noops(ptx_text)
    stripped_hints: dict[str, int] = dict(noop_meta["stripped_cache_hints"])
    l2_prefetch_count = int(noop_meta["l2_bulk_prefetch_count"])
    cond_count = int(noop_meta["device_graph_conditional_count"])

    bar_red_count = 0

    def _rewrite_bar_red(m: re.Match[str]) -> str:
        nonlocal bar_red_count
        bar_red_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        redop = m.group("redop")
        dst = m.group("dst")
        parts = [p.strip() for p in m.group("rest").split(",")]
        if len(parts) >= 3:
            bar_args = f"{parts[0]}, {parts[1]}"
            pred_raw = parts[2]
        elif len(parts) == 2:
            bar_args = parts[0]
            pred_raw = parts[1]
        else:
            bar_args = "0"
            pred_raw = parts[0] if parts else "%p0"
        negated = pred_raw.startswith("!")
        pred_reg = pred_raw[1:].strip() if negated else pred_raw

        out_lines = [
            f"{indent}// cuda-xray bar.red.{redop} dependency-preserving shim",
            f"{indent}{guard}bar.sync {bar_args};",
        ]
        if dst != "_":
            if redop == "popc":
                if negated:
                    out_lines.append(f"{indent}{guard}selp.u32 {dst}, 0, 1, {pred_reg};")
                else:
                    out_lines.append(f"{indent}{guard}selp.u32 {dst}, 1, 0, {pred_reg};")
            else:
                if negated:
                    out_lines.append(f"{indent}{guard}not.pred {dst}, {pred_reg};")
                else:
                    out_lines.append(f"{indent}{guard}or.pred {dst}, {pred_reg}, {pred_reg};")
        return "\n".join(out_lines)

    text = _RE_BAR_RED.sub(_rewrite_bar_red, text)

    block_scaled_count = 0

    def _rewrite_block_scaled(m: re.Match[str]) -> str:
        nonlocal block_scaled_count
        block_scaled_count += 1
        return _mma_dep_shim_lines(
            m.group(0), m.group("indent"), m.group("guard") or "", "block_scale_mma"
        )

    text = _RE_BLOCK_SCALED_MMA.sub(_rewrite_block_scaled, text)

    int8_count = 0

    def _rewrite_int8(m: re.Match[str]) -> str:
        nonlocal int8_count
        int8_count += 1
        return _mma_dep_shim_lines(
            m.group(0), m.group("indent"), m.group("guard") or "", "int8_mma"
        )

    text = _RE_INT8_MMA.sub(_rewrite_int8, text)

    dp4a_count = 0

    def _rewrite_dp4a(m: re.Match[str]) -> str:
        nonlocal dp4a_count
        dp4a_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        dst = m.group("dst").strip()
        a = m.group("a").strip()
        b = m.group("b").strip()
        c = m.group("c").strip()
        lines = [
            f"{indent}// cuda-xray dp4a dependency-preserving shim",
            f"{indent}{guard}xor.b32 {dst}, {a}, {b};",
            f"{indent}{guard}xor.b32 {dst}, {dst}, {c};",
        ]
        return "\n".join(lines)

    text = _RE_DP4A.sub(_rewrite_dp4a, text)

    cvt_irnd_count = 0

    def _rewrite_cvt_irnd(m: re.Match[str]) -> str:
        nonlocal cvt_irnd_count
        cvt_irnd_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        fty = m.group("fty")
        dst = m.group("dst").strip()
        src = m.group("src").strip()
        bty = "b64" if fty == "f64" else ("b16" if fty in ("f16", "bf16") else "b32")
        return f"{indent}{guard}mov.{bty} {dst}, {src}; // cuda-xray cvt.irnd.{fty}.{fty} shim"

    text = _RE_CVT_FLOAT_INT_RND.sub(_rewrite_cvt_irnd, text)

    abs_int_count = 0

    def _rewrite_abs_int(m: re.Match[str]) -> str:
        nonlocal abs_int_count
        abs_int_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        sty = m.group("sty")
        dst = m.group("dst").strip()
        src = m.group("src").strip()
        return f"{indent}{guard}neg.{sty} {dst}, {src}; // cuda-xray abs.{sty} dep shim"

    text = _RE_ABS_INT.sub(_rewrite_abs_int, text)

    cvt_fp4_count = 0

    def _rewrite_cvt_fp4(m: re.Match[str]) -> str:
        nonlocal cvt_fp4_count
        cvt_fp4_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        dst = m.group("dst").strip()
        rest_parts = [p.strip() for p in m.group("rest").split(",") if p.strip()]
        src0 = rest_parts[0] if rest_parts else "0"
        return f"{indent}{guard}cvt.u32.u8 {dst}, {src0}; // cuda-xray cvt.fp4/mx packed dep shim"

    text = _RE_CVT_FP4_PACKED.sub(_rewrite_cvt_fp4, text)

    mov_vec4_count = 0

    def _rewrite_mov_vec4(m: re.Match[str]) -> str:
        nonlocal mov_vec4_count
        mov_vec4_count += 1
        indent = m.group("indent")
        guard = m.group("guard") or ""
        src = m.group("src").strip()
        lines = [f"{indent}// cuda-xray mov.b32 4-byte unpack dep shim"]
        for d in (m.group("d0"), m.group("d1"), m.group("d2"), m.group("d3")):
            ds = d.strip()
            if ds and ds != "_":
                lines.append(f"{indent}{guard}cvt.u8.u32 {ds}, {src};")
        return "\n".join(lines)

    text = _RE_MOV_VEC4_UNPACK.sub(_rewrite_mov_vec4, text)

    normalized_ops: list[dict[str, Any]] = list(noop_meta["normalized_ops"])
    if bar_red_count:
        normalized_ops.append({
            "kind": "bar_red",
            "count": bar_red_count,
            "strategy": "bar_sync_plus_pred_dep",
        })
    if block_scaled_count:
        normalized_ops.append({
            "kind": "mma_block_scale",
            "count": block_scaled_count,
            "strategy": "dependency_preserving_opaque_b32",
        })
    if int8_count:
        normalized_ops.append({
            "kind": "mma_int8",
            "count": int8_count,
            "strategy": "dependency_preserving_opaque_b32",
        })
    if dp4a_count:
        normalized_ops.append({
            "kind": "dp4a",
            "count": dp4a_count,
            "strategy": "dependency_preserving_xor_b32",
        })
    if cvt_irnd_count:
        normalized_ops.append({
            "kind": "cvt_float_irnd",
            "count": cvt_irnd_count,
            "strategy": "dependency_preserving_mov",
        })
    if abs_int_count:
        normalized_ops.append({
            "kind": "abs_int",
            "count": abs_int_count,
            "strategy": "dependency_preserving_neg",
        })
    if cvt_fp4_count:
        normalized_ops.append({
            "kind": "cvt_fp4_packed",
            "count": cvt_fp4_count,
            "strategy": "dependency_preserving_cvt",
        })
    if mov_vec4_count:
        normalized_ops.append({
            "kind": "mov_vec4_unpack",
            "count": mov_vec4_count,
            "strategy": "dependency_preserving_byte_unpack",
        })

    fp8_mma_count = int(noop_meta.get("fp8_mma_count") or 0)
    cvt_tf32_count = int(noop_meta.get("cvt_tf32_count") or 0)
    meta = {
        "shims_applied": bool(normalized_ops),
        "normalized_ops": normalized_ops,
        "opaque_mma_count": block_scaled_count + int8_count + fp8_mma_count,
        "block_scaled_mma_count": block_scaled_count,
        "int8_mma_count": int8_count,
        "fp8_mma_count": fp8_mma_count,
        "cvt_tf32_count": cvt_tf32_count,
        "dp4a_count": dp4a_count,
        "cvt_float_irnd_count": cvt_irnd_count,
        "abs_int_count": abs_int_count,
        "cvt_fp4_packed_count": cvt_fp4_count,
        "mov_vec4_unpack_count": mov_vec4_count,
        "stripped_cache_hints": stripped_hints,
        "l2_bulk_prefetch_count": l2_prefetch_count,
        "device_graph_conditional_count": cond_count,
        "bar_red_count": bar_red_count,
        "bar_red_mode": "shim_bar_sync_dep" if bar_red_count else "none",
    }
    return text, meta


def _parse_warnings(text: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    warnings: list[dict[str, Any]] = []
    counts = {
        "guarded_bra_uni": 0,
        "unguarded_bra_uni": 0,
        "unfused_float": 0,
    }
    for m in _RE_BRA_UNI_WARN.finditer(text):
        cnt = int(m.group(1))
        kind = m.group(2)
        if kind == "guarded":
            counts["guarded_bra_uni"] += cnt
            warnings.append({
                "code": "D-UNI",
                "severity": "WARNING",
                "kind": "guarded_bra_uni",
                "count": cnt,
                "message": (
                    f"{cnt} guarded bra.uni instruction(s) read as bra under D-UNI "
                    "(verify warp-uniform guard predicate on sm_90a+/sm_120a+)."
                ),
            })
        else:
            counts["unguarded_bra_uni"] += cnt
            warnings.append({
                "code": "D-UNI",
                "severity": "INFO",
                "kind": "unguarded_bra_uni",
                "count": cnt,
                "message": (
                    f"{cnt} unguarded bra.uni instruction(s) read as bra (exact for unguarded branch)."
                ),
            })
    for m in _RE_DUNF_WARN.finditer(text):
        cnt = int(m.group(1))
        counts["unfused_float"] += cnt
        warnings.append({
            "code": "D-UNF",
            "severity": "INFO",
            "kind": "unfused_float_ops",
            "count": cnt,
            "message": (
                f"{cnt} floating-point add/sub/mul without rounding modifier read as unfused .rn (D-UNF)."
            ),
        })
    return warnings, counts


def parse_evtchk_ptx_output(stdout: str) -> dict[str, Any]:
    """Parse one-line tab-separated `evtchk` output for a `.ptx` file."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if len(lines) != 1 or re.search(r"\d{20}", "\t".join(lines[0].split("\t")[2:])):
        return {
            "status": "ERROR",
            "verdict_raw": "",
            "refusal_reason": "evtchk produced empty output" if not lines else "Invalid evtchk decode record",
            "warnings": [],
            "warning_counts": {"guarded_bra_uni": 0, "unguarded_bra_uni": 0, "unfused_float": 0},
        }
    line = lines[0]
    parts = line.split("\t")
    status = parts[0].strip().upper()
    tail = "\t".join(parts[3:]) if len(parts) > 3 else ("\t".join(parts[1:]) if len(parts) > 1 else "")
    warnings, counts = _parse_warnings(line)
    refusal_reason: str | None = None
    if status in ("REFUSED", "NOTCOV"):
        refusal_reason = tail.strip() or line.strip()
    elif (
        status != "DECODED" or len(parts) < 3 or not parts[1].strip() or parts[2].strip() != "-"
        or any(field.strip().upper().startswith(("REFUSED", "NOTCOV", "ERROR")) for field in parts[3:])
    ):
        status = "ERROR"
        refusal_reason = line.strip()
    return {
        "status": status,
        "verdict_raw": line.strip(),
        "refusal_reason": refusal_reason,
        "warnings": warnings,
        "warning_counts": counts,
    }


def parse_evtchk_litmus_output(stdout: str, *, audit: bool = False) -> dict[str, Any]:
    """Parse tab-separated `evtchk` output for a `.litmus` file (normal or `--audit`)."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines or (not audit and len(lines) != 1) or any(re.search(r"\d{20}", "\t".join(line.split("\t")[2:])) for line in lines):
        return {
            "mark": "ERROR",
            "verdict": "error",
            "verdict_raw": "",
            "faults": [],
            "checked_status": "-",
            "check_detail": "",
            "race_witness": None,
            "execs": None,
            "programs": None,
            "evtchk_ms": None,
            "warnings": [],
            "warning_counts": {"guarded_bra_uni": 0, "unguarded_bra_uni": 0, "unfused_float": 0},
            "audit": None,
        }

    if audit:
        audits = [ln for ln in lines if ln.startswith("AUDIT\t")]
        if len(audits) != 1 or any(not ln.startswith(("DIS\t", "AUDIT\t")) for ln in lines):
            return parse_evtchk_litmus_output("")
        audit_line = audits[0]
        parts = audit_line.split("\t")
        dis_lines = [ln for ln in lines if ln.startswith("DIS\t")]
        kv: dict[str, Any] = {}
        evtchk_ms: int | None = None
        for tok in parts[2:]:
            ms_m = _RE_MS.match(tok.strip())
            if ms_m:
                evtchk_ms = int(ms_m.group(1))
                continue
            sp = tok.strip().split(" ", 1)
            if len(sp) == 2:
                k, v = sp[0], sp[1]
                if k in kv:
                    return parse_evtchk_litmus_output("")
                kv[k] = int(v) if v.isascii() and v.isdecimal() else v
        disagreements = kv.get("disagreements")
        if not parts[1].strip() or type(disagreements) is not int or disagreements < len(dis_lines):
            return parse_evtchk_litmus_output("")
        warnings, counts = _parse_warnings(audit_line)
        return {
            "mark": "AUDIT",
            "verdict": "clean" if disagreements == 0 else "bad",
            "verdict_raw": audit_line.strip(),
            "faults": ["audit_disagreement"] if disagreements > 0 else [],
            "checked_status": "audited",
            "check_detail": f"disagreements={disagreements}, gap={kv.get('gap', 'none')}",
            "race_witness": None,
            "execs": kv.get("candidates"),
            "programs": kv.get("programs"),
            "evtchk_ms": evtchk_ms,
            "warnings": warnings,
            "warning_counts": counts,
            "audit": {
                "metrics": kv,
                "disagreements": disagreements,
                "disagreement_lines": dis_lines,
            },
        }

    line = lines[0]
    parts = line.split("\t")
    mark = parts[0].strip().upper()
    expect_str = parts[2].strip() if len(parts) > 2 else "-"
    verdict_raw = parts[3].strip() if len(parts) > 3 else ""

    execs: int | None = None
    programs: int | None = None
    evtchk_ms: int | None = None
    checked_status = "-"
    check_detail = ""
    race_witness: str | None = None

    for idx, tok in enumerate(parts[4:], start=4):
        s = tok.strip()
        if m := _RE_EXECS.match(s):
            execs = int(m.group(1))
        elif m := _RE_PROGS.match(s):
            programs = int(m.group(1))
        elif m := _RE_MS.match(s):
            evtchk_ms = int(m.group(1))
        elif s in ("checked", "unchecked", "refused", "-"):
            if checked_status != "-":
                return parse_evtchk_litmus_output("")
            checked_status = s
            if idx + 1 < len(parts):
                nxt = parts[idx + 1].strip()
                if not nxt.startswith(("race ", "warning:")):
                    check_detail = nxt
        elif s.startswith("race "):
            race_witness = s[len("race "):].strip()

    faults: list[str] = []
    if fm := _RE_BAD_FAULTS.search(verdict_raw):
        faults = [f.strip() for f in fm.group(1).split(",") if f.strip()]

    v_low = verdict_raw.lower()
    if mark == "NOTCOV":
        verdict = "notcov"
    elif "refused" in v_low and not faults:
        verdict = "refused"
    elif faults or "bad [" in v_low or v_low.startswith("bad"):
        verdict = "bad"
    elif "undecided" in v_low:
        verdict = "undecided"
    elif re.match(r"^(?:clean|no fault found)(?:,|$)", v_low):
        passed = mark == "PASS" and parts[1].strip() and checked_status != "refused" and not race_witness
        verdict = "clean" if passed else "error"
    else:
        verdict = "error"

    warnings, counts = _parse_warnings(line)
    return {
        "mark": mark,
        "expect": expect_str,
        "verdict": verdict,
        "verdict_raw": verdict_raw,
        "faults": faults,
        "checked_status": checked_status,
        "check_detail": check_detail,
        "race_witness": race_witness,
        "execs": execs,
        "programs": programs,
        "evtchk_ms": evtchk_ms,
        "warnings": warnings,
        "warning_counts": counts,
        "audit": None,
    }


def _compile_cu_to_ptx(
    cu_path: Path,
    arch: str,
    out_ptx: Path,
    *,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    timeout_s: float = 300.0,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    nvcc_bin = discover_cuda_tool("nvcc", env=dict(env) if env is not None else None)
    if not nvcc_bin:
        return {
            "ok": False,
            "code": NVCC_NOT_FOUND_CODE,
            "exit_code": 1,
            "error": "nvcc not found on PATH or standard CUDA toolkit directories.",
        }
    norm_arch = normalize_arch(arch)
    cache_key: str | None = None
    if use_cache:
        cache_key = compute_cu_cache_key(
            cu_path,
            arch=norm_arch,
            kind="ptx",
            include_dirs=include_dirs,
            defines=defines,
            nvcc_flags=("-O3", *nvcc_flags),
            nvcc_bin=nvcc_bin,
            env=env,
        )
        hit = lookup_cached_ptx(cache_key, cache_dir=cache_dir)
        if hit is not None:
            cached_ptx_text, _ = hit
            out_ptx.write_text(cached_ptx_text, encoding="utf-8")
            return {
                "ok": True,
                "nvcc": nvcc_bin,
                "arch": norm_arch,
                "compile_ms": 0.0,
                "cache_hit": True,
                "cache_key": cache_key[:16],
            }

    cmd = [nvcc_bin, "-O3", "-ptx", f"-arch={norm_arch}"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    for dfn in defines:
        cmd.extend(["-D", str(dfn)])
    cmd.extend(list(nvcc_flags))
    cmd.extend(["-o", str(out_ptx), str(cu_path)])
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=_cpu_only_env(env),
        )
    except (OSError, UnicodeError, OverflowError) as exc:
        return {"ok": False, "code": "NVCC_COMPILE_FAILED", "exit_code": 2, "error": str(exc)}
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "code": "NVCC_TIMEOUT",
            "exit_code": 2,
            "error": f"nvcc compilation timed out after {timeout_s:.1f}s.",
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0 or not out_ptx.is_file():
        return {
            "ok": False,
            "code": "NVCC_COMPILE_FAILED",
            "exit_code": 2,
            "compile_ms": elapsed_ms,
            "error": (proc.stderr or proc.stdout or "nvcc failed to produce PTX").strip()[:2000],
        }
    if use_cache and cache_key is not None:
        try:
            store_cached_ptx(
                cache_key,
                out_ptx.read_text(encoding="utf-8", errors="replace"),
                cache_dir=cache_dir,
            )
        except OSError:
            pass
    return {
        "ok": True,
        "nvcc": nvcc_bin,
        "arch": norm_arch,
        "compile_ms": elapsed_ms,
        "cache_hit": False,
        "cache_key": cache_key[:16] if cache_key else None,
    }


def _not_found_response(mode: str, explicit: str | Path | None) -> dict[str, Any]:
    msg = (
        f"Explicit --evtchk-bin not found or not executable: {explicit}"
        if explicit
        else (
            "Lachesis evtchk binary not found. Pass --evtchk-bin <path>, set "
            "CUDA_XRAY_EVTCHK, add evtchk to PATH, or build with patches/build-lachesis-evtchk.sh."
        )
    )
    return {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": False,
        "mode": mode,
        "code": EVTCHK_NOT_FOUND_CODE,
        "error": msg,
        "runtime_verified": False,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "exit_code": 1,
    }


def _verification_error(mode: str, message: str, *, code: str = "EVTCHK_FAILED", exit_code: int = 2) -> dict[str, Any]:
    return {
        "schema": VERIFY_SYNC_SCHEMA, "mode": mode, "ok": False, "code": code,
        "error": message[:2000], "exit_code": exit_code, "runtime_verified": False,
        "verification_scope": "sync_and_decode_only", "numerical_equivalence_verified": False,
    }


def _valid_timeout(value: float) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def verify_ptx_sync(
    *,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    evtchk_bin: str | Path | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Mode A: CPU-only PTX static sync & decode audit via Lachesis `evtchk`."""
    if bool(ptx_path) == bool(cu_path):
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "ptx_decode",
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --ptx <file.ptx> or --cu <file.cu>.",
            "runtime_verified": False,
            "verification_scope": "sync_and_decode_only",
            "numerical_equivalence_verified": False,
            "exit_code": 1,
        }

    if not _valid_timeout(timeout_s):
        return _verification_error("ptx_decode", "Timeout must be finite and positive.",
                                   code="INVALID_INPUT", exit_code=1)
    resolved_bin, bin_source = discover_evtchk(explicit=evtchk_bin, env=env)
    if not resolved_bin:
        return _not_found_response("ptx_decode", evtchk_bin)

    compile_meta: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="cuda_xray_lachesis_") as tmpdir:
        tmp_root = Path(tmpdir)
        if cu_path is not None:
            src_cu = Path(cu_path)
            if not src_cu.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": "FILE_NOT_FOUND",
                    "error": f"CUDA source file not found: {src_cu}",
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": 1,
                }
            target_arch = arch or "sm_120a"
            compiled_ptx = tmp_root / f"{src_cu.stem}.{target_arch}.ptx"
            comp = _compile_cu_to_ptx(
                src_cu,
                target_arch,
                compiled_ptx,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                timeout_s=max(timeout_s, 60.0),
                env=env,
            )
            if not comp["ok"]:
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": comp["code"],
                    "error": comp["error"],
                    "input": str(src_cu),
                    "arch": target_arch,
                    "evtchk_bin": resolved_bin,
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": int(comp["exit_code"]),
                }
            compile_meta = comp
            raw_ptx_text = compiled_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_cu)
        else:
            src_ptx = Path(ptx_path)  # type: ignore[arg-type]
            if not src_ptx.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "ptx_decode",
                    "code": "FILE_NOT_FOUND",
                    "error": f"PTX file not found: {src_ptx}",
                    "runtime_verified": False,
                    "verification_scope": "sync_and_decode_only",
                    "numerical_equivalence_verified": False,
                    "exit_code": 1,
                }
            raw_ptx_text = src_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_ptx)

        sliced = slice_ptx_entry(raw_ptx_text, entry=entry, cache_dir=cache_dir)
        if not sliced["ok"]:
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "ptx_decode",
                "code": sliced["code"],
                "error": sliced["error"],
                "input": input_label,
                "requested_entry": entry,
                "available_entries": sliced.get("available_entries") or sliced.get("matches") or [],
                "evtchk_bin": resolved_bin,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }

        sliced_ptx = sliced["ptx"]
        inspected = inspect_blackwell_ops(sliced_ptx)
        if allow_blackwell_shims:
            final_ptx, norm_meta = normalize_blackwell_ptx(sliced_ptx)
        else:
            final_ptx = sliced_ptx
            norm_meta = {
                "shims_applied": False,
                "noops_normalized": False,
                "normalized_ops": [],
                "opaque_mma_count": inspected["opaque_mma_count"],
                "block_scaled_mma_count": inspected["block_scaled_mma_count"],
                "int8_mma_count": inspected["int8_mma_count"],
                "stripped_cache_hints": {},
                "l2_bulk_prefetch_count": inspected["l2_bulk_prefetch_count"],
                "device_graph_conditional_count": inspected["device_graph_conditional_count"],
                "bar_red_count": inspected["bar_red_count"],
                "bar_red_mode": "native" if inspected["bar_red_count"] else "none",
            }

        # Preserve .ptx extension (evtchk dispatches on `.endsWith ".ptx"`)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", sliced["entry"])[:80] or "kernel"
        work_ptx = tmp_root / f"{safe_name}.ptx"
        work_ptx.write_text(final_ptx, encoding="utf-8")

        runner = run_fn or subprocess.run
        cwd = _resolve_evtchk_cwd(resolved_bin)
        t0 = time.perf_counter()
        try:
            proc = runner(
                [resolved_bin, str(work_ptx)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                check=False,
                cwd=cwd,
                env=_cpu_only_env(env),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "ptx_decode",
                "status": "TIMEOUT",
                "code": "EVTCHK_TIMEOUT",
                "error": f"evtchk timed out after {timeout_s:.1f}s.",
                "input": input_label,
                "entry": sliced["entry"],
                "evtchk_bin": resolved_bin,
                "elapsed_ms": elapsed_ms,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 2,
            }

        except (OSError, UnicodeError, OverflowError) as exc:
            return _verification_error("ptx_decode", str(exc))
        if proc.returncode:
            return _verification_error("ptx_decode", f"evtchk exited {proc.returncode}: {proc.stderr}")
        parsed = parse_evtchk_ptx_output(proc.stdout or "")

        # Transparently retry with strictly memory-consistency no-op normalization ONLY when native
        # evtchk rejects combined cache-policy hints (L1::no_allocate.L2::evict_first), L2 bulk
        # prefetches (cp.async.bulk.prefetch.*), or device-graph conditional calls
        # (cudaGraphSetConditional). Never touches barriers, fences, atomics, SMEM, MMA, or branches.
        if not allow_blackwell_shims and parsed["status"] in ("NOTCOV", "REFUSED"):
            noop_ptx, noop_meta = normalize_safe_blackwell_noops(sliced_ptx)
            if noop_meta["noops_normalized"] and noop_ptx != final_ptx:
                work_ptx.write_text(noop_ptx, encoding="utf-8")
                try:
                    proc2 = runner(
                        [resolved_bin, str(work_ptx)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=timeout_s,
                        check=False,
                        cwd=cwd,
                        env=_cpu_only_env(env),
                    )
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if proc2.returncode:
                        return _verification_error("ptx_decode", f"evtchk exited {proc2.returncode}: {proc2.stderr}")
                    parsed2 = parse_evtchk_ptx_output(proc2.stdout or "")
                    if parsed2["status"] == "DECODED":
                        parsed = parsed2
                        norm_meta["noops_normalized"] = True
                        norm_meta["normalized_ops"] = noop_meta["normalized_ops"]
                        norm_meta["stripped_cache_hints"] = noop_meta["stripped_cache_hints"]
                        norm_meta["l2_bulk_prefetch_count"] = noop_meta["l2_bulk_prefetch_count"]
                        norm_meta["device_graph_conditional_count"] = noop_meta["device_graph_conditional_count"]
                        norm_meta["cvt_tf32_count"] = noop_meta.get("cvt_tf32_count", 0)
                        norm_meta["fp8_mma_count"] = noop_meta.get("fp8_mma_count", 0)
                except subprocess.TimeoutExpired:
                    return _verification_error("ptx_decode", "evtchk retry timed out.", code="EVTCHK_TIMEOUT")
                except (OSError, UnicodeError, OverflowError) as exc:
                    return _verification_error("ptx_decode", str(exc))

    status = parsed["status"]
    warning_counts = parsed["warning_counts"]
    ok = status == "DECODED"
    code = "OK" if ok else f"PTX_{status}"
    hint: str | None = None

    if ok and strict_bra_uni and warning_counts.get("guarded_bra_uni", 0) > 0:
        ok = False
        code = "STRICT_BRA_UNI_VIOLATION"
        hint = (
            "Guarded bra.uni detected under --strict-bra-uni (D-UNI). "
            "Verify warp-uniform guard predicate or lower to plain bra."
        )
    elif not ok and not allow_blackwell_shims:
        reason = (parsed.get("refusal_reason") or "").lower()
        if any(
            k in reason
            for k in (
                "mma.sync",
                "bar.red",
                "barrier.red",
                "l1::no_allocate",
                "evict_",
                "l2::cache_hint",
                "cp.async.bulk.prefetch",
                "cudagraphsetconditional",
            )
        ):
            hint = (
                "Re-run with --allow-blackwell-shims for dependency-preserving sync/decode "
                "normalization, or build patched evtchk via patches/build-lachesis-evtchk.sh."
            )

    bar_red_mode = norm_meta["bar_red_mode"]
    if ok and not allow_blackwell_shims and inspected["bar_red_count"] > 0:
        bar_red_mode = "native_havoc"

    if norm_meta["shims_applied"]:
        decode_mode = "blackwell_shims"
    elif norm_meta.get("noops_normalized"):
        decode_mode = "native_evtchk_normalized_noops"
    else:
        decode_mode = "native_evtchk"
    ptx_verif_status = "DECODED_NO_LITMUS_MATCH" if ok else "BLOCKED_UNSUPPORTED_OP"
    result: dict[str, Any] = {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": ok,
        "mode": "ptx_decode",
        "decode_mode": decode_mode,
        "status": status,
        "verification_status": ptx_verif_status,
        "code": code,
        "input": input_label,
        "entry": sliced["entry"],
        "total_entries_in_module": sliced["total_entries"],
        "sliced_single_entry": sliced["total_entries"] > 1,
        "included_funcs": sliced["included_funcs"],
        "elapsed_ms": elapsed_ms,
        "evtchk_bin": resolved_bin,
        "evtchk_source": bin_source,
        "warnings": parsed["warnings"],
        "warning_counts": warning_counts,
        "refusal_reason": parsed["refusal_reason"],
        "shims_applied": norm_meta["shims_applied"],
        "noops_normalized": bool(norm_meta.get("noops_normalized", False)),
        "normalized_ops": norm_meta["normalized_ops"],
        "opaque_mma_count": norm_meta["opaque_mma_count"],
        "stripped_cache_hints": norm_meta["stripped_cache_hints"],
        "l2_bulk_prefetch_count": norm_meta.get("l2_bulk_prefetch_count", 0),
        "device_graph_conditional_count": norm_meta.get("device_graph_conditional_count", 0),
        "bar_red_mode": bar_red_mode,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0 if ok else 2,
    }
    if compile_meta is not None:
        result["compile"] = compile_meta
    if hint:
        result["hint"] = hint
    return result


# ---------------------------------------------------------------------------
# Mode B: Curated Parameterized Sync-Litmus Templates
# ---------------------------------------------------------------------------

def _parse_bool_param(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Parameter {name!r} expects a boolean (true/false), got {val!r}.")


def _parse_int_param(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    try:
        v = int(str(val).strip(), 0)
    except ValueError as exc:
        raise ValueError(f"Parameter {name!r} expects an integer, got {val!r}.") from exc
    if lo is not None and v < lo:
        raise ValueError(f"Parameter {name!r} must be >= {lo}, got {v}.")
    if hi is not None and v > hi:
        raise ValueError(f"Parameter {name!r} must be <= {hi}, got {v}.")
    return v


def _gen_cta_barsync(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    barrier = _parse_bool_param(params.get("barrier", True), "barrier")
    placement = str(params.get("placement", "between")).strip().lower()
    if placement not in ("between", "before", "after", "none"):
        raise ValueError("Parameter 'placement' must be one of: between, before, after, none.")
    barrier_id = _parse_int_param(params.get("barrier_id", 0), "barrier_id", lo=0, hi=15)
    threads = _parse_int_param(params.get("threads", 64), "threads", lo=64, hi=1024)
    if threads % 32 != 0:
        raise ValueError("Parameter 'threads' must be a multiple of 32 (>= 64 for 2 warps).")

    eff_placement = "none" if not barrier else placement
    bar_stmt = f"  bar.sync {barrier_id};\n"
    t0_pre = bar_stmt if eff_placement == "before" else ""
    t0_mid = bar_stmt if eff_placement == "between" else ""
    t0_post = bar_stmt if eff_placement == "after" else ""

    text = (
        f"name cta-barsync (barrier={barrier}, placement={eff_placement}, id={barrier_id}, threads={threads})\n"
        "status PTX\n"
        "note Cross-warp CTA shared-memory reduction handoff (__syncthreads between shared store/load).\n"
        "expect forbidden\n"
        "program clean\n"
        f"block {threads}\n"
        "local .shared .align 4 .u32 red[2];\n"
        "values 0 1 2\n"
        "thread 0 0\n"
        f"{t0_pre}"
        "  st.shared.u32 [red], 1;\n"
        f"{t0_mid}"
        "  ld.shared.u32 %r0, [red+4];\n"
        f"{t0_post}"
        "thread 0 32\n"
        f"{t0_pre}"
        "  st.shared.u32 [red+4], 2;\n"
        f"{t0_mid}"
        "  ld.shared.u32 %r0, [red];\n"
        f"{t0_post}"
        "reads 0 0\n"
    )
    resolved = {
        "barrier": barrier,
        "placement": eff_placement,
        "barrier_id": barrier_id,
        "threads": threads,
    }
    return text, resolved


def _gen_cpasync_ring(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    stages = _parse_int_param(params.get("stages", 2), "stages", lo=2, hi=3)
    default_wg = stages - 1
    wait_group = _parse_int_param(params.get("wait_group", default_wg), "wait_group", lo=0, hi=stages + 1)
    warp_sync = _parse_bool_param(params.get("warp_sync", True), "warp_sync")
    commit_stage0 = _parse_bool_param(params.get("commit_stage0", True), "commit_stage0")

    decl_lines = [f"decl .global .u32 w{k}[1] = {{{k + 1}}};" for k in range(stages)]
    local_lines = [f"local .shared .align 4 .u32 s{k};" for k in range(stages)]
    vals = " ".join(str(k) for k in range(stages + 1))

    prime_lines = [f"  st.shared.u32 [s{k}], %r0;" for k in range(stages)]
    copy_lines: list[str] = []
    for k in range(stages):
        copy_lines.append(f"  cp.async.ca.shared.global [s{k}], [w{k}], 4;")
        if k > 0 or commit_stage0:
            copy_lines.append("  cp.async.commit_group;")

    sync_line = "  bar.warp.sync 0xffffffff;\n" if warp_sync else ""
    text = (
        f"name cpasync-ring (stages={stages}, wait_group={wait_group}, warp_sync={warp_sync}, commit_stage0={commit_stage0})\n"
        "status PTX\n"
        "note Multi-stage cp.async producer/consumer ring (kStages ring + wait_group + bar.warp.sync).\n"
        "expect forbidden\n"
        "program clean\n"
        "block 2\n"
        + "\n".join(decl_lines) + "\n"
        + "\n".join(local_lines) + "\n"
        + f"values {vals}\n"
        "thread 0 0\n"
        "  ENTRY:\n"
        "  mov.u32 %r2, %tid.x;\n"
        "  setp.ne.u32 %p0, %r2, 0;\n"
        "  @%p0 bra SYNC;\n"
        "  mov.u32 %r0, 0;\n"
        + "\n".join(prime_lines) + "\n"
        + "\n".join(copy_lines) + "\n"
        f"  cp.async.wait_group {wait_group};\n"
        "  SYNC:\n"
        f"{sync_line}"
        "  @%p0 bra READ;\n"
        "  cp.async.wait_group 0;\n"
        "  exit;\n"
        "  READ:\n"
        "  ld.shared.u32 %r1, [s0];\n"
        "  exit;\n"
        "thread 0 1\n"
        "  bra ENTRY;\n"
        "reads 1 0\n"
    )
    resolved = {
        "stages": stages,
        "wait_group": wait_group,
        "warp_sync": warp_sync,
        "commit_stage0": commit_stage0,
    }
    return text, resolved


def _gen_tma_mbarrier_ring(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    init_barrier = _parse_bool_param(params.get("init_barrier", True), "init_barrier")
    copy_bytes = _parse_int_param(params.get("copy_bytes", 16), "copy_bytes", lo=16, hi=64)
    if copy_bytes % 16 != 0:
        raise ValueError("Parameter 'copy_bytes' must be a multiple of 16.")
    expect_tx_bytes = _parse_int_param(
        params.get("expect_tx_bytes", copy_bytes), "expect_tx_bytes", lo=0, hi=256
    )
    consumer_parity = _parse_int_param(params.get("consumer_parity", 0), "consumer_parity", lo=0, hi=1)
    arrive_order = str(params.get("arrive_order", "release")).strip().lower()
    if arrive_order not in ("release", "relaxed"):
        raise ValueError("Parameter 'arrive_order' must be 'release' or 'relaxed'.")
    wait_order = str(params.get("wait_order", "acquire")).strip().lower()
    if wait_order not in ("acquire", "relaxed"):
        raise ValueError("Parameter 'wait_order' must be 'acquire' or 'relaxed'.")

    words = copy_bytes // 4
    init_vals = ", ".join(["1"] * words)
    bar_line = "  bar.sync 0;\n" if init_barrier else ""
    if expect_tx_bytes > 0:
        arrive_line = (
            f"  mbarrier.arrive.expect_tx.{arrive_order}.cta.shared::cta.b64 _, [mbar], {expect_tx_bytes};\n"
        )
    else:
        arrive_line = f"  mbarrier.arrive.{arrive_order}.cta.shared::cta.b64 _, [mbar];\n"

    text = (
        f"name tma-mbarrier-ring (init_barrier={init_barrier}, copy_bytes={copy_bytes}, "
        f"expect_tx_bytes={expect_tx_bytes}, consumer_parity={consumer_parity}, "
        f"arrive_order={arrive_order}, wait_order={wait_order})\n"
        "status PTX\n"
        "note Blackwell SM120/SM121 TMA (cp.async.bulk) + mbarrier producer/consumer handoff.\n"
        "expect forbidden\n"
        "program clean\n"
        "block 64\n"
        f"decl .global .align 16 .u32 src[{words}] = {{{init_vals}}};\n"
        "local .shared .align 8 .b64 mbar;\n"
        f"local .shared .align 16 .b8 tile[{copy_bytes}];\n"
        "values 0 1\n"
        "thread 0 0\n"
        "  mbarrier.init.shared::cta.b64 [mbar], 1;\n"
        f"{bar_line}"
        f"{arrive_line}"
        f"  cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [tile], [src], {copy_bytes}, [mbar];\n"
        "thread 0 32\n"
        f"{bar_line}"
        "  LW:\n"
        f"  mbarrier.try_wait.parity.{wait_order}.cta.shared::cta.b64 %p0, [mbar], {consumer_parity};\n"
        "  @!%p0 bra LW;\n"
        "  ld.shared.u32 %r0, [tile];\n"
        "reads 1 0\n"
    )
    resolved = {
        "init_barrier": init_barrier,
        "copy_bytes": copy_bytes,
        "expect_tx_bytes": expect_tx_bytes,
        "consumer_parity": consumer_parity,
        "arrive_order": arrive_order,
        "wait_order": wait_order,
    }
    return text, resolved


def _fence_stmt(scope: str) -> str:
    s = scope.strip().lower()
    if s in ("gl", "gpu"):
        return "  membar.gl;\n"
    if s == "sys":
        return "  membar.sys;\n"
    if s == "cta":
        return "  membar.cta;\n"
    if s == "none":
        return ""
    raise ValueError(f"Unsupported fence scope {scope!r}; expected gl, gpu, sys, cta, or none.")


def _gen_splitkv_cross_cta(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    fence_scope = str(params.get("fence_scope", "gl")).strip().lower()
    consumer_fence_scope = str(params.get("consumer_fence_scope", fence_scope)).strip().lower()
    reset_order = str(params.get("reset_order", "after_fence")).strip().lower()
    if reset_order not in ("after_fence", "before_fence", "none", "racy_early"):
        raise ValueError(
            "Parameter 'reset_order' must be one of: after_fence, before_fence, none, racy_early."
        )

    prod_fence = _fence_stmt(fence_scope)
    cons_fence = _fence_stmt(consumer_fence_scope)

    racy_pre = "  st.global.u32 [cnt], 0;\n" if reset_order == "racy_early" else ""
    reset_before = "  st.global.u32 [cnt], 0;\n" if reset_order == "before_fence" else ""
    reset_after = "  st.global.u32 [cnt], 0;\n" if reset_order == "after_fence" else ""

    text = (
        f"name splitkv-cross-cta (fence_scope={fence_scope}, consumer_fence_scope={consumer_fence_scope}, "
        f"reset_order={reset_order})\n"
        "status PTX\n"
        "note Cross-CTA split-KV publish/arrival counter handoff (membar.gl + atom.global.add).\n"
        "expect forbidden\n"
        "program clean\n"
        "grid 2\n"
        "decl .global .align 128 .u32 op[32];\n"
        "decl .global .align 128 .u32 cnt[32];\n"
        "values 0 1 2\n"
        "thread 0 0\n"
        "  st.global.u32 [op], 1;\n"
        f"{prod_fence}"
        "  atom.global.add.u32 %r0, [cnt], 1;\n"
        "thread 1 0\n"
        f"{racy_pre}"
        "  atom.global.add.u32 %r1, [cnt], 1;\n"
        "  setp.ne.u32 %p0, %r1, 1;\n"
        "  @%p0 bra DONE;\n"
        f"{reset_before}"
        f"{cons_fence}"
        f"{reset_after}"
        "  ld.global.u32 %r2, [op];\n"
        "  DONE:\n"
        "reads 1 1 0\n"
    )
    resolved = {
        "fence_scope": fence_scope,
        "consumer_fence_scope": consumer_fence_scope,
        "reset_order": reset_order,
    }
    return text, resolved


def _gen_atomic_global_reduce(params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    atomic_op = str(params.get("atomic_op", "max")).strip().lower()
    if atomic_op not in ("max", "min", "add"):
        raise ValueError("Parameter 'atomic_op' must be one of: max, min, add.")
    use_atomic = _parse_bool_param(params.get("use_atomic", True), "use_atomic")
    publish_payload = _parse_bool_param(params.get("publish_payload", False), "publish_payload")
    publish_fence = str(params.get("publish_fence", "gl" if publish_payload else "none")).strip().lower()
    fence_line = _fence_stmt(publish_fence)

    if publish_payload:
        if use_atomic:
            prod_op = f"  atom.global.{atomic_op}.u32 %r0, [acc], 1;\n"
            cons_op = f"  atom.global.{atomic_op}.u32 %r1, [acc], 0;\n"
        else:
            prod_op = "  st.global.u32 [acc], 1;\n"
            cons_op = "  ld.global.u32 %r1, [acc];\n"
        text = (
            f"name atomic-global-reduce (atomic_op={atomic_op}, use_atomic={use_atomic}, "
            f"publish_payload=True, publish_fence={publish_fence})\n"
            "status PTX\n"
            "note Cross-CTA global atomic reduction/amax publish handoff (modeled after Q8 amax kernel).\n"
            "expect forbidden\n"
            "program clean\n"
            "grid 2\n"
            "decl .global .align 128 .u32 payload[32];\n"
            "decl .global .align 128 .u32 acc[32];\n"
            "values 0 1 2\n"
            "thread 0 0\n"
            "  st.global.u32 [payload], 1;\n"
            f"{fence_line}"
            f"{prod_op}"
            "thread 1 0\n"
            f"{cons_op}"
            "  setp.eq.u32 %p0, %r1, 0;\n"
            "  @%p0 bra DONE;\n"
            f"{fence_line}"
            "  ld.global.u32 %r2, [payload];\n"
            "  DONE:\n"
            "reads 1 1 0\n"
        )
    else:
        if use_atomic:
            t0_body = f"  atom.global.{atomic_op}.u32 %r0, [acc], 1;\n"
            t1_body = f"  atom.global.{atomic_op}.u32 %r1, [acc], 2;\n"
        else:
            alu_op = f"{atomic_op}.u32"
            t0_body = (
                "  ld.global.u32 %r0, [acc];\n"
                f"  {alu_op} %r0, %r0, 1;\n"
                "  st.global.u32 [acc], %r0;\n"
            )
            t1_body = (
                "  ld.global.u32 %r1, [acc];\n"
                f"  {alu_op} %r1, %r1, 2;\n"
                "  st.global.u32 [acc], %r1;\n"
            )
        text = (
            f"name atomic-global-reduce (atomic_op={atomic_op}, use_atomic={use_atomic}, "
            f"publish_payload=False, publish_fence={publish_fence})\n"
            "status PTX\n"
            "note Cross-CTA global atomic max/min/add reduction without lost updates (modeled after Q8 amax kernel).\n"
            "expect forbidden\n"
            "program clean\n"
            "grid 2\n"
            "decl .global .align 128 .u32 acc[32];\n"
            "values 0 1 2\n"
            "thread 0 0\n"
            f"{t0_body}"
            "thread 1 0\n"
            f"{t1_body}"
            "reads 0 0\n"
            "reads 1 0\n"
        )
    resolved = {
        "atomic_op": atomic_op,
        "use_atomic": use_atomic,
        "publish_payload": publish_payload,
        "publish_fence": publish_fence,
    }
    return text, resolved


LITMUS_TEMPLATES: dict[str, dict[str, Any]] = {
    "cta-barsync": {
        "description": "CTA shared-memory warp reduction with configurable bar.sync presence and placement.",
        "source_pattern": "Cross-warp CTA shared-memory reduction (__syncthreads between shared store/load)",
        "generator": _gen_cta_barsync,
        "parameters": {
            "barrier": {"type": "bool", "default": True, "bug_example": False},
            "placement": {
                "type": "enum",
                "choices": ["between", "before", "after", "none"],
                "default": "between",
                "bug_example": "before",
            },
            "barrier_id": {"type": "int", "default": 0, "range": [0, 15]},
            "threads": {"type": "int", "default": 64, "range": [64, 1024]},
        },
    },
    "cpasync-ring": {
        "description": "Multi-stage cp.async producer/consumer ring with configurable stages and wait_group depth.",
        "source_pattern": "Multi-stage cp.async staged GEMV/GEMM (kStages ring + cp.async.wait_group + bar.warp.sync)",
        "generator": _gen_cpasync_ring,
        "parameters": {
            "stages": {"type": "int", "default": 2, "range": [2, 3]},
            "wait_group": {"type": "int", "default": "stages - 1", "bug_example": 2},
            "warp_sync": {"type": "bool", "default": True, "bug_example": False},
            "commit_stage0": {"type": "bool", "default": True, "bug_example": False},
        },
    },
    "tma-mbarrier-ring": {
        "description": "Blackwell SM120/SM121 TMA (cp.async.bulk) + mbarrier producer/consumer ring with phase/parity/expect_tx checks.",
        "source_pattern": "Blackwell SM120/SM121 TMA bulk load + mbarrier.arrive.expect_tx + try_wait.parity",
        "generator": _gen_tma_mbarrier_ring,
        "parameters": {
            "init_barrier": {"type": "bool", "default": True, "bug_example": False},
            "copy_bytes": {"type": "int", "default": 16, "range": [16, 64]},
            "expect_tx_bytes": {"type": "int", "default": 16, "bug_example": 0},
            "consumer_parity": {"type": "int", "default": 0, "choices": [0, 1], "bug_example": 1},
            "arrive_order": {"type": "enum", "choices": ["release", "relaxed"], "default": "release"},
            "wait_order": {"type": "enum", "choices": ["acquire", "relaxed"], "default": "acquire", "bug_example": "relaxed"},
        },
    },
    "splitkv-cross-cta": {
        "description": "Cross-CTA split-KV publish/arrival handoff with configurable fence scope (gl/gpu/sys/cta/none) and counter reset order.",
        "source_pattern": "Cross-CTA split-KV attention merge (membar.gl + atom.global.add + counter reset ordering)",
        "generator": _gen_splitkv_cross_cta,
        "parameters": {
            "fence_scope": {
                "type": "enum",
                "choices": ["gl", "gpu", "sys", "cta", "none"],
                "default": "gl",
                "bug_example": "cta",
            },
            "consumer_fence_scope": {
                "type": "enum",
                "choices": ["gl", "gpu", "sys", "cta", "none"],
                "default": "same as fence_scope",
                "bug_example": "cta",
            },
            "reset_order": {
                "type": "enum",
                "choices": ["after_fence", "before_fence", "none", "racy_early"],
                "default": "after_fence",
                "bug_example": "racy_early",
            },
        },
    },
    "atomic-global-reduce": {
        "description": "Cross-CTA global atomic reduction/amax (atom.global.{max,min,add}) checking RMW atomicity and optional payload publish fencing.",
        "source_pattern": "Q8 amax / global reduction (atom.global.max.u32 across CTAs)",
        "generator": _gen_atomic_global_reduce,
        "parameters": {
            "atomic_op": {
                "type": "enum",
                "choices": ["max", "min", "add"],
                "default": "max",
            },
            "use_atomic": {
                "type": "bool",
                "default": True,
                "bug_example": False,
            },
            "publish_payload": {
                "type": "bool",
                "default": False,
            },
            "publish_fence": {
                "type": "enum",
                "choices": ["gl", "gpu", "sys", "cta", "none"],
                "default": "none",
                "bug_example": "cta",
            },
        },
    },
}


def list_litmus_templates() -> dict[str, Any]:
    """Return metadata for all built-in parameterized sync-litmus templates."""
    items = []
    for name, spec in LITMUS_TEMPLATES.items():
        items.append({
            "name": name,
            "description": spec["description"],
            "source_pattern": spec["source_pattern"],
            "parameters": spec["parameters"],
        })
    return {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": True,
        "mode": "list_templates",
        "template_count": len(items),
        "templates": items,
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0,
    }


def render_litmus_template(template_name: str, params: Mapping[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Render a parameterized sync-litmus template into `.litmus` text + resolved params."""
    key = template_name.strip().lower()
    if key not in LITMUS_TEMPLATES:
        available = ", ".join(sorted(LITMUS_TEMPLATES.keys()))
        raise ValueError(f"Unknown template {template_name!r}. Available templates: {available}")
    spec = LITMUS_TEMPLATES[key]
    allowed = set(spec["parameters"].keys())
    raw_params = dict(params or {})
    unknown = sorted(set(raw_params.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {unknown} for template {key!r}. Allowed: {sorted(allowed)}"
        )
    return spec["generator"](raw_params)


def parse_param_pairs(pairs: Sequence[str]) -> dict[str, str]:
    """Parse repeatable CLI `--param k=v` arguments into a dict."""
    out: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid --param {item!r}: expected key=value.")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --param {item!r}: empty key.")
        out[k] = v.strip()
    return out


def verify_litmus_sync(
    *,
    template: str | None = None,
    params: Mapping[str, Any] | None = None,
    litmus_path: str | Path | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_s: int = DEFAULT_CHECK_S,
    audit: bool = False,
    match_expect: bool = False,
    emit_litmus_path: str | Path | None = None,
    evtchk_bin: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Mode B: Run a parameterized sync-litmus template or raw `.litmus` file through `evtchk`."""
    if bool(template) == bool(litmus_path):
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "litmus",
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --template <name> or --litmus <file.litmus>.",
            "runtime_verified": False,
            "verification_scope": "sync_and_decode_only",
            "numerical_equivalence_verified": False,
            "exit_code": 1,
        }

    if not _valid_timeout(timeout_s) or not _valid_timeout(check_s):
        return _verification_error("litmus", "Timeout must be finite and positive.",
                                   code="INVALID_INPUT", exit_code=1)
    resolved_bin, bin_source = discover_evtchk(explicit=evtchk_bin, env=env)
    if not resolved_bin:
        return _not_found_response("litmus_template" if template else "litmus_file", evtchk_bin)

    resolved_params: dict[str, Any] | None = None
    litmus_text: str | None = None
    input_label: str

    if template:
        try:
            litmus_text, resolved_params = render_litmus_template(template, params=params)
        except ValueError as exc:
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_template",
                "template": template,
                "code": "INVALID_TEMPLATE_PARAM",
                "error": str(exc),
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }
        input_label = f"template:{template}"
        if emit_litmus_path:
            Path(emit_litmus_path).write_text(litmus_text, encoding="utf-8")
    else:
        src = Path(litmus_path)  # type: ignore[arg-type]
        if not src.is_file():
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_file",
                "code": "FILE_NOT_FOUND",
                "error": f"Litmus file not found: {src}",
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 1,
            }
        input_label = str(src)

    with tempfile.TemporaryDirectory(prefix="cuda_xray_litmus_") as tmpdir:
        if litmus_text is not None:
            run_file = Path(tmpdir) / f"{template}.litmus"
            run_file.write_text(litmus_text, encoding="utf-8")
        else:
            run_file = src.absolute()

        cmd = [resolved_bin]
        if audit:
            cmd.append("--audit")
        else:
            cmd.extend(["--time", str(max(1, int(timeout_s))), "--check-s", str(max(1, int(check_s)))])
        cmd.append(str(run_file))

        runner = run_fn or subprocess.run
        cwd = _resolve_evtchk_cwd(resolved_bin)
        t0 = time.perf_counter()
        try:
            proc = runner(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s + max(5.0, float(check_s) + 5.0),
                check=False,
                cwd=cwd,
                env=_cpu_only_env(env),
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except subprocess.TimeoutExpired:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "litmus_template" if template else "litmus_file",
                "template": template,
                "params": resolved_params,
                "verdict": "timeout",
                "code": "EVTCHK_TIMEOUT",
                "error": f"evtchk timed out after {timeout_s:.1f}s.",
                "elapsed_ms": elapsed_ms,
                "evtchk_bin": resolved_bin,
                "runtime_verified": False,
                "verification_scope": "sync_and_decode_only",
                "numerical_equivalence_verified": False,
                "exit_code": 2,
            }

        except (OSError, UnicodeError, OverflowError) as exc:
            return _verification_error("litmus_template" if template else "litmus_file", str(exc))
        if proc.returncode:
            return _verification_error("litmus_template" if template else "litmus_file",
                                       f"evtchk exited {proc.returncode}: {proc.stderr}")
        parsed = parse_evtchk_litmus_output(proc.stdout or "", audit=audit)

    verdict = parsed["verdict"]
    if audit:
        ok = (parsed.get("audit") or {}).get("disagreements", 1) == 0
        code = "OK" if ok else ("AUDIT_ERROR" if verdict == "error" else "AUDIT_DISAGREEMENT")
    elif match_expect and litmus_path is not None:
        ok = parsed["mark"] == "PASS" and verdict in ("bad", "clean")
        code = "OK" if ok else f"LITMUS_{parsed['mark']}"
    else:
        ok = verdict == "clean"
        if ok:
            code = "OK"
        elif parsed["faults"]:
            code = "SYNC_BUG_" + "_".join(f.upper() for f in parsed["faults"])
        else:
            code = f"LITMUS_{verdict.upper()}"

    result: dict[str, Any] = {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": ok,
        "mode": "litmus_template" if template else "litmus_file",
        "code": code,
        "input": input_label,
        "verdict": verdict,
        "verdict_raw": parsed["verdict_raw"],
        "mark": parsed["mark"],
        "faults": parsed["faults"],
        "checked_status": parsed["checked_status"],
        "check_detail": parsed["check_detail"],
        "race_witness": parsed["race_witness"],
        "execs": parsed["execs"],
        "programs": parsed["programs"],
        "evtchk_ms": parsed["evtchk_ms"],
        "elapsed_ms": elapsed_ms,
        "evtchk_bin": resolved_bin,
        "evtchk_source": bin_source,
        "warnings": parsed["warnings"],
        "warning_counts": parsed["warning_counts"],
        "verification_scope": "sync_and_decode_only",
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0 if ok else 2,
    }
    if template:
        result["template"] = template
        result["params"] = resolved_params
    if parsed.get("audit") is not None:
        result["audit"] = parsed["audit"]
    return result


# ---------------------------------------------------------------------------
# Smart Auto-Applicability & Deterministic PTX-to-Template Parameter Extraction
# ---------------------------------------------------------------------------

_RE_PTX_ST_SHARED = re.compile(r"^st(?:\.[a-z0-9_:]+)*\.shared(?:::cta)?(?:\.|$)")
_RE_PTX_LD_SHARED = re.compile(r"^ld(?:\.[a-z0-9_:]+)*\.shared(?:::cta)?(?:\.|$)")
_RE_PTX_ST_GLOBAL = re.compile(r"^st(?:\.[a-z0-9_:]+)*\.global(?:\.|$)")
_RE_PTX_LD_GLOBAL = re.compile(r"^ld(?:\.[a-z0-9_:]+)*\.global(?:\.|$)")
_RE_PTX_ATOM_GLOBAL = re.compile(r"^(?:atom|red)(?:\.[a-z0-9_:]+)*\.global(?:\.|$)")
_RE_PTX_BAR_SYNC = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.sync(?:\.|$)")
_RE_PTX_BAR_RED_OP = re.compile(r"^(?:bar|barrier)(?:\.cta)?\.red(?:\.|$)")
_RE_PTX_BAR_WARP = re.compile(r"^(?:bar|barrier)\.warp\.sync(?:\.|$)")
_RE_PTX_REQNTID = re.compile(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
_RE_BRACKET_ADDR = re.compile(r"\[\s*([^\]]+?)\s*\]")
_RE_INT_LIT = re.compile(r"^(?:0x[0-9a-fA-F]+|-?\d+)$")

_SOURCE_SYNC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bar.sync", re.compile(r"\b__syncthreads\s*\(|\bbar\.sync\b|\bbarrier\.sync\b")),
    ("bar.red", re.compile(r"\b__syncthreads_(?:and|or|count)\s*\(|\bbar\.red\b|\bbarrier\.red\b")),
    ("bar.warp.sync", re.compile(r"\b__syncwarp\s*\(|\bbar\.warp\.sync\b")),
    ("cp.async", re.compile(r"\bcp\.async\.(?:ca|cg|commit_group)\b|\b__pipeline_memcpy_async\b|\b__pipeline_commit\b")),
    ("cp.async.wait_group", re.compile(r"\bcp\.async\.wait_group\b|\b__pipeline_wait_prior\b")),
    ("cp.async.bulk", re.compile(r"\bcp\.async\.bulk\b|\bcp_async_bulk\b")),
    ("mbarrier", re.compile(r"\bmbarrier\.[a-z_]+|\bcuda::barrier\b|\bptx::mbarrier")),
    ("membar.cta", re.compile(r"\b__threadfence_block\s*\(|\bmembar\.cta\b|\bfence\.(?:sc|acq_rel)\.cta\b")),
    ("membar.gl", re.compile(r"\b__threadfence\s*\(|\bmembar\.gl\b|\bfence\.(?:sc|acq_rel)\.gpu\b")),
    ("membar.sys", re.compile(r"\b__threadfence_system\s*\(|\bmembar\.sys\b|\bfence\.(?:sc|acq_rel)\.sys\b")),
    ("atom.global", re.compile(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\s*\(|\batom(?:\.[a-z0-9_:]+)*\.global\b")),
)


def _parse_int_literal(token: str) -> int | None:
    s = token.strip()
    if len(s) > 20 or not _RE_INT_LIT.match(s):
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None


def _split_operands_top_level(operands: str) -> list[str]:
    """Split comma-separated PTX operands while preserving `{...}` and `[...]` groups."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in operands:
        if ch in "{[(":
            depth += 1
            cur.append(ch)
        elif ch in "}])":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                parts.append(tok)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_ptx_body_instructions(ptx_text: str) -> tuple[list[dict[str, Any]], int | None]:
    """Parse executable instructions inside `.entry` / `.func` bodies of sliced PTX.

    Returns `(instructions, reqntid_threads)`.
    """
    parsed = _parse_ptx_top_level(ptx_text, cache_dir="off")
    insts: list[dict[str, Any]] = []
    reqntid: int | None = None

    def append_body(body: str) -> None:
        for guard, op, operands in ptx_lex.instructions(body):
            insts.append({"idx": len(insts), "guard": guard, "op": op, "operands": operands})

    for fn in parsed["func_order"]:
        code = ptx_lex.mask_ptx("".join(parsed["funcs"][fn]))
        append_body(code.partition("{")[2].rpartition("}")[0])
    for ent in parsed["entries"]:
        if ent.get("is_prototype"):
            continue
        code = ptx_lex.mask_ptx("".join(ent["lines"]))
        signature, _, body = code.partition("{")
        m_req = _RE_PTX_REQNTID.search(signature)
        if m_req and reqntid is None and all(len(v or "") <= 10 for v in m_req.groups()):
            nx, ny, nz = (int(v or "1") for v in m_req.groups())
            reqntid = nx * ny * nz
        append_body(body.rpartition("}")[0])
    return insts, reqntid


def _fence_scope_from_op(op: str) -> str | None:
    """Extract normalized memory fence scope (`cta`, `gl`, `sys`) for ordering fences."""
    if op.startswith("membar."):
        if ".cta" in op:
            return "cta"
        if ".gl" in op or ".gpu" in op:
            return "gl"
        if ".sys" in op:
            return "sys"
        return None
    if op.startswith("fence."):
        if op.startswith(("fence.proxy.", "fence.mbarrier_init.")):
            return None
        if ".cta" in op:
            return "cta"
        if ".gpu" in op or ".gl" in op:
            return "gl"
        if ".sys" in op:
            return "sys"
    return None


def _atomic_scope_and_sem(op: str) -> tuple[str | None, str | None]:
    """Extract `(scope, sem)` from PTX 6.0+ scoped atomics like `atom.acq_rel.gpu.global.add.u32`."""
    toks = set(op.split("."))
    sem: str | None = None
    for s in ("acq_rel", "release", "acquire", "relaxed"):
        if s in toks:
            sem = s
            break
    scope: str | None = None
    if "sys" in toks:
        scope = "sys"
    elif "gpu" in toks or "gl" in toks:
        scope = "gl"
    elif "cta" in toks:
        scope = "cta"
    return scope, sem


def extract_litmus_params_from_ptx(sliced_ptx: str) -> dict[str, Any]:
    """Deterministically inspect a sliced `.entry` PTX and extract Mode B template parameters.

    Returns a structured dict containing:
      - `applicable` (bool)
      - `detected_primitives` (list[str])
      - `primitive_counts` (dict[str, int])
      - `matched_templates` (list[str])
      - `extracted_params` (dict[template_name, {params, confidence, extraction_notes, observed}])
      - `extraction_scope` (`"heuristic_ptx_pattern_to_litmus"`)
    """
    insts, reqntid = _parse_ptx_body_instructions(sliced_ptx)

    bar_sync_ops: list[dict[str, Any]] = []
    bar_red_ops: list[dict[str, Any]] = []
    bar_warp_ops: list[dict[str, Any]] = []
    cp_async_copy_ops: list[dict[str, Any]] = []
    cp_async_commit_ops: list[dict[str, Any]] = []
    cp_async_wait_group_ops: list[dict[str, Any]] = []
    cp_async_wait_all_ops: list[dict[str, Any]] = []
    cp_async_bulk_data_ops: list[dict[str, Any]] = []
    cp_async_bulk_ctrl_ops: list[dict[str, Any]] = []
    l2_bulk_prefetch_ops: list[dict[str, Any]] = []
    mbarrier_init_ops: list[dict[str, Any]] = []
    mbarrier_expect_tx_ops: list[dict[str, Any]] = []
    mbarrier_arrive_plain_ops: list[dict[str, Any]] = []
    mbarrier_wait_parity_ops: list[dict[str, Any]] = []
    mbarrier_other_ops: list[dict[str, Any]] = []
    ordering_fences: list[tuple[int, str, str]] = []
    proxy_fences: list[dict[str, Any]] = []
    mbarrier_init_fences: list[dict[str, Any]] = []
    atom_global_ops: list[dict[str, Any]] = []
    atom_global_add_ops: list[dict[str, Any]] = []
    guarded_bra_uni_ops: list[dict[str, Any]] = []
    unguarded_bra_uni_ops: list[dict[str, Any]] = []
    st_shared_ops: list[dict[str, Any]] = []
    ld_shared_ops: list[dict[str, Any]] = []
    st_global_ops: list[dict[str, Any]] = []
    ld_global_ops: list[dict[str, Any]] = []

    for ins in insts:
        op = ins["op"]
        idx = ins["idx"]
        if _RE_PTX_BAR_WARP.match(op):
            bar_warp_ops.append(ins)
        elif _RE_PTX_BAR_SYNC.match(op):
            bar_sync_ops.append(ins)
        elif _RE_PTX_BAR_RED_OP.match(op):
            bar_red_ops.append(ins)
        elif op.startswith("cp.async.bulk.prefetch"):
            # Pure L2 cache prefetch hint (no shared-memory write, no mbarrier transaction)
            l2_bulk_prefetch_ops.append(ins)
        elif op.startswith("cp.async.bulk"):
            if any(c in op for c in (".commit_group", ".wait_group")):
                cp_async_bulk_ctrl_ops.append(ins)
            else:
                cp_async_bulk_data_ops.append(ins)
        elif op == "cp.async.commit_group":
            cp_async_commit_ops.append(ins)
        elif op == "cp.async.wait_group":
            cp_async_wait_group_ops.append(ins)
        elif op == "cp.async.wait_all":
            cp_async_wait_all_ops.append(ins)
        elif op.startswith("cp.async.") and not op.startswith("cp.async.mbarrier"):
            cp_async_copy_ops.append(ins)
        elif op.startswith("mbarrier."):
            if op.startswith("mbarrier.init"):
                mbarrier_init_ops.append(ins)
            elif "expect_tx" in op:
                mbarrier_expect_tx_ops.append(ins)
            elif op.startswith("mbarrier.arrive"):
                mbarrier_arrive_plain_ops.append(ins)
            elif "try_wait.parity" in op or "test_wait.parity" in op:
                mbarrier_wait_parity_ops.append(ins)
            else:
                mbarrier_other_ops.append(ins)
        elif op.startswith(("membar.", "fence.")):
            scope = _fence_scope_from_op(op)
            if scope is not None:
                ordering_fences.append((idx, scope, op))
            elif op.startswith("fence.proxy."):
                proxy_fences.append(ins)
            elif op.startswith("fence.mbarrier_init."):
                mbarrier_init_fences.append(ins)
        elif _RE_PTX_ATOM_GLOBAL.match(op):
            atom_global_ops.append(ins)
            if ".add." in f"{op}." or ".inc." in f"{op}.":
                atom_global_add_ops.append(ins)
        elif op == "bra.uni":
            if ins["guard"]:
                guarded_bra_uni_ops.append(ins)
            else:
                unguarded_bra_uni_ops.append(ins)

        if _RE_PTX_ST_SHARED.match(op):
            st_shared_ops.append(ins)
        elif _RE_PTX_LD_SHARED.match(op):
            ld_shared_ops.append(ins)
        elif _RE_PTX_ST_GLOBAL.match(op):
            st_global_ops.append(ins)
        elif _RE_PTX_LD_GLOBAL.match(op):
            ld_global_ops.append(ins)

    cta_bar_ops = sorted(bar_sync_ops + bar_red_ops, key=lambda x: x["idx"])
    all_mbarrier_ops = (
        mbarrier_init_ops
        + mbarrier_expect_tx_ops
        + mbarrier_arrive_plain_ops
        + mbarrier_wait_parity_ops
        + mbarrier_other_ops
    )
    cp_async_bulk_total = len(cp_async_bulk_data_ops) + len(cp_async_bulk_ctrl_ops)

    # Normalized primitive list & counts
    detected_primitives: list[str] = []
    primitive_counts: dict[str, int] = {}

    def _add_prim(name: str, count: int) -> None:
        if count > 0:
            if name not in detected_primitives:
                detected_primitives.append(name)
            primitive_counts[name] = primitive_counts.get(name, 0) + count

    _add_prim("bar.sync", len(bar_sync_ops))
    _add_prim("bar.red", len(bar_red_ops))
    _add_prim("bar.warp.sync", len(bar_warp_ops))
    _add_prim("cp.async", len(cp_async_copy_ops) + len(cp_async_commit_ops))
    _add_prim("cp.async.wait_group", len(cp_async_wait_group_ops))
    _add_prim("cp.async.wait_all", len(cp_async_wait_all_ops))
    _add_prim("cp.async.bulk", cp_async_bulk_total)
    _add_prim("mbarrier.init", len(mbarrier_init_ops))
    _add_prim("mbarrier.arrive.expect_tx", len(mbarrier_expect_tx_ops))
    _add_prim("mbarrier.arrive", len(mbarrier_arrive_plain_ops))
    _add_prim("mbarrier.try_wait.parity", len(mbarrier_wait_parity_ops))
    _add_prim("mbarrier.other", len(mbarrier_other_ops))
    for _, scope, op_name in ordering_fences:
        tag = f"membar.{scope}" if op_name.startswith("membar.") else f"fence.{scope}"
        _add_prim(tag, 1)
    _add_prim("fence.proxy.async", len(proxy_fences))
    _add_prim("fence.mbarrier_init", len(mbarrier_init_fences))
    _add_prim("atom.global", len(atom_global_ops))
    _add_prim("bra.uni", len(guarded_bra_uni_ops))

    # Unguarded shared-memory store+load without any barrier still flags cta-barsync!
    has_shared_rw = bool(st_shared_ops and ld_shared_ops)
    has_any_barrier = bool(cta_bar_ops or bar_warp_ops or all_mbarrier_ops)
    if has_shared_rw and not has_any_barrier:
        _add_prim("shared_mem_rw_no_barrier", min(len(st_shared_ops), len(ld_shared_ops)))

    # Informational counts (do not alone trigger applicability on pure ALU kernels)
    if unguarded_bra_uni_ops:
        primitive_counts["unguarded_bra_uni"] = len(unguarded_bra_uni_ops)
    if l2_bulk_prefetch_ops:
        primitive_counts["cp.async.bulk.prefetch"] = len(l2_bulk_prefetch_ops)

    matched_templates: list[str] = []
    extracted_params: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 1. tma-mbarrier-ring
    # ------------------------------------------------------------------
    if cp_async_bulk_total > 0 or all_mbarrier_ops:
        notes: list[str] = []
        confidence = "exact"

        # Post-init CTA barrier check
        first_use_candidates = [
            ins["idx"]
            for ins in (cp_async_bulk_data_ops + mbarrier_expect_tx_ops + mbarrier_arrive_plain_ops + mbarrier_wait_parity_ops)
        ]
        if mbarrier_init_ops:
            last_init = max(ins["idx"] for ins in mbarrier_init_ops)
            first_use = min(first_use_candidates) if first_use_candidates else 10**9
            has_post_init_bar = any(last_init < b["idx"] < first_use for b in cta_bar_ops)
            init_barrier = has_post_init_bar
            if not has_post_init_bar:
                notes.append("mbarrier.init found without a subsequent CTA bar.sync before TMA/mbarrier use.")
        else:
            init_barrier = bool(cta_bar_ops)
            if not mbarrier_init_ops:
                confidence = "inferred"
                notes.append("No mbarrier.init in sliced entry (may be initialized in helper or prior stage).")

        # expect_tx and bulk byte size extraction
        has_expect_tx = bool(mbarrier_expect_tx_ops)
        expect_tx_operands: list[str] = []
        expect_tx_lits: list[int] = []
        for ins in mbarrier_expect_tx_ops:
            ops = _split_operands_top_level(ins["operands"])
            if ops:
                tx_tok = ops[-1]
                expect_tx_operands.append(tx_tok)
                lit = _parse_int_literal(tx_tok)
                if lit is not None:
                    expect_tx_lits.append(lit)

        bulk_size_operands: list[str] = []
        bulk_size_lits: list[int] = []
        is_tensor_tma = any(".tensor." in ins["op"] for ins in cp_async_bulk_data_ops)
        for ins in cp_async_bulk_data_ops:
            if ".tensor." in ins["op"]:
                continue
            ops = _split_operands_top_level(ins["operands"])
            if len(ops) >= 3:
                sz_tok = ops[2]
                bulk_size_operands.append(sz_tok)
                lit = _parse_int_literal(sz_tok)
                if lit is not None:
                    bulk_size_lits.append(lit)

        if not has_expect_tx:
            copy_bytes = 16
            expect_tx_bytes = 0
            notes.append("No mbarrier.arrive.expect_tx detected alongside TMA/mbarrier ops -> expect_tx_bytes=0.")
        elif expect_tx_lits and bulk_size_lits:
            raw_cb = bulk_size_lits[0]
            raw_tx = expect_tx_lits[0]
            if raw_cb in (16, 32, 48, 64) and 0 <= raw_tx <= 256:
                copy_bytes = raw_cb
                expect_tx_bytes = raw_tx
            else:
                confidence = "inferred"
                copy_bytes = 16
                if raw_tx == raw_cb:
                    expect_tx_bytes = 16
                elif raw_tx == 0:
                    expect_tx_bytes = 0
                elif raw_tx > raw_cb:
                    expect_tx_bytes = 32
                else:
                    expect_tx_bytes = 8
                notes.append(
                    f"Projected literal TMA copy_bytes={raw_cb} / expect_tx={raw_tx} onto 16B bounded litmus model "
                    f"(copy_bytes={copy_bytes}, expect_tx_bytes={expect_tx_bytes})."
                )
        else:
            copy_bytes = 16
            expect_tx_bytes = 16
            confidence = "inferred"
            if is_tensor_tma:
                notes.append(
                    "Tensor-map TMA (cp.async.bulk.tensor.*) and register expect_tx operand(s) "
                    f"{expect_tx_operands[:4]} detected; exact runtime tx byte match is dynamic (modeled as 16B == 16B)."
                )
            else:
                notes.append(
                    f"Dynamic register expect_tx/copy size ({expect_tx_operands[:4]}); modeled as matched 16B transaction."
                )

        # Parity extraction from mbarrier.try_wait.parity / test_wait.parity
        parity_operands: list[str] = []
        parity_lits: list[int] = []
        for ins in mbarrier_wait_parity_ops:
            ops = _split_operands_top_level(ins["operands"])
            if len(ops) >= 3:
                p_tok = ops[2]
                parity_operands.append(p_tok)
                lit = _parse_int_literal(p_tok)
                if lit is not None:
                    parity_lits.append(lit)

        if parity_lits:
            consumer_parity = 1 if (parity_lits[0] & 1) else 0
            if consumer_parity == 1:
                notes.append(f"Literal initial parity {parity_lits[0]} extracted from mbarrier.try_wait.parity.")
        else:
            consumer_parity = 0
            confidence = "inferred"
            if parity_operands:
                notes.append(
                    f"mbarrier.try_wait.parity uses register parity operand(s) {parity_operands[:4]}; "
                    "initial phase polarity is dynamic (modeled as parity=0)."
                )
            else:
                notes.append("No mbarrier.try_wait.parity instruction found; modeled default consumer_parity=0.")

        # Acquire / release memory ordering modifiers
        all_arrive_ops = mbarrier_expect_tx_ops + mbarrier_arrive_plain_ops
        arrive_order = "relaxed" if any(".relaxed" in ins["op"] for ins in all_arrive_ops) else "release"
        wait_order = "relaxed" if any(".relaxed" in ins["op"] for ins in mbarrier_wait_parity_ops) else "acquire"
        if arrive_order == "relaxed":
            notes.append("Explicit .relaxed modifier detected on mbarrier.arrive.")
        if wait_order == "relaxed":
            notes.append("Explicit .relaxed modifier detected on mbarrier.try_wait.parity.")

        matched_templates.append("tma-mbarrier-ring")
        extracted_params["tma-mbarrier-ring"] = {
            "params": {
                "init_barrier": init_barrier,
                "copy_bytes": copy_bytes,
                "expect_tx_bytes": expect_tx_bytes,
                "consumer_parity": consumer_parity,
                "arrive_order": arrive_order,
                "wait_order": wait_order,
            },
            "confidence": confidence,
            "extraction_notes": notes,
            "observed": {
                "cp_async_bulk_count": cp_async_bulk_total,
                "is_tensor_tma": is_tensor_tma,
                "mbarrier_init_count": len(mbarrier_init_ops),
                "mbarrier_arrive_expect_tx_count": len(mbarrier_expect_tx_ops),
                "mbarrier_arrive_count": len(mbarrier_arrive_plain_ops),
                "mbarrier_try_wait_parity_count": len(mbarrier_wait_parity_ops),
                "has_expect_tx": has_expect_tx,
                "expect_tx_operands": expect_tx_operands[:8],
                "parity_operands": parity_operands[:8],
                "has_fence_mbarrier_init": bool(mbarrier_init_fences),
                "has_fence_proxy_async": bool(proxy_fences),
                "cta_barrier_count": len(cta_bar_ops),
            },
        }

    # ------------------------------------------------------------------
    # 2. cpasync-ring
    # ------------------------------------------------------------------
    if cp_async_copy_ops or cp_async_commit_ops or cp_async_wait_group_ops:
        notes = []
        wait_pairs: list[tuple[int, int]] = []
        for ins in cp_async_wait_group_ops:
            ops = _split_operands_top_level(ins["operands"])
            lit = _parse_int_literal(ops[0]) if ops else None
            if lit is not None:
                wait_pairs.append((ins["idx"], lit))
        for ins in cp_async_wait_all_ops:
            wait_pairs.append((ins["idx"], 0))

        # Select steady-state pipeline wait_group: highest N (avoids picking epilogue wait_group 0
        # when main loop uses wait_group N > 0).
        if wait_pairs:
            steady_idx, raw_wg = max(wait_pairs, key=lambda pair: (pair[1], -pair[0]))
            commits_before = sum(1 for c in cp_async_commit_ops if c["idx"] < steady_idx)
        else:
            steady_idx = 10**9
            raw_wg = None
            commits_before = len(cp_async_commit_ops)

        total_commits = len(cp_async_commit_ops)
        observed_stages_est = commits_before if commits_before > 0 else total_commits

        if total_commits == 0:
            commit_stage0 = False
            model_stages = 2
            model_wg = 1 if raw_wg is None else max(0, min(3, raw_wg))
            confidence = "exact"
            notes.append("cp.async copies detected with zero cp.async.commit_group instructions -> commit_stage0=false.")
        elif raw_wg is None:
            commit_stage0 = True
            model_stages = 3 if observed_stages_est >= 3 else 2
            model_wg = model_stages
            confidence = "inferred"
            notes.append(
                f"No cp.async.wait_group / wait_all found for {total_commits} commit_group(s) -> modeling unwaited wait_group={model_wg}."
            )
        else:
            commit_stage0 = True
            if observed_stages_est == 1:
                model_stages = 2
                if raw_wg == 0:
                    model_wg = 0
                    confidence = "inferred"
                    notes.append(
                        "Single cp.async.commit_group drained by wait_group 0; projected onto 2-stage model with wait_group=0."
                    )
                else:
                    model_wg = 2
                    confidence = "inferred"
                    notes.append(
                        f"Only 1 cp.async.commit_group precedes wait_group {raw_wg} (>= 1 leaves stage 0 unwaited); "
                        "modeled as stages=2, wait_group=2."
                    )
            elif observed_stages_est in (2, 3):
                model_stages = observed_stages_est
                model_wg = max(0, min(model_stages + 1, raw_wg))
                confidence = "inferred"
                notes.append(
                    f"Exact cp.async.wait_group {raw_wg} extracted; stage count stages={model_stages} inferred from "
                    f"{commits_before} commit_group instruction(s) preceding steady-state wait_group."
                )
                if raw_wg != model_wg:
                    notes.append(f"Clamped raw wait_group={raw_wg} to bounded template max {model_wg} (preserves race).")
            else:
                # 4+ stages: project preserving exact pipeline margin (stages - wait_group) onto 3-stage bounded model
                margin = observed_stages_est - raw_wg
                model_stages = 3
                model_wg = max(0, min(4, 3 - margin))
                confidence = "inferred"
                notes.append(
                    f"Inferred {observed_stages_est} commit stages with exact wait_group={raw_wg} (margin={margin}); "
                    f"projected onto 3-stage bounded model as stages=3, wait_group={model_wg}."
                )

        # Check warp/CTA sync between wait_group and shared load
        sync_barriers = bar_warp_ops + cta_bar_ops
        if wait_pairs and ld_shared_ops:
            first_load = min((ins["idx"] for ins in ld_shared_ops if ins["idx"] > steady_idx), default=-1)
            warp_sync = any(steady_idx < b["idx"] < first_load for b in sync_barriers)
            if not warp_sync:
                notes.append("No bar.warp.sync or bar.sync found between cp.async.wait_group and ld.shared.")
        else:
            warp_sync = bool(sync_barriers)
            if not warp_sync:
                notes.append("No bar.warp.sync or bar.sync detected in cp.async kernel.")

        matched_templates.append("cpasync-ring")
        extracted_params["cpasync-ring"] = {
            "params": {
                "stages": model_stages,
                "wait_group": model_wg,
                "warp_sync": warp_sync,
                "commit_stage0": commit_stage0,
            },
            "confidence": confidence,
            "extraction_notes": notes,
            "observed": {
                "cp_async_copy_count": len(cp_async_copy_ops),
                "commit_group_count": total_commits,
                "commits_before_steady_wait": commits_before,
                "observed_wait_groups": [wg for _, wg in wait_pairs],
                "observed_wait_group": raw_wg,
                "observed_stages_est": observed_stages_est,
                "bar_warp_sync_count": len(bar_warp_ops),
                "cta_barrier_count": len(cta_bar_ops),
            },
        }

    # ------------------------------------------------------------------
    # 3. splitkv-cross-cta
    # ------------------------------------------------------------------
    is_splitkv_pattern = bool(
        atom_global_ops
        and (
            ordering_fences
            or (atom_global_add_ops and st_global_ops and ld_global_ops)
        )
    )
    if is_splitkv_pattern:
        notes = []
        primary_atom = atom_global_add_ops[0] if atom_global_add_ops else atom_global_ops[0]
        atom_idx = primary_atom["idx"]
        m_addr = _RE_BRACKET_ADDR.search(primary_atom["operands"])
        atom_addr = m_addr.group(1).strip() if m_addr else None
        atom_scope, atom_sem = _atomic_scope_and_sem(primary_atom["op"])

        pre_fences = [(idx, sc, op_n) for idx, sc, op_n in ordering_fences if idx < atom_idx]
        post_fences = [(idx, sc, op_n) for idx, sc, op_n in ordering_fences if idx > atom_idx]

        if pre_fences:
            _, prod_scope, prod_op = pre_fences[-1]
        elif atom_scope and atom_sem in ("release", "acq_rel"):
            prod_scope = atom_scope
            prod_op = primary_atom["op"]
        else:
            prod_scope = "none"
            prod_op = None
            notes.append("No membar/fence or release atomic scope found before atom.global publish.")

        consumer_fence_idx: int | None = None
        if post_fences:
            consumer_fence_idx, cons_scope, cons_op = post_fences[0]
        elif atom_scope and atom_sem in ("acquire", "acq_rel"):
            cons_scope = atom_scope
            cons_op = primary_atom["op"]
        else:
            cons_scope = "none"
            cons_op = None
            notes.append("No membar/fence or acquire atomic scope found after atom.global arrival.")

        # Detect counter reset `st.global [atom_addr], 0;` relative to atom_idx and consumer_fence_idx
        reset_order = "none"
        reset_idx: int | None = None
        if atom_addr:
            for st_ins in st_global_ops:
                m_sa = _RE_BRACKET_ADDR.search(st_ins["operands"])
                if not m_sa or m_sa.group(1).strip() != atom_addr:
                    continue
                ops = _split_operands_top_level(st_ins["operands"])
                val_tok = ops[1].strip() if len(ops) >= 2 else ""
                val_lit = _parse_int_literal(val_tok)
                if val_lit == 0:
                    reset_idx = st_ins["idx"]
                    if reset_idx < atom_idx:
                        reset_order = "racy_early"
                        notes.append(
                            f"Counter reset st.global [{atom_addr}], 0 precedes atom.global (racy_early)."
                        )
                    elif consumer_fence_idx is not None and reset_idx < consumer_fence_idx:
                        reset_order = "before_fence"
                        notes.append(
                            f"Counter reset st.global [{atom_addr}], 0 occurs after atom.global and before consumer {cons_op}."
                        )
                    else:
                        reset_order = "after_fence"
                        notes.append(
                            f"Counter reset st.global [{atom_addr}], 0 occurs after consumer fence."
                        )
                    break

        confidence = "exact" if (pre_fences or post_fences or atom_scope) else "inferred"
        if prod_op:
            notes.append(f"Producer fence extracted from `{prod_op}` -> fence_scope={prod_scope}.")
        if cons_op:
            notes.append(f"Consumer fence extracted from `{cons_op}` -> consumer_fence_scope={cons_scope}.")

        matched_templates.append("splitkv-cross-cta")
        extracted_params["splitkv-cross-cta"] = {
            "params": {
                "fence_scope": prod_scope,
                "consumer_fence_scope": cons_scope,
                "reset_order": reset_order,
            },
            "confidence": confidence,
            "extraction_notes": notes,
            "observed": {
                "atom_global_count": len(atom_global_ops),
                "primary_atom_op": primary_atom["op"],
                "counter_addr": atom_addr,
                "producer_fence_op": prod_op,
                "consumer_fence_op": cons_op,
                "reset_store_idx": reset_idx,
                "ordering_fences": [{"idx": i, "scope": s, "op": o} for i, s, o in ordering_fences],
            },
        }
    elif atom_global_ops:
        # ------------------------------------------------------------------
        # 3b. atomic-global-reduce (e.g. Q8 amax `atom.global.max.u32`)
        # ------------------------------------------------------------------
        notes = []
        primary_atom = atom_global_ops[0]
        op_str = primary_atom["op"]
        if ".max." in f"{op_str}.":
            atom_op_kind = "max"
        elif ".min." in f"{op_str}.":
            atom_op_kind = "min"
        else:
            atom_op_kind = "add"
        atom_scope, atom_sem = _atomic_scope_and_sem(op_str)
        pub_fence = ordering_fences[-1][1] if ordering_fences else (atom_scope if atom_sem in ("release", "acq_rel") else "none")
        notes.append(
            f"Detected {len(atom_global_ops)} global atomic op(s) (primary `{op_str}`) -> "
            f"atomic-global-reduce (atomic_op={atom_op_kind}, use_atomic=True)."
        )
        matched_templates.append("atomic-global-reduce")
        extracted_params["atomic-global-reduce"] = {
            "params": {
                "atomic_op": atom_op_kind,
                "use_atomic": True,
                "publish_payload": False,
                "publish_fence": pub_fence,
            },
            "confidence": "exact",
            "extraction_notes": notes,
            "observed": {
                "atom_global_count": len(atom_global_ops),
                "primary_atom_op": op_str,
                "atom_scope": atom_scope,
                "atom_sem": atom_sem,
            },
        }

    # ------------------------------------------------------------------
    # 4. cta-barsync
    # ------------------------------------------------------------------
    # Match when kernel has shared-memory stores AND loads with CTA barriers (`bar.sync`/`bar.red`),
    # OR when it has ZERO barriers of any kind (unguarded shared-memory hazard!).
    # Avoid spurious cross-warp `cta-barsync` (barrier=False) failures on warp-private SMEM kernels
    # synchronized solely by `__syncwarp()` (`bar.warp.sync`) or `mbarrier` (checked by `tma-mbarrier-ring`).
    warp_private_smem_sync = bool(has_shared_rw and not cta_bar_ops and bar_warp_ops)
    if has_shared_rw and (bool(cta_bar_ops) or (not bar_warp_ops and not all_mbarrier_ops)):
        notes = []
        has_cta_bar = bool(cta_bar_ops)
        min_st = min(ins["idx"] for ins in st_shared_ops)
        max_ld = max(ins["idx"] for ins in ld_shared_ops)
        barrier_id = 0
        if has_cta_bar:
            between_bars = [b for b in cta_bar_ops if min_st < b["idx"] < max_ld]
            first_bar = (between_bars or cta_bar_ops)[0]
            ops = _split_operands_top_level(first_bar["operands"])
            if _RE_PTX_BAR_RED_OP.match(first_bar["op"]):
                # bar.red.<op>.<ty> dst, bar_id[, count], pred
                bid_tok = ops[1] if len(ops) >= 2 else "0"
            else:
                bid_tok = ops[0] if ops else "0"
            bid_lit = _parse_int_literal(bid_tok)
            if bid_lit is not None and 0 <= bid_lit <= 15:
                barrier_id = bid_lit

            if between_bars:
                placement = "between"
                confidence = "exact"
            elif all(b["idx"] < min_st for b in cta_bar_ops):
                placement = "before"
                confidence = "inferred"
                notes.append("All CTA barriers appear before the first st.shared instruction.")
            elif all(b["idx"] > max_ld for b in cta_bar_ops):
                placement = "after"
                confidence = "inferred"
                notes.append("All CTA barriers appear after the last ld.shared instruction.")
            else:
                placement = "none"
                confidence = "inferred"
                notes.append("No CTA barrier between the first shared store and last load.")
            if bar_red_ops and not bar_sync_ops:
                notes.append("CTA barrier provided by bar.red / barrier.red (modeled as CTA bar.sync).")
        else:
            placement = "none"
            confidence = "exact"
            notes.append(
                f"Found {len(st_shared_ops)} st.shared and {len(ld_shared_ops)} ld.shared with zero bar.sync/bar.red instructions."
            )

        if reqntid is not None:
            notes.append(f"Observed .reqntid/.maxntid={reqntid} threads (litmus uses 2-warp block=64).")

        matched_templates.append("cta-barsync")
        extracted_params["cta-barsync"] = {
            "params": {
                "barrier": has_cta_bar,
                "placement": placement,
                "barrier_id": barrier_id,
                "threads": 64,
            },
            "confidence": confidence,
            "extraction_notes": notes,
            "observed": {
                "st_shared_count": len(st_shared_ops),
                "ld_shared_count": len(ld_shared_ops),
                "bar_sync_count": len(bar_sync_ops),
                "bar_red_count": len(bar_red_ops),
                "barrier_id": barrier_id,
                "reqntid": reqntid,
            },
        }

    applicable = bool(detected_primitives)
    return {
        "applicable": applicable,
        "detected_primitives": detected_primitives,
        "primitive_counts": primitive_counts,
        "matched_templates": matched_templates,
        "extracted_params": extracted_params,
        "warp_private_smem_sync": warp_private_smem_sync,
        "extraction_scope": EXTRACTION_SCOPE,
    }


def _inspect_source_sync_fallback(source_text: str) -> dict[str, Any]:
    """Fallback synchronization inspection from `.cu` source when PTX is unavailable."""
    detected: list[str] = []
    counts: dict[str, int] = {}
    for name, rx in _SOURCE_SYNC_PATTERNS:
        n = len(rx.findall(source_text))
        if n > 0:
            detected.append(name)
            counts[name] = n

    templates: list[str] = []
    if "cp.async.bulk" in detected or "mbarrier" in detected:
        templates.append("tma-mbarrier-ring")
    if "cp.async" in detected or "cp.async.wait_group" in detected:
        templates.append("cpasync-ring")
    if "atom.global" in detected and any(p.startswith("membar.") for p in detected):
        templates.append("splitkv-cross-cta")
    elif "atom.global" in detected:
        templates.append("atomic-global-reduce")
    if ("bar.sync" in detected or "bar.red" in detected) and "__shared__" in source_text:
        templates.append("cta-barsync")

    return {
        "applicable": bool(detected),
        "detected_primitives": detected,
        "primitive_counts": counts,
        "matched_templates": templates,
    }


def _inspect_sass_sync_fallback(sass_inst: Mapping[str, Any]) -> dict[str, Any]:
    """Fallback synchronization inspection from SASS instruction stats when PTX is unavailable."""
    detected: list[str] = []
    counts: dict[str, int] = {}
    mapping = [
        ("bar.sync", int(sass_inst.get("bar_sync_count") or 0)),
        ("bar.warp.sync", int(sass_inst.get("warpsync_count") or 0)),
        ("membar", int(sass_inst.get("membar_count") or 0)),
        ("cp.async", int(sass_inst.get("async_copy_count") or 0)),
        ("cp.async.bulk", int(sass_inst.get("tma_count") or 0) + int(sass_inst.get("tma_control_count") or 0)),
        ("atom.global", int(sass_inst.get("atomic_count") or 0)),
    ]
    for name, cnt in mapping:
        if cnt > 0:
            detected.append(name)
            counts[name] = cnt

    st_s = int((sass_inst.get("shared_stores") or {}).get("total", 0))
    ld_s = int((sass_inst.get("shared_loads") or {}).get("total", 0))
    if st_s > 0 and ld_s > 0 and "bar.sync" not in detected and "bar.warp.sync" not in detected:
        detected.append("shared_mem_rw_no_barrier")
        counts["shared_mem_rw_no_barrier"] = min(st_s, ld_s)

    templates: list[str] = []
    if "cp.async.bulk" in detected:
        templates.append("tma-mbarrier-ring")
    if "cp.async" in detected:
        templates.append("cpasync-ring")
    if "atom.global" in detected and "membar" in detected:
        templates.append("splitkv-cross-cta")
    elif "atom.global" in detected:
        templates.append("atomic-global-reduce")
    if st_s > 0 and ld_s > 0:
        templates.append("cta-barsync")

    return {
        "applicable": bool(detected),
        "detected_primitives": detected,
        "primitive_counts": counts,
        "matched_templates": templates,
    }


def assess_verify_sync_gate(
    sliced_ptx: str | None,
    *,
    kernel_name: str,
    arch: str,
    input_path: str,
    input_kind: str,
    ptx_file: str | None = None,
    source_text: str | None = None,
    sass_inst: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the structured `verify_sync_gate` block emitted in `cuda-xray analyze`."""
    if sliced_ptx and sliced_ptx.strip():
        inspection_source = "ptx"
        info = extract_litmus_params_from_ptx(sliced_ptx)
    elif source_text and source_text.strip():
        inspection_source = "source"
        info = _inspect_source_sync_fallback(source_text)
    elif sass_inst and sass_inst.get("source") not in (None, "none"):
        inspection_source = "sass"
        info = _inspect_sass_sync_fallback(sass_inst)
    else:
        return {
            "applicable": False,
            "reason": "PTX/source/SASS instruction stream unavailable; cannot inspect synchronization primitives",
            "inspection_source": "none",
            "detected_primitives": [],
            "primitive_counts": {},
            "recommended_templates": [],
            "recommended_commands": [],
        }

    applicable = bool(info["applicable"])
    detected = list(info["detected_primitives"])
    counts = dict(info["primitive_counts"])
    templates = list(info["matched_templates"])

    if not applicable:
        return {
            "applicable": False,
            "reason": "pure ALU/register kernel with no CTA barriers, async copies, or cross-CTA fences",
            "inspection_source": inspection_source,
            "detected_primitives": [],
            "primitive_counts": counts,
            "recommended_templates": [],
            "recommended_commands": [],
        }

    strict_flag = " --strict-bra-uni" if "bra.uni" in detected else ""
    cmds: list[str] = []
    if input_kind == "ptx" or ptx_file:
        ptx_target = ptx_file if ptx_file else input_path
        cmds.append(
            f'CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx {ptx_target} '
            f"--entry {kernel_name}{strict_flag}"
        )
    elif input_kind == "cu":
        cmds.append(
            f'CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --cu {input_path} '
            f"--arch {arch} --entry {kernel_name} --extract-templates{strict_flag}"
        )
        cmds.append(
            f'CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx <compiled.ptx> '
            f"--entry {kernel_name}{strict_flag}"
        )
    else:
        cmds.append(
            f'CUDA_VISIBLE_DEVICES="" cuda-xray verify-sync --from-ptx <kernel.ptx> '
            f"--entry {kernel_name}{strict_flag}"
        )

    prim_summary = ", ".join(detected[:6])
    tpl_summary = f" (templates: {', '.join(templates)})" if templates else ""
    return {
        "applicable": True,
        "reason": f"Detected synchronization primitives ({prim_summary}){tpl_summary}; run CPU-only verify-sync pre-gate.",
        "inspection_source": inspection_source,
        "detected_primitives": detected,
        "primitive_counts": counts,
        "recommended_templates": templates,
        "recommended_commands": cmds,
    }


def verify_sync_from_ptx(
    *,
    ptx_path: str | Path | None = None,
    cu_path: str | Path | None = None,
    arch: str | None = None,
    entry: str | None = None,
    allow_blackwell_shims: bool = False,
    strict_bra_uni: bool = False,
    allow_param_overrides: bool = False,
    param_overrides: Mapping[str, Any] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_s: int = DEFAULT_CHECK_S,
    audit: bool = False,
    evtchk_bin: str | Path | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    run_fn: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Combined Mode A decode audit + deterministic PTX-to-template parameter extraction + Mode B checks.

    100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Refuses hand-typed parameter overrides unless
    `allow_param_overrides=True` is explicitly requested.
    """
    t_total = time.perf_counter()

    if bool(ptx_path) == bool(cu_path):
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "from_ptx",
            "code": "INVALID_INPUT",
            "error": "Provide exactly one of --from-ptx <file.ptx> or --cu <file.cu> --extract-templates.",
            "verification_scope": "sync_and_decode_only",
            "extraction_scope": EXTRACTION_SCOPE,
            "numerical_equivalence_verified": False,
            "runtime_verified": False,
            "exit_code": 1,
        }

    if param_overrides and not allow_param_overrides:
        return {
            "schema": VERIFY_SYNC_SCHEMA,
            "ok": False,
            "mode": "from_ptx",
            "code": "PARAM_OVERRIDE_REFUSED",
            "error": (
                "Hand-typed --param/--params-json overrides are refused with --from-ptx / --extract-templates "
                "to prevent drift from PTX. Pass --allow-param-overrides only if explicitly requested."
            ),
            "verification_scope": "sync_and_decode_only",
            "extraction_scope": EXTRACTION_SCOPE,
            "numerical_equivalence_verified": False,
            "runtime_verified": False,
            "exit_code": 1,
        }

    if not _valid_timeout(timeout_s) or not _valid_timeout(check_s):
        return _verification_error("from_ptx", "Timeout must be finite and positive.",
                                   code="INVALID_INPUT", exit_code=1)
    resolved_bin, bin_source = discover_evtchk(explicit=evtchk_bin, env=env)
    if not resolved_bin:
        nf = _not_found_response("from_ptx", evtchk_bin)
        nf["extraction_scope"] = EXTRACTION_SCOPE
        return nf

    compile_meta: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="cuda_xray_from_ptx_") as tmpdir:
        tmp_root = Path(tmpdir)
        if cu_path is not None:
            src_cu = Path(cu_path)
            if not src_cu.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "from_ptx",
                    "code": "FILE_NOT_FOUND",
                    "error": f"CUDA source file not found: {src_cu}",
                    "verification_scope": "sync_and_decode_only",
                    "extraction_scope": EXTRACTION_SCOPE,
                    "numerical_equivalence_verified": False,
                    "runtime_verified": False,
                    "exit_code": 1,
                }
            target_arch = arch or "sm_120a"
            compiled_ptx = tmp_root / f"{src_cu.stem}.{target_arch}.ptx"
            comp = _compile_cu_to_ptx(
                src_cu,
                target_arch,
                compiled_ptx,
                include_dirs=include_dirs,
                defines=defines,
                nvcc_flags=nvcc_flags,
                cache_dir=cache_dir,
                timeout_s=max(timeout_s, 60.0),
                env=env,
            )
            if not comp["ok"]:
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "from_ptx",
                    "code": comp["code"],
                    "error": comp["error"],
                    "input": str(src_cu),
                    "arch": target_arch,
                    "evtchk_bin": resolved_bin,
                    "verification_scope": "sync_and_decode_only",
                    "extraction_scope": EXTRACTION_SCOPE,
                    "numerical_equivalence_verified": False,
                    "runtime_verified": False,
                    "exit_code": int(comp["exit_code"]),
                }
            compile_meta = comp
            raw_ptx_text = compiled_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_cu)
        else:
            src_ptx = Path(ptx_path)  # type: ignore[arg-type]
            if not src_ptx.is_file():
                return {
                    "schema": VERIFY_SYNC_SCHEMA,
                    "ok": False,
                    "mode": "from_ptx",
                    "code": "FILE_NOT_FOUND",
                    "error": f"PTX file not found: {src_ptx}",
                    "verification_scope": "sync_and_decode_only",
                    "extraction_scope": EXTRACTION_SCOPE,
                    "numerical_equivalence_verified": False,
                    "runtime_verified": False,
                    "exit_code": 1,
                }
            raw_ptx_text = src_ptx.read_text(encoding="utf-8", errors="replace")
            input_label = str(src_ptx)

        sliced = slice_ptx_entry(raw_ptx_text, entry=entry, cache_dir=cache_dir)
        if not sliced["ok"]:
            return {
                "schema": VERIFY_SYNC_SCHEMA,
                "ok": False,
                "mode": "from_ptx",
                "code": sliced["code"],
                "error": sliced["error"],
                "input": input_label,
                "requested_entry": entry,
                "available_entries": sliced.get("available_entries") or sliced.get("matches") or [],
                "evtchk_bin": resolved_bin,
                "verification_scope": "sync_and_decode_only",
                "extraction_scope": EXTRACTION_SCOPE,
                "numerical_equivalence_verified": False,
                "runtime_verified": False,
                "exit_code": 1,
            }

        resolved_entry = sliced["entry"]
        extraction = extract_litmus_params_from_ptx(sliced["ptx"])

        # Write pre-sliced single-entry PTX so Mode A does not re-parse a giant multi-entry module
        safe_ep = re.sub(r"[^A-Za-z0-9_.-]+", "_", resolved_entry)[:80] or "kernel"
        presliced_ptx_path = tmp_root / f"sliced_{safe_ep}.ptx"
        presliced_ptx_path.write_text(sliced["ptx"], encoding="utf-8")

        # Mode A: PTX decode audit on the compiled/input PTX (exact sliced entry)
        mode_a_res = verify_ptx_sync(
            ptx_path=presliced_ptx_path,
            cache_dir=cache_dir,
            entry=resolved_entry,
            allow_blackwell_shims=allow_blackwell_shims,
            strict_bra_uni=strict_bra_uni,
            timeout_s=timeout_s,
            evtchk_bin=resolved_bin,
            env=env,
            run_fn=run_fn,
        )
        mode_a_res["input"] = input_label
        mode_a_res["total_entries_in_module"] = sliced["total_entries"]
        mode_a_res["sliced_single_entry"] = sliced["total_entries"] > 1
        if cu_path is not None and compile_meta is not None:
            mode_a_res["compile"] = compile_meta

        # Mode B: Run every matched litmus template with deterministically extracted params
        matched_templates = list(extraction["matched_templates"])
        extracted_params = extraction["extracted_params"]
        mode_b_results: dict[str, dict[str, Any]] = {}
        failed_templates: list[str] = []
        overridden_params: dict[str, dict[str, Any]] = {}

        for tpl_name in matched_templates:
            tpl_params = dict(extracted_params[tpl_name]["params"])
            if allow_param_overrides and param_overrides:
                allowed_keys = set(LITMUS_TEMPLATES[tpl_name]["parameters"].keys())
                applied = {k: v for k, v in param_overrides.items() if k in allowed_keys}
                if applied:
                    tpl_params.update(applied)
                    overridden_params[tpl_name] = applied
            lit_res = verify_litmus_sync(
                template=tpl_name,
                params=tpl_params,
                timeout_s=timeout_s,
                check_s=check_s,
                audit=audit,
                evtchk_bin=resolved_bin,
                env=env,
                run_fn=run_fn,
            )
            mode_b_results[tpl_name] = lit_res
            if not lit_res.get("ok"):
                failed_templates.append(tpl_name)

    mode_a_ok = bool(mode_a_res.get("ok"))
    mode_b_ran = bool(matched_templates)
    mode_b_all_clean: bool | None = (len(failed_templates) == 0) if mode_b_ran else None
    overall_ok = mode_a_ok and (len(failed_templates) == 0)

    if failed_templates:
        verification_status = "LITMUS_FAILURE"
    elif not mode_a_ok:
        verification_status = "BLOCKED_UNSUPPORTED_OP"
    elif mode_b_ran:
        verification_status = "AUDIT_AGREEMENT" if audit else "VERIFIED_LITMUS_CLEAN"
    else:
        verification_status = "DECODED_NO_LITMUS_MATCH"

    if overall_ok:
        code = "OK"
    elif failed_templates:
        first_fail = mode_b_results[failed_templates[0]]
        code = str(first_fail.get("code") or "SYNC_BUG_EXTRACTED")
    else:
        code = str(mode_a_res.get("code") or "PTX_REFUSED")

    mode_b_status = (
        "FAILURE"
        if failed_templates
        else (("AUDIT_AGREEMENT" if audit else "CLEAN") if mode_b_ran else "NO_TEMPLATE_MATCH")
    )
    mode_b_block: dict[str, Any] = {
        "ran": mode_b_ran,
        "status": mode_b_status,
        "all_clean": None if audit else mode_b_all_clean,
        "templates_run": matched_templates,
        "failed_templates": failed_templates,
        "results": mode_b_results,
    }
    if not matched_templates:
        mode_b_block["reason"] = (
            "No sync-litmus templates matched this kernel "
            "(pure ALU/register or sync pattern outside built-in templates); "
            "litmus verification was NOT performed."
        )

    elapsed_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    result: dict[str, Any] = {
        "schema": VERIFY_SYNC_SCHEMA,
        "ok": overall_ok,
        "mode": "from_ptx",
        "verification_status": verification_status,
        "code": code,
        "input": input_label,
        "entry": resolved_entry,
        "total_entries_in_module": sliced["total_entries"],
        "sliced_single_entry": sliced["total_entries"] > 1,
        "included_funcs": sliced["included_funcs"],
        "applicable": extraction["applicable"],
        "detected_primitives": extraction["detected_primitives"],
        "primitive_counts": extraction["primitive_counts"],
        "matched_templates": matched_templates,
        "extracted_params": extracted_params,
        "param_overrides_applied": bool(overridden_params),
        "mode_a": mode_a_res,
        "mode_b": mode_b_block,
        "elapsed_ms": elapsed_ms,
        "evtchk_bin": resolved_bin,
        "evtchk_source": bin_source,
        "verification_scope": "sync_and_decode_only",
        "extraction_scope": EXTRACTION_SCOPE,
        "numerical_equivalence_verified": False,
        "runtime_verified": False,
        "exit_code": 0 if overall_ok else 2,
    }
    if overridden_params:
        result["overridden_params"] = overridden_params
    if compile_meta is not None:
        result["compile"] = compile_meta
    return result
