"""Fast incremental single-TU rebuild & relink helper (`cuda-xray build-fast`).

Auto-detects build systems (`cmake`/`ninja`, `zig` (`build.zig`), `make` (`Makefile`),
and `meson` (`meson-info`/`meson.build`)), checks `ccache` availability, plans or executes
a single-TU object rebuild/pre-check plus incremental relink, and logs compile vs relink
seconds to JSONL so rebuild waste stays visible.

100% engine-agnostic and CPU-only (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib. Python 3.9+ compatible.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import normalize_arch

BUILD_FAST_SCHEMA = "cuda-xray-build-fast/1"

_RE_NINJA_BUILD = re.compile(r"^build\s+([^:]+):\s+(\S+)(.*)$")
_RE_ZIG_STEP = re.compile(r'\.step\(\s*"([^"]+)"')
_RE_ZIG_OPTION = re.compile(r'\.option\([^,]+,\s*"([^"]+)"')
_RE_ZIG_INC_PATH = re.compile(r'(?:addIncludePath\(\s*b\.path\(\s*"([^"]+)"\s*\)|"-I([^"]+)"|"-I"\s*,\s*"([^"]+)")')
_RE_ZIG_CUDA_ARCH = re.compile(r'\b(sm_\d+[af]?)\b')
_RE_MAKE_TARGET = re.compile(r"^([A-Za-z0-9_./-]+)\s*:(?!=)")


def _flatten_flag_tokens(flags: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in flags:
        s = str(item or "").strip()
        if not s:
            continue
        if any(ch.isspace() for ch in s):
            out.extend(shlex.split(s))
        else:
            out.append(s)
    return out


def _arch_from_sm_flag(val: str) -> str | None:
    s = str(val or "").strip().lower()
    if not s:
        return None
    if not s.startswith("sm_"):
        s = f"sm_{s}"
    try:
        return normalize_arch(s)
    except ValueError:
        return s if re.fullmatch(r"sm_\d+[af]?", s) else None


def _inspect_zig_build(zig_path: Path, tu_filter: str | None) -> dict[str, Any]:
    """Inspect a generic `build.zig` for declared steps, options, include paths, CUDA arch hints, and `.cu` sources."""
    if not zig_path.is_file():
        return {"present": False}
    text = zig_path.read_text(encoding="utf-8", errors="replace")
    steps = list(dict.fromkeys(_RE_ZIG_STEP.findall(text)))
    options = list(dict.fromkeys(_RE_ZIG_OPTION.findall(text)))
    root = zig_path.parent
    include_dirs: list[str] = []
    for m in _RE_ZIG_INC_PATH.finditer(text):
        rel = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if not rel:
            continue
        p = Path(rel)
        cand = p if p.is_absolute() else (root / p)
        if cand.is_dir():
            s_cand = str(cand)
            if s_cand not in include_dirs:
                include_dirs.append(s_cand)
    arch_matches = _RE_ZIG_CUDA_ARCH.findall(text)
    cuda_arch_hint = arch_matches[0] if arch_matches else None
    matched_cu: str | None = None
    if tu_filter:
        cand = Path(tu_filter)
        if cand.is_file():
            matched_cu = str(cand)
        elif (root / tu_filter).is_file():
            matched_cu = str(root / tu_filter)
        else:
            for p in root.rglob("*.cu"):
                if _tu_matches(str(p), tu_filter) > 0:
                    matched_cu = str(p)
                    break
    return {
        "present": True,
        "path": str(zig_path),
        "project_dir": str(root),
        "steps": steps[:20],
        "options": options[:20],
        "include_dirs": include_dirs[:20],
        "cuda_arch_hint": cuda_arch_hint,
        "matched_cu": matched_cu,
    }


def _inspect_makefile(build_dir: Path, tu_filter: str | None) -> dict[str, Any]:
    """Inspect `Makefile` or `GNUmakefile` in `build_dir` (or parent) for targets."""
    make_path: Path | None = None
    for base in (build_dir, build_dir.parent):
        for name in ("GNUmakefile", "Makefile", "makefile"):
            cand = base / name
            if cand.is_file():
                make_path = cand
                break
        if make_path is not None:
            break
    if make_path is None:
        return {"present": False}
    targets: list[str] = []
    for ln in make_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _RE_MAKE_TARGET.match(ln)
        if m:
            t = m.group(1).strip()
            if t and not t.startswith(".") and t not in targets:
                targets.append(t)
    matched_obj: str | None = None
    if tu_filter:
        stem = Path(tu_filter).stem
        for t in targets:
            if t.endswith(".o") and (Path(t).stem == stem or stem in t):
                matched_obj = t
                break
        if matched_obj is None and tu_filter.endswith((".cu", ".cpp", ".cc", ".c")):
            matched_obj = str(Path(tu_filter).with_suffix(".o"))
    return {
        "present": True,
        "path": str(make_path),
        "project_dir": str(make_path.parent),
        "targets": targets[:30],
        "matched_object": matched_obj,
    }


def _inspect_meson(build_dir: Path) -> dict[str, Any]:
    """Inspect a Meson build or source directory (`meson-info`, `meson-private`, `meson.build`)."""
    has_info = (build_dir / "meson-info").is_dir() or (build_dir / "meson-private").is_dir()
    src_meson = (build_dir / "meson.build").is_file() or (build_dir.parent / "meson.build").is_file()
    if not (has_info or src_meson):
        return {"present": False}
    return {
        "present": True,
        "configured": has_info,
        "build_dir": str(build_dir),
    }


def _shell_join(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(tok)) for tok in argv)


def _detect_ccache(which_fn: Callable[[str], str | None] | None = None) -> dict[str, Any]:
    finder = which_fn or shutil.which
    ccache_bin = finder("ccache")
    sccache_bin = finder("sccache") if not ccache_bin else None
    chosen = ccache_bin or sccache_bin
    tool_name = "ccache" if ccache_bin else ("sccache" if sccache_bin else None)
    return {
        "available": chosen is not None,
        "tool": tool_name,
        "binary": chosen,
        "cmake_hint": (
            f"-DCMAKE_CUDA_COMPILER_LAUNCHER={tool_name} -DCMAKE_CXX_COMPILER_LAUNCHER={tool_name}"
            if tool_name
            else "Install ccache (e.g. apt install ccache) and configure -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"
        ),
    }


def _inspect_cmake_cache(build_dir: Path) -> dict[str, Any]:
    cache_p = build_dir / "CMakeCache.txt"
    if not cache_p.is_file():
        return {"present": False}
    vals: dict[str, str] = {}
    for ln in cache_p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith(("#", "//")):
            continue
        if "=" not in s or ":" not in s.split("=", 1)[0]:
            continue
        key_type, val = s.split("=", 1)
        key = key_type.split(":", 1)[0].strip()
        vals[key] = val.strip()
    cuda_launcher = vals.get("CMAKE_CUDA_COMPILER_LAUNCHER", "")
    cxx_launcher = vals.get("CMAKE_CXX_COMPILER_LAUNCHER", "")
    return {
        "present": True,
        "path": str(cache_p),
        "generator": vals.get("CMAKE_GENERATOR"),
        "cuda_launcher": cuda_launcher or None,
        "cxx_launcher": cxx_launcher or None,
        "launcher_enabled": bool(
            ("ccache" in cuda_launcher.lower() or "sccache" in cuda_launcher.lower())
            or ("ccache" in cxx_launcher.lower() or "sccache" in cxx_launcher.lower())
        ),
    }


def _tu_matches(candidate: str, tu_filter: str) -> int:
    """Return match priority (higher is better, 0 = no match) for a source path against `tu_filter`."""
    cand_norm = candidate.replace("\\", "/").strip()
    filt_norm = tu_filter.replace("\\", "/").strip()
    if not cand_norm or not filt_norm:
        return 0
    if cand_norm == filt_norm:
        return 4
    try:
        if Path(cand_norm).resolve() == Path(filt_norm).resolve():
            return 4
    except OSError:
        pass
    if cand_norm.endswith("/" + filt_norm) or filt_norm.endswith("/" + cand_norm):
        return 3
    if Path(cand_norm).name == Path(filt_norm).name:
        return 2
    if Path(cand_norm).stem == Path(filt_norm).stem and Path(filt_norm).suffix == "":
        return 1
    return 0


def _extract_output_obj(argv: Sequence[str]) -> str | None:
    for i, tok in enumerate(argv):
        if tok == "-o" and i + 1 < len(argv):
            return str(argv[i + 1])
        if tok.startswith("-o") and len(tok) > 2:
            return tok[2:]
    return None


def _parse_compile_commands(cc_path: Path, tu_filter: str | None) -> dict[str, Any]:
    raw = json.loads(cc_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"compile_commands.json must contain a JSON array: {cc_path}")

    best_entry: dict[str, Any] | None = None
    best_score = 0
    cuda_count = 0
    any_ccache = False

    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        f_str = str(entry.get("file") or "")
        if f_str.endswith((".cu", ".cuh")):
            cuda_count += 1
        args_raw = entry.get("arguments")
        if isinstance(args_raw, list) and args_raw:
            argv = [str(a) for a in args_raw]
        else:
            argv = shlex.split(str(entry.get("command") or ""))
        if argv and Path(argv[0]).name in ("ccache", "sccache"):
            any_ccache = True
        if tu_filter:
            score = _tu_matches(f_str, tu_filter)
            if score > best_score:
                best_score = score
                best_entry = {
                    "file": f_str,
                    "directory": str(entry.get("directory") or cc_path.parent),
                    "argv": argv,
                    "output": str(entry.get("output") or _extract_output_obj(argv) or ""),
                    "already_uses_ccache": bool(argv and Path(argv[0]).name in ("ccache", "sccache")),
                }

    return {
        "present": True,
        "path": str(cc_path),
        "entry_count": len(raw),
        "cuda_entry_count": cuda_count,
        "any_ccache_configured": any_ccache,
        "matched_tu": best_entry,
    }


def _parse_build_ninja(
    ninja_path: Path,
    tu_filter: str | None,
    target_filter: str | None,
) -> dict[str, Any]:
    """Parse `build <outs>: <rule> <ins>` edges from `build.ninja` (handling `$` continuations)."""
    raw_lines = ninja_path.read_text(encoding="utf-8", errors="replace").splitlines()
    logical_lines: list[str] = []
    buf = ""
    for ln in raw_lines:
        if ln.endswith("$"):
            buf += ln[:-1] + " "
        else:
            buf += ln
            logical_lines.append(buf)
            buf = ""
    if buf:
        logical_lines.append(buf)

    edges: list[dict[str, Any]] = []
    for ln in logical_lines:
        m = _RE_NINJA_BUILD.match(ln)
        if not m:
            continue
        outs_part = m.group(1).split("|", 1)[0].strip()
        rule = m.group(2).strip()
        ins_part = m.group(3).split("|", 1)[0].strip()
        outs = [tok for tok in outs_part.split() if tok]
        ins = [tok for tok in ins_part.split() if tok]
        if outs:
            edges.append({"outputs": outs, "rule": rule, "inputs": ins})

    matched_obj: str | None = None
    matched_rule: str | None = None
    matched_src: str | None = None
    best_score = 0

    if tu_filter:
        for edge in edges:
            for inp in edge["inputs"]:
                score = _tu_matches(inp, tu_filter)
                if score > best_score:
                    best_score = score
                    matched_obj = edge["outputs"][0]
                    matched_rule = edge["rule"]
                    matched_src = inp

    link_targets: list[str] = []
    if matched_obj:
        for edge in edges:
            if matched_obj in edge["inputs"]:
                for out_t in edge["outputs"]:
                    if out_t not in link_targets:
                        link_targets.append(out_t)

    chosen_target: str | None = None
    if target_filter:
        chosen_target = target_filter
    elif link_targets:
        chosen_target = link_targets[0]

    return {
        "present": True,
        "path": str(ninja_path),
        "edge_count": len(edges),
        "matched_object": matched_obj,
        "matched_rule": matched_rule,
        "matched_source": matched_src,
        "dependent_link_targets": link_targets,
        "chosen_relink_target": chosen_target,
    }


def _read_timing_history(log_path: Path) -> dict[str, Any] | None:
    if not log_path.is_file():
        return None
    compile_times: list[float] = []
    relink_times: list[float] = []
    total_times: list[float] = []
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, Mapping) and rec.get("ok"):
            if isinstance(rec.get("compile_s"), (int, float)):
                compile_times.append(float(rec["compile_s"]))
            if isinstance(rec.get("relink_s"), (int, float)):
                relink_times.append(float(rec["relink_s"]))
            if isinstance(rec.get("total_s"), (int, float)):
                total_times.append(float(rec["total_s"]))
    if not total_times:
        return None
    avg_c = sum(compile_times) / len(compile_times) if compile_times else 0.0
    avg_l = sum(relink_times) / len(relink_times) if relink_times else 0.0
    avg_t = sum(total_times) / len(total_times)
    return {
        "runs_logged": len(total_times),
        "avg_compile_s": round(avg_c, 3),
        "avg_relink_s": round(avg_l, 3),
        "avg_total_s": round(avg_t, 3),
        "avg_relink_share_pct": round((avg_l / avg_t * 100.0) if avg_t > 0 else 0.0, 1),
    }


def format_build_fast_summary(res: Mapping[str, Any]) -> str:
    if not res.get("ok"):
        return f"=== CUDA X-Ray BUILD-FAST Error ===\n{res.get('error')}\n"
    cc = res["ccache"]
    cs = res.get("compile_step")
    ls = res.get("relink_step")
    lines = [
        f"=== CUDA X-Ray BUILD-FAST ({res['mode']}) ===",
        (
            f"Build Dir: {res['build_dir']} | Systems: {', '.join(res['detected_build_systems']) or 'none'} | "
            f"ccache: {'ON' if cc['already_enabled'] else ('AVAILABLE' if cc['available'] else 'NOT_FOUND')}"
        ),
    ]
    if cs:
        lines.append(f"1. Single-TU Compile: {cs['cmd']}")
    if ls:
        lines.append(f"2. Incremental Relink: {ls['cmd']}")
    if res.get("timing"):
        t = res["timing"]
        lines.append(
            f"Timing: compile={t['compile_s']:.3f}s ({t['compile_share_pct']:.1f}%) | "
            f"relink={t['relink_s']:.3f}s ({t['relink_share_pct']:.1f}%) | total={t['total_s']:.3f}s"
        )
    if cc.get("recommendation"):
        lines.append(f"Tip: {cc['recommendation']}")
    return "\n".join(lines)


def run_build_fast(
    *,
    build_dir: str | Path,
    tu: str | None = None,
    target: str | None = None,
    arch: str | None = None,
    include_dirs: Sequence[str] = (),
    defines: Sequence[str] = (),
    nvcc_flags: Sequence[str] = (),
    build_flags: Sequence[str] = (),
    ccache_mode: str = "auto",
    dry_run: bool = True,
    execute: bool = False,
    log_path: str | Path | None = None,
    out_path: str | Path | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Inspect build directory, plan/wrap single-TU compile + incremental relink, and log compile vs link time."""
    bdir = Path(build_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"Build directory not found: {bdir}")
    cc_mode = str(ccache_mode or "auto").strip().lower()
    if cc_mode not in ("auto", "on", "off"):
        raise ValueError(f"Invalid --ccache mode {ccache_mode!r}; expected auto, on, or off.")

    do_execute = bool(execute and not dry_run)
    finder = which_fn or shutil.which

    ccache_info = _detect_ccache(which_fn=finder)
    cmake_info = _inspect_cmake_cache(bdir)

    cc_path = bdir / "compile_commands.json"
    if not cc_path.is_file() and (bdir.parent / "compile_commands.json").is_file():
        cc_path = bdir.parent / "compile_commands.json"
    cc_db = _parse_compile_commands(cc_path, tu) if cc_path.is_file() else {"present": False}

    ninja_path = bdir / "build.ninja"
    ninja_info = _parse_build_ninja(ninja_path, tu, target) if ninja_path.is_file() else {"present": False}

    zig_path = bdir / "build.zig"
    if not zig_path.is_file() and (bdir.parent / "build.zig").is_file():
        zig_path = bdir.parent / "build.zig"
    zig_info = _inspect_zig_build(zig_path, tu)
    zig_present = bool(zig_info.get("present"))

    meson_info = _inspect_meson(bdir)
    make_info = _inspect_makefile(bdir, tu)

    detected: list[str] = []
    if ninja_info.get("present"):
        detected.append("ninja")
    if cc_db.get("present"):
        detected.append("compile_commands")
    if cmake_info.get("present"):
        detected.append("cmake")
    if meson_info.get("present"):
        detected.append("meson")
    if zig_present:
        detected.append("zig")
    if make_info.get("present"):
        detected.append("make")

    if not detected:
        return {
            "schema": BUILD_FAST_SCHEMA,
            "ok": False,
            "mode": "unsupported_build_dir",
            "build_dir": str(bdir),
            "error": (
                f"No build.ninja, compile_commands.json, CMakeCache.txt, meson.build, build.zig, or Makefile found in {bdir}."
            ),
            "exit_code": 1,
        }

    already_ccache = bool(
        cmake_info.get("launcher_enabled")
        or cc_db.get("any_ccache_configured")
        or ((cc_db.get("matched_tu") or {}).get("already_uses_ccache"))
    )
    use_ccache_wrap = bool(
        cc_mode != "off"
        and ccache_info["available"]
        and not already_ccache
    )

    compile_step: dict[str, Any] | None = None
    relink_step: dict[str, Any] | None = None
    tu_match_summary: dict[str, Any] | None = None

    ninja_bin = finder("ninja") or "ninja"
    cmake_bin = finder("cmake") or "cmake"
    zig_bin = finder("zig") or "zig"
    make_bin = finder("make") or "make"
    meson_bin = finder("meson") or "meson"
    nvcc_bin = finder("nvcc") or "nvcc"

    flat_build_flags = _flatten_flag_tokens(build_flags)
    flat_nvcc_flags = _flatten_flag_tokens(nvcc_flags)

    # Extract optional `-Dsm=...` and `-Dnvcc=...` overrides from Zig build flags
    inferred_arch_from_flags: str | None = None
    inferred_nvcc_from_flags: str | None = None
    for bf in flat_build_flags:
        if bf.startswith("-Dsm="):
            inferred_arch_from_flags = _arch_from_sm_flag(bf.split("=", 1)[1])
        elif bf.startswith("-Dnvcc="):
            nv_val = bf.split("=", 1)[1].strip()
            if nv_val:
                inferred_nvcc_from_flags = nv_val

    eff_zig_nvcc = inferred_nvcc_from_flags or nvcc_bin
    eff_cuda_arch: str | None = None
    if arch:
        eff_cuda_arch = normalize_arch(arch)
    elif inferred_arch_from_flags:
        eff_cuda_arch = inferred_arch_from_flags
    elif zig_info.get("cuda_arch_hint"):
        eff_cuda_arch = str(zig_info["cuda_arch_hint"])

    is_pure_zig = bool(
        zig_present
        and not cmake_info.get("present")
        and not ninja_info.get("present")
        and not meson_info.get("present")
        and not make_info.get("present")
    )

    # Prefer compile_commands.json direct TU compile when we want ccache wrapping or exact single-TU rebuild,
    # paired with ninja/cmake/meson incremental relink; else use ninja, zig, meson, or make.
    matched_cc = cc_db.get("matched_tu") if cc_db.get("present") else None
    if matched_cc is not None:
        raw_argv = list(matched_cc["argv"])
        wrapped = False
        if use_ccache_wrap and ccache_info["binary"] and raw_argv:
            compile_argv = [str(ccache_info["tool"] or ccache_info["binary"])] + raw_argv
            wrapped = True
        else:
            compile_argv = raw_argv
        compile_step = {
            "kind": "compile_commands_tu",
            "cwd": matched_cc["directory"],
            "argv": compile_argv,
            "cmd": _shell_join(compile_argv),
            "output_object": matched_cc["output"] or None,
            "wrapped_with_ccache": wrapped,
        }
        tu_match_summary = {
            "source": matched_cc["file"],
            "object": matched_cc["output"] or ninja_info.get("matched_object"),
            "resolution": "compile_commands.json",
        }
    elif ninja_info.get("present") and ninja_info.get("matched_object"):
        obj_target = str(ninja_info["matched_object"])
        compile_argv = [ninja_bin, "-C", str(bdir), obj_target]
        compile_step = {
            "kind": "ninja_tu",
            "cwd": str(bdir),
            "argv": compile_argv,
            "cmd": _shell_join(compile_argv),
            "output_object": obj_target,
            "wrapped_with_ccache": False,
        }
        tu_match_summary = {
            "source": ninja_info.get("matched_source"),
            "object": obj_target,
            "resolution": "build.ninja",
        }
    elif zig_present:
        zig_tu_cu = zig_info.get("matched_cu") or (tu if (tu and str(tu).endswith(".cu")) else None)
        if zig_tu_cu:
            # Fast single-CU nvcc pre-check before triggering Zig incremental link
            cu_obj = str(Path(bdir) / ".cuda_xray_precheck.o")
            pre_argv = [eff_zig_nvcc, "-O3"]
            has_explicit_arch_flag = any(
                fl.startswith(("-arch", "--gpu-architecture", "--generate-code", "-gencode"))
                for fl in flat_nvcc_flags
            )
            if eff_cuda_arch and not has_explicit_arch_flag:
                pre_argv.append(f"-arch={eff_cuda_arch}")
            eff_incs: list[str] = []
            for inc in list(include_dirs) + list(zig_info.get("include_dirs") or []):
                s_inc = str(inc).strip()
                if s_inc and s_inc not in eff_incs:
                    eff_incs.append(s_inc)
            tu_parent = Path(str(zig_tu_cu)).parent
            if str(tu_parent) and str(tu_parent) != "." and str(tu_parent) not in eff_incs:
                eff_incs.append(str(tu_parent))
            for inc in eff_incs:
                pre_argv.extend(["-I", inc])
            for dfn in defines:
                pre_argv.extend(["-D", str(dfn)])
            pre_argv.extend(flat_nvcc_flags)
            pre_argv.extend(["-c", str(zig_tu_cu), "-o", cu_obj])
            if use_ccache_wrap and ccache_info["binary"]:
                pre_argv = [str(ccache_info["tool"] or ccache_info["binary"])] + pre_argv
            compile_step = {
                "kind": "zig_cuda_tu_precheck",
                "cwd": str(zig_path.parent),
                "argv": pre_argv,
                "cmd": _shell_join(pre_argv),
                "output_object": cu_obj,
                "wrapped_with_ccache": bool(use_ccache_wrap and ccache_info["binary"]),
            }
            tu_match_summary = {
                "source": str(zig_tu_cu),
                "object": cu_obj,
                "resolution": "build.zig",
            }
        else:
            zig_argv = [zig_bin, "build"]
            if target:
                zig_argv.append(str(target))
            zig_argv.extend(flat_build_flags)
            compile_step = {
                "kind": "zig_incremental",
                "cwd": str(zig_path.parent),
                "argv": zig_argv,
                "cmd": _shell_join(zig_argv),
                "output_object": None,
                "wrapped_with_ccache": False,
            }
    elif make_info.get("present") and make_info.get("matched_object"):
        m_obj = str(make_info["matched_object"])
        m_dir = str(make_info["project_dir"])
        make_argv = [make_bin, "-C", m_dir, m_obj]
        compile_step = {
            "kind": "make_tu",
            "cwd": m_dir,
            "argv": make_argv,
            "cmd": _shell_join(make_argv),
            "output_object": m_obj,
            "wrapped_with_ccache": False,
        }
        tu_match_summary = {
            "source": tu,
            "object": m_obj,
            "resolution": "Makefile",
        }

    # Incremental relink step
    if meson_info.get("present") and meson_info.get("configured"):
        relink_argv = [meson_bin, "compile", "-C", str(bdir)]
        if target:
            relink_argv.append(str(target))
        relink_step = {
            "kind": "meson_relink",
            "cwd": str(bdir),
            "target": target,
            "argv": relink_argv,
            "cmd": _shell_join(relink_argv),
        }
    elif ninja_info.get("present"):
        relink_target = target or ninja_info.get("chosen_relink_target")
        relink_argv = [ninja_bin, "-C", str(bdir)] + ([str(relink_target)] if relink_target else [])
        relink_step = {
            "kind": "ninja_relink",
            "cwd": str(bdir),
            "target": relink_target,
            "argv": relink_argv,
            "cmd": _shell_join(relink_argv),
        }
    elif cmake_info.get("present"):
        relink_argv = [cmake_bin, "--build", str(bdir)]
        if target:
            relink_argv.extend(["--target", str(target)])
        relink_step = {
            "kind": "cmake_relink",
            "cwd": str(bdir),
            "target": target,
            "argv": relink_argv,
            "cmd": _shell_join(relink_argv),
        }
    elif zig_present:
        if compile_step is not None and compile_step.get("kind") == "zig_cuda_tu_precheck":
            zig_argv = [zig_bin, "build"]
            if target:
                zig_argv.append(str(target))
            zig_argv.extend(flat_build_flags)
            relink_step = {
                "kind": "zig_relink",
                "cwd": str(zig_path.parent),
                "target": target,
                "argv": zig_argv,
                "cmd": _shell_join(zig_argv),
            }
        else:
            relink_step = None  # `zig build` handles incremental TU + relink in one cached step
    elif make_info.get("present"):
        m_dir = str(make_info["project_dir"])
        make_relink_argv = [make_bin, "-C", m_dir] + ([str(target)] if target else [])
        relink_step = {
            "kind": "make_relink",
            "cwd": m_dir,
            "target": target,
            "argv": make_relink_argv,
            "cmd": _shell_join(make_relink_argv),
        }

    cc_rec: str | None
    if is_pure_zig:
        if cc_mode == "on" and not ccache_info["available"]:
            cc_rec = "ccache requested (--ccache on) but not found on PATH; install ccache or rely on Zig's built-in incremental cache."
        else:
            cc_rec = None
    elif cc_mode == "on" and not ccache_info["available"]:
        cc_rec = "ccache requested (--ccache on) but not found on PATH. " + ccache_info["cmake_hint"]
    elif already_ccache:
        cc_rec = "ccache/sccache compiler launcher is already configured."
    elif ccache_info["available"]:
        cc_rec = (
            f"{ccache_info['tool']} detected ({ccache_info['binary']}); configure CMake with "
            f"`{ccache_info['cmake_hint']}` so all ninja/cmake TU rebuilds hit cache automatically."
        )
    else:
        cc_rec = ccache_info["cmake_hint"]

    ccache_summary = {
        **ccache_info,
        "cmake_hint": None if is_pure_zig else ccache_info["cmake_hint"],
        "already_enabled": already_ccache,
        "wrapped_compile_step": bool(compile_step and compile_step.get("wrapped_with_ccache")),
        "recommendation": cc_rec,
    }

    timing_log_path = Path(log_path) if log_path is not None else (bdir / ".cuda_xray_build_fast.jsonl")
    timing_rec: dict[str, Any] | None = None
    exec_ok = True
    exec_errors: list[str] = []

    if do_execute:
        runner = run_fn or subprocess.run
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        compile_s = 0.0
        relink_s = 0.0

        if compile_step is not None:
            t_c0 = time.perf_counter()
            proc_c = runner(
                compile_step["argv"],
                cwd=compile_step["cwd"],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
            compile_s = time.perf_counter() - t_c0
            rc_c = proc_c.returncode if hasattr(proc_c, "returncode") else int(proc_c[0])
            if rc_c != 0:
                exec_ok = False
                err_c = proc_c.stderr if hasattr(proc_c, "stderr") else str(proc_c[2])
                exec_errors.append(f"compile_step failed (rc={rc_c}): {err_c.strip()[:300]}")

        if exec_ok and relink_step is not None:
            t_l0 = time.perf_counter()
            proc_l = runner(
                relink_step["argv"],
                cwd=relink_step["cwd"],
                capture_output=True,
                text=True,
                check=False,
                env=env,
            )
            relink_s = time.perf_counter() - t_l0
            rc_l = proc_l.returncode if hasattr(proc_l, "returncode") else int(proc_l[0])
            if rc_l != 0:
                exec_ok = False
                err_l = proc_l.stderr if hasattr(proc_l, "stderr") else str(proc_l[2])
                exec_errors.append(f"relink_step failed (rc={rc_l}): {err_l.strip()[:300]}")

        total_s = compile_s + relink_s
        timing_rec = {
            "ok": exec_ok,
            "timestamp_epoch": round(time.time(), 3),
            "tu": tu,
            "target": target or (relink_step.get("target") if relink_step else None),
            "compile_s": round(compile_s, 4),
            "relink_s": round(relink_s, 4),
            "total_s": round(total_s, 4),
            "compile_share_pct": round((compile_s / total_s * 100.0) if total_s > 0 else 0.0, 2),
            "relink_share_pct": round((relink_s / total_s * 100.0) if total_s > 0 else 0.0, 2),
        }
        timing_log_path.parent.mkdir(parents=True, exist_ok=True)
        with timing_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(timing_rec) + "\n")

    history = _read_timing_history(timing_log_path)

    result: dict[str, Any] = {
        "schema": BUILD_FAST_SCHEMA,
        "ok": exec_ok,
        "mode": "executed" if do_execute else "plan_dry_run",
        "build_dir": str(bdir),
        "tu": tu,
        "target": target,
        "arch": eff_cuda_arch,
        "build_flags": flat_build_flags,
        "detected_build_systems": detected,
        "ccache": ccache_summary,
        "cmake": cmake_info,
        "compile_commands": {k: v for k, v in cc_db.items() if k != "matched_tu"},
        "ninja": ninja_info,
        "zig": zig_info,
        "zig_present": zig_present,
        "make": make_info,
        "meson": meson_info,
        "tu_match": tu_match_summary,
        "compile_step": compile_step,
        "relink_step": relink_step,
        "timing": timing_rec,
        "timing_log_path": str(timing_log_path),
        "history_summary": history,
        "errors": exec_errors,
        "exit_code": 0 if exec_ok else 2,
    }
    result["summary_text"] = format_build_fast_summary(result)

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return result
