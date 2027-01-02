"""Offline CUDA image coverage, hardware shifts and receipt target checks."""
from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .chip_profiles import ARCH_SPECS, normalize_arch, resolve_chip_profile
from . import toolchain as _toolchain
from .ptxas_diff import (
    PTXAS_DIFF_SCHEMA,
    diff_ptxas_logs,
    diff_ptxas_toolchains,
    discover_versioned_ptxas,
    format_ptxas_diff_report,
    parse_ptxas_version,
)

ARCH_CHECK_SCHEMA = "cuda-xray-arch-check/1"
HOST_UMA_DIAGNOSTICS_SCHEMA = "cuda-xray-host-uma-diagnostics/1"
STA_UNSYNC_BIT = 0x0040


def normalize_host_isa(raw: str | None) -> str | None:
    name = raw.strip().lower() if isinstance(raw, str) else None
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(name, name or None)


def _arch(raw):
    if str(raw).lower().strip() in ("120f", "sm_120f", "compute_120f"):
        return "sm_120f"
    return normalize_arch(raw)


def _finding(code, message, severity="ERROR"):
    return {"severity": severity, "code": code, "message": message}


def inspect_host_elf(path) -> dict:
    with Path(path).open("rb") as stream:
        header = stream.read(20)
    elf = header.startswith(b"\x7fELF")
    valid = elf and len(header) == 20 and header[4:6] == b"\x02\x01"
    machine = int.from_bytes(header[18:20], "little") if valid else None
    isa = {62: "x86_64", 183: "aarch64", 190: "cuda_cubin"}.get(machine)
    return dict(is_elf=elf, e_machine=machine, host_isa=isa, ok=isa is not None)


_CUDA_ELF_SECTION_EXACT: frozenset[str] = frozenset({
    ".nv_fatbin",
    "__nv_relfatbin",
    ".nvFatBinSegment",
    ".nv_debug_info_ptx",
    ".nv_debug_line_sass",
})
_CUDA_ELF_SECTION_PREFIXES: tuple[str, ...] = (
    ".nv_fatbin",
    "__nv_relfatbin",
    ".nv.info",
    ".nv.constant",
    ".nv.shared",
    ".nv.global",
    ".nv.local",
)
# CUDA fatbin header: magic 0xBA55ED50 (LE), version 1, headerSize 16
_FATBIN_MAGIC_BYTES: tuple[bytes, ...] = (b"\x50\xed\x55\xba", b"\xba\x55\xed\x50")
_FATBIN_HEADER_SIG: bytes = b"\x50\xed\x55\xba\x01\x00\x10\x00"


def is_fatbin_magic(path) -> bool:
    """Return True when ``path`` begins with the NVIDIA CUDA fatbin container magic (0xBA55ED50)."""
    try:
        with Path(path).open("rb") as stream:
            head = stream.read(4)
        return head in _FATBIN_MAGIC_BYTES
    except OSError:
        return False


def is_ar_archive(path) -> bool:
    """Return True when ``path`` begins with the UNIX static archive magic (``!<arch>\\n``)."""
    try:
        with Path(path).open("rb") as stream:
            head = stream.read(8)
        return head == b"!<arch>\n"
    except OSError:
        return False


def _elf_buffer_has_cuda_device_sections(data: bytes) -> bool:
    """Pure-Python check for embedded CUDA device sections/fatbins inside an ELF64 LE byte buffer."""
    file_size = len(data)
    if file_size < 64 or not data.startswith(b"\x7fELF") or data[4:6] != b"\x02\x01":
        return False
    e_machine = int.from_bytes(data[18:20], "little")
    if e_machine == 190:
        return True
    e_shoff = int.from_bytes(data[40:48], "little")
    e_shentsize = int.from_bytes(data[58:60], "little")
    e_shnum = int.from_bytes(data[60:62], "little")
    e_shstrndx = int.from_bytes(data[62:64], "little")
    if (
        e_shoff > 0
        and e_shnum > 0
        and e_shentsize >= 64
        and e_shstrndx < e_shnum
        and e_shoff + e_shnum * e_shentsize <= file_size
    ):
        str_hdr_off = e_shoff + e_shstrndx * e_shentsize
        str_off = int.from_bytes(data[str_hdr_off + 24 : str_hdr_off + 32], "little")
        str_sz = int.from_bytes(data[str_hdr_off + 32 : str_hdr_off + 40], "little")
        if str_sz > 0 and str_off + str_sz <= file_size and str_sz <= 4 * 1024 * 1024:
            shstrtab = data[str_off : str_off + str_sz]
            for idx in range(e_shnum):
                sh_off = e_shoff + idx * e_shentsize
                name_off = int.from_bytes(data[sh_off : sh_off + 4], "little")
                if name_off >= len(shstrtab):
                    continue
                end = shstrtab.find(b"\x00", name_off)
                if end == -1:
                    end = len(shstrtab)
                sec_name = shstrtab[name_off:end].decode("ascii", errors="ignore")
                if sec_name in _CUDA_ELF_SECTION_EXACT or sec_name.startswith(_CUDA_ELF_SECTION_PREFIXES):
                    return True
            return False
    return _FATBIN_HEADER_SIG in data


def ar_archive_has_cuda_device_sections(path) -> bool:
    """Pure-Python offline check for CUDA-bearing ELF members inside a UNIX ``ar`` static archive."""
    p = Path(path)
    try:
        file_size = p.stat().st_size
        if file_size > 128 * 1024 * 1024:
            return True  # conservatively inspect oversized archives with cuobjdump
        with p.open("rb") as stream:
            magic = stream.read(8)
            if magic != b"!<arch>\n":
                return False
            pos = 8
            while pos + 60 <= file_size:
                stream.seek(pos)
                hdr = stream.read(60)
                if len(hdr) < 60 or hdr[58:60] != b"\x60\n":
                    break
                size_txt = hdr[48:58].decode("ascii", errors="ignore").strip()
                try:
                    m_size = int(size_txt)
                except ValueError:
                    break
                if m_size < 0 or pos + 60 + m_size > file_size:
                    break
                m_data = stream.read(m_size)
                if m_data.startswith(b"\x7fELF") and _elf_buffer_has_cuda_device_sections(m_data):
                    return True
                if m_data[:4] in _FATBIN_MAGIC_BYTES:
                    return True
                pos += 60 + m_size + (m_size & 1)
    except OSError:
        return False
    return False


def elf_has_cuda_device_sections(path) -> bool:
    """Pure-Python offline check for embedded CUDA device sections/fatbins inside a host ELF.

    Works even when ``cuobjdump`` is absent so CUDA-bearing host objects/binaries (``.o``,
    ``.so``, linked CUDA executables) are never misclassified as plain host-only adapters.
    """
    p = Path(path)
    try:
        file_size = p.stat().st_size
        with p.open("rb") as stream:
            ehdr = stream.read(64)
            if len(ehdr) < 64 or not ehdr.startswith(b"\x7fELF") or ehdr[4:6] != b"\x02\x01":
                return False
            e_machine = int.from_bytes(ehdr[18:20], "little")
            if e_machine == 190:
                return True
            e_shoff = int.from_bytes(ehdr[40:48], "little")
            e_shentsize = int.from_bytes(ehdr[58:60], "little")
            e_shnum = int.from_bytes(ehdr[60:62], "little")
            e_shstrndx = int.from_bytes(ehdr[62:64], "little")
            if (
                e_shoff > 0
                and e_shnum > 0
                and e_shentsize >= 64
                and e_shstrndx < e_shnum
                and e_shoff + e_shnum * e_shentsize <= file_size
            ):
                stream.seek(e_shoff + e_shstrndx * e_shentsize)
                str_shdr = stream.read(64)
                if len(str_shdr) == 64:
                    str_off = int.from_bytes(str_shdr[24:32], "little")
                    str_sz = int.from_bytes(str_shdr[32:40], "little")
                    if str_sz > 0 and str_off + str_sz <= file_size and str_sz <= 4 * 1024 * 1024:
                        stream.seek(str_off)
                        shstrtab = stream.read(str_sz)
                        for idx in range(e_shnum):
                            stream.seek(e_shoff + idx * e_shentsize)
                            sh_name_raw = stream.read(4)
                            if len(sh_name_raw) < 4:
                                break
                            name_off = int.from_bytes(sh_name_raw, "little")
                            if name_off >= len(shstrtab):
                                continue
                            end = shstrtab.find(b"\x00", name_off)
                            if end == -1:
                                end = len(shstrtab)
                            sec_name = shstrtab[name_off:end].decode("ascii", errors="ignore")
                            if sec_name in _CUDA_ELF_SECTION_EXACT or sec_name.startswith(_CUDA_ELF_SECTION_PREFIXES):
                                return True
                        return False
            # Fallback for stripped ELFs (no section headers): scan for exact fatbin v1 header signature
            if file_size <= 64 * 1024 * 1024:
                stream.seek(0)
                overlap = b""
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    window = overlap + chunk
                    if _FATBIN_HEADER_SIG in window:
                        return True
                    overlap = window[-len(_FATBIN_HEADER_SIG):]
    except OSError:
        return False
    return False


def _uncomment(text):
    return re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)


def _ptx_version_supported_for_sm12x(ver_str: str) -> bool:
    """Return True if PTX ISA version supports sm_120/sm_121 (8.7..8.9 and all 9.x)."""
    parts = str(ver_str or "").strip().split(".")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return False
    major, minor = int(parts[0]), int(parts[1])
    return (major == 8 and minor >= 7) or (major == 9)


def _demangle_entry_base(sym: str) -> str:
    """Extract the unqualified C++ function/kernel base name from an Itanium-mangled or plain symbol."""
    s = str(sym or "").strip()
    if not s:
        return ""
    if s.startswith("_Z"):
        body = s[2:]
        if body.startswith("N"):
            # Nested name: _ZN[CV-qual]<len><part>...E...
            pos = 1
            while pos < len(body) and body[pos] in "rVK":
                pos += 1
            parts: list[str] = []
            while pos < len(body) and body[pos].isdigit():
                n_start = pos
                while pos < len(body) and body[pos].isdigit():
                    pos += 1
                length = int(body[n_start:pos])
                if length <= 0 or pos + length > len(body):
                    break
                parts.append(body[pos : pos + length])
                pos += length
                if pos < len(body) and body[pos] == "I":
                    # Template args follow the unqualified name
                    break
            if parts:
                return parts[-1]
        elif body and body[0].isdigit():
            pos = 0
            while pos < len(body) and body[pos].isdigit():
                pos += 1
            length = int(body[:pos])
            if length > 0 and pos + length <= len(body):
                return body[pos : pos + length]
    return s.split("(")[0].split("<")[0].rsplit("::", 1)[-1].strip()


def resolve_entry_symbol(
    entries: Sequence[str],
    query: str,
) -> tuple[str | None, str | None, list[str]]:
    """Resolve an exact, demangled base-name, or unambiguous substring entry query.

    Fails closed on 0 matches (`ENTRY_NOT_FOUND`) or >1 ambiguous matches (`AMBIGUOUS_ENTRY`).
    """
    uniq = sorted({str(e) for e in entries if e})
    q = str(query or "").strip()
    if not q:
        return None, "ENTRY_NOT_FOUND", []
    if q in uniq:
        return q, None, [q]
    q_clean = q.rstrip("(").strip()
    if q_clean in uniq:
        return q_clean, None, [q_clean]

    # 1. Exact demangled unqualified base-name match (e.g. `gqa_trunk_mma_splitk` -> `_Z20gqa_trunk_mma_splitk...`)
    base_matches = [s for s in uniq if _demangle_entry_base(s) == q_clean]
    if len(base_matches) == 1:
        return base_matches[0], None, base_matches
    if len(base_matches) > 1:
        return None, "AMBIGUOUS_ENTRY", base_matches

    # 2. Unambiguous substring match (require >= 3 chars to avoid spurious single-char hits like 'B')
    if len(q_clean) >= 3:
        sub_matches = [s for s in uniq if q_clean in s]
        if len(sub_matches) == 1:
            return sub_matches[0], None, sub_matches
        if len(sub_matches) > 1:
            tok_rx = re.compile(rf"(?:^|[0-9_]){re.escape(q_clean)}(?:$|E)")
            tok_matches = [s for s in sub_matches if tok_rx.search(s)]
            if len(tok_matches) == 1:
                return tok_matches[0], None, tok_matches
            return None, "AMBIGUOUS_ENTRY", sub_matches

    return None, "ENTRY_NOT_FOUND", []


def _ptx_images(text, origin, findings):
    images = []
    for block in re.split(r"(?m)(?=^[ \t]*\.version\b)", _uncomment(text)):
        targets = re.findall(r"\.target\s+(sm_\d+[af]?)\b", block)
        version = re.search(r"\.version\s+(\d+\.\d+)\b", block)
        if not targets and not version:
            continue
        if len(targets) != 1 or not version or (
                targets[0].startswith("sm_12") and not _ptx_version_supported_for_sm12x(version[1])):
            findings.append(_finding("PTX_METADATA_UNVERIFIED", "Missing or unsupported PTX target/version."))
            continue
        entries = sorted(set(re.findall(r"\.entry\s+([\w$.]+)", block)))
        images.append(dict(kind="ptx", target=targets[0], ptx_version=version[1],
                           entries=entries, origin=origin))
        if targets[0] == "sm_120f":
            findings.append(_finding("FAMILY_PTX_DETECTED",
                "sm_120f family PTX requires verified build provenance and CUDA 13.1+ "
                "driver/toolkit support. Rebuild native cubins for certified timing.", "WARN"))
    return images


def _resolve_cuobjdump_bin(explicit: str | Path | None = None) -> str:
    """Resolve ``cuobjdump`` via explicit path, CUDA_XRAY_CUOBJDUMP, PATH, nvcc wrapper, or CUDA bin dirs."""
    if explicit:
        return str(explicit)
    found = _toolchain.discover_cuda_tool("cuobjdump")
    if found:
        return found
    return "cuobjdump"


def _dump(path, flags, run_fn, *, cuobjdump_path: str | Path | None = None):
    exe = (str(cuobjdump_path) if cuobjdump_path else "cuobjdump") if run_fn else _resolve_cuobjdump_bin(cuobjdump_path)
    command = [exe, *flags, str(path.resolve())]
    result = (run_fn(command) if run_fn else
              subprocess.run(command, capture_output=True, text=True, timeout=60))
    if isinstance(result, tuple):
        rc, output, stderr = result
    else:
        rc, output, stderr = result.returncode, result.stdout, result.stderr
    if rc and "does not contain device code" in (stderr or ""):
        return ""
    return output if rc == 0 else None


def _try_ptx_fallback_metadata(
    path: Path,
    *,
    fallback_ptx_path: str | Path | None = None,
    fallback_cu_path: str | Path | None = None,
    fallback_arch: str | None = None,
) -> tuple[str | None, str | None]:
    """Attempt CPU-only PTX metadata fallback when `cuobjdump` is unavailable.

    Search order:
      1. Explicit `fallback_ptx_path`
      2. Sibling `.ptx` file (`<path>.ptx` or `<stem>.ptx`)
      3. CPU-only `nvcc -ptx` compile of explicit `fallback_cu_path` (when `nvcc` is available)
    """
    candidates: list[Path] = []
    if fallback_ptx_path is not None:
        candidates.append(Path(fallback_ptx_path))
    candidates.append(path.with_suffix(".ptx"))
    candidates.append(Path(str(path) + ".ptx"))
    for cand in candidates:
        try:
            if cand.is_file() and cand.resolve() != path.resolve():
                return cand.read_text(encoding="utf-8", errors="replace"), str(cand.name)
        except OSError:
            continue

    if fallback_cu_path is not None:
        cu_p = Path(fallback_cu_path)
        nvcc_bin = _toolchain.discover_cuda_tool("nvcc")
        if cu_p.is_file() and nvcc_bin:
            eff_arch = normalize_arch(fallback_arch or "sm_120a")
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            try:
                with tempfile.TemporaryDirectory(prefix="cuda_xray_ptx_fb_") as td:
                    out_ptx = Path(td) / f"{cu_p.stem}.ptx"
                    proc = subprocess.run(
                        [nvcc_bin, "-O3", "-ptx", f"-arch={eff_arch}", "-o", str(out_ptx), str(cu_p)],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                        env=env,
                    )
                    if proc.returncode == 0 and out_ptx.is_file():
                        return out_ptx.read_text(encoding="utf-8", errors="replace"), f"{cu_p.name} (nvcc -ptx)"
            except (OSError, subprocess.SubprocessError):
                pass
    return None, None


def inspect_cuda_artifact(
    path,
    *,
    run_fn=None,
    fallback_ptx_path=None,
    fallback_cu_path=None,
    fallback_arch=None,
    cuobjdump_path=None,
) -> dict:
    path = Path(path)
    elf = inspect_host_elf(path)
    findings, images, features = [], [], []
    host = elf["host_isa"] if elf["e_machine"] != 190 else None
    suffix_l = path.suffix.lower()
    metadata_source = "none"
    if elf["is_elf"] and not elf["ok"]:
        findings.append(_finding("HOST_ELF_UNVERIFIED", "Unsupported or truncated ELF header."))
    elif not elf["is_elf"] and suffix_l == ".cu":
        metadata_source = "source"
        source = _uncomment(path.read_text())
        patterns = {"sm_120a": "sm_120a", "sm_121a": "sm_121a", "tcgen05": "tcgen05",
                    "nvfp4": r"nvfp4|mxf4nvf4|block_scale|kind::mxf4", "x86_intrinsics": r"immintrin\.h|__rdtsc",
                    "native_flags": "-march=native"}
        features = [name for name, pattern in patterns.items() if re.search(pattern, source, re.I)]
        findings.append(_finding("SOURCE_REBUILD_REQUIRED",
            "Compile and inspect native images. Source indicators: " + ", ".join(features), "WARN"))
    elif not elf["is_elf"] and suffix_l == ".ptx":
        metadata_source = "ptx_direct"
        images = _ptx_images(path.read_text(), path.name, findings)
    elif not elf["is_elf"] and not is_fatbin_magic(path) and suffix_l != ".fatbin" and not is_ar_archive(path):
        # Non-ELF, non-fatbin, non-archive, non-PTX/CU file cannot contain verifiable CUDA images
        pass
    else:
        cuobjdump_err: str | None = None
        try:
            listing = _dump(path, ["-lelf", "-lptx"], run_fn, cuobjdump_path=cuobjdump_path)
            dump = _dump(path, ["--dump-elf"], run_fn, cuobjdump_path=cuobjdump_path)
            ptx = _dump(path, ["-ptx"], run_fn, cuobjdump_path=cuobjdump_path)
        except (OSError, subprocess.SubprocessError) as exc:
            listing = dump = ptx = None
            cuobjdump_err = str(exc)

        if cuobjdump_err is not None:
            fb_ptx_text, fb_origin = _try_ptx_fallback_metadata(
                path,
                fallback_ptx_path=fallback_ptx_path,
                fallback_cu_path=fallback_cu_path,
                fallback_arch=fallback_arch,
            )
            if fb_ptx_text is not None:
                fb_findings: list[dict[str, Any]] = []
                fb_images = _ptx_images(fb_ptx_text, fb_origin or path.name, fb_findings)
                fb_has_err = any(f.get("severity") == "ERROR" for f in fb_findings)
                if fb_images and not fb_has_err:
                    images.extend(fb_images)
                    findings.extend(fb_findings)
                    metadata_source = "ptx_fallback"
                    findings.append(_finding(
                        "PTX_FALLBACK_METADATA",
                        f"cuobjdump unavailable; verified CUDA image metadata via PTX fallback ({fb_origin}).",
                        "INFO",
                    ))
                else:
                    findings.extend(fb_findings)
                    findings.append(_finding("CUOBJDUMP_UNAVAILABLE", cuobjdump_err))
                    if host:
                        findings.append(_finding("IMAGE_INVENTORY_INCOMPLETE", "Cannot inventory host ELF."))
            else:
                findings.append(_finding("CUOBJDUMP_UNAVAILABLE", cuobjdump_err))
                if host:
                    findings.append(_finding("IMAGE_INVENTORY_INCOMPLETE", "Cannot inventory host ELF."))
        else:
            metadata_source = "cuobjdump"
            # Only the CUDA ELF metadata preserves accelerated suffixes reliably.
            sections = re.split(r"\bsm\s*=\s*(\d+[af]?)\b", dump or "")
            for target, block in zip(sections[1::2], sections[2::2]):
                # CUDA STO_ENTRY (0x10) distinguishes kernels from device helpers.
                symbols = re.findall(r"(?m)^\s*\S+\s+\S+\s+\S+\s+0x[12]2\s+0x10\s+\S+\s+([\w$]+)$", block)
                entries = sorted(set(symbols or re.findall(
                    r"(?:^|\s)(?:\.text\.|Function\s*:\s*)([\w$]+)", block)))
                images.append(dict(kind="cubin", target="sm_" + target, entries=entries,
                                   origin=path.name, ptx_version=None))
            images.extend(_ptx_images(ptx or "", path.name, findings))
            for label, kind in (("ELF", "cubin"), ("PTX", "ptx")):
                count = len(re.findall(rf"(?m)^{label} file\s+\d+:", listing or ""))
                if count > sum(i["kind"] == kind for i in images):
                    findings.append(_finding("IMAGE_INVENTORY_INCOMPLETE", f"Missing {kind} metadata."))
            if host and listing is None:
                findings.append(_finding("IMAGE_INVENTORY_INCOMPLETE", "Cannot inventory host ELF."))
    if not images and not host and (elf["is_elf"] or suffix_l != ".cu"):
        findings.append(_finding("NO_CUDA_IMAGE", "No verifiable CUDA image."))
    return dict(images=images, host_isa=host, features=features, findings=findings, metadata_source=metadata_source)


def _hardware(value):
    profile = None
    arch = None
    if value:
        try:
            arch = _arch(value)
        except ValueError:
            profile = resolve_chip_profile(value)
            arch = profile.arch
    model = None
    if profile and profile.memory_type:
        model = ("unified_" if profile.unified_memory else "discrete_") + profile.memory_type.split()[0].lower()
    return dict(chip=profile.chip_id if profile else None, arch=arch, memory_model=model,
                **{k: getattr(profile, k, None) for k in
                   ("sm_count", "peak_dram_bw_gbs", "l2_cache_mib", "unified_memory")})


def compute_hardware_shifts(source_chip_or_arch, target_chip_or_arch, *, grid_ctas=None,
                            resident_ctas_per_sm_source=1, resident_ctas_per_sm_target=1,
                            dynamic_smem_bytes=0) -> dict:
    src, tgt = map(_hardware, (source_chip_or_arch, target_chip_or_arch))
    findings = []

    def ratio(key):
        return tgt[key] / src[key] if src[key] and tgt[key] else None

    bw, sm, l2 = map(ratio, ("peak_dram_bw_gbs", "sm_count", "l2_cache_mib"))
    ridge = sm / bw if sm and bw else None
    model = None
    if src["memory_model"] and tgt["memory_model"]:
        model = f"{src['memory_model']} -> {tgt['memory_model']}"
    if ridge and (ridge >= 1.4 or ridge <= 0.7):
        findings.append(_finding("ROOFLINE_REGIME_FLIP", f"Estimated ridge point changes by {ridge:.2f}x.", "WARN"))
    if l2 and l2 <= 0.5:
        findings.append(_finding("L2_WORKING_SET_CLIFF", f"Target L2 capacity is {l2:.2f}x source.", "WARN"))
    if tgt["unified_memory"]:
        bw_note = f" (~{tgt['peak_dram_bw_gbs']:g} GB/s)" if tgt.get("peak_dram_bw_gbs") else ""
        chip_note = f" on {tgt['chip']}" if tgt.get("chip") else ""
        findings.append(_finding("UNIFIED_MEMORY_CONTENTION",
            f"CPU, GPU and NIC share unified system memory bandwidth{bw_note}{chip_note}. Swap or reclaim invalidates timing.", "WARN"))
    wave = {"grid_ctas": grid_ctas}
    spec = ARCH_SPECS.get((tgt["arch"] or "").rstrip("af"))
    if type(dynamic_smem_bytes) is not int or dynamic_smem_bytes < 0 or (
            spec and dynamic_smem_bytes > spec.max_smem_per_block_bytes):
        findings.append(_finding("INFEASIBLE_LAUNCH_CONFIG", "Dynamic shared memory exceeds launch limits."))
        resident_ctas_per_sm_target = 0
    for side, hw, resident in (("source", src, resident_ctas_per_sm_source),
                               ("target", tgt, resident_ctas_per_sm_target)):
        waves = eff = None
        if type(resident) is not int or resident <= 0 or (
                grid_ctas is not None and (type(grid_ctas) is not int or grid_ctas <= 0)):
            if not any(f["code"] == "INFEASIBLE_LAUNCH_CONFIG" for f in findings):
                findings.append(_finding("INFEASIBLE_LAUNCH_CONFIG", "Grid and residency must be positive integers."))
        elif grid_ctas and hw["sm_count"]:
            capacity = hw["sm_count"] * resident
            waves = (grid_ctas + capacity - 1) // capacity
            eff = 100 * grid_ctas / (waves * capacity)
        wave[side + "_waves"], wave[side + "_eff_pct"] = waves, eff
    return dict(dram_bw_ratio=bw, sm_count_ratio=sm, ridge_point_multiplier=ridge,
                l2_capacity_ratio=l2, wave_quantization=wave, memory_model_shift=model, findings=findings)


def _chip(raw):
    return resolve_chip_profile(raw).chip_id


def binding_errors(host, chip, arch, *, expected_host_isa=None, expected_chip=None):
    """Check optional v3 bindings without requiring them in legacy records."""
    errors = []
    if (host is not None or expected_host_isa is not None) and (
            not normalize_host_isa(host) or expected_host_isa is not None and
            normalize_host_isa(host) != normalize_host_isa(expected_host_isa)):
        errors.append("HOST_ISA_MISMATCH: missing or conflicting host_isa")
    if chip is not None or expected_chip is not None:
        try:
            profile = resolve_chip_profile(chip)
            if profile.arch != _arch(arch).rstrip("af") or (
                    expected_chip is not None and profile.chip_id != _chip(expected_chip)):
                errors.append("CHIP_MISMATCH: conflicting chip or architecture")
        except ValueError:
            errors.append("CHIP_MISMATCH: unknown or missing chip")
    return errors


def verify_receipt_for_target(receipt, *, target_chip=None, target_arch=None,
                              target_host_isa=None, target_device_uuid=None) -> list[dict]:
    """Compare every redundant binding. This does not authenticate a receipt."""
    findings = []
    manifest = receipt.get("canonical_manifest")
    blocks = [b for b in (receipt, receipt.get("device"), receipt.get("target"),
                          manifest.get("device") if isinstance(manifest, dict) else None)
              if isinstance(b, dict)]
    for key, aliases, expected, normalize in (
        ("host_isa", ("observed_host_isa", "host_isa"), target_host_isa, normalize_host_isa),
        ("chip", ("observed_chip", "chip"), target_chip, _chip),
        ("arch", ("arch", "sm_arch", "observed_arch"), target_arch, _arch),
        ("device_uuid", ("observed_device_uuid", "device_uuid", "uuid"), target_device_uuid, str),
    ):
        values = [b[k] for b in blocks for k in aliases if k in b]
        if receipt.get("schema") == "cuda-xray-diff-receipt/3" and key != "arch":
            values.append(receipt.get("observed_" + key))
        if not values or any(not isinstance(v, str) or not v.strip() for v in [expected, *values]):
            findings.append(_finding("RECEIPT_TARGET_BINDING_MISSING", f"Missing receipt or target {key}."))
            continue
        try:
            if all(normalize(v) == normalize(expected) for v in values):
                continue
        except ValueError:
            pass
        findings.append(_finding("CROSS_ARCH_RECEIPT_REJECTED", f"Receipt {key} conflicts with target."))
    if target_chip and target_arch and binding_errors(None, target_chip, target_arch):
        findings.append(_finding("CROSS_ARCH_RECEIPT_REJECTED", "Target chip and architecture disagree."))
    return findings


def memory_pressure_error(sample, flush_mib=0):
    """Accept an affirmative boolean or a snapshot of interval deltas and headroom."""
    if sample is True:
        return None
    unavailable = "Memory pressure check failed or unavailable."
    if not isinstance(sample, dict) or sample.get("ok", True) is not True:
        return unavailable
    observed = "ok" in sample
    for key, value in sample.items():
        if key.replace("_", "").startswith(("swapin", "swapout", "pswpin", "pswpout", "reclaim", "oom")):
            if value is None:
                return unavailable
            if value:
                return f"{key} invalidates timing."
            observed = True
    for unit, scale in (("mib", 1), ("bytes", 1 << 20)):
        remaining = sample.get("cgroup_remaining_" + unit, sample.get("available_" + unit))
        if remaining is None:
            continue
        flush = sample.get("flush_" + unit, 0)
        workspace = sample.get("workspace_" + unit, 0)
        if any(type(n) not in (int, float) or not 0 <= n < float("inf") for n in (remaining, flush, workspace)):
            return unavailable
        if remaining < max(flush_mib * scale, flush) + workspace:
            return "Insufficient memory for the L2 flush and workspace."
        observed = True
    return None if observed else unavailable


def _incompatible(image, target):
    arch = image["target"]
    if arch == target:
        return None
    if arch.endswith("a"):
        # Architecture-accelerated artifacts (sm_120a, sm_121a) execute natively on the
        # matching base hardware compute capability (sm_120, sm_121), but never cross
        # minor architectures (sm_120a -> sm_121/sm_121a) or family targets (sm_120f).
        if target == arch[:-1]:
            return None
        return "ARCH_ACCEL_INCOMPATIBLE"
    if arch == "sm_120f":
        if image["kind"] == "ptx" and target.startswith(("sm_120", "sm_121")):
            return None
        return "FAMILY_PROVENANCE_UNVERIFIED"
    if arch == "sm_121" and target.startswith("sm_120"):
        return "ARCH_DOWNGRADE_INCOMPATIBLE"
    if arch == "sm_120" and target.startswith("sm_121"):
        return None if image["kind"] == "ptx" else "CUBIN_MINOR_MISMATCH_RECOMPILE"
    if arch == target.rstrip("af"):
        return None
    return "ARCH_INCOMPATIBLE"


def _coverage(images, entry, target, findings):
    all_entries = sorted({s for image in images for s in image["entries"]})
    if entry:
        resolved, err_code, matched = resolve_entry_symbol(all_entries, entry)
        if err_code == "AMBIGUOUS_ENTRY":
            preview = ", ".join(matched[:5])
            findings.append(_finding(
                "AMBIGUOUS_ENTRY",
                f"Entry {entry!r} ambiguously matched {len(matched)} symbols ({preview}); specify an exact symbol.",
            ))
            return
        if err_code == "ENTRY_NOT_FOUND" or resolved is None:
            findings.append(_finding("ENTRY_NOT_FOUND", f"No image defines {entry}."))
            return
        symbols = [resolved]
    else:
        symbols = all_entries or [None]
    for symbol in symbols:
        candidates = [i for i in images if symbol is None or symbol in i["entries"]]
        if not candidates:
            findings.append(_finding("ENTRY_NOT_FOUND", f"No image defines {symbol}."))
            continue
        reasons = {_incompatible(i, target) for i in candidates}
        if None in reasons:
            if "CUBIN_MINOR_MISMATCH_RECOMPILE" in reasons:
                findings.append(_finding("CUBIN_MINOR_MISMATCH_RECOMPILE",
                    f"{symbol}: rebuild for {target} before certifying native timing.", "WARN"))
            continue
        for reason in sorted(reasons):
            findings.append(_finding(reason, f"No compatible image for {symbol or 'artifact'} on {target}. "
                                     f"Rebuild native code for {target}."))


def _payload(value):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _default_read_sys_file(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _default_list_sys_dir(path: str) -> list[str] | None:
    try:
        p = Path(path)
        if not p.is_dir():
            return None
        return sorted(entry.name for entry in p.iterdir())
    except OSError:
        return None


def _parse_cpu_list_spec(raw: str) -> list[int]:
    cpus: set[int] = set()
    for part in str(raw or "").strip().split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            bounds = tok.split("-", 1)
            if bounds[0].strip().isdigit() and bounds[1].strip().isdigit():
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if 0 <= lo <= hi <= 4096:
                    cpus.update(range(lo, hi + 1))
        elif tok.isdigit():
            cpus.add(int(tok))
    return sorted(cpus)


def _parse_cache_size_kib(raw: str | None) -> int | None:
    s = str(raw or "").strip().upper()
    if not s:
        return None
    m = re.fullmatch(r"(\d+)\s*([KMG])?B?", s)
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2) or ""
    if unit == "M":
        return val * 1024
    if unit == "G":
        return val * 1024 * 1024
    if unit == "K":
        return val
    return max(0, val // 1024)


def _is_zero_throttle_reason(raw: Any) -> bool:
    if raw is None or isinstance(raw, bool):
        return False
    if isinstance(raw, int):
        return raw == 0
    s = str(raw).strip().lower()
    if not s or s in ("n/a", "[n/a]", "unknown", "[not supported]", "not supported"):
        return False
    if s in ("none", "not active", "0"):
        return True
    if re.fullmatch(r"0x0+", s):
        return True
    return False


def inspect_host_uma_diagnostics(
    *,
    read_file_fn: Callable[[str], str | None] | None = None,
    list_dir_fn: Callable[[str], list[str] | None] | None = None,
    run_fn: Callable[[Sequence[str]], Any] | None = None,
    page_size_fn: Callable[[], int | None] | None = None,
    env: Mapping[str, str] | None = None,
    host_isa: str | None = None,
    gpu_clock_samples: Sequence[Mapping[str, Any]] | None = None,
    adjtimex_status: int | None = None,
    probe_nvidia_smi: bool = False,
) -> dict[str, Any]:
    """Read-only, injectable host CPU/L3, 64 KiB UVM/buddyinfo, clock-latch, and RTC-sync diagnostics.

    Gracefully records missing sysfs/procfs paths in ``unavailable_fields`` without failing closed.
    """
    reader = read_file_fn or _default_read_sys_file
    lister = list_dir_fn or _default_list_sys_dir
    env_map = env if env is not None else os.environ
    eff_isa = normalize_host_isa(host_isa if host_isa is not None else platform.machine())

    findings: list[dict[str, Any]] = []
    unavailable_fields: list[str] = []

    # 1. Heterogeneous CPU capacity & shared L3 cluster topology
    cpu_base = "/sys/devices/system/cpu"
    cpu_entries = lister(cpu_base)
    cpu_capacities: dict[int, int] = {}
    l3_cluster_map: dict[tuple[int, ...], int | None] = {}
    if cpu_entries:
        cpu_ids: list[int] = []
        for name in cpu_entries:
            m_cpu = re.fullmatch(r"cpu(\d+)", str(name))
            if m_cpu:
                cpu_ids.append(int(m_cpu.group(1)))
        for cid in sorted(cpu_ids):
            cap_raw = reader(f"{cpu_base}/cpu{cid}/cpu_capacity")
            if cap_raw is not None and cap_raw.strip().isdigit():
                cpu_capacities[cid] = int(cap_raw.strip())
            shared_raw = reader(f"{cpu_base}/cpu{cid}/cache/index3/shared_cpu_list")
            if shared_raw is not None and shared_raw.strip():
                members = tuple(_parse_cpu_list_spec(shared_raw))
                if members:
                    size_kib = _parse_cache_size_kib(reader(f"{cpu_base}/cpu{cid}/cache/index3/size"))
                    if members not in l3_cluster_map or (l3_cluster_map[members] is None and size_kib is not None):
                        l3_cluster_map[members] = size_kib
    else:
        unavailable_fields.append("cpu_topology.sysfs_cpu")

    if not cpu_capacities:
        unavailable_fields.append("cpu_topology.cpu_capacity")
    if not l3_cluster_map:
        unavailable_fields.append("cpu_topology.l3_clusters")

    l3_clusters: list[dict[str, Any]] = []
    for members, size_kib in sorted(l3_cluster_map.items()):
        caps = [cpu_capacities[c] for c in members if c in cpu_capacities]
        l3_clusters.append({
            "cpus": list(members),
            "l3_size_kib": size_kib,
            "l3_size_mib": round(size_kib / 1024.0, 2) if size_kib is not None else None,
            "min_capacity": min(caps) if caps else None,
            "max_capacity": max(caps) if caps else None,
        })

    heterogeneous_capacity = len(set(cpu_capacities.values())) > 1
    distinct_l3_sizes = {c["l3_size_kib"] for c in l3_clusters if c["l3_size_kib"] is not None}
    asymmetric_l3 = len(distinct_l3_sizes) > 1
    if heterogeneous_capacity or asymmetric_l3:
        sev = "WARN" if asymmetric_l3 else "INFO"
        findings.append(_finding(
            "HETEROGENEOUS_CPU_L3_TOPOLOGY",
            (
                f"Detected heterogeneous CPU/L3 topology (distinct_capacities={sorted(set(cpu_capacities.values()))}, "
                f"l3_clusters={len(l3_clusters)}, asymmetric_l3={asymmetric_l3}). Pin latency-sensitive workers, IPC, "
                "and RDMA proxies within the larger shared L3 cluster and isolate background/progress threads to avoid asymmetric L3 starvation."
            ),
            sev,
        ))

    # 2. Linux 64 KiB page size, UVM leaf packing, /proc/buddyinfo Order-13 free share, expandable_segments
    page_size: int | None = None
    if page_size_fn is not None:
        page_size = page_size_fn()
    else:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            page_size = None
    if page_size is None:
        unavailable_fields.append("uma_memory.page_size_bytes")

    uvm_leaf_raw = reader("/sys/module/nvidia_uvm/parameters/uvm_pack_sysmem_leaf_tables")
    uvm_pack_leaf: bool | None = None
    if uvm_leaf_raw is not None:
        s_uvm = uvm_leaf_raw.strip().lower()
        if s_uvm in ("y", "1", "true", "yes"):
            uvm_pack_leaf = True
        elif s_uvm in ("n", "0", "false", "no"):
            uvm_pack_leaf = False
    if uvm_pack_leaf is None:
        unavailable_fields.append("uma_memory.uvm_pack_sysmem_leaf_tables")

    buddy_raw = reader("/proc/buddyinfo")
    order_totals: list[int] = []
    order13_blocks: int | None = None
    order13_free_ratio: float | None = None
    order13_free_share_pct: float | None = None
    if buddy_raw is not None:
        for line in buddy_raw.splitlines():
            m_b = re.match(r"^\s*Node\s+\d+,\s+zone\s+\S+\s+(.*)$", line)
            if not m_b:
                continue
            nums = [int(tok) for tok in m_b.group(1).split() if tok.isdigit()]
            if not nums:
                continue
            if len(nums) > len(order_totals):
                order_totals.extend([0] * (len(nums) - len(order_totals)))
            for idx, cnt in enumerate(nums):
                order_totals[idx] += cnt
        if order_totals and page_size and page_size > 0:
            total_buddy_bytes = sum(cnt * (page_size << order) for order, cnt in enumerate(order_totals))
            if len(order_totals) > 13:
                order13_blocks = order_totals[13]
                if total_buddy_bytes > 0:
                    o13_bytes = order13_blocks * (page_size << 13)
                    order13_free_ratio = o13_bytes / float(total_buddy_bytes)
                    order13_free_share_pct = round(100.0 * order13_free_ratio, 2)
    else:
        unavailable_fields.append("uma_memory.buddyinfo")

    if page_size == 65536 and order13_free_ratio is not None and order13_free_ratio < 0.50:
        findings.append(_finding(
            "O13_FRAGMENTATION_WARNING",
            (
                f"64 KiB page host reports only {order13_free_share_pct:.2f}% of buddyinfo free memory in "
                f"Order-13 (512 MiB) contiguous blocks ({order13_blocks} blocks; threshold >= 50%). "
                "Memory fragmentation can degrade unified-memory DRAM bandwidth (~7-9%); reboot or reclaim before timing."
            ),
            "WARN",
        ))

    alloc_conf = str(env_map.get("PYTORCH_CUDA_ALLOC_CONF") or env_map.get("PYTORCH_ALLOC_CONF") or "").strip()
    expandable_segments_on = bool(re.search(r"\bexpandable_segments\s*:\s*true\b", alloc_conf, re.IGNORECASE))
    if page_size == 65536 and uvm_pack_leaf is True and expandable_segments_on:
        findings.append(_finding(
            "UVM_LEAF_PACKING_EXPANDABLE_SEGMENTS_WARNING",
            (
                "Detected `expandable_segments:True` alongside `uvm_pack_sysmem_leaf_tables=Y` on a 64 KiB UVM host. "
                "VMM expandable segments can conflict with 64 KiB leaf-table packing and contiguous weight arenas; "
                "prefer native `cudaMalloc` when UVM leaf-table packing is enabled."
            ),
            "WARN",
        ))

    # 3. Thermal / EC SM clock-latch check (SM clock < 1,000 MHz at P0 with zero reported throttle reason)
    parsed_clock_samples: list[dict[str, Any]] = []
    if gpu_clock_samples is not None:
        for idx_s, item in enumerate(gpu_clock_samples):
            if not isinstance(item, Mapping):
                continue
            sm_raw = item.get("sm_clock_mhz", item.get("clock_sm_mhz"))
            sm_val = float(sm_raw) if isinstance(sm_raw, (int, float)) and not isinstance(sm_raw, bool) and math.isfinite(float(sm_raw)) else None
            parsed_clock_samples.append({
                "index": item.get("index", idx_s),
                "name": item.get("name"),
                "pstate": str(item.get("pstate") or "").strip().upper() or None,
                "sm_clock_mhz": sm_val,
                "throttle_reasons": item.get("throttle_reasons", item.get("clocks_event_reasons")),
            })
    elif probe_nvidia_smi or run_fn is not None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,pstate,clocks.current.sm,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ]
        try:
            res = run_fn(cmd) if run_fn is not None else subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
            if isinstance(res, tuple):
                rc_smi, out_smi = int(res[0]), str(res[1] or "")
            else:
                rc_smi, out_smi = int(getattr(res, "returncode", 1)), str(getattr(res, "stdout", "") or "")
            if rc_smi == 0 and out_smi.strip():
                for line in out_smi.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 5:
                        continue
                    try:
                        sm_mhz = float(parts[3])
                    except ValueError:
                        sm_mhz = None
                    parsed_clock_samples.append({
                        "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                        "name": parts[1] or None,
                        "pstate": parts[2].upper() or None,
                        "sm_clock_mhz": sm_mhz,
                        "throttle_reasons": parts[4],
                    })
            else:
                unavailable_fields.append("clock_latch.nvidia_smi")
        except (OSError, subprocess.SubprocessError):
            unavailable_fields.append("clock_latch.nvidia_smi")
    else:
        unavailable_fields.append("clock_latch.gpu_clock_samples")

    clock_latch_suspected = False
    for sample in parsed_clock_samples:
        pstate = sample.get("pstate")
        sm_mhz = sample.get("sm_clock_mhz")
        t_reason = sample.get("throttle_reasons")
        if pstate == "P0" and sm_mhz is not None and 0.0 < sm_mhz < 1000.0 and _is_zero_throttle_reason(t_reason):
            clock_latch_suspected = True
            findings.append(_finding(
                "SM_CLOCK_LATCH_SUSPECTED",
                (
                    f"GPU {sample.get('index')} reports SM clock {sm_mhz:g} MHz (< 1,000 MHz) while at P0 with "
                    f"zero reported throttle reason ({t_reason!r}). Suspect firmware/EC power-limit clock latch; "
                    "verify power limit and SoC EC health (on affected ARM SoCs, full AC power removal may be required)."
                ),
                "WARN",
            ))

    # 4. Optional read-only STA_UNSYNC / RTC-sync check (EC mailbox contention risk on ARM SoCs)
    sta_unsync: bool | None = None
    chrony_rtcsync_enabled: bool | None = None
    if adjtimex_status is not None and isinstance(adjtimex_status, int) and not isinstance(adjtimex_status, bool):
        sta_unsync = bool(adjtimex_status & STA_UNSYNC_BIT)
    else:
        unavailable_fields.append("rtc_sync.adjtimex_status")

    for chrony_path in ("/etc/chrony/chrony.conf", "/etc/chrony.conf"):
        c_raw = reader(chrony_path)
        if c_raw is not None:
            has_rtcsync = any(
                re.match(r"^\s*rtcsync\b", ln)
                for ln in c_raw.splitlines()
            )
            chrony_rtcsync_enabled = has_rtcsync
            break
    if chrony_rtcsync_enabled is None:
        unavailable_fields.append("rtc_sync.chrony_conf")

    is_arm_platform = eff_isa in ("aarch64", "arm64")
    rtc_sync_risk = is_arm_platform and ((sta_unsync is False) or (chrony_rtcsync_enabled is True))
    if rtc_sync_risk:
        findings.append(_finding(
            "RTC_SYSTOHC_EC_MAILBOX_RISK",
            (
                f"Kernel RTC sync appears active (sta_unsync={sta_unsync}, chrony_rtcsync={chrony_rtcsync_enabled}, "
                f"host_isa={eff_isa}). Periodic kernel RTC writes (CONFIG_RTC_SYSTOHC / rtcsync) can contend with "
                "ARM SoC EC thermal/power mailboxes and induce silent clock latches; disable `rtcsync` so `STA_UNSYNC` stays set."
            ),
            "WARN",
        ))

    return {
        "schema": HOST_UMA_DIAGNOSTICS_SCHEMA,
        "ok": True,
        "host_isa": eff_isa,
        "cpu_topology": {
            "cpu_count_with_capacity": len(cpu_capacities),
            "heterogeneous_capacity": heterogeneous_capacity,
            "asymmetric_l3_clusters": asymmetric_l3,
            "l3_clusters": l3_clusters,
        },
        "uma_memory": {
            "page_size_bytes": page_size,
            "is_64k_page_kernel": (page_size == 65536) if page_size is not None else None,
            "uvm_pack_sysmem_leaf_tables": uvm_pack_leaf,
            "order13_free_blocks": order13_blocks,
            "order13_free_share_pct": order13_free_share_pct,
            "expandable_segments_enabled": expandable_segments_on,
        },
        "clock_latch": {
            "samples": parsed_clock_samples,
            "sm_clock_latch_suspected": clock_latch_suspected,
        },
        "rtc_sync": {
            "sta_unsync": sta_unsync,
            "chrony_rtcsync_enabled": chrony_rtcsync_enabled,
            "rtc_systohc_ec_mailbox_risk": rtc_sync_risk,
        },
        "findings": findings,
        "unavailable_fields": sorted(set(unavailable_fields)),
    }


def check_arch_portability(*, input_path=None, entry=None, analyze_json=None, receipt_json=None,
                           source_chip=None, source_arch=None, source_host_isa=None,
                           target_chip=None, target_arch=None, target_host_isa=None,
                           target_device_uuid=None, grid_ctas=None, resident_ctas_per_sm=None,
                           dynamic_smem_bytes=None, mem_pressure=None, host_diagnostics=None,
                           fallback_ptx_path=None, fallback_cu_path=None,
                           cuobjdump_path=None, run_fn=None,
                           ptxas_diff=False, ptxas_13_0=None, ptxas_13_1=None,
                           ptxas_log_13_0=None, ptxas_log_13_1=None,
                           block_threads=256) -> dict:
    analysis = _payload(analyze_json) if analyze_json is not None else {}
    source_arch = source_arch or analysis.get("arch")
    src = _hardware(source_chip or source_arch)
    tgt = _hardware(target_chip or target_arch)
    findings = []
    for side, arch, host in ((src, source_arch, source_host_isa), (tgt, target_arch, target_host_isa)):
        side["host_isa"] = normalize_host_isa(host)
        if arch:
            side["arch"] = _arch(arch)
        if binding_errors(None, side["chip"], side["arch"]):
            findings.append(_finding("CHIP_MISMATCH", "Chip conflicts with requested architecture."))
    tgt["device_uuid"] = target_device_uuid
    resident = 1 if resident_ctas_per_sm is None else resident_ctas_per_sm
    eff_smem = dynamic_smem_bytes if dynamic_smem_bytes is not None else analysis.get("dynamic_smem_bytes", 0)
    shifts = compute_hardware_shifts(source_chip or source_arch, target_chip or target_arch,
        grid_ctas=grid_ctas, resident_ctas_per_sm_source=resident, resident_ctas_per_sm_target=resident,
        dynamic_smem_bytes=eff_smem)
    findings.extend(shifts.pop("findings"))
    images = []
    if analysis.get("ok") is False:
        findings.append(_finding("ANALYSIS_FAILED", "Source analysis failed."))
    metadata_source = "none"
    if input_path is not None:
        artifact = inspect_cuda_artifact(
            input_path,
            run_fn=run_fn,
            fallback_ptx_path=fallback_ptx_path,
            fallback_cu_path=fallback_cu_path,
            fallback_arch=tgt["arch"] or src["arch"],
            cuobjdump_path=cuobjdump_path,
        )
        metadata_source = str(artifact.get("metadata_source") or "none")
        images = artifact["images"]
        findings.extend(artifact["findings"])
        if artifact["host_isa"]:
            if src["host_isa"] and src["host_isa"] != artifact["host_isa"]:
                findings.append(_finding("HOST_ISA_MISMATCH", "Source declaration conflicts with host ELF."))
            src["host_isa"] = artifact["host_isa"]
        if "x86_intrinsics" in artifact["features"] and tgt["host_isa"] == "aarch64":
            findings.append(_finding("HOST_ISA_MISMATCH", "Port x86 intrinsics before building for Arm."))
        if "tcgen05" in artifact["features"] and (tgt["arch"] or "").startswith("sm_12"):
            findings.append(_finding("ARCH_INCOMPATIBLE", "Check tcgen05 use before targeting CC 12.x."))
        if src["arch"] == "sm_120f" and any(i["kind"] == "cubin" and i["target"] == "sm_120" for i in images):
            findings.append(_finding("FAMILY_PROVENANCE_UNVERIFIED", "Cannot infer family support from base cubin."))
        if not src["arch"] and len({i["target"] for i in images}) == 1:
            src["arch"] = images[0]["target"]
    elif analysis:
        for kernel in analysis.get("kernels", []):
            arch = kernel.get("arch") or src["arch"]
            kname = kernel.get("kernel") or kernel.get("name")
            if arch and kname:
                images.append(dict(kind="ptx" if analysis.get("input_kind") == "ptx" else "cubin",
                                   target=_arch(arch), entries=[kname],
                                   origin="analysis", ptx_version=None))
    if not tgt["arch"] and not tgt["host_isa"]:
        findings.append(_finding("TARGET_MISSING", "Specify a target chip, architecture or host ISA."))
    if images or entry:
        if tgt["arch"]:
            _coverage(images, entry, tgt["arch"], findings)
        else:
            findings.append(_finding("TARGET_ARCH_MISSING", "CUDA image coverage needs a target architecture."))
    if src["host_isa"] and tgt["host_isa"] and src["host_isa"] != tgt["host_isa"]:
        findings.append(_finding("HOST_ISA_MISMATCH", "Rebuild host binaries and plugins for the target ISA."))
    if receipt_json is not None:
        findings.extend(verify_receipt_for_target(_payload(receipt_json), target_chip=tgt["chip"],
            target_arch=tgt["arch"], target_host_isa=tgt["host_isa"], target_device_uuid=target_device_uuid))
    if mem_pressure is not None:
        error = memory_pressure_error(mem_pressure)
        if error:
            findings.append(_finding("UNIFIED_MEMORY_PRESSURE", error))
    host_diag_report = None
    if host_diagnostics is True:
        host_diag_report = inspect_host_uma_diagnostics(host_isa=tgt["host_isa"])
    elif isinstance(host_diagnostics, dict):
        host_diag_report = host_diagnostics
    if host_diag_report is not None:
        findings.extend(host_diag_report.get("findings") or [])
    ptxas_diff_report = None
    want_ptxas_diff = bool(
        ptxas_diff
        or ptxas_13_0 is not None
        or ptxas_13_1 is not None
        or ptxas_log_13_0 is not None
        or ptxas_log_13_1 is not None
    )
    if want_ptxas_diff:
        diff_arch = tgt["arch"] or src["arch"] or "sm_121a"
        eff_dyn_smem = int(eff_smem) if isinstance(eff_smem, int) and eff_smem >= 0 else 0
        if ptxas_log_13_0 is not None or ptxas_log_13_1 is not None:
            if ptxas_log_13_0 is None or ptxas_log_13_1 is None:
                findings.append(_finding(
                    "PTXAS_DIFF_INCOMPLETE_LOGS",
                    "Both ptxas_log_13_0 and ptxas_log_13_1 are required for dual-ptxas verbose log diff.",
                ))
            else:
                txt_a = Path(ptxas_log_13_0).read_text(encoding="utf-8", errors="replace") if Path(str(ptxas_log_13_0)).is_file() else str(ptxas_log_13_0)
                txt_b = Path(ptxas_log_13_1).read_text(encoding="utf-8", errors="replace") if Path(str(ptxas_log_13_1)).is_file() else str(ptxas_log_13_1)
                ptxas_diff_report = diff_ptxas_logs(
                    txt_a,
                    txt_b,
                    arch=diff_arch,
                    label_a="cuda-13.0",
                    label_b="cuda-13.1",
                    block_threads=int(block_threads),
                    dynamic_smem_bytes=eff_dyn_smem,
                    entry=entry,
                )
        elif input_path is not None and Path(input_path).suffix.lower() in (".ptx", ".cu"):
            ptxas_diff_report = diff_ptxas_toolchains(
                input_path,
                arch=diff_arch,
                ptxas_a=ptxas_13_0,
                ptxas_b=ptxas_13_1,
                block_threads=int(block_threads),
                dynamic_smem_bytes=eff_dyn_smem,
                entry=entry,
                run_fn=run_fn,
            )
        else:
            findings.append(_finding(
                "PTXAS_DIFF_INPUT_REQUIRED",
                "Dual-ptxas diff requires a .ptx/.cu --input or both --ptxas-log-13-0 and --ptxas-log-13-1.",
            ))
        if ptxas_diff_report is not None:
            for clue in ptxas_diff_report.get("spill_clues") or []:
                findings.append(_finding(
                    str(clue.get("code") or "PTXAS_SPILL_CLUE_DIVERGENCE"),
                    str(clue.get("message") or "Unconfirmed dual-ptxas spill clue; verify via SASS or ncu."),
                    "WARN",
                ))
            for reg in ptxas_diff_report.get("regressions") or []:
                sev = "ERROR" if reg.get("code") in ("REGISTER_CLIFF_REGRESSION", "OCCUPANCY_REGRESSION", "KERNEL_SET_MISMATCH") else "WARN"
                findings.append(_finding(
                    str(reg.get("code") or "PTXAS_REGRESSION"),
                    str(reg.get("message") or "Dual-ptxas resource regression detected."),
                    sev,
                ))
            if ptxas_diff_report.get("verdict") == "INCONCLUSIVE":
                for f_item in ptxas_diff_report.get("findings") or []:
                    findings.append(_finding(
                        str(f_item.get("code") or "PTXAS_DIFF_INCONCLUSIVE"),
                        str(f_item.get("message") or "Dual-ptxas diff was inconclusive."),
                        "ERROR",
                    ))
    errors = [f["message"] for f in findings if f["severity"] == "ERROR"]
    unavailable = [f"{name}.{key}" for name, obj in (("source", src), ("target", tgt),
                   ("shifts", shifts), ("shifts.wave_quantization", shifts["wave_quantization"]))
                   for key, value in obj.items() if value is None]
    changed = any(src[k] != tgt[k] for k in src) or target_device_uuid is not None
    out = dict(schema=ARCH_CHECK_SCHEMA, ok=not errors, portable=not errors,
               verdict="PORTABLE" if not errors else "NOT_PORTABLE",
               exit_code=2 if errors else 0, runtime_verified=False,
               metadata_source=metadata_source,
               requires_target_reverification=bool(errors or changed or input_path or analysis),
               source=src, target=tgt, images=images, shifts=shifts, findings=findings,
               unavailable_fields=unavailable, errors=errors)
    if host_diag_report is not None:
        out["host_diagnostics"] = host_diag_report
    if ptxas_diff_report is not None:
        out["ptxas_diff"] = ptxas_diff_report
    return out
