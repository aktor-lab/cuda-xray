"""Offline CUDA image coverage, hardware shifts and receipt target checks."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from .chip_profiles import ARCH_SPECS, normalize_arch, resolve_chip_profile

ARCH_CHECK_SCHEMA = "cuda-xray-arch-check/1"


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


def _uncomment(text):
    return re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)


def _ptx_images(text, origin, findings):
    images = []
    for block in re.split(r"(?m)(?=^[ \t]*\.version\b)", _uncomment(text)):
        targets = re.findall(r"\.target\s+(sm_\d+[af]?)\b", block)
        version = re.search(r"\.version\s+(\d+\.\d+)\b", block)
        if not targets and not version:
            continue
        if len(targets) != 1 or not version or (
                targets[0].startswith("sm_12") and version[1] not in ("8.7", "8.8", "9.0", "9.1")):
            findings.append(_finding("PTX_METADATA_UNVERIFIED", "Missing or unsupported PTX target/version."))
            continue
        entries = sorted(set(re.findall(r"\.entry\s+([\w$]+)", block)))
        images.append(dict(kind="ptx", target=targets[0], ptx_version=version[1],
                           entries=entries, origin=origin))
        if targets[0] == "sm_120f":
            findings.append(_finding("FAMILY_PTX_DETECTED",
                "sm_120f family PTX requires verified build provenance and CUDA 13.1+ "
                "driver/toolkit support. Rebuild native cubins for certified timing.", "WARN"))
    return images


def _dump(path, flags, run_fn):
    command = ["cuobjdump", *flags, str(path.resolve())]
    result = (run_fn(command) if run_fn else
              subprocess.run(command, capture_output=True, text=True, timeout=60))
    if isinstance(result, tuple):
        rc, output, stderr = result
    else:
        rc, output, stderr = result.returncode, result.stdout, result.stderr
    if rc and "does not contain device code" in (stderr or ""):
        return ""
    return output if rc == 0 else None


def inspect_cuda_artifact(path, *, run_fn=None) -> dict:
    path = Path(path)
    elf = inspect_host_elf(path)
    findings, images, features = [], [], []
    host = elf["host_isa"] if elf["e_machine"] != 190 else None
    if elf["is_elf"] and not elf["ok"]:
        findings.append(_finding("HOST_ELF_UNVERIFIED", "Unsupported or truncated ELF header."))
    elif not elf["is_elf"] and path.suffix == ".cu":
        source = _uncomment(path.read_text())
        patterns = {"sm_120a": "sm_120a", "sm_121a": "sm_121a", "tcgen05": "tcgen05",
                    "nvfp4": r"nvfp4|mxf4nvf4|block_scale|kind::mxf4", "x86_intrinsics": r"immintrin\.h|__rdtsc",
                    "native_flags": "-march=native"}
        features = [name for name, pattern in patterns.items() if re.search(pattern, source, re.I)]
        findings.append(_finding("SOURCE_REBUILD_REQUIRED",
            "Compile and inspect native images. Source indicators: " + ", ".join(features), "WARN"))
    elif not elf["is_elf"] and path.suffix == ".ptx":
        images = _ptx_images(path.read_text(), path.name, findings)
    else:
        try:
            listing = _dump(path, ["-lelf", "-lptx"], run_fn)
            dump = _dump(path, ["--dump-elf"], run_fn)
            ptx = _dump(path, ["-ptx"], run_fn)
        except (OSError, subprocess.SubprocessError) as exc:
            listing = dump = ptx = None
            findings.append(_finding("CUOBJDUMP_UNAVAILABLE", str(exc)))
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
    if not images and not host and (elf["is_elf"] or path.suffix != ".cu"):
        findings.append(_finding("NO_CUDA_IMAGE", "No verifiable CUDA image."))
    return dict(images=images, host_isa=host, features=features, findings=findings)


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
        findings.append(_finding("UNIFIED_MEMORY_CONTENTION",
            "CPU, GPU and NIC share 273 GB/s LPDDR5X on GB10. Swap or reclaim invalidates timing.", "WARN"))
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
    symbols = [entry] if entry else sorted({s for image in images for s in image["entries"]})
    if not symbols:
        symbols = [None]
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


def check_arch_portability(*, input_path=None, entry=None, analyze_json=None, receipt_json=None,
                           source_chip=None, source_arch=None, source_host_isa=None,
                           target_chip=None, target_arch=None, target_host_isa=None,
                           target_device_uuid=None, grid_ctas=None, resident_ctas_per_sm=None,
                           dynamic_smem_bytes=None, mem_pressure=None, run_fn=None) -> dict:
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
    if input_path is not None:
        artifact = inspect_cuda_artifact(input_path, run_fn=run_fn)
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
    errors = [f["message"] for f in findings if f["severity"] == "ERROR"]
    unavailable = [f"{name}.{key}" for name, obj in (("source", src), ("target", tgt),
                   ("shifts", shifts), ("shifts.wave_quantization", shifts["wave_quantization"]))
                   for key, value in obj.items() if value is None]
    changed = any(src[k] != tgt[k] for k in src) or target_device_uuid is not None
    return dict(schema=ARCH_CHECK_SCHEMA, ok=not errors, portable=not errors,
                exit_code=2 if errors else 0, runtime_verified=False,
                requires_target_reverification=bool(errors or changed or input_path or analysis),
                source=src, target=tgt, images=images, shifts=shifts, findings=findings,
                unavailable_fields=unavailable, errors=errors)
