"""Offline Kernel Vault CLI and index builder (`cuda-xray vault`).

Seeds read-only from:
  1. Local `experience.jsonl` (measured GPU optimization receipts)
  2. Rosetta Stone cross-engine transfer matrix + draft patches
  3. CUDA Evo Factory top-15 GPU race manifests (`sm_120a` and `sm_121a`)

Writes a deterministic, sanitized offline index JSON committed into the package
so `vault list`, `vault match`, and `vault show` work 100% offline with zero GPU
usage and zero reliance on live run directories.

100% CPU-only (`CUDA_VISIBLE_DEVICES=""`). Pure Python stdlib.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .chip_profiles import base_arch, normalize_arch

VAULT_INDEX_SCHEMA = "cuda-xray-vault-index/1"
VAULT_RESULT_SCHEMA = "cuda-xray-vault/1"

VALID_ENGINES: tuple[str, ...] = ("hyperflare", "basalt", "tensorfold")
VALID_STATUSES: tuple[str, ...] = ("measured_gpu", "cpu_verified_only")
VALID_SOURCE_KINDS: tuple[str, ...] = (
    "experience_jsonl",
    "rosetta_stone",
    "cuda_evo_factory",
)

CUDA_131_VS_GB10_130_SPILL_WARNING = (
    "CUDA 13.1 vs GB10 CUDA 13.0 register-spill trap: x86_64 sm_120a host CUDA 13.1 static "
    "ptxas counts can report 0 spills where DGX Spark GB10 CUDA 13.0 spills 4-32 B at "
    "tight register cliffs (~>=72 regs or aggressive __launch_bounds__); confirm ptxas -v "
    "on Spark CUDA 13.0 before live sm_121a deployment."
)

RTX_TILED4_GB10_ANTI_PATTERN = (
    "Never port RTX 32-bit tiled4 (sm_120a M_TILE=4 / 188-SM layout) verbatim to GB10 "
    "(sm_121a); use GB10-specific 256-bit v8.u32 streaming, 3-kt register-lifetime "
    "reduction, or M_TILE=80 cp.async K_CHUNK=4 with 48-SM wave alignment instead."
)

# Sanitize any user home paths before writing committed offline artifacts.
_HOME_PATH_RE = re.compile(r"/" + r"home/[A-Za-z0-9._-]+(?=/|$)")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_NON_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Canonical op tag aliases for forgiving, deterministic `--ops <csv>` matching.
_OP_ALIASES: dict[str, tuple[str, ...]] = {
    "attn": ("attention",),
    "attention": ("attention",),
    "flashmla": ("flashmla", "mla", "attention"),
    "flash_mla": ("flashmla", "mla", "attention"),
    "mla": ("mla", "attention"),
    "gqa": ("gqa", "attention"),
    "mqa": ("mqa", "attention"),
    "swa": ("swa", "attention"),
    "dsa": ("sparse_attention", "attention"),
    "sparse_attention": ("sparse_attention", "attention"),
    "kv": ("kv_cache",),
    "kv_cache": ("kv_cache",),
    "kvcache": ("kv_cache",),
    "moe": ("moe",),
    "latentmoe": ("moe", "latent_moe"),
    "latent_moe": ("moe", "latent_moe"),
    "gemm": ("gemm",),
    "gemv": ("gemv",),
    "linear": ("gemm", "gemv"),
    "mlp": ("gemm", "gemv"),
    "exl3": ("exl3", "quant"),
    "nvfp4": ("nvfp4", "fp4", "quant"),
    "mxfp4": ("mxfp4", "fp4", "quant"),
    "fp4": ("fp4", "quant"),
    "mxfp8": ("mxfp8", "fp8", "quant"),
    "fp8": ("fp8", "quant"),
    "fitq": ("fitq", "quant"),
    "int8": ("int8", "quant"),
    "imma": ("imma", "int8", "tensor_core"),
    "u8_imma": ("imma", "int8", "tensor_core"),
    "quant": ("quant",),
    "dequant": ("dequant", "quant"),
    "rmsnorm": ("rmsnorm", "norm"),
    "layernorm": ("norm",),
    "norm": ("norm", "rmsnorm"),
    "swiglu": ("swiglu", "epilogue"),
    "fwht": ("fwht", "hadamard"),
    "hadamard": ("fwht", "hadamard"),
    "rope": ("rope",),
    "ihc": ("ihc", "megakernel", "fusion"),
    "hc": ("ihc", "megakernel", "fusion"),
    "sandwich": ("sandwich", "megakernel", "fusion"),
    "megakernel": ("megakernel", "fusion"),
    "mega": ("megakernel", "fusion"),
    "fusion": ("fusion",),
    "fused": ("fusion",),
    "epilogue": ("epilogue", "fusion"),
    "pdl": ("pdl",),
    "griddepcontrol": ("pdl",),
    "cuda_graph": ("cuda_graph",),
    "cudagraph": ("cuda_graph",),
    "graph": ("cuda_graph",),
    "splitk": ("split_k",),
    "split_k": ("split_k",),
    "tma": ("tma",),
    "mbarrier": ("mbarrier",),
    "v8": ("v8_u32",),
    "v8_u32": ("v8_u32",),
    "tiled4": ("tiled4", "moe"),
    "dp4a": ("dp4a",),
    "spec": ("speculative",),
    "speculative": ("speculative",),
    "suffix": ("suffix_drafter", "speculative"),
    "suffix_drafter": ("suffix_drafter", "speculative"),
    "drafter": ("suffix_drafter", "speculative"),
    "dflash": ("dflash", "speculative"),
    "dflash2": ("dflash", "speculative"),
    "dfly2": ("dfly2", "speculative"),
    "lm_head": ("lm_head", "shortlist"),
    "shortlist": ("shortlist", "lm_head"),
    "logprobs": ("logprobs", "sampling"),
    "sampling": ("sampling",),
    "gdn": ("gdn", "ssm"),
    "gdp": ("gdn", "ssm"),
    "ssm": ("ssm", "recurrence"),
    "recurrence": ("recurrence", "ssm"),
    "conv1d": ("conv1d", "gdn"),
    "pcie": ("pcie_offload",),
    "pcie_offload": ("pcie_offload",),
    "offload": ("pcie_offload",),
    "uva": ("pcie_offload", "uva"),
    "uma": ("uma",),
    "engram": ("engram", "pcie_offload"),
    "storage": ("storage_hygiene", "pcie_offload"),
    "storage_hygiene": ("storage_hygiene", "pcie_offload"),
    "cancel_sync": ("sync_guard",),
    "sync_guard": ("sync_guard",),
    "tc": ("tensor_core",),
    "tensor_core": ("tensor_core",),
    "mma": ("tensor_core",),
    "router": ("router", "moe"),
    "softmax": ("softmax",),
    "prefill": ("prefill",),
    "decode": ("decode",),
}

_OP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("moe", re.compile(r"\b(?:moe|latentmoe|expert|experts|f1_moe)\b", re.IGNORECASE)),
    ("latent_moe", re.compile(r"\blatent\s*moe\b", re.IGNORECASE)),
    ("gemm", re.compile(r"\b(?:gemm|wgemm|grouped_gemm|tc_m\d+|m_blk|m_tile)\b", re.IGNORECASE)),
    ("gemv", re.compile(r"\b(?:gemv|mmvq|heads_gemv|mr4|mr8)\b", re.IGNORECASE)),
    ("exl3", re.compile(r"\b(?:exl3|trellis|mul1)\b", re.IGNORECASE)),
    ("nvfp4", re.compile(r"\b(?:nvfp4|e2m1)\b", re.IGNORECASE)),
    ("mxfp4", re.compile(r"\bmxfp4\b", re.IGNORECASE)),
    ("fp4", re.compile(r"\b(?:fp4|nvfp4|mxfp4)\b", re.IGNORECASE)),
    ("mxfp8", re.compile(r"\bmxfp8\b", re.IGNORECASE)),
    ("fp8", re.compile(r"\b(?:fp8|e4m3|mxfp8)\b", re.IGNORECASE)),
    ("fitq", re.compile(r"\bfitq\b", re.IGNORECASE)),
    ("int8", re.compile(r"\b(?:int8|q8_0|q80|s8|u8)\b", re.IGNORECASE)),
    ("imma", re.compile(r"\b(?:imma|u8_imma|u4\.u4)\b", re.IGNORECASE)),
    ("quant", re.compile(r"\b(?:quant|dequant|exl3|nvfp4|mxfp8|mxfp4|fitq|q4|q8)\b", re.IGNORECASE)),
    ("dequant", re.compile(r"\bdequant", re.IGNORECASE)),
    ("flashmla", re.compile(r"\bflash\s*mla\b", re.IGNORECASE)),
    ("mla", re.compile(r"\b(?:mla|flashmla|mla_expand)\b", re.IGNORECASE)),
    ("gqa", re.compile(r"\bgqa\b", re.IGNORECASE)),
    ("mqa", re.compile(r"\bmqa(?:16|-16)?\b", re.IGNORECASE)),
    ("swa", re.compile(r"\bswa(?:512|-512)?\b", re.IGNORECASE)),
    ("sparse_attention", re.compile(r"\b(?:sparse_?mqa|dsa|indexed[-_]?2048|qsa)\b", re.IGNORECASE)),
    ("attention", re.compile(r"\b(?:attn|attention|flashmla|mla|gqa|mqa|swa|sdpa)\b", re.IGNORECASE)),
    ("kv_cache", re.compile(r"\b(?:kv_?cache|kv\s+cache|kv\s+latent|fp8kv|kv_pair|656-byte)\b", re.IGNORECASE)),
    ("rmsnorm", re.compile(r"\b(?:rmsnorm|rms_norm)\b", re.IGNORECASE)),
    ("norm", re.compile(r"\b(?:norm|rmsnorm|layernorm)\b", re.IGNORECASE)),
    ("swiglu", re.compile(r"\bswiglu\b", re.IGNORECASE)),
    ("fwht", re.compile(r"\b(?:fwht|prehad|hadamard)\b", re.IGNORECASE)),
    ("rope", re.compile(r"\brope\b", re.IGNORECASE)),
    ("ihc", re.compile(r"\b(?:ihc|hc_fused)\b", re.IGNORECASE)),
    ("sandwich", re.compile(r"\bsandwich\b", re.IGNORECASE)),
    ("megakernel", re.compile(r"\b(?:megakernel|sandwich|ihc|single-launch|single_launch)\b", re.IGNORECASE)),
    ("fusion", re.compile(r"\b(?:fus(?:ed|ion)|megakernel|sandwich|epilogue|single-launch|single_launch)\b", re.IGNORECASE)),
    ("epilogue", re.compile(r"\bepilogue\b", re.IGNORECASE)),
    ("pdl", re.compile(r"\b(?:pdl|griddepcontrol|pdl_launch_dependents|pdl_wait)\b", re.IGNORECASE)),
    ("cuda_graph", re.compile(r"\b(?:cuda\s*graph|decode8/16/32|graph-safe|graph_safe|cudagraph)\b", re.IGNORECASE)),
    ("split_k", re.compile(r"\b(?:split[-_]?k|k[-_]?split)\b", re.IGNORECASE)),
    ("tma", re.compile(r"\btma\b", re.IGNORECASE)),
    ("mbarrier", re.compile(r"\bmbarrier\b", re.IGNORECASE)),
    ("v8_u32", re.compile(r"\b(?:v8\.u32|v8\.f32|v8_u32|256-bit|256bit)\b", re.IGNORECASE)),
    ("tiled4", re.compile(r"\btiled4\b", re.IGNORECASE)),
    ("dp4a", re.compile(r"\bdp4a\b", re.IGNORECASE)),
    ("speculative", re.compile(r"\b(?:speculative|drafter|suffix_drafter|dflash|dfly2|verify_pad|draft)\b", re.IGNORECASE)),
    ("suffix_drafter", re.compile(r"\b(?:suffix\s*drafter|widecopy|draftpolicy)\b", re.IGNORECASE)),
    ("dflash", re.compile(r"\bdflash(?:2|-2)?\b", re.IGNORECASE)),
    ("dfly2", re.compile(r"\bdfly2\b", re.IGNORECASE)),
    ("lm_head", re.compile(r"\b(?:lm_?head|lm\s+head|vocab)\b", re.IGNORECASE)),
    ("shortlist", re.compile(r"\b(?:shortlist|screen|1-bit)\b", re.IGNORECASE)),
    ("logprobs", re.compile(r"\b(?:logprob|logprobs|preparedlogprobs)\b", re.IGNORECASE)),
    ("sampling", re.compile(r"\b(?:sampling|logprob|topk)\b", re.IGNORECASE)),
    ("gdn", re.compile(r"\b(?:gdn|gdp)\b", re.IGNORECASE)),
    ("ssm", re.compile(r"\b(?:ssm|gdn|recurrence)\b", re.IGNORECASE)),
    ("recurrence", re.compile(r"\brecurrence\b", re.IGNORECASE)),
    ("conv1d", re.compile(r"\b(?:causal\s*conv|conv1d)\b", re.IGNORECASE)),
    ("pcie_offload", re.compile(r"\b(?:pcie|offload|uva|prefault|engram|nvme|vmswap)\b", re.IGNORECASE)),
    ("uva", re.compile(r"\buva\b", re.IGNORECASE)),
    ("uma", re.compile(r"\b(?:uma|lpddr5x|gb10)\b", re.IGNORECASE)),
    ("engram", re.compile(r"\bengram\b", re.IGNORECASE)),
    ("storage_hygiene", re.compile(r"\b(?:apst|vmswap|memavailable|direct\s+i/o|storage_hygiene)\b", re.IGNORECASE)),
    ("sync_guard", re.compile(r"\b(?:cancel[-_]?sync|streamdrain|raii\s+sync)\b", re.IGNORECASE)),
    ("tensor_core", re.compile(r"\b(?:m16n8k16|m16n8k8|m16n8k32|mma|imma|tensor[-_\s]?core|\btc\b)\b", re.IGNORECASE)),
    ("router", re.compile(r"\brouter\b", re.IGNORECASE)),
    ("softmax", re.compile(r"\bsoftmax\b", re.IGNORECASE)),
    ("prefill", re.compile(r"\bprefill\b", re.IGNORECASE)),
    ("decode", re.compile(r"\bdecode\b", re.IGNORECASE)),
)


def default_vault_index_path() -> Path:
    """Return the committed offline vault index JSON shipped inside cuda_xray."""
    return Path(__file__).resolve().parent / "vault_index.json"


def default_experience_seed_path() -> Path:
    """Return the default read-only experience.jsonl path under the user's home."""
    return Path.home() / ".local" / "share" / "cuda-xray" / "experience.jsonl"


def default_rosetta_seed_dir() -> Path:
    """Return the default read-only Rosetta Stone seed directory (portable env or user share path)."""
    env_dir = os.environ.get("CUDA_XRAY_ROSETTA_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip())
    return Path.home() / ".local" / "share" / "cuda-xray" / "rosetta-stone"


def default_evo_seed_dir() -> Path:
    """Return the default read-only CUDA Evo Factory manifests directory (portable env or user share path)."""
    env_dir = os.environ.get("CUDA_XRAY_EVO_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir.strip())
    return Path.home() / ".local" / "share" / "cuda-xray" / "evo-manifests"


def _sanitize_text(text: str | None) -> str:
    """Normalize text for offline public-repo hygiene (no home paths, internal job IDs, or en/em-dashes)."""
    if not text:
        return ""
    s = str(text)
    s = s.replace("\u2014", "--").replace("\u2013", "-")
    s = _HOME_PATH_RE.sub("~", s)
    s = re.sub(r"\bjob-[0-9a-f]{6,}\b", "benchmark-run", s, flags=re.IGNORECASE)
    return s.strip()


def _sanitize_path(path_val: str | Path | None) -> str:
    if path_val is None:
        return ""
    return _sanitize_text(str(path_val))


def _slugify(text: str, max_len: int = 64) -> str:
    slug = _NON_SLUG_RE.sub("-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "entry"


def _normalize_engine(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    val = str(raw).strip().lower()
    if val not in VALID_ENGINES:
        raise ValueError(
            f"Unsupported engine {raw!r}; expected one of {', '.join(VALID_ENGINES)}"
        )
    return val


def _normalize_status(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    val = str(raw).strip().lower()
    if val not in VALID_STATUSES:
        raise ValueError(
            f"Unsupported status {raw!r}; expected one of {', '.join(VALID_STATUSES)}"
        )
    return val


def _normalize_vault_arch(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    val = normalize_arch(str(raw).strip())
    return val


def normalize_ops_csv(ops_input: str | Sequence[str]) -> list[str]:
    """Parse and normalize a CSV string or list of op names into canonical tags."""
    raw_items: list[str] = []
    if isinstance(ops_input, str):
        raw_items = [p.strip() for p in re.split(r"[,;\s]+", ops_input) if p.strip()]
    else:
        for item in ops_input:
            raw_items.extend(p.strip() for p in re.split(r"[,;\s]+", str(item)) if p.strip())
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        tok = item.lower().replace("-", "_")
        expanded = _OP_ALIASES.get(tok, (tok,))
        for tag in expanded:
            if tag and tag not in seen:
                seen.add(tag)
                out.append(tag)
    return out


def _extract_ops(text_parts: Sequence[str], extra_tags: Sequence[str] = ()) -> list[str]:
    blob = " ".join(str(p or "") for p in text_parts)
    found: set[str] = set()
    for tag, pat in _OP_PATTERNS:
        if pat.search(blob):
            found.add(tag)
    for raw in extra_tags:
        for norm in normalize_ops_csv(str(raw)):
            if norm not in ("sm_120a", "sm_120", "sm_121a", "sm_121", "general", "memory_bound", "compute_bound", "latency_bound", "sync_bound"):
                found.add(norm)
    return sorted(found)


def _infer_engines_from_text(text: str) -> list[str]:
    low = text.lower()
    engines: set[str] = set()
    if any(k in low for k in (
        "hyperflare", "hy4.1", "hy41", "hy4_", "muse_glimmer", "nemochonk",
        "exl3", "dflash", "dfly2", "preparedlogprobs", "ignition",
    )):
        engines.add("hyperflare")
    if any(k in low for k in (
        "basalt", "qwen4", "nvfp4", "gdn", "gdp", "mxfp8", "row_logprobs", "streamdrain",
    )):
        engines.add("basalt")
    if any(k in low for k in (
        "tensorfold", "fitq", ".zig", "zig/", "logprob_rows", "ihc", "engram_fp8",
    )):
        engines.add("tensorfold")
    if not engines:
        return list(VALID_ENGINES)
    return sorted(engines)


def _extract_symbol_from_text(text: str, fallback: str) -> str:
    """Extract a concrete kernel/function symbol name from free text when present."""
    # Look for backticked or snake_case kernel/function symbols
    m_bt = re.findall(r"`([A-Za-z_][A-Za-z0-9_:<>]*(?:\([^)]*\))?)`", text)
    for cand in m_bt:
        if len(cand) >= 4 and ("_" in cand or "::" in cand or "(" in cand):
            return _sanitize_text(cand)
    m_sym = re.search(
        r"\b((?:hy41|exl3|flashmla|gdn|nvfp4|mxfp8|hc_fused|ihc|fitq|dfly2|dflash|mla|rmsnorm|logprob)[A-Za-z0-9_]{2,})\b",
        text,
    )
    if m_sym:
        return _sanitize_text(m_sym.group(1))
    return _sanitize_text(fallback)


def _dedup_preserve(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = _sanitize_text(item)
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _build_arch_constraints(
    archs: Sequence[str],
    *,
    notes_by_arch: Mapping[str, str] | None = None,
    spill_warning: bool = False,
    spill_note: str | None = None,
    target_sku_class: str | None = None,
    static_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    norm_archs = sorted({normalize_arch(a) for a in archs if str(a).strip()})
    notes: dict[str, str] = {}
    if notes_by_arch:
        for k, v in sorted(notes_by_arch.items()):
            clean_v = _sanitize_text(v)
            if clean_v:
                notes[str(k)] = clean_v
    ac: dict[str, Any] = {
        "supported_archs": norm_archs,
        "notes_by_arch": notes,
        "cuda131_vs_gb10_cuda130_spill_warning": bool(spill_warning),
        "cuda131_vs_gb10_cuda130_spill_note": (
            _sanitize_text(spill_note or CUDA_131_VS_GB10_130_SPILL_WARNING)
            if spill_warning
            else None
        ),
    }
    if target_sku_class:
        ac["target_sku_class"] = _sanitize_text(target_sku_class)
    if static_metrics:
        ac["cpu_verified_static_metrics"] = dict(static_metrics)
    return ac


# ---------------------------------------------------------------------------
# Source 1: experience.jsonl (read-only)
# ---------------------------------------------------------------------------

def _parse_experience_jsonl(exp_path: Path) -> list[dict[str, Any]]:
    if not exp_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    sanitized_file = _sanitize_path(exp_path)
    for row_idx, raw_line in enumerate(exp_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            continue
        entry_id = _sanitize_text(str(obj.get("id") or f"exp-row-{row_idx:03d}"))
        title = _sanitize_text(str(obj.get("title") or entry_id))
        do_text = _sanitize_text(str(obj.get("do") or ""))
        avoid_text = _sanitize_text(str(obj.get("avoid") or ""))
        evidence = _sanitize_text(str(obj.get("evidence") or ""))
        raw_archs = [str(a) for a in (obj.get("archs") or ["sm_120a", "sm_121a"]) if str(a).strip()]
        norm_archs = sorted({normalize_arch(a) for a in raw_archs})
        families = [str(f) for f in (obj.get("families") or [])]
        tags = [str(t) for t in (obj.get("tags") or [])]
        bottlenecks = [str(b) for b in (obj.get("bottlenecks") or [])]
        gain_raw = obj.get("gain_pct")
        gain_pct = round(float(gain_raw), 2) if gain_raw is not None else None

        combined = f"{title} {do_text} {avoid_text} {evidence} {' '.join(tags)} {' '.join(families)}"
        engines = _infer_engines_from_text(combined)
        ops = _extract_ops([title, do_text, avoid_text, evidence], extra_tags=families + tags)

        has_sm121 = any(base_arch(a) == "sm_121" for a in norm_archs)
        low_comb = combined.lower()
        is_tiled4 = "tiled4" in low_comb or "4-token-tiled" in low_comb
        spill_warn = bool(
            has_sm121
            and any(k in low_comb for k in ("13.0", "launch_bounds", "spill", "reg", "m_tile=80", "lb2", "lb3", "k_blk=16"))
        )

        notes_by_arch: dict[str, str] = {}
        if any(base_arch(a) == "sm_120" for a in norm_archs):
            notes_by_arch["sm_120a"] = "Measured on sm_120a discrete Blackwell (GDDR7)."
        if has_sm121:
            notes_by_arch["sm_121a"] = "Measured on sm_121a GB10 UMA (48 SMs, 24 MiB L2, LPDDR5X)."

        preconditions: list[str] = []
        if do_text:
            preconditions.append(do_text)
        if bottlenecks:
            preconditions.append(f"Target bottlenecks: {', '.join(sorted(set(bottlenecks)))}.")
        if spill_warn:
            preconditions.append(
                "Confirm register/spill count with ptxas -v on DGX Spark GB10 CUDA 13.0 before live deployment."
            )

        anti_patterns: list[str] = []
        if avoid_text:
            anti_patterns.append(avoid_text)
        if is_tiled4:
            anti_patterns.append(RTX_TILED4_GB10_ANTI_PATTERN)
        if spill_warn:
            anti_patterns.append(CUDA_131_VS_GB10_130_SPILL_WARNING)

        # Extract patch or source reference from evidence if available, else point to experience row
        patch_or_source = f"{sanitized_file}#row-{row_idx}"
        m_path = re.search(r"([~/][A-Za-z0-9._/\-]+\.(?:cu|cuh|hpp|h|py|zig|patch|json))", evidence)
        if m_path:
            patch_or_source = _sanitize_path(m_path.group(1))

        symbol_sig = _extract_symbol_from_text(f"{title} {do_text} {evidence}", entry_id)

        entries.append({
            "id": entry_id,
            "title": title,
            "source_kind": "experience_jsonl",
            "engines": engines,
            "ops": ops,
            "arch_constraints": _build_arch_constraints(
                norm_archs,
                notes_by_arch=notes_by_arch,
                spill_warning=spill_warn,
            ),
            "patch_or_source_path": patch_or_source,
            "symbol_signature": symbol_sig,
            "preconditions": _dedup_preserve(preconditions),
            "anti_patterns": _dedup_preserve(anti_patterns),
            "donor_status": "measured_gpu",
            "measured_donor_gains": {
                "gain_pct": gain_pct,
                "summary": evidence or f"Measured +{gain_pct}% gain recorded in experience.jsonl row {row_idx}.",
            },
        })
    return entries


# ---------------------------------------------------------------------------
# Source 2: Kernel Rosetta Stone (transfer_matrix.json + ROSETTA_STONE.md + draft_patches)
# ---------------------------------------------------------------------------

def _parse_rosetta_patch_metadata(patch_path: Path) -> tuple[list[str], list[str]]:
    """Read-only inspection of a unified diff patch for touched files and CUDA/code symbols."""
    if not patch_path.is_file():
        return [], []
    touched_files: list[str] = []
    symbols: list[str] = []
    for line in patch_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("+++ "):
            fpath = line[4:].strip().split("\t", 1)[0]
            if fpath.startswith(("a/", "b/")):
                fpath = fpath[2:]
            if fpath and fpath != "/dev/null" and fpath not in touched_files:
                touched_files.append(fpath)
        elif line.startswith("@@ "):
            parts = line.split("@@", 2)
            if len(parts) == 3 and parts[2].strip():
                ctx = _sanitize_text(parts[2].strip())
                if ctx and ctx not in symbols:
                    symbols.append(ctx)
        elif line.startswith("+") and not line.startswith("+++"):
            m_fn = re.search(
                r"\b(?:__global__\s+void|__device__\s+\w+|def|fn|class|struct)\s+([A-Za-z_][A-Za-z0-9_]*)",
                line[1:],
            )
            if m_fn:
                sym = m_fn.group(1)
                if sym not in symbols:
                    symbols.append(sym)
    return touched_files[:6], symbols[:4]


def _parse_rosetta_md_patch_notes(rosetta_md_path: Path) -> dict[str, dict[str, str]]:
    """Extract per-patch CPU static check and Spark CUDA 13.0 spill risk rows from ROSETTA_STONE.md."""
    if not rosetta_md_path.is_file():
        return {}
    notes: dict[str, dict[str, str]] = {}
    for line in rosetta_md_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip().startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0].strip("`").endswith(".patch"):
            pname = cells[0].strip("`")
            notes[pname] = {
                "target_repo": _sanitize_text(cells[1].strip("`")),
                "apply": _sanitize_text(cells[2]),
                "cpu_check": _sanitize_text(cells[3]),
                "spark_cuda130_risk": _sanitize_text(cells[4]),
            }
    return notes


def _rosetta_has_measured_gpu_donor(transfer: Mapping[str, Any]) -> bool:
    """Classify whether a Rosetta transfer has measured GPU donor gains vs CPU-only verification."""
    ev = str(transfer.get("donor_measured_evidence") or "")
    # Require explicit measured GPU / receipt evidence in donor_measured_evidence
    # (avoids mislabeling CPU-only correctness/unit-tested patches as GPU-measured).
    if re.search(
        r"(?:\+\d+(?:\.\d+)?%|\d+(?:\.\d+)?x\b|\d+(?:\.\d+)?\s*tok/s|\d+(?:\.\d+)?\s*GB/s|"
        r"\d+s->\d+(?:\.\d+)?s|cuts\s+disk\s+wait|experience\s+rows?\s+\d+|KL\s*=?\s*0\.\d+)",
        ev,
        re.IGNORECASE,
    ):
        return True
    return False


def _parse_rosetta_stone(rosetta_dir: Path) -> list[dict[str, Any]]:
    tm_path = rosetta_dir / "transfer_matrix.json"
    if not tm_path.is_file():
        return []
    tm = json.loads(tm_path.read_text(encoding="utf-8"))
    toolchain_caveat = tm.get("toolchain_caveat") if isinstance(tm.get("toolchain_caveat"), Mapping) else {}
    caveat_note = _sanitize_text(str(toolchain_caveat.get("spill_skew_note") or CUDA_131_VS_GB10_130_SPILL_WARNING))
    patch_md_notes = _parse_rosetta_md_patch_notes(rosetta_dir / "ROSETTA_STONE.md")

    entries: list[dict[str, Any]] = []
    for t in tm.get("transfers") or []:
        if not isinstance(t, Mapping):
            continue
        xfer_id = str(t.get("transfer_id") or "").strip()
        if not xfer_id:
            continue
        entry_id = f"rosetta-{_slugify(xfer_id)}"
        title = _sanitize_text(str(t.get("title") or xfer_id))
        category = _sanitize_text(str(t.get("category") or ""))
        donor_eng = str(t.get("donor_engine") or "").strip().lower()
        recip_eng = str(t.get("recipient_engine") or "").strip().lower()
        engines = sorted({e for e in (donor_eng, recip_eng) if e in VALID_ENGINES})

        # Also check recipient_refs for third-engine relevance
        recip_refs = [str(r) for r in (t.get("recipient_refs") or [])]
        for ref in recip_refs:
            for e in _infer_engines_from_text(ref):
                if e not in engines:
                    engines.append(e)
        engines = sorted(set(engines) or set(VALID_ENGINES))

        archs: list[str] = []
        if t.get("sm_120a_applicable", True):
            archs.append("sm_120a")
        if t.get("sm_121a_applicable", True):
            archs.append("sm_121a")
        if not archs:
            archs = ["sm_120a", "sm_121a"]

        arch_app = t.get("arch_applicability") if isinstance(t.get("arch_applicability"), Mapping) else {}
        notes_by_arch = {str(k): _sanitize_text(str(v)) for k, v in arch_app.items()}

        draft_patch_rel = t.get("draft_patch")
        patch_touched: list[str] = []
        patch_syms: list[str] = []
        patch_md: dict[str, str] = {}
        if draft_patch_rel:
            patch_full = rosetta_dir / str(draft_patch_rel)
            patch_touched, patch_syms = _parse_rosetta_patch_metadata(patch_full)
            patch_md = patch_md_notes.get(patch_full.name, {})
            patch_or_source = _sanitize_path(patch_full)
        else:
            patch_or_source = _sanitize_path(str(t.get("donor_location") or tm_path))

        bottleneck = _sanitize_text(str(t.get("bottleneck") or ""))
        parity_risk = _sanitize_text(str(t.get("numerical_parity_risk") or ""))
        evidence = _sanitize_text(str(t.get("donor_measured_evidence") or ""))
        exp_ids = [str(x) for x in (t.get("experience_row_ids") or [])]

        combined = " ".join([
            title, category, bottleneck, parity_risk, evidence,
            " ".join(notes_by_arch.values()),
            " ".join(patch_touched),
            " ".join(patch_syms),
        ])
        ops = _extract_ops([combined], extra_tags=[category])

        low_comb = combined.lower()
        is_host_only = bool(
            "host_cpu" in notes_by_arch
            or (patch_md.get("spark_cuda130_risk", "").upper().startswith("N/A"))
        )
        spark_risk_txt = patch_md.get("spark_cuda130_risk", "")
        spill_warn = bool(
            "sm_121a" in archs
            and not is_host_only
            and (
                "YES" in spark_risk_txt.upper()
                or any(k in low_comb for k in ("13.0", "lb3", "125 regs", "pdl", "tiled4", "cp.async", "m16n8k16", "sm_121a"))
            )
        )

        preconditions: list[str] = []
        if bottleneck:
            preconditions.append(f"Target bottleneck: {bottleneck}")
        if parity_risk:
            preconditions.append(f"Parity contract: {parity_risk}")
        for ak, av in sorted(notes_by_arch.items()):
            preconditions.append(f"[{ak}] {av}")
        if draft_patch_rel:
            preconditions.append(
                "Recipient draft patch is CPU-verified only; run live GPU clean-eviction ABBA race and KL=0.0 parity before merge."
            )
            if patch_md.get("cpu_check"):
                preconditions.append(f"CPU static verification: {patch_md['cpu_check']}")

        anti_patterns: list[str] = []
        if "tiled4" in low_comb:
            anti_patterns.append(RTX_TILED4_GB10_ANTI_PATTERN)
        if xfer_id == "XFER-02" or "compactoncefits" in low_comb:
            anti_patterns.append(
                "Do NOT enable compactOnceFits (predec1w+pre1c_w3) on 48-SM GB10 (sm_121a): causes 0.692x-0.755x prefill regression at M=384..512."
            )
        if xfer_id == "XFER-05" or "pdl_launch_dependents" in low_comb:
            anti_patterns.append(
                "Do NOT emit pdl_launch_dependents() before the final MoE tile: dependent CTAs occupy SM slots and spin, starving active MoE CTAs on 48-SM GB10."
            )
        if xfer_id == "XFER-07" or "l1::no_allocate.l2::evict_first" in low_comb:
            anti_patterns.append(
                "Guard 256-bit ld.global.L1::no_allocate.L2::evict_first.v8.u32 strictly to __CUDA_ARCH__ >= 1200 and 32B alignment (ptxas rejects L1::no_allocate.L2::evict_first on non-256-bit loads on sm_121a)."
            )
        if xfer_id == "XFER-18" or "target_ctas=704" in low_comb:
            anti_patterns.append(
                "Never use 188-SM target_ctas=704 split-K on 48-SM GB10 (sm_121a); use 48-SM wave-aligned target_ctas=144."
            )
        if xfer_id == "XFER-20" or "roofline-stop" in low_comb:
            anti_patterns.append(
                "Do NOT replace TMA-pipelined GEMM kernels already at >=80-85% GDDR7 roofline; pivot to structural/algorithmic levers."
            )
        if spill_warn:
            anti_patterns.append(caveat_note)
        if draft_patch_rel:
            anti_patterns.append(
                "Do not claim recipient GPU speedup from CPU-verified Rosetta draft patches until live GPU ABBA confirms gain."
            )

        if patch_syms:
            symbol_sig = "; ".join(patch_syms[:3])
        else:
            symbol_sig = _extract_symbol_from_text(
                f"{title} {t.get('donor_location', '')} {evidence}",
                f"{xfer_id}:{category}",
            )

        is_measured = _rosetta_has_measured_gpu_donor(t)
        donor_status = "measured_gpu" if is_measured else "cpu_verified_only"
        measured_gains: dict[str, Any] | None
        if is_measured:
            measured_gains = {
                "donor_engine": donor_eng or None,
                "recipient_engine": recip_eng or None,
                "roi_rank": int(t.get("roi_rank") or 0),
                "recipient_patch_status": "cpu_verified_only" if draft_patch_rel else "reference_only",
                "summary": evidence,
            }
        else:
            measured_gains = None

        entries.append({
            "id": entry_id,
            "title": title,
            "source_kind": "rosetta_stone",
            "engines": engines,
            "donor_engine": donor_eng or None,
            "recipient_engine": recip_eng or None,
            "ops": ops,
            "arch_constraints": _build_arch_constraints(
                archs,
                notes_by_arch=notes_by_arch,
                spill_warning=spill_warn,
                spill_note=caveat_note if spill_warn else None,
            ),
            "patch_or_source_path": patch_or_source,
            "symbol_signature": symbol_sig,
            "preconditions": _dedup_preserve(preconditions),
            "anti_patterns": _dedup_preserve(anti_patterns),
            "donor_status": donor_status,
            "measured_donor_gains": measured_gains,
            "experience_ids": exp_ids,
        })
    return entries


# ---------------------------------------------------------------------------
# Source 3: CUDA Evo Factory top-15 GPU race manifests (strictly cpu_verified_only)
# ---------------------------------------------------------------------------

def _evo_family_ops(family: str) -> list[str]:
    fam_map: dict[str, list[str]] = {
        "f1_moe_gemm": ["moe", "gemm", "exl3", "quant"],
        "f2_mla_gqa_swa": ["mla", "flashmla", "gqa", "swa", "attention"],
        "f3_quant_gemv_smallm": ["gemv", "quant", "decode"],
        "f4_norm_swiglu_rope_epilogue": ["rmsnorm", "norm", "swiglu", "rope", "epilogue", "megakernel", "fusion"],
        "f5_spec_dfly_shortlist": ["speculative", "shortlist", "lm_head"],
        "f6_pcie_offload_staging": ["pcie_offload", "uva", "uma"],
    }
    return list(fam_map.get(family, []))


def _parse_evo_factory(evo_dir: Path) -> list[dict[str, Any]]:
    if not evo_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    arch_dirs = ("sm_120a", "sm_121a")
    manifest_files: list[Path] = []
    for ad in arch_dirs:
        sub = evo_dir / ad
        if sub.is_dir():
            manifest_files.extend(sorted(sub.glob("*.race_manifest.json")))
    # Also support flat fixture directories in tests
    if not manifest_files:
        manifest_files = sorted(evo_dir.glob("*.race_manifest.json"))

    for mf in manifest_files:
        m = json.loads(mf.read_text(encoding="utf-8"))
        if not isinstance(m, Mapping):
            continue
        arch = normalize_arch(str(m.get("arch") or "sm_120a"))
        variant_id = str(m.get("variant_id") or mf.stem.replace(".race_manifest", ""))
        rank = int(m.get("rank") or 0)
        family = str(m.get("family") or "")
        entry_id = f"evo-{_slugify(arch.replace('_', ''))}-{rank:02d}-{_slugify(variant_id, max_len=56)}"
        title = _sanitize_text(
            f"Evo Top-15 #{rank:02d} ({arch}, {family}): {variant_id}"
        )
        src_entry = str(m.get("source_candidate_entry") or m.get("entry_name") or variant_id)
        param_types = [str(p) for p in (m.get("param_types") or [])]
        symbol_sig = (
            f"{src_entry}({', '.join(param_types)})" if param_types else src_entry
        )
        hypothesis = _sanitize_text(str(m.get("unverified_gpu_hypothesis") or ""))
        clean_rationale = _sanitize_text(str(m.get("clean_read_rationale") or ""))
        shapes = _sanitize_text(str(m.get("shapes") or ""))
        num_risk = _sanitize_text(str(m.get("numerical_risk") or ""))
        target_sku = _sanitize_text(str(m.get("target_sku_class") or ""))
        static_metrics = (
            dict(m.get("cpu_verified_static_metrics"))
            if isinstance(m.get("cpu_verified_static_metrics"), Mapping)
            else {}
        )
        regs = int(static_metrics.get("registers") or 0)
        manifest_status = str(m.get("status") or "READY_FOR_FUTURE_GPU_RACE_NOT_YET_RUN")

        combined = f"{variant_id} {family} {src_entry} {hypothesis} {clean_rationale} {target_sku}"
        ops = _extract_ops([combined], extra_tags=_evo_family_ops(family))
        engines = _infer_engines_from_text(combined)
        if not engines:
            engines = list(VALID_ENGINES)

        is_sm121 = base_arch(arch) == "sm_121"
        spill_warn = bool(
            is_sm121
            or bool(m.get("cuda130_spill_risk_warning", False))
            or regs >= 72
        )

        notes_by_arch = {
            arch: (
                f"CPU-verified Pareto survivor ({manifest_status}); "
                f"regs={regs}, smem={static_metrics.get('smem_bytes', 0)} B, "
                f"hazard={static_metrics.get('hazard_status', 'unknown')}, "
                f"check={static_metrics.get('cuda_xray_check_verdict', 'unknown')}."
            )
        }

        preconditions = [
            f"Status: {manifest_status} (CPU-verified only; requires live GPU race before promotion).",
            f"Shapes: {shapes}" if shapes else "",
            f"Block threads: {m.get('block_threads', 256)}, L2 flush: {m.get('l2_flush_mib', 256)} MiB, require_clean_eviction={bool(m.get('require_clean_eviction', True))}.",
            f"Numerical contract: {num_risk}" if num_risk else "",
            clean_rationale,
            f"Unverified GPU hypothesis: {hypothesis}" if hypothesis else "",
        ]

        anti_patterns = [
            "CPU-verified race manifest only (READY_FOR_FUTURE_GPU_RACE_NOT_YET_RUN): NEVER treat as GPU-measured until live clean-eviction ABBA race passes.",
        ]
        if is_sm121 or bool(m.get("cuda130_spill_risk_warning", False)):
            anti_patterns.append(CUDA_131_VS_GB10_130_SPILL_WARNING)
        low_comb = combined.lower()
        if "tiled4" in low_comb or ("f1_moe_gemm" == family and arch == "sm_120a") or ("s2_k4_lds64" in low_comb):
            anti_patterns.append(RTX_TILED4_GB10_ANTI_PATTERN)

        # NEVER mislabel CPU-verified race manifests as GPU-measured!
        entries.append({
            "id": entry_id,
            "title": title,
            "source_kind": "cuda_evo_factory",
            "engines": engines,
            "ops": ops,
            "arch_constraints": _build_arch_constraints(
                [arch],
                notes_by_arch=notes_by_arch,
                spill_warning=spill_warn,
                target_sku_class=target_sku,
                static_metrics=static_metrics,
            ),
            "patch_or_source_path": _sanitize_path(mf),
            "symbol_signature": _sanitize_text(symbol_sig),
            "preconditions": _dedup_preserve(preconditions),
            "anti_patterns": _dedup_preserve(anti_patterns),
            "donor_status": "cpu_verified_only",
            "measured_donor_gains": None,
            "experience_ids": [str(x) for x in (m.get("experience_ids") or [])],
        })
    return entries


# ---------------------------------------------------------------------------
# Index Sync, Load, List, Show, Match
# ---------------------------------------------------------------------------

def build_vault_index(
    *,
    experience_path: str | Path | None = None,
    rosetta_dir: str | Path | None = None,
    evo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic vault index in-memory from read-only seed sources."""
    exp_p = Path(experience_path).expanduser() if experience_path is not None else default_experience_seed_path()
    ros_p = Path(rosetta_dir).expanduser() if rosetta_dir is not None else default_rosetta_seed_dir()
    evo_p = Path(evo_dir).expanduser() if evo_dir is not None else default_evo_seed_dir()

    if experience_path is not None and not exp_p.is_file():
        raise FileNotFoundError(f"Experience JSONL not found: {exp_p}")
    if rosetta_dir is not None and not ros_p.is_dir():
        raise FileNotFoundError(f"Rosetta Stone directory not found: {ros_p}")
    if evo_dir is not None and not evo_p.is_dir():
        raise FileNotFoundError(f"CUDA Evo Factory manifest directory not found: {evo_p}")

    raw_entries: list[dict[str, Any]] = []
    raw_entries.extend(_parse_experience_jsonl(exp_p))
    raw_entries.extend(_parse_rosetta_stone(ros_p))
    raw_entries.extend(_parse_evo_factory(evo_p))

    # Guarantee unique, deterministically sorted IDs
    raw_entries.sort(key=lambda e: (str(e["id"]), str(e["source_kind"])))
    deduped: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}
    for entry in raw_entries:
        eid = str(entry["id"])
        cnt = seen_ids.get(eid, 0)
        seen_ids[eid] = cnt + 1
        if cnt > 0:
            entry = dict(entry, id=f"{eid}-{cnt + 1}")
        deduped.append(entry)
    deduped.sort(key=lambda e: str(e["id"]))

    counts_by_source: dict[str, int] = {k: 0 for k in VALID_SOURCE_KINDS}
    counts_by_status: dict[str, int] = {k: 0 for k in VALID_STATUSES}
    counts_by_arch: dict[str, int] = {"sm_120a": 0, "sm_121a": 0}
    for e in deduped:
        sk = str(e.get("source_kind") or "")
        ds = str(e.get("donor_status") or "")
        if sk in counts_by_source:
            counts_by_source[sk] += 1
        if ds in counts_by_status:
            counts_by_status[ds] += 1
        s_archs = (e.get("arch_constraints") or {}).get("supported_archs") or []
        if any(base_arch(a) == "sm_120" for a in s_archs):
            counts_by_arch["sm_120a"] += 1
        if any(base_arch(a) == "sm_121" for a in s_archs):
            counts_by_arch["sm_121a"] += 1

    return {
        "schema": VAULT_INDEX_SCHEMA,
        "entry_count": len(deduped),
        "counts_by_source": counts_by_source,
        "counts_by_status": counts_by_status,
        "counts_by_arch": counts_by_arch,
        "sources": {
            "experience_jsonl": _sanitize_path(exp_p),
            "rosetta_stone": _sanitize_path(ros_p),
            "cuda_evo_factory": _sanitize_path(evo_p),
        },
        "entries": deduped,
    }


def sync_vault_index(
    *,
    experience_path: str | Path | None = None,
    rosetta_dir: str | Path | None = None,
    evo_dir: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only sync from all 3 seed sources and write deterministic vault index JSON."""
    index = build_vault_index(
        experience_path=experience_path,
        rosetta_dir=rosetta_dir,
        evo_dir=evo_dir,
    )
    out_p = Path(output_path).expanduser() if output_path is not None else default_vault_index_path()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(index, indent=2, sort_keys=True) + "\n"
    out_p.write_text(rendered, encoding="utf-8")
    return {
        "schema": VAULT_RESULT_SCHEMA,
        "ok": True,
        "action": "sync-index",
        "output_path": str(out_p),
        "entry_count": index["entry_count"],
        "counts_by_source": index["counts_by_source"],
        "counts_by_status": index["counts_by_status"],
        "counts_by_arch": index["counts_by_arch"],
        "exit_code": 0,
    }


def load_vault_index(index_path: str | Path | None = None) -> dict[str, Any]:
    """Load the offline committed (or user-specified) vault index JSON."""
    path = Path(index_path).expanduser() if index_path is not None else default_vault_index_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Kernel vault index not found at {path}. Run `cuda-xray vault sync-index` to generate it."
        )
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("entries"), list):
        raise ValueError(f"Malformed vault index JSON at {path}")
    return obj


def _entry_supports_arch(entry: Mapping[str, Any], target_arch: str) -> tuple[bool, str]:
    ac = entry.get("arch_constraints") if isinstance(entry.get("arch_constraints"), Mapping) else {}
    supported = [str(a) for a in (ac.get("supported_archs") or [])]
    if target_arch in supported:
        return True, "exact"
    req_base = base_arch(target_arch)
    if any(base_arch(a) == req_base for a in supported):
        return True, "base"
    return False, "none"


def list_vault(
    *,
    arch: str | None = None,
    engine: str | None = None,
    status: str | None = None,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """List vault entries filtered by optional arch, engine, and donor_status."""
    norm_arch = _normalize_vault_arch(arch)
    norm_eng = _normalize_engine(engine)
    norm_status = _normalize_status(status)

    index = load_vault_index(index_path)
    filtered: list[dict[str, Any]] = []
    for entry in index.get("entries") or []:
        if not isinstance(entry, Mapping):
            continue
        if norm_arch is not None:
            ok_arch, _ = _entry_supports_arch(entry, norm_arch)
            if not ok_arch:
                continue
        if norm_eng is not None:
            entry_engines = [str(x).lower() for x in (entry.get("engines") or [])]
            if norm_eng not in entry_engines:
                continue
        if norm_status is not None:
            if str(entry.get("donor_status") or "").lower() != norm_status:
                continue
        filtered.append(dict(entry))

    filtered.sort(
        key=lambda e: (
            0 if e.get("donor_status") == "measured_gpu" else 1,
            str(e.get("source_kind") or ""),
            str(e.get("id") or ""),
        )
    )
    return {
        "schema": VAULT_RESULT_SCHEMA,
        "ok": True,
        "action": "list",
        "filters": {
            "arch": norm_arch,
            "engine": norm_eng,
            "status": norm_status,
        },
        "total_index_entries": int(index.get("entry_count") or len(index.get("entries") or [])),
        "count": len(filtered),
        "entries": filtered,
        "exit_code": 0,
    }


def show_vault(
    entry_id: str,
    *,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return full structured details for a single vault entry by exact ID."""
    target = str(entry_id or "").strip()
    if not target:
        raise ValueError("Vault entry ID must be non-empty.")
    index = load_vault_index(index_path)
    for entry in index.get("entries") or []:
        if isinstance(entry, Mapping) and str(entry.get("id") or "") == target:
            return {
                "schema": VAULT_RESULT_SCHEMA,
                "ok": True,
                "action": "show",
                "entry": dict(entry),
                "exit_code": 0,
            }
    return {
        "schema": VAULT_RESULT_SCHEMA,
        "ok": False,
        "action": "show",
        "id": target,
        "error": f"Vault entry not found: {target!r}",
        "exit_code": 1,
    }


def _collect_entry_warnings(entry: Mapping[str, Any], target_arch: str) -> list[str]:
    warnings: list[str] = []
    ac = entry.get("arch_constraints") if isinstance(entry.get("arch_constraints"), Mapping) else {}
    if ac.get("cuda131_vs_gb10_cuda130_spill_warning") and base_arch(target_arch) == "sm_121":
        note = str(ac.get("cuda131_vs_gb10_cuda130_spill_note") or CUDA_131_VS_GB10_130_SPILL_WARNING)
        warnings.append(note)
    if entry.get("donor_status") == "cpu_verified_only":
        warnings.append(
            "CPU_VERIFIED_ONLY: No live GPU speedup measured yet; run clean-eviction GPU race before promotion."
        )
    notes_by_arch = ac.get("notes_by_arch") if isinstance(ac.get("notes_by_arch"), Mapping) else {}
    arch_note = notes_by_arch.get(target_arch)
    if arch_note:
        warnings.append(f"[{target_arch}] {arch_note}")
    return _dedup_preserve(warnings)


def match_vault(
    *,
    arch: str,
    ops: str | Sequence[str],
    engine: str | None = None,
    top_n: int = 5,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically rank vault entries by arch, op overlap, engine relevance, and measured_gpu priority."""
    norm_arch = _normalize_vault_arch(arch)
    if norm_arch is None:
        raise ValueError("--arch is required for vault match")
    norm_eng = _normalize_engine(engine) if engine is not None else None
    req_ops = normalize_ops_csv(ops)
    if not req_ops:
        raise ValueError("--ops must specify at least one operator tag (CSV)")
    if int(top_n) <= 0:
        raise ValueError(f"--top must be >= 1, got {top_n!r}")

    req_ops_set = set(req_ops)
    index = load_vault_index(index_path)

    scored: list[dict[str, Any]] = []
    for raw_entry in index.get("entries") or []:
        if not isinstance(raw_entry, Mapping):
            continue
        ok_arch, arch_match_kind = _entry_supports_arch(raw_entry, norm_arch)
        if not ok_arch:
            continue

        entry_ops = [str(o) for o in (raw_entry.get("ops") or [])]
        entry_ops_set = set(entry_ops)
        matched_ops = sorted(req_ops_set & entry_ops_set)

        # Fallback token check against title/symbol for specialized op strings
        text_tokens = set(
            _TOKEN_RE.findall(
                f"{raw_entry.get('title', '')} {raw_entry.get('symbol_signature', '')}".lower()
            )
        )
        token_hits = sorted((req_ops_set - entry_ops_set) & text_tokens)
        if not matched_ops and not token_hits:
            continue

        # 1. Arch score (specialized arch gets slight preference over dual-arch)
        ac = raw_entry.get("arch_constraints") if isinstance(raw_entry.get("arch_constraints"), Mapping) else {}
        supp_archs = list(ac.get("supported_archs") or [])
        arch_score = 40.0 if arch_match_kind == "exact" else 30.0
        if len(supp_archs) == 1 and supp_archs[0] == norm_arch:
            arch_score += 4.0

        # 2. Op overlap score
        recall = (len(matched_ops) + 0.5 * len(token_hits)) / float(max(1, len(req_ops_set)))
        op_score = 18.0 * len(matched_ops) + 8.0 * len(token_hits) + 15.0 * recall

        # 3. Engine relevance (direct match + Rosetta cross-engine transfer)
        entry_engines = [str(e).lower() for e in (raw_entry.get("engines") or [])]
        source_kind = str(raw_entry.get("source_kind") or "")
        donor_eng = str(raw_entry.get("donor_engine") or "").lower()
        recip_eng = str(raw_entry.get("recipient_engine") or "").lower()
        engine_match_kind = "any"
        engine_score = 0.0
        if norm_eng is not None:
            if source_kind == "rosetta_stone" and (recip_eng == norm_eng or donor_eng == norm_eng):
                engine_score = 22.0 if recip_eng == norm_eng else 18.0
                engine_match_kind = "rosetta_target" if recip_eng == norm_eng else "rosetta_donor"
            elif norm_eng in entry_engines:
                engine_score = 18.0
                engine_match_kind = "direct"
            elif source_kind == "rosetta_stone":
                engine_score = 10.0
                engine_match_kind = "rosetta_cross_engine"
            else:
                engine_score = 3.0
                engine_match_kind = "cross_engine_donor"
        else:
            if source_kind == "rosetta_stone":
                engine_score = 6.0
                engine_match_kind = "rosetta_cross_engine"

        # 4. Priority for measured_gpu strictly over cpu_verified_only
        donor_status = str(raw_entry.get("donor_status") or "cpu_verified_only")
        status_score = 35.0 if donor_status == "measured_gpu" else 0.0
        gain_bonus = 0.0
        mg = raw_entry.get("measured_donor_gains")
        if donor_status == "measured_gpu" and isinstance(mg, Mapping) and mg.get("gain_pct") is not None:
            gain_bonus = min(5.0, max(0.0, float(mg["gain_pct"]) / 40.0))

        total_score = round(arch_score + op_score + engine_score + status_score + gain_bonus, 3)

        item = dict(raw_entry)
        item["score"] = total_score
        item["matched_ops"] = sorted(set(matched_ops) | set(token_hits))
        item["arch_warnings"] = _collect_entry_warnings(raw_entry, norm_arch)
        item["score_breakdown"] = {
            "arch_score": round(arch_score, 2),
            "arch_match": arch_match_kind,
            "op_score": round(op_score, 2),
            "engine_score": round(engine_score, 2),
            "engine_match": engine_match_kind,
            "status_score": round(status_score, 2),
            "gain_bonus": round(gain_bonus, 2),
        }
        scored.append(item)

    scored.sort(
        key=lambda e: (
            -float(e["score"]),
            0 if e.get("donor_status") == "measured_gpu" else 1,
            str(e.get("id") or ""),
        )
    )
    top_matches = scored[: int(top_n)]

    query_warnings: list[str] = []
    if base_arch(norm_arch) == "sm_121":
        query_warnings.append(CUDA_131_VS_GB10_130_SPILL_WARNING)
        if any(o in req_ops_set for o in ("moe", "tiled4", "exl3")):
            query_warnings.append(RTX_TILED4_GB10_ANTI_PATTERN)
    for m in top_matches:
        for w in m.get("arch_warnings") or []:
            if "CUDA 13.1" in w and w not in query_warnings:
                query_warnings.append(w)

    return {
        "schema": VAULT_RESULT_SCHEMA,
        "ok": True,
        "action": "match",
        "query": {
            "arch": norm_arch,
            "ops": req_ops,
            "engine": norm_eng,
            "top": int(top_n),
        },
        "total_candidates_matched": len(scored),
        "warnings": _dedup_preserve(query_warnings),
        "matches": top_matches,
        "exit_code": 0,
    }


# ---------------------------------------------------------------------------
# Human-readable CLI text formatters
# ---------------------------------------------------------------------------

def format_vault_list_text(res: Mapping[str, Any]) -> str:
    entries = res.get("entries") or []
    f = res.get("filters") or {}
    lines = [
        f"=== CUDA X-Ray Kernel Vault ({res.get('count', len(entries))}/{res.get('total_index_entries', len(entries))} entries) ===",
        f"Filters: arch={f.get('arch') or 'all'} | engine={f.get('engine') or 'all'} | status={f.get('status') or 'all'}",
    ]
    for e in entries:
        ac = e.get("arch_constraints") or {}
        archs_s = ",".join(ac.get("supported_archs") or [])
        eng_s = ",".join(e.get("engines") or [])
        lines.append(
            f"- {e['id']} [{e['donor_status']}] ({e['source_kind']} | {archs_s} | {eng_s}) -- {e['title']}"
        )
    return "\n".join(lines)


def format_vault_match_text(res: Mapping[str, Any]) -> str:
    q = res.get("query") or {}
    matches = res.get("matches") or []
    lines = [
        "=== CUDA X-Ray Kernel Vault Match ===",
        f"Query: arch={q.get('arch')} | ops={','.join(q.get('ops') or [])} | engine={q.get('engine') or 'any'} | matched={res.get('total_candidates_matched', len(matches))}",
    ]
    for w in res.get("warnings") or []:
        lines.append(f"[WARNING] {w}")
    if not matches:
        lines.append("No matching vault entries found.")
        return "\n".join(lines)
    for rank, m in enumerate(matches, start=1):
        mg = m.get("measured_donor_gains")
        if isinstance(mg, Mapping):
            gain_s = f"+{mg['gain_pct']}%" if mg.get("gain_pct") is not None else str(mg.get("summary") or "measured")[:90]
        else:
            gain_s = "UNMEASURED (cpu_verified_only)"
        ac = m.get("arch_constraints") or {}
        spill_tag = " | CUDA13.1-vs-13.0-SPILL-CHECK" if ac.get("cuda131_vs_gb10_cuda130_spill_warning") else ""
        lines.extend([
            f"#{rank} {m['id']} (score={m['score']:.1f} | {m['donor_status']} | {m['source_kind']}{spill_tag})",
            f"    Title: {m['title']}",
            f"    Engines: {', '.join(m.get('engines') or [])} | Matched ops: {', '.join(m.get('matched_ops') or [])}",
            f"    Path: {m.get('patch_or_source_path')}",
            f"    Symbol: {m.get('symbol_signature')}",
            f"    Measured donor gains: {gain_s}",
        ])
        for aw in (m.get("arch_warnings") or [])[:2]:
            lines.append(f"    Arch warning: {aw}")
        for ap in (m.get("anti_patterns") or [])[:2]:
            lines.append(f"    Anti-pattern: {ap}")
    return "\n".join(lines)


def format_vault_show_text(res: Mapping[str, Any]) -> str:
    if not res.get("ok"):
        return f"=== CUDA X-Ray Kernel Vault Error ===\n{res.get('error')}"
    e = res["entry"]
    ac = e.get("arch_constraints") or {}
    lines = [
        f"=== CUDA X-Ray Kernel Vault Entry: {e['id']} ===",
        f"Title: {e['title']}",
        f"Source: {e['source_kind']} | Donor status: {e['donor_status']}",
        f"Engines: {', '.join(e.get('engines') or [])}",
        f"Ops: {', '.join(e.get('ops') or [])}",
        f"Archs: {', '.join(ac.get('supported_archs') or [])}",
        f"Path: {e.get('patch_or_source_path')}",
        f"Symbol: {e.get('symbol_signature')}",
        f"Measured donor gains: {json.dumps(e.get('measured_donor_gains'))}",
    ]
    if ac.get("cuda131_vs_gb10_cuda130_spill_warning"):
        lines.append(f"[WARNING] {ac.get('cuda131_vs_gb10_cuda130_spill_note')}")
    if e.get("preconditions"):
        lines.append("Preconditions:")
        for p in e["preconditions"]:
            lines.append(f"  - {p}")
    if e.get("anti_patterns"):
        lines.append("Anti-patterns:")
        for ap in e["anti_patterns"]:
            lines.append(f"  - {ap}")
    return "\n".join(lines)


def format_vault_sync_text(res: Mapping[str, Any]) -> str:
    return "\n".join([
        "=== CUDA X-Ray Kernel Vault Index Synced ===",
        f"Output: {res['output_path']}",
        f"Total entries: {res['entry_count']}",
        f"By source: {json.dumps(res['counts_by_source'], sort_keys=True)}",
        f"By donor_status: {json.dumps(res['counts_by_status'], sort_keys=True)}",
        f"By arch: {json.dumps(res['counts_by_arch'], sort_keys=True)}",
    ])
