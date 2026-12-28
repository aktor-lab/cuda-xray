"""Small shared lexical helpers for offline PTX statistics and sync checks."""
from __future__ import annotations

import re
from collections.abc import Iterator

# Consume strings before looking for comment markers. Keep newlines so lint
# diagnostics refer to the original source. An open block consumes the rest.
_TRIVIA = re.compile(r'//[^\r\n]*|/\*.*?(?:\*/|\Z)|"(?:\\[^\r\n]|[^"\\\r\n])*"?', re.S)
_LOCATION = re.compile(r"(?m)^[ \t]*\.(?:loc|file)\b[^;\r\n]*")
_ENTRY = re.compile(r"(?<![\w$.])\.entry\s+([A-Za-z0-9_$.]+)")
_BRACE = re.compile(r"[{}]")
_DELIMITER = re.compile(r"[{};]")
_INSTRUCTION = re.compile(
    r"(?:(?:[A-Za-z0-9_$.]+)\s*:(?!:)\s*)*"
    r"(?:(?P<guard>@!?%?[A-Za-z0-9_$]+)\s+)?"
    r"(?P<op>[A-Za-z][A-Za-z0-9_.:]+)(?:\s+(?P<operands>.*))?\Z", re.S
)
_BARRIER = re.compile(r"(?:0[xX][0-9a-fA-F]+|[0-9]+)\Z")


def mask_ptx(text: str) -> str:
    """Remove non-code text without joining neighboring tokens."""
    return _TRIVIA.sub(lambda m: " " + "\n" * m[0].count("\n"), text)


def entry_bodies(code: str) -> Iterator[tuple[str, str]]:
    """Yield named definitions from masked PTX, excluding forward declarations."""
    pos = 0
    while match := _ENTRY.search(code, pos):
        delimiter = _DELIMITER.search(code, match.end())
        if not delimiter:
            break
        pos = delimiter.end()
        if delimiter[0] != "{":
            continue
        start = pos
        depth = 1
        for brace in _BRACE.finditer(code, start):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                pos = brace.end()
                yield match[1], code[start:pos - 1]
                break
        else:
            break


def instructions(body: str) -> Iterator[tuple[str, str, str]]:
    """Split a masked function body on statements, preserving vector operands."""
    for stmt in _LOCATION.sub("", body).split(";"):
        stmt = stmt.lstrip(" \r\n\t\f\v{}").rstrip()
        if stmt and (m := _INSTRUCTION.fullmatch(stmt)):
            yield m["guard"] or "", m["op"].lower(), (m["operands"] or "").strip()


def barrier_id(operands: str) -> int | None:
    """Canonicalize literal ids. Dynamic register identifiers are not literals."""
    token = operands.partition(",")[0].strip()
    if not _BARRIER.fullmatch(token):
        return None
    base = 16 if token[:2].lower() == "0x" else 10
    digits = (token[2:] if base == 16 else token).lstrip("0") or "0"
    if len(digits) > 10:
        return None
    value = int(digits, base)
    return value if value <= 0xFFFFFFFF else None
