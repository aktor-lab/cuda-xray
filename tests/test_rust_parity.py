"""Build the optional Rust binary in release mode to enable differential tests."""
import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import unittest

from cuda_xray.analyzer import parse_ptx, parse_sass


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "rust/target/release/cuda-xray-parser"


def corpus():
    spec = importlib.util.spec_from_file_location("parser_samples", ROOT / "rust/fixtures.py")
    samples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(samples)
    for kind in ("ptx", "sass"):
        yield kind, samples.fixture(kind)
        for seed in range(32):
            yield kind, samples.fixture(kind, seed=seed, functions=3, instructions=80)
        for text in ("", "noise\x00é", "\r\n", "/* unterminated", "α" * 10000):
            yield kind, text
    for text in (
        '.file 1 "x//fake.ptx"\n/* .target sm_89 */\n.target SM_121a\n.entry $foo() { L: ret; }',
        ".entry k() { ret; }.entry x() { bar.sync 1; }",
        ".entry a() { .reg .b32 %r<4>; { @%p1 ld.global.v2.u32 {%r1, %r2}, [p]; } ret; }",
        ".extern .entry a();\n.entry a(){ .loc 1 1 0\n @p0 bra.uni L; L: ret; }",
        ".weak .entry a() { ret; }\n.entry a(){bar.sync 0xF;}",
        ".entry k() { bar.sync " + "9" * 5000 + "; barrier.sync %r1; }",
        ".entry k() { // }\n mov.u32 %r1, 0; /* }",
        ".entry k() { bar.sync 0; }\n.entry truncated() {",
        ".entry k() { /* quote */ .pragma \"nounroll\"; @%p0\nbar.sync 2; }",
        ".entry k() { .loc 1 2 3\nld.global.u32 %r, [p];\n.loc 2 3 4\nret; }",
    ):
        yield "ptx", text
    for text in (
        "/*0*/ @UPT LDG.E.64 R0, [R2];\rFunction : k\r/*01*/ BAR.SYNC R7;",
        ".target SM_86\nFunction : foo\n/*00*/ EXIT;\nFunction : foo\n/*00*/ BAR.SYNC 0x3;",
        "Function : empty\n/*ff*/ garbage\n/*x*/ STG;\n",
        "Function : k\n/*00*/ BAR.SYNC " + "0" * 5000 + "1;",
    ):
        yield "sass", text
    # Cover existing fixtures without importing tests or executing their code.
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
                if ".entry " in text or ".target sm_" in text:
                    yield "ptx", text
                if "Function :" in text or re.search(r"/\*[0-9A-Fa-f]+\*/\s+[A-Z]", text):
                    yield "sass", text


@unittest.skipUnless(BIN.is_file(), "Build rust/Cargo.toml --release for parser parity")
class TestRustParity(unittest.TestCase):
    def test_full_statistics(self):
        for kind in ["ptx", "sass"]:
            with self.subTest(kind=kind):
                parse = parse_ptx if kind == "ptx" else parse_sass
                texts = dict.fromkeys(text for fmt, text in corpus() if fmt == kind)
                print(f"{kind}: {len(texts)} distinct inputs")
                self.assertGreaterEqual(len(texts), 40)
                for text in texts:
                    actual = subprocess.run([BIN, kind], input=text, capture_output=True, text=True, check=True, timeout=10)
                    self.assertEqual(json.loads(actual.stdout), list(parse(text)), repr(text[:240]))

    def test_cli_errors_and_determinism(self):
        for args, data in [([], b""), (["bad"], b""), (["ptx"], b"\xff"), (["sass", "extra"], b"")]:
            result = subprocess.run([BIN, *args], input=data, capture_output=True, timeout=10)
            assert result.returncode != 0 and not result.stdout and result.stderr
        kind, text = next(corpus())
        a, b = [subprocess.check_output([BIN, kind], input=text.encode(), timeout=10) for _ in range(2)]
        self.assertEqual(a, b)
