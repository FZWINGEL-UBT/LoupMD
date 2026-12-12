#!/usr/bin/env python3
"""Offline static audit for ROCm/HIP portability across src/, codegen/, and loupmd/export/gen_product.py.

Checks three invariants:
  1. No raw warp-sync intrinsics (__shfl*_sync, __ballot_sync, __any_sync, __all_sync,
     __syncwarp, __activemask) or `warpSize` outside src/gpu_api.hpp and src/gpu_compat.cuh
     (ignoring C/C++ comments and string literals, and Python comments/docstrings).
  2. No raw CUDA headers (<cuda_runtime.h>, <cuda_runtime_api.h>, <cublas_v2.h>, <cublasLt.h>,
     <cuda_fp16.h>, <cuda_bf16.h>, <cufft.h>, <nvrtc.h>, <cuda.h>) outside src/gpu_api.hpp,
     src/gpu_compat.cuh, or an explicit `#if !defined(LOUP_HIP)` / `#ifndef LOUP_HIP` block.
  3. No inline `asm` / `__asm__` or `nvcuda::wmma` outside an explicit `#if !defined(LOUP_HIP)`
     (or `#ifdef __CUDA_ARCH__`) guard.

Usage:
  python3 tools/check_rocm_port.py                    # audit default repo targets
  python3 tools/check_rocm_port.py path1 path2 ...    # audit explicit files/directories
"""
from __future__ import annotations

import argparse
import ast
import io
import os
import re
import sys
import time
import tokenize
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CPP_SUFFIXES = {".cu", ".cuh", ".hpp", ".h", ".cpp"}
EXEMPT_RELATIVE = {"src/gpu_api.hpp", "src/gpu_compat.cuh"}

RAW_WARP_RE = re.compile(
    r"\b(?:__shfl[a-z_]*_sync|__ballot_sync|__any_sync|__all_sync|__syncwarp|__activemask|warpSize)\b"
)
RAW_CUDA_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]'
    r"(cuda_runtime\.h|cuda_runtime_api\.h|cublas_v2\.h|cublasLt\.h|"
    r"cuda_fp16\.h|cuda_bf16\.h|cufft\.h|nvrtc\.h|cuda\.h)"
    r'[>"]'
)
ASM_WMMA_RE = re.compile(r"\b(?:asm|__asm__|__asm)\b|\bnvcuda\s*::\s*wmma\b")
FAST_TRIGGER_RE = re.compile(
    r"__shfl|__ballot_sync|__any_sync|__all_sync|__syncwarp|__activemask|warpSize"
    r"|cuda_runtime|cublas|cuda_fp16|cuda_bf16|cufft\.h|nvrtc\.h|cuda\.h"
    r"|\b(?:asm|__asm__|__asm)\b|wmma"
)
PREPROC_RE = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$")

_CPP_TOKEN_RE = re.compile(
    r"(?P<block_comment>/\*[\s\S]*?\*/)"
    r"|(?P<line_comment>//[^\n]*)"
    r'|(?P<raw_string>R"(?P<raw_delim>[A-Za-z0-9_]{0,16})\([\s\S]*?\)(?P=raw_delim)")'
    r'|(?P<string>"(?:\\.|[^"\\\n])*")'
    r"|(?P<char>'(?:\\.|[^'\\\n])*')"
)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    token: str
    snippet: str


def strip_cpp(text: str) -> tuple[str, str]:
    """Return ``(no_comments, no_comments_or_strings)`` preserving exact line numbers."""
    def _rep_comments(m: re.Match[str]) -> str:
        if m.group("block_comment") is not None:
            return "\n" * m.group(0).count("\n")
        if m.group("line_comment") is not None:
            return ""
        return m.group(0)

    def _rep_all(m: re.Match[str]) -> str:
        s = m.group(0)
        if "\n" in s:
            return "\n" * s.count("\n")
        return " "

    no_comments = _CPP_TOKEN_RE.sub(_rep_comments, text)
    no_strings = _CPP_TOKEN_RE.sub(_rep_all, text)
    return no_comments, no_strings


def _classify_atom(atom: str) -> tuple[bool, bool]:
    """Classify a single preprocessor conjunct as ``(is_cuda_only, is_hip_only)``."""
    s = atom.strip()
    while s.startswith("(") and s.endswith(")"):
        # Strip matching outer parens only if balanced across the whole expression.
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i != len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break

    if re.search(r"!\s*defined\s*\(\s*LOUP_HIP\s*\)|!\s*defined\s+LOUP_HIP\b", s):
        return True, False
    if re.search(
        r"(?<!\!)\bdefined\s*\(\s*(?:__CUDA_ARCH__|__NVCC__|__CUDACC_RTC__)\s*\)"
        r"|(?<!\!)\bdefined\s+(?:__CUDA_ARCH__|__NVCC__|__CUDACC_RTC__)\b",
        s,
    ):
        return True, False
    if re.fullmatch(r"__CUDA_ARCH__", s):
        return True, False
    m_arch = re.search(r"\b__CUDA_ARCH__\s*(>=|>|==|!=)\s*(\d+)\b", s)
    if m_arch:
        op, num = m_arch.group(1), int(m_arch.group(2))
        if (op == ">=" and num >= 1) or (op in (">", "!=") and num >= 0) or (op == "==" and num >= 1):
            return True, False

    if re.search(
        r"(?<!\!)\bdefined\s*\(\s*(?:LOUP_HIP|__HIP_DEVICE_COMPILE__|__HIPCC__|__HIPCC_RTC__|__AMDGCN__)\s*\)"
        r"|(?<!\!)\bdefined\s+(?:LOUP_HIP|__HIP_DEVICE_COMPILE__|__HIPCC__|__HIPCC_RTC__|__AMDGCN__)\b",
        s,
    ):
        return False, True
    if re.fullmatch(r"LOUP_HIP|__HIP_DEVICE_COMPILE__|__HIPCC__|__AMDGCN__", s):
        return False, True
    return False, False


def _split_top_level(expr: str, op: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    k = len(op)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and expr[i : i + k] == op:
            parts.append(expr[start:i])
            start = i + k
            i += k
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def classify_preproc(directive: str, expr: str) -> tuple[bool, bool]:
    """Return ``(is_cuda_only, is_hip_only)`` for ``#if``/``#ifdef``/``#ifndef``/``#elif``."""
    expr = expr.strip()
    if directive == "ifndef":
        tok = expr.split()[0] if expr else ""
        return (tok == "LOUP_HIP"), False
    if directive == "ifdef":
        tok = expr.split()[0] if expr else ""
        if tok in ("__CUDA_ARCH__", "__NVCC__", "__CUDACC_RTC__"):
            return True, False
        if tok in ("LOUP_HIP", "__HIP_DEVICE_COMPILE__", "__HIPCC__", "__HIPCC_RTC__", "__AMDGCN__"):
            return False, True
        return False, False

    # #if / #elif: disjunction of conjunctions
    disjuncts = _split_top_level(expr, "||")
    all_cuda = True
    all_hip = True
    for d in disjuncts:
        conjuncts = _split_top_level(d, "&&")
        c_hit = False
        h_hit = False
        for c in conjuncts:
            is_c, is_h = _classify_atom(c)
            c_hit = c_hit or is_c
            h_hit = h_hit or is_h
        all_cuda = all_cuda and c_hit
        all_hip = all_hip and h_hit
    return all_cuda, all_hip


class PreprocTracker:
    """Tracks nested `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` CUDA-only guards."""

    def __init__(self) -> None:
        self.stack: list[dict[str, bool]] = []

    @property
    def in_cuda_only(self) -> bool:
        return any(frame["cuda_only"] for frame in self.stack)

    def feed(self, line: str) -> bool:
        m = PREPROC_RE.match(line)
        if not m:
            return False
        directive, expr = m.group(1), m.group(2)
        if directive in ("if", "ifdef", "ifndef"):
            is_c, is_h = classify_preproc(directive, expr)
            self.stack.append({"cuda_only": is_c, "hip_only": is_h, "prior_hip_only": is_h})
        elif directive == "elif":
            if self.stack:
                top = self.stack[-1]
                is_c, is_h = classify_preproc("if", expr)
                if top["prior_hip_only"]:
                    # A prior `#if defined(LOUP_HIP)` was false, so `!defined(LOUP_HIP)` holds here.
                    is_c = True
                    is_h = False
                top["cuda_only"] = is_c
                top["hip_only"] = is_h
                top["prior_hip_only"] = top["prior_hip_only"] or is_h
        elif directive == "else":
            if self.stack:
                top = self.stack[-1]
                if top["prior_hip_only"]:
                    top["cuda_only"] = True
                    top["hip_only"] = False
                else:
                    top["cuda_only"] = False
                    top["hip_only"] = False
        elif directive == "endif":
            if self.stack:
                self.stack.pop()
        return True


def _display_path(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            try:
                return path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                pass
    return path.as_posix()


def audit_cpp_text(text: str, rel_path: str) -> list[Finding]:
    """Audit C++/CUDA/HIP source text."""
    if rel_path in EXEMPT_RELATIVE or not FAST_TRIGGER_RE.search(text):
        return []
    no_comments, no_strings = strip_cpp(text)
    raw_lines = text.splitlines()
    nc_lines = no_comments.splitlines()
    ns_lines = no_strings.splitlines()

    findings: list[Finding] = []
    tracker = PreprocTracker()

    for idx, (nc_line, ns_line) in enumerate(zip(nc_lines, ns_lines), start=1):
        if "#" in nc_line:
            if tracker.feed(nc_line):
                continue
            m_inc = RAW_CUDA_INCLUDE_RE.match(nc_line)
            if m_inc and not tracker.in_cuda_only:
                snippet = raw_lines[idx - 1].strip() if idx - 1 < len(raw_lines) else nc_line.strip()
                findings.append(Finding(rel_path, idx, "raw-cuda-include", m_inc.group(1), snippet))

        if not FAST_TRIGGER_RE.search(ns_line):
            continue

        snippet = raw_lines[idx - 1].strip() if idx - 1 < len(raw_lines) else nc_line.strip()

        for m_warp in RAW_WARP_RE.finditer(ns_line):
            findings.append(Finding(rel_path, idx, "raw-warp-primitive", m_warp.group(0), snippet))

        if not tracker.in_cuda_only:
            for m_asm in ASM_WMMA_RE.finditer(ns_line):
                findings.append(Finding(rel_path, idx, "unguarded-asm-wmma", m_asm.group(0), snippet))

    return findings


def _python_docstring_lines(text: str) -> set[int]:
    """Return 1-based line numbers belonging to module/class/function docstrings."""
    lines: set[int] = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    end = getattr(val, "end_lineno", val.lineno)
                    for ln in range(val.lineno, end + 1):
                        lines.add(ln)
    return lines


def _extract_string_segments(tok_str: str, start_line: int) -> list[tuple[int, str]]:
    """Expand a Python string literal token into ``(source_line, emitted_line)`` segments."""
    # Evaluate simple string literals; fall back to raw text stripping quotes for f-strings.
    prefix_match = re.match(r"^[rRuUbBfF]{0,2}", tok_str)
    prefix = (prefix_match.group(0) if prefix_match else "").lower()
    body = tok_str[len(prefix) :]
    if body.startswith(('"""', "'''")):
        inner = body[3:-3]
    elif body.startswith(('"', "'")):
        inner = body[1:-1]
    else:
        inner = body

    if "f" not in prefix:
        try:
            evaluated = ast.literal_eval(tok_str)
            if isinstance(evaluated, str):
                inner = evaluated
        except (SyntaxError, ValueError):
            pass
    else:
        # Unescape literal `\n` in single-line f-strings while keeping raw newlines intact.
        inner = inner.replace("\\n", "\n").replace('\\"', '"')

    # Map lines back: if the source token spanned multiple physical lines, advance line numbers accordingly;
    # if it was a single-line string containing `\n` escapes, attribute all segments to start_line.
    phys_newlines = tok_str.count("\n")
    out: list[tuple[int, str]] = []
    if phys_newlines > 0:
        for offset, seg in enumerate(inner.splitlines()):
            out.append((start_line + min(offset, phys_newlines), seg))
    else:
        for seg in inner.splitlines():
            out.append((start_line, seg))
    return out


def audit_python_codegen_text(text: str, rel_path: str) -> list[Finding]:
    """Audit emitted CUDA/C++ snippets inside Python codegen scripts (ignoring Python comments/docstrings)."""
    doc_lines = _python_docstring_lines(text)
    raw_lines = text.splitlines()
    findings: list[Finding] = []
    tracker = PreprocTracker()

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except tokenize.TokenError:
        return findings

    for tok in tokens:
        if tok.type != tokenize.STRING:
            continue
        start_line = tok.start[0]
        if start_line in doc_lines:
            continue
        for src_line, seg in _extract_string_segments(tok.string, start_line):
            # Ignore emitted C++ single-line comments inside templates.
            code_part = seg.split("//", 1)[0]
            if tracker.feed(code_part):
                continue
            snippet = raw_lines[src_line - 1].strip() if 0 <= src_line - 1 < len(raw_lines) else seg.strip()

            m_inc = RAW_CUDA_INCLUDE_RE.match(code_part)
            if m_inc and not tracker.in_cuda_only:
                findings.append(Finding(rel_path, src_line, "raw-cuda-include", m_inc.group(1), snippet))

            for m_warp in RAW_WARP_RE.finditer(code_part):
                findings.append(Finding(rel_path, src_line, "raw-warp-primitive", m_warp.group(0), snippet))

            if not tracker.in_cuda_only:
                # In Python codegen strings, only flag actual inline-asm / WMMA statements (avoid prose words).
                if re.search(r"\b(?:asm|__asm__|__asm)\s*(?:volatile\s*)?\(|\bnvcuda\s*::\s*wmma\b", code_part):
                    tok_m = re.search(r"\b(?:asm|__asm__|__asm)\b|\bnvcuda\s*::\s*wmma\b", code_part)
                    findings.append(
                        Finding(rel_path, src_line, "unguarded-asm-wmma", tok_m.group(0) if tok_m else "asm", snippet)
                    )
    return findings


def audit_file(path: Path, root: Path | None = ROOT) -> list[Finding]:
    """Audit a single C++/CUDA/HIP or Python codegen file."""
    rel = _display_path(path, root)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in CPP_SUFFIXES:
        return audit_cpp_text(text, rel)
    if path.suffix == ".py":
        return audit_python_codegen_text(text, rel)
    return []


def collect_targets(paths: list[Path], root: Path = ROOT) -> list[Path]:
    if not paths:
        candidates = [root / "src", root / "codegen", root / "loupmd" / "export" / "gen_product.py"]
        paths = [p for p in candidates if p.exists()]
    files: list[Path] = []
    for p in paths:
        if p.is_file():
            if p.suffix in CPP_SUFFIXES or p.suffix == ".py":
                files.append(p)
        elif p.is_dir():
            dir_files: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
                base = Path(dirpath)
                for fn in sorted(filenames):
                    suf = os.path.splitext(fn)[1]
                    if suf in CPP_SUFFIXES or suf == ".py":
                        dir_files.append(base / fn)
            dir_files.sort()
            files.extend(dir_files)
    return files


def audit_tree(paths: list[Path] | None = None, root: Path = ROOT) -> tuple[list[Path], list[Finding]]:
    files = collect_targets(paths or [], root=root)
    findings: list[Finding] = []
    for f in files:
        findings.extend(audit_file(f, root=root))
    return files, findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static ROCm/HIP portability audit for LoupMD.")
    parser.add_argument("paths", nargs="*", type=Path, help="Files or directories to audit (default: src/ codegen/ gen_product.py)")
    parser.add_argument("--quiet", "-q", action="store_true", help="Only print failing files and summary")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    files, findings = audit_tree(args.paths, root=ROOT)
    dt = time.perf_counter() - t0

    by_file: dict[str, list[Finding]] = {}
    for f in findings:
        by_file.setdefault(f.path, []).append(f)

    for path in files:
        rel = _display_path(path, ROOT)
        errs = by_file.get(rel, [])
        if errs:
            print(f"[FAIL] {rel} ({len(errs)} issue{'s' if len(errs) != 1 else ''})")
            for e in errs:
                print(f"  {e.path}:{e.line}: [{e.rule}] {e.token}  |  {e.snippet}")
        elif not args.quiet:
            note = " (portability layer)" if rel in EXEMPT_RELATIVE else ""
            print(f"[ ok ] {rel}{note}")

    n_fail_files = len(by_file)
    print(
        f"\nROCm port audit: {len(files)} files checked in {dt:.2f}s — "
        f"{len(findings)} issue(s) across {n_fail_files} file(s)."
    )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
