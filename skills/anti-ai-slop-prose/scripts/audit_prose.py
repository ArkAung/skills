#!/usr/bin/env python3
"""Scan Markdown, HTML, and React/TypeScript UI files for AI-slop prose patterns.

Stdlib-only CLI intended for the anti-ai-slop-prose skill.
For code files (.ts, .tsx, .jsx), extracts visible string literals and JSX text
while ignoring imports, comments, class names, and JS boolean negation syntax.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from dataclasses import dataclass

SUPPORTED_EXTS = {".md", ".mdx", ".txt", ".html", ".htm", ".ts", ".tsx", ".jsx"}
CODE_EXTS = {".ts", ".tsx", ".jsx"}

EM_DASH = "\u2014"
EN_DASH = "\u2013"


@dataclass(frozen=True)
class Finding:
    severity: str  # "ERROR" or "WARN"
    rule: str
    path: str
    line: int
    snippet: str


@dataclass(frozen=True)
class PatternRule:
    rule: str
    severity: str
    regex: re.Pattern[str]


RULES: tuple[PatternRule, ...] = (
    PatternRule("EM_EN_DASH", "ERROR", re.compile(f"[{EM_DASH}{EN_DASH}]")),
    PatternRule(
        "NEG_PARALLEL",
        "ERROR",
        re.compile(
            r"\bit is not\b[^.!?\n]{1,80}\b(?:,|;)\s*it is\b"
            r"|\b(?:shows?|saves?|reuses?|changes?|measures?|solves?|builds?|optimizes?)\b"
            r"[^.!?\n]{1,80},\s*not\s+[a-z]"
            r"|\bnot\s+just\b[^.!?\n]{1,60},\s*(?:but|it)\b"
            r"|\bneither\b[^.!?\n]{1,60}\bnor\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        "CLICHE_WORD",
        "ERROR",
        re.compile(
            r"\b(?:"
            r"delve|delving|tapestry|unlock|unlocks|unlocking|seamless|seamlessly|"
            r"leverage|leverages|leveraging|harness|harnesses|pivotal|game-changer|"
            r"testament|groundbreaking|non-negotiable|realm|underscores?|underscoring|"
            r"showcases?|showcasing|quietly|silently|subtly|remarkably|"
            r"here is the catch|that is where things get tricky|the trouble starts|"
            r"the bill arrives"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        "FILLER_COACHING",
        "ERROR",
        re.compile(
            r"\b(?:"
            r"exact same|every single|directly below|strictly up to|all the way to|"
            r"from start to finish|directly in your hands|try this|"
            r"what you are seeing|right intuition|interesting guess|close second|"
            r"peek at|transparency note|predict before testing|start here"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        "GIMMICK_ANTHRO",
        "ERROR",
        re.compile(
            r"\b(?:"
            r"change their minds|changes its mind|thinking time|tug-of-war|"
            r"switchboard|brain surgery|fool you|reminding the|do not forget|"
            r"real trained|real photo|real gpu|in real time"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    PatternRule(
        "TRAILING_ING",
        "WARN",
        re.compile(
            r",\s+(?:explaining|highlighting|ensuring|enabling|leaving|creating|"
            r"showcasing|underscoring|allowing|making)\s+",
            re.IGNORECASE,
        ),
    ),
)

# Strings that are clearly technical CSS/SVG/URL/attribute values in TSX/TS.
SKIP_LITERAL_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3,8}|rgba?\(|https?://|\./|\.\./|/[a-zA-Z0-9_./-]*$|[a-z0-9_.:-]+$)"
)
COMMENT_LINE_RE = re.compile(r"^\s*(?://|/\*|\*)")
IMPORT_EXPORT_TYPE_RE = re.compile(r"^\s*(?:import|export\s+type|type|interface)\b")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
HTML_TAG_RE = re.compile(r"<[^>]+>")
EXCLAMATION_PROSE_RE = re.compile(r"[A-Za-z0-9)\]'\"%]!(?=[\s.,;:)'\"<]|$)")
JSX_TEXT_RE = re.compile(r">([^<>{]+)<")
STRING_LIT_RE = re.compile(r"""(?:"([^"\\\n]{2,})"|'([^'\\\n]{2,})')""")
NON_PROSE_ATTR_RE = re.compile(
    r"""\b(?:className|id|key|href|src|d|viewBox|fill|stroke|type|role|style|fontFamily|color|background|transform|markerEnd|textAnchor|dominantBaseline)\s*=\s*["'][^"']*["']"""
)


def is_ignored_line(line: str) -> bool:
    return "audit:ignore" in line


def strip_markdown_code(line: str) -> str:
    return INLINE_CODE_RE.sub("", line)


def extract_code_prose_segments(line: str) -> list[str]:
    """Extract likely user-visible text fragments from a TS/TSX/JSX line."""
    if COMMENT_LINE_RE.match(line) or IMPORT_EXPORT_TYPE_RE.match(line):
        return []
    # Strip trailing single-line comments carefully outside URLs.
    cleaned = re.sub(r"(?<!:)//.*$", "", line)
    cleaned = NON_PROSE_ATTR_RE.sub("", cleaned)

    segments: list[str] = []
    # Extract string literals that contain whitespace or punctuation (likely prose/labels).
    for m in STRING_LIT_RE.finditer(cleaned):
        val = (m.group(1) or m.group(2) or "").strip()
        if not val or SKIP_LITERAL_RE.match(val):
            continue
        if " " in val or val.endswith((".", "?", "!")):
            segments.append(val)

    # Extract raw JSX text between tags.
    for m in JSX_TEXT_RE.finditer(cleaned):
        val = m.group(1).strip()
        if val and not SKIP_LITERAL_RE.match(val):
            segments.append(val)

    # Also handle multiline JSX bare text lines (no code syntax delimiters).
    stripped = cleaned.strip()
    if (
        not segments
        and stripped
        and not any(tok in stripped for tok in ("=>", "const ", "let ", "return ", "if (", "for (", "=== ", "!== ", "&&", "||", "{", "}", "<", ">", ";"))
        and re.search(r"[A-Za-z]{2,}\s+[A-Za-z]{2,}", stripped)
    ):
        segments.append(stripped)

    return segments


def extract_html_segments(line: str) -> list[str]:
    # Check meta description content="..." as well as visible body text.
    segments: list[str] = []
    for m in re.finditer(r'content\s*=\s*"([^"]+)"', line, re.IGNORECASE):
        if " " in m.group(1):
            segments.append(m.group(1).strip())
    text = HTML_TAG_RE.sub(" ", line).strip()
    if text and not line.strip().startswith("<!--"):
        segments.append(text)
    return segments


def scan_text(text: str, path: pathlib.Path) -> list[Finding]:
    findings: list[Finding] = []
    ext = path.suffix.lower()
    in_fence = False
    in_ignore_block = False

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if "audit:ignore-start" in raw_line:
            in_ignore_block = True
            continue
        if "audit:ignore-end" in raw_line:
            in_ignore_block = False
            continue
        if in_ignore_block or is_ignored_line(raw_line):
            continue

        if ext in {".md", ".mdx"} and raw_line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        if ext in CODE_EXTS:
            segments = extract_code_prose_segments(raw_line)
        elif ext in {".html", ".htm"}:
            segments = extract_html_segments(raw_line)
        else:
            segments = [strip_markdown_code(raw_line)]

        seen_rules: set[str] = set()
        for seg in segments:
            for pr in RULES:
                if pr.rule in seen_rules:
                    continue
                m = pr.regex.search(seg)
                if m:
                    seen_rules.add(pr.rule)
                    snippet = seg if len(seg) <= 110 else seg[:107] + "..."
                    findings.append(Finding(pr.severity, pr.rule, str(path), lineno, snippet))

            if "EXCLAMATION" not in seen_rules:
                # Ignore markdown image syntax ![alt](url) and HTML comments <!-- -->.
                seg_no_md_img = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", seg)
                if EXCLAMATION_PROSE_RE.search(seg_no_md_img):
                    seen_rules.add("EXCLAMATION")
                    snippet = seg if len(seg) <= 110 else seg[:107] + "..."
                    findings.append(Finding("ERROR", "EXCLAMATION", str(path), lineno, snippet))

    return findings


def iter_target_files(targets: list[str]) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    skip_dirs = {"node_modules", "dist", "build", ".git", "__pycache__", ".venv", "ort"}
    for raw in targets:
        p = pathlib.Path(raw)
        if not p.exists():
            print(f"WARN: path does not exist: {p}", file=sys.stderr)
            continue
        if p.is_file():
            paths.append(p)
        else:
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTS:
                    if not any(part in skip_dirs for part in child.parts):
                        paths.append(child)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit prose and UI files for AI-slop patterns.")
    parser.add_argument("paths", nargs="+", help="Files or directories to scan.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any ERROR finding is reported.")
    parser.add_argument("--warnings-as-errors", action="store_true", help="Exit 1 on WARN findings as well.")
    args = parser.parse_args(argv)

    files = iter_target_files(args.paths)
    all_findings: list[Finding] = []
    for f in files:
        try:
            content = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        all_findings.extend(scan_text(content, f))

    for item in all_findings:
        print(f"{item.severity} [{item.rule}] {item.path}:{item.line}: {item.snippet}")

    errors = sum(1 for x in all_findings if x.severity == "ERROR")
    warns = sum(1 for x in all_findings if x.severity == "WARN")
    print(f"Scanned {len(files)} file(s): {errors} error(s), {warns} warning(s).")

    if args.strict and errors > 0:
        return 1
    if args.warnings_as_errors and (errors > 0 or warns > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
