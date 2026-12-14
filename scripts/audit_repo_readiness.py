"""Pre-commit repository readiness audit for GeoAgentic-RAG.

Validates required modules (including WebGIS, src/ops, and evals), AST syntax
without opening DuckDB connections, .gitignore coverage, secret hygiene, and
unignored binary/large artifacts.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "README.md",
    ".gitignore",
    ".env.example",
    "requirements.txt",
    "main.py",
    "webgis_app.py",
    "src/__init__.py",
    "src/config.py",
    "src/gemini_client.py",
    "src/duckdb_store.py",
    "src/ingestion.py",
    "src/tools.py",
    "src/agent.py",
    "src/ops/__init__.py",
    "src/ops/config.py",
    "src/ops/idempotency.py",
    "src/ops/telemetry.py",
    "evals/run_eval.py",
]

REQUIRED_GITIGNORE_TOKENS = [
    ".env",
    "__pycache__",
    "*.duckdb",
    "logs/",
    "*.jsonl",
    "cloudflared",
]

SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Google/Gemini API Key", re.compile(r"AIzaSy[0-9A-Za-z\-_]{30,}")),
    ("GitHub PAT", re.compile(r"gh[pousr]_[0-9A-Za-z]{30,}")),
    ("Hugging Face Token", re.compile(r"hf_[0-9A-Za-z]{25,}")),
    ("Ngrok Auth Token", re.compile(r"\b[1-9][0-9A-Za-z]{25,}_[0-9A-Za-z]{20,}\b")),
    (
        "Hardcoded API Key Assignment",
        re.compile(
            r"""(?:GOOGLE_API_KEY|GEMINI_API_KEY)\s*=\s*["'](?!your_|<|AIzaSy\.\.\.)[A-Za-z0-9\-_]{20,}["']"""
        ),
    ),
]

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "env", ".ipynb_checkpoints", ".mypy_cache", ".pytest_cache"}
TEXT_EXTS = {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".toml", ".sh", ".example", ".env", ".html", ".js"}
MAX_UNIGNORED_FILE_MB = 5.0


def _is_skipped_path(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)


def check_required_files() -> Tuple[bool, List[str]]:
    missing = [rel for rel in REQUIRED_FILES if not (REPO_ROOT / rel).is_file()]
    if missing:
        return False, [f"Missing required file: {m}" for m in missing]
    return True, [f"All {len(REQUIRED_FILES)} required project files are present."]


def check_gitignore() -> Tuple[bool, List[str]]:
    gi_path = REPO_ROOT / ".gitignore"
    if not gi_path.is_file():
        return False, [".gitignore file not found."]
    content = gi_path.read_text(encoding="utf-8", errors="ignore")
    missing_tokens = [tok for tok in REQUIRED_GITIGNORE_TOKENS if tok not in content]
    if missing_tokens:
        return False, [f".gitignore missing essential pattern: '{t}'" for t in missing_tokens]
    return True, [".gitignore covers .env, DuckDB databases, logs, JSONL traces, and tunnel binaries."]


def check_python_syntax() -> Tuple[bool, List[str]]:
    py_files = sorted(
        p for p in REPO_ROOT.rglob("*.py") if not _is_skipped_path(p.relative_to(REPO_ROOT))
    )
    errors: List[str] = []
    for py_file in py_files:
        rel = py_file.relative_to(REPO_ROOT)
        try:
            source = py_file.read_text(encoding="utf-8")
            ast.parse(source, filename=str(rel))
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {rel} (line {exc.lineno}): {exc.msg}")
    if errors:
        return False, errors
    return True, [f"AST syntax check passed for {len(py_files)} Python files (no DuckDB locks opened)."]


def check_secrets_and_config_hygiene() -> Tuple[bool, List[str]]:
    findings: List[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if _is_skipped_path(rel):
            continue
        if rel.name == ".env" or rel.name == "audit_repo_readiness.py":
            continue
        if path.suffix.lower() not in TEXT_EXTS and rel.name != ".env.example":
            continue

        text = path.read_text(encoding="utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                findings.append(f"Potential secret ({label}) detected in {rel}")

    for cfg_rel in ("src/config.py", "src/ops/config.py"):
        cfg_path = REPO_ROOT / cfg_rel
        if cfg_path.is_file():
            cfg_text = cfg_path.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"""google_api_key\s*:\s*str\s*=\s*["'][^"']+["']""", cfg_text):
                findings.append(f"{cfg_rel} defines a non-empty default string for google_api_key.")

    if findings:
        return False, findings
    return True, ["No hardcoded API keys, tokens, or insecure config defaults detected."]


def check_large_or_runtime_artifacts() -> Tuple[bool, List[str]]:
    warnings: List[str] = []
    risky_suffixes = {".duckdb", ".wal", ".shp", ".shx", ".dbf", ".gpkg", ".tif", ".tiff"}
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT)
        if _is_skipped_path(rel):
            continue
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_UNIGNORED_FILE_MB:
            warnings.append(f"Large file ({size_mb:.2f} MB) in workspace: {rel} (verify .gitignore coverage)")
        elif path.suffix.lower() in risky_suffixes or path.name == "cloudflared":
            warnings.append(f"Runtime/binary artifact in workspace: {rel} (ensure ignored before git add)")

    if warnings:
        return True, warnings
    return True, ["No oversized files or unignored runtime artifacts found."]


def run_audit() -> int:
    print("=" * 72)
    print("GeoAgentic-RAG Repository Readiness Audit")
    print(f"Root: {REPO_ROOT}")
    print("=" * 72)

    checks = [
        ("1. Required Files", check_required_files),
        ("2. .gitignore Rules", check_gitignore),
        ("3. Python AST Syntax", check_python_syntax),
        ("4. Secret & Config Hygiene", check_secrets_and_config_hygiene),
        ("5. Artifacts & File Sizes (Advisory)", check_large_or_runtime_artifacts),
    ]

    overall_ok = True
    for title, fn in checks:
        passed, messages = fn()
        status_tag = "PASS" if passed else "FAIL"
        if not passed:
            overall_ok = False
        print(f"\n[{status_tag}] {title}")
        for msg in messages:
            print(f"  - {msg}")

    print("\n" + "=" * 72)
    if overall_ok:
        print("RESULT: READY FOR GITHUB COMMIT (verify 'git status' before pushing).")
        return 0
    print("RESULT: AUDIT FAILED — resolve the FAIL items above before committing.")
    return 1


if __name__ == "__main__":
    sys.exit(run_audit())
