"""Automated zero-PII / secret / personal-path audit script for public repository hygiene."""
from __future__ import annotations

import re
import sys
from pathlib import Path

BANNED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.com\b|users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\(?!<USER>|YOUR_USER)[A-Za-z0-9._-]+", re.I)),
    ("macos_user_path", re.compile(r"/Users/(?!<USER>|YOUR_USER)[A-Za-z0-9._-]+/")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("modal_token", re.compile(r"\bak-[A-Za-z0-9]{16,}\b|\bas-[A-Za-z0-9]{16,}\b")),
    ("openai_token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("personal_identifier", re.compile(r"\b(vikas|ishika|leacvikas0?|leaclabsorg|credit30|crazysheet0215|savi)\b", re.I)),
    ("private_worker_url", re.compile(r"reach-hf-proxy\.[a-z0-9-]+\.workers\.dev", re.I)),
]

TEXT_EXTS = {
    ".py", ".md", ".txt", ".json", ".toml", ".yml", ".yaml", ".sh", ".js", ".ts",
    ".html", ".css", ".cfg", ".ini", ".cff",
}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "runs", "node_modules", "dist"}


def scan_repo(root: Path) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTS and path.name not in ("LICENSE", ".gitignore", ".gitattributes"):
            continue
        # Never self-match the regex definitions inside audit_pii.py itself.
        if path.name == "audit_pii.py":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for rule_name, rx in BANNED_PATTERNS:
            for match in rx.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                findings.append({
                    "file": rel.as_posix(),
                    "line": str(line_no),
                    "rule": rule_name,
                    "snippet": match.group(0)[:60],
                })
    return findings


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    findings = scan_repo(root)
    if findings:
        print(f"PII/SECRET AUDIT FAILED ({len(findings)} hit(s)) in {root}:")
        for f in findings:
            print(f"  {f['file']}:{f['line']} [{f['rule']}] {f['snippet']}")
        return 1
    print(f"PII/SECRET AUDIT PASSED: 0 findings in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
