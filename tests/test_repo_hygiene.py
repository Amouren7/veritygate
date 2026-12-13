"""Repository hygiene checks for the publishable open-source artefact.

These checks are intentionally independent of the runtime code: they protect
the promise that the repository contains no emoji, no secrets, no personal
contact data and the expected community files.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".toml",
    ".json",
    ".jsonl",
    ".html",
    ".css",
    ".js",
    ".txt",
    ".cfg",
    ".ini",
}

SKIP_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}

EMOJI_RANGES = (
    (0x1F000, 0x1FAFF),
    (0x2600, 0x27BF),
    (0x2B00, 0x2BFF),
    (0xFE00, 0xFE0F),
    (0x1F1E6, 0x1F1FF),
)

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----"),
)

CONTACT_PATTERNS = (
    re.compile(r"[\w.+-]+@(?:gmail|qq|163|126|outlook|hotmail)\.com", re.IGNORECASE),
    re.compile(r"\b1[3-9]\d{9}\b"),
)


def _text_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        files.append(path)
    return files


def test_required_community_files_exist() -> None:
    required = [
        "LICENSE",
        "pyproject.toml",
        ".gitignore",
        "README.md",
        "README_CN.md",
        ".github/workflows/ci.yml",
        "docs/ARCHITECTURE.md",
        "docs/VERIFICATION.md",
    ]
    missing = [name for name in required if not (ROOT / name).is_file()]
    assert missing == [], f"missing community files: {missing}"


def test_no_emoji_in_text_files() -> None:
    offenders: list[str] = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for char in text:
            code = ord(char)
            if any(low <= code <= high for low, high in EMOJI_RANGES):
                offenders.append(f"{path.relative_to(ROOT)} contains U+{code:04X}")
                break
    assert offenders == [], "emoji found: " + "; ".join(offenders)


@pytest.mark.parametrize("pattern", SECRET_PATTERNS, ids=lambda item: item.pattern[:24])
def test_no_hardcoded_secrets(pattern: re.Pattern[str]) -> None:
    offenders: list[str] = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if pattern.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"possible hardcoded secret in {offenders}"


@pytest.mark.parametrize("pattern", CONTACT_PATTERNS, ids=lambda item: item.pattern[:24])
def test_no_personal_contact_data(pattern: re.Pattern[str]) -> None:
    offenders: list[str] = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if pattern.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"personal contact pattern found in {offenders}"


def test_readme_contains_quickstart_and_mcp() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install" in readme
    assert "verity_check_draft" in readme
    assert "Brier" in readme
