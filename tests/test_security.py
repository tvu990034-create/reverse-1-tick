from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
SENSITIVE_PATTERNS = [
    re.compile(rb"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
]


def test_repository_text_files_contain_no_embedded_credential_material():
    excluded = {".git", ".venv", "__pycache__", ".pytest_cache", "data/raw"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in excluded for part in path.parts):
            continue
        if path.suffix.lower() in {".pyc", ".gz", ".parquet", ".zip"}:
            continue
        content = path.read_bytes()
        for pattern in SENSITIVE_PATTERNS:
            assert not pattern.search(content), f"possible credential material in {path.relative_to(ROOT)}"
