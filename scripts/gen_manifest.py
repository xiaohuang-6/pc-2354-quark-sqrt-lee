# SPDX-License-Identifier: Apache-2.0
"""Deterministic SHA-256 manifest generator & verifier for PC-2354."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402


def collect_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "manifest.json" or rel.startswith(".git/") or "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        out.append(p)
    return out


def build_manifest(root: Path) -> dict:
    files = {}
    for p in collect_files(root):
        rel = p.relative_to(root).as_posix()
        files[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "schema": "pc-manifest/1",
        "problem": "PC-2354",
        "file_count": len(files),
        "files": files,
    }


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "generate"
    mpath = _common.REPO_ROOT / "manifest.json"
    if mode == "generate":
        m = build_manifest(_common.REPO_ROOT)
        _common.write_json(mpath, m)
        print(f"MANIFEST_GENERATED: {m['file_count']} files")
    elif mode == "verify":
        expected = json.loads(mpath.read_text(encoding="utf-8"))
        actual = build_manifest(_common.REPO_ROOT)
        assert expected == actual, f"Manifest mismatch: expected {expected['file_count']} vs actual {actual['file_count']}"
        print(f"MANIFEST_VERIFIED: {actual['file_count']} files")
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
