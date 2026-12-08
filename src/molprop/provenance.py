"""Run provenance: what produced a number, and from what.

Each pipeline stage appends an entry to a manifest holding the git commit, the
package versions, the config used, and a SHA-256 of every file read or written.
Re-running the pipeline on the same inputs gives the same checksums; a changed
checksum shows exactly which stage's inputs moved.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TRACKED_PACKAGES = (
    "rdkit",
    "pandas",
    "numpy",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "PyYAML",
)


def file_checksum(path: str | Path, chunk_size: int = 1 << 20) -> str | None:
    """SHA-256 of a file, or ``None`` if it does not exist."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo_root: str | Path | None = None) -> str | None:
    """Current commit hash, with ``-dirty`` appended if the tree has changes."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None
    return f"{commit}-dirty" if status else commit


def package_versions() -> dict[str, str]:
    """Installed versions of the packages whose behaviour affects results."""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - Python < 3.8
        return {}
    versions: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


class RunManifest:
    """Collects provenance for one pipeline run and writes it as JSON."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.config = config or {}
        self.stages: list[dict[str, Any]] = []
        self.environment = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": package_versions(),
            "git_commit": git_commit(),
        }

    def record_stage(
        self,
        name: str,
        inputs: list[str | Path] | None = None,
        outputs: list[str | Path] | None = None,
        metrics: dict[str, Any] | None = None,
        notes: str | None = None,
    ) -> None:
        """Append one stage: what it read, what it wrote, what it measured."""
        self.stages.append(
            {
                "stage": name,
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "inputs": [
                    {"path": str(p), "sha256": file_checksum(p)} for p in (inputs or [])
                ],
                "outputs": [
                    {"path": str(p), "sha256": file_checksum(p)} for p in (outputs or [])
                ],
                "metrics": metrics or {},
                "notes": notes,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "environment": self.environment,
            "config": self.config,
            "stages": self.stages,
        }

    def write(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=False, default=str)
        return out_path

    @staticmethod
    def append_to(path: str | Path, manifest: "RunManifest") -> Path:
        """Merge a manifest's stages into an existing file, keeping history."""
        out_path = Path(path)
        history: list[dict[str, Any]] = []
        if out_path.is_file():
            try:
                with open(out_path, "r", encoding="utf-8") as handle:
                    existing = json.load(handle)
                history = existing.get("runs", [])
            except (json.JSONDecodeError, OSError):
                history = []
        history.append(manifest.to_dict())
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump({"runs": history}, handle, indent=2, default=str)
        return out_path
