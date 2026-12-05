"""I/O: the attempt directory on the host (created, handed to the container user, listed, removed)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from xgpu_agent.attempt import AttemptPaths


def prepare(paths: AttemptPaths) -> None:
    paths.work.mkdir(parents=True, exist_ok=True)
    if paths.output_dir is not None:
        paths.output_dir.mkdir(parents=True, exist_ok=True)


def hand_over(paths: AttemptPaths, user: tuple[int, int] | None) -> None:
    """Gives the attempt directory to the container user. Only a root agent needs (and may) do it;
    otherwise the container runs as the agent's own user (see ``container.resolve_user``)."""
    if user is None or os.geteuid() != 0:
        return
    uid, gid = user
    for directory, subdirs, files in os.walk(paths.root):
        os.chown(directory, uid, gid)
        for name in (*subdirs, *files):
            os.chown(os.path.join(directory, name), uid, gid, follow_symlinks=False)


def output_files(output_dir: Path) -> list[tuple[Path, str]]:
    """(host file, name relative to the output dir, '/'-separated), sorted for stable uploads.
    Symlinks are skipped: a container must not make the agent upload files from outside its directory."""
    if not output_dir.is_dir():
        return []
    return [
        (p, p.relative_to(output_dir).as_posix())
        for p in sorted(output_dir.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ]


def remove(paths: AttemptPaths) -> None:
    shutil.rmtree(paths.root, ignore_errors=True)
