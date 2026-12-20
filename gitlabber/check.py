"""Compare a local directory against the loaded GitLab tree (read-only).

Expected projects are checked directly on disk at ``dest / rel`` (matching how
sync resolves paths, including case-insensitive filesystems and symlinked
directories at expected paths). Nothing is ever modified or deleted. Local
repositories without a match are reported as "not in the selected tree" because
filters (-i, -x, -g, -a) shrink the tree, so such a repository is not
necessarily obsolete.
"""

from __future__ import annotations

import logging
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

import git
import typer
from anytree import Node

from .exceptions import GitlabberError

log = logging.getLogger(__name__)

_DirId = tuple[int, int] | Path


@dataclass
class CheckResult:
    """Result of comparing a local directory with the selected GitLab tree."""

    dest: Path
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    not_in_tree: list[str] = field(default_factory=list)

    @property
    def has_differences(self) -> bool:
        """Return True if any project is missing locally or not part of the tree."""
        return bool(self.missing or self.not_in_tree)


def validate_check_dest(dest: str | Path) -> None:
    """Raise GitlabberError if dest exists and is not a readable directory."""
    target = Path(dest)
    try:
        st = target.stat()
    except FileNotFoundError:
        if not target.is_symlink():
            return
        raise GitlabberError(
            f"Check aborted: destination exists and is not a directory: {target}"
        ) from None
    except OSError as exc:
        raise GitlabberError(
            f"Check aborted: cannot access destination {target}: {exc}"
        ) from exc

    if not stat.S_ISDIR(st.st_mode):
        raise GitlabberError(
            f"Check aborted: destination exists and is not a directory: {target}"
        )
    try:
        with os.scandir(target):
            pass
    except OSError as exc:
        raise GitlabberError(
            f"Check aborted: cannot read destination {target}: {exc}"
        ) from exc


def _is_git_repo_dir(path: Path) -> bool:
    """Return True if path is a valid git repository (matches sync)."""
    try:
        if not path.is_dir():
            return False
        # Avoid GitPython overhead on plain directories.
        if not ((path / ".git").exists() or (path / "HEAD").is_file()):
            return False
        with git.Repo(path):
            return True
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return False
    except OSError as exc:
        log.warning("Could not inspect directory %s: %s", path, exc)
        return False


def _dir_identity(path: Path) -> _DirId | None:
    """Return a filesystem identity for an existing directory, or None.

    Uses ``(st_dev, st_ino)`` so paths referring to the same directory via
    case-insensitive lookup or symlinks compare equal.
    """
    try:
        st = path.stat()
        if not stat.S_ISDIR(st.st_mode):
            return None
        return (st.st_dev, st.st_ino) if st.st_ino else path.resolve()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        log.warning("Could not inspect directory %s: %s", path, exc)
        return None


def expected_project_paths(root: Node) -> set[str]:
    """Return POSIX-style relative paths for all project nodes in the tree."""
    projects: set[str] = set()
    for node in root.descendants:
        node_type = getattr(node, "type", None)
        # Legacy YAML files omit 'type'; treat untyped leaves as projects (matches git.py).
        if node_type != "project" and not (node_type is None and node.is_leaf):
            continue
        raw_path = getattr(node, "root_path", None)
        if not isinstance(raw_path, str):
            continue
        rel_path = Path(raw_path.lstrip("/")).as_posix()
        if rel_path != ".":
            projects.add(rel_path)
    return projects


def _is_scannable_dir(entry: Path) -> bool:
    if entry.name.startswith("."):
        return False
    try:
        return not entry.is_symlink() and entry.is_dir()
    except OSError as exc:
        log.warning("Could not inspect directory %s: %s", entry, exc)
        return False


def _scan_extra_local_repos(dest: Path, matched_ids: set[_DirId]) -> list[str]:
    """Collect relative paths of local git repos below dest not in matched_ids.

    Skips hidden directories and symlinks, and does not descend into repositories.
    """
    extra: list[str] = []
    stack = [dest]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError as exc:
            log.warning("Could not scan directory %s: %s", current, exc)
            continue
        for entry in entries:
            if not _is_scannable_dir(entry):
                continue
            if _is_git_repo_dir(entry):
                repo_id = _dir_identity(entry)
                if repo_id is None or repo_id not in matched_ids:
                    extra.append(entry.relative_to(dest).as_posix())
            else:
                stack.append(entry)
    return extra


def check_local_tree(root: Node, dest: str | Path) -> CheckResult:
    """Compare a local destination directory against the loaded GitLab tree."""
    dest_path = Path(dest)
    expected = sorted(expected_project_paths(root))

    if not dest_path.is_dir():
        return CheckResult(dest=dest_path, matched=[], missing=expected, not_in_tree=[])

    matched: list[str] = []
    missing: list[str] = []
    matched_ids: set[_DirId] = set()

    for rel in expected:
        candidate = dest_path / rel
        if _is_git_repo_dir(candidate):
            matched.append(rel)
            identity = _dir_identity(candidate)
            if identity is not None:
                matched_ids.add(identity)
        else:
            missing.append(rel)

    not_in_tree = _scan_extra_local_repos(dest_path, matched_ids)

    return CheckResult(
        dest=dest_path,
        matched=matched,
        missing=missing,
        not_in_tree=sorted(not_in_tree),
    )


def print_check_report(result: CheckResult) -> None:
    """Print a concise, human-readable check report."""
    typer.echo(f"Checking local directory against selected GitLab tree: {result.dest}")
    if not result.dest.exists():
        typer.secho("Directory does not exist, nothing is cloned yet.", fg=typer.colors.YELLOW)
    typer.echo("")

    if not result.has_differences:
        count = len(result.matched)
        noun = "repository" if count == 1 else "repositories"
        typer.secho(
            f"✓ Local directory matches the selected tree ({count} {noun} in sync).",
            fg=typer.colors.GREEN,
        )
        return

    typer.secho(f"✓ In sync: {len(result.matched)}", fg=typer.colors.GREEN)

    if result.missing:
        typer.echo("")
        typer.secho(
            f"Missing locally ({len(result.missing)}) - in the selected tree, not cloned:",
            fg=typer.colors.CYAN,
            bold=True,
        )
        for rel in result.missing:
            typer.secho(f"  + {rel}", fg=typer.colors.CYAN)

    if result.not_in_tree:
        typer.echo("")
        typer.secho(
            f"Not in the selected tree ({len(result.not_in_tree)}) - "
            "may be filtered out (-i/-x/-g/-a), moved, deleted or unrelated:",
            fg=typer.colors.YELLOW,
            bold=True,
        )
        for rel in result.not_in_tree:
            typer.secho(f"  ? {rel}", fg=typer.colors.YELLOW)

    typer.echo("")
    typer.echo(
        f"Summary: {len(result.matched)} in sync, "
        f"{len(result.missing)} missing, "
        f"{len(result.not_in_tree)} not in the selected tree"
    )
