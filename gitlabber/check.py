"""Compare a local directory against the loaded GitLab tree (read-only).

Local repositories are compared with the tree by their expected relative path
only. Nothing is ever modified or deleted. Local repositories without a match
are reported as "not in the selected tree" because filters (-i, -x, -g, -a)
shrink the tree, so such a repository is not necessarily obsolete.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import typer
from anytree import Node

log = logging.getLogger(__name__)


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


def _is_git_repo_dir(path: Path) -> bool:
    """Return True for normal (.git dir/file) and bare/mirror repositories."""
    if not path.is_dir():
        return False
    if (path / ".git").exists():
        return True
    return (
        (path / "HEAD").is_file()
        and (path / "objects").is_dir()
        and (path / "refs").is_dir()
    )


def expected_project_paths(root: Node) -> set[str]:
    """Return POSIX-style relative paths for all project nodes in the tree."""
    projects: set[str] = set()
    for node in root.descendants:
        if getattr(node, "type", None) != "project":
            continue
        rel_path = Path(getattr(node, "root_path", "").lstrip("/")).as_posix()
        if rel_path not in ("", "."):
            projects.add(rel_path)
    return projects


def _scan_local_repos(dest: Path, expected_dirs: set[str]) -> set[str]:
    """Collect relative paths of local git repositories below dest.

    Hidden directories (.cache, .venv, ...) are skipped unless the tree expects
    them. Symlinked directories are neither followed nor reported, so a symlinked
    clone counts as missing. The scan does not descend into repositories.
    """
    repos: set[str] = set()
    stack = [dest]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            log.warning("Could not scan directory %s: %s", current, exc)
            continue
        for entry in entries:
            try:
                if entry.is_symlink() or not entry.is_dir():
                    continue
                rel = entry.relative_to(dest).as_posix()
                if entry.name.startswith(".") and rel not in expected_dirs:
                    continue
                if _is_git_repo_dir(entry):
                    repos.add(rel)
                else:
                    stack.append(entry)
            except OSError as exc:
                log.warning("Could not inspect directory %s: %s", entry, exc)
    return repos


def check_local_tree(root: Node, dest: str | Path) -> CheckResult:
    """Compare a local destination directory against the loaded GitLab tree.

    Args:
        root: Root node of the loaded GitLab tree.
        dest: Local destination directory.

    Returns:
        CheckResult with matched, missing and not-in-tree repositories.
    """
    dest_path = Path(dest)
    expected = expected_project_paths(root)
    expected_dirs = {
        parent.as_posix()
        for rel in expected
        for parent in [Path(rel), *Path(rel).parents]
        if parent.as_posix() not in ("", ".")
    }

    local = _scan_local_repos(dest_path, expected_dirs) if dest_path.is_dir() else set()

    return CheckResult(
        dest=dest_path,
        matched=sorted(local & expected),
        missing=sorted(expected - local),
        not_in_tree=sorted(local - expected),
    )


def print_check_report(result: CheckResult) -> None:
    """Print a concise, human-readable check report."""
    typer.echo(f"Checking local directory against selected GitLab tree: {result.dest}")
    if not result.dest.exists():
        typer.secho("Directory does not exist, nothing is cloned yet.", fg=typer.colors.YELLOW)
    elif not result.dest.is_dir():
        typer.secho("Destination exists and is not a directory.", fg=typer.colors.YELLOW)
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
