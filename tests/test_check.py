"""Tests for the read-only local-vs-GitLab tree check."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from anytree import Node
from typer.testing import CliRunner

from gitlabber import cli
from gitlabber.check import CheckResult, check_local_tree, print_check_report
from gitlabber.exceptions import GitlabberTreeError
from gitlabber.tree_builder import TreeFilter

runner = CliRunner()

_ENV_VARS = (
    "GITLAB_TOKEN",
    "GITLAB_URL",
    "GITLABBER_CLONE_METHOD",
    "GITLABBER_FOLDER_NAMING",
    "GITLABBER_INCLUDE",
    "GITLABBER_EXCLUDE",
    "GITLABBER_GIT_CONCURRENCY",
    "GITLABBER_API_CONCURRENCY",
    "GITLABBER_API_RATE_LIMIT",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent shell environment variables from affecting CLI check tests."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _tree(*project_paths: str) -> Node:
    """Build a tree from project paths like 'group/sub/proj' (names == paths)."""
    root = Node("", root_path="", url="https://gitlab.example.com", type="root")
    nodes: dict[str, Node] = {}
    for full in project_paths:
        parent = root
        parts = full.split("/")
        for i, part in enumerate(parts):
            rel = "/".join(parts[: i + 1])
            if rel not in nodes:
                is_project = i == len(parts) - 1
                nodes[rel] = Node(
                    part,
                    parent=parent,
                    root_path=f"/{rel}",
                    url=f"git@gitlab.example.com:{rel}.git" if is_project else "",
                    type="project" if is_project else "group",
                )
            parent = nodes[rel]
    return root


def _make_repo(path: Path) -> None:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True, capture_output=True)


def test_check_nonexistent_dest_marks_all_missing(tmp_path: Path):
    result = check_local_tree(_tree("group-a/one", "group-a/two"), tmp_path / "nope")

    assert result.matched == []
    assert result.missing == ["group-a/one", "group-a/two"]
    assert result.not_in_tree == []
    assert result.has_differences is True


def test_check_reports_matched_missing_and_not_in_tree(tmp_path: Path):
    _make_repo(tmp_path / "group-a" / "synced")
    _make_repo(tmp_path / "group-a" / "stale")
    _make_repo(tmp_path / "unrelated" / "tool")

    result = check_local_tree(_tree("group-a/synced", "group-a/missing"), tmp_path)

    assert result.matched == ["group-a/synced"]
    assert result.missing == ["group-a/missing"]
    assert result.not_in_tree == ["group-a/stale", "unrelated/tool"]


def test_check_in_sync_has_no_differences(tmp_path: Path):
    _make_repo(tmp_path / "g" / "p")

    result = check_local_tree(_tree("g/p"), tmp_path)

    assert result.matched == ["g/p"]
    assert result.has_differences is False


def test_check_compares_by_expected_path_only(tmp_path: Path):
    # Same project cloned under a different casing/layout is not matched.
    _make_repo(tmp_path / "Group-A" / "proj")

    result = check_local_tree(_tree("group-a/proj"), tmp_path)

    assert result.matched == []
    assert result.missing == ["group-a/proj"]
    assert result.not_in_tree == ["Group-A/proj"]


def test_check_multiple_top_level_groups(tmp_path: Path):
    _make_repo(tmp_path / "team-a" / "x")
    _make_repo(tmp_path / "team-b" / "sub" / "y")
    _make_repo(tmp_path / "team-c" / "z")

    result = check_local_tree(_tree("team-a/x", "team-b/sub/y", "team-b/sub/w"), tmp_path)

    assert result.matched == ["team-a/x", "team-b/sub/y"]
    assert result.missing == ["team-b/sub/w"]
    assert result.not_in_tree == ["team-c/z"]


def test_check_filtered_tree_reports_other_clones_as_not_in_tree(tmp_path: Path):
    """Filters shrink the tree; their clones must show up as 'not in the selected tree'."""
    _make_repo(tmp_path / "team" / "keep")
    _make_repo(tmp_path / "team" / "archive" / "old")
    tree = _tree("team/keep", "team/archive/old")
    TreeFilter(None, ["/team/archive**"]).apply(tree)

    result = check_local_tree(tree, tmp_path)

    assert result.matched == ["team/keep"]
    assert result.missing == []
    assert result.not_in_tree == ["team/archive/old"]


def test_check_detects_bare_repositories_and_does_not_descend_into_repos(tmp_path: Path):
    bare = tmp_path / "g" / "mirror.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, capture_output=True)
    _make_repo(tmp_path / "g" / "p")
    _make_repo(tmp_path / "g" / "p" / "vendor" / "nested")

    result = check_local_tree(_tree("g/mirror.git", "g/p"), tmp_path)

    assert result.matched == ["g/mirror.git", "g/p"]
    assert result.not_in_tree == []


def test_check_ignores_hidden_directories_and_symlinks(tmp_path: Path):
    dest = tmp_path / "dest"
    _make_repo(dest / ".cache" / "repo")
    outside = tmp_path / "outside" / "linked"
    _make_repo(outside)
    (dest / "link").symlink_to(outside, target_is_directory=True)

    result = check_local_tree(_tree("g/p"), dest)

    assert result.not_in_tree == []


def test_check_matches_expected_hidden_directories(tmp_path: Path):
    _make_repo(tmp_path / "g" / ".github")
    _make_repo(tmp_path / ".dotfiles" / "shell")
    _make_repo(tmp_path / ".cache" / "ignored")

    result = check_local_tree(_tree("g/.github", ".dotfiles/shell"), tmp_path)

    assert result.matched == [".dotfiles/shell", "g/.github"]
    assert result.missing == []
    assert result.not_in_tree == []


def test_check_skips_unreadable_directory(tmp_path: Path):
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX non-root permissions required")

    _make_repo(tmp_path / "g" / "ok")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    os.chmod(blocked, 0o000)
    try:
        result = check_local_tree(_tree("g/ok"), tmp_path)
    finally:
        os.chmod(blocked, 0o700)

    assert result.matched == ["g/ok"]
    assert result.missing == []
    assert result.not_in_tree == []


def test_check_ignores_empty_and_plain_directories(tmp_path: Path):
    (tmp_path / "empty-old-group").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "todo.txt").write_text("keep\n")

    result = check_local_tree(_tree("g/p"), tmp_path)

    assert result.not_in_tree == []


def test_check_never_modifies_local_files(tmp_path: Path):
    _make_repo(tmp_path / "stale" / "repo")
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))

    check_local_tree(_tree("g/p"), tmp_path)

    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before


def test_print_check_report_in_sync(tmp_path: Path, capsys):
    print_check_report(CheckResult(dest=tmp_path, matched=["a/b"]))

    out = capsys.readouterr().out
    assert "matches the selected tree" in out
    assert "1 repository in sync" in out


def test_print_check_report_differences(tmp_path: Path, capsys):
    result = CheckResult(
        dest=tmp_path,
        matched=["a/ok"],
        missing=["a/new"],
        not_in_tree=["a/old"],
    )

    print_check_report(result)

    out = capsys.readouterr().out
    assert "+ a/new" in out
    assert "Not in the selected tree" in out
    assert "? a/old" in out
    assert "1 in sync, 1 missing, 1 not in the selected tree" in out
    assert "orphan" not in out.lower()
    assert "remove" not in out.lower()


def test_print_check_report_dest_is_file(tmp_path: Path, capsys):
    target = tmp_path / "not-a-dir"
    target.write_text("content\n")

    print_check_report(CheckResult(dest=target, missing=["a/b"]))

    out = capsys.readouterr().out
    assert "not a directory" in out
    assert "does not exist" not in out


# --- CLI behaviour -------------------------------------------------------


@pytest.fixture
def fake_tree(monkeypatch):
    """Replace GitlabTree in the CLI; returns the mock class."""
    tree_cls = MagicMock(name="GitlabTree")
    instance = tree_cls.return_value
    instance.is_empty.return_value = False
    instance.has_projects.return_value = True
    monkeypatch.setattr(cli, "GitlabTree", tree_cls)
    return tree_cls


def _run_check(dest: Path, *extra: str):
    return runner.invoke(
        cli.app,
        ["--check", "-t", "dummy-token", "-u", "https://gitlab.example.com", *extra, str(dest)],
    )


def test_cli_check_exit_code_zero_when_in_sync(fake_tree, tmp_path: Path):
    fake_tree.return_value.check_tree.return_value = CheckResult(dest=tmp_path, matched=["a/b"])

    result = _run_check(tmp_path)

    assert result.exit_code == 0
    fake_tree.return_value.sync_tree.assert_not_called()


def test_cli_check_exit_code_one_on_differences(fake_tree, tmp_path: Path):
    fake_tree.return_value.check_tree.return_value = CheckResult(
        dest=tmp_path, not_in_tree=["x/y"]
    )

    result = _run_check(tmp_path)

    assert result.exit_code == 1
    fake_tree.return_value.sync_tree.assert_not_called()


def test_cli_check_forces_fail_fast(fake_tree, tmp_path: Path):
    fake_tree.return_value.check_tree.return_value = CheckResult(dest=tmp_path)

    _run_check(tmp_path)

    assert fake_tree.call_args.kwargs["config"].fail_fast is True


def test_cli_check_aborts_when_tree_cannot_be_fully_loaded(fake_tree, tmp_path: Path):
    fake_tree.return_value.load_tree.side_effect = GitlabberTreeError("403 on group x")

    result = _run_check(tmp_path)

    assert result.exit_code == 1
    assert "403 on group x" in result.output
    fake_tree.return_value.check_tree.assert_not_called()


def test_cli_check_aborts_on_empty_tree(fake_tree, tmp_path: Path):
    fake_tree.return_value.has_projects.return_value = False

    result = _run_check(tmp_path)

    assert result.exit_code == 1
    fake_tree.return_value.check_tree.assert_not_called()


def test_cli_check_aborts_when_dest_is_a_file(fake_tree, tmp_path: Path):
    target = tmp_path / "file.txt"
    target.write_text("hello\n")

    result = _run_check(target)

    assert result.exit_code == 1
    assert "not a directory" in result.output
    fake_tree.assert_not_called()


def test_cli_has_no_prune_option(tmp_path: Path):
    result = runner.invoke(cli.app, ["--prune", str(tmp_path)])

    assert result.exit_code != 0


def test_partial_api_failure_raises_with_fail_fast():
    """A 403/503 on one group must abort loading instead of yielding a partial tree."""
    from gitlab.exceptions import GitlabListError

    from gitlabber.gitlab_tree import GitlabTree
    from gitlabber.method import CloneMethod
    from gitlabber.progress import ProgressBar
    from gitlabber.tree_builder import GitlabTreeBuilder

    tree = GitlabTree.__new__(GitlabTree)  # skip the GitLab connection
    tree.fail_fast = True
    builder = GitlabTreeBuilder(
        MagicMock(),
        progress=ProgressBar("test", True),
        naming=None,
        method=CloneMethod.SSH,
        archived=None,
        include_shared=False,
        hide_token=False,
        token="dummy-token",
        error_handler=tree.handle_error,
    )
    group = MagicMock()
    group.name = "locked"
    group.projects.list.side_effect = GitlabListError("forbidden", response_code=403)

    with pytest.raises(GitlabberTreeError):
        builder.get_projects(group, Node("", root_path="", url="", type="root"))


def _cli_with_real_tree(monkeypatch, groups):
    """Run the CLI against a real GitlabTree whose GitLab API is mocked."""
    import tests.gitlab_test_utils as util
    from gitlabber.gitlab_tree import GitlabTree
    from gitlabber.method import CloneMethod

    def factory(config):
        gl = GitlabTree(
            util.URL,
            util.TOKEN,
            CloneMethod.SSH,
            config.naming,
            includes=config.includes,
            excludes=config.excludes,
            disable_progress=True,
            fail_fast=config.fail_fast,
            auth_provider=util.TEST_AUTH_PROVIDER,
        )
        monkeypatch.setattr(gl.gitlab, "groups", util.Tree(util.Listable(*groups)))
        return gl

    monkeypatch.setattr(cli, "GitlabTree", factory)


def _group(util, gid: int, name: str, projects, *, path: str | None = None):
    node = util.MockNode(
        "group",
        gid,
        name,
        f"http://gitlab.my.com/{path or name}",
        subgroups=util.Listable(),
        projects=projects,
    )
    if path is not None:
        node.path = path
    return node


def _project(util, pid: int, group_slug: str, name: str, *, path: str | None = None):
    slug = path or name
    node = util.MockNode(
        "project",
        pid,
        name,
        f"http://gitlab.my.com/{group_slug}/{slug}.git",
    )
    if path is not None:
        node.path = path
    return node


def test_cli_check_aborts_when_one_top_level_group_fails(monkeypatch, tmp_path: Path):
    from gitlab.exceptions import GitlabListError

    import tests.gitlab_test_utils as util

    ok_projects = util.Listable(_project(util, 10, "ok", "p"))
    locked_projects = MagicMock()
    locked_projects.list.side_effect = GitlabListError("forbidden", response_code=403)
    _cli_with_real_tree(
        monkeypatch,
        [_group(util, 1, "ok", ok_projects), _group(util, 2, "locked", locked_projects)],
    )
    _make_repo(tmp_path / "ok" / "p")

    result = _run_check(tmp_path)

    assert result.exit_code == 1
    assert "Check aborted" in result.output
    assert "In sync" not in result.output
    assert "matches the selected tree" not in result.output


def test_cli_check_aborts_on_tree_with_empty_groups_only(monkeypatch, tmp_path: Path):
    """A tree containing only empty groups (no project nodes) must abort, not match 0 repos."""
    import tests.gitlab_test_utils as util

    _cli_with_real_tree(
        monkeypatch,
        [_group(util, 1, "keep", util.Listable(_project(util, 10, "keep", "a")))],
    )
    _make_repo(tmp_path / "keep" / "a")

    result = _run_check(tmp_path, "-x", "/keep/a")

    assert result.exit_code == 1
    assert "Check aborted" in result.output
    assert "In sync" not in result.output
    assert "matches the selected tree" not in result.output


def test_cli_check_with_exclude_filter_reports_filtered_clone(monkeypatch, tmp_path: Path):
    import tests.gitlab_test_utils as util

    _cli_with_real_tree(
        monkeypatch,
        [
            _group(util, 1, "keep", util.Listable(_project(util, 10, "keep", "a"))),
            _group(util, 2, "skip", util.Listable(_project(util, 11, "skip", "b"))),
        ],
    )
    _make_repo(tmp_path / "keep" / "a")
    _make_repo(tmp_path / "skip" / "b")

    result = _run_check(tmp_path, "-x", "/skip**")

    assert result.exit_code == 1
    assert "In sync: 1" in result.output
    assert "Not in the selected tree (1)" in result.output
    assert "? skip/b" in result.output


def test_cli_check_with_include_filter_in_sync(monkeypatch, tmp_path: Path):
    import tests.gitlab_test_utils as util

    _cli_with_real_tree(
        monkeypatch,
        [
            _group(util, 1, "keep", util.Listable(_project(util, 10, "keep", "a"))),
            _group(util, 2, "skip", util.Listable(_project(util, 11, "skip", "b"))),
        ],
    )
    _make_repo(tmp_path / "keep" / "a")

    result = _run_check(tmp_path, "-i", "/keep**")

    assert result.exit_code == 0
    assert "matches the selected tree" in result.output


def test_cli_check_honors_naming_path(monkeypatch, tmp_path: Path):
    import tests.gitlab_test_utils as util

    proj = _project(util, 10, "my-group", "My Project", path="my-project")
    grp = _group(util, 1, "My Group", util.Listable(proj), path="my-group")
    _cli_with_real_tree(monkeypatch, [grp])
    _make_repo(tmp_path / "my-group" / "my-project")

    result = _run_check(tmp_path, "-n", "path")

    assert result.exit_code == 0
    assert "matches the selected tree" in result.output


def test_cli_check_and_print_cannot_be_combined(fake_tree, tmp_path: Path):
    result = _run_check(tmp_path, "-p")

    assert result.exit_code == 2
    fake_tree.assert_not_called()


def test_cli_check_and_print_rejected_without_credentials(fake_tree):
    result = runner.invoke(cli.app, ["--check", "-p"])

    assert result.exit_code == 2
    assert "cannot be combined" in result.output
    fake_tree.assert_not_called()
