"""Tests for the read-only local-vs-GitLab tree check."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from anytree import Node
from gitlab.exceptions import GitlabListError
from typer.testing import CliRunner

import tests.gitlab_test_utils as util
from gitlabber import cli
from gitlabber.check import CheckResult, check_local_tree, print_check_report
from gitlabber.exceptions import (
    GitlabberAPIError,
    GitlabberAuthenticationError,
    GitlabberTreeError,
)
from gitlabber.gitlab_tree import GitlabTree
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
    """Prevent shell environment variables and OS keyring from affecting CLI tests."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    storage = MagicMock()
    storage.is_available.return_value = False
    monkeypatch.setattr(cli, "TokenStorage", MagicMock(return_value=storage))


def _tree(*project_paths: str) -> Node:
    """Build a tree from project paths like 'group/sub/proj'."""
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


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = True) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        if os.name == "nt":
            pytest.skip(f"Symlink creation unavailable on Windows: {exc}")
        raise


def _require_posix_non_root() -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX non-root permissions required")


# --- Core check_local_tree & report tests --------------------------------


def test_check_nonexistent_dest_marks_all_missing(tmp_path: Path):
    result = check_local_tree(_tree("group-a/one", "group-a/two"), tmp_path / "nope")

    assert result.matched == []
    assert result.missing == ["group-a/one", "group-a/two"]
    assert result.not_in_tree == []
    assert result.has_differences is True


def test_check_matched_missing_and_not_in_tree_across_multiple_groups(tmp_path: Path):
    _make_repo(tmp_path / "team-a" / "x")
    _make_repo(tmp_path / "team-b" / "sub" / "y")
    _make_repo(tmp_path / "team-b" / "stale")
    _make_repo(tmp_path / "team-c" / "unrelated")

    result = check_local_tree(
        _tree("team-a/x", "team-b/sub/y", "team-b/sub/missing"), tmp_path
    )

    assert result.matched == ["team-a/x", "team-b/sub/y"]
    assert result.missing == ["team-b/sub/missing"]
    assert result.not_in_tree == ["team-b/stale", "team-c/unrelated"]


def test_check_in_sync_has_no_differences(tmp_path: Path):
    _make_repo(tmp_path / "g" / "p")

    result = check_local_tree(_tree("g/p"), tmp_path)

    assert result.matched == ["g/p"]
    assert result.has_differences is False


def test_check_matches_expected_path_only_not_remote_url(tmp_path: Path):
    other = tmp_path / "other-group" / "proj"
    _make_repo(other)
    subprocess.run(
        ["git", "-C", str(other), "remote", "add", "origin", "git@gitlab.example.com:group-a/proj.git"],
        check=True,
        capture_output=True,
    )

    result = check_local_tree(_tree("group-a/proj"), tmp_path)

    assert result.matched == []
    assert result.missing == ["group-a/proj"]
    assert result.not_in_tree == ["other-group/proj"]


def test_check_case_matching_follows_filesystem(tmp_path: Path):
    """Expected-path matching agrees with sync on both case-sensitive and case-insensitive FSs."""
    probe = tmp_path / "CaseProbe"
    probe.mkdir()
    case_insensitive = (tmp_path / "caseprobe").exists()
    probe.rmdir()

    dest = tmp_path / "dest"
    _make_repo(dest / "Group-A" / "Deploy")

    result = check_local_tree(_tree("group-a/deploy"), dest)

    if case_insensitive:
        assert result.matched == ["group-a/deploy"]
        assert result.missing == []
        assert result.not_in_tree == []
    else:
        assert result.matched == []
        assert result.missing == ["group-a/deploy"]
        assert result.not_in_tree == ["Group-A/Deploy"]


def test_check_symlinked_expected_paths_match_and_other_symlinks_skipped(tmp_path: Path):
    dest = tmp_path / "dest"
    (dest / "team").mkdir(parents=True)

    outside_proj = tmp_path / "outside" / "actual-proj"
    _make_repo(outside_proj)
    _symlink_or_skip(dest / "team" / "linked-proj", outside_proj)

    outside_group = tmp_path / "outside" / "group-dir"
    _make_repo(outside_group / "sub-proj")
    _symlink_or_skip(dest / "linked-group", outside_group)

    _symlink_or_skip(dest / "team" / "broken-link", tmp_path / "does-not-exist")

    unrelated = tmp_path / "outside" / "unrelated"
    _make_repo(unrelated)
    _symlink_or_skip(dest / "unrelated-link", unrelated)

    result = check_local_tree(
        _tree("team/linked-proj", "linked-group/sub-proj", "team/broken-link"), dest
    )

    assert result.matched == ["linked-group/sub-proj", "team/linked-proj"]
    assert result.missing == ["team/broken-link"]
    assert result.not_in_tree == []


def test_check_deduplicates_matched_directory_across_aliases(tmp_path: Path):
    """An expected path resolving to an on-disk repo under another name is not reported twice."""
    dest = tmp_path / "dest"
    _make_repo(dest / "real-team" / "Deploy")
    _make_repo(dest / "real-team" / "Old")
    (dest / "alias-team").mkdir()
    _symlink_or_skip(dest / "alias-team" / "deploy", dest / "real-team" / "Deploy")

    result = check_local_tree(_tree("alias-team/deploy"), dest)

    assert result.matched == ["alias-team/deploy"]
    assert result.missing == []
    assert result.not_in_tree == ["real-team/Old"]


def test_check_filtered_tree_reports_other_clones_as_not_in_tree(tmp_path: Path):
    _make_repo(tmp_path / "team" / "keep")
    _make_repo(tmp_path / "team" / "archive" / "old")
    tree = _tree("team/keep", "team/archive/old")
    TreeFilter(None, ["/team/archive**"]).apply(tree)

    result = check_local_tree(tree, tmp_path)

    assert result.matched == ["team/keep"]
    assert result.missing == []
    assert result.not_in_tree == ["team/archive/old"]


def test_check_bare_worktree_and_no_descent_into_repos(tmp_path: Path):
    main_repo = tmp_path / "g" / "p"
    _make_repo(main_repo)
    subprocess.run(["git", "-C", str(main_repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(main_repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(main_repo), "commit", "--allow-empty", "-q", "-m", "init"], check=True)
    _make_repo(main_repo / "vendor" / "nested")

    wt = tmp_path / "g" / "wt"
    subprocess.run(["git", "-C", str(main_repo), "worktree", "add", "-q", str(wt), "-b", "wt"], check=True)

    bare = tmp_path / "g" / "mirror"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True, capture_output=True)
    extra_bare = tmp_path / "g" / "extra.git"
    subprocess.run(["git", "init", "-q", "--bare", str(extra_bare)], check=True, capture_output=True)

    result = check_local_tree(_tree("g/mirror", "g/p", "g/wt"), tmp_path)

    assert result.matched == ["g/mirror", "g/p", "g/wt"]
    assert result.missing == []
    assert result.not_in_tree == ["g/extra.git"]


def test_check_invalid_and_plain_dirs_count_as_missing(tmp_path: Path):
    # Empty HEAD (corrupt repo), broken .git file, and plain non-git dir all count as missing.
    corrupt = tmp_path / "g" / "corrupt"
    _make_repo(corrupt)
    (corrupt / ".git" / "HEAD").write_text("")

    stale_gitfile = tmp_path / "g" / "stale-wt"
    stale_gitfile.mkdir(parents=True)
    (stale_gitfile / ".git").write_text("gitdir: ../missing/.git\n")

    plain = tmp_path / "g" / "plain"
    plain.mkdir(parents=True)
    (plain / "README.md").write_text("keep\n")

    result = check_local_tree(_tree("g/corrupt", "g/stale-wt", "g/plain"), tmp_path)

    assert result.matched == []
    assert result.missing == ["g/corrupt", "g/plain", "g/stale-wt"]
    assert result.not_in_tree == []


def test_check_hidden_dirs_skipped_in_scan_but_expected_hidden_repos_match(tmp_path: Path):
    _make_repo(tmp_path / "g" / ".github")
    _make_repo(tmp_path / ".dotfiles" / "shell")
    _make_repo(tmp_path / ".cache" / "ignored")

    result = check_local_tree(_tree("g/.github", ".dotfiles/shell"), tmp_path)

    assert result.matched == [".dotfiles/shell", "g/.github"]
    assert result.missing == []
    assert result.not_in_tree == []


def test_check_skips_unreadable_subdirectory(tmp_path: Path):
    _require_posix_non_root()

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


def test_print_check_report_in_sync_and_differences(tmp_path: Path, capsys):
    print_check_report(CheckResult(dest=tmp_path, matched=["a/b"]))
    out = capsys.readouterr().out
    assert "matches the selected tree" in out
    assert "1 repository in sync" in out

    print_check_report(CheckResult(dest=tmp_path, matched=["a/b", "a/c"]))
    assert "2 repositories in sync" in capsys.readouterr().out

    print_check_report(
        CheckResult(dest=tmp_path / "missing-dir", matched=["a/ok"], missing=["a/new"], not_in_tree=["a/old"])
    )
    out = capsys.readouterr().out
    assert "does not exist" in out
    assert "+ a/new" in out
    assert "Not in the selected tree" in out
    assert "? a/old" in out
    assert "1 in sync, 1 missing, 1 not in the selected tree" in out
    assert "orphan" not in out.lower()
    assert "remove" not in out.lower()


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


def _run_check(dest: Path | str, *extra: str):
    return runner.invoke(
        cli.app,
        ["--check", "-t", "dummy-token", "-u", "https://gitlab.example.com", *extra, str(dest)],
    )


def test_cli_check_help_mentions_fail_fast_and_exit_codes():
    result = runner.invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    normalized = " ".join(result.output.replace("│", " ").split())
    check_help = normalized[normalized.index("--check"):]
    assert "implies --fail-fast" in check_help
    assert "exits 0 in sync, 1 on differences, 2 on errors" in check_help


def test_cli_check_exit_codes_zero_and_one_and_forces_fail_fast(fake_tree, tmp_path: Path):
    fake_tree.return_value.check_tree.return_value = CheckResult(dest=tmp_path, matched=["a/b"])
    res_ok = _run_check(tmp_path)
    assert res_ok.exit_code == 0
    assert "matches the selected tree" in res_ok.stdout
    assert fake_tree.call_args.kwargs["config"].fail_fast is True

    fake_tree.return_value.check_tree.return_value = CheckResult(dest=tmp_path, not_in_tree=["x/y"])
    res_diff = _run_check(tmp_path)
    assert res_diff.exit_code == 1
    assert "? x/y" in res_diff.stdout
    fake_tree.return_value.sync_tree.assert_not_called()


def test_cli_check_aborts_with_exit_2_on_load_auth_api_and_empty_tree(fake_tree, tmp_path: Path):
    # Discovery error (token masked, no double "Failed to load tree:" prefix)
    fake_tree.return_value.load_tree.side_effect = GitlabberTreeError(
        "Failed to load tree: 403 on group x (https://gitlab-token:glpat-SECRET@gitlab.example.com)"
    )
    res_tree = _run_check(tmp_path)
    assert res_tree.exit_code == 2
    assert res_tree.stdout == ""
    assert "Check aborted, could not load the full tree: 403 on group x" in res_tree.stderr
    assert "Failed to load tree:" not in res_tree.stderr
    assert "glpat-SECRET" not in res_tree.output

    # Empty tree (no projects)
    fake_tree.return_value.load_tree.side_effect = None
    fake_tree.return_value.has_projects.return_value = False
    res_empty = _run_check(tmp_path)
    assert res_empty.exit_code == 2
    assert "no projects" in res_empty.stderr
    fake_tree.return_value.check_tree.assert_not_called()

    # Auth and API errors
    fake_tree.side_effect = GitlabberAuthenticationError("Failed to authenticate", "Check token")
    assert _run_check(tmp_path).exit_code == 2

    fake_tree.side_effect = GitlabberAPIError("503 Service Unavailable", "Check base URL")
    assert _run_check(tmp_path).exit_code == 2


def test_cli_check_dest_validation(fake_tree, tmp_path: Path):
    # Existing regular file -> exit 2
    file_target = tmp_path / "file.txt"
    file_target.write_text("hello\n")
    res_file = _run_check(file_target)
    assert res_file.exit_code == 2
    assert "not a directory" in res_file.stderr

    # Broken symlink -> exit 2
    broken = tmp_path / "broken"
    _symlink_or_skip(broken, tmp_path / "missing-target")
    assert _run_check(broken).exit_code == 2

    # Symlink to existing directory -> allowed (e.g., macOS /tmp -> /private/tmp)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    dir_link = tmp_path / "dir-link"
    _symlink_or_skip(dir_link, real_dir)
    fake_tree.return_value.check_tree.return_value = CheckResult(dest=dir_link, matched=["a/b"])
    assert _run_check(dir_link).exit_code == 0


def test_cli_check_aborts_with_exit_2_on_unreadable_dest(fake_tree, tmp_path: Path):
    _require_posix_non_root()

    dest = tmp_path / "blocked"
    dest.mkdir()
    os.chmod(dest, 0o000)
    try:
        res = _run_check(dest)
    finally:
        os.chmod(dest, 0o700)

    assert res.exit_code == 2
    assert "cannot read destination" in res.stderr
    fake_tree.assert_not_called()


@pytest.mark.parametrize(
    ("args", "expected_err"),
    [
        (["--check", "-t", "dummy", "/tmp"], "gitlab base url"),
        (["--check", "-u", "https://gitlab.example.com", "/tmp"], "valid token"),
        (["--check", "-t", "dummy", "-u", "https://gitlab.example.com"], "destination"),
        (["--check", "-p"], "cannot be combined"),
    ],
)
def test_cli_check_usage_errors_exit_2(fake_tree, args, expected_err):
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 2
    assert expected_err in result.stderr.lower()
    fake_tree.assert_not_called()


def test_cli_check_invalid_env_exits_2(fake_tree, monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GITLABBER_GIT_CONCURRENCY", "-1")

    result = _run_check(tmp_path)

    assert result.exit_code == 2
    assert "Invalid configuration" in result.stderr
    fake_tree.assert_not_called()


# --- End-to-end CLI tests with real GitlabTree ---------------------------


def _cli_with_real_tree(monkeypatch, groups, *, user=None):
    def factory(config):
        gl = GitlabTree(
            config=config.model_copy(
                update={"auth_provider": util.TEST_AUTH_PROVIDER, "disable_progress": True}
            )
        )
        monkeypatch.setattr(gl.gitlab, "groups", util.Tree(util.Listable(*groups)))
        if user is not None:
            gl.gitlab.user = user
            gl.gitlab.users = MagicMock()
            gl.gitlab.users.get.return_value = user
        return gl

    monkeypatch.setattr(cli, "GitlabTree", factory)


def _group(
    gid: int,
    name: str,
    projects,
    *,
    path: str | None = None,
    parent_id: int | None = None,
    full_path: str | None = None,
):
    node = util.MockNode(
        "group",
        gid,
        name,
        f"http://gitlab.my.com/{path or name}",
        subgroups=util.Listable(),
        projects=projects,
        parent_id=parent_id,
    )
    if path is not None:
        node.path = path
    if full_path is not None:
        node.full_path = full_path
    return node


def _project(pid: int, group_slug: str, name: str, *, path: str | None = None):
    slug = path or name
    node = util.MockNode("project", pid, name, f"http://gitlab.my.com/{group_slug}/{slug}.git")
    if path is not None:
        node.path = path
    return node


def test_cli_check_aborts_on_partial_api_failure_without_printing_report(monkeypatch, tmp_path: Path):
    ok_projects = util.Listable(_project(10, "ok", "p"))
    locked_projects = MagicMock()
    locked_projects.list.side_effect = GitlabListError("forbidden", response_code=403)
    _cli_with_real_tree(
        monkeypatch, [_group(1, "ok", ok_projects), _group(2, "locked", locked_projects)]
    )
    _make_repo(tmp_path / "ok" / "p")

    result = _run_check(tmp_path)

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Check aborted" in result.stderr


def test_cli_check_aborts_on_tree_with_empty_groups_only(monkeypatch, tmp_path: Path):
    """A tree containing only empty groups (no project nodes) must abort, not match 0 repos."""
    _cli_with_real_tree(monkeypatch, [_group(1, "keep", util.Listable(_project(10, "keep", "a")))])
    _make_repo(tmp_path / "keep" / "a")

    result = _run_check(tmp_path, "-x", "/keep/a")

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Check aborted" in result.stderr


def test_cli_check_filters_and_naming(monkeypatch, tmp_path: Path):
    proj_a = _project(10, "my-group", "My Project", path="my-project")
    proj_b = _project(11, "skip", "b")
    _cli_with_real_tree(
        monkeypatch,
        [
            _group(1, "My Group", util.Listable(proj_a), path="my-group"),
            _group(2, "skip", util.Listable(proj_b)),
        ],
    )

    # -x excludes /skip** -> local clone reported as "not in the selected tree" (exit 1)
    by_name = tmp_path / "by-name"
    _make_repo(by_name / "My Group" / "My Project")
    _make_repo(by_name / "skip" / "b")
    res_excl = _run_check(by_name, "-x", "/skip**")
    assert res_excl.exit_code == 1
    assert "? skip/b" in res_excl.stdout

    # -i + -n path matches slug path (exit 0)
    by_path = tmp_path / "by-path"
    _make_repo(by_path / "my-group" / "my-project")
    res_incl = _run_check(by_path, "-i", "/my-group**", "-n", "path")
    assert res_incl.exit_code == 0


def test_cli_check_group_search_and_user_projects(monkeypatch, tmp_path: Path):
    # -g matching a subgroup places it under its full path (v2.2.0 behavior)
    sub = _group(
        20,
        "Backend",
        util.Listable(_project(21, "company/backend", "API", path="api")),
        path="backend",
        parent_id=10,
        full_path="company/backend",
    )
    _cli_with_real_tree(monkeypatch, [sub])
    _make_repo(tmp_path / "company" / "backend" / "api")
    assert _run_check(tmp_path, "-g", "backend", "-n", "path").exit_code == 0

    # -U defaults dest to CWD
    user = MagicMock(id=42, username="alice")
    user.projects.list.return_value = [_project(1, "alice", "notes", path="notes")]
    _cli_with_real_tree(monkeypatch, [], user=user)
    user_dir = tmp_path / "user-cwd"
    _make_repo(user_dir / "alice-personal-projects" / "notes")
    monkeypatch.chdir(user_dir)
    res_user = runner.invoke(
        cli.app, ["--check", "-U", "-t", "dummy-token", "-u", "https://gitlab.example.com"]
    )
    assert res_user.exit_code == 0


def test_cli_check_is_read_only_and_does_not_create_dest(monkeypatch, tmp_path: Path):
    _cli_with_real_tree(monkeypatch, [_group(1, "team", util.Listable(_project(10, "team", "app")))])

    missing_dest = tmp_path / "not-created"
    assert _run_check(missing_dest).exit_code == 1
    assert not missing_dest.exists()

    existing = tmp_path / "existing"
    _make_repo(existing / "old" / "stale")
    note = existing / "old" / "stale" / "README.md"
    note.write_text("local work\n")
    before = sorted(p.relative_to(existing).as_posix() for p in existing.rglob("*"))

    assert _run_check(existing).exit_code == 1
    assert sorted(p.relative_to(existing).as_posix() for p in existing.rglob("*")) == before
    assert note.read_text() == "local work\n"


def test_cli_check_from_file_offline(tmp_path: Path):
    # Typed YAML missing -> exit 1; cloned -> exit 0 (also works with legacy untyped YAML)
    assert runner.invoke(cli.app, ["--check", "-f", util.YAML_TEST_OUTPUT_FILE, str(tmp_path)]).exit_code == 1

    _make_repo(tmp_path / "group" / "subgroup" / "project")
    for fixture_file in (util.YAML_TEST_OUTPUT_FILE, util.YAML_TEST_INPUT_FILE):
        assert runner.invoke(cli.app, ["--check", "-f", fixture_file, str(tmp_path)]).exit_code == 0

    # Nonexistent, malformed, and null-root_path YAML -> exit 2
    assert runner.invoke(cli.app, ["--check", "-f", str(tmp_path / "nope.yaml"), str(tmp_path)]).exit_code == 2

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(":\n  - [unterminated\n")
    assert runner.invoke(cli.app, ["--check", "-f", str(bad_yaml), str(tmp_path)]).exit_code == 2

    null_yaml = tmp_path / "null.yaml"
    null_yaml.write_text("name: ''\nroot_path: ''\ntype: root\nchildren:\n- name: x\n  root_path: null\n  type: project\n")
    assert runner.invoke(cli.app, ["--check", "-f", str(null_yaml), str(tmp_path)]).exit_code == 2
