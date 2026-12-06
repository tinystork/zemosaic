"""ZM-ZEGRID-R40-C engine HEAD resolver — focused unit + real-worktree tests.

Covers ``zemosaic_zegrid_mode._r40_repo_head`` (the engine's own capture
provenance resolver, distinct from the standalone runner helper): ordinary
``.git`` directories, ``.git`` pointer files (relative/absolute gitdir), linked
worktrees (relative/absolute ``commondir``), loose/packed refs, detached HEAD,
ancestor search, nearest-marker fail-closed behaviour, and the ref-name
validation matrix. Read-only; never invokes git/subprocess in the helper under
test.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from zemosaic import zemosaic_zegrid_mode as zz

_SHA_A = "1" * 40
_SHA_B = "2" * 40
_SHA_C = "3" * 40


def _write_head(gitdir: Path, text: str) -> None:
    gitdir.mkdir(parents=True, exist_ok=True)
    (gitdir / "HEAD").write_text(text, encoding="utf-8")


def _write_loose_ref(gitdir: Path, ref: str, sha: str) -> None:
    path = gitdir / ref
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sha + "\n", encoding="utf-8")


def _write_packed_ref(gitdir: Path, ref: str, sha: str) -> None:
    gitdir.mkdir(parents=True, exist_ok=True)
    (gitdir / "packed-refs").write_text(
        f"# pack-refs with: peeled fully-peeled sorted\n{sha} {ref}\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Positive matrix
# ---------------------------------------------------------------------------

def test_ordinary_dir_loose_ref(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    _write_loose_ref(git, "refs/heads/main", _SHA_A)
    assert zz._r40_repo_head(tmp_path) == _SHA_A


def test_ordinary_dir_packed_ref(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    _write_packed_ref(git, "refs/heads/main", _SHA_B)
    assert zz._r40_repo_head(tmp_path) == _SHA_B


def test_detached_head_sha(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, _SHA_A + "\n")
    assert zz._r40_repo_head(tmp_path) == _SHA_A


def test_gitdir_pointer_relative(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    real = tmp_path / "realgit"
    _write_head(real, "ref: refs/heads/main\n")
    _write_loose_ref(real, "refs/heads/main", _SHA_A)
    (wt / ".git").write_text("gitdir: ../realgit\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) == _SHA_A


def test_gitdir_pointer_absolute(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    real = tmp_path / "realgit"
    _write_head(real, "ref: refs/heads/main\n")
    _write_loose_ref(real, "refs/heads/main", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {real}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) == _SHA_A


def test_linked_worktree_relative_commondir_loose(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    common = tmp_path / "gitdirs" / "common"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").write_text("../common\n", encoding="utf-8")
    _write_loose_ref(common, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) == _SHA_A


def test_linked_worktree_relative_commondir_packed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    common = tmp_path / "gitdirs" / "common"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").write_text("../common\n", encoding="utf-8")
    _write_packed_ref(common, "refs/heads/feature", _SHA_B)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) == _SHA_B


def test_linked_worktree_absolute_commondir(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    common = tmp_path / "gitdirs" / "common"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").write_text(f"{common}\n", encoding="utf-8")
    _write_loose_ref(common, "refs/heads/feature", _SHA_C)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) == _SHA_C


def test_valid_nested_branch_name_not_over_rejected(tmp_path):
    git = tmp_path / ".git"
    ref = "refs/heads/feature/v2.1-rc_beta"
    _write_head(git, f"ref: {ref}\n")
    _write_loose_ref(git, ref, _SHA_A)
    assert zz._r40_repo_head(tmp_path) == _SHA_A


def test_ancestor_search_finds_parent_repo(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    _write_loose_ref(git, "refs/heads/main", _SHA_A)
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    assert zz._r40_repo_head(nested) == _SHA_A


def test_real_branched_worktree_head_matches_git():
    """The resolver returns THIS real linked worktree's HEAD (read-only)."""
    head = zz._r40_repo_head()
    assert head is not None
    assert len(head) == 40 and all(c in "0123456789abcdef" for c in head)
    expected = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    assert head == expected


# ---------------------------------------------------------------------------
# Nearest-marker fail-closed (never silently use an unrelated outer repo)
# ---------------------------------------------------------------------------

def test_nearest_malformed_git_dir_fails_closed(tmp_path):
    outer = tmp_path / "outer"
    outer_git = outer / ".git"
    _write_head(outer_git, "ref: refs/heads/main\n")
    _write_loose_ref(outer_git, "refs/heads/main", _SHA_A)
    inner = outer / "inner"
    inner_git = inner / ".git"
    _write_head(inner_git, "not-a-sha-and-not-a-ref\n")
    assert zz._r40_repo_head(inner) is None


def test_nearest_malformed_gitdir_pointer_fails_closed(tmp_path):
    outer = tmp_path / "outer"
    outer_git = outer / ".git"
    _write_head(outer_git, "ref: refs/heads/main\n")
    _write_loose_ref(outer_git, "refs/heads/main", _SHA_A)
    inner = outer / "inner"
    inner.mkdir(parents=True)
    (inner / ".git").write_text("not a gitdir pointer\n", encoding="utf-8")
    assert zz._r40_repo_head(inner) is None


# ---------------------------------------------------------------------------
# Negative matrix
# ---------------------------------------------------------------------------

def test_malformed_head(tmp_path):
    _write_head(tmp_path / ".git", "not-a-sha\n")
    assert zz._r40_repo_head(tmp_path) is None


def test_non_40_hex_detached_refused(tmp_path):
    _write_head(tmp_path / ".git", "abc123\n")
    assert zz._r40_repo_head(tmp_path) is None


def test_missing_ref(tmp_path):
    _write_head(tmp_path / ".git", "ref: refs/heads/nowhere\n")
    assert zz._r40_repo_head(tmp_path) is None


def test_malformed_loose_ref(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    _write_loose_ref(git, "refs/heads/main", "not-a-sha")
    assert zz._r40_repo_head(tmp_path) is None


def test_malformed_packed_ref(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    (git / "packed-refs").write_text("xyz refs/heads/main\n", encoding="utf-8")
    assert zz._r40_repo_head(tmp_path) is None


def test_head_ref_traversal_refused(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: ../outside\n")
    (tmp_path / "outside").write_text(_SHA_A + "\n", encoding="utf-8")
    assert zz._r40_repo_head(tmp_path) is None


def test_head_ref_absolute_refused(tmp_path):
    git = tmp_path / ".git"
    outside = tmp_path / "outside"
    outside.write_text(_SHA_A + "\n", encoding="utf-8")
    _write_head(git, f"ref: {outside}\n")
    assert zz._r40_repo_head(tmp_path) is None


def test_head_ref_not_a_ref_refused(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: nonsense\n")
    (git / "nonsense").write_text(_SHA_A + "\n", encoding="utf-8")
    assert zz._r40_repo_head(tmp_path) is None


def test_head_ref_forbidden_punctuation_refused(tmp_path):
    git = tmp_path / ".git"
    for bad in ("refs/heads/a b", "refs/heads/a~b", "refs/heads/a^b",
                "refs/heads/a:b", "refs/heads/a?b", "refs/heads/a*b",
                "refs/heads/a[b", "refs/heads/.hidden", "refs/heads/a..b",
                "refs/heads/main.lock"):
        _write_head(git, f"ref: {bad}\n")
        _write_loose_ref(git, bad, _SHA_A)
        assert zz._r40_repo_head(tmp_path) is None, bad


def test_missing_git(tmp_path):
    assert zz._r40_repo_head(tmp_path) is None


# ---------------------------------------------------------------------------
# Ref-name validator (pure) matrix
# ---------------------------------------------------------------------------

def test_valid_ref_name_accepts_legitimate_refs():
    assert zz._r40_valid_ref_name("refs/heads/main")
    assert zz._r40_valid_ref_name("refs/tags/v1.0")
    assert zz._r40_valid_ref_name("refs/remotes/origin/beta")
    assert zz._r40_valid_ref_name("refs/heads/feature/v2.1-rc_beta")


def test_valid_ref_name_rejects_malformed_refs():
    for bad in ("", "refs", "nonsense", "../outside", "/abs/outside",
                "refs//heads", "refs/heads/", "refs/heads/a b",
                "refs/heads/.hidden", "refs/heads/a..b", "refs/heads/main.lock",
                "refs/heads/a.", "refs/heads/a@{b", "refs/heads/a\\b"):
        assert not zz._r40_valid_ref_name(bad), bad


# ---------------------------------------------------------------------------
# Rework-1: terminal-dot ref + malformed-metadata read boundaries (fail closed)
# ---------------------------------------------------------------------------

def test_head_ref_terminal_dot_refused(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/a.\n")
    _write_loose_ref(git, "refs/heads/a.", _SHA_A)
    assert zz._r40_repo_head(tmp_path) is None


def test_invalid_utf8_head_fails_closed(tmp_path):
    git = tmp_path / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_bytes(b"\xff\xfe")
    assert zz._r40_repo_head(tmp_path) is None


def test_invalid_utf8_pointer_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_bytes(b"\xff\xfe")
    assert zz._r40_repo_head(wt) is None


def test_invalid_utf8_loose_ref_fails_closed(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    ref_file = git / "refs" / "heads" / "main"
    ref_file.parent.mkdir(parents=True)
    ref_file.write_bytes(b"\xff\xfe")
    assert zz._r40_repo_head(tmp_path) is None


def test_invalid_utf8_packed_ref_fails_closed(tmp_path):
    git = tmp_path / ".git"
    _write_head(git, "ref: refs/heads/main\n")
    (git / "packed-refs").write_bytes(b"\xff\xfe refs/heads/main\n")
    assert zz._r40_repo_head(tmp_path) is None


def test_invalid_utf8_commondir_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").write_bytes(b"\xff\xfe")
    # a valid local ref in the worktree gitdir must NOT be used as a fallback
    _write_loose_ref(gitdir, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) is None


def test_empty_commondir_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").write_text("", encoding="utf-8")
    _write_loose_ref(gitdir, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) is None


def test_commondir_directory_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    (gitdir / "commondir").mkdir()
    _write_loose_ref(gitdir, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) is None


def test_commondir_symlink_to_dir_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    real_dir = tmp_path / "gitdirs" / "real_common"
    real_dir.mkdir(parents=True)
    _write_head(gitdir, "ref: refs/heads/feature\n")
    try:
        (gitdir / "commondir").symlink_to(real_dir, target_is_directory=True)
    except (OSError, NotImplementedError):  # pragma: no cover - platform
        pytest.skip("symlinks unavailable on this platform")
    _write_loose_ref(gitdir, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) is None


def test_commondir_dangling_symlink_fails_closed(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    gitdir = tmp_path / "gitdirs" / "wt1"
    _write_head(gitdir, "ref: refs/heads/feature\n")
    try:
        (gitdir / "commondir").symlink_to(
            tmp_path / "nonexistent", target_is_directory=True
        )
    except (OSError, NotImplementedError):  # pragma: no cover - platform
        pytest.skip("symlinks unavailable on this platform")
    _write_loose_ref(gitdir, "refs/heads/feature", _SHA_A)
    (wt / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    assert zz._r40_repo_head(wt) is None
