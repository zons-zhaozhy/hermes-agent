"""Path-not-found errors name the nearest existing ancestor.

Request dumps from this deployment (30 days) show ~100 path-guessing failures across
``read_file`` (51), ``search_files`` (32), ``ls`` (12) and ``terminal workdir`` (8). Both file
tools suggested similar names only when the PARENT directory existed; a wrong intermediate
segment (``…/com/ibp/dqs`` when ``…/com/ibp`` holds ``web`` and ``common``) got a bare
"not found" and the model guessed again.
"""

import os

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


def _ops():
    return ShellFileOperations(LocalEnvironment())


def _tree(tmp_path):
    base = tmp_path / "com" / "ibp"
    (base / "web").mkdir(parents=True)
    (base / "common").mkdir()
    (base / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    return base


class TestReadFileNamesTheAncestor:
    def test_missing_intermediate_directory_lists_the_ancestor_entries(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().read_file(str(base / "dqs" / "X.java"))
        assert result.error.startswith(f"File not found: {base / 'dqs' / 'X.java'}. ")
        assert f"Nearest existing directory: {base}" in result.error
        assert "missing: /dqs/X.java" in result.error
        assert "web" in result.error and "common" in result.error and "pom.xml" in result.error

    def test_near_miss_beyond_the_first_50_entries_is_still_suggested(self, tmp_path):
        base = tmp_path / "big"
        base.mkdir()
        for i in range(60):
            (base / f"aaa_{i:02d}.py").write_text("x\n", encoding="utf-8")
        (base / "deferral.py").write_text("x\n", encoding="utf-8")
        result = _ops().read_file(str(base / "deferral.pyy"))
        assert result.error == f"File not found: {base / 'deferral.pyy'}"
        assert result.similar_files == [str(base / "deferral.py")]

    def test_parent_present_keeps_the_plain_wording(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().read_file(str(base / "pom.yes"))
        assert result.error == f"File not found: {base / 'pom.yes'}"
        assert result.similar_files == [str(base / "pom.xml")]

    def test_no_similar_name_lists_what_the_directory_holds(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().read_file(str(base / "zzz.qqq"))
        assert result.error.startswith(f"File not found: {base / 'zzz.qqq'}. Directory {base} has: ")
        assert "web" in result.error and "common" in result.error and "pom.xml" in result.error
        assert result.similar_files == []


class TestSearchNamesTheAncestor:
    def test_missing_search_root_lists_what_the_parent_holds(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().search("anything", path=str(base / "dqs"), target="files")
        assert result.error == f"Path not found: {base / 'dqs'}. Directory {base} has: common, pom.xml, web"

    def test_missing_intermediate_directory_lists_the_ancestor_entries(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().search("anything", path=str(base / "dqs" / "sub"), target="files")
        assert result.error.startswith(f"Path not found: {base / 'dqs' / 'sub'}. ")
        assert f"Nearest existing directory: {base}" in result.error
        assert "missing: /dqs/sub" in result.error
        assert "web" in result.error and "common" in result.error

    def test_parent_present_keeps_similar_path_suggestions(self, tmp_path):
        base = _tree(tmp_path)
        result = _ops().search("anything", path=str(base / "comon"), target="files")
        assert result.error.startswith(f"Path not found: {base / 'comon'}. ")
        assert "Similar paths:" in result.error
        assert "Nearest existing directory" not in result.error
