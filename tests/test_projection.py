"""Regression tests for byte-preserving candidate projection."""

import pytest

from _core.projection import imports, project_fact, project_submission


def test_imports_read_only_the_lean_header() -> None:
    source = """\ufeffmodule
    prelude
    public meta import /- nested /- import Hidden -/ -/ Danus.A
    -- import Hidden
    meta import all
      Danus.B
    import «Submission».«Helpers»/- no space -/import ChallengeDeps
    public section
    def exampleString := "import Hidden"
    """
    assert imports(source) == [
        "Danus.A",
        "Danus.B",
        "Submission.Helpers",
        "ChallengeDeps",
    ]


def test_projection_preserves_reachable_sources_and_skips_dead_facts() -> None:
    files = {
        "Submission/F_revoked.lean": b"import Submission.Missing\n",
        "Submission/Nested/Parent.lean": (
            b"import Submission.F_base\nimport Submission.Helpers\n"
        ),
        "Submission/Helpers.lean": b"-- shared\r\n",
        "Submission/F_base.lean": b"import Mathlib\n",
        "Submission/F_example.lean": b"import Submission.Helpers\r\n",
        "Submission.lean": (
            b"import ChallengeDeps\nimport Submission.Nested.Parent\n"
            b"/- import Submission.F_revoked -/\nimport Submission.F_example\n"
        ),
    }
    expected = sorted(set(files) - {"Submission/F_revoked.lean"})
    result = project_submission(files)
    assert list(result) == expected
    assert list(project_submission(dict(reversed(files.items())))) == expected
    assert all(result[path] is files[path] for path in expected)
    assert project_submission(result) == result


@pytest.mark.parametrize(
    "source",
    [
        b"import Submission.Missing",
        b"import Submission",
        b"import Challenge",
        b"import Solution",
        b"import WorkspaceTest",
        b"import Danus.F_0000",
        b"import Submission..Missing",
        b"import Submission.Bad/Path",
        b"import",
        b"/- unfinished",
    ],
)
def test_invalid_reachable_dependency_is_fatal(source: bytes) -> None:
    with pytest.raises(ValueError):
        project_submission(
            {
                "Submission.lean": b"import Submission.Child",
                "Submission/Child.lean": source,
            }
        )


def test_invalid_paths_and_missing_root_are_fatal() -> None:
    with pytest.raises(ValueError, match="unsafe"):
        project_submission({"Submission.lean": b"", "Submission/../Bad.lean": b""})
    with pytest.raises(ValueError, match="missing"):
        project_submission({})


def test_long_import_chain_is_iterative() -> None:
    files = {"Submission.lean": b"import Submission.F_0"}
    files.update(
        {
            f"Submission/F_{i}.lean": f"import Submission.F_{i + 1}".encode()
            for i in range(2000)
        }
    )
    files["Submission/F_2000.lean"] = b""
    assert project_submission(files) == files


def test_only_import_paths_change_during_materialization() -> None:
    prefix = "-- Danus.F_0123456789abcdef\r\nmodule\r\npublic import "
    name = "Danus.F_0123456789abcdef"
    body = "\r\nnamespace " + name + '\r\n#check "' + name + '"\r\n'
    assert (
        project_fact(prefix + name + body)
        == prefix + "Submission.F_0123456789abcdef" + body
    )
