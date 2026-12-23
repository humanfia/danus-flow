"""Verify ``hmz.toml``, exported entries, and bundled skills of ``humanfia/danus-flow``."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

from hmz.runtime.flowing import loading

ROOT = Path(__file__).resolve().parent.parent
ID_RE = re.compile(r"[a-z][a-z0-9_-]*")


def _manifest() -> dict:
    with (ROOT / "hmz.toml").open("rb") as file:
        return tomllib.load(file)


def _module(dotted: str) -> Path:
    if dotted == "__init__":
        return ROOT / "__init__.py"
    at = ROOT.joinpath(*dotted.split("."))
    return at / "__init__.py" if at.is_dir() else at.with_suffix(".py")


def _flow_named(tree: ast.Module, name: str) -> bool:
    for node in tree.body:
        if (
            isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)
            and node.name == name
        ):
            return any(
                isinstance(called := getattr(one, "func", one), ast.Name)
                and called.id == "flow"
                for one in node.decorator_list
            )
    return False


def test_manifest_describes_danus_flow_with_three_entries() -> None:
    manifest = _manifest()
    assert manifest["format"] == "0"
    assert manifest["type"] == "flow"
    assert manifest["id"] == "danus_flow"
    assert manifest["name"].strip()
    assert manifest["description"].strip()
    assert manifest["url"] == "git+https://github.com/humanfia/danus-flow"
    assert set(manifest["entries"]) == {"research", "write_paper", "human_summary"}

    for key, entry in manifest["entries"].items():
        assert ID_RE.fullmatch(key), key
        dotted, _, attr = entry["function"].partition(":")
        path = _module(dotted)
        assert path.is_file(), entry["function"]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert _flow_named(tree, attr), entry["function"]
        assert entry["name"].strip()
        assert entry["description"].strip()


def test_module_exposes_three_public_entries() -> None:
    flows = loading.module_of(ROOT / "__init__.py", None).flows()
    assert set(flows) == {"research", "write_paper", "human_summary"}
    visible = {name for name, impl in flows.items() if not impl.hidden}
    assert visible == {"research", "write_paper", "human_summary"}


def test_bundled_skills_exist() -> None:
    for skill in ("danus-worker", "danus-main", "danus-author", "danus-summary"):
        skill_file = ROOT / "skills" / skill / "SKILL.md"
        assert skill_file.is_file(), f"missing skill: {skill_file}"
        text = skill_file.read_text(encoding="utf-8")
        assert f"name: {skill}" in text
