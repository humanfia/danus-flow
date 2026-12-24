"""Content-addressed Lean 4 Fact-Graph DAG with Seele as sole kernel-sound write gate."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import re
import tomllib
import uuid
from dataclasses import dataclass, field
from typing import Any

from _core.bm25 import bm25_scores, tokenize
from _core.fs import AsyncFS
from _core.memory import GlobalMemory
from _seele.runtime import SeeleBuildResult, SeeleClient

EXTERNAL_REF_KEYS: tuple[str, ...] = (
    "key",
    "authors",
    "title",
    "arxiv",
    "year",
    "venue",
    "doi",
    "cited_for",
)

_LEAN_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_']*)\b")
_GLOSSARY_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_']*)`")
_IMPORT_LINE_RE = re.compile(
    r"^\s*import\s+(?:public\s+|meta\s+|private\s+)?(?:all\s+)?([A-Za-z_][A-Za-z0-9_'.]*)",
    re.MULTILINE,
)
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_UNSOUND_TOKEN_RE = re.compile(r"\b(?:sorry|admit)\b")
_EXTERNAL_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "Init",
        "Std",
        "Lean",
        "Lake",
        "Mathlib",
        "Batteries",
        "Qq",
        "Aesop",
        "ProofWidgets",
        "ImportGraph",
        "LeanSearchClient",
        "Plausible",
        "Cli",
        "Danus",
        "LeanPool",
        "CFSG",
        "Stacks",
    }
)
_EXCLUDED_WORKSPACE_LIBS: frozenset[str] = frozenset(
    {
        "Challenge",
        "Solution",
        "Submission",
        "WorkspaceTest",
    }
)
_DEFAULT_LEAN_BUILTINS: frozenset[str] = frozenset(
    {
        "theorem",
        "lemma",
        "def",
        "noncomputable",
        "private",
        "protected",
        "example",
        "by",
        "fun",
        "let",
        "have",
        "show",
        "from",
        "intro",
        "intros",
        "exact",
        "apply",
        "simp",
        "ring",
        "omega",
        "linarith",
        "nlinarith",
        "aesop",
        "rfl",
        "rw",
        "calc",
        "induction",
        "cases",
        "rcases",
        "obtain",
        "refine",
        "constructor",
        "use",
        "exists",
        "forall",
        "Prop",
        "Type",
        "Sort",
        "Nat",
        "Int",
        "Rat",
        "Real",
        "Complex",
        "Bool",
        "True",
        "False",
        "And",
        "Or",
        "Not",
        "Eq",
        "List",
        "Set",
        "Finset",
        "Fin",
        "import",
        "open",
        "namespace",
        "end",
        "variable",
        "section",
        "where",
        "with",
        "match",
        "if",
        "then",
        "else",
        "do",
        "return",
        "Mathlib",
        "Danus",
        "ChallengeDeps",
    }
)


def _utc_now() -> str:
    return (
        datetime.datetime.now(datetime.UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _normalize(text: str) -> str:
    """Whitespace-stable canonical form for content hashing."""
    return re.sub(r"\s+", " ", text or "").strip()


def _strip_lean_comments_and_strings(text: str) -> str:
    """Strip Lean line comments, nested block comments, and string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith("--", i):
            nl = text.find("\n", i)
            if nl < 0:
                break
            out.append("\n")
            i = nl + 1
        elif text.startswith("/-", i):
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text.startswith("/-", i):
                    depth += 1
                    i += 2
                elif text.startswith("-/", i):
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
        elif text[i] == '"':
            i += 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            i = min(i + 1, n)
            out.append('""')
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _has_sorry_or_admit(text: str) -> bool:
    return _UNSOUND_TOKEN_RE.search(_strip_lean_comments_and_strings(text)) is not None


def _extract_local_imports(
    source: str,
    *,
    external_roots: frozenset[str] = _EXTERNAL_IMPORT_ROOTS,
) -> list[str]:
    """Extract workspace-local ``import <Mod>`` targets from a Lean source file."""
    cleaned = _strip_lean_comments_and_strings(source)
    found: list[str] = []
    for match in _IMPORT_LINE_RE.finditer(cleaned):
        mod = match.group(1).strip(".")
        if not mod:
            continue
        root = mod.split(".", 1)[0]
        if root in external_roots:
            continue
        if mod not in found:
            found.append(mod)
    return found


def _toml_key(key: str) -> str:
    return (
        key if _TOML_BARE_KEY_RE.fullmatch(key) else json.dumps(key, ensure_ascii=False)
    )


def _toml_val(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007F")
    if isinstance(value, list):
        return "[" + ", ".join(_toml_val(x) for x in value) + "]"
    if isinstance(value, dict):
        items = (f"{_toml_key(str(k))} = {_toml_val(value[k])}" for k in sorted(value))
        return "{" + ", ".join(items) + "}"
    return json.dumps(str(value), ensure_ascii=False)


def _flatten_toml_options(
    mapping: dict[str, Any], prefix: tuple[str, ...] = ()
) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    for k in sorted(mapping):
        v = mapping[k]
        path = (*prefix, str(k))
        if isinstance(v, dict):
            out.extend(_flatten_toml_options(v, path))
        else:
            dotted = ".".join(_toml_key(part) for part in path)
            out.append((dotted, v))
    return out


def _render_staged_lakefile(
    cfg: dict[str, Any],
    staged_root_libs: set[str],
    staged_files: set[str],
) -> str:
    """Synthesize a clean ``lakefile.toml`` preserving package deps/options and ``Danus``."""
    pkg_name = str(cfg.get("name") or "danus_stage")
    lines: list[str] = [
        f"name = {_toml_val(pkg_name)}",
        'defaultTargets = ["Danus"]',
    ]
    for list_key in ("moreLeanArgs", "weakLeanArgs"):
        vals = cfg.get(list_key)
        if isinstance(vals, list) and all(isinstance(x, str) for x in vals):
            lines.append(f"{list_key} = {_toml_val(vals)}")

    lean_opts = cfg.get("leanOptions")
    if isinstance(lean_opts, dict) and lean_opts:
        lines.append("")
        lines.append("[leanOptions]")
        for dotted_key, opt_val in _flatten_toml_options(lean_opts):
            lines.append(f"{dotted_key} = {_toml_val(opt_val)}")

    raw_requires = cfg.get("require")
    if isinstance(raw_requires, list):
        for req in raw_requires:
            if not isinstance(req, dict):
                continue
            lines.append("")
            lines.append("[[require]]")
            for k in sorted(req):
                lines.append(f"{_toml_key(str(k))} = {_toml_val(req[k])}")

    declared_libs: dict[str, dict[str, Any]] = {}
    raw_libs = cfg.get("lean_lib")
    if isinstance(raw_libs, list):
        for lib in raw_libs:
            if isinstance(lib, dict) and isinstance(lib.get("name"), str):
                declared_libs[lib["name"]] = lib

    for root in sorted(staged_root_libs):
        if root == "Danus":
            continue
        lines.append("")
        lines.append("[[lean_lib]]")
        orig = declared_libs.get(root)
        lines.append(f"name = {_toml_val(root)}")
        has_submodules = any(p.startswith(f"{root}/") for p in staged_files)
        if orig is not None:
            for k in ("roots", "globs", "moreLeanArgs", "weakLeanArgs"):
                if k in orig:
                    lines.append(f"{k} = {_toml_val(orig[k])}")
            if "globs" not in orig and has_submodules:
                has_root_file = f"{root}.lean" in staged_files
                glob_pat = f"{root}.*" if has_root_file else f"{root}.+"
                lines.append(f"globs = [{_toml_val(glob_pat)}]")
            lib_opts = orig.get("leanOptions")
            if isinstance(lib_opts, dict) and lib_opts:
                lines.append(f"leanOptions = {_toml_val(lib_opts)}")
        elif has_submodules:
            has_root_file = f"{root}.lean" in staged_files
            glob_pat = f"{root}.*" if has_root_file else f"{root}.+"
            lines.append(f"globs = [{_toml_val(glob_pat)}]")

    lines.extend(
        [
            "",
            "[[lean_lib]]",
            'name = "Danus"',
            'globs = ["Danus.+"]',
            "",
        ]
    )
    return "\n".join(lines)


def clean_external_refs(refs: object) -> list[dict[str, Any]]:
    """Normalize structured external bibliography entries (excluded from fact_id)."""
    if not refs or not isinstance(refs, list):
        return []
    out: list[dict[str, Any]] = []
    for item in refs:
        if not isinstance(item, dict):
            continue
        ordered: dict[str, Any] = {k: item[k] for k in EXTERNAL_REF_KEYS if k in item}
        for k in sorted(item):
            if k not in ordered:
                ordered[k] = item[k]
        out.append(ordered)
    return out


def compute_fact_id(
    *,
    problem_id: str,
    predecessors: list[str],
    glossary_introduces: dict[str, str],
    statement: str,
    proof: str,
) -> str:
    """Deterministic 16-hex SHA-256 over canonical fact content.

    ``external_refs`` is deliberately excluded because it is mutable bibliographic metadata.
    """
    body = {
        "problem_id": problem_id,
        "predecessors": sorted(p for p in predecessors if p),
        "glossary_introduces": dict(
            sorted((str(k), str(v)) for k, v in glossary_introduces.items())
        ),
        "statement": _normalize(statement),
        "proof": _normalize(proof),
    }
    canon = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()[:16]


def lean_module_name(fact_id: str) -> str:
    """Lean 4 module name for a fact node: ``Danus.F_<fact_id>``."""
    return f"Danus.F_{fact_id}"


def lean_module_path(fact_id: str) -> str:
    """Workspace-relative Lean 4 module path: ``Danus/F_<fact_id>.lean``."""
    return f"Danus/F_{fact_id}.lean"


def _indent_tactic_block(proof_text: str) -> str:
    lines = proof_text.splitlines()
    if len(lines) <= 1:
        return f"  {proof_text}"
    indented = [f"  {lines[0]}"]
    for ln in lines[1:]:
        if not ln.strip():
            indented.append("")
        elif ln.startswith("  "):
            indented.append(ln)
        else:
            indented.append(f"  {ln}")
    return "\n".join(indented)


def render_lean_module(
    *,
    fact_id: str,
    theorem_name: str,
    predecessors: list[str],
    statement: str,
    proof: str,
    lean_code: str | None = None,
) -> str:
    """Emit a self-contained Lean 4 module importing ``Mathlib`` and predecessor facts."""
    pred_imports = [
        f"import {lean_module_name(pred_id)}"
        for pred_id in sorted(set(p for p in predecessors if p))
    ]
    imports = ["import Mathlib", *pred_imports]

    header = "\n".join(imports)
    if lean_code and lean_code.strip():
        body = lean_code.strip()
        if not body.startswith("import "):
            return f"{header}\n\nnamespace Danus.F_{fact_id}\n\n{body}\n\nend Danus.F_{fact_id}\n"
        if pred_imports:
            body_lines = body.splitlines()
            existing_header = set()
            last_import_idx = -1
            for idx, ln in enumerate(body_lines):
                stripped = ln.strip()
                if stripped.startswith("import "):
                    existing_header.add(stripped)
                    last_import_idx = idx
                elif stripped and not stripped.startswith(("--", "/-")):
                    break
            missing = [imp for imp in pred_imports if imp not in existing_header]
            if missing:
                insert_at = last_import_idx + 1
                body_lines = [
                    *body_lines[:insert_at],
                    *missing,
                    *body_lines[insert_at:],
                ]
                body = "\n".join(body_lines)
        return f"{body}\n"

    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", theorem_name.strip() or f"fact_{fact_id}")
    stmt_text = statement.strip()
    proof_text = proof.strip()
    if stmt_text.startswith(("theorem ", "lemma ", "def ", "noncomputable ")):
        decl = stmt_text
        if ":=" not in decl and proof_text:
            decl = f"{decl} := by\n{_indent_tactic_block(proof_text)}"
    else:
        if proof_text.startswith((":=", "by")):
            rhs = proof_text if proof_text.startswith(":=") else f":= {proof_text}"
        else:
            rhs = f":= by\n{_indent_tactic_block(proof_text)}"
        decl = f"theorem {safe_name} : {stmt_text} {rhs}"

    return (
        f"{header}\n\nnamespace Danus.F_{fact_id}\n\n{decl}\n\nend Danus.F_{fact_id}\n"
    )


@dataclass(frozen=True)
class Fact:
    """A kernel-verified Lean 4 fact node in the content-addressed FactGraph DAG."""

    fact_id: str
    problem_id: str
    author: str
    theorem_name: str
    predecessors: tuple[str, ...]
    statement: str
    proof: str
    lean_module: str
    lean_path: str
    glossary_introduces: dict[str, str] = field(default_factory=dict)
    intuition: str = ""
    external_refs: list[dict[str, Any]] = field(default_factory=list)
    is_target: bool = False
    created_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "problem_id": self.problem_id,
            "author": self.author,
            "theorem_name": self.theorem_name,
            "predecessors": list(self.predecessors),
            "statement": self.statement,
            "proof": self.proof,
            "lean_module": self.lean_module,
            "lean_path": self.lean_path,
            "glossary_introduces": dict(self.glossary_introduces),
            "intuition": self.intuition,
            "external_refs": list(self.external_refs),
            "is_target": self.is_target,
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Fact:
        fid = str(data["fact_id"])
        return cls(
            fact_id=fid,
            problem_id=str(data.get("problem_id", "")),
            author=str(data.get("author", "")),
            theorem_name=str(data.get("theorem_name", f"fact_{fid}")),
            predecessors=tuple(str(p) for p in (data.get("predecessors") or [])),
            statement=str(data.get("statement", "")),
            proof=str(data.get("proof", "")),
            lean_module=str(data.get("lean_module", lean_module_name(fid))),
            lean_path=str(data.get("lean_path", lean_module_path(fid))),
            glossary_introduces={
                str(k): str(v)
                for k, v in (data.get("glossary_introduces") or {}).items()
            },
            intuition=str(data.get("intuition", "")),
            external_refs=clean_external_refs(data.get("external_refs")),
            is_target=bool(data.get("is_target", False)),
            created_utc=str(data.get("created_utc", "")),
        )


def serialize_fact_markdown(fact: Fact) -> str:
    """Render a Fact node to readable YAML-frontmatter Markdown."""
    lines = [
        "---",
        f"fact_id: {fact.fact_id}",
        f"problem_id: {fact.problem_id}",
        f"author: {fact.author}",
        f"theorem_name: {fact.theorem_name}",
        f"lean_module: {fact.lean_module}",
        f"lean_path: {fact.lean_path}",
        f"is_target: {str(fact.is_target).lower()}",
        f"predecessors: [{', '.join(fact.predecessors)}]",
    ]
    if fact.glossary_introduces:
        lines.append("glossary_introduces:")
        for key in sorted(fact.glossary_introduces):
            lines.append(f"  {key}: {fact.glossary_introduces[key]}")
    else:
        lines.append("glossary_introduces: {}")
    lines.append("external_refs: " + json.dumps(fact.external_refs, ensure_ascii=False))
    lines.extend(
        [
            "---",
            "",
            "## statement",
            fact.statement.strip(),
            "",
            "## proof",
            fact.proof.strip(),
        ]
    )
    if fact.intuition.strip():
        lines.extend(["", "## intuition", fact.intuition.strip()])
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class FactSubmissionOutcome:
    """Result of ``FactGraph.submit`` (sole Seele-gated write path)."""

    accepted: bool
    fact_id: str
    lean_path: str
    reason: str = ""
    build_result: SeeleBuildResult | None = None
    undefined_symbols: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "fact_id": self.fact_id,
            "lean_path": self.lean_path,
            "reason": self.reason,
            "undefined_symbols": list(self.undefined_symbols),
            "build_status": self.build_result.status if self.build_result else None,
            "attempts": self.build_result.attempts if self.build_result else 0,
        }


class FactGraph:
    """Content-addressed Lean 4 Fact-Graph DAG backed by ``AsyncFS``."""

    INDEX_PATH = "fact_graph/index.json"
    GLOSSARY_PATH = "fact_graph/glossary.json"
    REVOCATION_LOG_PATH = "fact_graph/revocation_log.jsonl"

    def __init__(self, fs: AsyncFS) -> None:
        self._fs = fs
        self._lock = asyncio.Lock()

    async def _load_index(self) -> dict[str, Any]:
        raw = await self._fs.read_text(self.INDEX_PATH)
        if not raw:
            return {"active": {}, "revoked": {}, "glossary": {}}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {"active": {}, "revoked": {}, "glossary": {}}
        if not isinstance(data, dict):
            return {"active": {}, "revoked": {}, "glossary": {}}
        data.setdefault("active", {})
        data.setdefault("revoked", {})
        data.setdefault("glossary", {})
        return data

    async def _save_index(self, index: dict[str, Any]) -> None:
        await self._fs.write_text(
            self.INDEX_PATH, json.dumps(index, ensure_ascii=False, indent=2) + "\n"
        )
        await self._fs.write_text(
            self.GLOSSARY_PATH,
            json.dumps(index.get("glossary", {}), ensure_ascii=False, indent=2) + "\n",
        )

    @staticmethod
    def _check_predecessors_in_index(
        index: dict[str, Any], predecessors: list[str]
    ) -> str | None:
        active = index["active"]
        revoked = index["revoked"]
        for pid in predecessors:
            if not pid:
                continue
            if pid in revoked:
                return f"predecessor_revoked: {pid}"
            if pid not in active:
                return f"predecessor_missing: {pid}"
        return None

    @staticmethod
    def _undefined_symbols_in_index(
        index: dict[str, Any],
        *,
        statement: str,
        proof: str,
        predecessors: list[str],
        glossary_introduces: dict[str, str],
    ) -> list[str]:
        defined: set[str] = set(_DEFAULT_LEAN_BUILTINS)
        defined |= set(index.get("glossary", {}).keys())
        defined |= set(glossary_introduces.keys())
        for pid in predecessors:
            pred = index["active"].get(pid)
            if pred:
                defined |= set((pred.get("glossary_introduces") or {}).keys())
                if pred.get("theorem_name"):
                    defined.add(str(pred["theorem_name"]))
        referenced = set(_GLOSSARY_SYMBOL_RE.findall(f"{statement}\n{proof}"))
        return sorted(sym for sym in referenced if sym not in defined)

    @staticmethod
    def _closure_from_active(
        active: dict[str, Any], root_ids: list[str] | None = None
    ) -> list[Fact]:
        if root_ids is None:
            selected = set(active.keys())
        else:
            selected = set()
            frontier = [fid for fid in root_ids if fid in active]
            while frontier:
                cur = frontier.pop()
                if cur in selected:
                    continue
                selected.add(cur)
                for pred in active[cur].get("predecessors") or []:
                    if pred in active and pred not in selected:
                        frontier.append(pred)

        ordered: list[Fact] = []
        visited: set[str] = set()

        def visit(fid: str) -> None:
            if fid in visited or fid not in selected:
                return
            visited.add(fid)
            for pred in sorted(active[fid].get("predecessors") or []):
                visit(pred)
            ordered.append(Fact.from_dict(active[fid]))

        for fid in sorted(selected):
            visit(fid)
        return ordered

    @staticmethod
    def _descendants_from_active(active: dict[str, Any], fact_id: str) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        frontier = [fact_id]
        while frontier:
            cur = frontier.pop()
            for fid in sorted(active.keys()):
                if fid in seen or fid == fact_id:
                    continue
                preds = active[fid].get("predecessors") or []
                if cur in preds:
                    seen.add(fid)
                    out.append(fid)
                    frontier.append(fid)
        return out

    async def active_facts(self) -> list[Fact]:
        """All currently active (non-revoked) facts sorted by ``fact_id``."""
        async with self._lock:
            index = await self._load_index()
        return [
            Fact.from_dict(index["active"][fid])
            for fid in sorted(index["active"].keys())
        ]

    async def get(self, fact_id: str) -> Fact | None:
        async with self._lock:
            index = await self._load_index()
        data = index["active"].get(fact_id)
        return Fact.from_dict(data) if data else None

    async def is_active(self, fact_id: str) -> bool:
        async with self._lock:
            index = await self._load_index()
        return fact_id in index["active"]

    async def is_revoked(self, fact_id: str) -> bool:
        async with self._lock:
            index = await self._load_index()
        return fact_id in index["revoked"]

    async def glossary(self) -> dict[str, str]:
        async with self._lock:
            index = await self._load_index()
        return {str(k): str(v) for k, v in (index.get("glossary") or {}).items()}

    async def target_facts(self) -> list[Fact]:
        """Active facts marked as proving the problem's target theorem."""
        return [f for f in await self.active_facts() if f.is_target]

    async def precheck_predecessors(self, predecessors: list[str]) -> str | None:
        """Verify every predecessor exists and is active (non-revoked)."""
        async with self._lock:
            index = await self._load_index()
        return self._check_predecessors_in_index(index, predecessors)

    async def undefined_symbols(
        self,
        *,
        statement: str,
        proof: str,
        predecessors: list[str],
        glossary_introduces: dict[str, str],
    ) -> list[str]:
        """Check backticked custom symbols in statement/proof against available glossaries."""
        async with self._lock:
            index = await self._load_index()
        return self._undefined_symbols_in_index(
            index,
            statement=statement,
            proof=proof,
            predecessors=predecessors,
            glossary_introduces=glossary_introduces,
        )

    async def _stage_submission(
        self,
        *,
        stage_dir: str,
        fact_id: str,
        mod_path: str,
        lean_source: str,
        ancestor_sources: dict[str, str],
    ) -> None:
        """Populate an isolated directory for ``seele build --json <stage_dir>``.

        Stages active ancestor ``Danus/F_<anc>.lean`` files, the candidate
        ``Danus/F_<fact_id>.lean``, any workspace-local ``.lean`` dependencies
        (such as ``ChallengeDeps.lean``), and a synthesized ``lakefile.toml``
        when workspace Lake configuration files are present.
        """
        staged_files: set[str] = set()
        for anc_path, anc_src in ancestor_sources.items():
            await self._fs.write_text(f"{stage_dir}/{anc_path}", anc_src)
            staged_files.add(anc_path)
        await self._fs.write_text(f"{stage_dir}/{mod_path}", lean_source)
        staged_files.add(mod_path)

        raw_lakefile = await self._fs.read_text("lakefile.toml")
        lake_cfg: dict[str, Any] | None = None
        external_roots = set(_EXTERNAL_IMPORT_ROOTS)
        if raw_lakefile:
            try:
                parsed = tomllib.loads(raw_lakefile)
                if isinstance(parsed, dict):
                    lake_cfg = parsed
            except ValueError:
                lake_cfg = None

        staged_root_libs: set[str] = set()
        local_deps: dict[str, str] = {}
        pending_mods: list[str] = []

        for src in (lean_source, *ancestor_sources.values()):
            for imp in _extract_local_imports(
                src, external_roots=frozenset(external_roots)
            ):
                if imp not in pending_mods:
                    pending_mods.append(imp)

        # Also stage clean helper libraries declared in workspace lakefile.toml (e.g. ChallengeDeps)
        if lake_cfg is not None and isinstance(lake_cfg.get("lean_lib"), list):
            for lib_entry in lake_cfg["lean_lib"]:
                if not isinstance(lib_entry, dict):
                    continue
                lib_name = lib_entry.get("name")
                if (
                    not isinstance(lib_name, str)
                    or not lib_name
                    or lib_name in _EXCLUDED_WORKSPACE_LIBS
                    or lib_name == "Danus"
                ):
                    continue
                candidate_rel = f"{lib_name.replace('.', '/')}.lean"
                candidate_src = await self._fs.read_text(candidate_rel)
                if candidate_src is not None and not _has_sorry_or_admit(candidate_src):
                    local_deps[candidate_rel] = candidate_src
                    staged_root_libs.add(lib_name.split(".", 1)[0])
                    for imp in _extract_local_imports(
                        candidate_src, external_roots=frozenset(external_roots)
                    ):
                        if imp not in pending_mods:
                            pending_mods.append(imp)

        inspected_mods: set[str] = set()
        while pending_mods:
            mod_name = pending_mods.pop(0)
            if mod_name in inspected_mods:
                continue
            inspected_mods.add(mod_name)
            root = mod_name.split(".", 1)[0]
            if root in external_roots:
                continue
            rel_path = f"{mod_name.replace('.', '/')}.lean"
            if rel_path in local_deps:
                continue
            dep_src = await self._fs.read_text(rel_path)
            if dep_src is None:
                continue
            local_deps[rel_path] = dep_src
            staged_root_libs.add(root)
            for imp in _extract_local_imports(
                dep_src, external_roots=frozenset(external_roots)
            ):
                if imp not in inspected_mods and imp not in pending_mods:
                    pending_mods.append(imp)

        for rel_path, dep_src in sorted(local_deps.items()):
            await self._fs.write_text(f"{stage_dir}/{rel_path}", dep_src)
            staged_files.add(rel_path)

        # Synthesize staged Lake project iff toolchain + required manifest are available
        if lake_cfg is not None:
            raw_toolchain = await self._fs.read_text("lean-toolchain")
            raw_manifest = await self._fs.read_text("lake-manifest.json")
            requires = lake_cfg.get("require")
            has_requires = isinstance(requires, list) and len(requires) > 0
            if raw_toolchain is not None and (
                not has_requires or raw_manifest is not None
            ):
                await self._fs.write_text(f"{stage_dir}/lean-toolchain", raw_toolchain)
                if raw_manifest is not None:
                    await self._fs.write_text(
                        f"{stage_dir}/lake-manifest.json", raw_manifest
                    )
                staged_toml = _render_staged_lakefile(
                    lake_cfg, staged_root_libs, staged_files
                )
                await self._fs.write_text(f"{stage_dir}/lakefile.toml", staged_toml)

    async def submit(
        self,
        *,
        seele: SeeleClient,
        global_memory: GlobalMemory,
        problem_id: str,
        author: str,
        statement: str,
        proof: str,
        theorem_name: str = "",
        predecessors: list[str] | None = None,
        glossary_introduces: dict[str, str] | None = None,
        intuition: str = "",
        external_refs: list[dict[str, Any]] | None = None,
        lean_code: str | None = None,
        is_target: bool = False,
        require_glossary_coverage: bool = True,
    ) -> FactSubmissionOutcome:
        """Seele-gated write path: admits a fact iff ``seele build --json`` is kernel-sound.

        Always logs a ``verification`` entry to ``global_memory`` regardless of accept/reject.
        """
        preds = [p.strip() for p in (predecessors or []) if p and p.strip()]
        gloss = {
            str(k).strip(): str(v).strip()
            for k, v in (glossary_introduces or {}).items()
            if str(k).strip()
        }
        refs = clean_external_refs(external_refs)
        fact_id = compute_fact_id(
            problem_id=problem_id,
            predecessors=preds,
            glossary_introduces=gloss,
            statement=statement,
            proof=proof,
        )
        mod_path = lean_module_path(fact_id)

        # Atomic precheck + ancestor snapshot under self._lock
        ancestor_sources: dict[str, str] = {}
        async with self._lock:
            index = await self._load_index()
            pred_err = self._check_predecessors_in_index(index, preds)
            undef = (
                []
                if pred_err
                else self._undefined_symbols_in_index(
                    index,
                    statement=statement,
                    proof=proof,
                    predecessors=preds,
                    glossary_introduces=gloss,
                )
            )
            if not pred_err and not (require_glossary_coverage and undef):
                ancestors = self._closure_from_active(index["active"], preds)
                for anc in ancestors:
                    src = await self._fs.read_text(anc.lean_path)
                    if src is None:
                        src = render_lean_module(
                            fact_id=anc.fact_id,
                            theorem_name=anc.theorem_name,
                            predecessors=list(anc.predecessors),
                            statement=anc.statement,
                            proof=anc.proof,
                        )
                    ancestor_sources[anc.lean_path] = src

        if pred_err:
            await global_memory.add(
                author=author,
                kind="verification",
                title=f"fact_submit rejected ({fact_id})",
                body=f"Precheck failed: {pred_err}",
                status="refuted",
                refs=[fact_id, *preds],
                extra={"accepted": False, "stage": "precheck_predecessors"},
            )
            return FactSubmissionOutcome(
                accepted=False,
                fact_id=fact_id,
                lean_path=mod_path,
                reason=pred_err,
            )

        if require_glossary_coverage and undef:
            reason = f"glossary_missing_symbols: {', '.join(undef)}"
            await global_memory.add(
                author=author,
                kind="verification",
                title=f"fact_submit rejected ({fact_id})",
                body=f"Precheck failed: {reason}",
                status="refuted",
                refs=[fact_id, *preds],
                extra={
                    "accepted": False,
                    "stage": "precheck_glossary",
                    "undefined_symbols": undef,
                },
            )
            return FactSubmissionOutcome(
                accepted=False,
                fact_id=fact_id,
                lean_path=mod_path,
                reason=reason,
                undefined_symbols=tuple(undef),
            )

        # Render candidate Lean 4 module and compile inside an isolated stage directory
        resolved_thm = theorem_name.strip() or f"fact_{fact_id}"
        lean_source = render_lean_module(
            fact_id=fact_id,
            theorem_name=resolved_thm,
            predecessors=preds,
            statement=statement,
            proof=proof,
            lean_code=lean_code,
        )
        stage_dir = f".danus/stage_{fact_id}_{uuid.uuid4().hex[:8]}"
        try:
            await self._stage_submission(
                stage_dir=stage_dir,
                fact_id=fact_id,
                mod_path=mod_path,
                lean_source=lean_source,
                ancestor_sources=ancestor_sources,
            )
            build_res = await seele.build(stage_dir)
        finally:
            await self._fs.delete(stage_dir)

        if not build_res.is_kernel_sound:
            async with self._lock:
                cur_index = await self._load_index()
                if fact_id not in cur_index["active"]:
                    await self._fs.delete(mod_path)
            reason = build_res.rejection_reason()
            await global_memory.add(
                author=author,
                kind="verification",
                title=f"fact_submit rejected ({fact_id})",
                body=f"Seele rejected {mod_path}: {reason}",
                status="refuted",
                refs=[fact_id, *preds],
                extra={
                    "accepted": False,
                    "stage": "seele_build",
                    "attempts": build_res.attempts,
                    "status": build_res.status,
                },
            )
            return FactSubmissionOutcome(
                accepted=False,
                fact_id=fact_id,
                lean_path=mod_path,
                reason=reason,
                build_result=build_res,
            )

        # Admit into content-addressed FactGraph DAG atomically under self._lock
        fact = Fact(
            fact_id=fact_id,
            problem_id=problem_id,
            author=author,
            theorem_name=resolved_thm,
            predecessors=tuple(preds),
            statement=statement.strip(),
            proof=proof.strip(),
            lean_module=lean_module_name(fact_id),
            lean_path=mod_path,
            glossary_introduces=gloss,
            intuition=intuition.strip(),
            external_refs=refs,
            is_target=is_target,
            created_utc=_utc_now(),
        )
        commit_pred_err: str | None = None
        async with self._lock:
            index = await self._load_index()
            commit_pred_err = self._check_predecessors_in_index(index, preds)
            if commit_pred_err is None:
                await self._fs.write_text(mod_path, lean_source)
                index["active"][fact_id] = fact.to_dict()
                index["glossary"].update(gloss)
                await self._save_index(index)
                await self._fs.write_text(
                    f"fact_graph/facts/{fact_id}.md", serialize_fact_markdown(fact)
                )
            elif fact_id not in index["active"]:
                await self._fs.delete(mod_path)

        if commit_pred_err is not None:
            await global_memory.add(
                author=author,
                kind="verification",
                title=f"fact_submit rejected ({fact_id})",
                body=f"Concurrent revocation invalidated predecessors: {commit_pred_err}",
                status="refuted",
                refs=[fact_id, *preds],
                extra={"accepted": False, "stage": "commit_predecessors"},
            )
            return FactSubmissionOutcome(
                accepted=False,
                fact_id=fact_id,
                lean_path=mod_path,
                reason=commit_pred_err,
                build_result=build_res,
            )

        await global_memory.add(
            author=author,
            kind="verification",
            title=f"fact_submit accepted ({fact_id})",
            body=(
                f"Seele verified {fact.lean_module}.{fact.theorem_name} "
                f"(0 sorry, standard axioms only)."
            ),
            status="verified",
            refs=[fact_id, *preds],
            extra={
                "accepted": True,
                "lean_module": fact.lean_module,
                "theorem_name": fact.theorem_name,
                "is_target": is_target,
                "attempts": build_res.attempts,
            },
        )
        return FactSubmissionOutcome(
            accepted=True,
            fact_id=fact_id,
            lean_path=mod_path,
            build_result=build_res,
        )

    async def descendants(self, fact_id: str) -> list[str]:
        """All active facts that transitively depend on ``fact_id``."""
        async with self._lock:
            index = await self._load_index()
        return self._descendants_from_active(index["active"], fact_id)

    async def revoke(self, fact_id: str, reason: str) -> list[str]:
        """Cascade-revoke ``fact_id`` and all transitive dependents."""
        async with self._lock:
            index = await self._load_index()
            if fact_id not in index["active"]:
                raise ValueError(f"unknown or already revoked fact_id: {fact_id}")
            to_revoke = [
                fact_id,
                *self._descendants_from_active(index["active"], fact_id),
            ]
            existing_log = await self._fs.read_text(self.REVOCATION_LOG_PATH) or ""
            log_lines: list[str] = []
            for fid in to_revoke:
                record = index["active"].pop(fid, None)
                if record is not None:
                    index["revoked"][fid] = record
                    fact_md = await self._fs.read_text(f"fact_graph/facts/{fid}.md")
                    if fact_md is not None:
                        await self._fs.write_text(
                            f"fact_graph/_revoked/{fid}.md", fact_md
                        )
                    await self._fs.delete(f"fact_graph/facts/{fid}.md")
                    lean_path = str(record.get("lean_path") or lean_module_path(fid))
                    await self._fs.delete(lean_path)
                entry = {
                    "timestamp_utc": _utc_now(),
                    "fact_id": fid,
                    "reason": reason,
                    "revoked_as_dependent_of": None if fid == fact_id else fact_id,
                }
                log_lines.append(json.dumps(entry, ensure_ascii=False))

            await self._save_index(index)
            prefix = (
                existing_log
                if not existing_log or existing_log.endswith("\n")
                else f"{existing_log}\n"
            )
            await self._fs.write_text(
                self.REVOCATION_LOG_PATH, prefix + "\n".join(log_lines) + "\n"
            )
            return to_revoke

    async def search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """BM25 search over active verified facts."""
        facts = await self.active_facts()
        if not facts:
            return []
        docs = [
            tokenize(
                f"{f.theorem_name} {f.statement} {f.proof} {f.intuition} "
                f"{' '.join(f.glossary_introduces.keys())}"
            )
            for f in facts
        ]
        scores = bm25_scores(query, docs)
        ranked: list[dict[str, Any]] = []
        for fact, score in sorted(
            zip(facts, scores, strict=True), key=lambda pair: -pair[1]
        ):
            if score <= 0:
                break
            ranked.append(
                {
                    "fact_id": fact.fact_id,
                    "theorem_name": fact.theorem_name,
                    "lean_module": fact.lean_module,
                    "score": round(score, 4),
                    "statement": fact.statement,
                    "predecessors": list(fact.predecessors),
                    "is_target": fact.is_target,
                }
            )
            if len(ranked) >= max(1, limit):
                break
        return ranked

    async def topological_closure(
        self, root_ids: list[str] | None = None
    ) -> list[Fact]:
        """Return active facts in topological order (predecessors before dependents).

        If ``root_ids`` is given, restrict to the ancestor closure of those facts.
        """
        async with self._lock:
            index = await self._load_index()
        return self._closure_from_active(index["active"], root_ids)
