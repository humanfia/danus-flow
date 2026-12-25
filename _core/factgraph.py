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
from typing import TYPE_CHECKING, Any

from _core.bm25 import BM25Index, count_terms, tokenize
from _core.fs import AsyncFS
from _core.memory import GlobalMemory
from _seele.runtime import SeeleBuildResult, SeeleClient

if TYPE_CHECKING:
    from collections.abc import Sequence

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
_UNSOUND_CONSTRUCT_RE = re.compile(
    r"\b(sorry|admit|sorryAx|axiom|unsafe|native_decide|"
    r"ofReduceBool|ofReduceNat|trustCompiler)\b"
    r"|@\[[^\]]*\b(implemented_by|extern)\b"
)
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
_EXCLUDED_TARGET_LIBS: frozenset[str] = frozenset(
    {
        "Challenge",
        "WorkspaceTest",
    }
)
_DANUS_FACT_MOD_RE = re.compile(r"\bDanus\.(F_[0-9a-f]{8,64})\b")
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
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            i = min(i + 1, n)
            out.append('""')
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _has_sorry_or_admit(text: str) -> bool:
    return _UNSOUND_TOKEN_RE.search(_strip_lean_comments_and_strings(text)) is not None


def _find_unsound_constructs(text: str) -> list[str]:
    """Return unsound Lean tokens/attributes outside comments and string literals."""
    cleaned = _strip_lean_comments_and_strings(text)
    found: list[str] = []
    for match in _UNSOUND_CONSTRUCT_RE.finditer(cleaned):
        tok = match.group(1) or match.group(2)
        if tok and tok not in found:
            found.append(tok)
    return found


def _find_excluded_imports(
    source: str,
    *,
    excluded_roots: frozenset[str] = _EXCLUDED_WORKSPACE_LIBS,
) -> list[str]:
    """Return imports targeting excluded deliverable/challenge libraries."""
    cleaned = _strip_lean_comments_and_strings(source)
    bad: list[str] = []
    for match in _IMPORT_LINE_RE.finditer(cleaned):
        mod = match.group(1).strip(".")
        if not mod:
            continue
        root = mod.split(".", 1)[0]
        if root in excluded_roots and mod not in bad:
            bad.append(mod)
    return bad


def _extract_local_imports(
    source: str,
    *,
    external_roots: frozenset[str] = _EXTERNAL_IMPORT_ROOTS,
    excluded_roots: frozenset[str] = _EXCLUDED_WORKSPACE_LIBS,
) -> list[str]:
    """Extract workspace-local ``import <Mod>`` targets from a Lean source file."""
    cleaned = _strip_lean_comments_and_strings(source)
    found: list[str] = []
    for match in _IMPORT_LINE_RE.finditer(cleaned):
        mod = match.group(1).strip(".")
        if not mod:
            continue
        root = mod.split(".", 1)[0]
        if root in external_roots or root in excluded_roots:
            continue
        if mod not in found:
            found.append(mod)
    return found


def _danus_to_submission_source(source: str) -> str:
    """Rewrite ``Danus.F_<id>`` module/namespace references to ``Submission.F_<id>``."""
    return _DANUS_FACT_MOD_RE.sub(r"Submission.\1", source)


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


def _clean_rel_dir(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    parts = [p for p in raw.strip().strip("/").split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        return ""
    return "/".join(parts)


def _render_staged_lakefile(
    cfg: dict[str, Any],
    staged_root_libs: set[str],
    staged_files: set[str],
    *,
    default_targets: Sequence[str] = ("Danus",),
    include_danus_lib: bool = True,
) -> str:
    """Synthesize a clean ``lakefile.toml`` preserving package deps/options."""
    pkg_name = str(cfg.get("name") or "danus_stage")
    targets = [str(t) for t in default_targets if str(t).strip()] or ["Danus"]
    lines: list[str] = [
        f"name = {_toml_val(pkg_name)}",
        f"defaultTargets = {_toml_val(targets)}",
    ]
    if isinstance(cfg.get("allowNonModules"), bool):
        lines.append(f"allowNonModules = {_toml_val(cfg['allowNonModules'])}")
    pkg_src_dir = _clean_rel_dir(cfg.get("srcDir"))
    if pkg_src_dir:
        lines.append(f"srcDir = {_toml_val(pkg_src_dir)}")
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
        lib_src_dir = _clean_rel_dir(orig.get("srcDir")) if orig is not None else ""
        base_dir = "/".join(p for p in (pkg_src_dir, lib_src_dir) if p)
        root_prefix = f"{base_dir}/{root}" if base_dir else root
        has_submodules = any(p.startswith(f"{root_prefix}/") for p in staged_files)
        if orig is not None:
            if lib_src_dir:
                lines.append(f"srcDir = {_toml_val(lib_src_dir)}")
            for k in ("roots", "globs", "moreLeanArgs", "weakLeanArgs"):
                if k in orig:
                    lines.append(f"{k} = {_toml_val(orig[k])}")
            if "globs" not in orig and has_submodules:
                has_root_file = f"{root_prefix}.lean" in staged_files
                glob_pat = f"{root}.*" if has_root_file else f"{root}.+"
                lines.append(f"globs = [{_toml_val(glob_pat)}]")
            lib_opts = orig.get("leanOptions")
            if isinstance(lib_opts, dict) and lib_opts:
                lines.append(f"leanOptions = {_toml_val(lib_opts)}")
        elif has_submodules:
            has_root_file = f"{root_prefix}.lean" in staged_files
            glob_pat = f"{root}.*" if has_root_file else f"{root}.+"
            lines.append(f"globs = [{_toml_val(glob_pat)}]")

    if include_danus_lib:
        danus_lib_lines = [
            "",
            "[[lean_lib]]",
            'name = "Danus"',
        ]
        if pkg_src_dir:
            up = "/".join(".." for _ in pkg_src_dir.split("/"))
            danus_lib_lines.append(f"srcDir = {_toml_val(up)}")
        danus_lib_lines.extend(['globs = ["Danus.+"]', ""])
        lines.extend(danus_lib_lines)
    else:
        lines.append("")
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


def _inject_missing_header_imports(body: str, pred_imports: list[str]) -> str:
    """Insert any missing ``pred_imports`` into a Lean module header with comments."""
    cleaned_lines = _strip_lean_comments_and_strings(body).splitlines()
    raw_lines = body.splitlines()
    existing_header: set[str] = set()
    last_import_idx = -1
    first_cmd_idx = len(raw_lines)
    for idx, cln in enumerate(cleaned_lines):
        stripped = cln.strip()
        if not stripped:
            continue
        if stripped.startswith("import ") or stripped in ("prelude", "module"):
            existing_header.add(stripped)
            last_import_idx = idx
        else:
            first_cmd_idx = idx
            break
    missing = [imp for imp in pred_imports if imp not in existing_header]
    if not missing:
        return body
    insert_at = last_import_idx + 1 if last_import_idx >= 0 else first_cmd_idx
    merged = [*raw_lines[:insert_at], *missing, *raw_lines[insert_at:]]
    return "\n".join(merged)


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
        for pred_id in sorted({p for p in predecessors if p})
    ]
    imports = ["import Mathlib", *pred_imports]

    header = "\n".join(imports)
    if lean_code and lean_code.strip():
        body = lean_code.strip()
        stripped_head = _strip_lean_comments_and_strings(body).lstrip()
        has_own_header = stripped_head.startswith(
            ("import ", "prelude\n", "prelude ", "module\n", "module ")
        ) or stripped_head in ("prelude", "module")
        if not has_own_header:
            return f"{header}\n\nnamespace Danus.F_{fact_id}\n\n{body}\n\nend Danus.F_{fact_id}\n"
        if pred_imports:
            body = _inject_missing_header_imports(body, pred_imports)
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
    diagnostics: tuple[str, ...] = ()
    stock_adapted: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "accepted": self.accepted,
            "fact_id": self.fact_id,
            "lean_path": self.lean_path,
            "reason": self.reason,
            "undefined_symbols": list(self.undefined_symbols),
            "build_status": self.build_result.status if self.build_result else None,
            "attempts": self.build_result.attempts if self.build_result else 0,
        }
        if self.diagnostics:
            out["diagnostics"] = list(self.diagnostics)
        if self.stock_adapted:
            out["stock_adapted"] = True
        return out


class FactGraph:
    """Content-addressed Lean 4 Fact-Graph DAG backed by ``AsyncFS``."""

    INDEX_PATH = "fact_graph/index.json"
    GLOSSARY_PATH = "fact_graph/glossary.json"
    REVOCATION_LOG_PATH = "fact_graph/revocation_log.jsonl"

    def __init__(self, fs: AsyncFS) -> None:
        self._fs = fs
        self._lock = asyncio.Lock()
        self._cached_raw: str | None = None
        self._cached_index: dict[str, Any] = {
            "active": {},
            "revoked": {},
            "glossary": {},
        }
        self._fact_cache: dict[str, Fact] = {}
        self._cached_active_list: list[Fact] | None = None
        self._doc_tokens_cache: dict[
            tuple[str, str, str, str, str], tuple[int, dict[str, int]]
        ] = {}
        self._cached_bm25: tuple[list[Fact], BM25Index] | None = None
        self._lean_source_cache: dict[str, str] = {}
        self._last_verified_target_digest: str | None = None

    async def _load_index(self) -> dict[str, Any]:
        raw = await self._fs.read_text(self.INDEX_PATH)
        if not raw:
            if self._cached_raw != "":
                self._cached_raw = ""
                self._cached_index = {"active": {}, "revoked": {}, "glossary": {}}
                self._fact_cache.clear()
                self._cached_active_list = []
                self._cached_bm25 = None
            return self._cached_index
        if self._cached_raw is not None and (
            raw is self._cached_raw or raw == self._cached_raw
        ):
            return self._cached_index
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            self._cached_raw = None
            return {"active": {}, "revoked": {}, "glossary": {}}
        if not isinstance(data, dict):
            self._cached_raw = None
            return {"active": {}, "revoked": {}, "glossary": {}}
        data.setdefault("active", {})
        data.setdefault("revoked", {})
        data.setdefault("glossary", {})
        self._cached_raw = raw
        self._cached_index = data
        self._fact_cache.clear()
        self._cached_active_list = None
        self._cached_bm25 = None
        return data

    async def _save_index(self, index: dict[str, Any]) -> None:
        raw = json.dumps(index, ensure_ascii=False, indent=2) + "\n"
        await self._fs.write_text(self.INDEX_PATH, raw)
        await self._fs.write_text(
            self.GLOSSARY_PATH,
            json.dumps(index.get("glossary", {}), ensure_ascii=False, indent=2) + "\n",
        )
        self._cached_raw = raw
        self._cached_index = index
        self._cached_active_list = None
        self._cached_bm25 = None

    def _fact_for_record(self, fid: str, record: dict[str, Any]) -> Fact:
        cached = self._fact_cache.get(fid)
        if cached is not None:
            return cached
        fact = Fact.from_dict(record)
        self._fact_cache[fid] = fact
        return fact

    def _active_facts_from_index(self, index: dict[str, Any]) -> list[Fact]:
        if self._cached_active_list is not None and index is self._cached_index:
            return list(self._cached_active_list)
        active = index["active"]
        facts = [self._fact_for_record(fid, active[fid]) for fid in sorted(active)]
        if index is self._cached_index:
            self._cached_active_list = facts
        return list(facts)

    def _fact_counted_tokens(self, fact: Fact) -> tuple[int, dict[str, int]]:
        key = (
            fact.fact_id,
            fact.theorem_name,
            fact.statement,
            fact.proof,
            fact.intuition,
        )
        cached = self._doc_tokens_cache.get(key)
        if cached is not None:
            return cached
        tokens = tokenize(
            f"{fact.theorem_name} {fact.statement} {fact.proof} {fact.intuition} "
            f"{' '.join(fact.glossary_introduces.keys())}"
        )
        counted = count_terms(tokens)
        self._doc_tokens_cache[key] = counted
        return counted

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
        active: dict[str, Any],
        root_ids: list[str] | None = None,
        fact_cache: dict[str, Fact] | None = None,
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
        visit_state: dict[str, int] = {}  # 1 = visiting, 2 = visited
        for start_id in sorted(selected):
            if visit_state.get(start_id) == 2:
                continue
            stack: list[tuple[str, bool]] = [(start_id, False)]
            while stack:
                fid, expanded = stack.pop()
                if expanded:
                    if visit_state.get(fid) != 2:
                        visit_state[fid] = 2
                        cached = fact_cache.get(fid) if fact_cache is not None else None
                        if cached is None:
                            cached = Fact.from_dict(active[fid])
                            if fact_cache is not None:
                                fact_cache[fid] = cached
                        ordered.append(cached)
                    continue
                if fid not in selected or visit_state.get(fid) is not None:
                    continue
                visit_state[fid] = 1
                stack.append((fid, True))
                for pred in sorted(active[fid].get("predecessors") or [], reverse=True):
                    if pred in selected and visit_state.get(pred) is None:
                        stack.append((pred, False))
        return ordered

    @staticmethod
    def _descendants_from_active(active: dict[str, Any], fact_id: str) -> list[str]:
        dependents: dict[str, list[str]] = {}
        for fid in sorted(active.keys()):
            if fid == fact_id:
                continue
            for pred in active[fid].get("predecessors") or ():
                if pred:
                    dependents.setdefault(pred, []).append(fid)

        out: list[str] = []
        seen: set[str] = {fact_id}
        frontier = [fact_id]
        while frontier:
            cur = frontier.pop()
            for child in dependents.get(cur, ()):
                if child not in seen:
                    seen.add(child)
                    out.append(child)
                    frontier.append(child)
        return out

    async def active_facts(self) -> list[Fact]:
        """All currently active (non-revoked) facts sorted by ``fact_id``."""
        async with self._lock:
            index = await self._load_index()
            return self._active_facts_from_index(index)

    async def get(self, fact_id: str) -> Fact | None:
        async with self._lock:
            index = await self._load_index()
            data = index["active"].get(fact_id)
            return self._fact_for_record(fact_id, data) if data else None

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
        ``Danus/F_<fact_id>.lean``, any sound workspace-local ``.lean`` dependencies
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
        pkg_src_dir = ""
        lib_src_dirs: dict[str, str] = {}
        if raw_lakefile:
            try:
                parsed = tomllib.loads(raw_lakefile)
                if isinstance(parsed, dict):
                    lake_cfg = parsed
                    pkg_src_dir = _clean_rel_dir(parsed.get("srcDir"))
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

        async def _read_mod_candidates(mod_name: str) -> tuple[str, str] | None:
            root = mod_name.split(".", 1)[0]
            mod_rel = f"{mod_name.replace('.', '/')}.lean"
            lib_sd = lib_src_dirs.get(root, "")
            prefixed = "/".join(p for p in (pkg_src_dir, lib_sd, mod_rel) if p)
            candidates = [prefixed] if prefixed == mod_rel else [prefixed, mod_rel]
            for cand in candidates:
                src_txt = await self._fs.read_text(cand)
                if src_txt is not None:
                    return cand, src_txt
            return None

        # Stage clean helper libraries declared in workspace lakefile.toml (e.g. ChallengeDeps)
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
                root_lib = lib_name.split(".", 1)[0]
                if root_lib in _EXCLUDED_WORKSPACE_LIBS:
                    continue
                lib_sd = _clean_rel_dir(lib_entry.get("srcDir"))
                if lib_sd:
                    lib_src_dirs[root_lib] = lib_sd
                found = await _read_mod_candidates(lib_name)
                if found is not None:
                    candidate_rel, candidate_src = found
                    if not _has_sorry_or_admit(
                        candidate_src
                    ) and not _find_unsound_constructs(candidate_src):
                        local_deps[candidate_rel] = candidate_src
                        staged_root_libs.add(root_lib)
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
            if (
                root in external_roots
                or root in _EXCLUDED_WORKSPACE_LIBS
                or root == "Danus"
            ):
                continue
            found = await _read_mod_candidates(mod_name)
            if found is None:
                continue
            rel_path, dep_src = found
            if rel_path in local_deps:
                continue
            if _has_sorry_or_admit(dep_src) or _find_unsound_constructs(dep_src):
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

        # Atomic precheck + in-memory ancestor snapshot under self._lock
        ancestors: list[Fact] = []
        cached_anc_sources: dict[str, str] = {}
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
                ancestors = self._closure_from_active(
                    index["active"], preds, self._fact_cache
                )
                for anc in ancestors:
                    cached_src = self._lean_source_cache.get(anc.fact_id)
                    if cached_src is not None:
                        cached_anc_sources[anc.lean_path] = cached_src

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

        # Resolve any uncached ancestor Lean modules outside self._lock
        ancestor_sources: dict[str, str] = dict(cached_anc_sources)
        newly_loaded_sources: dict[str, str] = {}
        for anc in ancestors:
            if anc.lean_path in ancestor_sources:
                continue
            src = await self._fs.read_text(anc.lean_path)
            if src is None:
                src = render_lean_module(
                    fact_id=anc.fact_id,
                    theorem_name=anc.theorem_name,
                    predecessors=list(anc.predecessors),
                    statement=anc.statement,
                    proof=anc.proof,
                )
            else:
                newly_loaded_sources[anc.fact_id] = src
            ancestor_sources[anc.lean_path] = src

        if newly_loaded_sources:
            async with self._lock:
                for anc_id, anc_src in newly_loaded_sources.items():
                    if anc_id in self._cached_index.get("active", {}):
                        self._lean_source_cache[anc_id] = anc_src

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
        has_deliverable_roots = False
        if is_target:
            has_deliverable_roots = (
                await self._fs.read_text("Submission.lean") is not None
                or await self._fs.read_text("Solution.lean") is not None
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
            raw_build_res = await seele.build(
                stage_dir,
                stock_compat_modules=(lean_module_name(fact_id),),
                check_nanoda=bool(is_target and not has_deliverable_roots),
            )
            build_res = raw_build_res.strip_stage_prefix(stage_dir)
        finally:
            await self._fs.delete(stage_dir)

        unsound_tokens = _find_unsound_constructs(lean_source)
        excluded_imps = _find_excluded_imports(lean_source)
        stock_adapted = False
        adapted_err: str | None = None
        if build_res.is_kernel_sound and not unsound_tokens and not excluded_imps:
            adapted_src = build_res.adapted_source_for(
                mod_path, lean_module_name(fact_id)
            )
            if adapted_src is not None:
                adapted_unsound = _find_unsound_constructs(adapted_src)
                adapted_excl = _find_excluded_imports(adapted_src)
                if _has_sorry_or_admit(adapted_src) or adapted_unsound:
                    adapted_err = (
                        f"kernel_reject: scheme_c_v3 adapted source contains "
                        f"forbidden construct(s) {adapted_unsound or ['sorry']}"
                    )
                elif adapted_excl:
                    adapted_err = (
                        f"kernel_reject: scheme_c_v3 adapted source imports "
                        f"excluded module(s) {adapted_excl}"
                    )
                else:
                    lean_source = adapted_src
                    stock_adapted = True

        if (
            not build_res.is_kernel_sound
            or unsound_tokens
            or excluded_imps
            or adapted_err is not None
        ):
            async with self._lock:
                cur_index = await self._load_index()
                if fact_id not in cur_index["active"]:
                    await self._fs.delete(mod_path)
            if not build_res.is_kernel_sound:
                reason = build_res.rejection_reason()
            elif adapted_err is not None:
                reason = adapted_err
            elif excluded_imps:
                reason = f"kernel_reject: imports excluded module(s) {excluded_imps}"
            elif any(t in ("sorry", "admit", "sorryAx") for t in unsound_tokens):
                reason = "kernel_reject: declaration uses sorry/admit"
            else:
                reason = f"kernel_reject: unsound construct(s) {unsound_tokens}"
            diags = tuple(build_res.error_diagnostics()) or (
                (reason,) if reason else ()
            )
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
                    "diagnostics": list(diags),
                },
            )
            return FactSubmissionOutcome(
                accepted=False,
                fact_id=fact_id,
                lean_path=mod_path,
                reason=reason,
                build_result=build_res,
                diagnostics=diags,
            )

        # Keep existing exported Submission/F_<fact_id>.lean synchronized with Stock-clean source
        sub_fact_path = f"Submission/F_{fact_id}.lean"
        if await self._fs.read_text(sub_fact_path) is not None:
            await self._fs.write_text(
                sub_fact_path, _danus_to_submission_source(lean_source)
            )

        # Final target gate: verify Submission + Solution under scheme_c_v3 (+ Nanoda), excluding Challenge.lean
        if is_target and has_deliverable_roots:
            target_gate = await self._verify_deliverable_roots(
                seele=seele,
                candidate_fact=(fact_id, lean_source),
                check_nanoda=True,
            )
            if not target_gate["ok"]:
                t_reason = str(
                    target_gate.get("reason") or "target root verification failed"
                )
                t_diags = tuple(str(d) for d in (target_gate.get("diagnostics") or ()))
                t_build: SeeleBuildResult = target_gate.get("build_result") or build_res
                await global_memory.add(
                    author=author,
                    kind="verification",
                    title=f"fact_submit target rejected ({fact_id})",
                    body=f"Target root verification rejected Submission/Solution: {t_reason}",
                    status="refuted",
                    refs=[fact_id, *preds],
                    extra={
                        "accepted": False,
                        "stage": "target_root_verification",
                        "diagnostics": list(t_diags),
                    },
                )
                return FactSubmissionOutcome(
                    accepted=False,
                    fact_id=fact_id,
                    lean_path=mod_path,
                    reason=t_reason,
                    build_result=t_build,
                    diagnostics=t_diags or ((t_reason,) if t_reason else ()),
                )
            if target_gate.get("adapted_modules"):
                stock_adapted = True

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
                self._fact_cache[fact_id] = fact
                self._lean_source_cache[fact_id] = lean_source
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
                f"(0 sorry, standard axioms only"
                f"{', scheme_c_v3 adapted' if stock_adapted else ''})."
            ),
            status="verified",
            refs=[fact_id, *preds],
            extra={
                "accepted": True,
                "lean_module": fact.lean_module,
                "theorem_name": fact.theorem_name,
                "is_target": is_target,
                "attempts": build_res.attempts,
                "stock_adapted": stock_adapted,
            },
        )
        return FactSubmissionOutcome(
            accepted=True,
            fact_id=fact_id,
            lean_path=mod_path,
            build_result=build_res,
            stock_adapted=stock_adapted,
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
                self._fact_cache.pop(fid, None)
                self._lean_source_cache.pop(fid, None)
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
            self._last_verified_target_digest = None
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
        """BM25 search over active verified facts using a cached inverted index."""
        async with self._lock:
            index = await self._load_index()
            if self._cached_bm25 is not None and index is self._cached_index:
                facts, bm25_idx = self._cached_bm25
            else:
                facts = self._active_facts_from_index(index)
                bm25_idx = BM25Index()
                for f in facts:
                    dl, tf = self._fact_counted_tokens(f)
                    bm25_idx.add_counted(dl, tf)
                if index is self._cached_index:
                    self._cached_bm25 = (facts, bm25_idx)

        if not facts:
            return []
        hits = bm25_idx.top_k(query, limit=limit)
        return [
            {
                "fact_id": (fact := facts[idx]).fact_id,
                "theorem_name": fact.theorem_name,
                "lean_module": fact.lean_module,
                "score": round(score, 4),
                "statement": fact.statement,
                "predecessors": list(fact.predecessors),
                "is_target": fact.is_target,
            }
            for idx, score in hits
        ]

    async def topological_closure(
        self, root_ids: list[str] | None = None
    ) -> list[Fact]:
        """Return active facts in topological order (predecessors before dependents).

        If ``root_ids`` is given, restrict to the ancestor closure of those facts.
        """
        async with self._lock:
            index = await self._load_index()
            return self._closure_from_active(
                index["active"],
                root_ids,
                self._fact_cache if index is self._cached_index else None,
            )

    async def _load_lake_layout(
        self,
    ) -> tuple[dict[str, Any] | None, str, dict[str, str]]:
        raw_lakefile = await self._fs.read_text("lakefile.toml")
        if not raw_lakefile:
            return None, "", {}
        try:
            parsed = tomllib.loads(raw_lakefile)
        except ValueError:
            return None, "", {}
        if not isinstance(parsed, dict):
            return None, "", {}
        pkg_src_dir = _clean_rel_dir(parsed.get("srcDir"))
        lib_src_dirs: dict[str, str] = {}
        raw_libs = parsed.get("lean_lib")
        if isinstance(raw_libs, list):
            for entry in raw_libs:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                if not isinstance(name, str) or not name:
                    continue
                root = name.split(".", 1)[0]
                if root in _EXCLUDED_TARGET_LIBS:
                    continue
                sd = _clean_rel_dir(entry.get("srcDir"))
                if sd:
                    lib_src_dirs[root] = sd
        return parsed, pkg_src_dir, lib_src_dirs

    async def _resolve_workspace_module(
        self,
        mod_name: str,
        *,
        pkg_src_dir: str,
        lib_src_dirs: dict[str, str],
        candidate_fact: tuple[str, str] | None = None,
    ) -> tuple[str, str, bool] | None:
        root = mod_name.split(".", 1)[0]
        mod_rel = f"{mod_name.replace('.', '/')}.lean"
        if candidate_fact is not None and mod_name == lean_module_name(
            candidate_fact[0]
        ):
            return lean_module_path(candidate_fact[0]), candidate_fact[1], False

        lib_sd = lib_src_dirs.get(root, "")
        prefixed = "/".join(p for p in (pkg_src_dir, lib_sd, mod_rel) if p)
        candidates = [prefixed] if prefixed == mod_rel else [prefixed, mod_rel]
        for cand in candidates:
            txt = await self._fs.read_text(cand)
            if txt is not None:
                return cand, txt, False

        if mod_name.startswith("Submission.F_"):
            fid = mod_name.split(".", 1)[1][2:]
            if candidate_fact is not None and fid == candidate_fact[0]:
                return (
                    f"Submission/F_{fid}.lean",
                    _danus_to_submission_source(candidate_fact[1]),
                    True,
                )
            danus_src = self._lean_source_cache.get(fid)
            if danus_src is None:
                danus_src = await self._fs.read_text(lean_module_path(fid))
            if danus_src is not None:
                return (
                    f"Submission/F_{fid}.lean",
                    _danus_to_submission_source(danus_src),
                    True,
                )
        return None

    async def _verify_deliverable_roots(
        self,
        *,
        seele: SeeleClient,
        root_modules: Sequence[str] | None = None,
        candidate_fact: tuple[str, str] | None = None,
        check_nanoda: bool = True,
        allow_digest_cache: bool = False,
    ) -> dict[str, Any]:
        """Stage and verify ``Submission`` (+ ``Solution``), excluding ``Challenge.lean``."""
        lake_cfg, pkg_src_dir, lib_src_dirs = await self._load_lake_layout()
        local_ext_roots = _EXTERNAL_IMPORT_ROOTS - {"Danus"}

        requested_roots = list(root_modules) if root_modules else []
        if not requested_roots:
            sub_found = await self._resolve_workspace_module(
                "Submission",
                pkg_src_dir=pkg_src_dir,
                lib_src_dirs=lib_src_dirs,
                candidate_fact=candidate_fact,
            )
            sol_found = await self._resolve_workspace_module(
                "Solution",
                pkg_src_dir=pkg_src_dir,
                lib_src_dirs=lib_src_dirs,
                candidate_fact=candidate_fact,
            )
            if sub_found is None and sol_found is None:
                return {
                    "ok": True,
                    "skipped": True,
                    "status": "ok",
                    "reason": "",
                    "diagnostics": [],
                    "adapted_modules": [],
                }
            if sub_found is not None:
                requested_roots.append("Submission")
            if sol_found is not None:
                requested_roots.append("Solution")

        staged_map: dict[str, str] = {}
        mod_to_rel: dict[str, str] = {}
        materialized_paths: set[str] = set()
        staged_root_libs: set[str] = set()
        pending_mods: list[str] = []

        for r_mod in requested_roots:
            r_clean = r_mod[:-5].replace("/", ".") if r_mod.endswith(".lean") else r_mod
            r_root = r_clean.split(".", 1)[0]
            if r_root in _EXCLUDED_TARGET_LIBS:
                reason = (
                    f"target_reject: {r_mod} is an excluded stub module and "
                    "must not be built in scheme_c_v3 verification"
                )
                return {
                    "ok": False,
                    "status": "failed",
                    "reason": reason,
                    "diagnostics": [reason],
                    "adapted_modules": [],
                }
            if r_clean not in pending_mods:
                pending_mods.append(r_clean)

        # Include clean shared workspace helper libs (e.g. ChallengeDeps)
        if lake_cfg is not None and isinstance(lake_cfg.get("lean_lib"), list):
            for lib_entry in lake_cfg["lean_lib"]:
                if not isinstance(lib_entry, dict):
                    continue
                lib_name = lib_entry.get("name")
                if not isinstance(lib_name, str) or not lib_name:
                    continue
                root_lib = lib_name.split(".", 1)[0]
                if root_lib in _EXCLUDED_WORKSPACE_LIBS or root_lib == "Danus":
                    continue
                found_helper = await self._resolve_workspace_module(
                    lib_name,
                    pkg_src_dir=pkg_src_dir,
                    lib_src_dirs=lib_src_dirs,
                    candidate_fact=candidate_fact,
                )
                if found_helper is not None:
                    h_rel, h_src, _ = found_helper
                    if not _has_sorry_or_admit(h_src) and not _find_unsound_constructs(
                        h_src
                    ):
                        staged_map[h_rel] = h_src
                        mod_to_rel[lib_name] = h_rel
                        staged_root_libs.add(root_lib)
                        for imp in _extract_local_imports(
                            h_src,
                            external_roots=local_ext_roots,
                            excluded_roots=_EXCLUDED_TARGET_LIBS,
                        ):
                            if imp not in pending_mods:
                                pending_mods.append(imp)

        inspected: set[str] = set()
        while pending_mods:
            mod_name = pending_mods.pop(0)
            if mod_name in inspected:
                continue
            inspected.add(mod_name)
            root = mod_name.split(".", 1)[0]
            if root in local_ext_roots:
                continue
            if root in _EXCLUDED_TARGET_LIBS:
                reason = f"target_reject: imports excluded module '{mod_name}'"
                return {
                    "ok": False,
                    "status": "failed",
                    "reason": reason,
                    "diagnostics": [reason],
                    "adapted_modules": [],
                }
            found = await self._resolve_workspace_module(
                mod_name,
                pkg_src_dir=pkg_src_dir,
                lib_src_dirs=lib_src_dirs,
                candidate_fact=candidate_fact,
            )
            if found is None:
                if (
                    root in ("Submission", "Solution", "Danus")
                    or mod_name in requested_roots
                ):
                    reason = f"target_reject: missing imported module '{mod_name}'"
                    return {
                        "ok": False,
                        "status": "failed",
                        "reason": reason,
                        "diagnostics": [reason],
                        "adapted_modules": [],
                    }
                continue
            rel_path, src_txt, was_materialized = found
            forbid_roots = (
                _EXCLUDED_TARGET_LIBS | {"Solution"}
                if root in ("Submission", "Danus")
                else _EXCLUDED_TARGET_LIBS
            )
            bad_imps = _find_excluded_imports(src_txt, excluded_roots=forbid_roots)
            if bad_imps:
                reason = (
                    f"target_reject: {rel_path} imports excluded module(s) {bad_imps}"
                )
                return {
                    "ok": False,
                    "status": "failed",
                    "reason": reason,
                    "diagnostics": [reason],
                    "adapted_modules": [],
                }
            bad_unsound = _find_unsound_constructs(src_txt)
            if _has_sorry_or_admit(src_txt) or bad_unsound:
                toks = bad_unsound or ["sorry"]
                reason = (
                    f"target_reject: {rel_path} contains incomplete/unsound "
                    f"construct(s) {toks}"
                )
                return {
                    "ok": False,
                    "status": "failed",
                    "reason": reason,
                    "diagnostics": [reason],
                    "adapted_modules": [],
                }
            staged_map[rel_path] = src_txt
            mod_to_rel[mod_name] = rel_path
            staged_root_libs.add(root)
            if was_materialized:
                materialized_paths.add(rel_path)
            for imp in _extract_local_imports(
                src_txt,
                external_roots=local_ext_roots,
                excluded_roots=frozenset(),
            ):
                imp_root = imp.split(".", 1)[0]
                if imp_root in forbid_roots:
                    reason = (
                        f"target_reject: {rel_path} imports excluded module '{imp}'"
                    )
                    return {
                        "ok": False,
                        "status": "failed",
                        "reason": reason,
                        "diagnostics": [reason],
                        "adapted_modules": [],
                    }
                if imp not in inspected and imp not in pending_mods:
                    pending_mods.append(imp)

        def _compute_snapshot_digest(files_map: dict[str, str]) -> str:
            h = hashlib.sha256()
            h.update(
                f"nanoda={bool(check_nanoda)}|stock={seele.effective_stock_compat}\n".encode()
            )
            for rel, content in sorted(files_map.items()):
                h.update(f"{rel}\0{len(content)}\0".encode())
                h.update(content.encode("utf-8"))
                h.update(b"\0")
            return h.hexdigest()

        pre_digest = _compute_snapshot_digest(staged_map)
        is_full_deliverable_gate = root_modules is None and candidate_fact is None
        if (
            allow_digest_cache
            and is_full_deliverable_gate
            and not materialized_paths
            and self._last_verified_target_digest == pre_digest
        ):
            return {
                "ok": True,
                "cached": True,
                "status": "ok",
                "reason": "",
                "diagnostics": [],
                "adapted_modules": [],
            }

        target_modules = [
            m
            for m in mod_to_rel
            if m.split(".", 1)[0] in ("Submission", "Solution", "Danus")
        ]
        default_targets = [
            r for r in ("Submission", "Solution") if r in staged_root_libs
        ] or sorted(staged_root_libs)

        stage_dir = f".danus/stage_target_{uuid.uuid4().hex[:10]}"
        try:
            for rel_path, content in sorted(staged_map.items()):
                await self._fs.write_text(f"{stage_dir}/{rel_path}", content)
            if lake_cfg is not None:
                raw_toolchain = await self._fs.read_text("lean-toolchain")
                raw_manifest = await self._fs.read_text("lake-manifest.json")
                requires = lake_cfg.get("require")
                has_requires = isinstance(requires, list) and len(requires) > 0
                if raw_toolchain is not None and (
                    not has_requires or raw_manifest is not None
                ):
                    await self._fs.write_text(
                        f"{stage_dir}/lean-toolchain", raw_toolchain
                    )
                    if raw_manifest is not None:
                        await self._fs.write_text(
                            f"{stage_dir}/lake-manifest.json", raw_manifest
                        )
                    staged_toml = _render_staged_lakefile(
                        lake_cfg,
                        staged_root_libs,
                        set(staged_map),
                        default_targets=default_targets,
                        include_danus_lib=("Danus" in staged_root_libs),
                    )
                    await self._fs.write_text(f"{stage_dir}/lakefile.toml", staged_toml)
            raw_res = await seele.build(
                stage_dir,
                stock_compat_modules=tuple(target_modules),
                check_nanoda=check_nanoda,
            )
            build_res = raw_res.strip_stage_prefix(stage_dir)
        finally:
            await self._fs.delete(stage_dir)

        if not build_res.is_kernel_sound:
            reason = build_res.rejection_reason()
            diags = build_res.error_diagnostics() or ([reason] if reason else [])
            return {
                "ok": False,
                "status": build_res.status,
                "reason": reason,
                "diagnostics": diags,
                "build_result": build_res,
                "adapted_modules": [],
            }

        for sc_mod, sc in build_res.scheme_c_results.items():
            sc_root = sc_mod.split(".", 1)[0]
            if sc_root not in ("Submission", "Danus") and (
                sc.status == "adapted_pass" or sc.source_modified
            ):
                reason = (
                    f"target_reject: frozen module '{sc_mod}' cannot be modified "
                    "by scheme_c_v3 adaptation"
                )
                return {
                    "ok": False,
                    "status": "failed",
                    "reason": reason,
                    "diagnostics": [reason],
                    "build_result": build_res,
                    "adapted_modules": [],
                }

        writes_to_persist: dict[str, str] = {}
        adapted_modules: list[str] = []
        for mod_name, rel_path in mod_to_rel.items():
            root = mod_name.split(".", 1)[0]
            if root not in ("Submission", "Danus"):
                continue
            adapted_src = build_res.adapted_source_for(mod_name, rel_path)
            if adapted_src is not None:
                forbid_roots = (
                    _EXCLUDED_WORKSPACE_LIBS
                    if root == "Danus"
                    else _EXCLUDED_TARGET_LIBS | {"Solution"}
                )
                bad_unsound = _find_unsound_constructs(adapted_src)
                bad_imps = _find_excluded_imports(
                    adapted_src, excluded_roots=forbid_roots
                )
                if _has_sorry_or_admit(adapted_src) or bad_unsound:
                    reason = (
                        f"target_reject: scheme_c_v3 adapted source for {rel_path} "
                        f"contains forbidden construct(s) {bad_unsound or ['sorry']}"
                    )
                    return {
                        "ok": False,
                        "status": "failed",
                        "reason": reason,
                        "diagnostics": [reason],
                        "build_result": build_res,
                        "adapted_modules": [],
                    }
                if bad_imps:
                    reason = (
                        f"target_reject: scheme_c_v3 adapted source for {rel_path} "
                        f"imports excluded module(s) {bad_imps}"
                    )
                    return {
                        "ok": False,
                        "status": "failed",
                        "reason": reason,
                        "diagnostics": [reason],
                        "build_result": build_res,
                        "adapted_modules": [],
                    }
                writes_to_persist[rel_path] = adapted_src
                staged_map[rel_path] = adapted_src
                adapted_modules.append(mod_name)
            elif rel_path in materialized_paths:
                writes_to_persist[rel_path] = staged_map[rel_path]

        for rel_path, content in sorted(writes_to_persist.items()):
            await self._fs.write_text(rel_path, content)
            if rel_path.startswith("Danus/F_") and rel_path.endswith(".lean"):
                fid = rel_path[len("Danus/F_") : -len(".lean")]
                async with self._lock:
                    if fid in self._cached_index.get("active", {}):
                        self._lean_source_cache[fid] = content

        if check_nanoda and root_modules is None:
            self._last_verified_target_digest = _compute_snapshot_digest(staged_map)

        return {
            "ok": True,
            "status": "ok",
            "reason": "",
            "diagnostics": [],
            "build_result": build_res,
            "adapted_modules": adapted_modules,
        }

    async def verify_workspace_target(
        self,
        *,
        seele: SeeleClient,
        global_memory: GlobalMemory | None = None,
        author: str = "main",
        check_nanoda: bool = True,
    ) -> dict[str, Any]:
        """Verify final ``Submission`` + ``Solution`` roots under ``scheme_c_v3`` (+ Nanoda)."""
        outcome = await self._verify_deliverable_roots(
            seele=seele,
            root_modules=None,
            candidate_fact=None,
            check_nanoda=check_nanoda,
            allow_digest_cache=True,
        )
        if outcome["ok"]:
            return outcome

        self._last_verified_target_digest = None
        demoted_ids: list[str] = []
        async with self._lock:
            index = await self._load_index()
            for fid, rec in index["active"].items():
                if rec.get("is_target"):
                    rec["is_target"] = False
                    self._fact_cache.pop(fid, None)
                    demoted_ids.append(fid)
            if demoted_ids:
                await self._save_index(index)
                for fid in demoted_ids:
                    updated_fact = self._fact_for_record(fid, index["active"][fid])
                    await self._fs.write_text(
                        f"fact_graph/facts/{fid}.md",
                        serialize_fact_markdown(updated_fact),
                    )

        if global_memory is not None:
            reason = str(outcome.get("reason") or "target root verification failed")
            diags = list(outcome.get("diagnostics") or ())
            await global_memory.add(
                author=author,
                kind="verification",
                title="Target root verification failed (Submission + Solution)",
                body=f"Stock Lean scheme_c_v3 root verification failed: {reason}",
                status="refuted",
                refs=demoted_ids,
                extra={
                    "accepted": False,
                    "stage": "verify_workspace_target",
                    "diagnostics": diags,
                    "demoted_target_facts": demoted_ids,
                },
            )
        return outcome

    async def verify_workspace_module(
        self,
        *,
        seele: SeeleClient,
        target: str = "Submission.lean",
        check_nanoda: bool = False,
    ) -> dict[str, Any]:
        """Verify workspace Lean target(s) via Seele + ``scheme_c_v3`` without ``Challenge.lean``."""
        raw = str(target or "").strip().lstrip("./")
        if raw in (
            "",
            ".",
            "root",
            "Submission",
            "Submission.lean",
            "Solution",
            "Solution.lean",
        ):
            sub_txt = await self._fs.read_text("Submission.lean")
            sol_txt = await self._fs.read_text("Solution.lean")
            roots: list[str] | None = None
            if raw in ("Submission", "Submission.lean") and sol_txt is None:
                roots = ["Submission"]
            elif (
                raw in ("Submission", "Submission.lean")
                and sub_txt is not None
                and sol_txt is not None
            ):
                roots = ["Submission", "Solution"]
            elif raw in ("Solution", "Solution.lean"):
                roots = (
                    ["Submission", "Solution"] if sub_txt is not None else ["Solution"]
                )
            res = await self._verify_deliverable_roots(
                seele=seele,
                root_modules=roots,
                candidate_fact=None,
                check_nanoda=check_nanoda,
                allow_digest_cache=False,
            )
        else:
            res = await self._verify_deliverable_roots(
                seele=seele,
                root_modules=[raw],
                candidate_fact=None,
                check_nanoda=check_nanoda,
                allow_digest_cache=False,
            )
        return {
            "ok": bool(res.get("ok", False)),
            "status": str(res.get("status") or ("ok" if res.get("ok") else "failed")),
            "reason": str(res.get("reason") or ""),
            "diagnostics": list(res.get("diagnostics") or ()),
            "adapted_modules": list(res.get("adapted_modules") or ()),
        }
