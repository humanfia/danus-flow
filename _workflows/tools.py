"""Role-gated ReflectiveTools enforcing Danus separation of powers.

Enforced invariants:
  - ``WorkerAgent`` exposes ``(gm_add, gm_search, fact_submit, fact_search, seele_search)``
    and structurally has NO ``fact_revoke``.
  - ``MainAgent`` exposes ``(gm_add, gm_search, fact_search, fact_revoke, seele_search)``
    and structurally has NO ``fact_submit``.
  - ``fact_submit`` writes to ``FactGraph`` iff ``seele build --json`` is kernel-sound
    and always logs a ``verification`` entry to ``GlobalMemory``.
"""

from __future__ import annotations

import contextvars
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from hmz.flows import (
    Access,
    Agent,
    FakeTool,
    FakeToolAgentMixin,
    Permission,
    Rule,
    allow,
    deny,
    read_only,
)
from pydantic import BaseModel, Field

try:
    from hmz.runtime.flowing.viewing import CALLING as _HMZ_FLOW_CALLING
except ImportError:  # pragma: no cover
    _HMZ_FLOW_CALLING = None

from _core.factgraph import FactGraph
from _core.memory import GlobalMemory
from _seele.runtime import SeeleClient

if TYPE_CHECKING:
    from collections.abc import Iterator

WORKER_SKILL = "danus-worker"
MAIN_SKILL = "danus-main"
AUTHOR_SKILL = "danus-author"
SUMMARY_SKILL = "danus-summary"


@dataclass
class DanusRuntimeContext:
    """Active per-run stores bound across both task-local and ``tools.sock`` threads."""

    problem_id: str
    fact_graph: FactGraph
    global_memory: GlobalMemory
    seele: SeeleClient
    active_authors: list[str] = field(default_factory=list)


_RUNTIME_CTX: contextvars.ContextVar[DanusRuntimeContext | None] = (
    contextvars.ContextVar("danus_runtime_ctx", default=None)
)
_CURRENT_AUTHOR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "danus_current_author", default=""
)
# Cross-thread registries for real hmz Toolbox -> asyncio.run_coroutine_threadsafe tool calls
_CALL_CTX_REGISTRY: dict[int, DanusRuntimeContext] = {}
_ACTIVE_CTX_STACK: list[DanusRuntimeContext] = []


@contextmanager
def bind_runtime_context(
    ctx: DanusRuntimeContext, *, author: str | None = None
) -> Iterator[None]:
    """Bind ``DanusRuntimeContext`` for both task-local calls and ``tools.sock`` threads."""
    tok_ctx = _RUNTIME_CTX.set(ctx)
    tok_author = _CURRENT_AUTHOR.set(author) if author is not None else None
    call_node = _HMZ_FLOW_CALLING.get() if _HMZ_FLOW_CALLING is not None else None
    call_key = id(call_node) if call_node is not None else None
    prev_call_ctx = _CALL_CTX_REGISTRY.get(call_key) if call_key is not None else None
    if call_key is not None:
        _CALL_CTX_REGISTRY[call_key] = ctx
    _ACTIVE_CTX_STACK.append(ctx)
    if author is not None:
        ctx.active_authors.append(author)
    try:
        yield
    finally:
        if author is not None:
            for idx in range(len(ctx.active_authors) - 1, -1, -1):
                if ctx.active_authors[idx] == author:
                    ctx.active_authors.pop(idx)
                    break
        for idx in range(len(_ACTIVE_CTX_STACK) - 1, -1, -1):
            if _ACTIVE_CTX_STACK[idx] is ctx:
                _ACTIVE_CTX_STACK.pop(idx)
                break
        if call_key is not None:
            if prev_call_ctx is None:
                _CALL_CTX_REGISTRY.pop(call_key, None)
            else:
                _CALL_CTX_REGISTRY[call_key] = prev_call_ctx
        if tok_author is not None:
            _CURRENT_AUTHOR.reset(tok_author)
        _RUNTIME_CTX.reset(tok_ctx)


@contextmanager
def bind_author(author: str) -> Iterator[None]:
    """Bind the active agent identity for tool attribution in this task and ``ctx``."""
    tok = _CURRENT_AUTHOR.set(author)
    ctx = _RUNTIME_CTX.get() or (_ACTIVE_CTX_STACK[-1] if _ACTIVE_CTX_STACK else None)
    if ctx is not None:
        ctx.active_authors.append(author)
    try:
        yield
    finally:
        if ctx is not None:
            for idx in range(len(ctx.active_authors) - 1, -1, -1):
                if ctx.active_authors[idx] == author:
                    ctx.active_authors.pop(idx)
                    break
        _CURRENT_AUTHOR.reset(tok)


def _require_ctx() -> DanusRuntimeContext:
    ctx = _RUNTIME_CTX.get()
    if ctx is not None:
        return ctx
    if _HMZ_FLOW_CALLING is not None:
        call_node = _HMZ_FLOW_CALLING.get()
        if call_node is not None:
            bound = _CALL_CTX_REGISTRY.get(id(call_node))
            if bound is not None:
                return bound
    if _ACTIVE_CTX_STACK:
        return _ACTIVE_CTX_STACK[-1]
    raise RuntimeError("DanusRuntimeContext is not bound in this task")


def _resolve_author(
    ctx: DanusRuntimeContext,
    *,
    explicit: str = "",
    role_default: str = "worker",
) -> str:
    if explicit.strip():
        return explicit.strip()
    local_author = _CURRENT_AUTHOR.get()
    if local_author:
        return local_author
    if role_default == "main":
        return "main"
    worker_authors = [a for a in ctx.active_authors if a and a != "main"]
    if len(set(worker_authors)) == 1:
        return worker_authors[-1]
    if worker_authors:
        return worker_authors[-1]
    if ctx.active_authors:
        return ctx.active_authors[-1]
    return role_default


# ---------------------------------------------------------------------------
# Tool Input Schemas
# ---------------------------------------------------------------------------


class GmAddInput(BaseModel):
    kind: str = Field(
        description=(
            "One of the 11 Danus GlobalMemory kinds: conclusion, example, "
            "counterexample, proof_attempt, plan, dead_end, direction, obstacle, "
            "master_guidance, verification, elaboration."
        )
    )
    title: str = Field(description="Concise title summarizing the memory entry.")
    body: str = Field(description="Full content of the memory entry.")
    status: str | None = Field(
        default=None,
        description="Optional lifecycle status (unverified/verifying/verified/refuted/open/supported/challenged).",
    )
    tags: list[str] = Field(default_factory=list, description="Optional search tags.")
    refs: list[str] = Field(
        default_factory=list,
        description="Optional referenced fact_ids or entry_ids.",
    )
    author: str = Field(
        default="",
        description="Optional agent identifier (e.g. 'worker-1' or 'main').",
    )


class GmSearchInput(BaseModel):
    query: str = Field(description="BM25 search query over GlobalMemory.")
    kind: str | None = Field(default=None, description="Optional kind filter.")
    author: str | None = Field(default=None, description="Optional author filter.")
    limit: int = Field(default=10, ge=1, le=50)


class FactSubmitInput(BaseModel):
    statement: str = Field(
        description="Lean 4 theorem/lemma statement (or proposition type)."
    )
    proof: str = Field(description="Lean 4 tactic proof body (zero sorry/admit).")
    theorem_name: str = Field(
        default="",
        description="Optional Lean theorem identifier inside Danus.F_<fact_id>.",
    )
    predecessors: list[str] = Field(
        default_factory=list,
        description="Active predecessor fact_ids imported as Danus.F_<id>.",
    )
    glossary_introduces: dict[str, str] = Field(
        default_factory=dict,
        description="Map of newly introduced symbol -> mathematical definition.",
    )
    intuition: str = Field(
        default="",
        description="Optional human-readable proof intuition.",
    )
    external_refs: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional structured bibliography (excluded from content hash).",
    )
    lean_code: str | None = Field(
        default=None,
        description="Optional full Lean 4 module source overriding default template.",
    )
    is_target: bool = Field(
        default=False,
        description="Set True iff this fact directly proves the problem's target theorem.",
    )
    author: str = Field(
        default="",
        description="Optional worker identifier (e.g. 'worker-1').",
    )


class FactSearchInput(BaseModel):
    query: str = Field(description="BM25 search query over active verified facts.")
    limit: int = Field(default=10, ge=1, le=50)


class FactRevokeInput(BaseModel):
    fact_id: str = Field(description="Active fact_id to cascade-revoke.")
    reason: str = Field(description="Explicit mathematical or structural reason.")


class SeeleSearchInput(BaseModel):
    query: str = Field(
        description="Search query across Mathlib and the project's Seele library."
    )
    limit: int = Field(default=10, ge=1, le=50)


class LeanBuildInput(BaseModel):
    target: str = Field(
        default="Submission.lean",
        description=(
            "Workspace-relative Lean target (`Submission.lean`, `Solution.lean`, "
            "`Submission/F_<id>.lean`, or `Danus/F_<id>.lean`; excludes `Challenge.lean`)."
        ),
    )
    check_nanoda: bool = Field(
        default=False,
        description="Also run Nanoda independent typechecker when supported.",
    )


# ---------------------------------------------------------------------------
# Tool Handlers
# ---------------------------------------------------------------------------


async def _handle_gm_add(
    args: GmAddInput, *, role_default: str = "worker"
) -> dict[str, Any]:
    ctx = _require_ctx()
    entry = await ctx.global_memory.add(
        author=_resolve_author(ctx, explicit=args.author, role_default=role_default),
        kind=args.kind,
        title=args.title,
        body=args.body,
        status=args.status,
        tags=args.tags,
        refs=args.refs,
    )
    return entry.to_dict()


async def _handle_worker_gm_add(args: GmAddInput) -> dict[str, Any]:
    return await _handle_gm_add(args, role_default="worker")


async def _handle_main_gm_add(args: GmAddInput) -> dict[str, Any]:
    return await _handle_gm_add(args, role_default="main")


async def _handle_gm_search(args: GmSearchInput) -> list[dict[str, Any]]:
    ctx = _require_ctx()
    return await ctx.global_memory.search(
        args.query, kind=args.kind, author=args.author, limit=args.limit
    )


async def _handle_fact_submit(args: FactSubmitInput) -> dict[str, Any]:
    ctx = _require_ctx()
    outcome = await ctx.fact_graph.submit(
        seele=ctx.seele,
        global_memory=ctx.global_memory,
        problem_id=ctx.problem_id,
        author=_resolve_author(ctx, explicit=args.author, role_default="worker"),
        statement=args.statement,
        proof=args.proof,
        theorem_name=args.theorem_name,
        predecessors=args.predecessors,
        glossary_introduces=args.glossary_introduces,
        intuition=args.intuition,
        external_refs=args.external_refs,
        lean_code=args.lean_code,
        is_target=args.is_target,
    )
    return outcome.to_dict()


async def _handle_fact_search(args: FactSearchInput) -> list[dict[str, Any]]:
    ctx = _require_ctx()
    return await ctx.fact_graph.search(args.query, limit=args.limit)


async def _handle_fact_revoke(args: FactRevokeInput) -> dict[str, Any]:
    ctx = _require_ctx()
    revoked = await ctx.fact_graph.revoke(args.fact_id, reason=args.reason)
    preview_ids = ", ".join(revoked[:50])
    if len(revoked) > 50:
        preview_ids += f", ... (+{len(revoked) - 50} more)"
    await ctx.global_memory.add(
        author=_resolve_author(ctx, role_default="main"),
        kind="direction",
        title=f"fact_revoke cascade ({args.fact_id})",
        body=f"Revoked {len(revoked)} fact(s) ({preview_ids}): {args.reason}",
        status="open",
        refs=revoked,
    )
    return {"revoked": revoked, "count": len(revoked)}


async def _handle_seele_search(args: SeeleSearchInput) -> list[dict[str, Any]]:
    ctx = _require_ctx()
    hits = await ctx.seele.search(args.query, limit=args.limit)
    return [h.to_dict() for h in hits]


async def _handle_lean_build(args: LeanBuildInput) -> dict[str, Any]:
    ctx = _require_ctx()
    return await ctx.fact_graph.verify_workspace_module(
        seele=ctx.seele,
        target=args.target,
        check_nanoda=args.check_nanoda,
    )


# ---------------------------------------------------------------------------
# Role-Gated FakeTool Definitions
# ---------------------------------------------------------------------------

WORKER_GM_ADD_TOOL = FakeTool(
    name="gm_add",
    about="Append an entry to project-shared GlobalMemory.",
    call=_handle_worker_gm_add,
    takes=GmAddInput,
)
MAIN_GM_ADD_TOOL = FakeTool(
    name="gm_add",
    about="Append an entry to project-shared GlobalMemory.",
    call=_handle_main_gm_add,
    takes=GmAddInput,
)
GM_ADD_TOOL = WORKER_GM_ADD_TOOL
GM_SEARCH_TOOL = FakeTool(
    name="gm_search",
    about="Search project-shared GlobalMemory using BM25.",
    call=_handle_gm_search,
    takes=GmSearchInput,
)
FACT_SUBMIT_TOOL = FakeTool(
    name="fact_submit",
    about="Submit a fact through Seele. Targets also require native Stock Lean verification.",
    call=_handle_fact_submit,
    takes=FactSubmitInput,
)
FACT_SEARCH_TOOL = FakeTool(
    name="fact_search",
    about="Search active kernel-verified facts in FactGraph using BM25.",
    call=_handle_fact_search,
    takes=FactSearchInput,
)
FACT_REVOKE_TOOL = FakeTool(
    name="fact_revoke",
    about="Cascade-revoke a fact and all transitive dependents from FactGraph.",
    call=_handle_fact_revoke,
    takes=FactRevokeInput,
)
SEELE_SEARCH_TOOL = FakeTool(
    name="seele_search",
    about="Search Mathlib and the project's verified Seele library.",
    call=_handle_seele_search,
    takes=SeeleSearchInput,
)
LEAN_BUILD_TOOL = FakeTool(
    name="lean_build",
    about=(
        "Verify workspace Lean module(s) (`Submission`, `Solution`, or a `.lean` path) "
        "via Seele and check deliverable roots with native Stock Lean, excluding `Challenge.lean`."
    ),
    call=_handle_lean_build,
    takes=LeanBuildInput,
)

# Strict Danus role separation tables
WORKER_TOOLS: tuple[FakeTool, ...] = (
    WORKER_GM_ADD_TOOL,
    GM_SEARCH_TOOL,
    FACT_SUBMIT_TOOL,
    FACT_SEARCH_TOOL,
    SEELE_SEARCH_TOOL,
    LEAN_BUILD_TOOL,
)

MAIN_TOOLS: tuple[FakeTool, ...] = (
    MAIN_GM_ADD_TOOL,
    GM_SEARCH_TOOL,
    FACT_SEARCH_TOOL,
    FACT_REVOKE_TOOL,
    SEELE_SEARCH_TOOL,
)


def worker_tool_names() -> tuple[str, ...]:
    return tuple(t.name for t in WORKER_TOOLS)


def main_tool_names() -> tuple[str, ...]:
    return tuple(t.name for t in MAIN_TOOLS)


# ---------------------------------------------------------------------------
# Typed Agent Roles (explicit network=True / WebSearch ON + deny_paths guard)
# ---------------------------------------------------------------------------


def _normalize_deny_rule_path(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if ".." in text.split("/"):
        return str(Path(text).expanduser().resolve())
    if text in ("/", "~", ".") or text.startswith(("/", "~/", "./")):
        return text
    return f"./{text}"


def permission_with_deny_paths(
    *,
    preset: str = "workspace-write",
    deny_paths: Sequence[str] = (),
    network: bool = True,
) -> Permission:
    """Build a ``Permission`` keeping ``network=True`` (`WebSearch` ON) while hiding ``deny_paths``."""
    clean_denies = tuple(
        dict.fromkeys(
            norm
            for p in deny_paths
            if isinstance(p, str) and (norm := _normalize_deny_rule_path(p))
        )
    )
    if not clean_denies:
        return Permission(preset=preset, network=network)
    host_denies = tuple(
        deny(p) for p in clean_denies if not (p == "." or p.startswith("./"))
    )
    workspace_denies = tuple(
        deny(p) for p in clean_denies if p == "." or p.startswith("./")
    )
    work_anchor = (read_only("."),) if preset == "read-only" else (allow("."),)
    return Permission(
        preset=preset,
        network=network,
        granular=(*host_denies, *work_anchor, *workspace_denies),
    )


def extract_deny_paths(permission: Permission | None) -> tuple[str, ...]:
    if permission is None:
        return ()
    return tuple(
        dict.fromkeys(
            rule.path
            for rule in permission.granular
            if isinstance(rule, Rule) and rule.access == Access.NONE and rule.path
        )
    )


def narrow_agent_deny_paths[TAgent: Agent](
    agent: TAgent,
    deny_paths: Sequence[str] = (),
) -> TAgent:
    """Narrow ``agent`` to hide ``deny_paths`` while preserving its preset and ``network=True``."""
    grant = getattr(agent, "grant", None)
    base_perm = getattr(grant, "permission", None)
    if not isinstance(base_perm, Permission):
        base_perm = getattr(
            agent,
            "_permission",
            Permission(preset="workspace-write", network=True),
        )
    inherited = extract_deny_paths(base_perm)
    merged_denies = tuple(
        dict.fromkeys(
            norm
            for p in (*inherited, *deny_paths)
            if isinstance(p, str) and (norm := _normalize_deny_rule_path(p))
        )
    )
    if not merged_denies or merged_denies == inherited:
        return agent
    narrowed = permission_with_deny_paths(
        preset=base_perm.preset,
        deny_paths=merged_denies,
        network=base_perm.network,
    )
    return agent.derive(permission=narrowed)


class _DenyPathsAgentMixin:
    """Role helpers exposing ``deny_paths`` and ``with_deny_paths`` without extra role fields."""

    _permission: Permission

    @property
    def deny_paths(self) -> tuple[str, ...]:
        grant = getattr(self, "grant", None)
        perm = getattr(grant, "permission", None)
        return extract_deny_paths(
            perm if isinstance(perm, Permission) else getattr(self, "_permission", None)
        )

    @classmethod
    def permission_for(cls, *, deny_paths: Sequence[str] = ()) -> Permission:
        base = getattr(
            cls,
            "_permission",
            Permission(preset="workspace-write", network=True),
        )
        return permission_with_deny_paths(
            preset=base.preset or "workspace-write",
            deny_paths=(*extract_deny_paths(base), *deny_paths),
            network=bool(base.network),
        )

    @classmethod
    def with_deny_paths(cls, *deny_paths: str) -> type[Self]:
        perm = cls.permission_for(deny_paths=deny_paths)
        return type(cls.__name__, (cls,), {"_permission": perm})


class WorkerAgent(_DenyPathsAgentMixin, Agent, FakeToolAgentMixin):
    """Formal-Danus proving worker: can ``fact_submit``, cannot ``fact_revoke``."""

    _permission = Permission(preset="workspace-write", network=True)
    _skills = (WORKER_SKILL,)
    _tools = WORKER_TOOLS


class MainAgent(_DenyPathsAgentMixin, Agent, FakeToolAgentMixin):
    """Formal-Danus orchestrator: can ``fact_revoke`` and steer, cannot ``fact_submit``."""

    _permission = Permission(preset="read-only", network=True)
    _skills = (MAIN_SKILL,)
    _tools = MAIN_TOOLS


class OracleAgent(_DenyPathsAgentMixin, Agent):
    """Optional read-only mathematical advisor consulted by MainAgent."""

    _permission = Permission(preset="read-only", network=True)


class AuthorAgent(_DenyPathsAgentMixin, Agent):
    """Isolated LaTeX manuscript author fed verified FactGraph closure."""

    _permission = Permission(preset="workspace-write", network=True)
    _skills = (AUTHOR_SKILL,)


class SummarizerAgent(_DenyPathsAgentMixin, Agent):
    """Isolated human-summary writer fed only scrubbed verified mathematics."""

    _permission = Permission(preset="read-only", network=True)
    _skills = (SUMMARY_SKILL,)
