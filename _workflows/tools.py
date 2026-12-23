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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hmz.flows import Agent, FakeTool, FakeToolAgentMixin, Permission
from pydantic import BaseModel, Field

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
    """Active per-run stores bound into ``contextvars`` for tool execution."""

    problem_id: str
    fact_graph: FactGraph
    global_memory: GlobalMemory
    seele: SeeleClient


_RUNTIME_CTX: contextvars.ContextVar[DanusRuntimeContext | None] = (
    contextvars.ContextVar("danus_runtime_ctx", default=None)
)
_CURRENT_AUTHOR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "danus_current_author", default="unknown"
)


@contextmanager
def bind_runtime_context(
    ctx: DanusRuntimeContext, *, author: str | None = None
) -> Iterator[None]:
    """Bind a ``DanusRuntimeContext`` (and optional author) for the current async task."""
    tok_ctx = _RUNTIME_CTX.set(ctx)
    tok_author = _CURRENT_AUTHOR.set(author) if author is not None else None
    try:
        yield
    finally:
        if tok_author is not None:
            _CURRENT_AUTHOR.reset(tok_author)
        _RUNTIME_CTX.reset(tok_ctx)


@contextmanager
def bind_author(author: str) -> Iterator[None]:
    """Bind the active agent identity for tool attribution in the current async task."""
    tok = _CURRENT_AUTHOR.set(author)
    try:
        yield
    finally:
        _CURRENT_AUTHOR.reset(tok)


def _require_ctx() -> DanusRuntimeContext:
    ctx = _RUNTIME_CTX.get()
    if ctx is None:
        raise RuntimeError("DanusRuntimeContext is not bound in this task")
    return ctx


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


# ---------------------------------------------------------------------------
# Tool Handlers
# ---------------------------------------------------------------------------


async def _handle_gm_add(args: GmAddInput) -> dict[str, Any]:
    ctx = _require_ctx()
    entry = await ctx.global_memory.add(
        author=_CURRENT_AUTHOR.get(),
        kind=args.kind,
        title=args.title,
        body=args.body,
        status=args.status,
        tags=args.tags,
        refs=args.refs,
    )
    return entry.to_dict()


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
        author=_CURRENT_AUTHOR.get(),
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
    await ctx.global_memory.add(
        author=_CURRENT_AUTHOR.get(),
        kind="direction",
        title=f"fact_revoke cascade ({args.fact_id})",
        body=f"Revoked {len(revoked)} fact(s) ({', '.join(revoked)}): {args.reason}",
        status="open",
        refs=revoked,
    )
    return {"revoked": revoked, "count": len(revoked)}


async def _handle_seele_search(args: SeeleSearchInput) -> list[dict[str, Any]]:
    ctx = _require_ctx()
    hits = await ctx.seele.search(args.query, limit=args.limit)
    return [h.to_dict() for h in hits]


# ---------------------------------------------------------------------------
# Role-Gated FakeTool Definitions
# ---------------------------------------------------------------------------

GM_ADD_TOOL = FakeTool(
    name="gm_add",
    about="Append an entry to project-shared GlobalMemory.",
    call=_handle_gm_add,
    takes=GmAddInput,
)
GM_SEARCH_TOOL = FakeTool(
    name="gm_search",
    about="Search project-shared GlobalMemory using BM25.",
    call=_handle_gm_search,
    takes=GmSearchInput,
)
FACT_SUBMIT_TOOL = FakeTool(
    name="fact_submit",
    about="Submit a candidate Lean 4 fact through Seele kernel verification into FactGraph.",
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

# Strict Danus role separation tables
WORKER_TOOLS: tuple[FakeTool, ...] = (
    GM_ADD_TOOL,
    GM_SEARCH_TOOL,
    FACT_SUBMIT_TOOL,
    FACT_SEARCH_TOOL,
    SEELE_SEARCH_TOOL,
)

MAIN_TOOLS: tuple[FakeTool, ...] = (
    GM_ADD_TOOL,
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
# Typed Agent Roles
# ---------------------------------------------------------------------------


class WorkerAgent(Agent, FakeToolAgentMixin):
    """Formal-Danus proving worker: can ``fact_submit``, cannot ``fact_revoke``."""

    _permission = Permission(preset="workspace-write")
    _skills = (WORKER_SKILL,)
    _tools = WORKER_TOOLS


class MainAgent(Agent, FakeToolAgentMixin):
    """Formal-Danus orchestrator: can ``fact_revoke`` and steer, cannot ``fact_submit``."""

    _permission = Permission(preset="read-only")
    _skills = (MAIN_SKILL,)
    _tools = MAIN_TOOLS


class OracleAgent(Agent):
    """Optional read-only mathematical advisor consulted by MainAgent."""

    _permission = Permission(preset="read-only")


class AuthorAgent(Agent):
    """Isolated LaTeX manuscript author fed verified FactGraph closure."""

    _permission = Permission(preset="workspace-write")
    _skills = (AUTHOR_SKILL,)


class SummarizerAgent(Agent):
    """Isolated human-summary writer fed only scrubbed verified mathematics."""

    _permission = Permission(preset="read-only")
    _skills = (SUMMARY_SKILL,)
