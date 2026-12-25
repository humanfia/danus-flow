"""Formal-Danus: Lean 4 Fact-Graph mathematical reasoning swarm as Humanize flows.

Three public entries:

- ``danus_flow:research`` (default): MainAgent strategy loop + parallel WorkerAgent swarm
  with content-addressed Lean 4 FactGraph and Seele as sole kernel-sound write gate.
- ``danus_flow:write_paper``: Isolated Author sub-flow rendering the verified FactGraph
  closure into a LaTeX manuscript citing exact Lean theorem certificates.
- ``danus_flow:human_summary``: Isolated Summarizer sub-flow fed only scrubbed verified
  mathematics (zero ``fact_id`` or swarm vocabulary leakage).
"""

from __future__ import annotations

from typing import Any

import pydantic
from hmz.flows import (
    AgentCollection,
    EnvCollection,
    EnvPoolCollection,
    FlowContext,
    FlowParams,
    Outworlder,
    flow,
)
from pydantic import Field, field_validator

from _seele.runtime import (
    SeeleNode,
    SeeleNodePool,
    StockCompatMode,
    Workspace,
    normalize_stock_compat,
)
from _workflows.authoring import run_human_summary, run_write_paper
from _workflows.research import run_research
from _workflows.tools import (
    AuthorAgent,
    MainAgent,
    OracleAgent,
    SummarizerAgent,
    WorkerAgent,
    narrow_agent_deny_paths,
    permission_with_deny_paths,
)


def _parse_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    if isinstance(raw, list | tuple | set):
        return tuple(str(part).strip() for part in raw if str(part).strip())
    raise ValueError(f"expected comma-separated string or sequence, got {raw!r}")


# ---------------------------------------------------------------------------
# Entry 1: Research Swarm (`danus_flow:research`)
# ---------------------------------------------------------------------------


class ResearchAgents(AgentCollection):
    """Strict role-separated agents for Formal-Danus research."""

    main: MainAgent
    worker: WorkerAgent
    oracle: OracleAgent | None = None
    human: Outworlder | None = None


class ResearchEnvs(EnvCollection):
    """Workspace plus optional single SeeleNode environment (Tier 3)."""

    workspace: Workspace
    seele: SeeleNode | None = None


class ResearchPools(EnvPoolCollection):
    """Optional multi-node Seele compute pool (Tier 2)."""

    seele_pool: SeeleNodePool | None = None


class ResearchParams(FlowParams):
    """Configuration for ``danus_flow:research``."""

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)

    project_id: str | None = Field(
        default=None,
        description="Project identifier used as SEELE_ACCOUNT and problem_id (auto-hashed if unset).",
    )
    max_rounds: int = Field(
        default=4,
        ge=1,
        le=100,
        description="Maximum MainAgent + Worker Swarm rounds before stopping.",
    )
    worker_count: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Number of parallel worker tasks launched per round.",
    )
    max_concurrency: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Semaphore cap on simultaneous in-flight worker tasks.",
    )
    xhigh_workers: int | None = Field(
        default=None,
        ge=0,
        le=64,
        description="Number of workers assigned effort='xhigh' (defaults to worker_count // 2).",
    )
    seele_endpoint: str | None = Field(
        default=None,
        description="Existing Seele cluster endpoint (Tier 1); falls back to SEELE_ENDPOINT env var.",
    )
    seele_workers: int = Field(
        default=1,
        ge=1,
        le=64,
        description="Number of Seele workers to start when bootstrapping Tiers 2-4.",
    )
    max_infra_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Automatic retries when ``seele build --json`` reports module state 'infra'.",
    )
    outworlder_interval: int = Field(
        default=1,
        ge=0,
        le=100,
        description="Rounds between optional Outworlder progress/steering check-ins (0 disables).",
    )
    exclude_sources: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional Seele search source/dataset/module patterns to filter out "
            "while keeping online WebSearch enabled."
        ),
    )
    exclude_same_problem: str = Field(
        default="",
        description=(
            "Optional benchmark problem slug/name filtered from seele_search "
            "to prevent same-problem Lean copying while keeping WebSearch enabled."
        ),
    )
    deny_paths: tuple[str, ...] = Field(
        default=(),
        description="Optional host/workspace paths hidden from agents while keeping network=True.",
    )
    stock_compat: StockCompatMode = Field(
        default="auto",
        description=(
            "Stock Lean compatibility verification mode ('auto', 'scheme_c_v3', or 'off'; "
            "overridden by SEELE_STOCK_COMPAT when 'auto')."
        ),
    )

    @field_validator("exclude_sources", "deny_paths", mode="before")
    @classmethod
    def _coerce_tuples(cls, value: Any) -> tuple[str, ...]:
        return _parse_str_tuple(value)

    @field_validator("stock_compat", mode="before")
    @classmethod
    def _coerce_stock_compat(cls, value: Any) -> StockCompatMode:
        return normalize_stock_compat(None if value is None else str(value))


@flow(
    agents=ResearchAgents,
    envs=ResearchEnvs,
    pools=ResearchPools,
    params=ResearchParams,
    name="research",
    resumable=True,
)
async def research(
    task: str,
    *,
    agents: ResearchAgents,
    envs: ResearchEnvs,
    pools: ResearchPools,
    params: ResearchParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Run the Formal-Danus Lean 4 Fact-Graph research swarm backed by Seele."""
    return await run_research(
        task,
        main=agents["main"],
        worker=agents["worker"],
        oracle=agents.get("oracle"),
        human=agents.get("human"),
        workspace=envs["workspace"],
        seele=envs.get("seele"),
        seele_pool=pools.get("seele_pool"),
        ctx=ctx,
        project_id=params.project_id,
        max_rounds=params.max_rounds,
        worker_count=params.worker_count,
        max_concurrency=params.max_concurrency,
        xhigh_workers=params.xhigh_workers,
        seele_endpoint=params.seele_endpoint,
        seele_workers=params.seele_workers,
        max_infra_retries=params.max_infra_retries,
        outworlder_interval=params.outworlder_interval,
        exclude_sources=params.exclude_sources,
        exclude_same_problem=params.exclude_same_problem,
        deny_paths=params.deny_paths,
        stock_compat=params.stock_compat,
    )


# ---------------------------------------------------------------------------
# Entry 2: Write Paper (`danus_flow:write_paper`)
# ---------------------------------------------------------------------------


class WritePaperAgents(AgentCollection):
    """Isolated Author role for LaTeX manuscript generation."""

    author: AuthorAgent


class AuthoringEnvs(EnvCollection):
    """Workspace containing the verified FactGraph."""

    workspace: Workspace


class WritePaperParams(FlowParams):
    """Configuration for ``danus_flow:write_paper``."""

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)

    title: str = Field(
        default="Formalized Mathematical Results",
        description="Manuscript title.",
    )
    output_path: str = Field(
        default="paper/main.tex",
        description="Workspace-relative output path for the generated LaTeX manuscript.",
    )
    deny_paths: tuple[str, ...] = Field(
        default=(),
        description="Optional host/workspace paths hidden from AuthorAgent while keeping network=True.",
    )
    stock_compat: StockCompatMode = Field(
        default="auto",
        description=(
            "Stock Lean compatibility mode ('auto', 'scheme_c_v3', or 'off'; "
            "overridden by SEELE_STOCK_COMPAT when 'auto')."
        ),
    )

    @field_validator("deny_paths", mode="before")
    @classmethod
    def _coerce_deny_paths(cls, value: Any) -> tuple[str, ...]:
        return _parse_str_tuple(value)

    @field_validator("stock_compat", mode="before")
    @classmethod
    def _coerce_stock_compat(cls, value: Any) -> StockCompatMode:
        return normalize_stock_compat(None if value is None else str(value))


@flow(
    agents=WritePaperAgents,
    envs=AuthoringEnvs,
    params=WritePaperParams,
    name="write_paper",
    resumable=True,
)
async def write_paper(
    task: str,
    *,
    agents: WritePaperAgents,
    envs: AuthoringEnvs,
    params: WritePaperParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Render the verified FactGraph closure into a LaTeX manuscript citing Lean certificates."""
    return await run_write_paper(
        task,
        author=narrow_agent_deny_paths(agents["author"], params.deny_paths),
        workspace=envs["workspace"],
        ctx=ctx,
        title=params.title,
        output_path=params.output_path,
        stock_compat=params.stock_compat,
    )


# ---------------------------------------------------------------------------
# Entry 3: Human Summary (`danus_flow:human_summary`)
# ---------------------------------------------------------------------------


class HumanSummaryAgents(AgentCollection):
    """Isolated Summarizer role fed only scrubbed verified mathematics."""

    summarizer: SummarizerAgent


class HumanSummaryParams(FlowParams):
    """Configuration for ``danus_flow:human_summary``."""

    model_config = pydantic.ConfigDict(extra="forbid", allow_inf_nan=False)

    output_path: str = Field(
        default="reports/human_summary.md",
        description="Workspace-relative output path for the scrubbed mathematical summary.",
    )
    deny_paths: tuple[str, ...] = Field(
        default=(),
        description="Optional host/workspace paths hidden from SummarizerAgent while keeping network=True.",
    )
    stock_compat: StockCompatMode = Field(
        default="auto",
        description=(
            "Stock Lean compatibility mode ('auto', 'scheme_c_v3', or 'off'; "
            "overridden by SEELE_STOCK_COMPAT when 'auto')."
        ),
    )

    @field_validator("deny_paths", mode="before")
    @classmethod
    def _coerce_deny_paths(cls, value: Any) -> tuple[str, ...]:
        return _parse_str_tuple(value)

    @field_validator("stock_compat", mode="before")
    @classmethod
    def _coerce_stock_compat(cls, value: Any) -> StockCompatMode:
        return normalize_stock_compat(None if value is None else str(value))


@flow(
    agents=HumanSummaryAgents,
    envs=AuthoringEnvs,
    params=HumanSummaryParams,
    name="human_summary",
    resumable=True,
)
async def human_summary(
    task: str,
    *,
    agents: HumanSummaryAgents,
    envs: AuthoringEnvs,
    params: HumanSummaryParams,
    ctx: FlowContext,
) -> dict[str, Any]:
    """Produce a clean human-readable mathematical summary with zero swarm leakage."""
    return await run_human_summary(
        task,
        summarizer=narrow_agent_deny_paths(agents["summarizer"], params.deny_paths),
        workspace=envs["workspace"],
        ctx=ctx,
        output_path=params.output_path,
        stock_compat=params.stock_compat,
    )


__all__ = [
    "AuthorAgent",
    "AuthoringEnvs",
    "HumanSummaryAgents",
    "HumanSummaryParams",
    "MainAgent",
    "OracleAgent",
    "ResearchAgents",
    "ResearchEnvs",
    "ResearchParams",
    "ResearchPools",
    "SeeleNode",
    "SeeleNodePool",
    "StockCompatMode",
    "SummarizerAgent",
    "WorkerAgent",
    "Workspace",
    "WritePaperAgents",
    "WritePaperParams",
    "human_summary",
    "narrow_agent_deny_paths",
    "permission_with_deny_paths",
    "research",
    "write_paper",
]
