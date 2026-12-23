"""Zero-config 4-tier Seele runtime lifecycle manager and typed CLI client.

Interacts with Seele exclusively through its standard CLI protocol:
  - ``seele manager start``
  - ``seele worker start --join <endpoint>``
  - ``seele build [--force] --json <path>``
  - ``seele search [-k N] --json [--] <query>``
  - Environment variables ``SEELE_ENDPOINT`` and ``SEELE_ACCOUNT``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from hmz.flows import (
    ComputeEnvMixin,
    Env,
    EnvPool,
    FilesEnvMixin,
    ImageEnvMixin,
    LocalEnv,
    ScratchDirEnvMixin,
    ShellEnvMixin,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, ScratchDirEnvMixin):
    """Local project workspace supporting shell commands, file I/O, and scratch dirs."""


class SeeleNode(Env, ShellEnvMixin, FilesEnvMixin, ImageEnvMixin, ComputeEnvMixin):
    """Remote or containerized compute node capable of running Seele daemons."""


class SeeleNodePool(EnvPool[SeeleNode]):
    """Pool of Seele compute nodes for multi-node cluster orchestration."""


SeeleTier = Literal["existing", "pool", "node", "local"]
SeeleModuleState = Literal["built", "cached", "failed", "infra"]

STANDARD_LEAN_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)

_SORRY_RE = re.compile(
    r"(?:declaration uses ['\"]?sorry['\"]?|\bsorryAx\b|\buses sorry\b|\badmit\b)",
    re.IGNORECASE,
)
_AXIOM_LIST_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]", re.IGNORECASE)


@dataclass(frozen=True)
class SeeleMessage:
    """One diagnostic message reported by ``seele build --json``."""

    severity: str
    text: str
    file: str = ""
    line: int | None = None
    column: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleMessage:
        pos = data.get("pos") or {}
        return cls(
            severity=str(data.get("severity", "info")),
            text=str(data.get("text", "")),
            file=str(data.get("file", "")),
            line=pos.get("line") if isinstance(pos, dict) else None,
            column=pos.get("column") if isinstance(pos, dict) else None,
        )


@dataclass(frozen=True)
class SeeleModuleResult:
    """Build outcome for a single Lean 4 module."""

    name: str
    state: SeeleModuleState
    messages: tuple[SeeleMessage, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleModuleResult:
        raw_state = str(data.get("state", "failed"))
        state: SeeleModuleState = (
            raw_state  # type: ignore[assignment]
            if raw_state in ("built", "cached", "failed", "infra")
            else "failed"
        )
        raw_msgs = data.get("messages") or []
        msgs = tuple(SeeleMessage.from_dict(m) for m in raw_msgs if isinstance(m, dict))
        return cls(name=str(data.get("name", "")), state=state, messages=msgs)


@dataclass(frozen=True)
class SeeleBuildResult:
    """Structured result from ``seele build [--force] --json <path>``."""

    status: Literal["ok", "failed"]
    modules: tuple[SeeleModuleResult, ...] = ()
    files: tuple[dict[str, str], ...] = ()
    error: str | None = None
    attempts: int = 1

    @property
    def has_infra_failure(self) -> bool:
        """True if any module failed due to transient infrastructure error."""
        return any(m.state == "infra" for m in self.modules)

    @property
    def diagnostic_texts(self) -> list[str]:
        texts = [m.text for mod in self.modules for m in mod.messages if m.text]
        if self.error:
            texts.append(self.error)
        return texts

    @property
    def nonstandard_axioms(self) -> list[str]:
        """Any non-standard Lean axioms reported in diagnostics."""
        bad: list[str] = []
        for text in self.diagnostic_texts:
            for match in _AXIOM_LIST_RE.finditer(text):
                for raw in match.group(1).split(","):
                    axiom = raw.strip().strip("'\"")
                    if axiom and axiom not in STANDARD_LEAN_AXIOMS and axiom not in bad:
                        bad.append(axiom)
        return bad

    @property
    def uses_sorry(self) -> bool:
        """True if diagnostics report ``sorry`` / ``sorryAx`` / ``admit``."""
        return any(_SORRY_RE.search(t) for t in self.diagnostic_texts)

    @property
    def is_kernel_sound(self) -> bool:
        """True iff build succeeded with zero ``sorry``, no infra fault, and standard axioms only."""
        return (
            self.status == "ok"
            and not self.has_infra_failure
            and not self.uses_sorry
            and not self.nonstandard_axioms
        )

    def rejection_reason(self) -> str:
        """Concise human-readable reason why this build was not kernel-sound."""
        if self.is_kernel_sound:
            return ""
        if self.uses_sorry:
            return "kernel_reject: declaration uses sorry/admit"
        bad_axioms = self.nonstandard_axioms
        if bad_axioms:
            return f"kernel_reject: non-standard axioms {bad_axioms}"
        if self.has_infra_failure:
            return "infra_failure: seele build reported infra state"
        errors = [
            f"{m.file}:{m.line}: {m.text}" if m.file and m.line else m.text
            for mod in self.modules
            for m in mod.messages
            if m.severity.lower() == "error"
        ]
        if errors:
            return "; ".join(errors[:5])
        if self.error:
            return self.error
        return "seele build failed"

    @classmethod
    def from_json(
        cls, raw: str, *, exit_code: int = 0, stderr: str = "", attempts: int = 1
    ) -> SeeleBuildResult:
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            return cls(
                status="failed",
                error=f"invalid JSON from seele build: {exc}; stderr={stderr.strip()}",
                attempts=attempts,
            )
        if not isinstance(payload, dict):
            return cls(
                status="failed",
                error="unexpected non-object JSON from seele build",
                attempts=attempts,
            )
        raw_status = str(payload.get("status", "failed"))
        status: Literal["ok", "failed"] = (
            "ok" if raw_status == "ok" and exit_code == 0 else "failed"
        )
        modules = tuple(
            SeeleModuleResult.from_dict(m)
            for m in (payload.get("modules") or [])
            if isinstance(m, dict)
        )
        files = tuple(
            {str(k): str(v) for k, v in f.items()}
            for f in (payload.get("files") or [])
            if isinstance(f, dict)
        )
        error = payload.get("error")
        if error is None and status == "failed" and stderr.strip() and not modules:
            error = stderr.strip()
        return cls(
            status=status,
            modules=modules,
            files=files,
            error=str(error) if error is not None else None,
            attempts=attempts,
        )


@dataclass(frozen=True)
class SeeleSearchHit:
    """One theorem/declaration search result from ``seele search --json``."""

    name: str
    module: str = ""
    source: str = "mathlib"
    signature: str = ""
    doc: str = ""
    score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleSearchHit:
        known = {"name", "module", "source", "signature", "type", "doc", "score"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            name=str(data.get("name", "")),
            module=str(data.get("module", "")),
            source=str(data.get("source", "mathlib")),
            signature=str(data.get("signature", data.get("type", ""))),
            doc=str(data.get("doc", "")),
            score=float(data.get("score", 0.0) or 0.0),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "module": self.module,
            "source": self.source,
            "signature": self.signature,
            "score": self.score,
        }
        if self.doc:
            out["doc"] = self.doc
        if self.extra:
            out.update(self.extra)
        return out


class SeeleClient:
    """Typed async client wrapping ``seele build`` and ``seele search``."""

    def __init__(
        self,
        exec_env: ShellEnvMixin,
        *,
        endpoint: str,
        account: str,
        tier: SeeleTier,
        max_infra_retries: int = 2,
        retry_delay_seconds: float = 0.05,
    ) -> None:
        self.exec_env = exec_env
        self.endpoint = endpoint
        self.account = account
        self.tier = tier
        self.max_infra_retries = max(0, max_infra_retries)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)

    def _env_prefix(self) -> list[str]:
        return [
            "env",
            f"SEELE_ENDPOINT={self.endpoint}",
            f"SEELE_ACCOUNT={self.account}",
        ]

    async def build(self, path: str, *, force: bool = False) -> SeeleBuildResult:
        """Run ``seele build [--force] --json <path>`` with automatic ``infra`` retry."""
        attempts = 0
        last_result = SeeleBuildResult(status="failed", error="not executed")
        while attempts <= self.max_infra_retries:
            attempts += 1
            use_force = force or attempts > 1
            argv = [*self._env_prefix(), "seele", "build"]
            if use_force:
                argv.append("--force")
            argv.extend(["--json", path])
            res = await self.exec_env.exec(argv)
            last_result = SeeleBuildResult.from_json(
                res.stdout,
                exit_code=res.returncode,
                stderr=res.stderr,
                attempts=attempts,
            )
            if not last_result.has_infra_failure:
                return last_result
            if attempts <= self.max_infra_retries and self.retry_delay_seconds > 0:
                await asyncio.sleep(self.retry_delay_seconds)
        return last_result

    async def search(self, query: str, *, limit: int = 10) -> list[SeeleSearchHit]:
        """Run ``seele search -k <limit> --json -- <query>`` across mathlib and account library."""
        argv = [
            *self._env_prefix(),
            "seele",
            "search",
            "-k",
            str(max(1, limit)),
            "--json",
            "--",
            query,
        ]
        res = await self.exec_env.exec(argv)
        if res.returncode != 0 or not res.stdout.strip():
            return []
        try:
            payload = json.loads(res.stdout)
        except json.JSONDecodeError:
            return []
        items: list[Any]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = list(payload.get("results") or payload.get("hits") or [])
        else:
            items = []
        return [SeeleSearchHit.from_dict(x) for x in items if isinstance(x, dict)]


async def _start_manager(env: ShellEnvMixin, *, endpoint: str | None = None) -> str:
    """Start ``seele manager start`` in the background and return its endpoint."""
    if endpoint:
        cmd = (
            f"SEELE_ENDPOINT='{endpoint}' seele manager start >/dev/null 2>&1 & "
            "echo $! > .seele_manager.pid"
        )
        await env.exec(["sh", "-c", cmd])
        return endpoint
    res = await env.exec(
        [
            "sh",
            "-c",
            "seele manager start --json >.seele_manager.out 2>&1 & "
            "echo $! > .seele_manager.pid; "
            "cat .seele_manager.out 2>/dev/null || true",
        ]
    )
    if res.stdout.strip():
        try:
            data = json.loads(res.stdout.splitlines()[0])
            if isinstance(data, dict) and data.get("endpoint"):
                return str(data["endpoint"])
        except json.JSONDecodeError:
            pass
    return "tcp://127.0.0.1:4096"


async def _start_worker(env: ShellEnvMixin, *, endpoint: str, index: int = 0) -> None:
    """Start ``seele worker start --join <endpoint>`` in the background."""
    pid_file = f".seele_worker_{index}.pid"
    cmd = (
        f"seele worker start --join '{endpoint}' >/dev/null 2>&1 & echo $! > {pid_file}"
    )
    await env.exec(["sh", "-c", cmd])


async def _stop_daemons(env: ShellEnvMixin) -> None:
    """Best-effort shutdown of background Seele manager/worker processes."""
    await env.exec(
        [
            "sh",
            "-c",
            "for f in .seele_worker_*.pid .seele_manager.pid; do "
            '[ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null || true; '
            'rm -f "$f"; '
            "done",
        ]
    )


@asynccontextmanager
async def open_seele(
    workspace: Workspace,
    *,
    seele: SeeleNode | None = None,
    seele_pool: SeeleNodePool | None = None,
    endpoint: str | None = None,
    account: str = "danus",
    workers: int = 1,
    max_infra_retries: int = 2,
    retry_delay_seconds: float = 0.05,
) -> AsyncIterator[SeeleClient]:
    """Bootstrap and tear down a Seele runtime across the 4 zero-config tiers.

    - Tier 1 (``existing``): Use explicit ``endpoint`` or ``SEELE_ENDPOINT``.
    - Tier 2 (``pool``): Acquire 1 manager + ``workers`` worker nodes from ``seele_pool``.
    - Tier 3 (``node``): Start manager + worker inside the single ``seele`` node.
    - Tier 4 (``local``): Start ephemeral manager (``unix://`` socket) + worker inside
      ``workspace.derive_scratch("seele")``.
    """
    resolved_endpoint = (endpoint or os.environ.get("SEELE_ENDPOINT") or "").strip()

    # Tier 1: Existing cluster
    if resolved_endpoint:
        yield SeeleClient(
            workspace,
            endpoint=resolved_endpoint,
            account=account,
            tier="existing",
            max_infra_retries=max_infra_retries,
            retry_delay_seconds=retry_delay_seconds,
        )
        return

    # Tier 2: Multi-node EnvPool cluster
    if seele_pool is not None:
        async with AsyncExitStack() as stack:
            manager_node = await stack.enter_async_context(seele_pool.acquire())
            cluster_endpoint = await _start_manager(manager_node)
            worker_nodes: list[SeeleNode] = []
            try:
                for idx in range(max(1, workers)):
                    node = await stack.enter_async_context(seele_pool.acquire())
                    worker_nodes.append(node)
                    await _start_worker(node, endpoint=cluster_endpoint, index=idx)
                yield SeeleClient(
                    workspace,
                    endpoint=cluster_endpoint,
                    account=account,
                    tier="pool",
                    max_infra_retries=max_infra_retries,
                    retry_delay_seconds=retry_delay_seconds,
                )
            finally:
                for node in worker_nodes:
                    await _stop_daemons(node)
                await _stop_daemons(manager_node)
        return

    # Tier 3: Single SeeleNode
    if seele is not None:
        node_endpoint = await _start_manager(seele)
        try:
            for idx in range(max(1, workers)):
                await _start_worker(seele, endpoint=node_endpoint, index=idx)
            yield SeeleClient(
                seele,
                endpoint=node_endpoint,
                account=account,
                tier="node",
                max_infra_retries=max_infra_retries,
                retry_delay_seconds=retry_delay_seconds,
            )
        finally:
            await _stop_daemons(seele)
        return

    # Tier 4: Zero-config LocalEnv ephemeral scratch
    async with workspace.derive_scratch("seele") as scratch:
        pwd_res = await scratch.exec(["pwd"])
        scratch_dir = pwd_res.stdout.strip() or ".seele_scratch"
        sock_endpoint = f"unix://{scratch_dir}/seele.sock"
        await _start_manager(scratch, endpoint=sock_endpoint)
        try:
            for idx in range(max(1, workers)):
                await _start_worker(scratch, endpoint=sock_endpoint, index=idx)
            yield SeeleClient(
                workspace,
                endpoint=sock_endpoint,
                account=account,
                tier="local",
                max_infra_retries=max_infra_retries,
                retry_delay_seconds=retry_delay_seconds,
            )
        finally:
            await _stop_daemons(scratch)
