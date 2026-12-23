"""Tests for the 4-tier zero-config Seele runtime lifecycle and CLI client."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from hmz.flows import ExecResult

from _seele.runtime import SeeleClient, open_seele

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class _FakeShellEnv:
    def __init__(self, *, workdir: str = "/tmp/scratch", handler: Any = None) -> None:
        self.workdir = workdir
        self.commands: list[list[str]] = []
        self._handler = handler

    async def exec(
        self,
        argv: list[str],
        *,
        timeout: float = 0,
        check: bool = False,
    ) -> ExecResult:
        self.commands.append(list(argv))
        if self._handler is not None:
            return self._handler(argv)
        if argv == ["pwd"]:
            return ExecResult(returncode=0, stdout=self.workdir + "\n", stderr="")
        return ExecResult(returncode=0, stdout="", stderr="")

    @asynccontextmanager
    async def derive_scratch(
        self, id: str, *, as_: Any = None
    ) -> AsyncIterator[_FakeShellEnv]:
        scratch = _FakeShellEnv(workdir=f"{self.workdir}/{id}")
        self.last_scratch = scratch
        yield scratch


class _FakePool:
    def __init__(self) -> None:
        self.acquired: list[_FakeShellEnv] = []
        self.released = 0

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_FakeShellEnv]:
        node = _FakeShellEnv(workdir=f"/node/{len(self.acquired)}")
        self.acquired.append(node)
        try:
            yield node
        finally:
            self.released += 1


async def test_tier1_existing_endpoint_skips_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SEELE_ENDPOINT", "tcp://10.0.0.5:4096")
    ws = _FakeShellEnv()
    async with open_seele(ws, account="acct1") as client:  # type: ignore[arg-type]
        assert client.tier == "existing"
        assert client.endpoint == "tcp://10.0.0.5:4096"
        assert client.account == "acct1"
    assert ws.commands == []


async def test_tier2_pool_acquires_manager_and_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEELE_ENDPOINT", raising=False)
    ws = _FakeShellEnv()
    pool = _FakePool()
    async with open_seele(
        ws,  # type: ignore[arg-type]
        seele_pool=pool,  # type: ignore[arg-type]
        account="proj_pool",
        workers=2,
    ) as client:
        assert client.tier == "pool"
        assert len(pool.acquired) == 3  # 1 manager + 2 workers
    assert pool.released == 3


async def test_tier3_single_node_bootstraps_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEELE_ENDPOINT", raising=False)
    ws = _FakeShellEnv()
    node = _FakeShellEnv()
    async with open_seele(
        ws,  # type: ignore[arg-type]
        seele=node,  # type: ignore[arg-type]
        account="proj_node",
    ) as client:
        assert client.tier == "node"
        assert client.exec_env is node
    assert any("seele manager start" in " ".join(c) for c in node.commands)
    assert any("seele worker start" in " ".join(c) for c in node.commands)


async def test_tier4_local_scratch_uses_unix_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEELE_ENDPOINT", raising=False)
    ws = _FakeShellEnv(workdir="/tmp/danus_ws")
    async with open_seele(ws, account="proj_local") as client:  # type: ignore[arg-type]
        assert client.tier == "local"
        assert client.endpoint == "unix:///tmp/danus_ws/seele/seele.sock"
    assert any("seele manager start" in " ".join(c) for c in ws.last_scratch.commands)
    assert any("seele worker start" in " ".join(c) for c in ws.last_scratch.commands)


async def test_seele_client_search_scopes_by_account() -> None:
    hits_payload = {
        "results": [
            {
                "name": "Nat.add_comm",
                "module": "Mathlib.Data.Nat.Basic",
                "source": "mathlib",
                "signature": "∀ n m : Nat, n + m = m + n",
                "score": 9.5,
            }
        ]
    }
    env = _FakeShellEnv(
        handler=lambda argv: ExecResult(
            returncode=0, stdout=json.dumps(hits_payload), stderr=""
        )
    )
    client = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="unix:///tmp/s.sock",
        account="my_project",
        tier="local",
    )
    hits = await client.search("add_comm", limit=5)
    assert len(hits) == 1
    assert hits[0].name == "Nat.add_comm"
    assert "SEELE_ACCOUNT=my_project" in env.commands[0]
    assert "SEELE_ENDPOINT=unix:///tmp/s.sock" in env.commands[0]
