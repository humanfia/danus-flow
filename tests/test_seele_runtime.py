"""Tests for the 4-tier zero-config Seele runtime lifecycle and CLI client."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from hmz.flows import ExecResult

from _seele.runtime import SeeleClient, open_seele, parse_service_spec

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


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
    monkeypatch.setenv("SEELE_ENDPOINT", "tcp://127.0.0.1:4096")
    ws = _FakeShellEnv()
    async with open_seele(ws, account="acct1") as client:  # type: ignore[arg-type]
        assert client.tier == "existing"
        assert client.endpoint == "tcp://127.0.0.1:4096"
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
    assert any("seele manager start --listen" in " ".join(c) for c in node.commands)
    assert any("seele worker start" in " ".join(c) for c in node.commands)


async def test_tier4_local_scratch_uses_unix_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEELE_ENDPOINT", raising=False)
    ws = _FakeShellEnv(workdir="/tmp/danus_ws")
    async with open_seele(ws, account="proj_local") as client:  # type: ignore[arg-type]
        assert client.tier == "local"
        assert client.endpoint == "unix:///tmp/danus_ws/seele/seele.sock"
    assert any(
        "seele manager start --listen" in " ".join(c) for c in ws.last_scratch.commands
    )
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


async def test_seele_client_search_unwraps_real_query_result_schema() -> None:
    real_payload = [
        {
            "query": "IsNoetherianRing",
            "verdict": "ok",
            "unknown_words": [],
            "unresolved": [],
            "hits": [
                {
                    "doc": 2674818,
                    "score": 4.25,
                    "name": "IsNoetherianRing",
                    "module": "Mathlib.RingTheory.Noetherian.Defs",
                    "statement": "class IsNoetherianRing (R : Type*) [Semiring R] : Prop",
                    "source": "mathlib",
                }
            ],
        }
    ]
    env = _FakeShellEnv(
        handler=lambda argv: ExecResult(
            returncode=0, stdout=json.dumps(real_payload), stderr=""
        )
    )
    client = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="unix:///tmp/s.sock",
        account="ds",
        tier="existing",
    )
    hits = await client.search("IsNoetherianRing", limit=3)
    assert len(hits) == 1
    assert hits[0].name == "IsNoetherianRing"
    assert hits[0].module == "Mathlib.RingTheory.Noetherian.Defs"
    assert "IsNoetherianRing" in hits[0].signature
    assert hits[0].doc == ""
    assert hits[0].extra.get("doc_id") == 2674818

    # Empty QueryResult wrapper yields zero hits rather than a bogus wrapper hit
    empty_payload = [{"query": "nope", "verdict": "empty", "hits": []}]
    env_empty = _FakeShellEnv(
        handler=lambda argv: ExecResult(
            returncode=0, stdout=json.dumps(empty_payload), stderr=""
        )
    )
    client_empty = SeeleClient(
        env_empty,  # type: ignore[arg-type]
        endpoint="unix:///tmp/s.sock",
        account="ds",
        tier="existing",
    )
    assert await client_empty.search("nope", limit=3) == []


async def test_open_seele_native_service_spec_bridge_and_leases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_service_spec("@service") == "default"
    assert parse_service_spec("@service:test-svc") == "test-svc"
    assert parse_service_spec("service:test-svc") == "test-svc"
    assert parse_service_spec("tcp://127.0.0.1:29500") is None

    secret_token = "a" * 64
    seen_requests: list[tuple[str, str]] = []

    async def _gateway_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            head = raw.decode("utf-8", "replace").splitlines()
            req_line = head[0]
            headers = {
                k.strip().lower(): v.strip()
                for ln in head[1:]
                if ":" in ln
                for k, v in [ln.split(":", 1)]
            }
            content_len = int(headers.get("content-length", "0") or 0)
            if content_len > 0:
                await reader.readexactly(content_len)
            auth = headers.get("authorization", "")
            path = req_line.split()[1]
            seen_requests.append((path, auth))
            if auth != f"Bearer {secret_token}":
                body = b'{"error":"unauthorized"}'
                resp = (
                    b"HTTP/1.1 401 Unauthorized\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
            else:
                body = b'{"ok":true,"lease_id":"l1","ttl_seconds":60}'
                resp = (
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
            writer.write(resp)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    gateway = await asyncio.start_server(_gateway_handler, host="127.0.0.1", port=0)
    gw_port = gateway.sockets[0].getsockname()[1]
    try:
        svc_dir = tmp_path / "test-svc"
        svc_dir.mkdir(parents=True)
        (svc_dir / "service.json").write_text(
            json.dumps({"endpoint_url": f"http://127.0.0.1:{gw_port}"}),
            encoding="utf-8",
        )
        (svc_dir / "token").write_text(secret_token + "\n", encoding="utf-8")

        monkeypatch.setenv("SEELE_SERVICE_STATE_DIR", str(tmp_path))
        monkeypatch.setitem(sys.modules, "hmzprover.seele_service.client", None)

        ws = _FakeShellEnv()
        async with open_seele(
            ws,  # type: ignore[arg-type]
            endpoint="@service:test-svc",
            account="ds",
        ) as client:
            assert client.tier == "existing"
            assert client.endpoint.startswith("tcp://127.0.0.1:")
            bridge_port = int(client.endpoint.rsplit(":", 1)[1])
            assert bridge_port != gw_port

            # Send unauthenticated request to local bridge and verify Bearer injection
            r_reader, r_writer = await asyncio.open_connection("127.0.0.1", bridge_port)
            r_writer.write(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
            await r_writer.drain()
            reply = await r_reader.read(4096)
            r_writer.close()
            await r_writer.wait_closed()
            assert b"200 OK" in reply

        paths = [p for p, _ in seen_requests]
        assert "/leases/acquire" in paths
        assert "/healthz" in paths
        assert "/leases/release" in paths
        assert all(auth == f"Bearer {secret_token}" for _, auth in seen_requests)
    finally:
        gateway.close()
        await gateway.wait_closed()


async def test_seele_search_exclude_same_problem_and_sources_preserves_mathlib() -> (
    None
):
    raw_payload = [
        {
            "query": "derived_direct_summand regular ring",
            "verdict": "ok",
            "hits": [
                {
                    "name": "Submission.derived_direct_summand",
                    "module": "DirectSummand.Submission",
                    "statement": "theorem derived_direct_summand : True",
                    "source": "library",
                    "dataset": "open_problems",
                    "score": 9.9,
                },
                {
                    "name": "direct_summand_leak",
                    "module": "External.Bench",
                    "statement": "theorem direct_summand_leak : True",
                    "source": "external-bench",
                    "dataset": "external-bench",
                    "score": 9.5,
                },
                {
                    "name": "IsRegularRing.direct_summand_helper",
                    "module": "Mathlib.RingTheory.Regular.IsRegularRing",
                    "statement": "lemma IsRegularRing.direct_summand_helper : True",
                    "source": "mathlib",
                    "dataset": "mathlib",
                    "score": 8.7,
                },
                {
                    "name": "Danus.F_1234.local_lem",
                    "module": "Danus.F_1234",
                    "statement": "lemma local_lem : True",
                    "source": "build",
                    "dataset": "build",
                    "metadata": {"account": "danus_ds"},
                    "score": 8.4,
                },
            ],
        }
    ]
    env = _FakeShellEnv(
        handler=lambda _argv: ExecResult(
            returncode=0, stdout=json.dumps(raw_payload), stderr=""
        )
    )
    client = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:29500",
        account="danus_ds",
        tier="existing",
        exclude_sources=("external-bench",),
        exclude_same_problem="direct_summand",
    )
    hits = await client.search("derived_direct_summand regular ring", limit=2)
    assert "-k" in env.commands[0]
    k_idx = env.commands[0].index("-k")
    assert int(env.commands[0][k_idx + 1]) == 22
    assert [h.name for h in hits] == [
        "IsRegularRing.direct_summand_helper",
        "Danus.F_1234.local_lem",
    ]
    assert "direct_summand" in client.anti_copy_prompt_notice()


async def test_open_seele_service_spec_falls_back_to_standalone_bridge_when_sandbox_blocks_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    secret_token = "b" * 64
    seen_paths: list[str] = []

    async def _gw(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            head = raw.decode("utf-8", "replace").splitlines()
            headers = {
                k.strip().lower(): v.strip()
                for ln in head[1:]
                if ":" in ln
                for k, v in [ln.split(":", 1)]
            }
            content_len = int(headers.get("content-length", "0") or 0)
            if content_len > 0:
                await reader.readexactly(content_len)
            seen_paths.append(head[0].split()[1])
            body = b'{"ok":true,"lease_id":"sandbox-lease","ttl_seconds":60}'
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    gateway = await asyncio.start_server(_gw, host="127.0.0.1", port=0)
    gw_port = gateway.sockets[0].getsockname()[1]
    try:
        svc_dir = tmp_path / "sandboxed-svc"
        svc_dir.mkdir(parents=True)
        (svc_dir / "service.json").write_text(
            json.dumps({"endpoint_url": f"http://127.0.0.1:{gw_port}"}),
            encoding="utf-8",
        )
        (svc_dir / "token").write_text(secret_token + "\n", encoding="utf-8")

        class _BrokenSandboxedSession:
            def __init__(self, _name: str) -> None:
                pass

            async def __aenter__(self) -> Any:
                raise PermissionError("Landlock blocked '/' directory open")

            async def __aexit__(self, *_exc: object) -> None:
                pass

        fake_pkg = types.ModuleType("hmzprover")
        fake_sub = types.ModuleType("hmzprover.seele_service")
        fake_cli = types.ModuleType("hmzprover.seele_service.client")
        fake_cli.SeeleServiceSession = _BrokenSandboxedSession  # type: ignore[attr-defined]

        monkeypatch.setenv("SEELE_SERVICE_STATE_DIR", str(tmp_path))
        monkeypatch.setitem(sys.modules, "hmzprover", fake_pkg)
        monkeypatch.setitem(sys.modules, "hmzprover.seele_service", fake_sub)
        monkeypatch.setitem(sys.modules, "hmzprover.seele_service.client", fake_cli)

        ws = _FakeShellEnv()
        async with open_seele(
            ws,  # type: ignore[arg-type]
            endpoint="@service:sandboxed-svc",
            account="sandbox_proj",
        ) as client:
            assert client.tier == "existing"
            assert client.endpoint.startswith("tcp://127.0.0.1:")

        assert "/leases/acquire" in seen_paths
        assert "/leases/release" in seen_paths
    finally:
        gateway.close()
        await gateway.wait_closed()


def test_stock_compat_resolution_auto_service_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from _seele.runtime import normalize_stock_compat

    monkeypatch.delenv("SEELE_STOCK_COMPAT", raising=False)
    env = _FakeShellEnv()

    offline_auto = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:29500",
        account="proj",
        tier="existing",
        stock_compat="auto",
    )
    assert offline_auto.effective_stock_compat == "off"

    svc_auto = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="@service:seele-service-default",
        account="proj",
        tier="existing",
        stock_compat="auto",
    )
    assert svc_auto.effective_stock_compat == "scheme_c_v3"

    bridged_svc = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:39123",
        account="proj",
        tier="existing",
        stock_compat="auto",
        service_backed=True,
    )
    assert bridged_svc.effective_stock_compat == "scheme_c_v3"

    monkeypatch.setenv("SEELE_STOCK_COMPAT", "scheme_c_v3")
    assert offline_auto.effective_stock_compat == "scheme_c_v3"

    explicit_off = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="@service:seele-service-default",
        account="proj",
        tier="existing",
        stock_compat="off",
    )
    assert explicit_off.effective_stock_compat == "off"

    monkeypatch.setenv("SEELE_STOCK_COMPAT", "off")
    assert svc_auto.effective_stock_compat == "off"

    explicit_on = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:29500",
        account="proj",
        tier="existing",
        stock_compat="scheme_c_v3",
    )
    assert explicit_on.effective_stock_compat == "scheme_c_v3"

    with pytest.raises(ValueError, match="unsupported stock_compat mode"):
        normalize_stock_compat("invalid_mode")


async def test_seele_build_scheme_c_v3_rejects_paperlean_false_positives_and_parses_adapted_pass() -> (
    None
):
    import base64
    import hashlib

    seen_opts: list[dict[str, Any]] = []
    call_idx = 0

    adapted_text = (
        "import Mathlib\n\n"
        "set_option synthInstance.maxHeartbeats 80000 in\n"
        "theorem stock_ok : True := trivial\n"
    )
    adapted_bytes = adapted_text.encode("utf-8")
    adapted_sha = hashlib.sha256(adapted_bytes).hexdigest()
    adapted_b64 = base64.b64encode(adapted_bytes).decode("ascii")

    responses: list[dict[str, Any]] = [
        # 1. PaperLean ok=True, Stock Lean fails with `failed to synthesize`
        {
            "status": "ok",
            "modules": [
                {
                    "name": "Submission.F_a168d58ee7c854f2",
                    "state": "built",
                    "messages": [],
                }
            ],
            "scheme_c_results": {
                "Submission.F_a168d58ee7c854f2": {
                    "status": "failed",
                    "stock_verified": False,
                    "source_modified": False,
                    "diagnostics": [
                        {
                            "file": "Submission/F_a168d58ee7c854f2.lean",
                            "pos": {"line": 38, "column": 8},
                            "severity": "error",
                            "text": "failed to synthesize\n  Module R M",
                        }
                    ],
                }
            },
        },
        # 2. PaperLean ok=True, Stock Lean times out at `whnf` maxHeartbeats
        {
            "status": "ok",
            "modules": [
                {
                    "name": "Submission.F_a60d65126c1b85e7",
                    "state": "built",
                    "messages": [],
                }
            ],
            "scheme_c_results": {
                "Submission.F_a60d65126c1b85e7": {
                    "status": "timeout",
                    "stock_verified": False,
                    "diagnostics": [
                        "Submission/F_a60d65126c1b85e7.lean:112:4: error: "
                        "(deterministic) timeout at `whnf`, maximum number of "
                        "heartbeats (200000) has been reached"
                    ],
                }
            },
        },
        # 3. `adapted_pass` with valid adapted_bytes_b64 + post_sha256
        {
            "status": "ok",
            "modules": [{"name": "Danus.F_abc12345", "state": "built", "messages": []}],
            "scheme_c_results": {
                "Danus.F_abc12345": {
                    "status": "adapted_pass",
                    "stock_verified": True,
                    "source_modified": True,
                    "post_sha256": adapted_sha,
                    "adapted_bytes_b64": adapted_b64,
                }
            },
        },
        # 4. `adapted_pass` with mismatched post_sha256 -> rejected
        {
            "status": "ok",
            "modules": [{"name": "Danus.F_badsha00", "state": "built", "messages": []}],
            "scheme_c_results": {
                "Danus.F_badsha00": {
                    "status": "adapted_pass",
                    "stock_verified": True,
                    "source_modified": True,
                    "post_sha256": "0" * 64,
                    "adapted_bytes_b64": adapted_b64,
                }
            },
        },
        # 5. Nanoda divergence failure -> rejected
        {
            "status": "ok",
            "modules": [{"name": "Solution", "state": "built", "messages": []}],
            "scheme_c_results": {
                "Solution": {
                    "status": "native_pass",
                    "stock_verified": True,
                    "nanoda_check": {"verdict": "fail"},
                    "nanoda_only_divergences": ["Solution.main_thm"],
                }
            },
        },
    ]

    def _handler(argv: list[str]) -> ExecResult:
        nonlocal call_idx
        assert "seele-stock-build" in argv
        seen_opts.append(json.loads(argv[-2]))
        payload = responses[call_idx]
        call_idx += 1
        return ExecResult(returncode=0, stdout=json.dumps(payload), stderr="")

    env = _FakeShellEnv(handler=_handler)
    client = SeeleClient(
        env,  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:29500",
        account="danus_wj",
        tier="existing",
        stock_compat="scheme_c_v3",
        max_infra_retries=0,
    )

    r1 = await client.build(
        ".danus/stage_1",
        stock_compat_modules=("Submission.F_a168d58ee7c854f2",),
    )
    assert seen_opts[0]["stock_compat_mode"] == "scheme_c_v3"
    assert seen_opts[0]["stock_compat_modules"] == ["Submission.F_a168d58ee7c854f2"]
    assert r1.is_kernel_sound is False
    assert r1.status == "failed"
    assert (
        "Submission/F_a168d58ee7c854f2.lean:38:8: failed to synthesize"
        in r1.rejection_reason()
    )

    r2 = await client.build(
        ".danus/stage_2",
        stock_compat_modules=("Submission.F_a60d65126c1b85e7",),
    )
    assert r2.is_kernel_sound is False
    assert "whnf" in r2.rejection_reason()
    assert "maximum number of heartbeats (200000)" in r2.rejection_reason()

    r3 = await client.build(
        ".danus/stage_3",
        stock_compat_modules=("Danus.F_abc12345",),
    )
    assert r3.is_kernel_sound is True
    assert (
        r3.adapted_source_for("Danus.F_abc12345", "Danus/F_abc12345.lean")
        == adapted_text
    )

    r4 = await client.build(".danus/stage_4")
    assert r4.is_kernel_sound is False
    assert "SHA-256 mismatch" in r4.rejection_reason()

    r5 = await client.build(".danus/stage_5", check_nanoda=True)
    assert seen_opts[4]["check_nanoda"] is True
    assert seen_opts[4]["nanoda_mode"] == "auto_repair"
    assert r5.is_kernel_sound is False
    assert "nanoda_only_divergences" in r5.rejection_reason()


def test_stock_compat_embedded_python_rpc_script_end_to_end(tmp_path: Path) -> None:
    import os
    import subprocess

    from _seele.runtime import _STOCK_COMPAT_PY_SCRIPT, _STOCK_UNSUPPORTED_RC

    fake_pkg = tmp_path / "fake_site"
    (fake_pkg / "seele" / "build").mkdir(parents=True)
    (fake_pkg / "seele" / "rpc").mkdir(parents=True)
    (fake_pkg / "seele" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "seele" / "build" / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg / "seele" / "rpc" / "__init__.py").write_text("", encoding="utf-8")

    (fake_pkg / "seele" / "rpc" / "client.py").write_text(
        "class RpcError(Exception):\n"
        "    def __init__(self, code, message):\n"
        "        super().__init__(message)\n"
        "        self.code = code\n",
        encoding="utf-8",
    )
    calls_log = tmp_path / "rpc_calls.jsonl"
    (fake_pkg / "seele" / "build" / "cli.py").write_text(
        "import json, os\n"
        "from contextlib import contextmanager\n"
        "from seele.rpc.client import RpcError\n\n"
        "def _blob(path):\n"
        "    return ('tar', b'archive-bytes')\n\n"
        "class _Client:\n"
        "    def call(self, method, params, on_notify=None):\n"
        f"        with open({str(calls_log)!r}, 'a', encoding='utf-8') as fh:\n"
        "            fh.write(json.dumps(params) + '\\n')\n"
        "        mode = os.environ.get('FAKE_RPC_MODE', 'ok')\n"
        "        if mode == 'reject_nanoda' and 'check_nanoda' in params:\n"
        "            raise RpcError(-32602, 'unknown field check_nanoda')\n"
        "        if mode == 'unsupported':\n"
        "            raise RpcError(-32602, 'unknown field stock_compat_mode')\n"
        "        if on_notify is not None:\n"
        "            on_notify('build.modules', {\n"
        "                'modules': [{'name': 'Submission', 'state': 'built', 'messages': []}],\n"
        "                'scheme_c_results': {'Submission': {'status': 'native_pass', 'stock_verified': True}},\n"
        "            })\n"
        "        return {'status': 'ok', 'chunked': True}\n\n"
        "@contextmanager\n"
        "def _connect():\n"
        "    yield _Client()\n\n"
        "def _route(c):\n"
        "    return c\n\n"
        "def _upload(c, data):\n"
        "    return 'deadbeef' * 8\n\n"
        "def reassemble(raw, parts):\n"
        "    mods = []\n"
        "    for p in parts:\n"
        "        mods.extend(p.get('modules', []))\n"
        "    return {'status': raw['status'], 'modules': mods}\n",
        encoding="utf-8",
    )

    target_dir = tmp_path / "stage"
    target_dir.mkdir()
    base_env = {
        **os.environ,
        "PYTHONPATH": str(fake_pkg),
        "SEELE_ACCOUNT": "danus_test",
        "FAKE_RPC_MODE": "reject_nanoda",
    }
    opts = json.dumps(
        {
            "force": True,
            "stock_compat_mode": "scheme_c_v3",
            "stock_compat_modules": ["Submission", "Solution"],
            "check_nanoda": True,
            "nanoda_mode": "auto_repair",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", _STOCK_COMPAT_PY_SCRIPT, opts, str(target_dir)],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert out["status"] == "ok"
    assert out["scheme_c_results"]["Submission"]["status"] == "native_pass"
    logged = [
        json.loads(ln)
        for ln in calls_log.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(logged) == 2
    assert logged[0]["check_nanoda"] is True
    assert "check_nanoda" not in logged[1]
    assert logged[1]["stock_compat_mode"] == "scheme_c_v3"
    assert logged[1]["stock_compat_modules"] == ["Submission", "Solution"]

    proc_unsup = subprocess.run(
        [sys.executable, "-c", _STOCK_COMPAT_PY_SCRIPT, opts, str(target_dir)],
        env={**base_env, "FAKE_RPC_MODE": "unsupported"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unsup.returncode == _STOCK_UNSUPPORTED_RC
