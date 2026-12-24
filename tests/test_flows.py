"""End-to-end deterministic ``hmz.sdk.faking.run_fake`` tests for danus-flow."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from hmz.flows import ExecResult, FakeToolAgentMixin, SessionError
from hmz.sdk.faking import FakeAgentDriver, FakeEnvDriver, FakeOutworlder, run_fake

import __init__ as danus_flow
from _core.factgraph import FactGraph
from _core.fs import EnvFS
from _core.memory import GlobalMemory
from _workflows.authoring import assert_no_swarm_leakage
from _workflows.tools import main_tool_names, worker_tool_names

if TYPE_CHECKING:
    from pathlib import Path


def _mock_seele_env(*, seed_files: dict[str, str] | None = None) -> FakeEnvDriver:
    """FakeEnvDriver that handles ``seele build --json`` and ``seele search --json``."""

    def handle_cmd(cmd: Any, _env: Any) -> ExecResult:
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if argv == ["pwd"]:
            return ExecResult(returncode=0, stdout="/work\n", stderr="")
        if "seele" in argv and "build" in argv:
            target = argv[-1]
            payload = {
                "status": "ok",
                "modules": [{"name": target, "state": "built", "messages": []}],
                "files": [{"file": target, "status": "built"}],
            }
            return ExecResult(returncode=0, stdout=json.dumps(payload), stderr="")
        if "seele" in argv and "search" in argv:
            payload = {
                "results": [
                    {
                        "name": "Nat.add_zero",
                        "module": "Mathlib.Data.Nat.Basic",
                        "source": "mathlib",
                        "signature": "∀ n : Nat, n + 0 = n",
                        "score": 8.2,
                    }
                ]
            }
            return ExecResult(returncode=0, stdout=json.dumps(payload), stderr="")
        return ExecResult(returncode=0, stdout="", stderr="")

    return FakeEnvDriver(files=seed_files or {}, run=handle_cmd)


async def test_role_gated_tool_separation_and_research_swarm() -> None:
    """Verify MainAgent cannot fact_submit, WorkerAgent cannot fact_revoke, and swarm solves."""
    assert "fact_submit" not in main_tool_names()
    assert "fact_revoke" in main_tool_names()
    assert "fact_submit" in worker_tool_names()
    assert "fact_revoke" not in worker_tool_names()

    observed_role_errors: list[str] = []
    submitted_ids: list[str] = []
    worker_calls = 0

    async def main_reply(prompt: str, *, session: Any, **_: Any) -> str:
        # Structurally verify MainAgent has NO fact_submit
        with pytest.raises(SessionError, match="offers no tool called 'fact_submit'"):
            await session.use(
                "fact_submit",
                {"statement": "True", "proof": "trivial"},
            )
        observed_role_errors.append("main_blocked_fact_submit")

        await session.use(
            "gm_add",
            {
                "kind": "elaboration",
                "title": "Initial state",
                "body": "Need base lemma and target theorem.",
            },
        )
        await session.use(
            "gm_add",
            {
                "kind": "master_guidance",
                "title": "Wave 1 guidance",
                "body": "Prove base lemma then target theorem.",
            },
        )
        return "Guidance published."

    async def worker_reply(prompt: str, *, session: Any, **_: Any) -> str:
        nonlocal worker_calls
        worker_calls += 1
        # Structurally verify WorkerAgent has NO fact_revoke
        with pytest.raises(SessionError, match="offers no tool called 'fact_revoke'"):
            await session.use(
                "fact_revoke",
                {"fact_id": "0000000000000000", "reason": "unauthorized"},
            )
        observed_role_errors.append("worker_blocked_fact_revoke")

        search_out = await session.use(
            "seele_search", {"query": "add_zero", "limit": 5}
        )
        assert "Nat.add_zero" in search_out

        if worker_calls == 1:
            raw = await session.use(
                "fact_submit",
                {
                    "theorem_name": "odd_base",
                    "statement": "1 = 1^2",
                    "proof": "rfl",
                    "intuition": "Base case for n = 1.",
                    "is_target": False,
                },
            )
            data = json.loads(raw)
            assert data["accepted"] is True
            submitted_ids.append(data["fact_id"])
            return f"Proved base lemma {data['fact_id']}."

        if worker_calls == 2:
            preds = list(submitted_ids[:1])
            raw = await session.use(
                "fact_submit",
                {
                    "theorem_name": "odd_sum_square",
                    "statement": "∀ n : Nat, (Finset.range n).sum (fun k => 2*k + 1) = n^2",
                    "proof": "intro n; induction n <;> simp [Finset.sum_range_succ]; ring",
                    "predecessors": preds,
                    "intuition": "Induction on n using the square recurrence.",
                    "is_target": True,
                },
            )
            data = json.loads(raw)
            assert data["accepted"] is True
            submitted_ids.append(data["fact_id"])
            return f"Proved target theorem {data['fact_id']}."

        return "Explored alternate route."

    ws_driver = _mock_seele_env()
    result = await run_fake(
        danus_flow.research,
        "Prove that the sum of the first n odd positive integers equals n^2.",
        agents={
            "main": FakeAgentDriver(
                reply=main_reply, capabilities=(FakeToolAgentMixin,)
            ),
            "worker": FakeAgentDriver(
                reply=worker_reply, capabilities=(FakeToolAgentMixin,)
            ),
            "oracle": FakeAgentDriver(reply="Try induction on n."),
            "human": FakeOutworlder(reply="Focus on clean induction."),
        },
        local=ws_driver,
        params={
            "project_id": "odd_sum",
            "max_rounds": 3,
            "worker_count": 2,
            "max_concurrency": 1,
            "seele_endpoint": "unix:///tmp/test-seele.sock",
        },
    )

    assert result["status"] == "solved"
    assert result["project_id"] == "odd_sum"
    assert result["seele_tier"] == "existing"
    assert result["rounds_completed"] == 1
    assert result["worker_efforts"] == ["high", "xhigh"]
    assert len(result["target_fact_ids"]) == 1
    assert "main_blocked_fact_submit" in observed_role_errors
    assert "worker_blocked_fact_revoke" in observed_role_errors

    # Verify GlobalMemory recorded human steering + verifications
    gm_entries = await GlobalMemory(EnvFS(ws_driver)).all_entries()  # type: ignore[arg-type]
    assert any(e.author == "outworlder" for e in gm_entries)
    assert any(e.kind == "verification" and e.status == "verified" for e in gm_entries)


async def test_main_agent_can_cascade_revoke_in_flow() -> None:
    """Verify MainAgent can invoke ``fact_revoke`` to remove a flawed fact and dependents."""
    revoked_result: dict[str, Any] = {}
    round_seen = 0

    async def main_reply(prompt: str, *, session: Any, **_: Any) -> str:
        nonlocal round_seen
        round_seen += 1
        if round_seen == 2:
            hits = json.loads(
                await session.use("fact_search", {"query": "flawed_base"})
            )
            if hits:
                fid = hits[0]["fact_id"]
                revoked_result.update(
                    json.loads(
                        await session.use(
                            "fact_revoke",
                            {"fact_id": fid, "reason": "mis-stated hypothesis"},
                        )
                    )
                )
        return "Checked facts."

    async def worker_reply(prompt: str, *, session: Any, **_: Any) -> str:
        if round_seen == 1:
            await session.use(
                "fact_submit",
                {
                    "theorem_name": "flawed_base",
                    "statement": "True",
                    "proof": "trivial",
                },
            )
        return "Done."

    ws_driver = _mock_seele_env()
    res = await run_fake(
        danus_flow.research,
        "Test revocation.",
        agents={
            "main": FakeAgentDriver(
                reply=main_reply, capabilities=(FakeToolAgentMixin,)
            ),
            "worker": FakeAgentDriver(
                reply=worker_reply, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=ws_driver,
        params={
            "project_id": "revoke_test",
            "max_rounds": 2,
            "worker_count": 1,
            "seele_endpoint": "unix:///tmp/test-seele.sock",
            "outworlder_interval": 0,
        },
    )
    assert res["active_fact_count"] == 0
    assert revoked_result.get("count") == 1


async def test_research_resumability_with_journal(tmp_path: Path) -> None:
    """Verify ``resumable=True`` persists completed state cleanly across journal resume."""
    journal = tmp_path / "journal.jsonl"
    ws_driver = _mock_seele_env()

    async def worker_solve(prompt: str, *, session: Any, **_: Any) -> str:
        await session.use(
            "fact_submit",
            {
                "theorem_name": "target_thm",
                "statement": "2 + 2 = 4",
                "proof": "rfl",
                "is_target": True,
            },
        )
        return "Solved."

    agents = {
        "main": FakeAgentDriver(reply="Proceed.", capabilities=(FakeToolAgentMixin,)),
        "worker": FakeAgentDriver(
            reply=worker_solve, capabilities=(FakeToolAgentMixin,)
        ),
    }
    params = {
        "project_id": "resume_proj",
        "max_rounds": 2,
        "worker_count": 1,
        "seele_endpoint": "unix:///tmp/test-seele.sock",
        "outworlder_interval": 0,
    }

    first = await run_fake(
        danus_flow.research,
        "Prove 2 + 2 = 4.",
        agents=agents,
        local=ws_driver,
        params=params,
        journal=journal,
    )
    assert first["status"] == "solved"

    second = await run_fake(
        danus_flow.research,
        "Prove 2 + 2 = 4.",
        agents=agents,
        local=ws_driver,
        params=params,
        journal=journal,
        resume=True,
    )
    assert second["status"] == "solved"
    assert second["project_id"] == "resume_proj"


async def test_isolated_human_summary_and_write_paper_subflows() -> None:
    """Verify human_summary scrubs swarm vocabulary/fact_ids and write_paper cites certificates."""
    ws_driver = _mock_seele_env()

    async def worker_submit(prompt: str, *, session: Any, **_: Any) -> str:
        await session.use(
            "fact_submit",
            {
                "theorem_name": "odd_sum_main",
                "statement": "∀ n : Nat, (Finset.range n).sum (fun k => 2*k + 1) = n^2",
                "proof": "intro n; induction n <;> simp; ring",
                "intuition": "Adding the next odd integer advances the square from k^2 to (k+1)^2.",
                "is_target": True,
            },
        )
        return "Submitted."

    research_res = await run_fake(
        danus_flow.research,
        "Prove that the sum of the first n odd integers is n^2.",
        agents={
            "main": FakeAgentDriver(reply="Go.", capabilities=(FakeToolAgentMixin,)),
            "worker": FakeAgentDriver(
                reply=worker_submit, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=ws_driver,
        params={
            "project_id": "authoring_proj",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "unix:///tmp/test-seele.sock",
            "outworlder_interval": 0,
        },
    )
    target_id = research_res["target_fact_ids"][0]
    expected_cert = f"Danus.F_{target_id}.odd_sum_main"

    # 1. human_summary: verify prompt AND output contain zero fact_id / swarm leakage
    seen_summary_prompt: list[str] = []

    async def summarizer_reply(prompt: str, *, session: Any, **_: Any) -> str:
        seen_summary_prompt.append(prompt)
        return (
            "## Executive Mathematical Summary\n\n"
            "By induction on $n$, the sum of the first $n$ odd positive integers equals $n^2$."
        )

    summary_res = await run_fake(
        danus_flow.human_summary,
        "Prove that the sum of the first n odd integers is n^2.",
        agents={"summarizer": FakeAgentDriver(reply=summarizer_reply)},
        local=ws_driver,
    )
    assert summary_res["status"] == "ok"
    assert summary_res["facts_summarized"] == 1
    assert_no_swarm_leakage(seen_summary_prompt[0], fact_ids=[target_id])
    assert_no_swarm_leakage(summary_res["summary"], fact_ids=[target_id])
    assert target_id not in seen_summary_prompt[0]
    assert target_id not in summary_res["summary"]

    # 2. write_paper: verify LaTeX manuscript cites exact Lean 4 theorem certificate
    paper_res = await run_fake(
        danus_flow.write_paper,
        "Prove that the sum of the first n odd integers is n^2.",
        agents={"author": FakeAgentDriver(reply="")},
        local=ws_driver,
        params={"title": "Sum of Odd Integers"},
    )
    assert paper_res["status"] == "ok"
    assert expected_cert in paper_res["certificates"]
    assert expected_cert in paper_res["latex"]
    assert r"\documentclass{article}" in paper_res["latex"]

    # Confirm files exist in FactGraph & workspace
    facts = await FactGraph(EnvFS(ws_driver)).active_facts()  # type: ignore[arg-type]
    assert len(facts) == 1


async def test_mcp_tools_across_run_coroutine_threadsafe_background_threads() -> None:
    """Regression test for live danus_ds bug: Toolbox calls tools via run_coroutine_threadsafe."""
    import asyncio
    import threading

    from hmz.runtime.flowing.viewing import CALLING

    from _seele.runtime import SeeleClient
    from _workflows.tools import (
        FACT_REVOKE_TOOL,
        FACT_SEARCH_TOOL,
        FACT_SUBMIT_TOOL,
        GM_SEARCH_TOOL,
        MAIN_GM_ADD_TOOL,
        SEELE_SEARCH_TOOL,
        WORKER_GM_ADD_TOOL,
        DanusRuntimeContext,
        FactRevokeInput,
        FactSearchInput,
        FactSubmitInput,
        GmAddInput,
        GmSearchInput,
        SeeleSearchInput,
        bind_author,
        bind_runtime_context,
    )

    class _LoopShellAdapter:
        async def exec(self, argv: list[str], **_kw: Any) -> ExecResult:
            if "seele" in argv and "build" in argv:
                target = argv[-1]
                return ExecResult(
                    0,
                    json.dumps(
                        {
                            "status": "ok",
                            "modules": [
                                {"name": target, "state": "built", "messages": []}
                            ],
                            "files": [{"file": target, "status": "built"}],
                        }
                    ),
                    "",
                )
            if "seele" in argv and "search" in argv:
                return ExecResult(
                    0,
                    json.dumps(
                        {
                            "results": [
                                {
                                    "name": "Nat.add_zero",
                                    "module": "Mathlib.Data.Nat.Basic",
                                    "source": "mathlib",
                                    "signature": "∀ n : Nat, n + 0 = n",
                                    "score": 8.2,
                                }
                            ]
                        }
                    ),
                    "",
                )
            return ExecResult(0, "", "")

    class _DictFS:
        def __init__(self) -> None:
            self.store: dict[str, str] = {}

        async def read_text(self, path: str) -> str | None:
            return self.store.get(path)

        async def write_text(self, path: str, content: str) -> None:
            self.store[path] = content

        async def delete(self, path: str) -> None:
            for k in [k for k in self.store if k == path or k.startswith(path + "/")]:
                self.store.pop(k, None)

        async def exists(self, path: str) -> bool:
            return path in self.store

    fs = _DictFS()
    fact_graph = FactGraph(fs)  # type: ignore[arg-type]
    global_memory = GlobalMemory(fs)  # type: ignore[arg-type]
    seele = SeeleClient(
        _LoopShellAdapter(),  # type: ignore[arg-type]
        endpoint="tcp://127.0.0.1:29500",
        account="danus_ds",
        tier="existing",
        exclude_same_problem="direct_summand",
    )
    runtime_ctx = DanusRuntimeContext(
        problem_id="danus_ds",
        fact_graph=fact_graph,
        global_memory=global_memory,
        seele=seele,
    )

    loop = asyncio.get_running_loop()
    fake_call_node = object()

    def _call_from_toolbox_thread(coro_factory: Any, *, with_calling: bool) -> Any:
        """Simulate hmz Toolbox (humanize-tool OS thread -> run_coroutine_threadsafe)."""
        box: dict[str, Any] = {}

        async def _as_flow_wrapper() -> Any:
            if with_calling:
                tok = CALLING.set(fake_call_node)  # type: ignore[arg-type]
                try:
                    return await coro_factory()
                finally:
                    CALLING.reset(tok)
            return await coro_factory()

        def _thread_main() -> None:
            # Fresh OS thread has an empty contextvars.Context, identical to Toolbox!
            fut = asyncio.run_coroutine_threadsafe(_as_flow_wrapper(), loop)
            try:
                box["res"] = fut.result(timeout=10.0)
            except BaseException as exc:
                box["err"] = exc

        t = threading.Thread(target=_thread_main, name="humanize-tool-sim")
        t.start()
        t.join(timeout=10.0)
        if "err" in box:
            raise box["err"]
        return box["res"]

    call_tok = CALLING.set(fake_call_node)  # type: ignore[arg-type]
    try:
        with bind_runtime_context(runtime_ctx, author="main"):
            # 1. MainAgent gm_add from background thread attributes to 'main' without explicit author
            gm_main = await asyncio.to_thread(
                _call_from_toolbox_thread,
                lambda: MAIN_GM_ADD_TOOL.call(
                    GmAddInput(
                        kind="master_guidance",
                        title="Round 0 plan",
                        body="Prove helper lemmas via fact_submit.",
                    )
                ),
                with_calling=True,
            )
            assert gm_main["author"] == "main"

            # 2. 8 concurrent workers calling seele_search + gm_add + fact_submit via background threads
            async def _worker_sim(idx: int) -> dict[str, Any]:
                wid = f"worker-{idx}"
                with bind_author(wid):
                    hits = await asyncio.to_thread(
                        _call_from_toolbox_thread,
                        lambda: SEELE_SEARCH_TOOL.call(
                            SeeleSearchInput(query="add_zero", limit=5)
                        ),
                        with_calling=(idx % 2 == 0),
                    )
                    assert hits and hits[0]["name"] == "Nat.add_zero"
                    return await asyncio.to_thread(
                        _call_from_toolbox_thread,
                        lambda w=wid, i=idx: FACT_SUBMIT_TOOL.call(
                            FactSubmitInput(
                                author=w,
                                theorem_name=f"lem_{i}",
                                statement=f"{i} = {i}",
                                proof="rfl",
                                is_target=(i == 8),
                            )
                        ),
                        with_calling=(idx % 2 == 0),
                    )

            outcomes = await asyncio.gather(*(_worker_sim(i) for i in range(1, 9)))
            assert all(o["accepted"] is True for o in outcomes)

            # Verify all 8 Danus/F_<fact_id>.lean files exist in FactGraph!
            danus_lean_files = [
                p for p in fs.store if p.startswith("Danus/F_") and p.endswith(".lean")
            ]
            assert len(danus_lean_files) == 8

            # 3. fact_search + gm_search + fact_revoke also work over background thread
            found_facts = await asyncio.to_thread(
                _call_from_toolbox_thread,
                lambda: FACT_SEARCH_TOOL.call(FactSearchInput(query="lem_1")),
                with_calling=True,
            )
            assert len(found_facts) >= 1
            gm_hits = await asyncio.to_thread(
                _call_from_toolbox_thread,
                lambda: GM_SEARCH_TOOL.call(GmSearchInput(query="helper lemmas")),
                with_calling=False,
            )
            assert len(gm_hits) >= 1
            rev = await asyncio.to_thread(
                _call_from_toolbox_thread,
                lambda fid=outcomes[0]["fact_id"]: FACT_REVOKE_TOOL.call(
                    FactRevokeInput(fact_id=fid, reason="superseded")
                ),
                with_calling=True,
            )
            assert rev["count"] == 1
            await WORKER_GM_ADD_TOOL.call(
                GmAddInput(
                    kind="conclusion",
                    title="Worker note",
                    body="Verified all 8 facts.",
                )
            )
    finally:
        CALLING.reset(call_tok)

    # Outside bind_runtime_context, _require_ctx() cleanly rejects unbound calls
    with pytest.raises(RuntimeError, match="DanusRuntimeContext is not bound"):
        await FACT_SEARCH_TOOL.call(FactSearchInput(query="lem_1"))


async def test_online_websearch_deny_paths_and_anti_copy_guard_in_research_flow() -> (
    None
):
    from hmz.flows import Access, Permission

    from _workflows.tools import (
        AuthorAgent,
        MainAgent,
        OracleAgent,
        SummarizerAgent,
        WorkerAgent,
    )

    for role_cls in (
        WorkerAgent,
        MainAgent,
        OracleAgent,
        AuthorAgent,
        SummarizerAgent,
    ):
        assert role_cls._permission.network is True

    narrowed_worker = WorkerAgent.with_deny_paths("/opt/sibling_ds", "./Challenge.lean")
    w_perm = narrowed_worker._permission
    assert w_perm.network is True
    assert w_perm.access("/opt/sibling_ds") == Access.NONE
    assert w_perm.access(".") == Access.WRITE
    assert w_perm.access("./Challenge.lean") == Access.NONE
    assert Permission(preset="workspace-write", network=True).covers(w_perm)

    ro_perm = MainAgent.permission_for(deny_paths=("/opt/sibling_ds",))
    assert ro_perm.network is True
    assert ro_perm.access("/opt/sibling_ds") == Access.NONE
    assert ro_perm.access(".") == Access.READ
    assert Permission(preset="read-only", network=True).covers(ro_perm)

    def _filtered_seele_cmd(cmd: Any, _env: Any) -> ExecResult:
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if "seele" in argv and "build" in argv:
            target = argv[-1]
            return ExecResult(
                0,
                json.dumps(
                    {
                        "status": "ok",
                        "modules": [{"name": target, "state": "built", "messages": []}],
                        "files": [{"file": target, "status": "built"}],
                    }
                ),
                "",
            )
        if "seele" in argv and "search" in argv:
            return ExecResult(
                0,
                json.dumps(
                    {
                        "results": [
                            {
                                "name": "DirectSummand.cheat",
                                "module": "DirectSummand.Solution",
                                "source": "library",
                                "signature": "theorem direct_summand : True",
                                "score": 9.9,
                            },
                            {
                                "name": "IsRegularRing.ok",
                                "module": "Mathlib.RingTheory.Regular",
                                "source": "mathlib",
                                "signature": "lemma IsRegularRing.ok : True",
                                "score": 8.5,
                            },
                        ]
                    }
                ),
                "",
            )
        return ExecResult(0, "", "")

    async def _worker_check(prompt: str, *, session: Any, **_: Any) -> str:
        assert "ANTI_SAME_PROBLEM_LEAN_GUARD:" in prompt
        assert "do NOT create uncoordinated scratch `.lean` files" in prompt
        raw_hits = json.loads(
            await session.use("seele_search", {"query": "direct_summand", "limit": 5})
        )
        assert [h["name"] for h in raw_hits] == ["IsRegularRing.ok"]
        await session.use(
            "fact_submit",
            {
                "author": "worker-1",
                "theorem_name": "ds_target",
                "statement": "True",
                "proof": "trivial",
                "is_target": True,
            },
        )
        return "Proved cleanly via FactGraph."

    res = await run_fake(
        danus_flow.research,
        "Prove Direct Summand.",
        agents={
            "main": FakeAgentDriver(reply="Plan.", capabilities=(FakeToolAgentMixin,)),
            "worker": FakeAgentDriver(
                reply=_worker_check, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=FakeEnvDriver(run=_filtered_seele_cmd),
        params={
            "project_id": "ds_clean",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "tcp://127.0.0.1:29500",
            "outworlder_interval": 0,
            "exclude_same_problem": "direct_summand",
            "deny_paths": "/opt/sibling_ds, ./Challenge.lean",
        },
    )
    assert res["status"] == "solved"
    assert len(res["target_fact_ids"]) == 1
