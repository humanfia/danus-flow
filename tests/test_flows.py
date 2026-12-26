"""End-to-end deterministic ``hmz.sdk.faking.run_fake`` tests for danus-flow."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from hmz.flows import ExecResult, FakeToolAgentMixin, SessionError
from hmz.sdk.faking import FakeAgentDriver, FakeEnvDriver, FakeOutworlder, run_fake

import __init__ as danus_flow
from _core.factgraph import Fact, FactGraph
from _core.fs import EnvFS
from _core.memory import GlobalMemory
from _workflows.authoring import (
    _render_closure_for_paper,
    _scrub_text,
    assert_no_swarm_leakage,
    scrub_facts_for_summary,
)
from _workflows.research import _format_facts_brief, _next_worker_round
from _workflows.tools import main_tool_names, worker_tool_names

pytestmark = pytest.mark.usefixtures("fake_native")

if TYPE_CHECKING:
    from pathlib import Path


def _stock_ok(argv: list[str]) -> ExecResult:
    opts = json.loads(argv[-2])
    assert opts["check_nanoda"] is True
    results = {
        mod: {
            "status": "native_pass",
            "stock_verified": True,
            "nanoda_check": {"verdict": "pass"},
        }
        for mod in opts["stock_compat_modules"]
    }
    return ExecResult(0, json.dumps({"status": "ok", "scheme_c_results": results}), "")


def _mock_seele_env(*, seed_files: dict[str, str] | None = None) -> FakeEnvDriver:
    """FakeEnvDriver that handles ``seele build --json`` and ``seele search --json``."""

    def handle_cmd(cmd: Any, _env: Any) -> ExecResult:
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if argv == ["pwd"]:
            return ExecResult(returncode=0, stdout="/work\n", stderr="")
        if "seele-stock-build" in argv:
            return _stock_ok(argv)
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


def _manifold_fact(i: int) -> Fact:
    statement = (
        "forall (M : Type) [TopologicalSpace M] [ChartedSpace Real M] "
        "[IsManifold (modelWithCornersSelf Real Real) top M], " * 15
    )[:1188] + f"idx_{i:08d}"
    assert len(statement) == 1200
    fid = f"a{i:015x}"
    pred_id = f"a{i - 1:015x}"
    return Fact.from_dict(
        {
            "fact_id": fid,
            "theorem_name": f"manifold_lemma_{i}",
            "created_utc": f"{i:08d}",
            "statement": statement,
            "proof": "formal proof" * 100,
            "predecessors": [pred_id] if i % 10 else [],
        }
    )


@pytest.mark.parametrize("count", [1000, 2500, 4200, 5000])
async def test_big_graph_prompt_limits_and_workspace_resume(count: int) -> None:
    facts = [_manifold_fact(i) for i in range(count)]
    seed = {
        FactGraph.INDEX_PATH: json.dumps(
            {"active": {f.fact_id: f.to_dict() for f in facts}},
            ensure_ascii=False,
        ),
        "local_memory/worker-1.jsonl": json.dumps(
            {"worker_id": "worker-1", "round": 0, "note": "n" * 90_000}
        ),
        GlobalMemory.ENTRIES_PATH: "\n".join(
            json.dumps({"kind": k, "title": k, "body": "a" * 200_000})
            for k in ("elaboration", "master_guidance")
        ),
    }
    task = "problem" * 20_000
    params = {
        "max_rounds": 2,
        "worker_count": 1,
        "outworlder_interval": 0,
        "seele_endpoint": "unix:///tmp/test-seele.sock",
    }

    driver = _mock_seele_env(seed_files=seed)
    loaded_facts = await FactGraph(EnvFS(driver)).active_facts()  # type: ignore[arg-type]
    assert len(loaded_facts) == count
    brief = _format_facts_brief(loaded_facts)
    assert len(brief) <= 360_000
    assert "fact_search" in brief and "Danus/F_<fact_id>.lean" in brief
    assert {f.fact_id for f in loaded_facts} <= {
        s.split()[1] for s in brief.splitlines() if s.startswith("- ")
    }

    seen: dict[str, int] = {}

    async def capture(prompt: str, **_: Any) -> str:
        title = prompt.splitlines()[0]
        assert "round 1" in title or "round=1" in title
        assert brief in prompt and len(prompt) < 500_000
        seen[title.split()[2]] = len(prompt)
        return "advice" * 100_000 if "Oracle" in title else "done"

    await run_fake(
        danus_flow.research,
        task,
        local=driver,
        params=params,
        agents={
            role: FakeAgentDriver(reply=capture, capabilities=(FakeToolAgentMixin,))
            for role in ("oracle", "main", "worker")
        },
    )
    assert set(seen) == {"Oracle", "MainAgent", "Worker"}


def test_compaction_prioritizes_target_recent_and_frontier() -> None:
    facts = [_manifold_fact(i) for i in range(1000)]
    facts[10] = replace(facts[10], is_target=True)
    facts[2] = replace(facts[2], created_utc="99999999")
    facts[9] = replace(facts[9], created_utc="99999998")
    brief = _format_facts_brief(facts[::-1])
    assert "[TARGET]" in brief and facts[10].statement in brief
    assert facts[2].statement in brief and facts[9].statement in brief
    assert facts[1].statement not in brief and facts[1].lean_module in brief
    assert len(_format_facts_brief(facts, max_chars=2000)) <= 2000
    # Even when max_chars is smaller than a target statement, max_chars is honored
    assert len(_format_facts_brief([facts[10]], max_chars=200)) <= 200
    assert _format_facts_brief([facts[0]]).endswith(facts[0].statement)


def test_authoring_closure_bounded_markdown_preserved_and_target_retained() -> None:
    facts = [_manifold_fact(i) for i in range(4200)]
    facts[-1] = replace(
        facts[-1], is_target=True, statement="Final mathematical result"
    )
    for render in (scrub_facts_for_summary, _render_closure_for_paper):
        text = render(facts, {"a": "b" * 700_000})
        assert len(text) <= 600_000
        assert "Main Theorem" in text and "Final mathematical result" in text
        assert "omitted" in text
    scrubbed = scrub_facts_for_summary(facts, {})
    assert_no_swarm_leakage(scrubbed, fact_ids=[f.fact_id for f in facts])

    # _scrub_text preserves Markdown headings and paragraph breaks while stripping jargon
    md = _scrub_text(
        "## Main Section\n\nBy Danus.F_0123456789abcdef and FactGraph:\n\n- item 1\n- item 2"
    )
    assert "## Main Section\n\n" in md
    assert "\n\n- item 1\n- item 2" in md
    assert_no_swarm_leakage(md, fact_ids=["0123456789abcdef"])


async def test_partial_wave_is_not_skipped() -> None:
    driver = _mock_seele_env(
        seed_files={
            f"local_memory/worker-{i}.jsonl": "\n".join(
                json.dumps({"worker_id": f"worker-{i}", "round": r, "note": "complete"})
                for r in range(i)
            )
            for i in (1, 2)
        }
    )
    assert await _next_worker_round(EnvFS(driver), 2) == 1  # type: ignore[arg-type]
    assert await _next_worker_round(EnvFS(driver), 3) == 0  # type: ignore[arg-type]


async def test_main_prompt_surfaces_non_verification_memory_amid_verification_flood() -> (
    None
):
    gm_lines = [
        json.dumps(
            {
                "entry_id": "obs001",
                "author": "worker-3",
                "kind": "obstacle",
                "status": "open",
                "title": "Cohomology obstruction",
                "body": "H^2 vanishing fails without projectivity.",
            }
        ),
        *(
            json.dumps(
                {
                    "entry_id": f"ver{idx:04d}",
                    "author": "worker-1",
                    "kind": "verification",
                    "status": "verified",
                    "title": f"fact_submit accepted ({idx:016x})",
                    "body": "Seele verified helper.",
                }
            )
            for idx in range(50)
        ),
    ]
    driver = _mock_seele_env(
        seed_files={GlobalMemory.ENTRIES_PATH: "\n".join(gm_lines) + "\n"}
    )
    seen_main: list[str] = []

    async def main_check(prompt: str, **_: Any) -> str:
        seen_main.append(prompt)
        return "Proceed."

    async def worker_done(prompt: str, *, session: Any, **_: Any) -> str:
        await session.use(
            "fact_submit",
            {"statement": "1 = 1", "proof": "rfl", "is_target": True},
        )
        return "Done."

    await run_fake(
        danus_flow.research,
        "Test high-signal GlobalMemory filtering.",
        local=driver,
        params={
            "project_id": "gm_filter_test",
            "max_rounds": 1,
            "worker_count": 1,
            "outworlder_interval": 0,
            "seele_endpoint": "unix:///tmp/test-seele.sock",
        },
        agents={
            "main": FakeAgentDriver(
                reply=main_check, capabilities=(FakeToolAgentMixin,)
            ),
            "worker": FakeAgentDriver(
                reply=worker_done, capabilities=(FakeToolAgentMixin,)
            ),
        },
    )
    assert seen_main
    assert "Cohomology obstruction" in seen_main[0]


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
    """Regression test for live danus_sample bug: Toolbox calls tools via run_coroutine_threadsafe."""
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
            if "seele-stock-build" in argv:
                return _stock_ok(argv)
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
        account="danus_sample",
        tier="existing",
        exclude_same_problem="sample_task",
    )
    runtime_ctx = DanusRuntimeContext(
        problem_id="danus_sample",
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

    narrowed_worker = WorkerAgent.with_deny_paths(
        "/opt/sibling_sample", "./Challenge.lean"
    )
    w_perm = narrowed_worker._permission
    assert w_perm.network is True
    assert w_perm.access("/opt/sibling_sample") == Access.NONE
    assert w_perm.access(".") == Access.WRITE
    assert w_perm.access("./Challenge.lean") == Access.NONE
    assert Permission(preset="workspace-write", network=True).covers(w_perm)

    ro_perm = MainAgent.permission_for(deny_paths=("/opt/sibling_sample",))
    assert ro_perm.network is True
    assert ro_perm.access("/opt/sibling_sample") == Access.NONE
    assert ro_perm.access(".") == Access.READ
    assert Permission(preset="read-only", network=True).covers(ro_perm)

    def _filtered_seele_cmd(cmd: Any, _env: Any) -> ExecResult:
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if "seele-stock-build" in argv:
            return _stock_ok(argv)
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
                                "name": "SampleTask.cheat",
                                "module": "SampleTask.Solution",
                                "source": "library",
                                "signature": "theorem sample_task : True",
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
            await session.use("seele_search", {"query": "sample_task", "limit": 5})
        )
        assert [h["name"] for h in raw_hits] == ["IsRegularRing.ok"]
        await session.use(
            "fact_submit",
            {
                "author": "worker-1",
                "theorem_name": "sample_target",
                "statement": "True",
                "proof": "trivial",
                "is_target": True,
            },
        )
        return "Proved cleanly via FactGraph."

    res = await run_fake(
        danus_flow.research,
        "Prove Sample Task.",
        agents={
            "main": FakeAgentDriver(reply="Plan.", capabilities=(FakeToolAgentMixin,)),
            "worker": FakeAgentDriver(
                reply=_worker_check, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=FakeEnvDriver(run=_filtered_seele_cmd),
        params={
            "project_id": "sample_clean",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "tcp://127.0.0.1:29500",
            "outworlder_interval": 0,
            "exclude_same_problem": "sample_task",
            "deny_paths": "/opt/sibling_sample, ./Challenge.lean",
        },
    )
    assert res["status"] == "solved"
    assert len(res["target_fact_ids"]) == 1


async def test_fact_submit_and_is_target_reject_scheme_c_failures_and_repair_in_loop() -> (
    None
):
    """PaperLean false positives (`failed to synthesize` / `whnf maxHeartbeats`) are rejected in-loop."""
    seen_rpc_opts: list[dict[str, Any]] = []
    live_env_ref: list[FakeEnvDriver] = []

    def _scheme_c_cmd(cmd: Any, env: Any) -> ExecResult:
        live_env_ref[:] = [env]
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if "seele-stock-build" not in argv:
            return ExecResult(0, "", "")
        opts = json.loads(argv[-2])
        stage_dir = argv[-1]
        seen_rpc_opts.append(opts)
        staged_files = {
            k[len(stage_dir) + 1 :]: v.decode("utf-8")
            for k, v in env.files.items()
            if k.startswith(f"{stage_dir}/")
        }
        mods = opts.get("stock_compat_modules") or []

        # 1. FactGraph `fact_submit` containing `nonstock_synth_fragile` -> PaperLean ok, Stock fails
        for rel, content in staged_files.items():
            if rel.startswith("Danus/F_") and "nonstock_synth_fragile" in content:
                mod_name = rel[:-5].replace("/", ".")
                return ExecResult(
                    0,
                    json.dumps(
                        {
                            "status": "ok",
                            "modules": [
                                {"name": mod_name, "state": "built", "messages": []}
                            ],
                            "scheme_c_results": {
                                mod_name: {
                                    "status": "failed",
                                    "stock_verified": False,
                                    "diagnostics": [
                                        {
                                            "file": f"{stage_dir}/{rel}",
                                            "pos": {"line": 38, "column": 8},
                                            "severity": "error",
                                            "text": "failed to synthesize\n  Module R M",
                                        }
                                    ],
                                }
                            },
                        }
                    ),
                    "",
                )

        # 2. Target/lean_build where Submission/F_0123456789abcdef.lean still has `whnf_fragile`
        helper_src = staged_files.get("Submission/F_0123456789abcdef.lean", "")
        if "whnf_fragile" in helper_src:
            return ExecResult(
                0,
                json.dumps(
                    {
                        "status": "ok",
                        "modules": [
                            {"name": m, "state": "built", "messages": []} for m in mods
                        ],
                        "scheme_c_results": {
                            "Submission.F_0123456789abcdef": {
                                "status": "timeout",
                                "stock_verified": False,
                                "diagnostics": [
                                    f"{stage_dir}/Submission/F_0123456789abcdef.lean:112:4: error: "
                                    "(deterministic) timeout at `whnf`, maximum number of "
                                    "heartbeats (200000) has been reached"
                                ],
                            }
                        },
                    }
                ),
                "",
            )

        # 3. Clean Stock Lean native_pass across all requested modules
        return ExecResult(
            0,
            json.dumps(
                {
                    "status": "ok",
                    "modules": [
                        {"name": m, "state": "built", "messages": []} for m in mods
                    ],
                    "scheme_c_results": {
                        m: {
                            "status": "native_pass",
                            "stock_verified": True,
                            "source_modified": False,
                            "nanoda_check": {"verdict": "pass"},
                        }
                        for m in mods
                    },
                }
            ),
            "",
        )

    ws_driver = FakeEnvDriver(
        files={
            "lean-toolchain": b"leanprover/lean4:v4.36.0\n",
            "lake-manifest.json": b'{"version": "1.1.0", "packages": []}\n',
            "lakefile.toml": (
                b'name = "demo_bench"\n'
                b'defaultTargets = ["Challenge", "Solution", "Submission"]\n\n'
                b'[[lean_lib]]\nname = "Challenge"\n\n'
                b'[[lean_lib]]\nname = "Submission"\n\n'
                b'[[lean_lib]]\nname = "Solution"\n'
            ),
            "Challenge.lean": b"theorem demo_challenge : True := by sorry\n",
            "Submission/F_0123456789abcdef.lean": (
                b"import Mathlib\n"
                b"-- whnf_fragile proof accepted only by non-stock PaperLean\n"
                b"theorem helper_step : True := trivial\n"
            ),
            "Submission.lean": (
                b"import Submission.F_0123456789abcdef\n"
                b"theorem main_submission : True := helper_step\n"
            ),
            "Solution.lean": (
                b"import Submission\ntheorem check_solution : True := main_submission\n"
            ),
        },
        run=_scheme_c_cmd,
    )

    observed_rejections: list[dict[str, Any]] = []

    async def _worker_turn(_prompt: str, *, session: Any, **_: Any) -> str:
        # Attempt 1: PaperLean ok=True, Stock Lean fails with `failed to synthesize`
        bad_fact = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "fragile_inst",
                    "statement": "True",
                    "proof": "trivial",
                    "lean_code": (
                        "import Mathlib\n"
                        "-- nonstock_synth_fragile\n"
                        "theorem fragile_inst : True := trivial\n"
                    ),
                    "is_target": False,
                },
            )
        )
        assert bad_fact["accepted"] is False
        assert "failed to synthesize" in bad_fact["reason"]
        observed_rejections.append(bad_fact)

        # Attempt 2: Fact itself is clean, but `is_target=True` triggers Submission+Solution
        # Stock Lean check, catching `whnf maxHeartbeats` in Submission/F_0123456789abcdef.lean!
        bad_target = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "demo_main",
                    "statement": "True",
                    "proof": "trivial",
                    "is_target": True,
                },
            )
        )
        assert bad_target["accepted"] is False
        assert "whnf" in bad_target["reason"]
        assert "maximum number of heartbeats" in bad_target["reason"]
        assert "Submission/F_0123456789abcdef.lean:112:4" in bad_target["reason"]
        observed_rejections.append(bad_target)

        # Also verify `lean_build` surfaces the exact same Stock Lean failure before repair
        lb_before = json.loads(
            await session.use("lean_build", {"target": "Submission.lean"})
        )
        assert lb_before["ok"] is False
        assert "whnf" in lb_before["reason"]

        # Worker repairs Submission/F_0123456789abcdef.lean in-loop and re-checks via `lean_build`
        await live_env_ref[0].write(
            "Submission/F_0123456789abcdef.lean",
            b"import Mathlib\ntheorem helper_step : True := trivial\n",
        )
        lb_after = json.loads(
            await session.use(
                "lean_build", {"target": "Submission.lean", "check_nanoda": True}
            )
        )
        assert lb_after["ok"] is True

        # Attempt 3: Resubmit `is_target=True` -> passes PaperLean + Stock Lean + Solution + Nanoda!
        good_target = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "demo_main",
                    "statement": "True",
                    "proof": "trivial",
                    "is_target": True,
                },
            )
        )
        assert good_target["accepted"] is True
        return "Repaired Stock Lean failures and verified target."

    res = await run_fake(
        danus_flow.research,
        "Prove the target theorem with Stock Lean compatibility.",
        agents={
            "main": FakeAgentDriver(
                reply="Proceed.", capabilities=(FakeToolAgentMixin,)
            ),
            "worker": FakeAgentDriver(
                reply=_worker_turn, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=ws_driver,
        params={
            "project_id": "demo_schemec",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "tcp://127.0.0.1:29500",
            "outworlder_interval": 0,
            "stock_compat": "scheme_c_v3",
        },
    )
    assert res["status"] == "solved"
    assert res["stock_compat"] == "scheme_c_v3"
    assert len(observed_rejections) == 2
    assert any(o.get("check_nanoda") is True for o in seen_rpc_opts)


async def test_adapted_pass_cannot_rewrite_fact_or_target_sources() -> None:
    """`adapted_pass` persists Stock-clean source into `Danus/F_<id>.lean` and `Submission/`."""
    import base64
    import hashlib

    def _b64_entry(text: str) -> dict[str, Any]:
        raw = text.encode("utf-8")
        return {
            "status": "adapted_pass",
            "stock_verified": True,
            "source_modified": True,
            "post_sha256": hashlib.sha256(raw).hexdigest(),
            "adapted_bytes_b64": base64.b64encode(raw).decode("ascii"),
        }

    adapt_env_ref: list[FakeEnvDriver] = []
    offers = {}
    originals = {}

    def _adapted_cmd(cmd: Any, env: Any) -> ExecResult:
        adapt_env_ref[:] = [env]
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if "seele-stock-build" not in argv:
            return ExecResult(0, "", "")
        opts = json.loads(argv[-2])
        stage_dir = argv[-1]
        mods = opts.get("stock_compat_modules") or []
        staged_files = {
            k[len(stage_dir) + 1 :]: v.decode("utf-8")
            for k, v in env.files.items()
            if k.startswith(f"{stage_dir}/")
        }

        sc_results: dict[str, Any] = {}
        for mod in mods:
            rel = f"{mod.replace('.', '/')}.lean"
            src = staged_files.get(rel, "")
            if "trigger_unsound_adaptation" in src:
                sc_results[mod] = _b64_entry(
                    "import Mathlib\ntheorem bad_adapt : True := by sorry\n"
                )
            elif "needs_stock_heartbeat_bump" in src:
                repaired = (
                    "import Mathlib\n\n"
                    "set_option synthInstance.maxHeartbeats 80000 in\n"
                    + src.replace("import Mathlib\n", "", 1)
                )
                sc_results[mod] = _b64_entry(repaired)
                offers[mod] = repaired
                originals[mod] = src
            else:
                sc_results[mod] = {
                    "status": "native_pass",
                    "stock_verified": True,
                    "source_modified": False,
                }

        return ExecResult(
            0,
            json.dumps(
                {
                    "status": "ok",
                    "modules": [
                        {"name": m, "state": "built", "messages": []} for m in mods
                    ],
                    "scheme_c_results": sc_results,
                }
            ),
            "",
        )

    ws_driver = FakeEnvDriver(
        files={
            "lean-toolchain": b"leanprover/lean4:v4.36.0\n",
            "lake-manifest.json": b'{"version": "1.1.0", "packages": []}\n',
            "lakefile.toml": (
                b'name = "adapt_bench"\n'
                b'defaultTargets = ["Challenge", "Submission", "Solution"]\n\n'
                b'[[lean_lib]]\nname = "Challenge"\n\n'
                b'[[lean_lib]]\nname = "Submission"\n\n'
                b'[[lean_lib]]\nname = "Solution"\n'
            ),
            "Challenge.lean": b"theorem challenge_stub : True := by sorry\n",
        },
        run=_adapted_cmd,
    )

    proposed_sources: dict[str, str] = {}

    async def _worker_turn(_prompt: str, *, session: Any, **_: Any) -> str:
        # 1. Unsound `adapted_pass` payload must be rejected and never written to disk
        unsound_res = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "unsound_adapt",
                    "statement": "True",
                    "proof": "trivial",
                    "lean_code": (
                        "import Mathlib\n"
                        "-- trigger_unsound_adaptation\n"
                        "theorem unsound_adapt : True := trivial\n"
                    ),
                },
            )
        )
        assert unsound_res["accepted"] is False
        assert "forbidden construct" in unsound_res["reason"]

        # 2. Even a token-clean substitute cannot be written into the graph.
        ok_fact = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "adapted_lem",
                    "statement": "True",
                    "proof": "trivial",
                    "lean_code": (
                        "import Mathlib\n"
                        "-- needs_stock_heartbeat_bump\n"
                        "theorem adapted_lem : True := trivial\n"
                    ),
                },
            )
        )
        assert ok_fact["accepted"] is False
        assert "changed" in ok_fact["reason"]
        fid = ok_fact["fact_id"]
        live = adapt_env_ref[0]
        assert f"Danus/F_{fid}.lean" not in live.files
        proposed_sources["danus"] = offers[f"Danus.F_{fid}"]

        # 3. Existing exports must also stay untouched on a target rejection.
        await live.write(
            f"Submission/F_{fid}.lean", originals[f"Danus.F_{fid}"].encode()
        )
        await live.write(
            "Submission/F_helper01.lean",
            (
                b"import Mathlib\n"
                b"-- needs_stock_heartbeat_bump\n"
                b"theorem sub_helper : True := trivial\n"
            ),
        )
        await live.write(
            "Submission.lean",
            (
                f"import Submission.F_{fid}\n"
                "import Submission.F_helper01\n"
                "theorem main_thm : True := adapted_lem\n"
            ).encode(),
        )
        await live.write(
            "Solution.lean",
            b"import Submission\ntheorem final_check : True := main_thm\n",
        )

        fin = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "target_done",
                    "statement": "True",
                    "proof": "trivial",
                    "is_target": True,
                },
            )
        )
        assert fin["accepted"] is False
        assert "changed source" in fin["reason"]
        proposed_sources["sub_fid"] = offers[f"Submission.F_{fid}"]
        proposed_sources["sub_helper"] = offers["Submission.F_helper01"]
        assert live.text(f"Submission/F_{fid}.lean") == originals[f"Danus.F_{fid}"]
        assert live.text("Submission/F_helper01.lean") != proposed_sources["sub_helper"]
        return "Rejected source substitutions."

    res = await run_fake(
        danus_flow.research,
        "Prove with adapted_pass writeback.",
        agents={
            "main": FakeAgentDriver(reply="Go.", capabilities=(FakeToolAgentMixin,)),
            "worker": FakeAgentDriver(
                reply=_worker_turn, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=ws_driver,
        params={
            "project_id": "adapt_proj",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "tcp://127.0.0.1:29500",
            "outworlder_interval": 0,
            "stock_compat": "scheme_c_v3",
        },
    )
    assert res["status"] == "max_rounds_reached"
    assert not res["target_fact_ids"]
    persisted_sources = proposed_sources  # adversarial RPC payloads only
    assert (
        "set_option synthInstance.maxHeartbeats 80000 in" in persisted_sources["danus"]
    )
    assert (
        "set_option synthInstance.maxHeartbeats 80000 in"
        in persisted_sources["sub_fid"]
    )
    assert (
        "set_option synthInstance.maxHeartbeats 80000 in"
        in persisted_sources["sub_helper"]
    )


async def test_challenge_template_sorry_excluded_from_scheme_c_target_and_solution_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Challenge.lean` sorry stub is never staged into scheme_c_v3, while `Solution.lean` is enforced."""
    import tomllib

    monkeypatch.setenv("SEELE_STOCK_COMPAT", "scheme_c_v3")
    seen_target_lakefiles: list[dict[str, Any]] = []
    bench_env_ref: list[FakeEnvDriver] = []

    def _strict_bench_cmd(cmd: Any, env: Any) -> ExecResult:
        bench_env_ref[:] = [env]
        argv = cmd.split() if isinstance(cmd, str) else list(cmd)
        if "seele-stock-build" not in argv:
            return ExecResult(0, "", "")
        opts = json.loads(argv[-2])
        stage_dir = argv[-1]
        staged_files = {
            k[len(stage_dir) + 1 :]: v.decode("utf-8")
            for k, v in env.files.items()
            if k.startswith(f"{stage_dir}/")
        }
        # Challenge.lean MUST NEVER be staged!
        assert "Challenge.lean" not in staged_files
        lake_toml_raw = staged_files.get("lakefile.toml", "")
        if lake_toml_raw:
            parsed_lake = tomllib.loads(lake_toml_raw)
            assert "Challenge" not in parsed_lake.get("defaultTargets", [])
            lib_names = [lib.get("name") for lib in parsed_lake.get("lean_lib", [])]
            assert "Challenge" not in lib_names
            if "Solution" in parsed_lake.get("defaultTargets", []):
                seen_target_lakefiles.append(parsed_lake)

        mods = opts.get("stock_compat_modules") or []
        sub_src = staged_files.get("Submission.lean", "")
        sol_src = staged_files.get("Solution.lean", "")
        if sol_src and "wrong_submission_sig" in sub_src:
            return ExecResult(
                0,
                json.dumps(
                    {
                        "status": "ok",
                        "modules": [
                            {"name": m, "state": "built", "messages": []} for m in mods
                        ],
                        "scheme_c_results": {
                            "Solution": {
                                "status": "failed",
                                "stock_verified": False,
                                "diagnostics": [
                                    f"{stage_dir}/Solution.lean:4:28: error: "
                                    "type mismatch at Solution: expected TargetProp, got Bool"
                                ],
                            }
                        },
                    }
                ),
                "",
            )

        return ExecResult(
            0,
            json.dumps(
                {
                    "status": "ok",
                    "modules": [
                        {"name": m, "state": "built", "messages": []} for m in mods
                    ],
                    "scheme_c_results": {
                        m: {
                            "status": "native_pass",
                            "stock_verified": True,
                            "source_modified": False,
                            "nanoda_check": {"verdict": "pass"},
                        }
                        for m in mods
                    },
                }
            ),
            "",
        )

    ws_driver = FakeEnvDriver(
        files={
            "lean-toolchain": b"leanprover/lean4:v4.36.0\n",
            "lake-manifest.json": b'{"version": "1.1.0", "packages": []}\n',
            "lakefile.toml": (
                b'name = "bench_root"\n'
                b'defaultTargets = ["Challenge", "Solution", "Submission"]\n\n'
                b'[[lean_lib]]\nname = "ChallengeDeps"\n\n'
                b'[[lean_lib]]\nname = "Challenge"\n\n'
                b'[[lean_lib]]\nname = "Submission"\n\n'
                b'[[lean_lib]]\nname = "Solution"\n'
            ),
            "ChallengeDeps.lean": b"import Mathlib\ndef TargetProp : Prop := True\n",
            "Challenge.lean": (
                b"import ChallengeDeps\n"
                b"theorem challenge_problem : TargetProp := by sorry\n"
            ),
            "Submission.lean": (
                b"import ChallengeDeps\n"
                b"-- wrong_submission_sig\n"
                b"theorem challenge_problem : TargetProp := trivial\n"
            ),
            "Solution.lean": (
                b"import ChallengeDeps\n"
                b"import Submission\n"
                b"theorem verify_challenge : TargetProp := challenge_problem\n"
            ),
        },
        run=_strict_bench_cmd,
    )

    async def _worker_turn(_prompt: str, *, session: Any, **_: Any) -> str:
        # Building `Challenge.lean` directly via `lean_build` is explicitly blocked
        ch_res = json.loads(
            await session.use("lean_build", {"target": "Challenge.lean"})
        )
        assert ch_res["ok"] is False
        assert "Challenge.lean" in ch_res["reason"]

        # First `is_target=True` fails because `Solution.lean` fails Stock Lean against `Submission.lean`
        first_try = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "sol_try",
                    "statement": "True",
                    "proof": "trivial",
                    "is_target": True,
                },
            )
        )
        assert first_try["accepted"] is False
        assert "Solution.lean:4:28" in first_try["reason"]

        # Fix `Submission.lean` -> `Submission` + `Solution` pass cleanly while `Challenge.lean` retains `sorry`!
        await bench_env_ref[0].write(
            "Submission.lean",
            b"import ChallengeDeps\ntheorem challenge_problem : TargetProp := trivial\n",
        )
        second_try = json.loads(
            await session.use(
                "fact_submit",
                {
                    "author": "worker-1",
                    "theorem_name": "sol_ok",
                    "statement": "True",
                    "proof": "trivial",
                    "is_target": True,
                },
            )
        )
        assert second_try["accepted"] is True
        return "Verified Submission + Solution with Challenge.lean sorry excluded."

    res = await run_fake(
        danus_flow.research,
        "Solve benchmark target.",
        agents={
            "main": FakeAgentDriver(reply="Plan.", capabilities=(FakeToolAgentMixin,)),
            "worker": FakeAgentDriver(
                reply=_worker_turn, capabilities=(FakeToolAgentMixin,)
            ),
        },
        local=ws_driver,
        params={
            "project_id": "bench_target_gate",
            "max_rounds": 1,
            "worker_count": 1,
            "seele_endpoint": "tcp://127.0.0.1:29500",
            "outworlder_interval": 0,
        },
    )
    assert res["status"] == "solved"
    assert res["stock_compat"] == "scheme_c_v3"
    assert seen_target_lakefiles
    assert seen_target_lakefiles[-1]["defaultTargets"] == ["Submission", "Solution"]
    assert b"sorry" in ws_driver.files["Challenge.lean"]

    # Verify authoring sub-flows also accept `stock_compat` cleanly with zero swarm leakage
    summary_res = await run_fake(
        danus_flow.human_summary,
        "Solve benchmark target.",
        agents={"summarizer": FakeAgentDriver(reply="The theorem holds trivially.")},
        local=ws_driver,
        params={"stock_compat": "scheme_c_v3"},
    )
    assert summary_res["status"] == "ok"
    assert_no_swarm_leakage(summary_res["summary"], fact_ids=res["target_fact_ids"])

    paper_res = await run_fake(
        danus_flow.write_paper,
        "Solve benchmark target.",
        agents={"author": FakeAgentDriver(reply="")},
        local=ws_driver,
        params={"stock_compat": "scheme_c_v3"},
    )
    assert paper_res["status"] == "ok"
