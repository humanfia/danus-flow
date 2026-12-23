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
