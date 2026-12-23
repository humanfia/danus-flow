"""Unit tests for FactGraph DAG, content addressing, cascade revocation, and two-tier Memory."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from hmz.flows import ExecResult

from _core.factgraph import FactGraph, compute_fact_id
from _core.fs import PathFS
from _core.memory import GLOBAL_KINDS, GlobalMemory, LocalMemory
from _seele.runtime import SeeleClient


@dataclass
class _StubShell:
    responses: list[ExecResult]
    calls: list[list[str]]

    async def exec(
        self,
        argv: list[str],
        *,
        timeout: float = 0,
        check: bool = False,
    ) -> ExecResult:
        self.calls.append(list(argv))
        if not self.responses:
            return ExecResult(
                returncode=0, stdout='{"status": "ok", "modules": []}', stderr=""
            )
        return self.responses.pop(0)


def _ok_build(module: str = "Danus.F_test", state: str = "built") -> ExecResult:
    payload = {
        "status": "ok",
        "modules": [{"name": module, "state": state, "messages": []}],
        "files": [{"file": "Danus/F_test.lean", "status": state}],
    }
    return ExecResult(returncode=0, stdout=json.dumps(payload), stderr="")


def test_compute_fact_id_content_addressing_and_external_refs_exclusion() -> None:
    id1 = compute_fact_id(
        problem_id="p1",
        predecessors=["bbb", "aaa"],
        glossary_introduces={"foo": "bar", "alpha": "beta"},
        statement="forall n : Nat,  n + 0 = n",
        proof="intro n\n  simp",
    )
    id2 = compute_fact_id(
        problem_id="p1",
        predecessors=["aaa", "bbb"],
        glossary_introduces={"alpha": "beta", "foo": "bar"},
        statement="forall n : Nat, n + 0 = n",
        proof="intro n simp",
    )
    assert id1 == id2
    assert len(id1) == 16

    id3 = compute_fact_id(
        problem_id="p1",
        predecessors=["aaa", "bbb"],
        glossary_introduces={"alpha": "beta", "foo": "bar"},
        statement="forall n : Nat, n + 1 = Nat.succ n",
        proof="intro n simp",
    )
    assert id3 != id1


async def test_fact_submit_gate_prechecks_accept_reject_and_infra_retry(
    tmp_path: Path,
) -> None:
    fs = PathFS(tmp_path)
    fg = FactGraph(fs)
    gm = GlobalMemory(fs)

    # 1. Infra retry -> then ok
    infra_payload = {
        "status": "failed",
        "modules": [{"name": "Danus.F_x", "state": "infra", "messages": []}],
    }
    shell = _StubShell(
        responses=[
            ExecResult(returncode=1, stdout=json.dumps(infra_payload), stderr=""),
            _ok_build(),
        ],
        calls=[],
    )
    seele = SeeleClient(
        shell,
        endpoint="unix:///tmp/seele.sock",
        account="proj1",
        tier="local",
        max_infra_retries=2,
        retry_delay_seconds=0.0,
    )

    out1 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="proj1",
        author="worker-1",
        theorem_name="add_zero_lemma",
        statement="∀ n : Nat, n + 0 = n",
        proof="intro n; simp",
        glossary_introduces={"my_sym": "a natural number helper"},
    )
    assert out1.accepted is True
    assert out1.build_result is not None
    assert out1.build_result.attempts == 2
    assert "--force" in shell.calls[1]
    assert await fg.is_active(out1.fact_id)

    lean_text = (tmp_path / f"Danus/F_{out1.fact_id}.lean").read_text(encoding="utf-8")
    assert "import Mathlib" in lean_text
    assert f"namespace Danus.F_{out1.fact_id}" in lean_text

    # 2. Precheck glossary coverage failure (does not call Seele)
    calls_before = len(shell.calls)
    out_gloss = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="proj1",
        author="worker-1",
        statement="uses `undefined_custom_symbol`",
        proof="trivial",
    )
    assert out_gloss.accepted is False
    assert "glossary_missing_symbols" in out_gloss.reason
    assert len(shell.calls) == calls_before

    # 3. Reject when Seele reports sorry
    sorry_payload = {
        "status": "ok",
        "modules": [
            {
                "name": "Danus.F_bad",
                "state": "built",
                "messages": [
                    {
                        "severity": "warning",
                        "file": "Danus/F_bad.lean",
                        "pos": {"line": 5, "column": 2},
                        "text": "declaration uses 'sorry'",
                    }
                ],
            }
        ],
    }
    shell.responses.append(
        ExecResult(returncode=0, stdout=json.dumps(sorry_payload), stderr="")
    )
    out_sorry = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="proj1",
        author="worker-2",
        statement="∀ n : Nat, n = n + 1",
        proof="sorry",
    )
    assert out_sorry.accepted is False
    assert "sorry" in out_sorry.reason
    assert not await fg.is_active(out_sorry.fact_id)

    # 4. Reject when Seele reports non-standard axiom
    axiom_payload = {
        "status": "ok",
        "modules": [
            {
                "name": "Danus.F_ax",
                "state": "built",
                "messages": [
                    {
                        "severity": "info",
                        "text": "'bad_thm' depends on axioms: [propext, custom_unsound_ax]",
                    }
                ],
            }
        ],
    }
    shell.responses.append(
        ExecResult(returncode=0, stdout=json.dumps(axiom_payload), stderr="")
    )
    out_ax = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="proj1",
        author="worker-2",
        statement="False",
        proof="exact custom_unsound_ax",
    )
    assert out_ax.accepted is False
    assert "non-standard axioms" in out_ax.reason

    # Every submit logged a verification entry in GlobalMemory
    verif_entries = await gm.latest(kind="verification", limit=20)
    assert len(verif_entries) == 4


async def test_cascade_revocation_and_predecessor_blocking(tmp_path: Path) -> None:
    fs = PathFS(tmp_path)
    fg = FactGraph(fs)
    gm = GlobalMemory(fs)
    shell = _StubShell(responses=[_ok_build(), _ok_build(), _ok_build()], calls=[])
    seele = SeeleClient(shell, endpoint="unix:///tmp/s.sock", account="p", tier="local")

    f1 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="p",
        author="worker-1",
        theorem_name="base_lemma",
        statement="1 + 1 = 2",
        proof="rfl",
    )
    f2 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="p",
        author="worker-1",
        theorem_name="mid_lemma",
        statement="2 + 1 = 3",
        proof="rfl",
        predecessors=[f1.fact_id],
    )
    f3 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="p",
        author="worker-2",
        theorem_name="top_theorem",
        statement="3 + 1 = 4",
        proof="rfl",
        predecessors=[f2.fact_id],
        is_target=True,
    )
    assert f1.accepted and f2.accepted and f3.accepted

    # Dependent module imports predecessor module
    mid_lean = (tmp_path / f"Danus/F_{f2.fact_id}.lean").read_text(encoding="utf-8")
    assert f"import Danus.F_{f1.fact_id}" in mid_lean

    revoked = await fg.revoke(f1.fact_id, reason="superseded formulation")
    assert set(revoked) == {f1.fact_id, f2.fact_id, f3.fact_id}
    assert await fg.active_facts() == []
    assert await fg.is_revoked(f1.fact_id)
    assert (tmp_path / f"fact_graph/_revoked/{f3.fact_id}.md").is_file()

    # Submitting with a revoked predecessor is rejected before calling Seele
    calls_before = len(shell.calls)
    out_bad = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="p",
        author="worker-1",
        statement="4 + 1 = 5",
        proof="rfl",
        predecessors=[f1.fact_id],
    )
    assert out_bad.accepted is False
    assert "predecessor_revoked" in out_bad.reason
    assert len(shell.calls) == calls_before


async def test_global_memory_11_kinds_bm25_and_local_memory(tmp_path: Path) -> None:
    fs = PathFS(tmp_path)
    gm = GlobalMemory(fs)

    assert len(GLOBAL_KINDS) == 11
    for kind in GLOBAL_KINDS:
        await gm.add(
            author="main" if kind in ("master_guidance", "elaboration") else "worker-1",
            kind=kind,
            title=f"Entry for {kind}",
            body=f"Detailed mathematical note about {kind} and prime divisors.",
        )

    with pytest.raises(ValueError, match="invalid global memory kind"):
        await gm.add(author="main", kind="bogus_kind", title="x", body="y")

    hits: list[dict[str, Any]] = await gm.search("master_guidance prime divisors")
    assert hits
    assert hits[0]["kind"] == "master_guidance"

    lm1 = LocalMemory(fs, "worker-1")
    lm2 = LocalMemory(fs, "worker-2")
    await lm1.append(round_index=0, note="tried induction on n")
    await lm2.append(round_index=0, note="tried modular arithmetic")
    assert len(await lm1.tail()) == 1
    assert (await lm1.tail())[0]["note"] == "tried induction on n"
    assert (await lm2.tail())[0]["note"] == "tried modular arithmetic"
