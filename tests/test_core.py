"""Unit tests for FactGraph DAG, content addressing, cascade revocation, and two-tier Memory."""

from __future__ import annotations

import asyncio
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from hmz.flows import ExecResult

from _core.bm25 import BM25Index, bm25_scores, tokenize
from _core.factgraph import Fact, FactGraph, compute_fact_id, render_lean_module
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
            if "seele-stock-build" in argv:
                opts = json.loads(argv[-2])
                assert opts["check_nanoda"]
                results = {
                    mod: {
                        "status": "native_pass",
                        "stock_verified": True,
                        "nanoda_check": {"verdict": "pass"},
                    }
                    for mod in opts["stock_compat_modules"]
                }
                return ExecResult(
                    0, json.dumps({"status": "ok", "scheme_c_results": results}), ""
                )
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
    assert not (tmp_path / f"Danus/F_{out_sorry.fact_id}.lean").exists()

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


@pytest.mark.usefixtures("fake_native")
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
    assert not (tmp_path / f"Danus/F_{f1.fact_id}.lean").exists()
    assert not (tmp_path / f"Danus/F_{f2.fact_id}.lean").exists()
    assert not (tmp_path / f"Danus/F_{f3.fact_id}.lean").exists()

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


async def test_fact_submit_directory_staging_with_lakefile_and_challengedeps(
    tmp_path: Path,
) -> None:
    fs = PathFS(tmp_path)
    fg = FactGraph(fs)
    gm = GlobalMemory(fs)

    # Seed workspace with Lake config, sound ChallengeDeps.lean, and sorry-bearing Challenge.lean
    await fs.write_text("lean-toolchain", "leanprover/lean4:v4.36.0\n")
    await fs.write_text(
        "lake-manifest.json",
        json.dumps(
            {
                "version": "1.1.0",
                "packages": [{"type": "git", "name": "mathlib", "rev": "deadbeef"}],
            }
        ),
    )
    await fs.write_text(
        "lakefile.toml",
        "\n".join(
            [
                'name = "sample_task"',
                'defaultTargets = ["Challenge", "Solution", "Submission"]',
                "",
                "[leanOptions]",
                "autoImplicit = false",
                "",
                "[[require]]",
                'name = "mathlib"',
                'git = "https://github.com/leanprover-community/mathlib4.git"',
                'rev = "deadbeef"',
                "",
                "[[lean_lib]]",
                'name = "ChallengeDeps"',
                "",
                "[[lean_lib]]",
                'name = "Challenge"',
                "",
            ]
        ),
    )
    await fs.write_text(
        "ChallengeDeps.lean",
        "import Mathlib\n\ndef sample_helper : Nat := 42\n",
    )
    await fs.write_text(
        "Challenge.lean",
        "import Mathlib\nimport ChallengeDeps\ntheorem target_thm : False := by sorry\n",
    )

    observed_stages: list[dict[str, Any]] = []

    class _InspectingShell:
        async def exec(
            self,
            argv: list[str],
            *,
            timeout: float = 0,
            check: bool = False,
        ) -> ExecResult:
            target = argv[-1]
            stage_root = tmp_path / target
            staged_rel = sorted(
                p.relative_to(stage_root).as_posix()
                for p in stage_root.rglob("*")
                if p.is_file()
            )
            parsed_lake = tomllib.loads(
                (stage_root / "lakefile.toml").read_text(encoding="utf-8")
            )
            observed_stages.append(
                {
                    "target": target,
                    "files": staged_rel,
                    "lake": parsed_lake,
                    "danus_sources": {
                        rel: (stage_root / rel).read_text(encoding="utf-8")
                        for rel in staged_rel
                        if rel.startswith("Danus/")
                    },
                }
            )
            return _ok_build()

    seele = SeeleClient(
        _InspectingShell(),
        endpoint="unix:///tmp/s.sock",
        account="sample",
        tier="local",
    )

    f1 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="sample",
        author="w1",
        theorem_name="step_one",
        statement="1 + 1 = 2",
        proof="rfl",
    )
    assert f1.accepted is True

    f2 = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="sample",
        author="w2",
        theorem_name="step_two",
        statement="sample_helper = 42",
        proof="rfl",
        predecessors=[f1.fact_id],
        lean_code="import Mathlib\nimport ChallengeDeps\n\ntheorem step_two : sample_helper = 42 := rfl",
    )
    assert f2.accepted is True

    assert len(observed_stages) == 2
    stage2 = observed_stages[1]
    assert stage2["target"].startswith(".danus/stage_")
    assert f"Danus/F_{f1.fact_id}.lean" in stage2["files"]
    assert f"Danus/F_{f2.fact_id}.lean" in stage2["files"]
    assert "ChallengeDeps.lean" in stage2["files"]
    assert "Challenge.lean" not in stage2["files"]
    assert stage2["lake"]["defaultTargets"] == ["Danus"]
    lib_names = [lib["name"] for lib in stage2["lake"]["lean_lib"]]
    assert "ChallengeDeps" in lib_names
    assert "Danus" in lib_names
    assert (
        f"import Danus.F_{f1.fact_id}"
        in stage2["danus_sources"][f"Danus/F_{f2.fact_id}.lean"]
    )
    # Ephemeral stage dirs are cleaned up after build
    assert list((tmp_path / ".danus").glob("stage_*")) == []


async def test_concurrent_fact_submit_and_global_memory_race_safety(
    tmp_path: Path,
) -> None:
    base_fs = PathFS(tmp_path)

    class _SlowInterleavingFS:
        async def read_text(self, rel_path: str) -> str | None:
            val = await base_fs.read_text(rel_path)
            await asyncio.sleep(0.003)
            return val

        async def write_text(self, rel_path: str, content: str) -> None:
            await asyncio.sleep(0.003)
            await base_fs.write_text(rel_path, content)

        async def delete(self, rel_path: str) -> None:
            await base_fs.delete(rel_path)

    fs = _SlowInterleavingFS()
    fg = FactGraph(fs)
    gm = GlobalMemory(fs)
    shell = _StubShell(responses=[], calls=[])
    seele = SeeleClient(
        shell, endpoint="unix:///tmp/s.sock", account="race", tier="local"
    )

    async def _worker_job(idx: int) -> str:
        await gm.add(
            author=f"worker-{idx}",
            kind="direction",
            title=f"Note {idx}",
            body=f"Concurrent exploration {idx}",
        )
        out = await fg.submit(
            seele=seele,
            global_memory=gm,
            problem_id="race",
            author=f"worker-{idx}",
            theorem_name=f"thm_{idx}",
            statement=f"{idx} + 0 = {idx}",
            proof="simp",
        )
        assert out.accepted is True
        return out.fact_id

    fact_ids = await asyncio.gather(*(_worker_job(i) for i in range(12)))
    active = await fg.active_facts()
    assert {f.fact_id for f in active} == set(fact_ids)
    entries = await gm.all_entries()
    # 12 explicit direction entries + 12 verification entries = 24 total
    assert len(entries) == 24


async def test_factgraph_scaling_4500_facts_deep_dag_and_cached_bm25(
    tmp_path: Path,
) -> None:
    fs = PathFS(tmp_path)
    # Build 4,500 facts with a 1,200-deep linear chain (exceeds Python recursion limit)
    facts: list[Fact] = []
    for i in range(4500):
        preds = [f"{i - 1:016x}"] if 0 < i < 1200 else []
        facts.append(
            Fact(
                fact_id=f"{i:016x}",
                problem_id="scale_proj",
                author="worker-1",
                theorem_name=f"scale_lemma_{i}",
                predecessors=tuple(preds),
                statement=f"∀ x : Nat, x + {i} = {i} + x",
                proof="intro x; omega",
                lean_module=f"Danus.F_{i:016x}",
                lean_path=f"Danus/F_{i:016x}.lean",
                intuition="commutativity of addition" if i == 4321 else "",
                is_target=(i == 1199),
                created_utc=f"2026-12-25T00:{(i // 60) % 60:02d}:{i % 60:02d}Z",
            )
        )

    await fs.write_text(
        FactGraph.INDEX_PATH,
        json.dumps(
            {
                "active": {f.fact_id: f.to_dict() for f in facts},
                "revoked": {},
                "glossary": {},
            }
        ),
    )
    fg = FactGraph(fs)

    # Iterative topological closure handles 1,200-deep chain without RecursionError
    chain_closure = await fg.topological_closure(root_ids=[f"{1199:016x}"])
    assert [f.fact_id for f in chain_closure] == [f"{i:016x}" for i in range(1200)]

    full_closure = await fg.topological_closure()
    assert len(full_closure) == 4500

    # O(V + E) descendants across 1,200-node chain
    desc = await fg.descendants(f"{0:016x}")
    assert len(desc) == 1199
    assert desc[-1] == f"{1199:016x}"

    # BM25Index matches reference bm25_scores and serves cached FactGraph searches
    sample_docs = [tokenize(f.statement + " " + f.intuition) for f in facts[:200]]
    idx = BM25Index.from_docs(sample_docs)
    assert idx.score_all("commutativity Nat 42") == pytest.approx(
        bm25_scores("commutativity Nat 42", sample_docs)
    )

    hits1 = await fg.search("commutativity scale_lemma_4321", limit=5)
    hits2 = await fg.search("commutativity scale_lemma_4321", limit=5)
    assert hits1 == hits2
    assert hits1[0]["fact_id"] == f"{4321:016x}"


async def test_fact_submit_blocks_excluded_imports_unsound_constructs_and_leading_comments(
    tmp_path: Path,
) -> None:
    # 1. Leading doc/line comments before `import Mathlib` keep imports at top level
    rendered = render_lean_module(
        fact_id="0123456789abcdef",
        theorem_name="doc_header_lemma",
        predecessors=["fedcba9876543210"],
        statement="1 = 1",
        proof="rfl",
        lean_code=(
            "/-!\n# Header comment\n-/\n"
            "-- single line comment\n"
            "import Mathlib\n\n"
            "theorem doc_header_lemma : 1 = 1 := rfl\n"
        ),
    )
    assert "namespace Danus.F_" not in rendered
    assert "import Danus.F_fedcba9876543210" in rendered
    assert rendered.index("import Danus.F_fedcba9876543210") < rendered.index(
        "theorem doc_header_lemma"
    )

    # 2. Staging preserves allowNonModules & srcDir and blocks Challenge / Submission / unsound constructs
    fs = PathFS(tmp_path)
    fg = FactGraph(fs)
    gm = GlobalMemory(fs)
    await fs.write_text("lean-toolchain", "leanprover/lean4:v4.36.0\n")
    await fs.write_text(
        "lake-manifest.json",
        json.dumps({"version": "1.1.0", "packages": []}),
    )
    await fs.write_text(
        "lakefile.toml",
        "\n".join(
            [
                'name = "bench_pkg"',
                'defaultTargets = ["Challenge", "Submission"]',
                "allowNonModules = true",
                "",
                "[[lean_lib]]",
                'name = "ChallengeDeps"',
                'srcDir = "src"',
                "",
                "[[lean_lib]]",
                'name = "Challenge"',
                "",
                "[[lean_lib]]",
                'name = "Submission"',
                "",
            ]
        ),
    )
    await fs.write_text(
        "src/ChallengeDeps.lean", "import Mathlib\ndef cdep : Nat := 1\n"
    )
    await fs.write_text("Challenge.lean", "theorem cheat_target : False := by sorry\n")
    await fs.write_text(
        "Submission/BadHelper.lean", "lemma sub_sorry : False := by sorry\n"
    )

    seen_stage_files: list[list[str]] = []
    seen_lakefiles: list[dict[str, Any]] = []

    class _StageCheckShell:
        async def exec(self, argv: list[str], **_kw: Any) -> ExecResult:
            stage_root = tmp_path / argv[-1]
            files = sorted(
                p.relative_to(stage_root).as_posix()
                for p in stage_root.rglob("*")
                if p.is_file()
            )
            seen_stage_files.append(files)
            seen_lakefiles.append(
                tomllib.loads(
                    (stage_root / "lakefile.toml").read_text(encoding="utf-8")
                )
            )
            return _ok_build()

    seele = SeeleClient(
        _StageCheckShell(),  # type: ignore[arg-type]
        endpoint="unix:///tmp/s.sock",
        account="guard_proj",
        tier="local",
    )

    # Attempt to import Challenge or Submission in lean_code: never staged, rejected post-build
    bad_imp = await fg.submit(
        seele=seele,
        global_memory=gm,
        problem_id="guard_proj",
        author="w1",
        statement="False",
        proof="exact cheat_target",
        lean_code=(
            "import Mathlib\nimport Challenge\nimport Submission.BadHelper\n"
            "theorem t : False := cheat_target"
        ),
    )
    assert bad_imp.accepted is False
    assert "excluded module" in bad_imp.reason
    assert "Challenge.lean" not in seen_stage_files[-1]
    assert "Submission/BadHelper.lean" not in seen_stage_files[-1]
    assert "src/ChallengeDeps.lean" in seen_stage_files[-1]
    assert seen_lakefiles[-1]["allowNonModules"] is True

    # Attempt to sneak `axiom` or `native_decide` when seele build returns ok with no warnings
    for bad_code, token in (
        ("import Mathlib\naxiom my_ax : False\ntheorem t : False := my_ax", "axiom"),
        ("import Mathlib\ntheorem t : 2 + 2 = 4 := by native_decide", "native_decide"),
        (
            "import Mathlib\n@[implemented_by id] def bad (n : Nat) : Nat := n",
            "implemented_by",
        ),
    ):
        res = await fg.submit(
            seele=seele,
            global_memory=gm,
            problem_id="guard_proj",
            author="w1",
            statement=f"unsound_{token}",
            proof="trivial",
            lean_code=bad_code,
        )
        assert res.accepted is False
        assert token in res.reason


async def test_global_memory_append_cache_and_exclude_kinds(tmp_path: Path) -> None:
    fs = PathFS(tmp_path)
    gm = GlobalMemory(fs)

    await gm.add(
        author="worker-1",
        kind="obstacle",
        title=" Torsion obstruction",
        body="Exact sequence fails to split over non-reduced base.",
    )
    for idx in range(250):
        await gm.add(
            author="worker-1",
            kind="verification",
            title=f"fact_submit accepted ({idx:016x})",
            body="Seele verified lemma.",
            status="verified",
        )

    all_verif_tail = await gm.latest(limit=5)
    assert all(e.kind == "verification" for e in all_verif_tail)

    high_signal = await gm.latest(exclude_kinds=("verification",), limit=5)
    assert len(high_signal) == 1
    assert high_signal[0].kind == "obstacle"

    hits = await gm.search("torsion obstruction non-reduced", limit=3)
    assert hits and hits[0]["kind"] == "obstacle"


def test_staged_danus_preserves_package_and_library_limits():
    from _core.factgraph import _render_staged_lakefile

    package = {"maxHeartbeats": 12345, "synthInstance.maxHeartbeats": 4567}
    library = {
        "name": "Danus",
        "leanOptions": {"maxHeartbeats": 9876, "synthInstance.maxHeartbeats": 1234},
        "moreLeanArgs": ["-DautoImplicit=false"],
        "weakLeanArgs": ["-Dpp.universes=true"],
    }
    staged = _render_staged_lakefile(
        {"leanOptions": package, "lean_lib": [library]}, {"Danus"}, set()
    )
    parsed = tomllib.loads(staged)
    assert parsed["leanOptions"] == package
    assert parsed["lean_lib"] == [{**library, "globs": ["Danus.+"]}]
