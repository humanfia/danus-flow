"""Exercise the complete native gate independently of Scheme C availability."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from hmz.flows import ExecResult

from _core.factgraph import Fact, FactGraph
from _core.fs import PathFS
from _core.memory import GlobalMemory
from _seele.native import TOOLCHAIN, NativeTarget, solution_target, verify_native
from _seele.runtime import SeeleClient
from _workflows import research

VERSION = "Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)"
TOML = 'name = "test"\n[[lean_lib]]\nname = "Submission"\n[[lean_lib]]\nname = "Solution"\n'
CONFIG = '{"theorem_names":["goal"],"solution_module":"Solution"}'
REPORT = "'Submission.goal' depends on axioms: [propext, Classical.choice]\n'goal' does not depend on any axioms\n"


class Commands:
    """A speculative pass followed by explicitly independent native responses."""

    def __init__(self, root: Path):
        self.root = root
        self.calls = []
        self.report = REPORT
        self.version = VERSION
        self.error = ""
        self.stage = {}
        self.verdict = "pass"

    async def exec(self, argv):
        self.calls.append(argv)
        if "seele" in argv:
            return ExecResult(
                0,
                '{"status":"ok","modules":[{"name":"Solution","state":"cached"}]}',
                "",
            )
        if "seele-stock-build" in argv:
            return ExecResult(
                0,
                json.dumps(
                    {
                        "status": "ok",
                        "modules": [{"name": "Solution", "state": "built"}],
                        "scheme_c_results": {
                            mod: {
                                "status": "native_pass",
                                "stock_verified": True,
                                "nanoda_check": {"verdict": self.verdict},
                            }
                            for mod in json.loads(argv[-2])["stock_compat_modules"]
                        },
                    }
                ),
                "",
            )
        assert "danus-native" in argv
        i = argv.index("danus-native")
        stage = self.root / argv[i + 1]
        args = argv[i + 2 :]
        if not args:
            return ExecResult(0, "/stock\n" + self.version, "")
        assert args.pop(0) == "/stock"
        if args[0] == "build":
            self.stage = {
                str(p.relative_to(stage)): p.read_bytes()
                for p in stage.rglob("*")
                if p.is_file()
            }
            return ExecResult(int(bool(self.error)), "", self.error)
        assert args == ["env", "lean", "-j", "6", "DanusAxioms.lean"]
        assert (stage / "DanusAxioms.lean").read_text() == solution_target(
            CONFIG
        ).probe()
        return ExecResult(0, self.report, "")


async def workspace(root):
    fs = PathFS(root)
    for name, data in {
        "Submission.lean": "import Submission.Helpers\n",
        "Submission/Helpers.lean": "import Init\n",
        "Submission/Unused.lean": "sorry",
        "Challenge.lean": "sorry",
        "Solution.lean": "import Submission\n",
        "lakefile.toml": TOML,
        "lean-toolchain": TOOLCHAIN + "\n",
        "config.json": CONFIG,
    }.items():
        await fs.write_text(name, data)
    return fs


def client(cmd, mode="off"):
    return SeeleClient(
        cmd, tier="local", account="test", endpoint="local", stock_compat=mode
    )


@pytest.mark.parametrize("mode", ["auto", "off", "scheme_c_v3"])
async def test_positive_native_gate_cache_and_invalidation(tmp_path, mode):
    fs = await workspace(tmp_path)
    fg = FactGraph(fs)
    cmd = Commands(tmp_path)
    seele = client(cmd, mode)
    result = await fg.verify_workspace_target(seele=seele)
    assert result["ok"] and result["native_verified"]
    assert any(c[-2:] == ["build", "Solution"] for c in cmd.calls)
    assert cmd.stage["lakefile.toml"] == TOML.encode()
    assert (
        "Submission/Unused.lean" not in cmd.stage and "Challenge.lean" not in cmd.stage
    )
    calls = len(cmd.calls)
    assert (await fg.verify_workspace_target(seele=seele))["cached"]
    assert len(cmd.calls) == calls
    for path in (
        "lakefile.toml",
        "lake-manifest.json",
        "config.json",
        "Submission/Helpers.lean",
    ):
        original = await fs.read_text(path) or "{}"
        await fs.write_text(path, original + "\n")
        assert (await fg.verify_workspace_target(seele=seele))["native_verified"]
        assert len(cmd.calls) > calls
        calls = len(cmd.calls)
    await fs.write_text("lean-toolchain", "other")
    assert not (await fg.verify_workspace_target(seele=seele))["ok"]


@pytest.mark.parametrize(
    "report",
    [
        "",
        REPORT.splitlines()[0],
        REPORT + REPORT,
        REPORT.replace("propext", "sorryAx"),
        REPORT.replace("propext", "customAx"),
        REPORT.replace("does not depend on any axioms", "depends on axioms: [sorryAx]"),
    ],
)
async def test_axiom_failure_demotes_target(tmp_path, report):
    fs = await workspace(tmp_path)
    cmd = Commands(tmp_path)
    cmd.report = report
    fid = "0123456789abcdef"
    fact = Fact.from_dict({"fact_id": fid, "theorem_name": "goal", "is_target": True})
    await fs.write_text(
        FactGraph.INDEX_PATH, json.dumps({"active": {fid: fact.to_dict()}})
    )
    fg = FactGraph(fs)
    result = await fg.verify_workspace_target(seele=client(cmd))
    assert not result["ok"] and "axiom" in result["reason"]
    assert not await fg.target_facts()
    assert not list((tmp_path / ".danus").iterdir())


@pytest.mark.parametrize(
    "config",
    [
        "{}",
        "null",
        '{"theorem_names":[]}',
        '{"theorem_names":["goal"],"permitted_axioms":["sorryAx"]}',
        '{"theorem_names":["x\\n#print axioms y"]}',
    ],
)
def test_no_empty_or_injected_target(config):
    with pytest.raises(ValueError):
        solution_target(config)


async def test_version_and_missing_roots_fail_closed(tmp_path):
    fs = await workspace(tmp_path)
    cmd = Commands(tmp_path)
    cmd.version = "Lean (version 4.36.0, non-release)"
    fg = FactGraph(fs)
    assert not (await fg.verify_workspace_target(seele=client(cmd)))["ok"]
    for root in ("Submission.lean", "Solution.lean"):
        await fs.delete(root)
        assert not (await fg.verify_workspace_target(seele=client(cmd)))["ok"]


async def test_only_reachable_active_facts_materialized_on_success(tmp_path):
    fs = await workspace(tmp_path)
    cmd = Commands(tmp_path)
    fid = "0123456789abcdef"
    dead = "0000000000000000"
    await fs.write_text("Submission.lean", f"import Submission.F_{fid}\n")
    await fs.write_text(f"Danus/F_{fid}.lean", "import Init\n")
    await fs.write_text(f"Danus/F_{dead}.lean", "sorry")
    await fs.write_text(
        FactGraph.INDEX_PATH, json.dumps({"active": {fid: {}}, "revoked": {dead: {}}})
    )
    fg = FactGraph(fs)
    cmd.error = "native rejection"
    assert not (await fg.verify_workspace_target(seele=client(cmd)))["ok"]
    assert not (tmp_path / f"Submission/F_{fid}.lean").exists()
    cmd.error = ""
    assert (await fg.verify_workspace_target(seele=client(cmd)))["ok"]
    assert (tmp_path / f"Submission/F_{fid}.lean").read_bytes() == b"import Init\n"
    assert not (tmp_path / f"Submission/F_{dead}.lean").exists()
    await fs.write_text(FactGraph.INDEX_PATH, json.dumps({"revoked": {fid: {}}}))
    result = await fg.verify_workspace_target(seele=client(cmd))
    assert not result["ok"] and "revoked" in result["reason"]


@pytest.mark.parametrize("completed", [True, False])
async def test_target_flag_never_substitutes_for_verified_gate(
    tmp_path, monkeypatch, completed
):
    from contextlib import asynccontextmanager

    fs = await workspace(tmp_path)
    fid = "0123456789abcdef"
    fact = Fact.from_dict({"fact_id": fid, "theorem_name": "goal", "is_target": True})
    await fs.write_text(
        FactGraph.INDEX_PATH, json.dumps({"active": {fid: fact.to_dict()}})
    )
    cmd = Commands(tmp_path)
    cmd.error = "error: rejected"

    @asynccontextmanager
    async def open_local(*args, **kwargs):
        yield client(cmd)

    monkeypatch.setattr(research, "open_seele", open_local)
    monkeypatch.setattr(research, "EnvFS", lambda _: fs)
    monkeypatch.setattr(research, "narrow_agent_deny_paths", lambda a, _: a)
    state = {"completed": completed, "round": 1}
    kwargs = dict(
        main=None,
        worker=None,
        oracle=None,
        human=None,
        workspace=None,
        seele=None,
        seele_pool=None,
        ctx=SimpleNamespace(state=state),
        max_rounds=1,
    )
    # Even a stale flag left in the index by a failed gate cannot leak through.
    if not completed:
        monkeypatch.setattr(
            FactGraph, "verify_workspace_target", AsyncMock(return_value={"ok": False})
        )
    res = await research.run_research("task", **kwargs)
    assert res["status"] != "solved"
    assert not res["target_fact_ids"] and not state["target_fact_ids"]
    if completed:
        assert any(c[-2:] == ["build", "Solution"] for c in cmd.calls)


@pytest.mark.skipif(
    not os.getenv("DANUS_TEST_NATIVE"),
    reason="set DANUS_TEST_NATIVE=1 with Stock Lean 4.36.0",
)
async def test_real_lake_and_axiom_probe(tmp_path):
    class Shell:
        async def exec(self, argv):
            proc = subprocess.run(
                argv, cwd=tmp_path, capture_output=True, text=True, timeout=240
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)

    assert shutil.which("lake")
    fs = PathFS(tmp_path)
    await fs.write_text("stage/lakefile.toml", TOML)
    await fs.write_text("stage/lean-toolchain", TOOLCHAIN + "\n")
    await fs.write_text("stage/Submission.lean", "import Init\n")
    await fs.write_text("stage/Solution.lean", "import Submission\n")
    await verify_native(
        fs, Shell(), "stage", NativeTarget(("Solution",), ("Nat.add_comm",))
    )


async def test_drift_during_native_replay_is_not_cached(tmp_path):
    fs = await workspace(tmp_path)
    fg = FactGraph(fs)

    class Changing(Commands):
        async def exec(self, argv):
            if argv[-2:] == ["build", "Solution"]:
                await fs.write_text(
                    "Submission/Helpers.lean", "-- changed during build\n"
                )
            return await super().exec(argv)

    result = await fg.verify_workspace_target(seele=client(Changing(tmp_path)))
    assert not result["ok"] and "input changed" in result["reason"]


@pytest.mark.skipif(not os.getenv("DANUS_TEST_PAPER"), reason="requires PaperLean")
async def test_same_version_paperlean_cannot_satisfy_stock_gate(tmp_path, monkeypatch):
    paper = Path(os.environ["DANUS_TEST_PAPER"])
    monkeypatch.setenv("PATH", str(paper.parent) + os.pathsep + os.environ["PATH"])
    fs = PathFS(tmp_path)
    await fs.write_text("stage/lean-toolchain", TOOLCHAIN + "\n")

    class Shell:
        async def exec(self, argv):
            proc = subprocess.run(
                argv, cwd=tmp_path, capture_output=True, text=True, timeout=200
            )
            return ExecResult(proc.returncode, proc.stdout, proc.stderr)

    with pytest.raises(ValueError, match="unexpected Stock Lean toolchain bytes"):
        await verify_native(fs, Shell(), "stage", solution_target(CONFIG))


@pytest.mark.parametrize("mode", ["off", "scheme_c_v3"])
async def test_rejected_native_build_blocks_target_admission(tmp_path, mode):
    fs = await workspace(tmp_path)
    fg = FactGraph(fs)
    cmd = Commands(tmp_path)
    cmd.error = "error: native target failure"
    rejected = await fg.submit(
        seele=client(cmd, mode),
        global_memory=GlobalMemory(fs),
        problem_id="proj",
        author="worker-1",
        theorem_name="goal",
        statement="goal",
        proof="opaque",
        lean_code="import Init",
        is_target=True,
    )
    assert not rejected.accepted and "native target failure" in rejected.reason
    assert not await fg.target_facts()
    assert not (tmp_path / rejected.lean_path).exists()


@pytest.mark.parametrize("mutation", ["danus", "stage", "revoke"])
async def test_projection_race_cannot_publish(tmp_path, mutation):
    fs = await workspace(tmp_path)
    fid = "0123456789abcdef"
    await fs.write_text("Submission.lean", f"import Submission.F_{fid}\n")
    await fs.write_text(f"Danus/F_{fid}.lean", "import Init\n")
    await fs.write_text(FactGraph.INDEX_PATH, json.dumps({"active": {fid: {}}}))

    class Changing(Commands):
        async def exec(self, argv):
            if argv[-2:] == ["build", "Solution"]:
                stage = argv[argv.index("danus-native") + 1]
                if mutation == "danus":
                    await fs.write_text(f"Danus/F_{fid}.lean", "-- changed\n")
                elif mutation == "stage":
                    await fs.write_text(f"{stage}/Submission.lean", "-- changed\n")
                else:
                    await fs.write_text(
                        FactGraph.INDEX_PATH, json.dumps({"revoked": {fid: {}}})
                    )
            return await super().exec(argv)

    shell = Changing(tmp_path)
    graph = FactGraph(fs, native_shell=shell)
    result = await graph.verify_workspace_target(seele=client(Commands(tmp_path)))
    assert not result["ok"] and "during verification" in result["reason"]
    assert shell.calls
    assert await fs.read_text(f"Submission/F_{fid}.lean") is None


async def test_single_module_probe_never_publishes(tmp_path):
    fs = await workspace(tmp_path)
    cmd = Commands(tmp_path)
    fid = "0123456789abcdef"
    await fs.write_text(FactGraph.INDEX_PATH, json.dumps({"active": {fid: {}}}))
    graph = FactGraph(fs)
    for name in (fid, "bad"):
        await fs.write_text(f"Danus/F_{name}.lean", "import Init\n")
        result = await graph.verify_workspace_module(
            seele=client(cmd), target=f"Submission.F_{name}"
        )
        assert result["ok"] is (name == fid)
        assert await fs.read_text(f"Submission/F_{name}.lean") is None


@pytest.mark.parametrize("verdict", ["", "skipped", "fail"])
async def test_target_requires_affirmative_nanoda_evidence(tmp_path, verdict):
    fs = await workspace(tmp_path)
    cmd = Commands(tmp_path)
    cmd.verdict = verdict
    fg = FactGraph(fs)
    result = await fg.verify_workspace_target(seele=client(cmd))
    assert not result["ok"] and "nanoda" in result["reason"].lower()
    assert not any("danus-native" in call for call in cmd.calls)
    assert fg._last_verified_target_digest is None


async def test_empty_compatibility_result_cannot_certify_target(tmp_path):
    fs = await workspace(tmp_path)

    class Legacy(Commands):
        async def exec(self, argv):
            assert "seele-stock-build" in argv
            assert json.loads(argv[-2])["check_nanoda"]
            return ExecResult(0, '{"status":"ok","modules":[]}', "")

    fg = FactGraph(fs)
    result = await fg.verify_workspace_target(seele=client(Legacy(tmp_path)))
    assert not result["ok"] and "NanoDa" in result["reason"]


async def test_missing_export_cache_requires_matching_live_source(tmp_path):
    fs = await workspace(tmp_path)
    fg = FactGraph(fs)
    fid = "0123456789abcdef"
    path = f"Danus/F_{fid}.lean"
    mod = f"Submission.F_{fid}"
    original = "import Init\r\n"
    await fs.write_text(path, original)
    fg._lean_source_cache[fid] = original

    async def resolve():
        return await fg._resolve_workspace_module(
            mod, pkg_src_dir="src", lib_src_dirs={"Submission": "lib"}
        )

    export = f"src/lib/Submission/F_{fid}.lean"
    assert await resolve() == (export, original, True)
    assert fg._lean_source_cache[fid] is original
    current = "import Init\n"
    await fs.write_text(path, current)
    assert await resolve() == (export, current, True)
    assert fid not in fg._lean_source_cache
    fg._lean_source_cache[fid] = current
    await fs.delete(path)
    assert await resolve() is None
    assert fid not in fg._lean_source_cache


async def test_projection_in_source_directory_requires_full_checks(tmp_path):
    fs = await workspace(tmp_path)
    fg = FactGraph(fs)
    fid = "0123456789abcdef"
    src = "import Init\r\n"
    await fs.write_text(FactGraph.INDEX_PATH, json.dumps({"active": {fid: {}}}))
    await fs.write_text("lakefile.toml", 'srcDir = "src"\n' + TOML)
    for root in ("Submission.lean", "Solution.lean"):
        await fs.delete(root)
    await fs.write_text("src/Submission.lean", f"import Submission.F_{fid}\n")
    await fs.write_text("src/Solution.lean", "import Submission\n")
    await fs.write_text(f"Danus/F_{fid}.lean", src)
    export = f"Submission/F_{fid}.lean"
    cmd = Commands(tmp_path)
    seele = client(cmd)
    assert (await fg.verify_workspace_module(seele=seele, target="Submission.lean"))[
        "ok"
    ]
    assert await fs.read_text("src/" + export) is None
    assert (await fg.verify_workspace_target(seele=seele))["ok"]
    assert await fs.read_text("src/" + export) == src
    assert await fs.read_text(export) is None


@pytest.mark.parametrize(
    "header", ["import Submission..Bad", "import Init\n/- unfinished"]
)
async def test_invalid_import_header_is_logged_as_a_rejection(tmp_path, header):
    fs = await workspace(tmp_path)
    gm = GlobalMemory(fs)
    result = await FactGraph(fs).submit(
        seele=client(Commands(tmp_path)),
        global_memory=gm,
        problem_id="test",
        author="worker",
        statement="True",
        proof="trivial",
        lean_code=header,
    )
    assert not result.accepted
    assert not (tmp_path / result.lean_path).exists()
    assert not list((tmp_path / ".danus").iterdir())
    assert len(await gm.latest(kind="verification", limit=1)) == 1
