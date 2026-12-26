"""Core-only synthetic inputs. Native checks opt in with real compiler paths."""

import json
import os
import sys

import pytest

from _seele import stock_adapter as adapter
from _seele.stock_adapter_passes.pass_kernel_dag.driver import guard_helper_scope


def test_opt_in_requires_explicit_switch_and_compiler(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_LEAN", "absent-paper-executable")
    args = [str(tmp_path / "src"), str(tmp_path / "dst"), "--stock", sys.executable]
    assert adapter.parse_args(args).paper is None
    monkeypatch.delenv("PAPER_LEAN")
    with pytest.raises(adapter.Rejected, match="requires"):
        adapter.parse_args([*args, "--adapt"])


def test_untrusted_compiler_rejected(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    (src / "Trial.lean").write_text("def value := 2\n")
    dst = tmp_path / "dst"
    assert adapter.main([str(src), str(dst), "--stock", sys.executable]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err
    assert not dst.exists()


def test_attributed_timeout_only():
    text = "(deterministic) timeout at `whnf`, maximum number of heartbeats (200000) has been reached"

    def row(level, data):
        return json.dumps(
            {"severity": level, "data": data, "pos": {"line": 7, "column": 3}}
        )

    raw = "\n".join(
        [
            "noise",
            row("warning", text),
            row("error", "type mismatch"),
            row("error", text),
        ]
    ).encode()
    assert adapter.timeouts(adapter.messages(raw)) == [
        {"line": 7, "column": 3, "phase": "whnf"}
    ]


@pytest.mark.parametrize("name", ["maxHeartbeats", "synthInstance.maxHeartbeats"])
def test_option_guards(name):
    directive = f"set_option {name} 12345\n".encode()
    src = directive + b"theorem test : True := by trivial\n"
    adapter.guard_options(src, src + b"\n")
    for invalid in (
        src,
        src.replace(directive, b""),
        src.replace(b"12345", b"0"),
        src + directive,
    ):
        with pytest.raises(adapter.Rejected):
            adapter.guard_options(src, invalid)


@pytest.mark.parametrize("name", ["maxHeartbeats", "synthInstance.maxHeartbeats"])
def test_helpers_cannot_escape_scoped_options(name):
    decl = b"theorem exampleFact : True := "
    prefix = f"set_option {name} 12345 in\n".encode() + decl
    guard_helper_scope(decl, "helper")
    guard_helper_scope(prefix, "")
    with pytest.raises(ValueError, match="scoped options"):
        guard_helper_scope(prefix, "helper")


def test_ordinary_declarations_and_axioms_preserved():
    sig = {
        "kind": "thm",
        "private": False,
        "levels": [],
        "type_sha256": "first",
        "axioms": [],
    }
    original = {"test": sig}
    adapter.compare(original, {**original, "helper": dict(sig, private=True)})
    for altered in (
        {},
        {"new": sig, **original},
        {"test": dict(sig, axioms=["propext"])},
        {"test": dict(sig, type_sha256="second")},
    ):
        with pytest.raises(adapter.Rejected):
            adapter.compare(original, altered)


def test_incomplete_or_unsafe_reports(tmp_path):
    report = tmp_path / "report"
    end = {"kind": "module", "module": "Test"}
    for rows in (
        [],
        [end, end],
        [
            {"kind": "thm", "module": "Test", "name": "claim", "axioms": ["sorryAx"]},
            end,
        ],
    ):
        report.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(adapter.Rejected):
            adapter.signatures(report, ["Test"], audit=True)


def test_safe_publication(tmp_path):
    src, dst, work = [tmp_path / n for n in ("src", "dst", "work")]
    src.mkdir()
    p = src / "Test.lean"
    data = "-- λ   \r\ntheorem clean : True := by trivial\r\n".encode()
    p.write_bytes(data)
    files = adapter.io.inventory(src)
    with pytest.raises(ValueError, match="disjoint"):
        adapter.io.fresh_paths(src, src / "nested", work)
    adapter.io.publish(src, dst, files, {})
    assert (dst / p.name).read_bytes() == data
    with pytest.raises(ValueError, match="empty"):
        adapter.io.fresh_paths(src, dst, work)
    p.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="changed"):
        adapter.io.publish(src, work, files, {})
    assert not work.exists()


@pytest.fixture
def native(tmp_path):
    if not os.getenv("STOCK_LEAN"):
        pytest.skip("Set STOCK_LEAN to run native checks")
    src = tmp_path / "src"
    src.mkdir()
    return src, tmp_path / "dst", tmp_path / "dst.work"


@pytest.mark.parametrize(
    ("snippet", "reason"),
    [
        ("theorem missing : True := by sorry", "Forbidden incomplete"),
        ("private axiom hidden : False", "Verifier rejected"),
        ("theorem invalid : True := (3 : Nat)", "without deterministic timeout"),
    ],
)
def test_native_rejection(native, snippet, reason, capsys):
    src, dst, work = native
    file = src / "Trial.lean"
    file.write_text(snippet + "\n")
    assert adapter.main([str(src), str(dst)]) == 1
    captured = capsys.readouterr()
    assert reason in captured.out + captured.err
    assert not dst.exists()
    assert not (work / "logs/Trial/paper.jsonl").exists()
    assert file.read_text() == snippet + "\n"


def test_native_preserves_bytes_and_dependencies(native):
    src, dst, work = native
    files = {
        "Seed.lean": "-- λ   \r\ndef seed := 2\r\n".encode(),
        "Trial.lean": b"import Seed\ntheorem eq_seed : seed = 2 := rfl\n",
        "lakefile.toml": b'name = "trial"\n[leanOptions]\nmaxHeartbeats = 200000\n"synthInstance.maxHeartbeats" = 20000\n',
        "notes.txt": b"keep  \r\n",
    }
    for name, data in files.items():
        (src / name).write_bytes(data)
    assert adapter.main([str(src), str(dst)]) == 0
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == files
    manifest = json.loads((work / "adaptation_manifest.json").read_bytes())
    assert manifest["changed"] == []
    assert manifest["source_sha256"] == manifest["output_sha256"]
    assert manifest["stock_modules"] == 2
    assert set(manifest["compilers"]) == {"stock"}
    setup = json.loads((work / "logs/Trial/module.setup.json").read_bytes())
    assert setup["options"] == {
        "maxHeartbeats": 200000,
        "synthInstance.maxHeartbeats": 20000,
    }


# The two branching instances make typeclass search expensive on the pinned compiler.
SYNTH = """\
namespace Orchard
class Bloom (n : Nat) : Prop where
  live : True

instance start : Bloom 0 := ⟨True.intro⟩
instance next {n : Nat} [Bloom n] : Bloom (Nat.succ n) := ⟨True.intro⟩

class Hidden (n : Nat) (a : Type u) : Prop where
  live : True

instance left {n : Nat} {a : Type u} [Hidden n (Option a)] : Hidden (Nat.succ n) a := ⟨True.intro⟩
instance right {n : Nat} {a : Type u} [Hidden n (List a)] : Hidden (Nat.succ n) a := ⟨True.intro⟩
instance alternative {n : Nat} [Hidden n Nat] : Bloom n := ⟨True.intro⟩
instance alternate {n : Nat} [Hidden n Bool] : Bloom (Nat.succ (Nat.succ (Nat.succ (Nat.succ n)))) := ⟨True.intro⟩

theorem flowering : Bloom 12 := by infer_instance
end Orchard
"""


def test_native_timeout_stays_off_by_default(native, capsys):
    src, dst, work = native
    (src / "Trial.lean").write_text(SYNTH, encoding="utf-8")
    assert adapter.main([str(src), str(dst)]) == 1
    assert "Adaptation disabled" in capsys.readouterr().out
    assert not dst.exists()
    assert not (work / "logs/Trial/paper.jsonl").exists()


def test_native_synthesis(native):
    if not os.getenv("PAPER_LEAN"):
        pytest.skip("Set PAPER_LEAN to run adaptation")
    src, dst, work = native
    original = SYNTH.encode()
    file = src / "Trial.lean"
    file.write_bytes(original)
    assert adapter.main([str(src), str(dst), "--adapt"]) == 0
    assert file.read_bytes() == original
    assert (dst / file.name).read_bytes() != original
    manifest = json.loads((work / "adaptation_manifest.json").read_bytes())
    row = manifest["files"][file.name]
    assert manifest["changed"] == [file.name]
    assert manifest["axiom_audit"] == "passed"
    assert row["transform"] == "synth"
    assert row["original_stock_rc"] == 1 and row["stock_rc"] == row["paper_rc"] == 0
    assert row["axioms_equal"] and row["public_declarations"] > 0
