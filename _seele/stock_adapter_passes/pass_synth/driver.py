"""Diagnostic-directed Lean instance reification. The adapter checks all candidates."""

import hashlib
import json
import os
import re
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent


def choose(site, hits):
    """Rank class matches against resolved goals, ignoring Stock output metavariables."""
    target = " ".join(site["target"].split())
    known = target.split("?m.", 1)[0].strip()
    values = {}
    for hit in hits:
        for pin in hit["pins"]:
            goal = pin["goal"]
            value = pin["value"]
            if any(x in goal + value for x in ("✝", "⋯", "?m.", "?_", "\n")):
                continue
            name = re.escape(pin["cls"].split(".")[-1])
            if not re.search(r"(?<![\w'])" + name + r"(?![\w'])", target):
                continue
            if not (goal == target or ("?m." in target and goal.startswith(known))):
                continue
            key = (len(pin["path"]), tuple(pin["path"]), goal, value)
            values[key] = pin
    if not values:
        raise ValueError("no resolved implicit argument at diagnostic site")
    return values[min(values)]


def diagnostic_sites(raw, diagnostics):
    """Convert 1-based line, 0-based codepoint columns to Lean's LF byte ranges."""
    lines = raw.decode().replace("\r\n", "\n").split("\n")
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode()) + 1)

    def offset(pos):
        index, col = pos["line"] - 1, pos["column"]
        if not (0 <= index < len(lines) and 0 <= col <= len(lines[index])):
            raise ValueError("invalid diagnostic position")
        return offsets[index] + len(lines[index][:col].encode())

    sites = {}
    for row in diagnostics:
        if row.get("severity") != "error":
            continue
        msg = row["data"]
        before, mark, _ = msg.partition("(deterministic) timeout at `typeclass`")
        if not mark or not before.startswith("failed to synthesize\n"):
            continue
        target = " ".join(before.split("\n", 1)[1].split())
        start, stop = offset(row["pos"]), offset(row["endPos"])
        if not target or start >= stop:
            raise ValueError("invalid synthesis diagnostic")
        sites[start, stop, target] = {"start": start, "stop": stop, "target": target}
    if not sites:
        raise ValueError("no deterministic synthesis timeouts")
    return [sites[k] for k in sorted(sites)]


def generate(raw, sites, results, *, slice_rw=False):
    """Splice at original AST offsets only. Keep untouched bytes, including CRLF."""
    removed = [m.start() - i for i, m in enumerate(re.finditer(b"\r\n", raw))]

    def original(pos):
        return pos + bisect_left(removed, pos)

    edits = {}
    for site, hits in zip(sites, results, strict=True):
        pin = choose(site, hits)
        anchors = [
            h
            for h in hits
            if h["kind"].startswith("Lean.Parser.Tactic.")
            and not h["kind"].startswith("Lean.Parser.Tactic.tacticSeq")
        ]
        if not anchors:
            anchors = [h for h in hits if h["kind"] == "term"]
        if not anchors:
            raise ValueError("no original tactic or term anchor")
        anchor = min(anchors, key=lambda h: h["stop"] - h["start"])
        start, stop = original(anchor["start"]), original(anchor["stop"])
        if not 0 <= start < stop <= len(raw):
            raise ValueError("invalid syntax span")
        binding = f"letI : {pin['goal']} := {pin['value']}".encode()
        edits.setdefault((start, stop), (anchor, {}))[1][binding] = pin

    result = raw
    end = len(raw)
    for (start, stop), (anchor, pins) in sorted(edits.items(), reverse=True):
        if stop > end:
            raise ValueError("overlapping anchors")
        body = raw[start:stop]
        if anchor["kind"] == "term":
            replacement = b"(" + b"; ".join([*pins, body]) + b")"
        else:
            line = raw.rfind(b"\n", 0, start) + 1
            indent = raw[line:start]
            nl = b"\r\n" if raw[max(line - 2, 0) : line] == b"\r\n" else b"\n"
            sep = nl + indent if not indent.strip() else b"; "
            # Only split plain rw. Keep comments/trivia intact on the primary
            # path. Intermediate steps must not try automatic reflexivity.
            rs = anchor["rules"]
            if slice_rw and len(rs) > 1 and b"--" not in body and b"/-" not in body:
                steps = [raw[original(a) : original(b)] for a, b in rs]
                body = sep.join(
                    [
                        *(b"rewrite [" + x + b"]" for x in steps[:-1]),
                        b"rw [" + steps[-1] + b"]",
                    ]
                )
            replacement = sep.join([*pins, body])
        result = result[:start] + replacement + result[stop:]
        end = start
    return result


def main(request):
    source = Path(request["source"])
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != request["sha256"]:
        raise ValueError("source hash mismatch")
    work = Path(request["work"])
    output = Path(request["output"])
    if output.resolve() == source.resolve() or output.exists():
        raise ValueError("expected a new scratch output file")
    setup = Path(request["setup"])
    conf = json.loads(setup.read_bytes())
    if request["jobs"] < 1 or request["module"] != conf["name"]:
        raise ValueError("unexpected module or job configuration")
    sites = diagnostic_sites(raw, request["diagnostics"])
    positions = work / "sites.json"
    report = work / "instances.json"
    if report.exists():
        raise ValueError("expected fresh work directory")
    positions.write_text(json.dumps(sites, ensure_ascii=False), encoding="utf-8")
    paper = Path(request["paper"])
    env = dict(
        os.environ,
        LEAN_PATH=request["lean_path"],
        LEAN_SYSROOT=subprocess.check_output(
            [paper, "--print-prefix"], text=True
        ).strip(),
    )
    cmd = [str(paper), "-j", str(request["jobs"])]
    # Reuse only PaperLean core artifacts if already supplied by the caller.
    arts = {
        k: v
        for k, v in conf.get("importArts", {}).items()
        if k.split(".")[0] in {"Init", "Lean", "Std"}
    }
    if "Lean" in arts:
        helper = work / "helper.setup.json"
        helper.write_text(
            json.dumps(
                {
                    "name": "Reify",
                    "isModule": False,
                    "options": {},
                    "plugins": [],
                    "dynlibs": [],
                    "importArts": arts,
                }
            )
        )
        cmd.extend(["--setup", str(helper)])
    cmd.extend(
        [
            "--run",
            str(HERE / "Reify.lean"),
            str(source),
            str(setup),
            str(positions),
            str(report),
        ]
    )
    subprocess.run(cmd, env=env, check=True)
    results = json.loads(report.read_bytes())
    candidate = generate(raw, sites, results)
    alternate = generate(raw, sites, results, slice_rw=True)
    if candidate == raw or source.read_bytes() != raw:
        raise ValueError("no edit or unexpected input change")
    if alternate != candidate:
        folder = work / "candidates"
        folder.mkdir(exist_ok=True)
        with (folder / "001.lean").open("xb") as f:
            f.write(alternate)
    with output.open("xb") as f:
        f.write(candidate)


if __name__ == "__main__":
    try:
        main(json.loads(Path(sys.argv[1]).read_bytes()))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"pass_synth: {exc}")
