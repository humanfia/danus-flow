"""Generate declaration-level reductions for the stock adapter.

Slice.lean provides byte ranges and telescopes from unmodified PaperLean.
This emitter copies the proof verbatim and inserts only theorem applications.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from bisect import bisect_left
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_span(data, span):
    start, stop = span["start"], span["stop"]
    if not 0 <= start < stop <= len(data):
        raise ValueError("invalid syntax range")
    return data[start:stop].decode("utf-8")


def materialize(data, decl, cut, ascribe=False):
    start, stop = cut["site"]["start"], cut["site"]["stop"]
    if not decl["body"]["start"] <= start < stop <= decl["body"]["stop"]:
        raise ValueError("cut outside proof")
    proof = read_span(data, cut["site"])
    bindings = {
        b["name"]: b["site"] for b in decl["bindings"] if b["site"]["stop"] <= start
    }
    telescope, intros, args = [], [], []
    for p in cut["params"]:
        n, ty, val = p["name"], p["type"], p["value"]
        intros.append(n)
        if val is not None:
            if n in bindings:
                # Preserve explicit instantiation and any substituted local instance.
                telescope.append(read_span(data, bindings[n]) + ";")
            else:
                telescope.append(f"let {n} : {ty} := {val};")
        elif p["inst"]:
            telescope.append(f"∀ [{n} : {ty}],")
        else:
            telescope.append(f"∀ ({n} : {ty}),")
            args.append(p["arg"])
    target = cut["target"]
    statement = "\n    ".join([*telescope, target])
    if any(k in statement for k in ("✝", "⋯", "?m.", "?_", "[anonymous]")):
        raise ValueError("incomplete rendered type")
    # Only bind levels printed in the statement. Implicit universe positions
    # are inferred again at the use site and checked by the caller.
    levels = [
        u
        for u in decl["levels"]
        if re.search(r"\b(?:Type|Sort)\s+" + re.escape(u) + r"(?![\w'])", statement)
    ]
    universes = ".{" + ", ".join(levels) + "}" if levels else ""
    key = json.dumps([decl["name"], start, stop, statement, proof], ensure_ascii=False)
    name = "_adapter_aux_" + digest(key.encode())[:20]
    if name.encode() in data:
        raise ValueError("name collision")
    scope = data[decl["outer"]["start"] : decl["declaration"]["start"]].decode()
    aux = scope + f"private theorem {name}{universes} :\n    {statement} := by\n"
    indent = data[data.rfind(b"\n", 0, start) + 1 : start]
    if indent.strip() or not indent:
        indent = b"  "
    pad = indent.decode()
    if intros:
        aux += pad + "intro " + " ".join(intros) + "\n"
    call = " ".join([name, *args])
    if cut["kind"] == "suffix":
        aux += pad + proof
        replacement = "exact (" + call + ")"
    else:
        aux += pad + "exact (" + proof + ")"
        replacement = f"(show {target} from {call})" if ascribe else f"({call})"
    return (start, stop, replacement.encode()), (aux + "\n\n").encode()


def variants(data, decl):
    """Rank complete source spans, never elaboration timings or pointer IDs."""
    ordered = sorted(decl["cuts"], key=lambda x: (x["site"]["start"], -x["nodes"]))
    cuts = {}
    for cut in ordered:
        cuts.setdefault((cut["kind"], cut["site"]["start"]), cut)
    blocks = [x for x in cuts.values() if x["kind"] == "by"]
    obtains = [x for x in cuts.values() if x["kind"] == "obtain"]
    tails = [x for x in cuts.values() if x["kind"] == "suffix"]
    apps = [x for x in cuts.values() if x["kind"] in ("have", "let")]
    # Destructuring an inferred proof can spend most of a command's budget.
    # Giving the producer its own explicit type also constrains unification.
    plans = []
    if obtains:
        plans.append((obtains, False))
    if len(blocks) > 1:
        plans.append((blocks, False))
    plans.extend(([x], False) for x in reversed(tails))
    if blocks:
        plans.append((blocks, False))
    if obtains and blocks:
        plans.append(
            (sorted(obtains + blocks, key=lambda x: x["site"]["start"]), False)
        )
    if apps:
        plans.append((apps, True))
        plans.append(([max(apps, key=lambda x: x["nodes"])], True))
    seen = set()
    for group, ascribe in plans:
        try:
            records = [materialize(data, decl, x, ascribe) for x in group]
        except ValueError:
            continue
        changes = [e for e, _ in records]
        helpers = b"".join(h for _, h in records)
        pos = decl["outer"]["start"]
        plan = ((pos, pos, helpers), *changes)
        if plan not in seen:
            seen.add(plan)
            yield plan


def directives(data):
    return [line for line in data.splitlines() if b"set_option" in line]


def source_spans(decl):
    yield decl["outer"]
    yield decl["declaration"]
    yield decl["body"]
    for item in (*decl["bindings"], *decl["cuts"]):
        yield item["site"]


def generate(data, decls):
    """Combine candidate groups in a fixed order, leaving every header untouched."""
    choices = [list(variants(data, d)) for d in decls]
    if not choices or not all(choices):
        return
    seen = set()
    for rank in range(max(map(len, choices))):
        edits = sorted(
            e for variants_ in choices for e in variants_[rank % len(variants_)]
        )
        if any(e[1] > f[0] for e, f in pairwise(edits)):
            continue
        parts, cursor = [], 0
        for start, stop, text in edits:
            parts.extend((data[cursor:start], text))
            cursor = stop
        out = b"".join([*parts, data[cursor:]])
        if (
            out != data
            and directives(data) == directives(out)
            and digest(out) not in seen
        ):
            seen.add(digest(out))
            yield out


def run(req):
    work = Path(req["work"])
    src = Path(req["source"])
    output = Path(req["output"])
    data = src.read_bytes()
    if digest(data) != req["sha256"] or req["jobs"] < 1:
        raise ValueError("unexpected source or jobs")
    lines = sorted(
        {
            row["pos"]["line"]
            for row in req["diagnostics"]
            if "(deterministic) timeout" in row.get("data", "")
        }
    )
    if not lines:
        raise ValueError("no timeout location")
    setup = Path(req["setup"])
    module = json.loads(setup.read_bytes())
    if module["name"] != req["module"]:
        raise ValueError("module mismatch")
    helper = work / "helper.setup.json"
    helper.write_text(
        json.dumps(
            {
                "name": "Slice",
                "options": {},
                "isModule": False,
                "plugins": [],
                "dynlibs": [],
                "importArts": module.get("importArts", {}),
            }
        )
    )
    lean = Path(req["paper"])
    env = dict(
        os.environ,
        LEAN_PATH=req["lean_path"],
        LEAN_SYSROOT=subprocess.check_output(
            [lean, "--print-prefix"], text=True
        ).strip(),
    )
    result = work / "slices.json"
    subprocess.run(
        [
            lean,
            "-j",
            str(req["jobs"]),
            "--setup",
            helper,
            "--run",
            HERE / "Slice.lean",
            src,
            setup,
            result,
            *map(str, lines),
        ],
        env=env,
        check=True,
    )
    decls = json.loads(result.read_bytes())
    # Convert normalized parser offsets back to offsets in the original bytes.
    removed = [m.start() - i for i, m in enumerate(re.finditer(b"\r\n", data))]
    if removed:
        for decl in decls:
            for span in source_spans(decl):
                for key in ("start", "stop"):
                    span[key] += bisect_left(removed, span[key])
    if src.read_bytes() != data:
        raise ValueError("source changed during analysis")
    count = 0
    for i, value in enumerate(generate(data, decls)):
        dest = output if i == 0 else work / "candidates" / f"{i:03d}.lean"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(value)
        count += 1
    print(f"Emitted {count} candidate(s) from {len(decls)} theorem(s)")
    return 0 if count else 1


if __name__ == "__main__":
    sys.exit(run(json.loads(Path(sys.argv[1]).read_bytes())))
