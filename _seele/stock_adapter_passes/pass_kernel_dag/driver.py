"""PaperLean kernel proof DAG fallback for the stock adapter.

Outputs are candidates only. The caller must run the independent Stock check
and compare declaration signatures and transitive axioms before publishing.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def guard_helper_scope(prefix: bytes, helpers: str) -> None:
    # Helpers are inserted before the enclosing command. A scoped option
    # on that command would no longer govern their elaboration.
    require(
        not helpers or b"set_option" not in prefix,
        "refusing to lift helpers outside scoped options",
    )


def main(spec):
    req = json.loads(spec.read_bytes())
    source, out, setup, ref, work, paper = (
        Path(req[k]).resolve()
        for k in ("source", "output", "setup", "paper_olean", "work", "paper")
    )
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(req["sha256"] == digest, "input digest mismatch")
    require(
        work.is_dir() and out.is_relative_to(work) and not out.exists(),
        "expected fresh output under work",
    )
    conf = json.loads(setup.read_bytes())
    require(req["module"] == conf["name"], "unexpected module identity")
    require(ref.is_file(), "missing PaperLean reference object")
    require(req["jobs"] > 0, "expected a positive job count")
    sites = sorted(
        {
            int(err["pos"]["line"])
            for err in req.get("diagnostics", [])
            if "(deterministic) timeout" in err.get("data", "") and "pos" in err
        }
    )
    names = sorted(set(req.get("declarations", [])))
    require(sites or names, "no timeout positions or explicit declaration names")

    # Use only the caller's PaperLean libraries for the two tools. The
    # original setup is passed intact to the actual module frontend.
    core = work / "tool.setup.json"
    arts = {
        k: v
        for k, v in conf.get("importArts", {}).items()
        if k.split(".")[0] in {"Init", "Lean", "Std"}
    }
    save(
        core,
        {
            "name": "KernelDagTool",
            "isModule": False,
            "options": {},
            "plugins": [],
            "dynlibs": [],
            "importArts": arts,
        },
    )
    env = dict(
        os.environ,
        LEAN_PATH=req["lean_path"],
        LEAN_SYSROOT=subprocess.check_output(
            [paper, "--print-prefix"], text=True
        ).strip(),
    )

    def lean(tool, *args):
        subprocess.run(
            [
                paper,
                "-j",
                str(req["jobs"]),
                "--setup",
                core,
                "--run",
                HERE / (tool + ".lean"),
                *args,
            ],
            env=env,
            check=True,
        )

    spans = work / "spans.json"
    lean("Locate", source, setup, spans, *map(str, sites), *names)
    records = sorted(json.loads(spans.read_bytes()), key=lambda r: r["insert"])
    require(
        records
        and all(
            any(r["firstLine"] <= i <= r["lastLine"] for r in records) for i in sites
        ),
        "not all timeout sites mapped",
    )
    for name in names:
        require(
            any(r["decl"] == name or r["decl"].endswith(".0." + name) for r in records),
            "unmatched declaration name",
        )
    reader = (HERE / "Read.lean.in").read_text(encoding="utf-8").rstrip()
    jobs = work / "jobs.json"
    save(
        jobs,
        [
            dict(
                r,
                stem=digest[:12] + "_" + str(i),
                reader=reader,
                bound=12288,
                printLimit=200,
            )
            for i, r in enumerate(records)
        ],
    )
    result = work / "kernel.json"
    lean("KernelDag", setup, ref, jobs, result)

    # Lean indexes source after CRLF normalization. Splice the original bytes.
    removed = [m.start() - i for i, m in enumerate(re.finditer(b"\r\n", data))]

    def original(pos):
        return pos + bisect_left(removed, pos)

    parts, stats, end = [], [], 0
    for r, row in zip(records, json.loads(result.read_bytes()), strict=True):
        insert, start, stop = (original(r[key]) for key in ("insert", "start", "stop"))
        require(
            row["decl"] == r["decl"] and end <= insert <= start < stop <= len(data),
            "overlapping or inconsistent source coordinates",
        )
        helpers = row.pop("helpers")
        guard_helper_scope(data[insert:start], helpers)
        body = row.pop("body")
        require(
            body
            and set(row["axioms"]) <= {"propext", "Classical.choice", "Quot.sound"},
            "invalid body or unexpected dependency",
        )
        parts.extend(
            [data[end:insert], helpers.encode(), data[insert:start], body.encode()]
        )
        end = stop
        stats.append(row)
    parts.append(data[end:])
    candidate = b"".join(parts)
    require(
        source.read_bytes() == data and candidate != data, "input changed or no edit"
    )
    require(
        [line for line in data.splitlines() if b"set_option" in line]
        == [line for line in candidate.splitlines() if b"set_option" in line],
        "option directive changed",
    )
    save(work / "steps.json", stats)
    with out.open("xb") as f:
        f.write(candidate)
    print("kernel DAG candidate", hashlib.sha256(candidate).hexdigest(), len(candidate))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
