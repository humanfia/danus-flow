"""Check a trusted Lean 4.36.0 source tree and optionally adapt deterministic timeouts.

Stock-only by default. Writes sources to DST after a full Stock audit and
keeps all build artifacts and diagnostics in a separate scratch directory.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from graphlib import TopologicalSorter
from pathlib import Path

if __package__:
    from .stock_adapter_passes import package_io as io
else:
    from stock_adapter_passes import package_io as io

HERE = Path(__file__).resolve().parent / "stock_adapter_passes"
STOCK_SHA = "db7f559d05795e7af52e42bc966c90240a39dcb9712161c54c97afa546e20c00"
PAPER_SHA = "69a3f18d945802362f4e437aab9c9b07ec6e84823bda0b813c6f7be7f750d330"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
THREADS = ["-j", "6"]
TIMEOUT = re.compile(
    r"(?m)^\(deterministic\) timeout (?:at `([^`]+)`, |while .+?, )?"
    r"maximum number of heartbeats \(\d+\) has been reached"
)


class Rejected(ValueError):
    """An unsafe or unsuccessful input or candidate."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def messages(raw: bytes) -> list[dict]:
    rows = []
    for line in raw.splitlines():
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(row, dict) and row.get("severity") == "error":
            rows.append(row)
    return rows


def timeouts(errors):
    found = []
    for row in errors:
        m = TIMEOUT.search(row.get("data", ""))
        if m and "pos" in row:
            found.append(dict(phase=m[1] or "elaboration", **row["pos"]))
    return sorted(found, key=lambda x: (x["line"], x["column"], x["phase"]))


def guard_options(original: bytes, candidate: bytes):
    # Check raw option-bearing lines, including inherited options, before Lean
    # sees a candidate. Never add, remove or rewrite a package option.
    def directives(data):
        return [
            line
            for line in data.splitlines()
            if b"set_option" in line or b"maxHeartbeats" in line
        ]

    require(directives(original) == directives(candidate), "Option directives changed")
    require(original != candidate, "Candidate is byte-identical to failing input")


def signatures(report: Path, modules, *, audit=False):
    """Consume only complete, module-delimited reports. Keep a compact digest
    for each public type, preserving names, universes and all kernel nodes."""
    remaining = set(modules)
    result = {}
    with report.open("rb") as stream:
        for line in stream:
            rec = json.loads(line)
            mod = rec["module"]
            require(mod in remaining, f"Unexpected verifier record for {mod}")
            if rec["kind"] == "module":
                remaining.remove(mod)
                continue
            name = rec["name"]
            require(
                rec["kind"] != "axiom" and set(rec["axioms"]) <= ALLOWED,
                f"Forbidden axiom dependency in {name}",
            )
            if audit:
                continue
            # Compiler-generated auxiliary proofs can disappear on hoisting.
            # User declarations (even underscore names) have source ranges.
            if (
                rec["internal"]
                and not rec["hasRange"]
                and rec["kind"] == "thm"
                and re.search(r"\._(?:proof|simp)_\d+(?:_\d+)*$", name)
            ):
                continue
            if rec["private"] and not rec["hasRange"]:
                continue
            require(name not in result, f"Duplicate declaration {name}")
            # Hygienic binder scopes are fresh identifiers allocated by the
            # parser. Their serials can shift on insertion of a helper. Keep
            # user binder names, implicitness, universe levels and all nodes.
            result[name] = {
                "kind": rec["kind"],
                "levels": rec["levels"],
                "private": rec["private"],
                "type_sha256": io.sha(
                    io.encode(rec.get("normalizedType", rec["type"]))
                ),
                "axioms": sorted(rec["axioms"]),
            }
    require(
        not remaining, f"Incomplete verification report for {sorted(remaining)[:3]}"
    )
    return result


def compare(before: dict, after: dict) -> None:
    for key in sorted(before.keys() | after.keys()):
        if key not in before and after[key]["private"] and after[key]["kind"] == "thm":
            continue
        require(
            before.get(key) == after.get(key),
            f"Declaration or axiom mismatch for {key}",
        )


def closure(deps, names):
    seen, pending = set(), list(names)
    while pending:
        mod = pending.pop()
        if mod not in seen:
            seen.add(mod)
            pending.extend(deps[mod] - seen)
    return seen


class Build:
    def __init__(self, args):
        self.args = args
        self.src, self.dst, self.work = args.src, args.dst, args.work_dir
        self.source = self.work / "source"
        self.lib = self.work / "stock"
        self.lib.mkdir()
        (self.work / "tmp").mkdir()
        (self.work / "home").mkdir()
        self.stock, self.paper = args.stock, args.paper
        self.paths = io.search_paths(self.src, args.packages, args.lean_path)
        self.original = io.inventory(self.src, package=True)
        io.copy_sources(self.src, self.source, self.original)
        self.tools = {}
        self.pin(self.stock, "stock", STOCK_SHA)
        self.package, self.options = self.read_config()
        self.paths_by_name = io.module_paths(self.original)
        self.headers = self.parse_headers(self.source, self.paths_by_name)
        self.deps = {
            mod: {i["module"] for i in header["imports"] if i["module"] in self.headers}
            for mod, header in self.headers.items()
        }
        self.protected = set()
        config = self.source / "config.json"
        if config.is_file() and (self.source / "holes.json").is_file():
            cfg = json.loads(config.read_bytes())
            if "challenge_module" in cfg and "solution_module" in cfg:
                challenge, solution = cfg["challenge_module"], cfg["solution_module"]
                require(
                    solution in self.deps and challenge in self.deps,
                    "Missing benchmark roots",
                )
                self.protected = {solution, challenge, "ChallengeDeps", "WorkspaceTest"}
                scope = set(self.deps) - {challenge, "WorkspaceTest"}
                require(
                    closure(self.deps, scope) == scope,
                    "Solution imports protected test module",
                )
                self.deps = {k: self.deps[k] for k in sorted(scope)}
        self.order = list(TopologicalSorter(self.deps).static_order())
        self.changed = {}
        self.results = {}

    def read_config(self):
        lake = self.source / "lakefile.toml"
        if "lakefile.lean" in self.original:
            require(not lake.exists(), "Ambiguous Lake configuration")
            # Lake evaluates the config in a second private copy. Its config
            # objects and translated declarative fields never enter DST.
            cfg_root = self.work / "config"
            io.copy_sources(self.source, cfg_root, self.original)
            lake = self.work / "resolved.toml"
            run = subprocess.run(
                [executable(self.args.lake), "translate-config", "toml", lake],
                cwd=cfg_root,
                check=False,
                env=self.env(self.stock),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            (self.work / "config.log").write_bytes(run.stdout)
            require(
                run.returncode == 0 and lake.is_file(),
                "Lake configuration failed. See config.log",
            )
        return io.configuration(lake)

    def env(self, binary, lib=None):
        lean_path = os.pathsep.join(map(str, [lib or self.lib, *self.paths]))
        return {
            "LEAN_PATH": lean_path,
            "LANG": "C.UTF-8",
            "LEAN_NUM_THREADS": "6",
            "PATH": os.pathsep.join([str(binary.parent), *os.get_exec_path()]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(self.work / "tmp"),
            "HOME": str(self.work / "home"),
        }

    def call(self, binary, argv, *, cwd=None, lib=None, log=None):
        proc = subprocess.run(
            [binary, *THREADS, *argv],
            env=self.env(binary, lib),
            cwd=cwd or self.source,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if log:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_bytes(proc.stdout)
        return proc

    def pin(self, binary, key, digest):
        require(
            binary.is_file() and io.sha(binary.read_bytes()) == digest,
            f"{key} compiler missing or SHA-256 mismatch. Supply the pinned --{key} executable.",
        )
        check = self.call(binary, ["--version"])
        require(
            check.returncode == 0 and b"version 4.36.0," in check.stdout,
            f"Unexpected version for {key}",
        )
        self.tools[key] = digest

    def parse_headers(self, root, paths):
        headers = {}
        names = sorted(paths)
        for i in range(0, len(names), 256):
            batch = names[i : i + 256]
            p = self.call(
                self.stock, ["--deps-json", *(paths[m] for m in batch)], cwd=root
            )
            require(p.returncode == 0, "Stock header parser failed")
            for mod, entry in zip(batch, json.loads(p.stdout)["imports"], strict=True):
                require(
                    not entry["errors"],
                    f"Header parse failed for {mod}: {entry['errors']}",
                )
                headers[mod] = entry["result"]
        return headers

    def setup(self, mod, logdir):
        basic = {
            "name": mod,
            "options": self.options,
            "isModule": self.headers[mod]["isModule"],
            "plugins": [],
            "dynlibs": [],
            "importArts": {},
        }
        if self.package:
            basic["package"] = self.package
        setup = logdir / "module.setup.json"
        io.save(setup, basic)
        return setup

    def compile(self, mod, root, setup, log, *, paper=False, lib=None):
        binary = self.paper if paper else self.stock
        rel = self.paths_by_name[mod]
        obj = (lib or self.lib) / rel.with_suffix(".olean")
        obj.parent.mkdir(parents=True, exist_ok=True)
        # A previous failed candidate cannot supply the current proof object.
        for ext in [".olean", ".olean.server", ".olean.private", ".ir", ".ir.sig"]:
            obj.with_suffix(ext).unlink(missing_ok=True)
        proc = self.call(
            binary, [rel, "-o", obj, "--setup", setup, "--json"], log=log, cwd=root
        )
        errs = messages(proc.stdout)
        if proc.returncode == 0:
            require(not errs and obj.is_file(), f"Missing or invalid object for {mod}")
            require(
                b"declaration uses `sorry`" not in proc.stdout,
                f"Forbidden incomplete declaration in {mod}",
            )
        return proc.returncode, errs

    def audit(self, modules, lib, report, *, paper=False, brief=False):
        binary = self.paper if paper else self.stock
        args = [
            "--run",
            HERE / "Verify.lean",
            *(["--audit"] if brief else []),
            report,
            *modules,
        ]
        p = self.call(binary, args, log=report.with_suffix(".log"), lib=lib)
        scope = modules[0] if len(modules) == 1 else "package"
        require(
            p.returncode == 0 and report.is_file(),
            f"Verifier rejected {scope} (see {report.with_suffix('.log').relative_to(self.work)})",
        )
        return signatures(report, modules, audit=brief)

    def paper_gate(self, mod, setup, logdir, source):
        require(
            self.paper is not None,
            f"Adaptation disabled for {mod}. Use --adapt with PaperLean.",
        )
        self.pin(self.paper, "paper", PAPER_SHA)
        lib = logdir / "paper"
        rc, _ = self.compile(
            mod, source, setup, logdir / "paper.jsonl", paper=True, lib=lib
        )
        require(rc == 0, f"Input fails PaperLean in {mod}")
        # Lean resolves each package root only once. Mirror transitive project
        # imports so the verifier can see both this object and its siblings.
        for dep in sorted(closure(self.deps, self.deps[mod])):
            for ext in [".olean", ".olean.server", ".olean.private", ".ir", ".ir.sig"]:
                path = self.paths_by_name[dep].with_suffix(ext)
                if (self.lib / path).is_file():
                    (lib / path).parent.mkdir(exist_ok=True, parents=True)
                    (lib / path).symlink_to(self.lib / path)
        before = self.audit([mod], lib, logdir / "paper.types.jsonl", paper=True)
        return lib / self.paths_by_name[mod].with_suffix(".olean"), before

    def candidates(self, name, mod, setup, logdir, errors, obj, source):
        driver = HERE / ("pass_" + name) / "driver.py"
        if not driver.is_file():
            return
        scratch = logdir / name
        scratch.mkdir()
        rel = self.paths_by_name[mod]
        original = (source / rel).read_bytes()
        out = scratch / (io.sha(original) + ".lean")
        env = self.env(self.paper)
        request = {
            "source": str(source / rel),
            "relative": str(rel),
            "module": mod,
            "sha256": io.sha(original),
            "output": str(out),
            "work": str(scratch),
            "setup": str(setup),
            "stock": str(self.stock),
            "paper": str(self.paper),
            "lean_path": env["LEAN_PATH"],
            "jobs": 6,
            "diagnostics": errors,
            "log": str(logdir / "stock.jsonl"),
            "paper_olean": str(obj),
        }
        spec = scratch / "request.json"
        io.save(spec, request)
        proc = subprocess.run(
            [sys.executable, driver, spec],
            cwd=source,
            check=False,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (scratch / "driver.log").write_bytes(proc.stdout)
        require((source / rel).read_bytes() == original, f"{name} modified its input")
        if proc.returncode:
            return
        for path in [out, *sorted((scratch / "candidates").glob("*.lean"))]:
            if path.is_file() and not path.is_symlink():
                yield path.read_bytes()

    def build_one(self, mod):
        rel = self.paths_by_name[mod]
        logdir = self.work / "logs" / rel.with_suffix("")
        setup = self.setup(mod, logdir)
        rc, errors = self.compile(mod, self.source, setup, logdir / "stock.jsonl")
        if rc == 0:
            return {"status": "pass_through", "stock_rc": 0}, None
        sites = timeouts(errors)
        require(
            rc == 1 and sites, f"Stock failed without deterministic timeout in {mod}"
        )
        require(mod not in self.protected, f"Cannot adapt protected starter {mod}")
        print(f"timeout {mod} {sites}", flush=True)
        obj, before = self.paper_gate(mod, setup, logdir, self.source)
        seen = {self.original[rel.as_posix()]}
        result = self.transform(
            mod, setup, logdir, self.source, errors, obj, before, seen
        )
        if result is None:
            raise Rejected(
                f"No verified transform for {mod}. See {logdir.relative_to(self.work)}"
            )
        steps, buf = result
        return {
            "status": "adapted",
            "transform": "+".join(steps),
            "timeouts": sites,
            "stock_rc": 0,
            "original_stock_rc": 1,
            "paper_rc": 0,
            "checked_declarations": len(before),
            "public_declarations": sum(not x["private"] for x in before.values()),
            "interface_sha256": io.sha(io.encode(before)),
            "axioms_equal": True,
        }, buf

    def transform(self, mod, setup, logdir, source, errors, obj, before, seen):
        """Composition is allowed only on strict progress. The original
        interface remains the comparison target for every intermediate file."""
        rel = self.paths_by_name[mod]
        original = (source / rel).read_bytes()
        sites = timeouts(errors)
        passes = (
            ["synth"]
            if any(s["phase"] in ("typeclass", "synthInstance") for s in sites)
            else []
        ) + ["whnf", "kernel_dag"]
        for name in passes:
            for buf in self.candidates(name, mod, setup, logdir, errors, obj, source):
                digest = io.sha(buf)
                if digest in seen:
                    continue
                seen.add(digest)
                attempt = logdir / name / digest
                try:
                    guard_options(original, buf)
                    candidate = attempt / rel
                    candidate.parent.mkdir(parents=True, exist_ok=True)
                    candidate.write_bytes(buf)
                    header = self.parse_headers(attempt, {mod: rel})[mod]
                    require(header == self.headers[mod], "Candidate header changed")
                    rc, next_errors = self.compile(
                        mod, attempt, setup, attempt / "stock.jsonl"
                    )
                    if rc == 1 and 0 < len(timeouts(next_errors)) < len(sites):
                        next_obj, intermediate = self.paper_gate(
                            mod, setup, attempt, attempt
                        )
                        compare(before, intermediate)
                        result = self.transform(
                            mod,
                            setup,
                            attempt,
                            attempt,
                            next_errors,
                            next_obj,
                            before,
                            seen,
                        )
                        if result:
                            steps, final = result
                            return [name, *steps], final
                    require(rc == 0, "Stock rejected candidate")
                    after = self.audit([mod], self.lib, attempt / "stock.types.jsonl")
                    compare(before, after)
                except Rejected as failure:
                    io.save(attempt / "rejected.json", {"reason": str(failure)})
                    print(f"rejected {mod} {name} {failure}", flush=True)
                    continue
                return [name], buf
        return None

    def run(self):
        args = self.args
        remaining = set(self.order)
        pending = {}
        failures = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while remaining or pending:
                ready = sorted(
                    m for m in remaining if self.deps[m] <= self.results.keys()
                )
                for mod in ready[: args.workers - len(pending)]:
                    remaining.remove(mod)
                    pending[pool.submit(self.build_one, mod)] = mod
                if not pending:
                    break
                for job in wait(pending, return_when=FIRST_COMPLETED).done:
                    mod = pending.pop(job)
                    try:
                        record, buf = job.result()
                    except Rejected as exc:
                        failures[mod] = str(exc)
                        print(f"failed {mod} {exc}", flush=True)
                        continue
                    if buf is not None:
                        self.changed[self.paths_by_name[mod].as_posix()] = buf
                    self.results[mod] = record
                    print(len(self.results), mod, record["status"], flush=True)
        if failures or remaining:
            io.save(
                self.work / "failures.json",
                {"failed": failures, "blocked": sorted(remaining)},
            )
            raise Rejected(
                f"{len(failures)} failed and {len(remaining)} blocked. See failures.json"
            )
        require(set(self.results) == set(self.deps), "Incomplete Stock build")
        self.audit(sorted(self.deps), self.lib, self.work / "audit.jsonl", brief=True)
        require(
            io.inventory(self.source) == self.original, "Build changed source snapshot"
        )
        output = self.original | {k: io.sha(v) for k, v in self.changed.items()}
        files = {}
        for mod, p in sorted(self.paths_by_name.items()):
            rel = p.as_posix()
            record = self.results.get(mod, {"status": "protected_starter"})
            files[rel] = dict(
                **record,
                module=mod,
                source_sha256=self.original[rel],
                output_sha256=output[rel],
            )
        if "lakefile.lean" in self.original:
            digest = self.original["lakefile.lean"]
            files["lakefile.lean"] = {
                "status": "build_config",
                "source_sha256": digest,
                "output_sha256": digest,
            }
        manifest = {
            "schema": 1,
            "compilers": self.tools,
            "source_sha256": io.tree_hash(self.original),
            "output_sha256": io.tree_hash(output),
            "stock_modules": len(self.deps),
            "changed": sorted(self.changed),
            "files": files,
            "allowed_axioms": sorted(ALLOWED),
            "axiom_audit": "passed",
        }
        io.save(self.work / "adaptation_manifest.json", manifest)
        io.publish(self.src, self.dst, self.original, self.changed)
        print(
            f"Verified {len(self.deps)} modules, adapted {len(self.changed)}",
            flush=True,
        )


def executable(name: str) -> Path:
    found = shutil.which(name)
    require(found, f"Executable unavailable: {name}")
    return Path(found).resolve()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument(
        "--work-dir", type=Path, help="empty scratch directory (default DST.work)"
    )
    parser.add_argument(
        "--stock",
        default=os.getenv("STOCK_LEAN") or "lean",
        help="Stock executable (STOCK_LEAN or lean)",
    )
    parser.add_argument(
        "--lake",
        default=os.getenv("STOCK_LAKE") or "lake",
        help="Lake executable for lakefile.lean (STOCK_LAKE or lake)",
    )
    parser.add_argument(
        "--adapt",
        action="store_true",
        help="enable source adaptation on deterministic timeouts",
    )
    parser.add_argument(
        "--paper",
        default=os.getenv("PAPER_LEAN"),
        help="PaperLean executable (PAPER_LEAN, only used with --adapt)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--packages", type=Path, help="prebuilt .lake/packages directory"
    )
    group.add_argument(
        "--lean-path", help="path-separated prebuilt dependency directories"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    args = parser.parse_args(argv)
    require(not args.adapt or args.paper, "--adapt requires --paper or PAPER_LEAN")
    args.stock = executable(args.stock)
    args.paper = executable(args.paper) if args.adapt else None
    args.work_dir = args.work_dir or args.dst.with_name(args.dst.name + ".work")
    require(
        not args.dst.is_symlink() and not args.work_dir.is_symlink(),
        "DST and work directory cannot be symlinks",
    )
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.resolve())
    return args


def main(argv=None):
    try:
        args = parse_args(argv)
        io.fresh_paths(args.src, args.dst, args.work_dir)
        Build(args).run()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"stock_adapter: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
