"""Independent Stock Lean replay of a staged deliverable and its declarations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hmz.flows import ShellEnvMixin

    from _core.fs import AsyncFS

TOOLCHAIN = "leanprover/lean4:v4.36.0"
_RELEASE = "611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9"
# These two compilers report the same version and commit. Bind the native
# gate to the official x86_64 Linux release, including the loaded runtime.
STOCK_SHA256 = {
    "bin/lean": "db7f559d05795e7af52e42bc966c90240a39dcb9712161c54c97afa546e20c00",
    "bin/lake": "42678ccbc2605e2f892540dc7236e009fdd1224e823d104dfd72725d2f1a52d2",
    "lib/lean/libleanshared.so": "e2c403b411497bbc325d0a26bf57ba0132271750bf6d84e32cd61a9db4777252",
    "lib/lean/libLake_shared.so": "bab1384f844ad17262c9fa103aff93038026a2efb97e5c0fc868a5b0c10cea64",
    "lib/lean/Lean.olean": "43a7f55f4bec7d36995b192458dcec538d6cdb76dd915b3c39ebce74219dacf2",
}
_ALLOWED = frozenset({"propext", "Classical.choice", "Quot.sound"})
_NAME = re.compile(r"[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*")


@dataclass(frozen=True)
class NativeTarget:
    modules: tuple[str, ...]
    names: tuple[str, ...]
    permitted: frozenset[str] = _ALLOWED

    def __post_init__(self) -> None:
        if (
            not self.modules
            or not self.names
            or any(
                not isinstance(n, str) or not _NAME.fullmatch(n)
                for n in (*self.modules, *self.names)
            )
        ):
            raise ValueError("missing or invalid native target names")
        if not self.permitted <= _ALLOWED:
            raise ValueError("nonstandard permitted axioms")

    def probe(self) -> str:
        return "".join(f"import {m}\n" for m in self.modules) + "".join(
            f"#print axioms {n}\n" for n in self.names
        )

    def check_axioms(self, output: str) -> None:
        for name in self.names:
            rows = re.findall(
                rf"^'{re.escape(name)}' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)$",
                output,
                re.MULTILINE,
            )
            if len(rows) != 1:
                raise ValueError(f"missing or ambiguous axiom report for {name}")
            used = {s.strip() for s in rows[0].split(",") if s.strip()}
            if extra := used - self.permitted:
                raise ValueError(f"{name} depends on forbidden axioms {sorted(extra)}")


def solution_target(config: str) -> NativeTarget:
    """Both the submitted declaration and its frozen wrapper must pass."""
    data = json.loads(config)
    if (
        not isinstance(data, dict)
        or data.get("solution_module", "Solution") != "Solution"
    ):
        raise ValueError("invalid Solution configuration")
    names = data.get("theorem_names")
    allowed = data.get("permitted_axioms", sorted(_ALLOWED))
    if (
        not isinstance(names, list)
        or not names
        or not isinstance(allowed, list)
        or any(not isinstance(s, str) for s in [*names, *allowed])
    ):
        raise ValueError("invalid theorem_names or permitted_axioms")
    return NativeTarget(
        ("Solution",),
        tuple(dict.fromkeys(n for name in names for n in ("Submission." + name, name))),
        frozenset(allowed),
    )


# The workspace is the executor's cwd. Share its pinned package cache only,
# never its local build outputs or an inherited PaperLean search path.
_PREPARE = (
    """
test ! -e "$1/.lake"
if [ -d .lake/packages ]; then
    mkdir -p "$1/.lake"
    ln -s "$PWD/.lake/packages" "$1/.lake/packages"
fi
cd "$1"
prefix=$(lean -j 6 --print-prefix)
(cd "$prefix" && sha256sum -c --status - <<'DIGESTS'
"""
    + "".join(f"{sha}  {path}\n" for path, sha in STOCK_SHA256.items())
    + """DIGESTS
) || { echo 'unexpected Stock Lean toolchain bytes' >&2; exit 1; }
export PATH="$prefix/bin:$PATH"
printf '%s\n' "$prefix"
exec "$prefix/bin/lake" env lean -j 6 --version
"""
)
_RUN = """
cd "$1"
prefix="$2"
shift 2
export PATH="$prefix/bin:$PATH"
exec "$prefix/bin/lake" "$@"
"""


async def verify_native(
    fs: AsyncFS,
    shell: ShellEnvMixin,
    stage: str,
    target: NativeTarget,
) -> None:
    """Require a real Lake build and positive reports for all named declarations."""

    async def run(script: str, *args: str) -> str:
        result = await shell.exec(
            [
                "nice",
                "-n",
                "10",
                "env",
                *(
                    arg
                    for key in (
                        "LEAN_PATH",
                        "LEAN_SRC_PATH",
                        "LEAN_SYSROOT",
                        "LEAN",
                        "LAKE",
                        "ELAN_TOOLCHAIN",
                        "LAKE_HOME",
                        "LD_LIBRARY_PATH",
                        "LD_PRELOAD",
                    )
                    for arg in ("-u", key)
                ),
                "LEAN_NUM_THREADS=6",
                "sh",
                "-ec",
                script,
                "danus-native",
                stage,
                *args,
            ]
        )
        if result.returncode:
            log = (result.stdout + "\n" + result.stderr).replace(stage + "/", "")
            errors = [s for s in log.splitlines() if "error:" in s]
            detail = "\n".join(errors[:12]) or log.strip()[-2400:]
            action = " ".join(args[1:]) or "version check"
            raise ValueError(f"lake {action} failed ({result.returncode}): {detail}")
        return result.stdout

    pin = await fs.read_text(f"{stage}/lean-toolchain")
    if pin is None or pin.strip() != TOOLCHAIN:
        raise ValueError(f"expected {TOOLCHAIN}")
    prefix, _, version = (await run(_PREPARE)).partition("\n")
    if (
        not prefix.startswith("/")
        or "Lean (version 4.36.0," not in version
        or _RELEASE not in version
    ):
        raise ValueError("expected the Stock Lean 4.36.0 release")
    await run(_RUN, prefix, "build", *target.modules)
    await fs.write_text(f"{stage}/DanusAxioms.lean", target.probe())
    output = await run(_RUN, prefix, "env", "lean", "-j", "6", "DanusAxioms.lean")
    target.check_axioms(output)
