"""Read-only package discovery and transactional source publication."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import tomllib
from pathlib import Path


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_hash(files: dict[str, str]) -> str:
    return sha("".join(f"{k}\t{files[k]}\n" for k in sorted(files, key=Path)).encode())


def encode(data) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def save(path: Path, data) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encode(data))
    tmp.replace(path)


def inventory(root: Path, *, package=False) -> dict[str, str]:
    files = {}

    def visit(directory):
        for entry in sorted(directory.iterdir()):
            if package and directory == root and entry.name in {".lake", ".git"}:
                continue
            rel = entry.relative_to(root).as_posix()
            if entry.is_symlink():
                raise ValueError(f"Unexpected symlink {rel}")
            if entry.is_dir():
                visit(entry)
            elif entry.is_file():
                files[rel] = sha(entry.read_bytes())
            else:
                raise ValueError(f"Non-regular file {rel}")

    visit(root)
    return files


def fresh_paths(src: Path, dst: Path, work: Path) -> None:
    if not src.is_dir():
        raise ValueError("SRC must be a package directory")
    for x, y in [(src, dst), (src, work), (dst, work)]:
        if x == y or x in y.parents or y in x.parents:
            raise ValueError("SRC, DST and work directory must be disjoint")
    for path in [dst, work]:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(f"Expected an absent or empty directory at {path}")
    work.mkdir(parents=True, exist_ok=True)


def copy_sources(root: Path, dest: Path, hashes: dict[str, str]) -> None:
    for rel in sorted(hashes):
        new = dest / rel
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / rel, new)
        shutil.copymode(root / rel, new)
    if inventory(dest) != hashes:
        raise ValueError("Source snapshot changed during copy")


def publish(
    src: Path, dst: Path, original: dict[str, str], changes: dict[str, bytes]
) -> None:
    expected = original | {rel: sha(buf) for rel, buf in changes.items()}
    if inventory(src, package=True) != original:
        raise ValueError("SRC changed during the build")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".stock-adapter-") as tmp:
        # Landlock can deny directory reparenting, even on a single
        # filesystem. Rename only within the destination's own parent.
        stage = Path(tmp)
        copy_sources(src, stage, original)
        for rel, buf in changes.items():
            p = stage / rel
            mode = p.stat().st_mode
            p.chmod(0o600)
            p.write_bytes(buf)
            p.chmod(mode)
        if inventory(stage) != expected:
            raise ValueError("Unexpected difference in the output tree")
        # POSIX rename refuses to replace a nonempty destination.
        os.rename(stage, dst)


def configuration(lake: Path) -> tuple[str | None, dict]:
    """Use the exact package-level Lean options. Refuse unsupported overrides."""
    if not lake.exists():
        return None, {}
    data = tomllib.loads(lake.read_text(encoding="utf-8"))
    targets = data.get("lean_lib", []) + data.get("lean_exe", [])
    for t in [data, *targets]:
        if t.get("srcDir", ".") != "." or any(
            t.get(k)
            for k in (
                "moreLeanArgs",
                "weakLeanArgs",
                "plugins",
                "dynlibs",
                "leanPlugins",
                "defaultFacetsOverride",
                "isModule",
            )
        ):
            raise ValueError(
                "Unsupported Lake source layout, plugins or argument overrides"
            )
    if any(t.get("leanOptions") for t in targets):
        raise ValueError("Target-specific Lean options are unsupported")
    options = data.get("leanOptions", {})
    if any(type(v) not in (int, str, bool) for v in options.values()):
        raise ValueError("Use flat Lean option names in the Lake configuration")
    return data["name"], options


def search_paths(src: Path, packages: Path | None, explicit: str | None) -> list[Path]:
    if explicit is not None:
        paths = [Path(p).resolve() for p in explicit.split(os.pathsep) if p]
    else:
        root = packages or src / ".lake/packages"
        paths = (
            [
                p / ".lake/build/lib/lean"
                for p in sorted(root.resolve().iterdir())
                if (p / ".lake/build/lib/lean").is_dir()
            ]
            if root.is_dir()
            else []
        )
        if packages and not paths:
            raise ValueError("No compiled dependencies in --packages")
    # Lake can include unbuilt optional packages in LEAN_PATH. Lean itself
    # rejects missing imports while retaining the supplied resolution order.
    return paths


def module_paths(files: dict[str, str]) -> dict[str, Path]:
    paths = {}
    for name in sorted(files):
        if not name.endswith(".lean") or name == "lakefile.lean":
            continue
        p = Path(name)
        parts = p.with_suffix("").parts
        if any("." in x or "\\" in x or x.startswith("-") or "\n" in x for x in parts):
            raise ValueError(f"Ambiguous Lean module path {p}")
        paths[".".join(parts)] = p
    if not paths:
        raise ValueError("SRC contains no Lean modules")
    return paths
