"""Minimal async file-system adapter bridging ``FilesEnvMixin`` and local ``Path``."""

from __future__ import annotations

import contextlib
import shutil
from pathlib import Path
from typing import Protocol

from hmz.flows import EnvFileNotFound, FilesEnvMixin


class AsyncFS(Protocol):
    """Minimal read/write/delete text file protocol used by FactGraph and Memory stores."""

    async def read_text(self, rel_path: str) -> str | None: ...

    async def write_text(self, rel_path: str, content: str) -> None: ...

    async def delete(self, rel_path: str) -> None: ...


class EnvFS:
    """``AsyncFS`` backed by an hmz ``FilesEnvMixin`` environment."""

    def __init__(self, env: FilesEnvMixin, prefix: str = "") -> None:
        self._env = env
        self._prefix = prefix.strip("/")

    def _resolve(self, rel_path: str) -> str:
        clean = rel_path.strip().lstrip("/")
        if clean.startswith("./"):
            clean = clean[2:]
        return f"{self._prefix}/{clean}" if self._prefix and clean else clean

    async def read_text(self, rel_path: str) -> str | None:
        resolved = self._resolve(rel_path)
        if not resolved:
            return None
        try:
            data = await self._env.read(resolved)
        except EnvFileNotFound:
            return None
        return data.decode("utf-8")

    async def write_text(self, rel_path: str, content: str) -> None:
        resolved = self._resolve(rel_path)
        if not resolved:
            raise ValueError(f"refusing to write empty relative path: {rel_path!r}")
        await self._env.write(resolved, content.encode("utf-8"))

    async def delete(self, rel_path: str) -> None:
        resolved = self._resolve(rel_path)
        if not resolved or resolved == "." or ".." in Path(resolved).parts:
            return
        remove_fn = getattr(self._env, "remove", None)
        if callable(remove_fn):
            with contextlib.suppress(EnvFileNotFound):
                await remove_fn(resolved)
            return
        exec_fn = getattr(self._env, "exec", None)
        if callable(exec_fn):
            await exec_fn(["rm", "-rf", "--", resolved])


class PathFS:
    """``AsyncFS`` backed by a local ``pathlib.Path`` (handy for unit tests)."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    async def read_text(self, rel_path: str) -> str | None:
        clean = rel_path.strip().lstrip("/")
        if not clean:
            return None
        target = self._root / clean
        if not target.is_file():
            return None
        return target.read_text(encoding="utf-8")

    async def write_text(self, rel_path: str, content: str) -> None:
        clean = rel_path.strip().lstrip("/")
        if not clean:
            raise ValueError(f"refusing to write empty relative path: {rel_path!r}")
        target = self._root / clean
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    async def delete(self, rel_path: str) -> None:
        clean = rel_path.strip().lstrip("/")
        if not clean or clean == "." or ".." in Path(clean).parts:
            return
        target = self._root / clean
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target, ignore_errors=True)
        else:
            target.unlink(missing_ok=True)
