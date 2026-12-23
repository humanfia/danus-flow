"""Minimal async file-system adapter bridging ``FilesEnvMixin`` and local ``Path``."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from hmz.flows import EnvFileNotFound, FilesEnvMixin


class AsyncFS(Protocol):
    """Minimal read/write text file protocol used by FactGraph and Memory stores."""

    async def read_text(self, rel_path: str) -> str | None: ...

    async def write_text(self, rel_path: str, content: str) -> None: ...


class EnvFS:
    """``AsyncFS`` backed by an hmz ``FilesEnvMixin`` environment."""

    def __init__(self, env: FilesEnvMixin, prefix: str = "") -> None:
        self._env = env
        self._prefix = prefix.strip("/")

    def _resolve(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self._prefix}/{clean}" if self._prefix else clean

    async def read_text(self, rel_path: str) -> str | None:
        try:
            data = await self._env.read(self._resolve(rel_path))
        except EnvFileNotFound:
            return None
        return data.decode("utf-8")

    async def write_text(self, rel_path: str, content: str) -> None:
        await self._env.write(self._resolve(rel_path), content.encode("utf-8"))


class PathFS:
    """``AsyncFS`` backed by a local ``pathlib.Path`` (handy for unit tests)."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    async def read_text(self, rel_path: str) -> str | None:
        target = self._root / rel_path.lstrip("/")
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8")

    async def write_text(self, rel_path: str, content: str) -> None:
        target = self._root / rel_path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
