"""Zero-config 4-tier Seele runtime lifecycle manager and typed CLI client.

Interacts with Seele exclusively through its standard CLI protocol:
  - ``seele manager start [--listen <endpoint>]``
  - ``seele worker start --join <endpoint>``
  - ``seele build [--force] --json <path>``
  - ``seele search [-k N] --json [--] <query>``
  - Environment variables ``SEELE_ENDPOINT`` and ``SEELE_ACCOUNT``.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import json
import os
import re
import secrets
import shlex
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from hmz.flows import (
    ComputeEnvMixin,
    Env,
    EnvPool,
    FilesEnvMixin,
    ImageEnvMixin,
    LocalEnv,
    ScratchDirEnvMixin,
    ShellEnvMixin,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin, ScratchDirEnvMixin):
    """Local project workspace supporting shell commands, file I/O, and scratch dirs."""


class SeeleNode(Env, ShellEnvMixin, FilesEnvMixin, ImageEnvMixin, ComputeEnvMixin):
    """Remote or containerized compute node capable of running Seele daemons."""


class SeeleNodePool(EnvPool[SeeleNode]):
    """Pool of Seele compute nodes for multi-node cluster orchestration."""


SeeleTier = Literal["existing", "pool", "node", "local"]
SeeleModuleState = Literal["built", "cached", "failed", "infra"]

STANDARD_LEAN_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)
PROTECTED_SEARCH_SOURCES: frozenset[str] = frozenset(
    {"mathlib", "core", "std", "init", "batteries", "lean4"}
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_SORRY_RE = re.compile(
    r"(?:declaration uses [`'\"]?sorry[`'\"]?|\bsorryAx\b|\buses sorry\b|\badmit\b)",
    re.IGNORECASE,
)
_AXIOM_LIST_RE = re.compile(
    r"depends on (?:non-standard )?axioms?(?:\s+that\s+are\s+not\s+allowed)?:\s*(?:\[([^\]]*)\]|([^\n]+))",
    re.IGNORECASE,
)
_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_ENDPOINT_RE = re.compile(r"((?:tcp|unix)://[^\s\"']+)")


@dataclass(frozen=True)
class SeeleMessage:
    """One diagnostic message reported by ``seele build --json``."""

    severity: str
    text: str
    file: str = ""
    line: int | None = None
    column: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleMessage:
        pos = data.get("pos") or {}
        return cls(
            severity=str(data.get("severity", "info")),
            text=str(data.get("text", "")),
            file=str(data.get("file", "")),
            line=pos.get("line") if isinstance(pos, dict) else None,
            column=pos.get("column") if isinstance(pos, dict) else None,
        )


@dataclass(frozen=True)
class SeeleModuleResult:
    """Build outcome for a single Lean 4 module."""

    name: str
    state: SeeleModuleState
    messages: tuple[SeeleMessage, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleModuleResult:
        raw_state = str(data.get("state", "failed"))
        state: SeeleModuleState = (
            raw_state  # type: ignore[assignment]
            if raw_state in ("built", "cached", "failed", "infra")
            else "failed"
        )
        raw_msgs = data.get("messages") or []
        msgs = tuple(SeeleMessage.from_dict(m) for m in raw_msgs if isinstance(m, dict))
        return cls(name=str(data.get("name", "")), state=state, messages=msgs)


@dataclass(frozen=True)
class SeeleBuildResult:
    """Structured result from ``seele build [--force] --json <path>``."""

    status: Literal["ok", "failed"]
    modules: tuple[SeeleModuleResult, ...] = ()
    files: tuple[dict[str, str], ...] = ()
    error: str | None = None
    attempts: int = 1

    @property
    def has_infra_failure(self) -> bool:
        """True if any module failed due to transient infrastructure error."""
        return any(m.state == "infra" for m in self.modules)

    @property
    def diagnostic_texts(self) -> list[str]:
        texts = [m.text for mod in self.modules for m in mod.messages if m.text]
        if self.error:
            texts.append(self.error)
        return texts

    @property
    def nonstandard_axioms(self) -> list[str]:
        """Any non-standard Lean axioms reported in diagnostics."""
        bad: list[str] = []
        for text in self.diagnostic_texts:
            for match in _AXIOM_LIST_RE.finditer(text):
                raw_group = (
                    match.group(1) if match.group(1) is not None else match.group(2)
                )
                for raw in (raw_group or "").split(","):
                    axiom = raw.strip().strip("'\"`")
                    if axiom and axiom not in STANDARD_LEAN_AXIOMS and axiom not in bad:
                        bad.append(axiom)
        return bad

    @property
    def uses_sorry(self) -> bool:
        """True if diagnostics report ``sorry`` / ``sorryAx`` / ``admit``."""
        return any(_SORRY_RE.search(t) for t in self.diagnostic_texts)

    @property
    def is_kernel_sound(self) -> bool:
        """True iff build succeeded with zero ``sorry``, no infra fault, and standard axioms only."""
        return (
            self.status == "ok"
            and not self.has_infra_failure
            and not self.uses_sorry
            and not self.nonstandard_axioms
        )

    def rejection_reason(self) -> str:
        """Concise human-readable reason why this build was not kernel-sound."""
        if self.is_kernel_sound:
            return ""
        if self.uses_sorry:
            return "kernel_reject: declaration uses sorry/admit"
        bad_axioms = self.nonstandard_axioms
        if bad_axioms:
            return f"kernel_reject: non-standard axioms {bad_axioms}"
        if self.has_infra_failure:
            return "infra_failure: seele build reported infra state"
        errors = [
            f"{m.file}:{m.line}: {m.text}" if m.file and m.line else m.text
            for mod in self.modules
            for m in mod.messages
            if m.severity.lower() == "error"
        ]
        if errors:
            return "; ".join(errors[:5])
        if self.error:
            return self.error
        return "seele build failed"

    @classmethod
    def from_json(
        cls, raw: str, *, exit_code: int = 0, stderr: str = "", attempts: int = 1
    ) -> SeeleBuildResult:
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            return cls(
                status="failed",
                error=f"invalid JSON from seele build: {exc}; stderr={stderr.strip()}",
                attempts=attempts,
            )
        if not isinstance(payload, dict):
            return cls(
                status="failed",
                error="unexpected non-object JSON from seele build",
                attempts=attempts,
            )
        raw_status = str(payload.get("status", "failed"))
        status: Literal["ok", "failed"] = (
            "ok" if raw_status == "ok" and exit_code == 0 else "failed"
        )
        modules = tuple(
            SeeleModuleResult.from_dict(m)
            for m in (payload.get("modules") or [])
            if isinstance(m, dict)
        )
        files = tuple(
            {str(k): str(v) for k, v in f.items()}
            for f in (payload.get("files") or [])
            if isinstance(f, dict)
        )
        error = payload.get("error")
        if error is None and status == "failed" and stderr.strip() and not modules:
            error = stderr.strip()
        return cls(
            status=status,
            modules=modules,
            files=files,
            error=str(error) if error is not None else None,
            attempts=attempts,
        )


@dataclass(frozen=True)
class SeeleSearchHit:
    """One theorem/declaration search result from ``seele search --json``."""

    name: str
    module: str = ""
    source: str = "mathlib"
    signature: str = ""
    doc: str = ""
    score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleSearchHit:
        known = {
            "name",
            "module",
            "source",
            "signature",
            "statement",
            "type",
            "doc",
            "docstring",
            "score",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        raw_sig = (
            data.get("signature") or data.get("statement") or data.get("type") or ""
        )
        raw_doc = data.get("docstring")
        if raw_doc is None and isinstance(data.get("doc"), str):
            raw_doc = data["doc"]
        elif isinstance(data.get("doc"), int):
            extra["doc_id"] = data["doc"]
        return cls(
            name=str(data.get("name") or ""),
            module=str(data.get("module") or ""),
            source=str(data.get("source") or "mathlib"),
            signature=str(raw_sig),
            doc=str(raw_doc or ""),
            score=float(data.get("score", 0.0) or 0.0),
            extra=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "module": self.module,
            "source": self.source,
            "signature": self.signature,
            "score": self.score,
        }
        if self.doc:
            out["doc"] = self.doc
        if self.extra:
            out.update(self.extra)
        return out


def _unwrap_search_hits(payload: Any) -> list[dict[str, Any]]:
    """Unwrap Seele's ``list[QueryResult]`` output while preserving flat list/dict forms."""
    raw_items: list[Any]
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        candidates = payload.get("results") or payload.get("hits") or []
        raw_items = list(candidates) if isinstance(candidates, list) else []
    else:
        return []

    hits: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        nested = item.get("hits")
        if isinstance(nested, list) and "name" not in item:
            hits.extend(h for h in nested if isinstance(h, dict))
        else:
            hits.append(item)
    return hits


def _normalize_problem_tokens(text: str) -> str:
    decamel = _CAMEL_BOUNDARY_RE.sub("_", text)
    return "_".join(tok for tok in _TOKEN_SPLIT_RE.split(decamel.lower()) if tok)


def build_excluded_sources(
    *,
    exclude_same_problem: str = "",
    exclude_sources: Sequence[str] = (),
) -> tuple[str, ...]:
    """Normalize benchmark anti-same-problem Seele search exclusion patterns."""
    seen: list[str] = []
    for raw in (*exclude_sources, exclude_same_problem):
        cleaned = str(raw or "").strip()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return tuple(seen)


def _hit_matches_exclusion(
    item: dict[str, Any],
    *,
    patterns: tuple[str, ...],
    own_account: str = "",
) -> bool:
    if not patterns:
        return False
    source_raw = str(item.get("source") or "").strip().lower()
    dataset_raw = str(item.get("dataset") or "").strip().lower()
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    hit_account = str(
        item.get("account") or meta.get("account") or ""  # type: ignore[union-attr]
    ).strip()

    # Always preserve standard Mathlib / Lean core hits and the current run's own build index.
    is_protected_library = (
        source_raw in PROTECTED_SEARCH_SOURCES
        or dataset_raw in PROTECTED_SEARCH_SOURCES
    )
    if (
        own_account
        and hit_account == own_account
        and source_raw in ("build", "library", "")
    ):
        return False

    source_fields = [
        str(item.get(k) or "")
        for k in ("source", "dataset", "account", "origin", "collection")
    ]
    if isinstance(meta, dict):
        source_fields.extend(
            str(meta.get(k) or "")
            for k in ("source", "dataset", "account", "repo", "project", "package")
        )
    ident_fields = (
        []
        if is_protected_library
        else [
            str(item.get(k) or "")
            for k in ("module", "name", "project", "package", "repo", "file", "path")
        ]
    )

    haystacks_raw = [s.lower() for s in (*source_fields, *ident_fields) if s]
    haystacks_norm = [
        norm
        for s in (*source_fields, *ident_fields)
        if (norm := _normalize_problem_tokens(s))
    ]

    for pat in patterns:
        pat_low = pat.lower()
        pat_norm = _normalize_problem_tokens(pat)
        if pat_low and any(pat_low in h for h in haystacks_raw):
            return True
        if len(pat_norm) >= 3 and any(pat_norm in h for h in haystacks_norm):
            return True
    return False


class SeeleClient:
    """Typed async client wrapping ``seele build`` and ``seele search``."""

    def __init__(
        self,
        exec_env: ShellEnvMixin,
        *,
        endpoint: str,
        account: str,
        tier: SeeleTier,
        max_infra_retries: int = 2,
        retry_delay_seconds: float = 0.05,
        exclude_sources: Sequence[str] = (),
        exclude_same_problem: str = "",
    ) -> None:
        self.exec_env = exec_env
        self.endpoint = endpoint
        self.account = account
        self.tier = tier
        self.max_infra_retries = max(0, max_infra_retries)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)
        self.exclude_sources: tuple[str, ...] = tuple(
            str(s).strip() for s in exclude_sources if str(s).strip()
        )
        self.exclude_same_problem = exclude_same_problem.strip()

    @property
    def effective_excluded_sources(self) -> tuple[str, ...]:
        return build_excluded_sources(
            exclude_same_problem=self.exclude_same_problem,
            exclude_sources=self.exclude_sources,
        )

    def shell_env_assignment(self) -> str:
        """Return ``SEELE_ENDPOINT=... SEELE_ACCOUNT=...`` for shell prompts."""
        parts = [f"SEELE_ENDPOINT={self.endpoint}"]
        if self.account:
            parts.append(f"SEELE_ACCOUNT={self.account}")
        return " ".join(parts)

    def anti_copy_prompt_notice(self) -> str:
        """Prompt guard keeping online literature search ON while forbidding same-problem Lean copying."""
        patterns = self.effective_excluded_sources
        if not patterns:
            return ""
        return (
            "ANTI_SAME_PROBLEM_LEAN_GUARD: Online mathematical literature search (arXiv, "
            "Stacks Project, MathOverflow) is enabled, but NEVER copy or quote Lean code "
            f"from same-problem Seele sources matching {list(patterns)}.\n"
        )

    def _env_prefix(self) -> list[str]:
        return [
            "env",
            f"SEELE_ENDPOINT={self.endpoint}",
            f"SEELE_ACCOUNT={self.account}",
        ]

    async def build(self, path: str, *, force: bool = False) -> SeeleBuildResult:
        """Run ``seele build [--force] --json <path>`` with automatic ``infra`` retry."""
        attempts = 0
        last_result = SeeleBuildResult(status="failed", error="not executed")
        while attempts <= self.max_infra_retries:
            attempts += 1
            use_force = force or attempts > 1
            argv = [*self._env_prefix(), "seele", "build"]
            if use_force:
                argv.append("--force")
            argv.extend(["--json", path])
            res = await self.exec_env.exec(argv)
            last_result = SeeleBuildResult.from_json(
                res.stdout,
                exit_code=res.returncode,
                stderr=res.stderr,
                attempts=attempts,
            )
            if not last_result.has_infra_failure:
                return last_result
            if attempts <= self.max_infra_retries and self.retry_delay_seconds > 0:
                await asyncio.sleep(self.retry_delay_seconds)
        return last_result

    async def search(
        self,
        query: str,
        *,
        limit: int = 10,
        exclude_sources: Sequence[str] = (),
        exclude_same_problem: str = "",
    ) -> list[SeeleSearchHit]:
        """Run ``seele search -k <limit> --json -- <query>`` across mathlib and account library."""
        want_k = max(1, limit)
        patterns = build_excluded_sources(
            exclude_same_problem=exclude_same_problem or self.exclude_same_problem,
            exclude_sources=(*self.exclude_sources, *exclude_sources),
        )
        fetch_k = min(max(want_k * 4, want_k + 20), 100) if patterns else want_k
        argv = [
            *self._env_prefix(),
            "seele",
            "search",
            "-k",
            str(fetch_k),
            "--json",
            "--",
            query,
        ]
        res = await self.exec_env.exec(argv)
        if res.returncode != 0 or not res.stdout.strip():
            return []
        try:
            payload = json.loads(res.stdout)
        except json.JSONDecodeError:
            return []
        filtered = [
            x
            for x in _unwrap_search_hits(payload)
            if not _hit_matches_exclusion(
                x, patterns=patterns, own_account=self.account
            )
        ]
        return [SeeleSearchHit.from_dict(x) for x in filtered[:want_k]]


def parse_service_spec(spec: str) -> str | None:
    """Extract service name from ``@service[:<name>]`` or ``service[:<name>]``."""
    raw = spec.strip()
    if raw in ("@service", "service"):
        return "default"
    for prefix in ("@service:", "service:"):
        if raw.startswith(prefix):
            name = raw[len(prefix) :].strip()
            if not _SERVICE_NAME_RE.fullmatch(name):
                raise ValueError(f"invalid Seele service specifier: {spec!r}")
            return name
    return None


def _normalize_cli_endpoint(endpoint_url: str) -> str:
    """Normalize HTTP/WS service URLs to ``tcp://host:port`` for the ``seele`` CLI."""
    raw = endpoint_url.strip()
    if raw.startswith(("tcp://", "unix://")):
        return raw
    parsed = urlsplit(raw)
    if parsed.scheme in ("http", "ws") and parsed.hostname and parsed.port:
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        return f"tcp://{host}:{parsed.port}"
    return raw


def _post_lease_sync(
    *,
    host: str,
    port: int,
    use_tls: bool,
    path: str,
    token: str,
    lease_id: str,
) -> tuple[int, dict[str, Any]]:
    conn_cls = http.client.HTTPSConnection if use_tls else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=5.0)
    try:
        body = json.dumps({"lease_id": lease_id}).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with conn.getresponse() as resp:
            raw = resp.read(65536)
            data = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, data if isinstance(data, dict) else {}
    finally:
        conn.close()


class _StandaloneServiceBridge:
    """Stdlib-only loopback ``Bearer``-injecting TCP bridge + lease keeper for ``@service:<name>``."""

    def __init__(self, service_name: str, *, state_dir: Path | None = None) -> None:
        self.service_name = service_name
        self._state_dir = state_dir
        self._server: asyncio.Server | None = None
        self._hb_task: asyncio.Task[None] | None = None
        self._stop_ev = asyncio.Event()
        self._lease_active = False
        self._lease_id = f"danus-{os.getpid()}-{secrets.token_hex(8)}"
        self._upstream_host = ""
        self._upstream_port = 0
        self._upstream_tls = False
        self._token = ""
        self.endpoint = ""

    def _resolve_state_root(self) -> Path:
        if self._state_dir is not None:
            return self._state_dir
        configured = (
            os.environ.get("SEELE_SERVICE_STATE_DIR")
            or os.environ.get("HMZPROVER_SEELE_STATE_DIR")
            or "~/.local/state/hmzprover/seele-services"
        )
        return Path(configured).expanduser()

    async def __aenter__(self) -> _StandaloneServiceBridge:
        svc_dir = self._resolve_state_root() / self.service_name
        svc_file = svc_dir / "service.json"
        if not svc_file.is_file():
            raise RuntimeError(
                f"Seele service {self.service_name!r} is not published at {svc_file}"
            )
        record = json.loads(svc_file.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise RuntimeError(
                f"invalid Seele service metadata for {self.service_name!r}"
            )
        endpoint_url = str(
            record.get("endpoint_url") or record.get("endpoint") or ""
        ).strip()
        if not endpoint_url:
            raise RuntimeError(
                f"Seele service {self.service_name!r} has no endpoint_url"
            )
        if endpoint_url.startswith("unix://"):
            self.endpoint = endpoint_url
            return self

        token_file = svc_dir / "token"
        token = (
            token_file.read_text(encoding="utf-8").strip()
            if token_file.is_file()
            else ""
        )
        if not token:
            self.endpoint = _normalize_cli_endpoint(endpoint_url)
            return self

        parsed = urlsplit(endpoint_url)
        if not parsed.hostname or not parsed.port:
            raise RuntimeError(
                f"Seele service {self.service_name!r} endpoint missing host/port"
            )
        self._upstream_host = parsed.hostname
        self._upstream_port = parsed.port
        self._upstream_tls = parsed.scheme in ("https", "wss")
        self._token = token

        self._server = await asyncio.start_server(
            self._handle_client, host="127.0.0.1", port=0
        )
        sockets = self._server.sockets or []
        if not sockets:
            await self.__aexit__(None, None, None)
            raise RuntimeError("failed to bind local Seele service bridge")
        bind_host, bind_port = sockets[0].getsockname()[:2]
        self.endpoint = f"tcp://{bind_host}:{bind_port}"

        try:
            status, payload = await asyncio.to_thread(
                _post_lease_sync,
                host=self._upstream_host,
                port=self._upstream_port,
                use_tls=self._upstream_tls,
                path="/leases/acquire",
                token=self._token,
                lease_id=self._lease_id,
            )
            if status == 200:
                self._lease_active = True
                if isinstance(payload.get("lease_id"), str):
                    self._lease_id = payload["lease_id"]
                ttl = float(payload.get("ttl_seconds", 90.0) or 90.0)
                interval = min(max(ttl / 3.0, 1.0), 25.0)
                self._hb_task = asyncio.create_task(self._heartbeat_loop(interval))
            elif status != 404:
                raise RuntimeError(
                    f"Seele service {self.service_name!r} rejected lease acquire (HTTP {status})"
                )
        except Exception:
            await self.__aexit__(None, None, None)
            raise

        return self

    async def _heartbeat_loop(self, interval: float) -> None:
        while not self._stop_ev.is_set():
            try:
                await asyncio.wait_for(self._stop_ev.wait(), timeout=interval)
                return
            except TimeoutError:
                pass
            with contextlib.suppress(Exception):
                status, _ = await asyncio.to_thread(
                    _post_lease_sync,
                    host=self._upstream_host,
                    port=self._upstream_port,
                    use_tls=self._upstream_tls,
                    path="/leases/heartbeat",
                    token=self._token,
                    lease_id=self._lease_id,
                )
                if status == 404:
                    await asyncio.to_thread(
                        _post_lease_sync,
                        host=self._upstream_host,
                        port=self._upstream_port,
                        use_tls=self._upstream_tls,
                        path="/leases/acquire",
                        token=self._token,
                        lease_id=self._lease_id,
                    )

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = await asyncio.wait_for(client_reader.read(4096), timeout=15.0)
                if not chunk:
                    return
                buf.extend(chunk)
                if len(buf) > 65536:
                    return

            sep_idx = buf.index(b"\r\n\r\n")
            raw_head = bytes(buf[:sep_idx])
            rest = bytes(buf[sep_idx + 4 :])
            header_lines = raw_head.split(b"\r\n")
            lower_lines = [ln.lower() for ln in header_lines[1:]]
            has_auth = any(ln.startswith(b"authorization:") for ln in lower_lines)
            is_ws = any(
                ln.startswith(b"upgrade:") and b"websocket" in ln for ln in lower_lines
            )
            out_lines = list(header_lines)
            if not has_auth:
                out_lines.append(f"Authorization: Bearer {self._token}".encode("ascii"))
            if not is_ws:
                out_lines = [
                    ln for ln in out_lines if not ln.lower().startswith(b"connection:")
                ]
                out_lines.append(b"Connection: close")
            rewritten = b"\r\n".join(out_lines) + b"\r\n\r\n" + rest

            ssl_ctx = ssl.create_default_context() if self._upstream_tls else None
            upstream_reader, upstream_writer = await asyncio.open_connection(
                self._upstream_host, self._upstream_port, ssl=ssl_ctx
            )
            upstream_writer.write(rewritten)
            await upstream_writer.drain()

            async def _pipe(
                src: asyncio.StreamReader, dst: asyncio.StreamWriter
            ) -> None:
                try:
                    while True:
                        data = await src.read(65536)
                        if not data:
                            break
                        dst.write(data)
                        await dst.drain()
                except OSError:
                    pass
                finally:
                    with contextlib.suppress(Exception):
                        if dst.can_write_eof():
                            dst.write_eof()

            await asyncio.gather(
                _pipe(client_reader, upstream_writer),
                _pipe(upstream_reader, client_writer),
            )
        except (TimeoutError, OSError):
            pass
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
                with contextlib.suppress(Exception):
                    await upstream_writer.wait_closed()
            client_writer.close()
            with contextlib.suppress(Exception):
                await client_writer.wait_closed()

    async def __aexit__(self, *_exc: object) -> None:
        self._stop_ev.set()
        if self._hb_task is not None:
            self._hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._hb_task
            self._hb_task = None
        if self._lease_active:
            self._lease_active = False
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    _post_lease_sync,
                    host=self._upstream_host,
                    port=self._upstream_port,
                    use_tls=self._upstream_tls,
                    path="/leases/release",
                    token=self._token,
                    lease_id=self._lease_id,
                )
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None


async def _resolve_tier1_endpoint(spec: str, stack: AsyncExitStack) -> str:
    """Resolve Tier-1 endpoint specs (``tcp://``, ``unix://``, ``@<file>``, ``@service:<name>``)."""
    raw = spec.strip()
    if raw.startswith("@") and parse_service_spec(raw) is None:
        ep_file = Path(raw[1:]).expanduser()
        lines = [
            ln.strip()
            for ln in ep_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            raise ValueError(f"Seele endpoint file is empty: {ep_file}")
        raw = lines[0]

    service_name = parse_service_spec(raw)
    if service_name is not None:
        try:
            from hmzprover.seele_service.client import (  # type: ignore[import-not-found]
                SeeleServiceSession,
            )
        except ImportError:
            SeeleServiceSession = None

        if SeeleServiceSession is not None:
            try:
                session = await stack.enter_async_context(
                    SeeleServiceSession(service_name)
                )
                return str(session.endpoint)
            except Exception as primary_exc:
                fallback = _StandaloneServiceBridge(service_name)
                svc_file = (
                    fallback._resolve_state_root() / service_name / "service.json"
                )
                if not svc_file.is_file():
                    raise primary_exc
                try:
                    bridge = await stack.enter_async_context(fallback)
                    return bridge.endpoint
                except Exception:
                    raise primary_exc from None

        bridge = await stack.enter_async_context(_StandaloneServiceBridge(service_name))
        return bridge.endpoint

    return _normalize_cli_endpoint(raw)


async def _start_manager(
    env: ShellEnvMixin,
    *,
    endpoint: str | None = None,
    fallback_endpoint: str = "tcp://127.0.0.1:29500",
) -> str:
    """Start ``seele manager start`` in the background and return its endpoint."""
    if endpoint:
        quoted = shlex.quote(endpoint)
        cmd = (
            f"seele manager start --listen {quoted} >.seele_manager.out 2>&1 & "
            "echo $! > .seele_manager.pid"
        )
        await env.exec(["sh", "-c", cmd])
        return endpoint
    res = await env.exec(
        [
            "sh",
            "-c",
            "seele manager start --listen tcp://0.0.0.0:29500 >.seele_manager.out 2>&1 & "
            "echo $! > .seele_manager.pid; "
            "cat .seele_manager.out 2>/dev/null || true",
        ]
    )
    match = _ENDPOINT_RE.search(f"{res.stdout}\n{res.stderr}")
    if match:
        return match.group(1)
    if res.stdout.strip():
        try:
            data = json.loads(res.stdout.splitlines()[0])
            if isinstance(data, dict) and data.get("endpoint"):
                return str(data["endpoint"])
        except json.JSONDecodeError:
            pass
    return fallback_endpoint


async def _start_worker(env: ShellEnvMixin, *, endpoint: str, index: int = 0) -> None:
    """Start ``seele worker start --join <endpoint>`` in the background."""
    pid_file = f".seele_worker_{index}.pid"
    quoted = shlex.quote(endpoint)
    cmd = f"seele worker start --join {quoted} >/dev/null 2>&1 & echo $! > {pid_file}"
    await env.exec(["sh", "-c", cmd])


async def _stop_daemons(env: ShellEnvMixin) -> None:
    """Best-effort shutdown of background Seele manager/worker processes."""
    await env.exec(
        [
            "sh",
            "-c",
            "for f in .seele_worker_*.pid .seele_manager.pid; do "
            '[ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null || true; '
            'rm -f "$f"; '
            "done",
        ]
    )


@asynccontextmanager
async def open_seele(
    workspace: Workspace,
    *,
    seele: SeeleNode | None = None,
    seele_pool: SeeleNodePool | None = None,
    endpoint: str | None = None,
    account: str = "danus",
    workers: int = 1,
    max_infra_retries: int = 2,
    retry_delay_seconds: float = 0.05,
    exclude_sources: Sequence[str] = (),
    exclude_same_problem: str = "",
) -> AsyncIterator[SeeleClient]:
    """Bootstrap and tear down a Seele runtime across the 4 zero-config tiers.

    - Tier 1 (``existing``): Use explicit ``endpoint`` or ``SEELE_ENDPOINT``
      (including ``@service:<name>`` shared-service bridges and ``@<file>``).
    - Tier 2 (``pool``): Acquire 1 manager + ``workers`` worker nodes from ``seele_pool``.
    - Tier 3 (``node``): Start manager + worker inside the single ``seele`` node.
    - Tier 4 (``local``): Start ephemeral manager (``unix://`` socket) + worker inside
      ``workspace.derive_scratch("seele")``.
    """
    configured_endpoint = (endpoint or os.environ.get("SEELE_ENDPOINT") or "").strip()

    # Tier 1: Existing cluster (URL, @<file>, or @service:<name>)
    if configured_endpoint:
        async with AsyncExitStack() as stack:
            resolved_endpoint = await _resolve_tier1_endpoint(
                configured_endpoint, stack
            )
            yield SeeleClient(
                workspace,
                endpoint=resolved_endpoint,
                account=account,
                tier="existing",
                max_infra_retries=max_infra_retries,
                retry_delay_seconds=retry_delay_seconds,
                exclude_sources=exclude_sources,
                exclude_same_problem=exclude_same_problem,
            )
        return

    # Tier 2: Multi-node EnvPool cluster
    if seele_pool is not None:
        async with AsyncExitStack() as stack:
            manager_node = await stack.enter_async_context(seele_pool.acquire())
            cluster_endpoint = await _start_manager(manager_node)
            worker_nodes: list[SeeleNode] = []
            try:
                for idx in range(max(1, workers)):
                    node = await stack.enter_async_context(seele_pool.acquire())
                    worker_nodes.append(node)
                    await _start_worker(node, endpoint=cluster_endpoint, index=idx)
                yield SeeleClient(
                    workspace,
                    endpoint=cluster_endpoint,
                    account=account,
                    tier="pool",
                    max_infra_retries=max_infra_retries,
                    retry_delay_seconds=retry_delay_seconds,
                    exclude_sources=exclude_sources,
                    exclude_same_problem=exclude_same_problem,
                )
            finally:
                for node in worker_nodes:
                    await _stop_daemons(node)
                await _stop_daemons(manager_node)
        return

    # Tier 3: Single SeeleNode
    if seele is not None:
        node_endpoint = await _start_manager(seele, endpoint="tcp://127.0.0.1:29500")
        try:
            for idx in range(max(1, workers)):
                await _start_worker(seele, endpoint=node_endpoint, index=idx)
            yield SeeleClient(
                seele,
                endpoint=node_endpoint,
                account=account,
                tier="node",
                max_infra_retries=max_infra_retries,
                retry_delay_seconds=retry_delay_seconds,
                exclude_sources=exclude_sources,
                exclude_same_problem=exclude_same_problem,
            )
        finally:
            await _stop_daemons(seele)
        return

    # Tier 4: Zero-config LocalEnv ephemeral scratch
    async with workspace.derive_scratch("seele") as scratch:
        pwd_res = await scratch.exec(["pwd"])
        scratch_dir = pwd_res.stdout.strip() or ".seele_scratch"
        sock_endpoint = f"unix://{scratch_dir}/seele.sock"
        await _start_manager(scratch, endpoint=sock_endpoint)
        try:
            for idx in range(max(1, workers)):
                await _start_worker(scratch, endpoint=sock_endpoint, index=idx)
            yield SeeleClient(
                workspace,
                endpoint=sock_endpoint,
                account=account,
                tier="local",
                max_infra_retries=max_infra_retries,
                retry_delay_seconds=retry_delay_seconds,
                exclude_sources=exclude_sources,
                exclude_same_problem=exclude_same_problem,
            )
        finally:
            await _stop_daemons(scratch)
