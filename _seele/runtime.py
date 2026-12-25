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
import base64
import contextlib
import hashlib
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
from typing import TYPE_CHECKING, Any, Literal, cast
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
StockCompatMode = Literal["auto", "scheme_c_v3", "off"]

_STOCK_UNSUPPORTED_RC = 204
_DIAG_LINE_RE = re.compile(
    r"^([^:\n]+\.lean):(\d+)(?::(\d+))?:\s*(?:(error|warning|info):\s*)?(.*)$",
    re.DOTALL,
)

_STOCK_SH_BOOTSTRAP = (
    "s=$(command -v seele 2>/dev/null || true); "
    'py=""; '
    'if [ -n "$s" ] && [ -x "${s%/*}/python" ]; then py="${s%/*}/python"; '
    'elif command -v python3 >/dev/null 2>&1; then py="python3"; '
    "else exit 204; fi; "
    'exec "$py" -c "$1" "$2" "$3"'
)

_STOCK_COMPAT_PY_SCRIPT = """
import json, os, secrets, sys

try:
    from seele.build import cli as _c
    from seele.rpc.client import RpcError
except Exception as exc:
    sys.stderr.write(f"seele python rpc unavailable: {exc}\\n")
    raise SystemExit(204)

opts = json.loads(sys.argv[1])
target = sys.argv[2]
kind, data = _c._blob(target)
parts = []


def _heard(method, params):
    if method == "build.modules" and isinstance(params, dict):
        parts.append(params)


with _c._connect() as client:
    client = _c._route(client)
    blob_id = _c._upload(client, data)
    params = {
        "kind": kind,
        "submission": secrets.token_hex(16),
        "account": os.environ.get("SEELE_ACCOUNT", ""),
        "blob": blob_id,
        "stock_compat_mode": str(opts.get("stock_compat_mode") or "scheme_c_v3"),
    }
    if opts.get("force"):
        params["force"] = True
    mods = [str(m) for m in (opts.get("stock_compat_modules") or []) if str(m).strip()]
    if mods:
        params["stock_compat_modules"] = mods
    if opts.get("check_nanoda"):
        params["check_nanoda"] = True
        params["nanoda_mode"] = str(opts.get("nanoda_mode") or "auto_repair")

    while True:
        try:
            raw = client.call("build.submit", params, on_notify=_heard)
            break
        except RpcError as exc:
            msg = str(exc).lower()
            if exc.code == -32602 and "check_nanoda" in params and "nanoda" in msg:
                params.pop("check_nanoda", None)
                params.pop("nanoda_mode", None)
                params["submission"] = secrets.token_hex(16)
                parts.clear()
                continue
            if (
                exc.code == -32602
                and "stock_compat_modules" in params
                and "stock_compat_modules" in msg
            ):
                params.pop("stock_compat_modules", None)
                params["submission"] = secrets.token_hex(16)
                parts.clear()
                continue
            if exc.code in (-32601, -32602) and "stock_compat" in msg:
                sys.stderr.write(f"scheme_c_v3 unsupported by endpoint: {exc}\\n")
                raise SystemExit(204)
            raise

out = _c.reassemble(raw, parts) if isinstance(raw, dict) else raw
if isinstance(out, dict) and "scheme_c_results" not in out:
    merged_sc = {}
    for part in parts:
        sc = part.get("scheme_c_results")
        if isinstance(sc, dict):
            merged_sc.update(sc)
    if isinstance(raw, dict) and isinstance(raw.get("scheme_c_results"), dict):
        merged_sc.update(raw["scheme_c_results"])
    if merged_sc:
        out["scheme_c_results"] = merged_sc
sys.stdout.write(json.dumps(out) + "\\n")
raise SystemExit(0 if isinstance(out, dict) and out.get("status") == "ok" else 1)
"""


def normalize_stock_compat(mode: str | None) -> StockCompatMode:
    """Validate and normalize ``stock_compat`` configuration values."""
    if mode is None or not str(mode).strip():
        return "auto"
    clean = str(mode).strip().lower()
    if clean in ("auto", "scheme_c_v3", "off"):
        return cast("StockCompatMode", clean)
    raise ValueError(
        f"unsupported stock_compat mode {mode!r}; expected 'auto', 'scheme_c_v3', or 'off'"
    )


def resolve_stock_compat_setting(
    stock_compat: str | None = "auto",
    *,
    env_value: str | None = None,
) -> StockCompatMode:
    """Combine explicit ``stock_compat`` parameter with ``SEELE_STOCK_COMPAT`` env override."""
    normalized = normalize_stock_compat(stock_compat)
    if normalized != "auto":
        return normalized
    raw_env = (
        os.environ.get("SEELE_STOCK_COMPAT", "") if env_value is None else env_value
    )
    if raw_env and raw_env.strip():
        return normalize_stock_compat(raw_env)
    return "auto"


def _is_live_rpc_exec_env(exec_env: Any, *, service_backed: bool = False) -> bool:
    """Return True for live Seele RPC / ``@service:`` sessions, False for unit-test mocks."""
    if service_backed:
        return True
    driver = getattr(exec_env, "_driver", None)
    if driver is None:
        return False
    cls = type(driver)
    if cls.__name__ == "FakeEnvDriver" or cls.__module__.endswith(".fakes"):
        return False
    return cls.__module__.startswith("hmz.")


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
    """One diagnostic message reported by ``seele build --json`` or ``scheme_c_v3``."""

    severity: str
    text: str
    file: str = ""
    line: int | None = None
    column: int | None = None

    def format_diagnostic(self) -> str:
        """Render ``file:line[:col]: text`` when source coordinates are present."""
        if self.file and self.line is not None and self.column is not None:
            return f"{self.file}:{self.line}:{self.column}: {self.text}"
        if self.file and self.line is not None:
            return f"{self.file}:{self.line}: {self.text}"
        if self.file:
            return f"{self.file}: {self.text}"
        return self.text

    def strip_file_prefix(self, prefix: str) -> SeeleMessage:
        """Return a copy with ``prefix`` stripped from ``file`` (and ``text``)."""
        clean_prefix = prefix.strip().rstrip("/")
        if not clean_prefix:
            return self
        new_file = self.file
        for cand in (f"{clean_prefix}/", f"./{clean_prefix}/"):
            if new_file.startswith(cand):
                new_file = new_file[len(cand) :]
                break
        new_text = self.text.replace(f"{clean_prefix}/", "")
        if new_file == self.file and new_text == self.text:
            return self
        return SeeleMessage(
            severity=self.severity,
            text=new_text,
            file=new_file,
            line=self.line,
            column=self.column,
        )

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        default_file: str = "",
        default_severity: str = "info",
    ) -> SeeleMessage:
        pos = data.get("pos") if isinstance(data.get("pos"), dict) else {}
        raw_line = pos.get("line") if pos.get("line") is not None else data.get("line")
        raw_col = (
            pos.get("column") if pos.get("column") is not None else data.get("column")
        )
        raw_text = data.get("text")
        if raw_text is None:
            raw_text = data.get("message")
        if raw_text is None:
            raw_text = data.get("data")
        return cls(
            severity=str(data.get("severity") or default_severity),
            text=str(raw_text or ""),
            file=str(data.get("file") or default_file or ""),
            line=int(raw_line) if isinstance(raw_line, int) else None,
            column=int(raw_col) if isinstance(raw_col, int) else None,
        )

    @classmethod
    def from_any(
        cls,
        raw: Any,
        *,
        default_file: str = "",
        default_severity: str = "error",
    ) -> SeeleMessage | None:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, dict):
            msg = cls.from_dict(
                raw, default_file=default_file, default_severity=default_severity
            )
            return msg if msg.text else None
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped:
                return None
            match = _DIAG_LINE_RE.match(stripped)
            if match:
                return cls(
                    severity=str(match.group(4) or default_severity),
                    text=match.group(5).strip(),
                    file=match.group(1),
                    line=int(match.group(2)),
                    column=int(match.group(3)) if match.group(3) else None,
                )
            return cls(severity=default_severity, text=stripped, file=default_file)
        return None


def _decode_adapted_source(
    module: str,
    row: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Decode and SHA-256-check adapted Stock Lean source from a ``scheme_c`` entry."""
    post_sha = str(row.get("post_sha256") or "").strip().lower()
    raw_bytes: bytes | None = None
    b64_val = row.get("adapted_bytes_b64")
    if isinstance(b64_val, str) and b64_val.strip():
        try:
            raw_bytes = base64.b64decode(b64_val, validate=True)
        except Exception as exc:
            return None, f"scheme_c_v3 invalid adapted_bytes_b64 for {module}: {exc}"
    elif isinstance(row.get("adapted_bytes"), bytes):
        raw_bytes = row["adapted_bytes"]
    else:
        for key in ("adapted_source", "adapted_content", "adapted_bytes"):
            val = row.get(key)
            if isinstance(val, str):
                raw_bytes = val.encode("utf-8")
                break

    if raw_bytes is None:
        return None, None
    if post_sha:
        actual_sha = hashlib.sha256(raw_bytes).hexdigest().lower()
        if actual_sha != post_sha:
            return (
                None,
                f"scheme_c_v3 adapted SHA-256 mismatch for {module}: "
                f"expected {post_sha}, got {actual_sha}",
            )
    try:
        return raw_bytes.decode("utf-8"), None
    except UnicodeDecodeError as exc:
        return (
            None,
            f"scheme_c_v3 adapted source for {module} is not valid UTF-8: {exc}",
        )


@dataclass(frozen=True)
class SeeleSchemeCResult:
    """Stock Lean ``scheme_c_v3`` (+ optional Nanoda) result for one module."""

    module: str
    status: str
    stock_verified: bool | None = None
    source_modified: bool = False
    adapted_source: str | None = None
    post_sha256: str = ""
    verifier_fault: str = ""
    diagnostics: tuple[SeeleMessage, ...] = ()
    nanoda_verdict: str = ""
    nanoda_only_divergences: tuple[str, ...] = ()
    adapted_decode_error: str | None = None

    @property
    def default_lean_path(self) -> str:
        return f"{self.module.replace('.', '/')}.lean" if self.module else ""

    @property
    def is_infra(self) -> bool:
        return (
            bool(self.verifier_fault)
            or self.status in ("infra", "cancelled")
            or self.nanoda_verdict in ("infra", "error")
        )

    @property
    def nanoda_failed(self) -> bool:
        return bool(self.nanoda_only_divergences) or self.nanoda_verdict in (
            "fail",
            "failed",
            "rejected",
        )

    @property
    def is_sound(self) -> bool:
        return (
            not self.is_infra
            and self.status in ("native_pass", "adapted_pass")
            and self.stock_verified is not False
            and not self.nanoda_failed
            and self.adapted_decode_error is None
            and (self.status != "adapted_pass" or self.adapted_source is not None)
        )

    def error_messages(self) -> tuple[SeeleMessage, ...]:
        """Return concrete Stock Lean / Nanoda error diagnostics for a failing module."""
        if self.is_sound:
            return ()
        errs = [
            m
            if m.severity.lower() == "error"
            else SeeleMessage(
                severity="error",
                text=m.text,
                file=m.file or self.default_lean_path,
                line=m.line,
                column=m.column,
            )
            for m in self.diagnostics
            if m.text
        ]
        if self.adapted_decode_error:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=self.adapted_decode_error,
                    file=self.default_lean_path,
                )
            )
        if self.status == "adapted_pass" and self.adapted_source is None and not errs:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=(
                        f"scheme_c_v3 reported adapted_pass for {self.module} "
                        "without adapted source text"
                    ),
                    file=self.default_lean_path,
                )
            )
        if self.nanoda_only_divergences:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=(
                        f"nanoda_only_divergences in {self.module}: "
                        f"{list(self.nanoda_only_divergences)}"
                    ),
                    file=self.default_lean_path,
                )
            )
        if self.nanoda_failed and not self.nanoda_only_divergences and not errs:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=f"nanoda verification failed for {self.module} ({self.nanoda_verdict})",
                    file=self.default_lean_path,
                )
            )
        if self.verifier_fault:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=f"scheme_c_v3 verifier_fault on {self.module}: {self.verifier_fault}",
                    file=self.default_lean_path,
                )
            )
        if not errs:
            errs.append(
                SeeleMessage(
                    severity="error",
                    text=(
                        f"stock_lean (scheme_c_v3) rejected {self.module} "
                        f"(status={self.status or 'failed'}, stock_verified={self.stock_verified})"
                    ),
                    file=self.default_lean_path,
                )
            )
        return tuple(errs)

    def strip_file_prefix(self, prefix: str) -> SeeleSchemeCResult:
        new_diags = tuple(d.strip_file_prefix(prefix) for d in self.diagnostics)
        if new_diags == self.diagnostics:
            return self
        return SeeleSchemeCResult(
            module=self.module,
            status=self.status,
            stock_verified=self.stock_verified,
            source_modified=self.source_modified,
            adapted_source=self.adapted_source,
            post_sha256=self.post_sha256,
            verifier_fault=self.verifier_fault,
            diagnostics=new_diags,
            nanoda_verdict=self.nanoda_verdict,
            nanoda_only_divergences=self.nanoda_only_divergences,
            adapted_decode_error=self.adapted_decode_error,
        )

    @classmethod
    def from_dict(cls, module: str, data: dict[str, Any]) -> SeeleSchemeCResult:
        mod_name = str(data.get("module") or module or "").strip()
        default_file = f"{mod_name.replace('.', '/')}.lean" if mod_name else ""
        status = str(data.get("status") or "failed").strip().lower()
        raw_sv = data.get("stock_verified")
        stock_verified = raw_sv if isinstance(raw_sv, bool) else None
        source_modified = bool(data.get("source_modified", False))
        verifier_fault = str(data.get("verifier_fault") or "").strip()
        post_sha256 = str(data.get("post_sha256") or "").strip().lower()
        adapted_source, adapted_err = _decode_adapted_source(mod_name, data)

        diags: list[SeeleMessage] = []
        raw_diags = data.get("diagnostics")
        if isinstance(raw_diags, list):
            for item in raw_diags:
                parsed = SeeleMessage.from_any(
                    item, default_file=default_file, default_severity="error"
                )
                if parsed is not None:
                    diags.append(parsed)
        elif isinstance(raw_diags, (dict, str)):
            parsed = SeeleMessage.from_any(
                raw_diags, default_file=default_file, default_severity="error"
            )
            if parsed is not None:
                diags.append(parsed)

        for fallback_key in ("error", "reason", "message"):
            fb_val = data.get(fallback_key)
            if isinstance(fb_val, str) and fb_val.strip() and not diags:
                parsed = SeeleMessage.from_any(
                    fb_val, default_file=default_file, default_severity="error"
                )
                if parsed is not None:
                    diags.append(parsed)

        nanoda_verdict = ""
        nanoda_chk = data.get("nanoda_check")
        if isinstance(nanoda_chk, dict):
            nanoda_verdict = (
                str(nanoda_chk.get("verdict") or nanoda_chk.get("status") or "")
                .strip()
                .lower()
            )
            for n_item in nanoda_chk.get("diagnostics") or []:
                parsed = SeeleMessage.from_any(
                    n_item, default_file=default_file, default_severity="error"
                )
                if parsed is not None:
                    diags.append(parsed)
            n_err = nanoda_chk.get("error") or nanoda_chk.get("reason")
            if isinstance(n_err, str) and n_err.strip():
                parsed = SeeleMessage.from_any(
                    n_err, default_file=default_file, default_severity="error"
                )
                if parsed is not None:
                    diags.append(parsed)

        raw_divs = data.get("nanoda_only_divergences")
        divs = (
            tuple(str(x) for x in raw_divs if str(x).strip())
            if isinstance(raw_divs, list)
            else ()
        )

        return cls(
            module=mod_name,
            status=status,
            stock_verified=stock_verified,
            source_modified=source_modified,
            adapted_source=adapted_source,
            post_sha256=post_sha256,
            verifier_fault=verifier_fault,
            diagnostics=tuple(diags),
            nanoda_verdict=nanoda_verdict,
            nanoda_only_divergences=divs,
            adapted_decode_error=adapted_err,
        )


@dataclass(frozen=True)
class SeeleModuleResult:
    """Build outcome for a single Lean 4 module."""

    name: str
    state: SeeleModuleState
    messages: tuple[SeeleMessage, ...] = ()

    def strip_file_prefix(self, prefix: str) -> SeeleModuleResult:
        new_msgs = tuple(m.strip_file_prefix(prefix) for m in self.messages)
        if new_msgs == self.messages:
            return self
        return SeeleModuleResult(name=self.name, state=self.state, messages=new_msgs)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeeleModuleResult:
        raw_state = str(data.get("state", "failed"))
        state: SeeleModuleState = (
            raw_state  # type: ignore[assignment]
            if raw_state in ("built", "cached", "failed", "infra")
            else "failed"
        )
        mod_name = str(data.get("name", ""))
        default_file = f"{mod_name.replace('.', '/')}.lean" if mod_name else ""
        raw_msgs = data.get("messages") or []
        msgs = tuple(
            SeeleMessage.from_dict(m, default_file=default_file)
            for m in raw_msgs
            if isinstance(m, dict)
        )
        return cls(name=mod_name, state=state, messages=msgs)


@dataclass(frozen=True)
class SeeleBuildResult:
    """Structured result from ``seele build`` or ``build.submit(scheme_c_v3)``."""

    status: Literal["ok", "failed"]
    modules: tuple[SeeleModuleResult, ...] = ()
    files: tuple[dict[str, str], ...] = ()
    error: str | None = None
    attempts: int = 1
    scheme_c_results: dict[str, SeeleSchemeCResult] = field(default_factory=dict)

    @property
    def has_infra_failure(self) -> bool:
        """True if any module or ``scheme_c`` verifier failed due to transient infra error."""
        return any(m.state == "infra" for m in self.modules) or any(
            sc.is_infra for sc in self.scheme_c_results.values()
        )

    @property
    def has_scheme_c_failure(self) -> bool:
        """True if any ``scheme_c_v3`` entry failed Stock Lean or Nanoda verification."""
        return any(not sc.is_sound for sc in self.scheme_c_results.values())

    @property
    def diagnostic_texts(self) -> list[str]:
        texts = [m.text for mod in self.modules for m in mod.messages if m.text]
        for sc in self.scheme_c_results.values():
            for d in sc.diagnostics:
                if d.text and d.text not in texts:
                    texts.append(d.text)
        if self.error:
            texts.append(self.error)
        return texts

    def error_diagnostics(self) -> list[str]:
        """Formatted error diagnostics across PaperLean and Stock Lean ``scheme_c_v3``."""
        seen: list[str] = []
        for mod in self.modules:
            for m in mod.messages:
                if m.severity.lower() == "error" and m.text:
                    rendered = m.format_diagnostic()
                    if rendered not in seen:
                        seen.append(rendered)
        for sc in self.scheme_c_results.values():
            if not sc.is_sound:
                for m in sc.error_messages():
                    rendered = m.format_diagnostic()
                    if rendered not in seen:
                        seen.append(rendered)
        if not seen and self.error:
            seen.append(self.error)
        return seen

    @property
    def adapted_sources(self) -> dict[str, str]:
        """Map module names to Stock-compatible source text for ``adapted_pass`` modules."""
        return {
            mod: sc.adapted_source
            for mod, sc in self.scheme_c_results.items()
            if sc.is_sound
            and sc.status == "adapted_pass"
            and sc.adapted_source is not None
        }

    def adapted_source_for(self, *candidates: str) -> str | None:
        """Return ``adapted_pass`` source text matching any module name or ``.lean`` path."""
        adapted = self.adapted_sources
        if not adapted:
            return None
        keys_to_try: list[str] = []
        for cand in candidates:
            clean = str(cand or "").strip().lstrip("./")
            if not clean:
                continue
            keys_to_try.append(clean)
            if clean.endswith(".lean"):
                keys_to_try.append(clean[:-5].replace("/", "."))
            else:
                keys_to_try.append(f"{clean.replace('.', '/')}.lean")
        for key in keys_to_try:
            if key in adapted:
                return adapted[key]
        for mod, src in adapted.items():
            rel_lean = f"{mod.replace('.', '/')}.lean"
            if rel_lean in keys_to_try:
                return src
        return None

    def strip_stage_prefix(self, stage_prefix: str) -> SeeleBuildResult:
        """Strip temporary staging directory prefix from all reported diagnostic paths."""
        clean_prefix = stage_prefix.strip().rstrip("/")
        if not clean_prefix:
            return self
        new_modules = tuple(m.strip_file_prefix(clean_prefix) for m in self.modules)
        new_sc = {
            k: v.strip_file_prefix(clean_prefix)
            for k, v in self.scheme_c_results.items()
        }
        new_err = (
            self.error.replace(f"{clean_prefix}/", "")
            if self.error is not None
            else None
        )
        return SeeleBuildResult(
            status=self.status,
            modules=new_modules,
            files=self.files,
            error=new_err,
            attempts=self.attempts,
            scheme_c_results=new_sc,
        )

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
        """True iff PaperLean and ``scheme_c_v3`` succeeded cleanly with standard axioms only."""
        return (
            self.status == "ok"
            and not self.has_infra_failure
            and not self.has_scheme_c_failure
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
            infra_msgs = [
                m.format_diagnostic()
                for mod in self.modules
                if mod.state == "infra"
                for m in mod.messages
                if m.text
            ]
            if infra_msgs:
                return f"infra_failure: {'; '.join(infra_msgs[:3])}"
            return "infra_failure: seele build reported infra state"
        errors = self.error_diagnostics()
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
        raw_modules = [m for m in (payload.get("modules") or []) if isinstance(m, dict)]
        modules_list = [SeeleModuleResult.from_dict(m) for m in raw_modules]

        raw_sc_map: dict[str, dict[str, Any]] = {}
        for m in raw_modules:
            m_name = str(m.get("name") or "").strip()
            m_sc = m.get("scheme_c_result")
            if m_name and isinstance(m_sc, dict):
                raw_sc_map[m_name] = m_sc
        top_sc = payload.get("scheme_c_results")
        if isinstance(top_sc, dict):
            for mod_name, row in top_sc.items():
                if isinstance(row, dict):
                    raw_sc_map[str(mod_name)] = row

        scheme_c_results = {
            mod_name: SeeleSchemeCResult.from_dict(mod_name, row)
            for mod_name, row in raw_sc_map.items()
        }

        mod_index = {m.name: idx for idx, m in enumerate(modules_list) if m.name}
        for mod_name, sc in scheme_c_results.items():
            if sc.is_sound:
                continue
            target_state: SeeleModuleState = "infra" if sc.is_infra else "failed"
            if not sc.is_infra:
                status = "failed"
            sc_errs = sc.error_messages()
            if mod_name in mod_index:
                idx = mod_index[mod_name]
                existing = modules_list[idx]
                merged_state: SeeleModuleState = (
                    "infra"
                    if existing.state == "infra" or target_state == "infra"
                    else "failed"
                )
                existing_keys = {(m.file, m.line, m.text) for m in existing.messages}
                merged_msgs = list(existing.messages)
                for err_msg in sc_errs:
                    key = (err_msg.file, err_msg.line, err_msg.text)
                    if key not in existing_keys:
                        merged_msgs.append(err_msg)
                        existing_keys.add(key)
                modules_list[idx] = SeeleModuleResult(
                    name=existing.name,
                    state=merged_state,
                    messages=tuple(merged_msgs),
                )
            else:
                mod_index[mod_name] = len(modules_list)
                modules_list.append(
                    SeeleModuleResult(
                        name=mod_name, state=target_state, messages=sc_errs
                    )
                )

        files = tuple(
            {str(k): str(v) for k, v in f.items()}
            for f in (payload.get("files") or [])
            if isinstance(f, dict)
        )
        error = payload.get("error")
        if (
            error is None
            and status == "failed"
            and stderr.strip()
            and not modules_list
            and not scheme_c_results
        ):
            error = stderr.strip()
        return cls(
            status=status,
            modules=tuple(modules_list),
            files=files,
            error=str(error) if error is not None else None,
            attempts=attempts,
            scheme_c_results=scheme_c_results,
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
    """Typed async client wrapping ``seele build`` (with ``scheme_c_v3``) and ``seele search``."""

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
        stock_compat: StockCompatMode = "auto",
        service_backed: bool = False,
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
        self.stock_compat: StockCompatMode = normalize_stock_compat(stock_compat)
        raw_ep = endpoint.strip()
        self._service_backed = bool(
            service_backed
            or parse_service_spec(raw_ep) is not None
            or raw_ep.startswith(("ws://", "wss://", "http://", "https://"))
        )
        self._live_rpc_session = _is_live_rpc_exec_env(
            exec_env, service_backed=self._service_backed
        )
        self._stock_rpc_unsupported = False

    @property
    def effective_stock_compat(self) -> Literal["scheme_c_v3", "off"]:
        """Resolve effective Stock Lean compatibility mode (``scheme_c_v3`` or ``off``)."""
        resolved = resolve_stock_compat_setting(self.stock_compat)
        if resolved == "scheme_c_v3":
            return "scheme_c_v3"
        if resolved == "off":
            return "off"
        if self._stock_rpc_unsupported:
            return "off"
        return "scheme_c_v3" if self._live_rpc_session else "off"

    @property
    def _stock_compat_forced(self) -> bool:
        return resolve_stock_compat_setting(self.stock_compat) == "scheme_c_v3"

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

    async def build(
        self,
        path: str,
        *,
        force: bool = False,
        stock_compat_mode: str | None = None,
        stock_compat_modules: Sequence[str] = (),
        check_nanoda: bool = False,
    ) -> SeeleBuildResult:
        """Run ``seele build`` or ``build.submit(scheme_c_v3)`` with automatic ``infra`` retry."""
        if stock_compat_mode is not None:
            norm_mode = normalize_stock_compat(stock_compat_mode)
            if norm_mode == "off":
                use_stock_rpc = False
                stock_forced = False
            elif norm_mode == "scheme_c_v3":
                use_stock_rpc = True
                stock_forced = True
            else:
                use_stock_rpc = self.effective_stock_compat == "scheme_c_v3"
                stock_forced = self._stock_compat_forced
        else:
            use_stock_rpc = self.effective_stock_compat == "scheme_c_v3"
            stock_forced = self._stock_compat_forced

        clean_mods = [str(m).strip() for m in stock_compat_modules if str(m).strip()]
        attempts = 0
        last_result = SeeleBuildResult(status="failed", error="not executed")
        while attempts <= self.max_infra_retries:
            attempts += 1
            use_force = force or attempts > 1
            if use_stock_rpc:
                rpc_opts: dict[str, Any] = {
                    "force": use_force,
                    "stock_compat_mode": "scheme_c_v3",
                }
                if clean_mods:
                    rpc_opts["stock_compat_modules"] = clean_mods
                if check_nanoda:
                    rpc_opts["check_nanoda"] = True
                    rpc_opts["nanoda_mode"] = "auto_repair"
                argv = [
                    *self._env_prefix(),
                    "sh",
                    "-c",
                    _STOCK_SH_BOOTSTRAP,
                    "seele-stock-build",
                    _STOCK_COMPAT_PY_SCRIPT,
                    json.dumps(rpc_opts, sort_keys=True),
                    path,
                ]
                res = await self.exec_env.exec(argv)
                if res.returncode == _STOCK_UNSUPPORTED_RC:
                    if not stock_forced:
                        self._stock_rpc_unsupported = True
                        use_stock_rpc = False
                        attempts -= 1
                        continue
                    return SeeleBuildResult(
                        status="failed",
                        error=(
                            "scheme_c_v3 Stock Lean verification unavailable on Seele runtime: "
                            f"{res.stderr.strip() or 'exit 204'}"
                        ),
                        attempts=attempts,
                    )
            else:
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


async def _resolve_tier1_endpoint_with_meta(
    spec: str, stack: AsyncExitStack
) -> tuple[str, bool]:
    """Resolve Tier-1 endpoint specs and return ``(endpoint, service_backed)``."""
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
                return str(session.endpoint), True
            except Exception as primary_exc:
                fallback = _StandaloneServiceBridge(service_name)
                svc_file = (
                    fallback._resolve_state_root() / service_name / "service.json"
                )
                if not svc_file.is_file():
                    raise primary_exc
                try:
                    bridge = await stack.enter_async_context(fallback)
                    return bridge.endpoint, True
                except Exception:
                    raise primary_exc from None

        bridge = await stack.enter_async_context(_StandaloneServiceBridge(service_name))
        return bridge.endpoint, True

    is_url_rpc = raw.startswith(("ws://", "wss://", "http://", "https://"))
    return _normalize_cli_endpoint(raw), is_url_rpc


async def _resolve_tier1_endpoint(spec: str, stack: AsyncExitStack) -> str:
    """Resolve Tier-1 endpoint specs (``tcp://``, ``unix://``, ``@<file>``, ``@service:<name>``)."""
    resolved, _ = await _resolve_tier1_endpoint_with_meta(spec, stack)
    return resolved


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
    stock_compat: StockCompatMode = "auto",
) -> AsyncIterator[SeeleClient]:
    """Bootstrap and tear down a Seele runtime across the 4 zero-config tiers.

    - Tier 1 (``existing``): Use explicit ``endpoint`` or ``SEELE_ENDPOINT``
      (including ``@service:<name>`` shared-service bridges and ``@<file>``).
    - Tier 2 (``pool``): Acquire 1 manager + ``workers`` worker nodes from ``seele_pool``.
    - Tier 3 (``node``): Start manager + worker inside the single ``seele`` node.
    - Tier 4 (``local``): Start ephemeral manager (``unix://`` socket) + worker inside
      ``workspace.derive_scratch("seele")``.
    """
    normalized_compat = normalize_stock_compat(stock_compat)
    configured_endpoint = (endpoint or os.environ.get("SEELE_ENDPOINT") or "").strip()

    # Tier 1: Existing cluster (URL, @<file>, or @service:<name>)
    if configured_endpoint:
        async with AsyncExitStack() as stack:
            resolved_endpoint, service_backed = await _resolve_tier1_endpoint_with_meta(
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
                stock_compat=normalized_compat,
                service_backed=service_backed,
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
                    stock_compat=normalized_compat,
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
                stock_compat=normalized_compat,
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
                stock_compat=normalized_compat,
            )
        finally:
            await _stop_daemons(scratch)
