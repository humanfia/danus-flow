"""Zero-config Seele runtime lifecycle manager and typed CLI client."""

from __future__ import annotations

from _seele.runtime import (
    SeeleBuildResult,
    SeeleClient,
    SeeleMessage,
    SeeleModuleResult,
    SeeleNode,
    SeeleNodePool,
    SeeleSchemeCResult,
    SeeleSearchHit,
    SeeleTier,
    StockCompatMode,
    Workspace,
    normalize_stock_compat,
    open_seele,
    resolve_stock_compat_setting,
)

__all__ = [
    "SeeleBuildResult",
    "SeeleClient",
    "SeeleMessage",
    "SeeleModuleResult",
    "SeeleNode",
    "SeeleNodePool",
    "SeeleSchemeCResult",
    "SeeleSearchHit",
    "SeeleTier",
    "StockCompatMode",
    "Workspace",
    "normalize_stock_compat",
    "open_seele",
    "resolve_stock_compat_setting",
]
