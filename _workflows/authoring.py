"""Isolated Formal-Danus authoring sub-flows: ``human_summary`` and ``write_paper``."""

from __future__ import annotations

import json
import re
from typing import Any

from hmz.flows import FlowContext

from _core.factgraph import Fact, FactGraph
from _core.fs import EnvFS
from _seele.runtime import StockCompatMode, Workspace, resolve_stock_compat_setting
from _workflows.tools import AuthorAgent, SummarizerAgent

# Patterns forbidden from leaking into the isolated Summarizer context/output.
_HEX16_RE = re.compile(r"\b[0-9a-f]{16}\b")
_HEX16_RUN_RE = re.compile(r"[0-9a-f]{16,}")
_HEX16_EXACT_RE = re.compile(r"^[0-9a-f]{16}$")
_DANUS_MOD_RE = re.compile(r"\bDanus\.F_[0-9a-fA-F]+\b")
_SWARM_TERMS_RE = re.compile(
    r"\b(fact_id|fact_submit|fact_revoke|fact_search|lean_build|gm_add|gm_search|"
    r"GlobalMemory|FactGraph|master_guidance|elaboration|MainAgent|"
    r"WorkerAgent|Outworlder|worker-\d+|Seele|scheme_c_v3)\b",
    re.IGNORECASE,
)
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]{2,}")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _scrub_text(text: str) -> str:
    """Remove internal fact_ids, module names, and swarm jargon while preserving Markdown."""
    cleaned = _DANUS_MOD_RE.sub("a verified lemma", text or "")
    cleaned = _HEX16_RE.sub("a prior result", cleaned)
    cleaned = _SWARM_TERMS_RE.sub("verified mathematics", cleaned)
    cleaned = "\n".join(
        _HORIZONTAL_SPACE_RE.sub(" ", ln).rstrip() for ln in cleaned.splitlines()
    )
    return _EXCESS_BLANK_LINES_RE.sub("\n\n", cleaned).strip()


def assert_no_swarm_leakage(text: str, *, fact_ids: list[str] | None = None) -> None:
    """Raise ``ValueError`` if any ``fact_id`` or internal swarm vocabulary appears in ``text``."""
    if fact_ids:
        hex16_substrings: set[str] = set()
        for run in _HEX16_RUN_RE.findall(text):
            for idx in range(len(run) - 15):
                hex16_substrings.add(run[idx : idx + 16])
        for fid in fact_ids:
            if not fid:
                continue
            matched = (
                fid in hex16_substrings
                if _HEX16_EXACT_RE.fullmatch(fid)
                else fid in text
            )
            if matched:
                raise ValueError(
                    f"swarm leakage detected: fact_id {fid!r} found in summary"
                )
    match = _DANUS_MOD_RE.search(text)
    if match:
        raise ValueError(
            f"swarm leakage detected: module {match.group(0)!r} found in summary"
        )
    swarm_match = _SWARM_TERMS_RE.search(text)
    if swarm_match:
        raise ValueError(
            f"swarm leakage detected: term {swarm_match.group(0)!r} found in summary"
        )


def _bounded_closure(intro: str, blocks: list[tuple[bool, str]], max_chars: int) -> str:
    """Prefer the main theorems and nearby dependencies, retaining topological order."""
    if max_chars <= 0:
        return ""
    if len(intro) + sum(len(text) + 2 for _, text in blocks) <= max_chars:
        parts = [p for p in (intro, *(text for _, text in blocks)) if p]
        return "\n\n".join(parts).strip()
    note = "Selected results only; some definitions or proof details may be omitted."
    if max_chars <= len(note) + 2:
        return note[:max_chars]
    left = max_chars - len(note) - 2
    intro = intro[: left // 8]
    left -= len(intro)
    selected: dict[int, str] = {}
    for idx in sorted(reversed(range(len(blocks))), key=lambda i: not blocks[i][0]):
        target, block = blocks[idx]
        if left <= 3:
            break
        if len(block) + 2 > left:
            if not target and selected:
                continue
            block = block[: left - 3] + "…"
        selected[idx] = block
        left -= len(block) + 2
    head_parts = [p for p in (note, intro) if p]
    return "\n\n".join([*head_parts, *(selected[i] for i in sorted(selected))])


def scrub_facts_for_summary(
    facts: list[Fact], glossary: dict[str, str], *, max_chars: int = 600_000
) -> str:
    """Render verified facts into clean mathematical exposition with zero swarm metadata."""
    sections: list[str] = []
    if glossary:
        gloss_lines = ["## Notation & Definitions"]
        for sym in sorted(glossary):
            gloss_lines.append(f"- `{_scrub_text(sym)}`: {_scrub_text(glossary[sym])}")
        sections.append("\n".join(gloss_lines))

    if not facts:
        sections.append("## Verified Results\n(No verified results recorded yet.)")
        return _bounded_closure("\n\n".join(sections), [], max_chars)

    sections.append("## Verified Results")
    blocks: list[tuple[bool, str]] = []
    lemma_idx = 0
    for fact in facts:
        if fact.is_target:
            heading = "### Main Theorem"
        else:
            lemma_idx += 1
            heading = f"### Lemma {lemma_idx}"
        res_lines = [heading, f"**Statement:** {_scrub_text(fact.statement)}"]
        if fact.intuition.strip():
            res_lines.append(f"**Proof Idea:** {_scrub_text(fact.intuition)}")
        else:
            res_lines.append(f"**Formal Proof Outline:** {_scrub_text(fact.proof)}")
        blocks.append((fact.is_target, "\n\n".join(res_lines)))
    return _bounded_closure("\n\n".join(sections), blocks, max_chars)


async def _load_problem(fs: EnvFS, task: str) -> str:
    if task.strip():
        return task.strip()
    stored = await fs.read_text("PROBLEM.md")
    return stored.strip() if stored else "(No problem statement provided.)"


async def run_human_summary(
    task: str,
    *,
    summarizer: SummarizerAgent,
    workspace: Workspace,
    ctx: FlowContext,
    output_path: str = "reports/human_summary.md",
    stock_compat: StockCompatMode = "auto",
) -> dict[str, Any]:
    """Isolated ``human_summary`` sub-flow: feeds only scrubbed math to ``SummarizerAgent``."""
    resolved_compat = resolve_stock_compat_setting(stock_compat)
    fs = EnvFS(workspace)
    fact_graph = FactGraph(fs)

    problem_text = _scrub_text(await _load_problem(fs, task))[:80_000]
    targets = await fact_graph.target_facts()
    root_ids = [t.fact_id for t in targets] if targets else None
    closure = await fact_graph.topological_closure(root_ids=root_ids)
    glossary = await fact_graph.glossary()

    scrubbed_math = scrub_facts_for_summary(closure, glossary)
    fact_ids = [f.fact_id for f in closure]
    assert_no_swarm_leakage(scrubbed_math, fact_ids=fact_ids)

    prompt = (
        "# Mathematical Summary Request\n\n"
        "Write a clear, self-contained mathematical summary for a human mathematician.\n"
        "Focus exclusively on the mathematical ideas, definitions, theorems, and proof structure.\n"
        "Do NOT mention internal identifiers, software tooling, agents, or verification pipelines.\n\n"
        f"## Problem Statement\n{problem_text}\n\n"
        f"{scrubbed_math}\n"
    )

    session = await summarizer.spawn()
    raw_summary = str(
        await summarizer.run(prompt, session=session, env=workspace) or ""
    ).strip()
    clean_summary = _scrub_text(raw_summary) if raw_summary else scrubbed_math
    assert_no_swarm_leakage(clean_summary, fact_ids=fact_ids)

    await fs.write_text(output_path, clean_summary + "\n")
    if ctx.state is not None:
        ctx.state["summary_path"] = output_path
        ctx.state["facts_summarized"] = len(closure)
        ctx.state["stock_compat"] = resolved_compat

    return {
        "status": "ok",
        "output_path": output_path,
        "facts_summarized": len(closure),
        "summary": clean_summary,
    }


def _render_closure_for_paper(
    facts: list[Fact], glossary: dict[str, str], *, max_chars: int = 600_000
) -> str:
    """Format topological FactGraph closure with exact Lean 4 certificates for ``AuthorAgent``."""
    blocks: list[tuple[bool, str]] = []
    intro = ""
    if glossary:
        intro = "## Glossary\n" + "\n".join(
            f"- `{k}`: {v}" for k, v in sorted(glossary.items())
        )

    for idx, fact in enumerate(facts, start=1):
        role = "Main Theorem" if fact.is_target else f"Lemma {idx}"
        cert = f"`{fact.lean_module}.{fact.theorem_name}` (`{fact.lean_path}`)"
        preds = ", ".join(fact.predecessors) if fact.predecessors else "none"
        refs = (
            json.dumps(fact.external_refs, ensure_ascii=False)
            if fact.external_refs
            else "[]"
        )
        block = (
            f"### {role} — Certificate: {cert}\n"
            f"- Predecessors: {preds}\n"
            f"- Statement: {fact.statement}\n"
            f"- Proof: {fact.proof}\n"
            + (f"- Intuition: {fact.intuition}\n" if fact.intuition else "")
            + f"- External refs: {refs}"
        )
        blocks.append((fact.is_target, block))
    if not blocks and not intro:
        intro = "(No verified facts in FactGraph.)"
    return _bounded_closure(intro, blocks, max_chars)


def _fallback_latex_manuscript(problem_text: str, facts: list[Fact], title: str) -> str:
    """Deterministic LaTeX fallback if the author agent returns empty text."""
    lines = [
        r"\documentclass{article}",
        r"\usepackage{amsmath,amssymb,amsthm}",
        r"\newtheorem{theorem}{Theorem}",
        r"\newtheorem{lemma}{Lemma}",
        f"\\title{{{title}}}",
        r"\begin{document}",
        r"\maketitle",
        r"\section{Problem Statement}",
        problem_text,
        r"\section{Verified Results}",
    ]
    for fact in facts:
        env = "theorem" if fact.is_target else "lemma"
        cert = f"{fact.lean_module}.{fact.theorem_name}"
        lines.extend(
            [
                f"\\begin{{{env}}}[Lean certificate: \\texttt{{{cert}}}]",
                fact.statement,
                f"\\end{{{env}}}",
                r"\begin{proof}",
                fact.intuition
                or f"Mechanically verified in \\texttt{{{fact.lean_path}}}.",
                r"\end{proof}",
            ]
        )
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


async def run_write_paper(
    task: str,
    *,
    author: AuthorAgent,
    workspace: Workspace,
    ctx: FlowContext,
    title: str = "Formalized Mathematical Results",
    output_path: str = "paper/main.tex",
    stock_compat: StockCompatMode = "auto",
) -> dict[str, Any]:
    """Isolated ``write_paper`` sub-flow: renders verified FactGraph closure to LaTeX."""
    resolved_compat = resolve_stock_compat_setting(stock_compat)
    fs = EnvFS(workspace)
    fact_graph = FactGraph(fs)

    problem_text = await _load_problem(fs, task)
    targets = await fact_graph.target_facts()
    root_ids = [t.fact_id for t in targets] if targets else None
    closure = await fact_graph.topological_closure(root_ids=root_ids)
    glossary = await fact_graph.glossary()

    closure_md = _render_closure_for_paper(closure, glossary)
    certificates = [f"{f.lean_module}.{f.theorem_name}" for f in closure]

    prompt = (
        "# LaTeX Manuscript Authoring Request\n\n"
        f"## Title\n{title[:4_000]}\n\n"
        f"## Problem Statement\n{problem_text[:80_000]}\n\n"
        f"## Verified Fact-Graph Closure ({len(closure)} facts)\n{closure_md}\n\n"
        "## Instructions\n"
        "- Compose a clean, publication-grade LaTeX manuscript (`\\documentclass{article}`).\n"
        "- Cite the exact Lean 4 theorem certificate (`Danus.F_<id>.<theorem>`) for every "
        "lemma and main theorem.\n"
        "- Preserve mathematical precision and dependency ordering."
    )

    session = await author.spawn()
    manuscript = str(
        await author.run(prompt, session=session, env=workspace) or ""
    ).strip()
    if not manuscript:
        manuscript = _fallback_latex_manuscript(problem_text, closure, title)

    await fs.write_text(
        output_path, manuscript + ("\n" if not manuscript.endswith("\n") else "")
    )
    if ctx.state is not None:
        ctx.state["paper_path"] = output_path
        ctx.state["certificates"] = certificates
        ctx.state["stock_compat"] = resolved_compat

    return {
        "status": "ok",
        "output_path": output_path,
        "facts_included": len(closure),
        "certificates": certificates,
        "latex": manuscript,
    }
