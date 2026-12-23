"""Isolated Formal-Danus authoring sub-flows: ``human_summary`` and ``write_paper``."""

from __future__ import annotations

import json
import re
from typing import Any

from hmz.flows import FlowContext

from _core.factgraph import Fact, FactGraph
from _core.fs import EnvFS
from _seele.runtime import Workspace
from _workflows.tools import AuthorAgent, SummarizerAgent

# Patterns forbidden from leaking into the isolated Summarizer context/output.
_HEX16_RE = re.compile(r"\b[0-9a-f]{16}\b")
_DANUS_MOD_RE = re.compile(r"\bDanus\.F_[0-9a-fA-F]+\b")
_SWARM_TERMS_RE = re.compile(
    r"\b(fact_id|fact_submit|fact_revoke|fact_search|gm_add|gm_search|"
    r"GlobalMemory|FactGraph|master_guidance|elaboration|MainAgent|"
    r"WorkerAgent|Outworlder|worker-\d+|Seele)\b",
    re.IGNORECASE,
)


def _scrub_text(text: str) -> str:
    """Remove internal fact_ids, module names, and swarm jargon from prose."""
    cleaned = _DANUS_MOD_RE.sub("a verified lemma", text or "")
    cleaned = _HEX16_RE.sub("a prior result", cleaned)
    cleaned = _SWARM_TERMS_RE.sub("verified mathematics", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def assert_no_swarm_leakage(text: str, *, fact_ids: list[str] | None = None) -> None:
    """Raise ``ValueError`` if any ``fact_id`` or internal swarm vocabulary appears in ``text``."""
    for fid in fact_ids or []:
        if fid and fid in text:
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


def scrub_facts_for_summary(facts: list[Fact], glossary: dict[str, str]) -> str:
    """Render verified facts into clean mathematical exposition with zero swarm metadata."""
    sections: list[str] = []
    if glossary:
        gloss_lines = ["## Notation & Definitions"]
        for sym in sorted(glossary):
            gloss_lines.append(f"- `{sym}`: {_scrub_text(glossary[sym])}")
        sections.append("\n".join(gloss_lines))

    if not facts:
        sections.append("## Verified Results\n(No verified results recorded yet.)")
        return "\n\n".join(sections)

    res_lines = ["## Verified Results"]
    lemma_idx = 0
    for fact in facts:
        if fact.is_target:
            heading = "### Main Theorem"
        else:
            lemma_idx += 1
            heading = f"### Lemma {lemma_idx}"
        res_lines.append(heading)
        res_lines.append(f"**Statement:** {_scrub_text(fact.statement)}")
        if fact.intuition.strip():
            res_lines.append(f"**Proof Idea:** {_scrub_text(fact.intuition)}")
        else:
            res_lines.append(f"**Formal Proof Outline:** {_scrub_text(fact.proof)}")
    sections.append("\n\n".join(res_lines))
    return "\n\n".join(sections)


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
) -> dict[str, Any]:
    """Isolated ``human_summary`` sub-flow: feeds only scrubbed math to ``SummarizerAgent``."""
    fs = EnvFS(workspace)
    fact_graph = FactGraph(fs)

    problem_text = _scrub_text(await _load_problem(fs, task))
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

    return {
        "status": "ok",
        "output_path": output_path,
        "facts_summarized": len(closure),
        "summary": clean_summary,
    }


def _render_closure_for_paper(facts: list[Fact], glossary: dict[str, str]) -> str:
    """Format topological FactGraph closure with exact Lean 4 certificates for ``AuthorAgent``."""
    blocks: list[str] = []
    if glossary:
        blocks.append(
            "## Glossary\n"
            + "\n".join(f"- `{k}`: {v}" for k, v in sorted(glossary.items()))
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
        blocks.append(
            f"### {role} — Certificate: {cert}\n"
            f"- Predecessors: {preds}\n"
            f"- Statement: {fact.statement}\n"
            f"- Proof: {fact.proof}\n"
            + (f"- Intuition: {fact.intuition}\n" if fact.intuition else "")
            + f"- External refs: {refs}"
        )
    return "\n\n".join(blocks) if blocks else "(No verified facts in FactGraph.)"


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
) -> dict[str, Any]:
    """Isolated ``write_paper`` sub-flow: renders verified FactGraph closure to LaTeX."""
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
        f"## Title\n{title}\n\n"
        f"## Problem Statement\n{problem_text}\n\n"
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

    return {
        "status": "ok",
        "output_path": output_path,
        "facts_included": len(closure),
        "certificates": certificates,
        "latex": manuscript,
    }
