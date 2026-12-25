"""Formal-Danus research workflow: MainAgent strategy loop + parallel Worker Swarm."""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING, Any

from hmz.flows import FlowContext, Markdown, Outworlder

from _core.factgraph import FactGraph
from _core.fs import EnvFS
from _core.memory import GlobalMemory, LocalMemory
from _seele.runtime import (
    SeeleClient,
    SeeleNode,
    SeeleNodePool,
    StockCompatMode,
    Workspace,
    open_seele,
)
from _workflows.tools import (
    DanusRuntimeContext,
    MainAgent,
    OracleAgent,
    WorkerAgent,
    bind_author,
    bind_runtime_context,
    narrow_agent_deny_paths,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from _core.factgraph import Fact


def _default_project_id(task: str) -> str:
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()[:10]
    return f"danus_{digest}"


def _clip(text: str, limit: int) -> str:
    """Keep both the hypotheses and the conclusion of oversized text."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…"[: max(0, limit)]
    head = limit // 2
    tail = limit - head - 1
    return text[:head] + "…" + (text[-tail:] if tail else "")


def _format_facts_brief(facts: list[Fact], *, max_chars: int = 360_000) -> str:
    """Preserve targets, then spend detail on recent facts and unconsumed tips."""
    if max_chars <= 0:
        return ""
    if not facts:
        return _clip("(no verified facts yet)", max_chars)

    def prefix(fact: Fact) -> str:
        tag = " [TARGET]" if fact.is_target else ""
        preds = f" <- [{', '.join(fact.predecessors)}]" if fact.predecessors else ""
        return (
            f"- {fact.fact_id} ({fact.lean_module}.{fact.theorem_name}){tag}{preds}: "
        )

    headers = [prefix(f) for f in facts]
    if (
        sum(len(h) + len(f.statement) + 1 for h, f in zip(headers, facts, strict=True))
        <= max_chars + 1
    ):
        return "\n".join(h + f.statement for h, f in zip(headers, facts, strict=True))

    target_pairs = [(h, f) for h, f in zip(headers, facts, strict=True) if f.is_target]
    lines = [h + f.statement for h, f in target_pairs]
    room = max_chars + 1 - sum(len(line) + 1 for line in lines)
    if room < 0:
        # Proportionally clip oversized target statements so max_chars is always honored.
        per_target = max(1, (max_chars + 1) // max(1, len(target_pairs)) - 1)
        clipped_targets = [
            _clip(h + " ".join(f.statement.split()), per_target)
            for h, f in target_pairs
        ]
        return _clip("\n".join(clipped_targets), max_chars)

    note = (
        f"Compact index of {len(facts)} facts (previews or IDs only where needed; "
        "some rows may be omitted). Inspect full statements via `fact_search` "
        "or `Danus/F_<fact_id>.lean` in the workspace."
    )
    if room < len(note) + 1:
        if not lines:
            return _clip(
                "Inspect facts via `fact_search` or `Danus/F_<fact_id>.lean`.",
                max_chars,
            )
        return "\n".join(lines)
    lines.append(note)
    room -= len(note) + 1

    # active_facts() is sorted by hash, not creation time. Reserve space for an
    # ID per fact before adding statement detail. If even IDs overflow, keep tips first.
    consumed = {p for f in facts for p in f.predecessors}
    order = sorted(
        (i for i, f in enumerate(facts) if not f.is_target),
        key=lambda i: (facts[i].created_utc, i),
        reverse=True,
    )
    recent = set(order[:32])
    order.sort(key=lambda i: i not in recent and facts[i].fact_id in consumed)
    rows: dict[int, str] = {}
    for i in order:
        row = f"- {facts[i].fact_id}"
        if len(row) + 1 > room:
            break
        rows[i] = row
        room -= len(row) + 1

    # Include certificates, edges and short statement previews across the graph.
    # On very large graphs degrade older entries to IDs, not broken certificates.
    detail_reserve = min(120_000, room // 3)
    for i, row in rows.items():
        preview = headers[i] + _clip(" ".join(facts[i].statement.split()), 48)
        extra = len(preview) - len(row)
        if extra <= room - detail_reserve:
            rows[i] = preview
            room -= extra
    for i, row in rows.items():
        available = room + len(row) - len(headers[i])
        if available < 49:
            continue
        statement = " ".join(facts[i].statement.split())
        rows[i] = headers[i] + _clip(statement, min(available, 3_000))
        room -= len(rows[i]) - len(row)
    lines.extend(rows.values())
    return "\n".join(lines)


async def _next_worker_round(fs: EnvFS, worker_count: int) -> int:
    """A fresh journal may reuse a workspace. Never skip a partially finished wave."""
    completed: set[int] | None = None
    for idx in range(1, worker_count + 1):
        worker_id = f"worker-{idx}"
        entries = await LocalMemory(fs, worker_id).tail(limit=100)
        rounds = {
            e["round"]
            for e in entries
            if e.get("worker_id") == worker_id
            and type(e.get("round")) is int
            and e["round"] >= 0
            and e.get("note")
        }
        completed = rounds if completed is None else completed & rounds
        if not completed:
            return 0
    return max(completed or {-1}) + 1


def _checked_prompt(prompt: str) -> str:
    # Never silently truncate guard notices, instructions or target facts.
    if len(prompt) >= 500_000:
        raise ValueError(
            "Research prompt exceeds budget; check project and guard configuration"
        )
    return prompt


def _worker_effort_schedule(worker_count: int, xhigh_workers: int | None) -> list[str]:
    """Split workers across ``effort='high'`` and ``effort='xhigh'``."""
    count = max(1, worker_count)
    n_xhigh = count // 2 if xhigh_workers is None else max(0, min(count, xhigh_workers))
    n_high = count - n_xhigh
    return ["high"] * n_high + ["xhigh"] * n_xhigh


async def _run_one_worker(
    *,
    worker: WorkerAgent,
    worker_id: str,
    effort: str,
    round_index: int,
    task: str,
    project_id: str,
    workspace: Workspace,
    fact_graph: FactGraph,
    global_memory: GlobalMemory,
    seele_client: SeeleClient,
    semaphore: asyncio.Semaphore,
    fs: EnvFS,
) -> dict[str, Any]:
    """Execute one worker turn in an isolated session with private LocalMemory."""
    async with semaphore:
        local_mem = LocalMemory(fs, worker_id)
        prior_notes = await local_mem.tail(limit=5)
        latest_guidance = await global_memory.latest(kind="master_guidance", limit=2)
        latest_elab = await global_memory.latest(kind="elaboration", limit=1)
        active_facts = await fact_graph.active_facts()

        guidance_text = _clip(
            "\n".join(f"- {e.title}: {e.body}" for e in latest_guidance)
            or "(none yet)",
            32_000,
        )
        elab_text = _clip(
            "\n".join(f"- {e.title}: {e.body}" for e in latest_elab) or "(none yet)",
            24_000,
        )
        local_text = _clip(
            "\n".join(f"- [r{n['round']}] {n['note']}" for n in prior_notes)
            or "(empty)",
            8_000,
        )
        guard_notice = seele_client.anti_copy_prompt_notice()

        prompt = (
            f"# Formal-Danus Worker Turn ({worker_id}, effort={effort}, round={round_index})\n\n"
            f"## Project\n`{project_id}`\n"
            f"SEELE_ENV: `{seele_client.shell_env_assignment()}`\n"
            f"{guard_notice}\n"
            f"## Target Problem\n{task}\n\n"
            f"## Latest Elaboration\n{elab_text}\n\n"
            f"## Latest Master Guidance\n{guidance_text}\n\n"
            f"## Active Verified Facts ({len(active_facts)})\n"
            f"{_format_facts_brief(active_facts)}\n\n"
            f"## Your Private Local Memory\n{local_text}\n\n"
            "## Instructions\n"
            "- Use `seele_search`, `fact_search`, and `gm_search` to ground your work.\n"
            f"- Submit kernel-verified Lean 4 lemmas or the target theorem via `fact_submit` "
            f"(pass `author={worker_id!r}`, zero `sorry`, standard axioms only, Stock Lean `scheme_c_v3` clean; "
            "set `is_target=true` iff proving the full target and `Submission.lean` / `Solution.lean` are 0-sorry).\n"
            "- Use `lean_build` to verify `Submission.lean` + `Solution.lean` under Stock Lean (`scheme_c_v3`) without `Challenge.lean`.\n"
            "- Coordinate strictly through `FactGraph` (`Danus/F_<fact_id>.lean` via `fact_submit`) "
            "and `GlobalMemory` (`gm_add` with `author="
            f"{worker_id!r}`); do NOT create uncoordinated scratch `.lean` files across `Submission/`.\n"
            "- Log non-trivial dead ends, counterexamples, or proof attempts via `gm_add`.\n"
            "- Return a concise summary of what you attempted and verified this round."
        )

        with bind_author(worker_id):
            session = await worker.spawn()
            reply = await worker.run(
                _checked_prompt(prompt), session=session, env=workspace
            )

        note_text = str(reply or "").strip() or "completed round without text reply"
        await local_mem.append(
            round_index=round_index,
            note=note_text[:1000],
            extra={"effort": effort},
        )
        return {
            "worker_id": worker_id,
            "effort": effort,
            "round": round_index,
            "reply": note_text,
        }


async def run_research(
    task: str,
    *,
    main: MainAgent,
    worker: WorkerAgent,
    oracle: OracleAgent | None,
    human: Outworlder | None,
    workspace: Workspace,
    seele: SeeleNode | None,
    seele_pool: SeeleNodePool | None,
    ctx: FlowContext,
    project_id: str | None = None,
    max_rounds: int = 4,
    worker_count: int = 4,
    max_concurrency: int = 4,
    xhigh_workers: int | None = None,
    seele_endpoint: str | None = None,
    seele_workers: int = 1,
    max_infra_retries: int = 2,
    outworlder_interval: int = 1,
    exclude_sources: Sequence[str] = (),
    exclude_same_problem: str = "",
    deny_paths: Sequence[str] = (),
    stock_compat: StockCompatMode = "auto",
) -> dict[str, Any]:
    """Run the Formal-Danus research loop with resumable state persistence."""
    main = narrow_agent_deny_paths(main, deny_paths)
    worker = narrow_agent_deny_paths(worker, deny_paths)
    if oracle is not None:
        oracle = narrow_agent_deny_paths(oracle, deny_paths)

    state = ctx.state
    resolved_project_id = (
        str(state["project_id"])
        if state is not None and "project_id" in state
        else (project_id.strip() if project_id else _default_project_id(task))
    )
    if state is not None:
        state["project_id"] = resolved_project_id

    fs = EnvFS(workspace)
    fact_graph = FactGraph(fs)
    global_memory = GlobalMemory(fs)

    # Persist problem statement in workspace for downstream sub-flows
    if await fs.read_text("PROBLEM.md") is None:
        await fs.write_text(
            "PROBLEM.md", f"# Problem ({resolved_project_id})\n\n{task}\n"
        )

    start_round = (
        int(state["round"])
        if state is not None and "round" in state
        else await _next_worker_round(fs, worker_count)
    )
    task = _clip(task, 52_000)
    if state is not None and state.get("completed"):
        targets = await fact_graph.target_facts()
        active = await fact_graph.active_facts()
        return {
            "status": "solved" if targets else "completed",
            "project_id": resolved_project_id,
            "rounds_completed": start_round,
            "seele_tier": str(state.get("seele_tier", "existing")),
            "active_fact_count": len(active),
            "target_fact_ids": [f.fact_id for f in targets],
            "resumed_complete": True,
        }

    efforts = _worker_effort_schedule(worker_count, xhigh_workers)
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async with open_seele(
        workspace,
        seele=seele,
        seele_pool=seele_pool,
        endpoint=seele_endpoint,
        account=resolved_project_id,
        workers=seele_workers,
        max_infra_retries=max_infra_retries,
        exclude_sources=exclude_sources,
        exclude_same_problem=exclude_same_problem,
        stock_compat=stock_compat,
    ) as seele_client:
        if state is not None:
            state["seele_tier"] = seele_client.tier
            state["stock_compat"] = seele_client.effective_stock_compat

        runtime_ctx = DanusRuntimeContext(
            problem_id=resolved_project_id,
            fact_graph=fact_graph,
            global_memory=global_memory,
            seele=seele_client,
        )

        with bind_runtime_context(runtime_ctx, author="main"):
            rounds_done = start_round
            for round_index in range(start_round, max(1, max_rounds)):
                # 1. Optional Oracle consultation before MainAgent strategy turn
                oracle_advice = ""
                if oracle is not None:
                    active_now = await fact_graph.active_facts()
                    oracle_session = await oracle.spawn()
                    oracle_reply = await oracle.run(
                        _checked_prompt(
                            f"# Formal-Danus Oracle Consultation (round {round_index})\n\n"
                            f"## Problem\n{task}\n\n"
                            f"## Verified Facts\n{_format_facts_brief(active_now)}\n\n"
                            "Suggest the highest-leverage mathematical decomposition or "
                            "potential pitfalls for the next round."
                        ),
                        session=oracle_session,
                        env=workspace,
                    )
                    oracle_advice = _clip(str(oracle_reply or "").strip(), 32_000)

                # 2. MainAgent strategy turn (elaboration + master_guidance + optional revoke)
                active_facts = await fact_graph.active_facts()
                recent_notes = await global_memory.latest(
                    exclude_kinds=("verification",), limit=10
                )
                recent_verif = await global_memory.latest(kind="verification", limit=2)
                recent_gm = [*recent_notes, *recent_verif]
                gm_summary = _clip(
                    "\n".join(
                        f"- [{e.kind}/{e.status}] ({e.author}) {e.title}: {e.body}"
                        for e in recent_gm
                    )
                    or "(no global memory entries yet)",
                    32_000,
                )
                main_prompt = (
                    f"# Formal-Danus MainAgent Strategy Turn (round={round_index})\n\n"
                    f"## Project\n`{resolved_project_id}`\n"
                    f"{seele_client.anti_copy_prompt_notice()}\n"
                    f"## Target Problem\n{task}\n\n"
                    f"## Active Verified Facts ({len(active_facts)})\n"
                    f"{_format_facts_brief(active_facts)}\n\n"
                    f"## Recent Global Memory\n{gm_summary}\n\n"
                    + (
                        f"## Oracle Advice\n{oracle_advice}\n\n"
                        if oracle_advice
                        else ""
                    )
                    + "## Instructions\n"
                    "- You do NOT submit facts directly (no `fact_submit` tool).\n"
                    "- Synthesize high-signal progress via `gm_add(kind='elaboration', ...)`.\n"
                    "- Publish concrete next-round direction via `gm_add(kind='master_guidance', ...)`.\n"
                    "- Use `fact_revoke` if any verified fact is structurally flawed or obsolete."
                )
                with bind_author("main"):
                    main_session = await main.spawn()
                    main_reply = await main.run(
                        _checked_prompt(main_prompt),
                        session=main_session,
                        env=workspace,
                    )

                # Ensure round has at least a recorded strategy entry if MainAgent only replied in prose
                if str(main_reply or "").strip():
                    existing_guidance = await global_memory.latest(
                        kind="master_guidance", limit=1
                    )
                    if not existing_guidance:
                        await global_memory.add(
                            author="main",
                            kind="master_guidance",
                            title=f"Round {round_index} guidance",
                            body=str(main_reply).strip()[:1200],
                        )

                # 3. Check target theorem closure before launching another worker wave
                targets = await fact_graph.target_facts()
                if targets:
                    root_gate = await fact_graph.verify_workspace_target(
                        seele=seele_client,
                        global_memory=global_memory,
                        author="main",
                        check_nanoda=True,
                    )
                    if root_gate["ok"]:
                        rounds_done = round_index
                        if state is not None:
                            state["round"] = rounds_done
                            state["completed"] = True
                            state["target_fact_ids"] = [f.fact_id for f in targets]
                        break
                    targets = await fact_graph.target_facts()

                # 4. Optional Outworlder progress update & non-blocking steering
                if (
                    human is not None
                    and outworlder_interval > 0
                    and round_index % outworlder_interval == 0
                ):
                    human_session = await human.spawn()
                    await human.show(
                        (
                            Markdown(
                                text=(
                                    f"**Danus round {round_index}** (`{resolved_project_id}`): "
                                    f"{len(active_facts)} verified fact(s) in FactGraph."
                                )
                            ),
                        ),
                        session=human_session,
                    )
                    steering = await human.run(
                        "Optional steering note for the worker swarm (leave empty to continue):",
                        session=human_session,
                    )
                    steering_text = str(steering or "").strip()
                    if steering_text:
                        await global_memory.add(
                            author="outworlder",
                            kind="master_guidance",
                            title=f"Human steering (round {round_index})",
                            body=steering_text,
                        )

                # 5. Parallel Worker Swarm via asyncio.TaskGroup + Semaphore
                worker_tasks: list[asyncio.Task[dict[str, Any]]] = []
                async with asyncio.TaskGroup() as tg:
                    for idx, effort in enumerate(efforts, start=1):
                        wid = f"worker-{idx}"
                        worker_tasks.append(
                            tg.create_task(
                                _run_one_worker(
                                    worker=worker,
                                    worker_id=wid,
                                    effort=effort,
                                    round_index=round_index,
                                    task=task,
                                    project_id=resolved_project_id,
                                    workspace=workspace,
                                    fact_graph=fact_graph,
                                    global_memory=global_memory,
                                    seele_client=seele_client,
                                    semaphore=semaphore,
                                    fs=fs,
                                )
                            )
                        )

                rounds_done = round_index + 1
                targets = await fact_graph.target_facts()
                if targets:
                    root_gate = await fact_graph.verify_workspace_target(
                        seele=seele_client,
                        global_memory=global_memory,
                        author="main",
                        check_nanoda=True,
                    )
                    if not root_gate["ok"]:
                        targets = await fact_graph.target_facts()
                if state is not None:
                    state["round"] = rounds_done
                    state["target_fact_ids"] = [f.fact_id for f in targets]
                    if targets:
                        state["completed"] = True

                if targets:
                    break

            active_final = await fact_graph.active_facts()
            targets_final = await fact_graph.target_facts()
            if targets_final:
                final_gate = await fact_graph.verify_workspace_target(
                    seele=seele_client,
                    global_memory=global_memory,
                    author="main",
                    check_nanoda=True,
                )
                if not final_gate["ok"]:
                    targets_final = await fact_graph.target_facts()
            if state is not None:
                state["completed"] = bool(targets_final) or rounds_done >= max_rounds
                state["target_fact_ids"] = [f.fact_id for f in targets_final]

            return {
                "status": "solved" if targets_final else "max_rounds_reached",
                "project_id": resolved_project_id,
                "rounds_completed": rounds_done,
                "seele_tier": seele_client.tier,
                "stock_compat": seele_client.effective_stock_compat,
                "active_fact_count": len(active_final),
                "target_fact_ids": [f.fact_id for f in targets_final],
                "worker_efforts": efforts,
            }
