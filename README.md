# danus-flow

**Formal-Danus**: A Lean 4 Fact-Graph mathematical reasoning swarm implemented as standalone [Humanize](https://github.com/humanfia/humanize) (`hmz`) flows backed by **Seele** as the sole kernel-sound write gate.

## Architecture

- **`danus_flow:research`**: Runs the MainAgent strategy loop (`elaboration` + `master_guidance` + optional `oracle` + optional `Outworlder` steering) and a parallel `WorkerAgent` swarm (`asyncio.TaskGroup` + `Semaphore`, split across `effort="high"` and `effort="xhigh"`), persisting rounds across `resumable=True`.
- **`danus_flow:write_paper`**: Isolated `AuthorAgent` sub-flow rendering the topological closure of verified facts into a LaTeX manuscript (`paper/main.tex`) citing exact Lean 4 theorem certificates (`Danus.F_<fact_id>.<theorem_name>`).
- **`danus_flow:human_summary`**: Isolated `SummarizerAgent` sub-flow fed only the problem statement and scrubbed verified mathematics (zero `fact_id` or swarm vocabulary leakage) producing `reports/human_summary.md`.

### Enforced Invariants

1. **Strict role-gated separation of powers**:
   - `WorkerAgent`: `(gm_add, gm_search, fact_submit, fact_search, seele_search)` — cannot `fact_revoke`.
   - `MainAgent`: `(gm_add, gm_search, fact_search, fact_revoke, seele_search)` — structurally has no `fact_submit`.
2. **Seele as sole truth gate**: `fact_submit` writes a content-addressed node (`sha256(problem_id + sorted(predecessors) + sorted(glossary) + normalized(statement, proof))[:16]`, excluding mutable `external_refs`) and Lean module `Danus/F_<fact_id>.lean` iff `seele build --json` succeeds with zero `sorry` and standard axioms only, and always logs a `verification` entry to `GlobalMemory`.
3. **Cascade revocation**: `fact_revoke(fact_id)` archives the target fact and all transitive dependents into `fact_graph/_revoked/` and records each in `fact_graph/revocation_log.jsonl`.
4. **Zero-config 4-tier Seele bootstrap** (`_seele/runtime.py`):
   - **Tier 1 (`existing`)**: Connects directly to `params.seele_endpoint` or `SEELE_ENDPOINT`.
   - **Tier 2 (`pool`)**: Acquires 1 manager + N worker nodes from `pools.seele_pool`.
   - **Tier 3 (`node`)**: Starts manager + worker inside `envs.seele`.
   - **Tier 4 (`local`)**: Starts ephemeral manager (`unix://` socket) + worker inside `workspace.derive_scratch("seele")`.

## Usage

```bash
# Run Formal-Danus research swarm (zero-config local Seele or SEELE_ENDPOINT)
hmz exec -f danus_flow:research "Prove that every even integer > 2 ..."

# Generate a LaTeX paper citing exact Lean 4 certificates
hmz exec -f danus_flow:write_paper "Prove that ..."

# Generate a clean human-readable mathematical summary
hmz exec -f danus_flow:human_summary "Prove that ..."
```

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
