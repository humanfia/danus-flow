# danus-flow

**Formal-Danus**: A Lean 4 Fact-Graph mathematical reasoning swarm implemented as standalone [Humanize](https://github.com/humanfia/humanize) (`hmz`) flows with **Seele** fact checks and independent Stock Lean verification of targets.

## Architecture

- **`danus_flow:research`**: Runs the MainAgent strategy loop (`elaboration` + `master_guidance` + optional `oracle` + optional `Outworlder` steering) and a parallel `WorkerAgent` swarm (`asyncio.TaskGroup` + `Semaphore`, split across `effort="high"` and `effort="xhigh"`), persisting rounds across `resumable=True`.
- **`danus_flow:write_paper`**: Isolated `AuthorAgent` sub-flow rendering the topological closure of verified facts into a LaTeX manuscript (`paper/main.tex`) citing exact Lean 4 theorem certificates (`Danus.F_<fact_id>.<theorem_name>`).
- **`danus_flow:human_summary`**: Isolated `SummarizerAgent` sub-flow fed only the problem statement and scrubbed verified mathematics (zero `fact_id` or swarm vocabulary leakage) producing `reports/human_summary.md`.

### Enforced Invariants

1. **Strict role-gated separation of powers**:
   - `WorkerAgent`: `(gm_add, gm_search, fact_submit, fact_search, seele_search)` — cannot `fact_revoke`.
   - `MainAgent`: `(gm_add, gm_search, fact_search, fact_revoke, seele_search)` — structurally has no `fact_submit`.
2. **Fact and target checks** run at different points. Every fact goes through Seele, and each verification result is logged in `GlobalMemory`. Target submission and solved status additionally require an independent native build and axiom reports. The flow rejects source substitutions.
3. **Cascade revocation**: `fact_revoke(fact_id)` archives the target fact and all transitive dependents into `fact_graph/_revoked/` and records each in `fact_graph/revocation_log.jsonl`.
4. **Zero-config 4-tier Seele bootstrap** (`_seele/runtime.py`):
   - **Tier 1 (`existing`)**: Connects directly to `params.seele_endpoint` or `SEELE_ENDPOINT`.
   - **Tier 2 (`pool`)**: Acquires 1 manager + N worker nodes from `pools.seele_pool`.
   - **Tier 3 (`node`)**: Starts manager + worker inside `envs.seele`.
   - **Tier 4 (`local`)**: Starts ephemeral manager (`unix://` socket) + worker inside `workspace.derive_scratch("seele")`.

## Target verification

The workspace shell needs the official Linux x86-64 release of Lean 4.36.0, Lake, `nice` and `sha256sum`. Keep the pinned dependency cache at `.lake/packages` and mount it read-only in the workspace sandbox. The release and PaperLean can print the same version and commit. The verifier checks the release file hashes in `_seele/native.py`, removes inherited Lean search paths and uses the checked toolchain. The `stock_compat` setting controls preliminary checks. Target admission and completion always request Scheme C and require explicit NanoDa passes for the checked modules. A server that omits this evidence cannot certify a target. A diagnostic build without NanoDa cannot publish exports. These checks do not replace the official `check.sh root` run.

For benchmark projects, provide the original `lakefile.toml`, dependency manifest, `lean-toolchain`, `config.json`, `Submission.lean` and `Solution.lean`. The verifier stages the local import closure and runs `lake build Solution`. It queries both `Submission.<name>` and `<name>` for every configured theorem. Each report must exist exactly once. Permitted axioms are restricted to the configured subset of `propext`, `Classical.choice` and `Quot.sound`. Projects without benchmark entry points must build their actual Danus target modules and pass the same axiom restriction. A resumed run rechecks its targets.

Standalone candidate verifiers can load `_core/projection.py` with `runpy.run_path`. Call `project_submission(files)` on a path-to-bytes map containing the validated Submission tree. It follows imports starting at `Submission.lean` and returns the selected files in stable path order. Missing modules, cycles and forbidden imports are fatal. Only missing active helper exports are eligible for generation in FactGraph. `project_fact` changes Danus fact import paths and leaves the rest of the source intact.

## Optional deterministic source adaptation

The [standalone adapter](docs/stock_adapter.md) checks a trusted source tree in a separate directory. Adaptation defaults to off. No workflow invokes it automatically.

```sh
python _seele/stock_adapter.py SRC DST --stock "$STOCK_LEAN" --adapt --paper "$PAPER_LEAN"
```

Only deterministic Stock Lean timeouts are eligible. The adapter preserves option directives, compares declaration types and axiom dependencies, and recompiles candidates with Stock Lean. A successful export is preliminary. Run all normal native, NanoDa and official checks on the exported source.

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

### Native regression tests

Set `DANUS_TEST_NATIVE=1` to run the synthetic Lake build and axiom probe. To test rejection of a same-version PaperLean installation, set `DANUS_TEST_PAPER` to its Lean executable.

## License

Apache-2.0 — see [LICENSE](LICENSE).
