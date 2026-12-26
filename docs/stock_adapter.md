# Optional Stock Lean source adapter

This standalone preprocessor has no runtime hook. Use Python 3.11+ and a trusted source tree. The scripts use only the Python standard library and Lean. From the repository root, run a Stock-only check and export with

```sh
python _seele/stock_adapter.py SRC DST --stock "$STOCK_LEAN"
```

To allow deterministic timeout adaptation, choose a fresh destination and explicitly enable PaperLean.

```sh
python _seele/stock_adapter.py SRC ADAPTED --adapt --paper "$PAPER_LEAN"
```

- Supply actual executables. `--stock` and `--lake` use `STOCK_LEAN` and `STOCK_LAKE`, falling back to `lean` and `lake` on PATH. Lake is used only for a Lean configuration. With `--adapt`, supply `--paper` or `PAPER_LEAN`. Without the switch, PaperLean is ignored and a timeout fails the check.
- Compiler SHA-256 pins in `_seele/stock_adapter.py` identify the tested Linux x86-64 Stock Lean 4.36.0 and PaperLean 0.2.6 executables. Both report Lean 4.36.0. Shims and other builds fail the pin check. Supply trusted matching libraries, Lake and prebuilt dependencies. Lean and Lake can execute arbitrary code.
- Use disjoint input, destination and scratch directories. Destination and scratch must be absent or empty. Scratch defaults to the destination name with `.work` appended. Set `--work-dir` to override it. Only consume the destination after exit code zero. Keep build objects, logs, source snapshots and `adaptation_manifest.json` in scratch private.
- Start with a clean source directory. Regular files are copied except the top-level `.lake` and `.git` trees. Other symlinks are rejected. Modules must match their import paths under the root. Use plain Lean or a declarative Lake project with flat package options, no custom build hooks, plugins, alternate source roots or per-target overrides. Dependencies come from `SRC/.lake/packages`, `--packages`, or ordered `--lean-path` directories separated by the platform path separator.

## Checks and limits

The adapter builds local imports first. Stock successes pass through byte for byte. For packages with both `config.json` and `holes.json` specifying challenge and solution modules, the challenge and `WorkspaceTest` are copied outside the audit. The solution root and `ChallengeDeps` are checked and protected from edits.

Only a Stock deterministic timeout can trigger an adaptation attempt. PaperLean must accept the original module. The drivers try explicit instance synthesis, private theorem extraction and kernel proof DAG reconstruction in order as applicable. Candidates must retain import headers and option directives, including heartbeat limits. The kernel DAG pass declines to lift helpers outside a scoped option. Stock recompiles the result. The verifier compares declaration types, visibility, universe parameters and transitive axioms, allowing new private theorem helpers and variation in generated auxiliaries. A final Stock audit rejects local axioms and dependencies beyond `propext`, `Classical.choice` and `Quot.sound`.

**Run the normal official checks on the exported source.** This tool cannot certify official acceptance or replace native Stock Lean or NanoDa verification.

Run `python -m pytest tests/test_stock_adapter.py` for synthetic tests. Set `STOCK_LEAN` for native controls and also `PAPER_LEAN` for a real timeout transformation.
