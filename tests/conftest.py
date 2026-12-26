"""Provide independent native responses for the pre-existing fake Seele workspaces."""

import pytest


@pytest.fixture
def fake_native(monkeypatch):
    async def verify(fs, shell, stage, target):
        assert target.names
        assert target.modules
        assert (
            await fs.read_text(f"{stage}/lean-toolchain")
            == "leanprover/lean4:v4.36.0\n"
        )
        assert await fs.read_text(f"{stage}/lakefile.toml")
        for mod in target.modules:
            assert await fs.read_text(f"{stage}/{mod.replace('.', '/')}.lean")

    monkeypatch.setattr("_core.factgraph.verify_native", verify)
