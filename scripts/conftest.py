"""Explicit timing scale for existing subsecond recorder simulations."""

import pytest


@pytest.fixture
def subsecond_collection_saves(monkeypatch):
    """Keep storage/motion fixtures short; real 3s boundaries have separate tests."""
    from scripts import collection_save_guard

    monkeypatch.setattr(collection_save_guard, "MIN_EPISODE_SAVE_S", 0.0)
