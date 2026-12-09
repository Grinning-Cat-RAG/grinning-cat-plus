"""Unit tests for the OpenRouter catalog fallback and negative cache.

These tests run against the plugin package loaded by tests/conftest.py as
``grinning_cat_plus``. They use monkeypatch only; no real network.
"""
from __future__ import annotations

from grinning_cat_plus import factories
from grinning_cat_plus.llms import openrouter
from grinning_cat_plus.llms.configs import LLMOpenRouterBaseConfig


def test_build_openrouter_config_keeps_name_when_catalog_empty(monkeypatch):
    monkeypatch.setattr(factories, "model_ids", lambda: [])
    cls = factories._build_openrouter_config()
    assert cls.__name__ == "LLMOpenRouterConfig"
    assert issubclass(cls, LLMOpenRouterBaseConfig)


def test_get_catalog_negative_cache(monkeypatch):
    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("network down")

    monkeypatch.setattr(openrouter.httpx, "get", fake_get)
    monkeypatch.setattr(openrouter, "_catalog_cache", (0.0, None))
    monkeypatch.setattr(openrouter, "_catalog_failed_at", 0.0, raising=False)

    openrouter.get_catalog()
    openrouter.get_catalog()
    assert calls["n"] == 1


def test_get_catalog_force_bypasses_negative_cache(monkeypatch):
    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("network down")

    monkeypatch.setattr(openrouter.httpx, "get", fake_get)
    monkeypatch.setattr(openrouter, "_catalog_cache", (0.0, None))
    monkeypatch.setattr(openrouter, "_catalog_failed_at", 0.0, raising=False)

    openrouter.get_catalog()
    openrouter.get_catalog(force=True)
    assert calls["n"] == 2
