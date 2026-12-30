"""OpenRouter loop-control settings and catalog capability tests.

The plugin venv has no real Grinning Cat core (``cat``), so this module installs
minimal ``cat`` stubs at import time (following ``tests/test_rabbithole.py``)
before importing the plugin modules. The stubs are installed at module level so
that ``tests/test_openrouter_catalog.py`` (which imports ``factories``) can also
be collected in the same pytest run.
"""
from __future__ import annotations

import enum
import sys
import types

from pydantic import BaseModel, ConfigDict


class _Log:
    def warning(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


class _LLMSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    @classmethod
    def base_class(cls):
        return object

    @classmethod
    def pyclass(cls):
        return object


class _ChunkerSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class _EmbedderSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class _EmbedderMultimodalSettings(_EmbedderSettings):
    pass


class _FileManagerConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class _BaseFileManager:
    pass


class _FileResponse(BaseModel):
    pass


def _stub_cat() -> dict[str, types.ModuleType]:
    cat = types.ModuleType("cat")
    cat.hook = lambda **kwargs: (lambda fn: fn)
    cat.BillTheLizard = object
    cat.BaseChunker = object
    cat.EmbeddedBaseChunker = object
    cat.Embeddings = object
    cat.MultimodalEmbeddings = object

    cat_log = types.ModuleType("cat.log")
    cat_log.log = _Log()
    cat.log = cat_log

    cat_utils = types.ModuleType("cat.utils")
    cat_utils.Enum = enum.Enum
    cat_utils.retrieve_image = lambda *args, **kwargs: None
    cat.utils = cat_utils

    cat_db = types.ModuleType("cat.db")
    cat_db_database = types.ModuleType("cat.db.database")
    cat_db_database.DEFAULT_SYSTEM_KEY = "system:agent"
    cat_db_database.get_sync_db = lambda *args, **kwargs: None
    cat_db.database = cat_db_database

    cat_db_cruds = types.ModuleType("cat.db.cruds")
    cat_db_cruds_settings = types.ModuleType("cat.db.cruds.settings")
    cat_db_cruds_settings.format_key = lambda *args, **kwargs: ""
    cat_db_cruds.settings = cat_db_cruds_settings
    cat_db.cruds = cat_db_cruds

    cat_services = types.ModuleType("cat.services")
    cat_services_factory = types.ModuleType("cat.services.factory")
    cat_services.factory = cat_services_factory

    cat_factory_chunker = types.ModuleType("cat.services.factory.chunker")
    cat_factory_chunker.ChunkerSettings = _ChunkerSettings
    cat_services_factory.chunker = cat_factory_chunker

    cat_factory_embedder = types.ModuleType("cat.services.factory.embedder")
    cat_factory_embedder.EmbedderSettings = _EmbedderSettings
    cat_factory_embedder.EmbedderMultimodalSettings = _EmbedderMultimodalSettings
    cat_services_factory.embedder = cat_factory_embedder

    cat_factory_file_manager = types.ModuleType("cat.services.factory.file_manager")
    cat_factory_file_manager.FileManagerConfig = _FileManagerConfig
    cat_factory_file_manager.BaseFileManager = _BaseFileManager
    cat_factory_file_manager.FileResponse = _FileResponse
    cat_services_factory.file_manager = cat_factory_file_manager

    cat_factory_llm = types.ModuleType("cat.services.factory.llm")
    cat_factory_llm.LLMSettings = _LLMSettings
    cat_services_factory.llm = cat_factory_llm

    return {
        "cat": cat,
        "cat.log": cat_log,
        "cat.utils": cat_utils,
        "cat.db": cat_db,
        "cat.db.database": cat_db_database,
        "cat.db.cruds": cat_db_cruds,
        "cat.db.cruds.settings": cat_db_cruds_settings,
        "cat.services": cat_services,
        "cat.services.factory": cat_services_factory,
        "cat.services.factory.chunker": cat_factory_chunker,
        "cat.services.factory.embedder": cat_factory_embedder,
        "cat.services.factory.file_manager": cat_factory_file_manager,
        "cat.services.factory.llm": cat_factory_llm,
    }


def _install_cat_stubs() -> None:
    if "cat" in sys.modules:
        return
    try:
        import cat  # noqa: F401
    except ImportError:
        sys.modules.update(_stub_cat())


_install_cat_stubs()

from grinning_cat_plus.llms import openrouter, settings_hook  # noqa: E402
from grinning_cat_plus.llms.configs import LLMOpenRouterBaseConfig  # noqa: E402


def test_parse_catalog_preserves_supported_parameters():
    payload = {
        "data": [
            {
                "id": "test/model",
                "context_length": 128000,
                "top_provider": {"max_completion_tokens": 65536},
                "architecture": {"input_modalities": ["text", "image"]},
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                "supported_parameters": [
                    "temperature",
                    "top_p",
                    "repetition_penalty",
                    "top_k",
                ],
            },
            {
                "id": "test/no-params",
                "context_length": 4096,
                "top_provider": {},
                "architecture": {},
                "pricing": {},
            },
        ]
    }

    catalog = openrouter._parse_catalog(payload)
    by_id = {entry["id"]: entry for entry in catalog}

    assert by_id["test/model"]["supported_parameters"] == [
        "temperature",
        "top_p",
        "repetition_penalty",
        "top_k",
    ]
    assert by_id["test/no-params"]["supported_parameters"] == []


def test_save_hook_enriches_catalog_fields_and_preserves_request_controls(monkeypatch):
    catalog_info = {
        "id": "test/model",
        "context_length": 128000,
        "max_completion_tokens": 65536,
        "supported_parameters": [
            "temperature",
            "top_p",
            "repetition_penalty",
            "top_k",
        ],
        "input_modalities": ["text", "image"],
        "prompt_cost_per_1m": 1.0,
        "completion_cost_per_1m": 2.0,
        "input_cache_read_cost_per_1m": 0.5,
        "request_cost": None,
    }
    monkeypatch.setattr(
        settings_hook, "find_model", lambda model, force=False: catalog_info
    )

    payload = {
        "model": "test/model",
        "max_output_tokens": 8192,
        "frequency_penalty": 0.3,
        "presence_penalty": 0.2,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "top_k": 40,
        "min_p": 0.02,
        "stop": ["\n\n"],
        "seed": 7,
    }

    result = settings_hook.before_llm_settings_update(
        payload, "LLMOpenRouterConfig", cat=object()
    )

    assert result is payload
    assert result["supported_parameters"] == catalog_info["supported_parameters"]
    assert result["max_completion_tokens"] == 65536
    assert result["max_token_context"] == 128000
    assert result["is_multimodal"] is True
    assert result["input_modalities"] == ["text", "image"]
    assert result["max_output_tokens"] == 8192
    assert result["frequency_penalty"] == 0.3
    assert result["presence_penalty"] == 0.2
    assert result["top_p"] == 0.9
    assert result["repetition_penalty"] == 1.1
    assert result["top_k"] == 40
    assert result["min_p"] == 0.02
    assert result["stop"] == ["\n\n"]
    assert result["seed"] == 7

    for key in (
        "max_output_tokens",
        "frequency_penalty",
        "presence_penalty",
        "top_p",
        "repetition_penalty",
        "top_k",
        "min_p",
        "stop",
        "seed",
    ):
        assert key not in settings_hook._CATALOG_TO_SETTINGS
        assert key not in settings_hook._CATALOG_TO_SETTINGS.values()


def test_default_config_keeps_max_output_tokens_none():
    config = LLMOpenRouterBaseConfig(api_key="test", model="test/model")

    assert config.max_output_tokens is None
    assert config.frequency_penalty is None
    assert config.presence_penalty is None
    assert config.top_p is None
    assert config.repetition_penalty is None
    assert config.top_k is None
    assert config.min_p is None
    assert config.stop is None
    assert config.seed is None
    assert config.supported_parameters == []
    assert config.max_completion_tokens is None


def test_explicit_max_output_tokens_round_trips():
    config = LLMOpenRouterBaseConfig(
        api_key="test",
        model="test/model",
        max_output_tokens=16384,
        frequency_penalty=0.3,
        presence_penalty=0.2,
        top_p=0.9,
        repetition_penalty=1.1,
        top_k=40,
        min_p=0.02,
        stop=["STOP"],
        seed=42,
        supported_parameters=["repetition_penalty", "top_k", "min_p"],
    )

    assert config.max_output_tokens == 16384
    dumped = config.model_dump()
    assert dumped["max_output_tokens"] == 16384

    restored = LLMOpenRouterBaseConfig(**dumped)
    assert restored.max_output_tokens == 16384
    assert restored.frequency_penalty == 0.3
    assert restored.presence_penalty == 0.2
    assert restored.top_p == 0.9
    assert restored.repetition_penalty == 1.1
    assert restored.top_k == 40
    assert restored.min_p == 0.02
    assert restored.stop == ["STOP"]
    assert restored.seed == 42
    assert restored.supported_parameters == ["repetition_penalty", "top_k", "min_p"]


def test_schema_exposes_loop_control_and_capability_fields():
    schema = LLMOpenRouterBaseConfig.model_json_schema()
    properties = schema["properties"]

    expected = {
        "max_output_tokens",
        "frequency_penalty",
        "presence_penalty",
        "top_p",
        "repetition_penalty",
        "top_k",
        "min_p",
        "stop",
        "seed",
        "supported_parameters",
        "max_completion_tokens",
    }
    assert expected <= set(properties)
    assert properties["max_output_tokens"]["default"] is None
    assert properties["supported_parameters"]["type"] == "array"
