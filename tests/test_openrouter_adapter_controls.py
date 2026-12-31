"""OpenRouter adapter request-control tests.

Covers the explicit output cap, native sampling controls, supported
``extra_body`` parameters, unsupported-parameter warnings, and the
``CustomOpenAI`` ``model_kwargs`` regression.
"""
from __future__ import annotations

import logging

from grinning_cat_plus.llms.custom import CustomOpenAI, OpenRouterLLM


def test_explicit_max_output_tokens_and_supported_controls():
    llm = OpenRouterLLM(
        api_key="test",
        model="test/model",
        max_completion_tokens=65536,
        max_output_tokens=16384,
        frequency_penalty=0.3,
        presence_penalty=0.2,
        top_p=0.9,
        stop=["STOP"],
        seed=42,
        repetition_penalty=1.1,
        top_k=40,
        min_p=0.02,
        supported_parameters=["repetition_penalty", "top_k", "min_p"],
    )

    assert llm.max_completion_tokens == 16384
    assert llm.max_tokens == 16384
    assert llm.frequency_penalty == 0.3
    assert llm.presence_penalty == 0.2
    assert llm.top_p == 0.9
    assert llm.stop == ["STOP"]
    assert llm.seed == 42
    # ChatOpenAI 1.6 promotes model_kwargs["extra_body"] to its native
    # extra_body field; the effective request payload carries exactly the
    # supported non-native parameters.
    assert llm.extra_body == {
        "repetition_penalty": 1.1,
        "top_k": 40,
        "min_p": 0.02,
    }
    assert llm.max_output_tokens == 16384
    assert llm.supported_parameters == ["repetition_penalty", "top_k", "min_p"]
    assert "max_output_tokens" not in llm.model_kwargs
    assert "supported_parameters" not in llm.model_kwargs


def test_unsupported_extra_body_params_are_omitted_and_warned(caplog):
    with caplog.at_level(logging.WARNING):
        llm = OpenRouterLLM(
            api_key="test",
            model="test/model",
            repetition_penalty=1.1,
            top_k=40,
            min_p=0.02,
            supported_parameters=["temperature"],
        )

    assert llm.extra_body is None
    assert llm.model_kwargs == {}
    assert llm.supported_parameters == ["temperature"]
    assert "repetition_penalty" in caplog.text
    assert "top_k" in caplog.text
    assert "min_p" in caplog.text


def test_existing_model_kwargs_preserved():
    llm = OpenRouterLLM(
        api_key="test",
        model="test/model",
        model_kwargs={"existing": 1},
    )

    assert llm.model_kwargs == {"existing": 1}


def test_existing_model_kwargs_merged_with_extra_body():
    llm = OpenRouterLLM(
        api_key="test",
        model="test/model",
        model_kwargs={"existing": 1},
        top_k=40,
        supported_parameters=["top_k"],
    )

    assert llm.model_kwargs == {"existing": 1}
    assert llm.extra_body == {"top_k": 40}


def test_custom_openai_defaults_model_kwargs_to_empty_dict():
    llm = CustomOpenAI(api_key="test", model="x")

    assert llm.model_kwargs == {}


def test_custom_openai_preserves_provided_model_kwargs():
    llm = CustomOpenAI(api_key="test", model="x", model_kwargs={"existing": 1})

    assert llm.model_kwargs == {"existing": 1}


def test_none_max_output_tokens_preserves_catalog_max_completion_tokens():
    llm = OpenRouterLLM(
        api_key="test",
        model="test/model",
        max_completion_tokens=65536,
        max_output_tokens=None,
    )

    assert llm.max_completion_tokens == 65536
    assert llm.max_tokens == 65536
    assert llm.max_output_tokens is None
