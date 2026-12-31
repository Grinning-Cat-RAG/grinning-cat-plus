import logging
from typing import Any, List

from langchain_ollama import ChatOllama
from langchain_openai.chat_models import ChatOpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

logger = logging.getLogger(__name__)

# Fields that are NOT ChatOpenAI fields: popped from the constructor kwargs and
# assigned after the Pydantic init for runtime use (multimodal dispatch,
# context-window splitting, accounting). Module-level on purpose: an underscore
# class variable would be treated by Pydantic as a private attribute.
_OPENROUTER_EXTRA_FIELDS = (
    "is_multimodal",
    "max_token_context",
    "input_modalities",
    "prompt_cost_per_1m",
    "completion_cost_per_1m",
    "input_cache_read_cost_per_1m",
    "request_cost",
    "max_output_tokens",
    "supported_parameters",
)

# Native ChatOpenAI sampling controls: forwarded only when explicitly set.
_OPENROUTER_NATIVE_SAMPLING_FIELDS = (
    "frequency_penalty",
    "presence_penalty",
    "top_p",
    "stop",
    "seed",
)

# Non-native sampling controls: sent through ``model_kwargs["extra_body"]`` and
# only when the selected model advertises them in ``supported_parameters``.
_OPENROUTER_EXTRA_BODY_FIELDS = (
    "repetition_penalty",
    "top_k",
    "min_p",
)


class CustomOpenAI(ChatOpenAI):
    def __init__(self, **kwargs):
        kwargs.setdefault("model_kwargs", {})
        super().__init__(**kwargs)


class CustomOllama(ChatOllama):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("base_url", "").endswith("/"):
            kwargs["base_url"] = kwargs["base_url"][:-1]
        super().__init__(**kwargs)


class OpenRouterLLM(CustomOpenAI):
    """ChatOpenAI bound to OpenRouter's OpenAI-compatible API.

    The ``LLMOpenRouterConfig`` settings carry extra fields that LangChain's
    ``ChatOpenAI`` does not know about (``is_multimodal``, ``max_token_context``,
    the per-1M-token costs used for accounting, ...). This class pops those fields
    out of the constructor kwargs before delegating to ``ChatOpenAI``, then assigns
    them back so the rest of the framework (multimodal dispatch, context-window
    splitting, accounting) can read the model capabilities off the instance at
    runtime.

    ``max_completion_tokens`` is deliberately not among them: it is a real
    ``ChatOpenAI`` field (alias of ``max_tokens``) and must reach LangChain.
    ``max_output_tokens`` is an explicit request cap: when set it overrides the
    catalog ``max_completion_tokens`` value for the actual request.
    """

    # Declared so that the post-init `setattr` below is accepted: Pydantic v2
    # rejects assignment to an undeclared name. Assignment does NOT revalidate
    # (`validate_assignment` is False by default), so the stored values reach the
    # instance exactly as the config produced them. They do not leak into the
    # request payload, which ChatOpenAI builds from its own params.
    is_multimodal: bool | None = None
    max_token_context: int | None = None
    input_modalities: List[str] | None = None
    prompt_cost_per_1m: float | None = None
    completion_cost_per_1m: float | None = None
    input_cache_read_cost_per_1m: float | None = None
    request_cost: float | None = None
    max_output_tokens: int | None = None
    supported_parameters: List[str] | None = None

    @property
    def max_completion_tokens(self) -> int | None:
        """Expose the effective output cap under the config field name."""
        return self.max_tokens

    def __init__(self, **kwargs: Any) -> None:
        # Pop model-capability fields BEFORE the Pydantic init: they are not
        # ChatOpenAI constructor arguments.
        extra = {field: kwargs.pop(field, None) for field in _OPENROUTER_EXTRA_FIELDS}

        # Explicit request cap overrides the catalog capability value; when None
        # the catalog ``max_completion_tokens`` (if any) is kept untouched.
        max_output_tokens = extra["max_output_tokens"]
        if max_output_tokens is not None:
            kwargs["max_completion_tokens"] = max_output_tokens

        # Native ChatOpenAI sampling controls: forward only when explicitly set.
        for field in _OPENROUTER_NATIVE_SAMPLING_FIELDS:
            value = kwargs.pop(field, None)
            if value is not None:
                kwargs[field] = value

        # Non-native sampling controls go through extra_body and only when the
        # selected model advertises support in supported_parameters.
        supported_parameters = extra["supported_parameters"] or []
        extra_body: dict[str, Any] = {}
        for field in _OPENROUTER_EXTRA_BODY_FIELDS:
            value = kwargs.pop(field, None)
            if value is None:
                continue
            if field in supported_parameters:
                extra_body[field] = value
            else:
                logger.warning(
                    "OpenRouter model '%s' does not support '%s'; omitting it from the request",
                    kwargs.get("model") or kwargs.get("model_name"),
                    field,
                )

        if extra_body:
            model_kwargs = kwargs.setdefault("model_kwargs", {})
            existing_extra_body = model_kwargs.get("extra_body")
            if isinstance(existing_extra_body, dict):
                merged_extra_body = dict(existing_extra_body)
                merged_extra_body.update(extra_body)
                model_kwargs["extra_body"] = merged_extra_body
            else:
                model_kwargs["extra_body"] = extra_body

        # OpenRouter attribution headers (optional, recommended by OpenRouter).
        referer = kwargs.pop("referer", None)
        site_title = kwargs.pop("site_title", None)
        default_headers = dict(kwargs.pop("default_headers", None) or {})
        if referer:
            default_headers["HTTP-Referer"] = referer
        if site_title:
            default_headers["X-Title"] = site_title
        if default_headers:
            kwargs["default_headers"] = default_headers

        kwargs.setdefault("base_url", OPENROUTER_BASE_URL)

        # Pydantic init: must complete before touching instance attributes.
        # CustomOpenAI.__init__ preserves any model_kwargs passed here (e.g. the
        # extra_body built above) and defaults it to {} when absent.
        super().__init__(**kwargs)

        # Store the capability fields AFTER the Pydantic init.
        for field, value in extra.items():
            setattr(self, field, value)
