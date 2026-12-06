"""LLM access layer: provider selection, JSON structured-output helper.

Supports OpenAI (GPT) and Google (Gemini) via env config. If no API key is
configured, embedding falls back to a deterministic local hashing embedder so
upload/RAG indexing still works offline; LLM calls raise LLMNotConfigured.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import TypeVar

from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)


class LLMNotConfigured(RuntimeError):
    """Raised when an LLM call is attempted without an API key."""


def has_llm_key() -> bool:
    s = get_settings()
    if s.llm_provider.lower() == "gemini":
        return bool(s.gemini_api_key.strip())
    return bool(s.openai_api_key.strip())


def _require_key() -> None:
    if not has_llm_key():
        raise LLMNotConfigured(
            "No LLM API key configured for provider "
            f"'{get_settings().llm_provider}'. Set OPENAI_API_KEY or "
            "GEMINI_API_KEY (see .env.example)."
        )


@lru_cache
def get_chat_model():
    """Return a LangChain chat model bound to the configured provider."""
    _require_key()
    s = get_settings()
    if s.llm_provider.lower() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=s.gemini_model,
            google_api_key=s.gemini_api_key,
            temperature=s.llm_temperature,
            max_retries=2,
        )
    from langchain_openai import ChatOpenAI

    kwargs: dict = {}
    if s.openai_base_url.strip():
        kwargs["base_url"] = s.openai_base_url.strip()
    return ChatOpenAI(
        model=s.openai_model,
        api_key=s.openai_api_key,
        temperature=s.llm_temperature,
        max_retries=2,
        **kwargs,
    )


@lru_cache
def get_embedding_backend():
    """Return an embeddings backend (LangChain-compatible or local fallback)."""
    s = get_settings()
    provider = s.llm_provider.lower()
    key = s.gemini_api_key if provider == "gemini" else s.openai_api_key
    if key.strip():
        try:
            if provider == "gemini":
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                return GoogleGenerativeAIEmbeddings(
                    model=s.gemini_embedding_model, google_api_key=key
                )
            from langchain_openai import OpenAIEmbeddings

            emb_kwargs: dict = {}
            if s.openai_base_url.strip():
                # non-OpenAI endpoints (Groq/OpenRouter) usually lack an
                # embeddings API — construction succeeds and the call fails,
                # which RAGIndex.build_and_save falls back to local hashing.
                emb_kwargs["base_url"] = s.openai_base_url.strip()
            return OpenAIEmbeddings(
                model=s.embedding_model, api_key=key, **emb_kwargs
            )
        except Exception:  # noqa: BLE001 - fall back to local embeddings
            pass
    from app.services.hash_embeddings import HashingEmbeddings

    return HashingEmbeddings()


def message_text(response) -> str:
    """Flatten a chat-model response content (str or content-block list)."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", "") or ""))
        return "\n".join(parts)
    return str(content)


def extract_json(text: str):
    """Extract the first JSON object/array from LLM output (handles fences)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        # fall back to the outermost brace / bracket span
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            end = cand.rfind(closer)
            if start != -1 and end > start:
                try:
                    return json.loads(cand[start : end + 1])
                except json.JSONDecodeError:
                    continue
    return None


def llm_json(model, system: str, user: str, schema: type[T]) -> T:
    """Run an LLM call and validate the response into a Pydantic schema.

    Tries provider-native structured output first, then falls back to
    prompt-for-JSON + parse.
    """
    _require_key()
    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    try:
        structured = model.with_structured_output(schema)
        result = structured.invoke(messages)
        if result is not None:
            return result
    except Exception:  # noqa: BLE001 - fall through to plain JSON prompting
        pass

    json_system = (
        system
        + "\n\nRespond with ONE valid JSON value only. No markdown fences, "
        "no commentary, no trailing text."
    )
    resp = model.invoke(
        [SystemMessage(content=json_system), HumanMessage(content=user)]
    )
    data = extract_json(message_text(resp))
    if data is None:
        raise ValueError("LLM did not return parseable JSON")
    return schema.model_validate(data)


def llm_text(model, system: str, user: str) -> str:
    """Plain text LLM call."""
    _require_key()
    from langchain_core.messages import HumanMessage, SystemMessage

    resp = model.invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )
    return message_text(resp).strip()
