from __future__ import annotations

import os
from contextvars import ContextVar, Token
from typing import Any, Dict, List, Optional

from agents import Agent, FileSearchTool, ModelSettings, OpenAIResponsesModel, function_tool
from chatkit.agents import AgentContext
from cli.config import RootConfig, require_model
from cli.env_utils import build_openai_client
from openai import AsyncOpenAI, OpenAI
from openai.types.shared import Reasoning
from retrieval.pipeline import retrieve_custom_chunks
from stores.base import make_store_from_config

# Cache the last chunks retrieved for each thread so the backend can derive
# citations once the assistant responds.
_RETRIEVAL_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_THREAD_ID_CTX: ContextVar[Optional[str]] = ContextVar(
    "assistant_thread_id", default=None
)


with open(
    os.path.join(os.path.dirname(__file__), "../../../prompts/system/assistant.md"),
    "r",
    encoding="utf-8",
) as f:
    KNOWLEDGE_ASSISTANT_INSTRUCTIONS = f.read().strip()


def record_retrieved_chunks(
    thread_id: Optional[str], chunks: List[Dict[str, Any]]
) -> None:
    if not thread_id or not chunks:
        return
    # Store a shallow copy so downstream consumers can mutate safely.
    _RETRIEVAL_CACHE[thread_id] = [dict(c) for c in chunks]


def get_last_retrieved_chunks(thread_id: str) -> List[Dict[str, Any]]:
    chunks = _RETRIEVAL_CACHE.get(thread_id, [])
    return [dict(c) for c in chunks]


def clear_last_retrieved_chunks(thread_id: str) -> None:
    _RETRIEVAL_CACHE.pop(thread_id, None)


def set_current_thread(thread_id: Optional[str]) -> Token[Optional[str]]:
    return _THREAD_ID_CTX.set(thread_id)


def reset_current_thread(token: Token[Optional[str]]) -> None:
    _THREAD_ID_CTX.reset(token)


def _build_tools(cfg: RootConfig, client: OpenAI) -> List[Any]:
    backend = getattr(getattr(cfg, "vector_store", None), "backend", None)
    if backend == "openai_file_search":
        vector_store_id = os.getenv("VECTOR_STORE_ID")
        if not vector_store_id:
            # Fall back to configured ID if present
            vs_cfg = getattr(cfg.vector_store, "openai_file_search", None)
            vector_store_id = getattr(vs_cfg, "vector_store_id", None)

        return [
            FileSearchTool(
                vector_store_ids=[vector_store_id],
                max_num_results=getattr(cfg.query, "top_k", 8),
            )
        ]
    if backend == "custom":
        store = make_store_from_config(cfg)

        @function_tool(name_override="retrieve_context")
        def _retrieve_tool(query: str) -> Dict[str, Any]:
            resolved_query = (query or "").strip()
            if not resolved_query:
                raise ValueError("retrieve_context tool requires a non-empty query")
            chunks = retrieve_custom_chunks(
                cfg=cfg,
                store=store,
                client=client,
                query=resolved_query,
            )
            payload_chunks = [
                {
                    "doc_id": chunk.get("doc_id"),
                    "title": chunk.get("title"),
                    "text": chunk.get("text"),
                    "score": chunk.get("score"),
                    "similarity_score": chunk.get("similarity_score"),
                    "metadata": chunk.get("metadata", {}),
                    "page": chunk.get("page"),
                }
                for chunk in chunks
            ]
            record_retrieved_chunks(_THREAD_ID_CTX.get(), payload_chunks)
            return {"chunks": payload_chunks}

        return [_retrieve_tool]

    return []


def build_agent(cfg: RootConfig) -> Agent[AgentContext]:
    """Bind web chat and its retrieval tools to the job's configuration."""
    model = require_model(cfg.synthesis.model, "synthesis.model")
    client = build_openai_client(cfg)
    async_client = AsyncOpenAI(
        api_key=client.api_key,
        base_url=str(client.base_url),
        organization=client.organization,
        project=client.project,
    )
    return Agent[AgentContext](
        model=OpenAIResponsesModel(model, async_client),
        model_settings=ModelSettings(reasoning=Reasoning(effort=cfg.synthesis.reasoning_effort)),
        name="Knowledge Retrieval",
        instructions=KNOWLEDGE_ASSISTANT_INSTRUCTIONS,
        tools=_build_tools(cfg, client),
    )
