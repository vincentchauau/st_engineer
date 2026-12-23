"""Composition root: wires config, tools and the LLM client into a ready harness."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from harness.agent import AgentHarness, LlmClient
from harness.config import Config, load_config
from harness.llm.mock_llm import MockLlm
from harness.llm.openai_llm import OpenAiLlm
from harness.tools.mock_tools import create_mock_tools, load_mock_data
from harness.tools.spec import ToolSpec


@dataclass
class App:
    config: Config
    harness: AgentHarness


def create_llm(config: Config) -> LlmClient:
    if config.llm_provider == "openai":
        return OpenAiLlm(config.llm_api_key, config.llm_base_url, config.llm_model, config.llm_timeout_s)
    return MockLlm()


def create_app(
    env: Mapping[str, str] | None = None,
    llm: LlmClient | None = None,
    tools: Sequence[ToolSpec] | None = None,
) -> App:
    config = load_config(env if env is not None else os.environ)
    if tools is None:
        knowledge_base, services = load_mock_data()
        tools = create_mock_tools(knowledge_base, services)
    client = llm if llm is not None else create_llm(config)
    return App(config=config, harness=AgentHarness(client, tools, config))
