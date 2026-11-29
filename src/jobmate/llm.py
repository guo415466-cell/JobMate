"""Shared DeepSeek client."""

import json
import os
from typing import Literal

from langsmith.wrappers import wrap_openai
from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.chat.chat_completion import Choice


def _completion(
    messages: list[ChatCompletionMessageParam],
    *,
    response_type: Literal["json_object", "text"],
    tools: list[ChatCompletionToolParam] | None = None,
) -> Choice:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError("请设置 DEEPSEEK_API_KEY")
    model = os.getenv("JOBMATE_LLM_MODEL", "deepseek-flash")
    try:
        with OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=120) as client:
            response = wrap_openai(client, chat_name="DeepSeek").chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": response_type},
                max_tokens=8192,
                extra_body={"thinking": {"type": "disabled"}},
                **({"tools": tools, "tool_choice": "auto"} if tools else {}),
            )
    except APIError as error:
        raise RuntimeError(f"DeepSeek 请求失败（{type(error).__name__}）") from error

    return response.choices[0]


def deepseek_agent_turn(
    messages: list[ChatCompletionMessageParam], tools: list[ChatCompletionToolParam]
) -> Choice:
    return _completion(messages, response_type="json_object", tools=tools)


def deepseek_completion(
    system_prompt: str, payload: dict, *, response_type: Literal["json_object", "text"]
) -> str:
    choice = _completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        response_type=response_type,
    )
    content = choice.message.content
    if choice.finish_reason != "stop" or not content or not content.strip():
        raise RuntimeError("DeepSeek 未返回完整的响应")
    return content


def deepseek_json(system_prompt: str, payload: dict) -> str:
    return deepseek_completion(system_prompt, payload, response_type="json_object")


def deepseek_json_array(system_prompt: str, payload: dict) -> str:
    """Request text so the caller can validate a top-level JSON array."""
    return deepseek_completion(system_prompt, payload, response_type="text")


def deepseek_markdown(system_prompt: str, payload: dict) -> str:
    return deepseek_completion(system_prompt, payload, response_type="text")
