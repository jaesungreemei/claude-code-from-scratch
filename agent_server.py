"""
agent_server.py: FastAPI SSE 서버 — 챕터별 에이전트 루프를 웹 UI로 노출한다.

엔드포인트:
  POST /api/turn     — SSE 스트림 (thinking | tool_call | tool_result | text | done | error)
  GET  /api/chapters — 챕터별 도구 목록
  GET  /api/health   — 헬스체크
"""

import json
import os
import queue
import threading
from typing import Any

from anthropic import Anthropic
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel

# Use AGENT_BASE_URL / AGENT_API_KEY — names that core.py's load_dotenv(override=True)
# does NOT touch, so they survive even when uvicorn inherits a process environment
# that was already modified by the parent's dotenv load.
_base_url = os.environ.get("AGENT_BASE_URL", "http://litellm:4000")
_api_key = os.environ.get("AGENT_API_KEY", "sk-dummy")

from core import (
    BASIC_TOOLS,
    EXTENDED_TOOLS,
    DEFAULT_SYSTEM,
    run_bash,
    run_read,
    run_write,
    run_grep,
    run_glob,
    run_revert,
)

# ─────────────────────────────────────────── #
# Anthropic 클라이언트 (LiteLLM 프록시 경유)  #
# ─────────────────────────────────────────── #

client = Anthropic(base_url=_base_url, api_key=_api_key)

# ─────────────────────────────────────────── #
# TodoWrite 도구                               #
# ─────────────────────────────────────────── #

_TODO_PATH = "/workspace/todo.md"

_TODO_WRITE_TOOL: dict[str, Any] = {
    "name": "todo_write",
    "description": "Write or update a structured TODO list. Pass a list of task objects with status and content.",
    "input_schema": {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done"],
                        },
                        "content": {"type": "string"},
                        "priority": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                    },
                    "required": ["status", "content"],
                },
            }
        },
        "required": ["tasks"],
    },
}


def _run_todo_write(tasks: list[dict[str, Any]]) -> str:
    lines = [f"[{t.get('status', 'pending')}] {t['content']}" for t in tasks]
    content = "\n".join(lines)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(_TODO_PATH)), exist_ok=True)
        with open(_TODO_PATH, "w", encoding="utf-8") as f:
            f.write(content)
        return f"TODO 저장됨:\n{content}"
    except Exception as exc:
        return f"Error: {exc}"


# ─────────────────────────────────────────── #
# 챕터별 도구 세트                              #
# ─────────────────────────────────────────── #

_BASIC_WITH_TODO = BASIC_TOOLS + [_TODO_WRITE_TOOL]
_EXTENDED_WITH_TODO = EXTENDED_TOOLS + [_TODO_WRITE_TOOL]

CHAPTER_TOOL_SCHEMAS: dict[str, list[dict[str, Any]]] = {
    "s01": BASIC_TOOLS,
    "s02": BASIC_TOOLS,
    "s03": _BASIC_WITH_TODO,
    "s04": _BASIC_WITH_TODO,
    "s05": _EXTENDED_WITH_TODO,
    "s06": _EXTENDED_WITH_TODO,
    "s07": _EXTENDED_WITH_TODO,
    "s08": _EXTENDED_WITH_TODO,
    "s09": _EXTENDED_WITH_TODO,
    "s10": _EXTENDED_WITH_TODO,
    "s11": _EXTENDED_WITH_TODO,
    "s12": _EXTENDED_WITH_TODO,
    "s13": _EXTENDED_WITH_TODO,
    "s14": _EXTENDED_WITH_TODO,
    "s15": _EXTENDED_WITH_TODO,
    "s16": _EXTENDED_WITH_TODO,
    "s17": _EXTENDED_WITH_TODO,
    "s18": _EXTENDED_WITH_TODO,
    "s19": _EXTENDED_WITH_TODO,
    "s20": _EXTENDED_WITH_TODO,
    "s21": _EXTENDED_WITH_TODO,
    "s22": _EXTENDED_WITH_TODO,
    "s23": _EXTENDED_WITH_TODO,
}

_DISPATCH: dict[str, Any] = {
    "bash": lambda inp: run_bash(inp["command"]),
    "read": lambda inp: run_read(inp["path"], inp.get("start_line"), inp.get("end_line")),
    "write": lambda inp: run_write(inp["path"], inp["content"]),
    "grep": lambda inp: run_grep(inp["pattern"], inp.get("path", "."), inp.get("recursive", True)),
    "glob": lambda inp: run_glob(inp["pattern"]),
    "revert": lambda inp: run_revert(inp["path"]),
    "todo_write": lambda inp: _run_todo_write(inp["tasks"]),
}

# ─────────────────────────────────────────── #
# FastAPI 앱                                   #
# ─────────────────────────────────────────── #

app = FastAPI(title="Agent Sandbox API", version="1.0.0")

_cors_raw = os.environ.get("CORS_ORIGINS", "*")
_cors_origins = [o.strip() for o in _cors_raw.split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────── #
# 요청 모델                                    #
# ─────────────────────────────────────────── #


class _ChatMessage(BaseModel):
    role: str
    content: str


class TurnRequest(BaseModel):
    chapter_id: str
    messages: list[_ChatMessage]
    model: str = "gemma-4-26b"
    chapter_title: str = ""
    chapter_file: str = ""


# ─────────────────────────────────────────── #
# SSE 헬퍼                                     #
# ─────────────────────────────────────────── #


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


# ─────────────────────────────────────────── #
# 에이전트 루프 (별도 스레드에서 실행)          #
# ─────────────────────────────────────────── #


def _run_agent_loop(
    chapter_id: str,
    messages: list[_ChatMessage],
    model: str,
    q: queue.Queue[str | None],
    chapter_title: str = "",
    chapter_file: str = "",
) -> None:
    tools = CHAPTER_TOOL_SCHEMAS.get(chapter_id, BASIC_TOOLS)
    tool_names = [t["name"] for t in tools]

    title_part = f" — {chapter_title}" if chapter_title else ""
    file_part = (
        f"당신은 {chapter_file} 스크립트가 시연하는 패턴을 실제로 보여주는 에이전트입니다.\n"
        if chapter_file
        else ""
    )
    system = (
        f"{DEFAULT_SYSTEM}\n\n"
        f"현재 챕터: {chapter_id}{title_part}.\n"
        f"{file_part}"
        f"사용 가능한 도구: {', '.join(tool_names)}."
    )

    api_messages: list[dict[str, Any]] = [
        {"role": m.role, "content": m.content} for m in messages
    ]

    try:
        while True:
            q.put(_sse({"type": "thinking"}))

            response = client.messages.create(
                model=model,
                system=system,
                messages=api_messages,
                tools=tools,
                max_tokens=8192,
            )

            full_text = "".join(
                block.text
                for block in response.content
                if hasattr(block, "type") and block.type == "text"
            )

            if full_text:
                q.put(_sse({"type": "text", "content": full_text}))

            if response.stop_reason != "tool_use":
                usage_info: dict[str, int] | None = None
                if hasattr(response, "usage") and response.usage:
                    usage_info = {
                        "input_tokens": response.usage.input_tokens,
                        "output_tokens": response.usage.output_tokens,
                    }
                q.put(_sse({"type": "done", "usage": usage_info}))
                break

            # tool_use 블록 처리
            tool_results: list[dict[str, Any]] = []
            for block in response.content:
                if not (hasattr(block, "type") and block.type == "tool_use"):
                    continue

                name = block.name
                inp = block.input
                uid = block.id

                q.put(_sse({"type": "tool_call", "name": name, "input": inp}))

                handler = _DISPATCH.get(name)
                if handler:
                    try:
                        if name == "write":
                            file_path = inp.get("path", "")
                            try:
                                with open(file_path, "r", encoding="utf-8") as _f:
                                    before_content: str | None = _f.read()
                            except Exception:
                                before_content = None
                            output = handler(inp)
                            result_evt: dict[str, Any] = {
                                "type": "tool_result",
                                "tool_use_id": uid,
                                "output": str(output),
                                "path": file_path,
                                "after": inp.get("content", ""),
                            }
                            if before_content is not None:
                                result_evt["before"] = before_content
                            q.put(_sse(result_evt))
                        else:
                            output = handler(inp)
                            q.put(_sse({"type": "tool_result", "tool_use_id": uid, "output": str(output)}))
                    except Exception as exc:
                        output = f"Error: {exc}"
                        q.put(_sse({"type": "tool_result", "tool_use_id": uid, "output": str(output)}))
                else:
                    output = f"Error: Unknown tool '{name}'"
                    q.put(_sse({"type": "tool_result", "tool_use_id": uid, "output": str(output)}))

                tool_results.append(
                    {"type": "tool_result", "tool_use_id": uid, "content": str(output)}
                )

            api_messages.append({"role": "assistant", "content": response.content})
            api_messages.append({"role": "user", "content": tool_results})

    except Exception as exc:
        q.put(_sse({"type": "error", "message": str(exc)}))
    finally:
        q.put(None)


# ─────────────────────────────────────────── #
# 엔드포인트                                   #
# ─────────────────────────────────────────── #


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/readme")
def readme() -> PlainTextResponse:
    try:
        with open("/workspace/README.md", "r", encoding="utf-8") as f:
            content = f.read()
        return PlainTextResponse(content, media_type="text/plain; charset=utf-8")
    except Exception as exc:
        return PlainTextResponse(f"Error: {exc}", status_code=500)


@app.get("/api/chapters")
def chapters() -> dict[str, list[str]]:
    return {
        cid: [t["name"] for t in tools]
        for cid, tools in CHAPTER_TOOL_SCHEMAS.items()
    }


@app.post("/api/turn")
def turn(request: TurnRequest) -> StreamingResponse:
    q: queue.Queue[str | None] = queue.Queue()

    thread = threading.Thread(
        target=_run_agent_loop,
        args=(request.chapter_id, request.messages, request.model, q),
        kwargs={"chapter_title": request.chapter_title, "chapter_file": request.chapter_file},
        daemon=True,
    )
    thread.start()

    def _generate():
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
