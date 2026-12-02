"""Reuse gateway authorization, Ollama client, deadline and inference slots."""

import asyncio

from fastapi import Depends, Request
from fastapi.responses import JSONResponse

from .config import RagSettings, load_settings
from .contracts import Answer, Question, RagError
from .database import ManualDatabase
from .service import ManualLookup


def install_routes(app, gateway_settings, authorize, call_ollama,
                   settings: RagSettings | None = None):
    config = settings if settings is not None else load_settings()
    agents = getattr(app.state, "agents", None)
    app.state.rag = ManualLookup(config, ManualDatabase(config),
                                 agents.repair_format_prompt if agents is not None else None)

    @app.exception_handler(RagError)
    async def handle_rag_error(request: Request, exc: RagError):
        return JSONResponse(status_code=exc.status, content={
            "error": {"code": exc.code, "message": exc.message},
        })

    @app.post("/rag/ask", response_model=Answer, tags=["维修手册"], dependencies=[Depends(authorize)])
    async def ask(body: Question, request: Request):
        module = request.app.state.rag
        if not module.settings.enabled:
            raise RagError(503, "rag_disabled", "请运行 rag/setup.ps1 并导入手册，设置 RAG_ENABLED=true 后重启服务")

        async def model_call(messages, schema):
            slots = request.app.state.slots
            try:
                await asyncio.wait_for(slots.acquire(), timeout=gateway_settings.queue_timeout_seconds)
            except TimeoutError as exc:
                raise RagError(503, "server_busy", "模型繁忙，请稍后重试") from exc
            try:
                payload = {"model": gateway_settings.model, "messages": messages, "stream": False,
                           "format": schema, "think": False,
                           "options": {"temperature": 0, "num_predict": 8192}}
                if gateway_settings.num_ctx is not None:
                    payload["options"]["num_ctx"] = gateway_settings.num_ctx
                if gateway_settings.keep_alive is not None:
                    payload["keep_alive"] = gateway_settings.keep_alive
                return await call_ollama(request, payload)
            finally:
                slots.release()

        return await module.ask(body.question, model_call)
