"""HTTP front for the gateway. Run: uvicorn llmlab.gateway.app:create_app --factory --port 8000"""
from __future__ import annotations

import os

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .providers import FakeProvider, LLMProvider
from .router import Gateway, GatewayConfig, GatewayError, RateLimited


class ChatRequest(BaseModel):
    messages: list[dict]
    model: str | None = None
    temperature: float = 0.0
    response_schema: dict | None = None


def build_gateway_from_env() -> Gateway:
    """Groq 70B primary + Groq 8B fallback when GROQ_API_KEY is set; otherwise an offline fake provider."""
    if os.environ.get("GROQ_API_KEY"):
        from ..core.llm import GroqLLM

        providers = [LLMProvider(GroqLLM("llama-3.3-70b-versatile")), LLMProvider(GroqLLM("llama-3.1-8b-instant"))]
    else:
        providers = [FakeProvider("fake-primary", reply="offline demo reply")]
    return Gateway(providers, GatewayConfig(rate_limit_per_min=int(os.environ.get("GATEWAY_RPM", "0")) or None))


def create_app(gateway: Gateway | None = None) -> FastAPI:
    gw = gateway or build_gateway_from_env()
    app = FastAPI(title="llmlab gateway")

    @app.post("/v1/chat")
    def chat(req: ChatRequest, x_api_key: str = Header(default="anon")):
        try:
            r = gw.chat(req.messages, model=req.model, temperature=req.temperature,
                        response_schema=req.response_schema, api_key=x_api_key)
        except RateLimited as e:
            return JSONResponse({"error": str(e)}, status_code=429, headers={"Retry-After": str(int(e.retry_after) + 1)})
        except GatewayError as e:
            return JSONResponse({"error": str(e), "attempts": e.attempts}, status_code=e.status)
        return {"text": r.text, "provider": r.provider, "cached": r.cached, "repairs": r.repairs,
                "attempts": r.attempts, "parsed": r.parsed}

    @app.get("/health")
    def health():
        return {"providers": gw.health()}

    @app.get("/metrics")
    def metrics():
        return {"counters": gw.metrics, "success_by_provider": gw.success_by_provider}

    return app

