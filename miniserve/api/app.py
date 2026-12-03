import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.responses import Response

from miniserve.api.deps import get_engine
from miniserve.api.errors import APIError, install_error_handlers
from miniserve.api.routers import chat, completions, health, metrics, models
from miniserve.api.schemas import ChatCompletionRequest, CompletionRequest
from miniserve.api.settings import Settings
from miniserve.config import EngineConfig
from miniserve.engine.engine import AsyncEngine, Engine


def config_from_settings(settings: Settings) -> EngineConfig:
    return EngineConfig(
        model=settings.model,
        device=settings.device,
        max_model_len=settings.max_model_len,
        attention_backend=settings.attention_backend,
        block_size=settings.block_size,
        max_num_seqs=settings.max_num_seqs,
        max_num_batched_tokens=settings.max_num_batched_tokens,
        gpu_memory_utilization=settings.gpu_memory_utilization,
        enable_prefix_caching=settings.enable_prefix_caching,
        use_cuda_graphs=settings.use_cuda_graphs,
        quantization=settings.quantization,
        decode_backend="compiled" if settings.compile else "eager",
        trace_dir=settings.trace_dir,
        eagle_model=settings.eagle_model,
        eagle_tokens=settings.eagle_tokens,
    )


def create_app(cfg: EngineConfig | None = None) -> FastAPI:
    if cfg is None:
        cfg = config_from_settings(Settings.from_env())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = AsyncEngine(Engine(cfg)).start()
        app.state.engine = engine
        app.state.cfg = cfg
        app.state.started_at = time.time()
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(
        title="miniserve",
        version="0.1.0",
        description="A tiny vLLM-style inference server",
        lifespan=lifespan,
    )

    install_error_handlers(app)

    app.include_router(health.router, tags=["health"])
    app.include_router(models.router, tags=["models"])
    app.include_router(chat.router, tags=["chat"])
    app.include_router(completions.router, tags=["completions"])
    app.include_router(metrics.router, tags=["metrics"])

    @app.post("/internal/chat/token-cost", include_in_schema=False)
    def chat_cost(body: ChatCompletionRequest, aeng=Depends(get_engine)):
        ids, params = chat.prepare_chat(aeng.engine, body)
        return {
            "tokens": len(ids) + params.max_tokens,
            "stream": body.stream,
            "include_usage": bool(body.stream_options and body.stream_options.include_usage),
        }

    @app.post("/internal/completions/token-cost", include_in_schema=False)
    def completion_cost(body: CompletionRequest, aeng=Depends(get_engine)):
        prepared = completions.prepare_completions(aeng.engine, body)
        return {
            "tokens": sum(len(ids) + params.max_tokens for _, ids, params in prepared),
            "stream": body.stream,
            "include_usage": bool(body.stream_options and body.stream_options.include_usage),
        }

    @app.post("/internal/abort/{request_id}", include_in_schema=False)
    def abort(request_id: str, aeng=Depends(get_engine)):
        if not request_id.startswith(("chatcmpl-", "cmpl-")):
            raise APIError(400, "invalid completion request id")
        aeng.abort(request_id)
        return Response(status_code=202)

    @app.get("/")
    def root():
        return {"service": "miniserve", "model": cfg.model, "docs": "/docs"}

    return app
