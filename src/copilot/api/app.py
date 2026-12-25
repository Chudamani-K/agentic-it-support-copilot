"""The FastAPI application factory.

    app = create_app()                                   # real models; services are built at start-up (lifespan)
    app = create_app(settings, services=..., users=...)  # tests: fakes injected, nothing loaded

Routes are thin: authentication is a dependency (deps.py), all decisions live in the agent graph and the ingestion pipeline.
CORS is OFF unless `API_CORS_ORIGINS` is set (Phase 7 will set the UI origin). Run with `scripts/run_api.py`.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from copilot import __version__
from copilot.api.deps import Limiters
from copilot.api.errors import register_error_handlers
from copilot.api.identity import DemoUsers, load_demo_users
from copilot.api.logging_config import configure_logging
from copilot.api.middleware import RequestContextMiddleware
from copilot.api.ratelimit import SlidingWindowLimiter
from copilot.api.routers import admin, audit, chat, documents, feedback, health, memory
from copilot.api.services import Services, build_services
from copilot.config import Settings, get_settings

log = logging.getLogger("copilot.api")


def create_app(settings: Settings | None = None, *, services: Services | None = None,
               users: DemoUsers | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    users_source = "injected"
    if users is None:
        users, users_source = load_demo_users(settings)        # may create data/demo_users.json (never printed)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.services is None:
            app.state.services = build_services(settings)       # loads the models, repairs the index: takes a few seconds
        log.info("started", extra={"event": "started", "detail": f"version={__version__} users={len(users)} "
                                                                 f"users_source={users_source}"})
        try:
            yield
        finally:
            if app.state.services is not None:
                app.state.services.close()

    app = FastAPI(
        title="Agentic IT Support Copilot API", version=__version__, lifespan=lifespan,
        description=("Phase 6 backend. DEMO authentication: bearer tokens mapped to demo users; not enterprise-grade."),
        docs_url="/docs" if settings.api_docs_enabled else None,
        redoc_url=None, openapi_url="/openapi.json" if settings.api_docs_enabled else None)
    app.state.settings = settings
    app.state.services = services
    app.state.users = users
    app.state.limiters = Limiters(
        chat=SlidingWindowLimiter(settings.api_chat_per_minute), upload=SlidingWindowLimiter(settings.api_upload_per_minute),
        auth_failures=SlidingWindowLimiter(settings.api_auth_failures_per_minute))
    register_error_handlers(app)
    if settings.api_cors_origins:                               # added first, so the request-context layer wraps it
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.api_cors_origins), allow_credentials=False,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"],
                           expose_headers=["X-Request-ID"])
    app.add_middleware(RequestContextMiddleware, settings=settings)
    for module in (health, chat, documents, feedback, memory, audit, admin):
        app.include_router(module.router)
    return app
