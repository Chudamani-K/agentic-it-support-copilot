"""FastAPI dependencies: the shared services, and THE authentication boundary.

`authenticate` is the only place an identity is created. It reads the `Authorization: Bearer <token>` header and nothing else:
not the body, not the query string, not X-User-* style headers. 401 = no or unknown credentials, 403 = known caller whose role
may not do this. Replace this function to plug in real SSO; every endpoint depends on it, none parses identity itself.
"""
from dataclasses import dataclass
from typing import Annotated, Callable

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from copilot.api.errors import ApiError
from copilot.api.identity import DemoUsers, Principal
from copilot.api.ratelimit import SlidingWindowLimiter
from copilot.api.services import Services


@dataclass
class Limiters:
    chat: SlidingWindowLimiter
    upload: SlidingWindowLimiter
    auth_failures: SlidingWindowLimiter


def get_services(request: Request) -> Services:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise ApiError(503, "starting", "The server is still starting. Please retry in a moment.", headers={"Retry-After": "5"})
    return services


def get_users(request: Request) -> DemoUsers:
    return request.app.state.users


def get_limiters(request: Request) -> Limiters:
    return request.app.state.limiters


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _unauthorized(message: str = "Missing or invalid credentials.") -> ApiError:
    return ApiError(401, "unauthorized", message, headers={"WWW-Authenticate": "Bearer"})


# auto_error=False: a missing or malformed header must produce OUR 401 body. Declaring the scheme is what makes
# the "Authorize" button appear in /docs, so the endpoints can be tried from the browser.
_bearer = HTTPBearer(auto_error=False, description="Demo token from scripts\\api_token.py (starts with itc_)")


def authenticate(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
                 users: Annotated[DemoUsers, Depends(get_users)],
                 limiters: Annotated[Limiters, Depends(get_limiters)]) -> Principal:
    key = _client_key(request)
    if limiters.auth_failures.limit and limiters.auth_failures.count(key) >= limiters.auth_failures.limit:
        raise ApiError(429, "rate_limited", "Too many failed sign-in attempts. Please wait a minute.",
                       headers={"Retry-After": "60"})
    token = credentials.credentials.strip() if credentials is not None else ""
    principal = users.authenticate(token) if token else None
    if principal is None:
        limiters.auth_failures.hit(key)
        raise _unauthorized()
    request.state.principal = principal                    # read by the access log and by nothing that decides access
    return principal


def require_roles(*roles: str) -> Callable[..., Principal]:
    def dependency(principal: Annotated[Principal, Depends(authenticate)]) -> Principal:
        if principal.role not in roles:
            raise ApiError(403, "forbidden", "Your role is not allowed to do this.")
        return principal

    return dependency


ServicesDep = Annotated[Services, Depends(get_services)]
LimitersDep = Annotated[Limiters, Depends(get_limiters)]
CurrentUser = Annotated[Principal, Depends(authenticate)]
AdminUser = Annotated[Principal, Depends(require_roles("admin"))]


def check_rate(limiter: SlidingWindowLimiter, user: Principal, what: str) -> None:
    retry = limiter.hit(user.user_id)
    if retry is not None:
        raise ApiError(429, "rate_limited", f"Too many {what} requests. Please wait a moment.",
                       headers={"Retry-After": str(retry)})
