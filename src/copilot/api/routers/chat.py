from fastapi import APIRouter, Request

from copilot.api.deps import CurrentUser, LimitersDep, ServicesDep, check_rate
from copilot.api.schemas import ChatRequest, ChatResponse, ErrorResponse, MemoryOut, UsageOut

router = APIRouter(tags=["chat"])


@router.post(
    "/chat", response_model=ChatResponse,
    responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 429: {"model": ErrorResponse},
               502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
    summary="Ask the copilot (identity comes from the bearer token, never from the body)")
def chat(body: ChatRequest, request: Request, user: CurrentUser, services: ServicesDep, limiters: LimitersDep) -> ChatResponse:
    """Runs the agent graph with this caller's role and department (document access) and user id (memory and threads).

    Model failures are never turned into answers: a quota or availability problem is a 429/503/504 with a fixed message,
    and the audit row (same `request_id`) records the failure."""
    check_rate(limiters.chat, user, "chat")
    with services.guard():
        result = services.agent.ask(body.question, user_id=user.user_id, role=user.role, department=user.department,
                                    thread_id=body.thread_id, request_id=request.state.request_id)
    return ChatResponse(
        request_id=result.request_id, thread_id=body.thread_id, outcome=result.outcome, answer=result.answer,
        abstain_reason=result.abstain_reason, citations=result.citations, usage=UsageOut(**result.usage),
        memory=MemoryOut(used=result.memory_used, written=result.memory_written, action=result.memory_action),
        models=result.models)
