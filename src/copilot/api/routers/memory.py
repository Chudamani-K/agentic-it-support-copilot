from fastapi import APIRouter, Request

from copilot.api.deps import CurrentUser, ServicesDep
from copilot.api.errors import ApiError
from copilot.api.schemas import (ErrorResponse, ForgetRequest, ForgetResponse, MemoryDeleteResponse, MemoryFactOut,
                                 MemoryList)
from copilot.memory import commands

router = APIRouter(tags=["memory"])

# Every call below passes the AUTHENTICATED user's id to the store, which scopes every statement by it: a caller can only
# ever list, match or delete their own facts. (Row ids are global counters: an id that is not yours answers 404, but the
# numbers you see have gaps where other users' facts are. Documented limit of the demo.)


@router.get("/memory", response_model=MemoryList, summary="The facts saved about the caller")
def list_memory(user: CurrentUser, services: ServicesDep) -> MemoryList:
    with services.guard():
        facts = commands.numbered(services.memory.store, user.user_id)
    return MemoryList(count=len(facts), facts=[
        MemoryFactOut(id=m.memory_id, position=i, category=m.category, text=m.text, created_at=m.created_at,
                      updated_at=m.updated_at) for i, m in enumerate(facts, start=1)])


@router.delete("/memory/{memory_id}", response_model=MemoryDeleteResponse, responses={404: {"model": ErrorResponse}},
               summary="Delete one of the caller's facts")
def delete_memory(memory_id: int, request: Request, user: CurrentUser, services: ServicesDep) -> MemoryDeleteResponse:
    """The text is erased, not just hidden (also from the history rows and from older versions it replaced)."""
    with services.guard():
        fact = services.memory.store.get(user.user_id, memory_id)
        if fact is None or fact.status != "active":
            raise ApiError(404, "not_found", "No such saved fact.")
        deleted = services.memory.store.forget(user.user_id, [memory_id], request_id=request.state.request_id)
    return MemoryDeleteResponse(deleted=deleted)


@router.post("/memory/forget", response_model=ForgetResponse, summary="Forget by phrase, or everything")
def forget_memory(body: ForgetRequest, request: Request, user: CurrentUser, services: ServicesDep) -> ForgetResponse:
    """Same deterministic matching as typing 'forget ...' in the chat, without a model call. Send exactly one of
    `phrase` or `all: true`."""
    if body.all == (body.phrase is not None):
        raise ApiError(422, "validation_error", "Send exactly one of 'phrase' or 'all': true.")
    cmd = commands.Command("forget_all") if body.all else commands.Command("forget", body.phrase.strip())
    with services.guard():
        result = commands.execute(services.memory.store, user.user_id, cmd, request.state.request_id)
    return ForgetResponse(deleted=result.changed, message=result.answer)
