import re

from fastapi import APIRouter, status

from copilot.api.deps import CurrentUser, ServicesDep
from copilot.api.errors import ApiError
from copilot.api.schemas import ErrorResponse, FeedbackRequest, FeedbackResponse
from copilot.db import transaction, utc_now
from copilot.secrets import redact_secrets

router = APIRouter(tags=["feedback"])
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED,
             responses={404: {"model": ErrorResponse}},
             summary="Rate one of your own answers (+1 / -1) with an optional comment")
def post_feedback(body: FeedbackRequest, user: CurrentUser, services: ServicesDep) -> FeedbackResponse:
    """Only for a request the caller made: anything else answers 404 (not 403), so request ids cannot be probed.
    The comment is passed through the secret redactor before it is stored. Sending feedback again for the same answer
    updates it."""
    comment = None
    if body.comment is not None:
        cleaned = _CONTROL.sub("", body.comment).strip()
        comment = redact_secrets(cleaned)[0][:1000] or None
    now = utc_now()
    with services.guard():
        owned = services.conn.execute("SELECT 1 FROM audit_log WHERE request_id = ? AND user_id = ?",
                                      (body.request_id, user.user_id)).fetchone()
        if owned is None:
            raise ApiError(404, "not_found", "No such request.")
        with transaction(services.conn):
            existing = services.conn.execute("SELECT id FROM feedback WHERE user_id = ? AND request_id = ?",
                                             (user.user_id, body.request_id)).fetchone()
            if existing:
                services.conn.execute("UPDATE feedback SET rating = ?, comment = ?, updated_at = ? WHERE id = ?",
                                      (body.rating, comment, now, existing["id"]))
                row_id = existing["id"]
            else:
                row_id = services.conn.execute(
                    "INSERT INTO feedback (request_id, user_id, rating, comment, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?)", (body.request_id, user.user_id, body.rating, comment, now, now)).lastrowid
    return FeedbackResponse(id=int(row_id), request_id=body.request_id, rating=body.rating, comment=comment,
                            updated=existing is not None)
