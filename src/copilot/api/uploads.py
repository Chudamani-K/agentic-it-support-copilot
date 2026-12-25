"""Read a multipart upload entirely in memory, with the size limit enforced while the bytes arrive.

Why this exists: Starlette/FastAPI's own form parsing (`UploadFile`, `request.form()`) keeps a file in a
`SpooledTemporaryFile` that rolls over to a REAL temp file on disk after 1 MiB. An uploaded document is unredacted until the
ingestion pipeline has removed secrets from it, so no part of the original may touch the disk. Here the request body is consumed from `request.stream()` and fed to python-multipart's low-level
parser, whose callbacks append to bytearrays. No framework temp file is ever created, and an oversized body is rejected as
soon as the limit is crossed, before the rest of it is read.

Limits of this design: the whole file (default max 20 MB) is held in this process's memory, once while parsing and once more
when it is turned into `bytes` (about 2x the file size at peak). Python gives no guarantee that freed memory is wiped, and the
OS may swap it out. Treat the host as sensitive, same as the data folder.
"""
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from copilot.api.errors import ApiError

MAX_FIELDS = 8                 # form fields besides the file
MAX_FIELD_BYTES = 2048
HEADER_ALLOWANCE = 64 * 1024   # multipart framing and the small text fields, on top of the file limit


@dataclass
class ParsedUpload:
    filename: str
    data: bytes
    fields: dict[str, str] = field(default_factory=dict)


def _ext(filename: str) -> str:
    return PureWindowsPath(PurePosixPath(filename).name).suffix.lower().lstrip(".")


async def read_multipart_upload(request: Request, *, max_file_bytes: int, allowed_extensions: tuple[str, ...],
                                file_field: str = "file") -> ParsedUpload:
    mime, options = parse_options_header(request.headers.get("content-type", ""))
    if mime != b"multipart/form-data" or not options.get(b"boundary"):
        raise ApiError(415, "unsupported_media_type", "Send the document as multipart/form-data with a 'file' part.")
    limit = max_file_bytes + HEADER_ALLOWANCE
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise ApiError(413, "too_large", f"The upload exceeds the {max_file_bytes // (1024 * 1024)} MB limit.")

    allowed = {e.lower().lstrip(".") for e in allowed_extensions}
    state = {"headers": {}, "field": b"", "value": b"", "kind": None, "name": None}
    file_buf: bytearray | None = None
    filename: str | None = None
    fields_raw: dict[str, bytearray] = {}
    total = 0

    def too_large() -> ApiError:
        return ApiError(413, "too_large", f"The upload exceeds the {max_file_bytes // (1024 * 1024)} MB limit.")

    def on_part_begin() -> None:
        state.update(headers={}, field=b"", value=b"", kind=None, name=None)

    def on_header_field(data: bytes, start: int, end: int) -> None:
        state["field"] += data[start:end]

    def on_header_value(data: bytes, start: int, end: int) -> None:
        state["value"] += data[start:end]

    def on_header_end() -> None:
        state["headers"][state["field"].lower()] = state["value"]
        state["field"], state["value"] = b"", b""

    def on_headers_finished() -> None:
        nonlocal file_buf, filename
        disposition = state["headers"].get(b"content-disposition", b"")
        _, params = parse_options_header(disposition)
        name = params.get(b"name", b"").decode("utf-8", "replace")
        raw_filename = params.get(b"filename")
        state["name"] = name
        if raw_filename is None:                                          # an ordinary form field
            if len(fields_raw) >= MAX_FIELDS and name not in fields_raw:
                raise ApiError(422, "validation_error", "Too many form fields.")
            fields_raw.setdefault(name, bytearray())
            state["kind"] = "field"
            return
        if name != file_field:
            raise ApiError(422, "validation_error", f"The file must be sent in the '{file_field}' part.")
        if file_buf is not None:
            raise ApiError(400, "multiple_files", "Send exactly one file per request.")
        name_decoded = raw_filename.decode("utf-8", "replace")
        if _ext(name_decoded) not in allowed:                             # rejected before any of its bytes are kept
            raise ApiError(415, "unsupported_type",
                           f"Unsupported file type. Allowed: {', '.join(sorted(e.upper() for e in allowed))}.")
        filename, file_buf = name_decoded, bytearray()
        state["kind"] = "file"

    def on_part_data(data: bytes, start: int, end: int) -> None:
        nonlocal total
        chunk = data[start:end]
        if state["kind"] == "file":
            if len(file_buf) + len(chunk) > max_file_bytes:
                raise too_large()
            file_buf.extend(chunk)
        elif state["kind"] == "field":
            buf = fields_raw[state["name"]]
            if len(buf) + len(chunk) > MAX_FIELD_BYTES:
                raise ApiError(422, "validation_error", "A form field is too long.")
            buf.extend(chunk)

    finished = {"end": False}

    def on_end() -> None:
        finished["end"] = True

    parser = MultipartParser(options[b"boundary"], {
        "on_part_begin": on_part_begin, "on_header_field": on_header_field, "on_header_value": on_header_value,
        "on_header_end": on_header_end, "on_headers_finished": on_headers_finished, "on_part_data": on_part_data,
        "on_end": on_end})
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise too_large()
            parser.write(chunk)
        parser.finalize()
    except ApiError:
        raise
    except Exception:                                                     # malformed multipart framing
        raise ApiError(400, "bad_multipart", "The upload could not be read as multipart/form-data.") from None
    if not finished["end"]:                                               # the closing boundary never arrived: truncated
        raise ApiError(400, "bad_multipart", "The upload was incomplete (no closing multipart boundary).")
    if file_buf is None or filename is None:
        raise ApiError(422, "missing_file", "No file was sent in the 'file' part.")
    try:
        fields = {k: bytes(v).decode("utf-8") for k, v in fields_raw.items()}
    except UnicodeDecodeError:
        raise ApiError(422, "validation_error", "Form fields must be UTF-8 text.") from None
    return ParsedUpload(filename=filename, data=bytes(file_buf), fields=fields)
