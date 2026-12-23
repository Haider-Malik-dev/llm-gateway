"""Error responses in the Messages API's own shape, so SDK clients raise the usual exceptions."""

from typing import Any

from fastapi.responses import JSONResponse

# Status -> Messages API error type, used for errors the gateway produces itself.
ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    405: "invalid_request_error",
    413: "request_too_large",
    429: "rate_limit_error",
    502: "api_error",
    504: "timeout_error",
}


def error_body(error_type: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message, **extra}}


def error_response(
    status: int,
    message: str,
    *,
    error_type: str | None = None,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    error_type = error_type or ERROR_TYPES.get(status, "api_error")
    return JSONResponse(
        error_body(error_type, message, **extra), status_code=status, headers=headers
    )
