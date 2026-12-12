"""Readable error messages for Gemini API failures."""


def format_gemini_error(operation: str, error: Exception) -> str:
    """Turn Gemini SDK exceptions into clear messages for quota/rate or API errors."""
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    status = str(getattr(error, "status", "") or "").upper()
    if str(code) == "429" or any(k in status for k in ("RATE_LIMIT", "RESOURCE_EXHAUSTED", "QUOTA")):
        return f"Gemini {operation} hit a rate or quota limit. Check your API quota and try again. ({error})"
    if code is not None or status:
        return f"Gemini {operation} request failed (code={code}, status={status or 'unknown'}): {error}"
    return f"Gemini {operation} failed: {error}"
