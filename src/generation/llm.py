"""Generate grounded answers from a prompt using Google Gemini."""

import os

from google import genai

from src.gemini_errors import format_gemini_error

DEFAULT_GENERATION_MODEL = "gemini-3.8-flash"


def generate_answer(prompt: str, model: str | None = None) -> str:
    """Send the grounded prompt to Gemini and return the generated answer text.

    Input: prompt built by build_prompt() containing retrieved excerpts and the question.
    Output: cleaned response text from Gemini.
    """
    model_name = model or os.getenv("GEMINI_GENERATION_MODEL", DEFAULT_GENERATION_MODEL)
    client = genai.Client()  # Reads GEMINI_API_KEY from environment variables.

    try:
        response = client.models.generate_content(model=model_name, contents=prompt)
    except Exception as exc:
        raise RuntimeError(format_gemini_error("generation", exc)) from exc

    if not response.text:
        raise RuntimeError("Gemini returned an empty answer")
    return response.text.strip()
