"""Gemini embedding client with bounded retries and response validation."""

import math
import os
import time

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768

# Total attempts include the first request.
MAX_EMBEDDING_ATTEMPTS = 3
INITIAL_RETRY_DELAY = 1.0
MAX_RETRY_DELAY = 4.0

# We implement retries below, so SDK retries are explicitly disabled.
# This prevents two retry systems from multiplying the number of requests.
gemini_client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=30000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)


def _is_retryable_api_error(error):
    """Return True only for temporary HTTP/API failures."""
    code = error.code
    return code in (408, 429) or (isinstance(code, int) and 500 <= code <= 599)


def _retry_delay(attempt):
    """Exponential delay, capped to keep waiting time bounded."""
    return min(
        INITIAL_RETRY_DELAY * (2 ** (attempt - 1)),
        MAX_RETRY_DELAY,
    )


def _request_embedding(text):
    """Call Gemini with bounded retries for temporary failures."""
    for attempt in range(1, MAX_EMBEDDING_ATTEMPTS + 1):
        try:
            return gemini_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
                config=types.EmbedContentConfig(
                    output_dimensionality=EMBEDDING_DIMENSIONS
                ),
            )

        except errors.APIError as error:
            if _is_retryable_api_error(error) and attempt < MAX_EMBEDDING_ATTEMPTS:
                time.sleep(_retry_delay(attempt))
                continue

            if error.code == 401:
                message = "Gemini authentication failed (401). Check your API key."
            elif error.code == 403:
                message = "Gemini permission denied (403). Check API access and project permissions."
            elif error.code == 429:
                message = "Gemini rate limit reached (429). Retry attempts were exhausted."
            elif error.code == 408:
                message = "Gemini request timed out (408). Retry attempts were exhausted."
            elif isinstance(error.code, int) and 500 <= error.code <= 599:
                message = f"Gemini server error ({error.code}). Retry attempts were exhausted."
            else:
                message = f"Gemini API error: {error.code} - {error.message}"

            raise RuntimeError(message) from error

        except httpx.TimeoutException as error:
            if attempt < MAX_EMBEDDING_ATTEMPTS:
                time.sleep(_retry_delay(attempt))
                continue
            raise RuntimeError(
                "Gemini request timed out. Retry attempts were exhausted."
            ) from error

        except httpx.RequestError as error:
            if attempt < MAX_EMBEDDING_ATTEMPTS:
                time.sleep(_retry_delay(attempt))
                continue
            raise RuntimeError(
                f"Gemini connection error. Retry attempts were exhausted: {error}"
            ) from error

    # Defensive guard: the loop should always return or raise.
    raise RuntimeError("Gemini embedding request failed unexpectedly.")


def generate_embedding(text):
    """Generate one validated 768-dimensional Gemini embedding."""
    response = _request_embedding(text)

    embeddings = getattr(response, "embeddings", None)
    if not embeddings:
        raise ValueError("Gemini returned an empty embedding response.")

    try:
        first_embedding = embeddings[0]
    except (TypeError, IndexError, KeyError) as error:
        raise ValueError("Gemini returned a malformed embedding response.") from error

    raw_values = getattr(first_embedding, "values", None)

    if raw_values is None:
        raise ValueError("Gemini returned an empty embedding vector.")

    try:
        raw_values = list(raw_values)
    except TypeError as error:
        raise ValueError("Gemini returned a malformed embedding vector.") from error

    if not raw_values:
        raise ValueError("Gemini returned an empty embedding vector.")

    if len(raw_values) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} values, "
            f"but received {len(raw_values)}."
        )

    try:
        embedding = [float(value) for value in raw_values]
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Embedding contains a non-numeric value."
        ) from error

    if not all(math.isfinite(value) for value in embedding):
        raise ValueError("Embedding contains invalid numerical values.")

    return embedding
