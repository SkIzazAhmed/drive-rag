"""One chat() for Ollama, Groq and Gemini."""

import re

import httpx

from core import config as C
from embedding.embedder import ModelError


def chat(system: str, user: str) -> str:
    if C.LLM_KEY_NAME and not C.LLM_API_KEY:
        raise ModelError(f"{C.LLM_KEY_NAME} is not set. Add it to the .env file.")
    headers = {"Authorization": f"Bearer {C.LLM_API_KEY}"} if C.LLM_API_KEY else {}
    try:
        r = httpx.post(
            f"{C.LLM_BASE_URL}/chat/completions", headers=headers, timeout=httpx.Timeout(180, connect=5),
            json={"model": C.CHAT_MODEL, "temperature": 0, "max_tokens": 1500,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    except httpx.ConnectError as e:
        hint = "Is Ollama running?" if C.LLM_PROVIDER == "ollama" else "Check your internet connection."
        raise ModelError(f"Could not reach the language model. {hint}") from e
    except httpx.TimeoutException as e:
        raise ModelError("The language model took too long to answer. Please try again.") from e
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        why = {401: "the API key was rejected", 404: f"the model '{C.CHAT_MODEL}' was not found",
               429: "the free-tier rate limit was reached, wait a little"}.get(code, f"error {code}")
        raise ModelError(f"The language model refused the request: {why}.") from e
    except (KeyError, IndexError, TypeError, ValueError, httpx.HTTPError) as e:
        raise ModelError("The language model sent back an unreadable reply.") from e
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
    if not text:
        raise ModelError("The language model returned an empty answer. Please try again.")
    return text
