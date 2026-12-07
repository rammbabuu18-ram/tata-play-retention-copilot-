
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05

def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the mock or live LLM.
    Retry HTTP 429 errors up to three times.
    Return only the assistant response text.
    """

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    headers = {
        "Content-Type": "application/json"
    }

    if mode == "live":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing.")

        headers["Authorization"] = f"Bearer {api_key}"
        url = os.getenv(
            "LLM_API_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        post_request = requests.post

    else:
        headers["Authorization"] = "Bearer mock-token"
        url = mock_llm.URL
        post_request = mock_llm.post

    for attempt in range(4):
        response = post_request(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            data = response.json()
            choice = data["choices"][0]

            if choice.get("finish_reason") == "length":
                print("Note: Response reached the maximum token limit.")

            return choice["message"]["content"]

        if response.status_code == 429 and attempt < 3:
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue

        raise RuntimeError(
            f"LLM request failed: HTTP {response.status_code} - {response.text}"
        )

    raise RuntimeError("LLM request failed after retries.")
