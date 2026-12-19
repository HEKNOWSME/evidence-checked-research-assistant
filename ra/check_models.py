"""Check your Gemini key:

    python -m ra.check_models          # list the models your key can see
    python -m ra.check_models --test   # make one real call (listing models works even when the free tier is refused)
"""
import os
import sys

import requests

from . import config  # noqa: F401  (loads .env)

API = "https://generativelanguage.googleapis.com/v1beta/models"


def main() -> None:
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("GOOGLE_API_KEY is not set in .env")
    headers = {"x-goog-api-key": key}
    if "--test" in sys.argv:
        model = config.SETTINGS.gemini_model
        r = requests.post(f"{API}/{model}:generateContent", headers=headers, timeout=60,
                          json={"contents": [{"parts": [{"text": "Reply with the single word: ok"}]}]})
        if r.ok:
            print(f"Gemini works ({model}). You can use it as the judge: python -m eval.run_eval --judge-profile dev")
        else:
            msg = r.json().get("error", {}).get("message", r.text)[:300]
            raise SystemExit(f"Gemini call failed ({r.status_code}): {msg}")
        return
    r = requests.get(API, headers=headers, params={"pageSize": 200}, timeout=30)
    r.raise_for_status()
    for m in r.json().get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            print(m["name"].removeprefix("models/"))


if __name__ == "__main__":
    main()
