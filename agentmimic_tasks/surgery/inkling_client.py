"""Send one prompt to an OpenAI-compatible endpoint with an explicit seed and sampling budget."""

import argparse
import json
import urllib.request


def ask(
    base_url: str,
    model: str,
    prompt: str,
    args: argparse.Namespace,
    request_seed: int,
    *,
    include_reasoning: bool = False,
) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": request_seed,
        "chat_template_kwargs": {"reasoning_effort": args.effort},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
    )
    with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
        data = json.load(response)
    choice = data["choices"][0]
    result = {
        "content": choice["message"].get("content") or "",
        "finish_reason": choice["finish_reason"],
        "completion_tokens": data["usage"]["completion_tokens"],
    }
    if include_reasoning:
        result["reasoning"] = choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or ""
    return result
