"""Check the local Thelio trial's model metadata and one short greedy completion."""
import hashlib
import http.client
import json
import os
import sys
from pathlib import Path


def fingerprint(directory):
    # Match src/pack.rs. This checks identity, not the contents of the 48 weight shards.
    digest = hashlib.sha256(b"white-whale model pack fingerprint v1")
    for name in ("config.json", "model.safetensors.index.json"):
        data = (directory / name).read_bytes()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def check(request, expected):
    request("/health")
    models = request("/v1/models")["data"]
    if not any(m.get("metadata", {}).get("model_pack", {}).get("pack") == "1214"
               and m["metadata"]["model_pack"].get("fingerprint") == expected for m in models):
        raise ValueError("The server did not report the local 1214 pack fingerprint")
    response = request("/v1/chat/completions", {
        "model": "deepseek-flash", "max_tokens": 32, "temperature": 0,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "What is 17 + 25? Reply with only the number."}],
    })
    text = response["choices"][0]["message"]["content"]
    if not isinstance(text, str) or text.strip() != "42":
        raise ValueError(f"Expected 42 from the short completion, received {text!r}")
    print(f"Ready. Pack 1214, fingerprint {expected}, greedy answer 42.")


def main():
    token = os.environ.get("WW_API_KEY")
    if not token:
        sys.exit("Export WW_API_KEY before running this check")
    directory = Path(os.environ.get("WW_MODEL_DIR") or "/mnt/models/dsv41-flash-1214-exl3")
    port = int(os.environ.get("WW_PORT") or "8001")

    def request(path, payload=None):
        # Loopback only. Do not use proxy settings or follow redirects with a bearer token.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            body = None if payload is None else json.dumps(payload)
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError(f"{path} returned HTTP {response.status}")
            data = response.read()
            return None if path == "/health" else json.loads(data)
        finally:
            conn.close()

    check(request, fingerprint(directory))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as error:
        sys.exit(f"Trial check failed. {error}")
