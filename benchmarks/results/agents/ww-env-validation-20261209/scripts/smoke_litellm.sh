#!/bin/bash
# Smoke chat through LiteLLM :4000 (anthropic route). Never prints the key.
K=$(grep '^LITELLM_MASTER_KEY=' $HOME/llm/lite-llm/.env | head -1 | cut -d= -f2- | tr -d '"')
M=${1:-DeepSeek V4.1 Flash (Rust TP2)}
curl -s -m 180 http://localhost:4000/v1/messages -H "x-api-key: $K" -H 'anthropic-version: 2023-06-01' -H 'content-type: application/json' \
  -d "{\"model\":\"$M\",\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: WHALE OK\"}]}" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print("model:",r.get("model"),"| text:",[c.get("text") for c in r.get("content",[]) if c.get("type")=="text"], "| err:", r.get("error"))'
