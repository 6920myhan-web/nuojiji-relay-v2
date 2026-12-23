# Ordinary-chat MCP tools

The ordinary chat pipeline can optionally prefetch MCP tools before the main answer is generated.

## Register configuration

Send an authenticated request to `POST /mcp/config`:

```json
{
  "servers": [
    {
      "id": "xhs",
      "name": "XiaoHongShu",
      "url": "https://your-public-mcp-host.example/mcp",
      "auth": { "type": "bearer", "value": "YOUR_MCP_BEARER_TOKEN" },
      "enabledTools": ["xhs_search_note"],
      "cachedTools": [
        {
          "name": "xhs_search_note",
          "description": "Search notes",
          "inputSchema": { "type": "object", "properties": {} }
        }
      ]
    }
  ]
}
```

The real `cachedTools` entries must include the complete `inputSchema` returned by the MCP server's `tools/list`; the abbreviated schema above is illustrative only. `enabledTools` is mandatory and must be a subset of `cachedTools`. XHS tools outside the read-only allowlist are rejected.

The configuration is stored in the Relay's KV under one global key and applies to ordinary chat generations handled by this Relay. It is not returned by the API, so credentials are not echoed back. Use `DELETE /mcp/config` to remove it.

## Behavior and limitations

- A small routing call decides whether the latest conversation needs a tool. Normal emotional chat should not trigger a tool call.
- Tool results are inserted as factual source material for the main model response.
- Tool routing failures are non-fatal; normal chat generation continues.
- Only explicitly enabled tools are exposed to the model.
- This bridge supports OpenAI-compatible chat-completions, Anthropic Messages, and Gemini-native `generateContent` function calling. Gemini function declarations are converted from MCP JSON Schema, and returned function-call parts (including thought signatures) are preserved for follow-up turns.
- When MCP servers are configured, the router makes an additional model request for each ordinary chat generation. Configure a dedicated MCP/router model in AI settings if desired.
