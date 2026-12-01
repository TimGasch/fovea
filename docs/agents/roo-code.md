# Roo Code + Saccade

1. `pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"`
2. Global: Roo Code → **MCP Servers** → **Edit Global MCP** (`mcp_settings.json`).
   Per project: create `.roo/mcp.json`.
3. Add:

```json
{
  "mcpServers": {
    "saccade": {
      "command": "saccade",
      "args": ["mcp"]
    }
  }
}
```

4. Pick your local model (Ollama / LM Studio) and add the
   [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) to the mode's custom instructions.
