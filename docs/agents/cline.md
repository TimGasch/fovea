# Cline + Saccade

1. `pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"`
2. In VS Code open Cline → **MCP Servers** → **Configure MCP Servers**. This opens `cline_mcp_settings.json`.
3. Add:

```json
{
  "mcpServers": {
    "saccade": {
      "command": "saccade",
      "args": ["mcp"],
      "disabled": false
    }
  }
}
```

4. Choose your local model (Ollama / LM Studio provider) and paste the
   [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) into Cline's custom instructions.
