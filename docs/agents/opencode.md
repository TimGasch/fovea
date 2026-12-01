# OpenCode + Saccade

1. `pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"`
2. Add to `opencode.json` (project) or the global OpenCode config:

```json
{
  "mcp": {
    "saccade": {
      "type": "local",
      "command": ["saccade", "mcp"],
      "enabled": true
    }
  }
}
```

3. Configure a local provider (Ollama / LM Studio) and put the
   [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) into `AGENTS.md`.
