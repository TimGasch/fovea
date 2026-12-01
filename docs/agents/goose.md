# Goose + Saccade

1. `pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"`
2. `goose configure` → **Add Extension** → **Command-line Extension**. Name it `saccade`, command `saccade mcp`.
   Or add it to `~/.config/goose/config.yaml`:

```yaml
extensions:
  saccade:
    type: stdio
    cmd: saccade
    args: [mcp]
    enabled: true
```

3. Use Ollama as provider and add the
   [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) to your instructions.
