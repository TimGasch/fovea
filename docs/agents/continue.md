# Continue + Saccade

1. `pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"`
2. Add to your Continue `config.yaml` (MCP tools are used in **Agent** mode):

```yaml
mcpServers:
  - name: saccade
    command: saccade
    args:
      - mcp
```

3. Use a local model (Ollama / LM Studio / llama.cpp) and add the
   [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) as a rule.
