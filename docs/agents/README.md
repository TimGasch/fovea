# 🤖 Plugging Saccade into your agent

Saccade runs as an MCP server over stdio:

```bash
pip install "saccade[mcp] @ git+https://github.com/TimGasch/fovea"
saccade mcp                 # default model: saccade-1-6m
saccade mcp --no-click      # only find_element / find_in_image, never clicks
saccade --model saccade-1-29m mcp
```

Tools it exposes:

| Tool | What it does |
|---|---|
| `find_element(instruction)` | screenshot of the primary monitor → click point `{x, y, confidence}` in screen pixels |
| `click_element(instruction, double=false)` | find + click (not available with `--no-click`) |
| `find_in_image(image_path, instruction)` | click point in a screenshot file |

Setup per agent (all of them work with local models via Ollama / LM Studio / llama.cpp):

| Agent | Guide |
|---|---|
| Cline | [cline.md](cline.md) |
| Roo Code | [roo-code.md](roo-code.md) |
| Continue | [continue.md](continue.md) |
| Goose | [goose.md](goose.md) |
| OpenCode | [opencode.md](opencode.md) |

Any other MCP client: command `saccade`, arguments `["mcp"]`, transport stdio.

> Config formats change between agent versions. If a snippet does not work, check the agent's own MCP
> documentation. The command (`saccade mcp`) stays the same.

Then add the [prompt snippet](../prompting.md#copy-this-into-your-models-system-prompt) to your model's
system prompt or custom instructions.
