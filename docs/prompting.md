# 🎯 How to talk to Saccade

Saccade is a small specialist (6M to 43M parameters). It does not *reason* about the screen. It **matches** your
instruction against what it sees: the visible text, the icon names it recognises, and (on Windows) the names the
UI already exposes. Phrase instructions so that there is something to match.

## The one rule

> **Name the visible text of the element, or describe the icon. Do not describe what the element does.**

| ✅ Works well | Why | ❌ Works badly | Why |
|---|---|---|---|
| `Anmelden` | exact visible text | `log me in` | no text to match |
| `the 'Save' button` | text + type | `save my work` | describes the effect |
| `the 'Diskussion' tab` | text + type | `the tab where people talk` | paraphrase |
| `the search field in the top bar` | type + area | `find something` | intent only |
| `the gear icon` | icon by look | `open preferences` | function, not look |

## How good each style is

FoveaBench-Real v2, dev split, screenshot pixels only:

| Instruction style | saccade-2-nano | saccade-2 | Saccade-1.1-6M |
|---|---:|---:|---:|
| literal | 99 % | 99 % | 98 % |
| guided | 78 % | 81 % | 81 % |
| icon | 70 % | 71 % | 28 % |
| functional | 55 % | 61 % | 31 % |
| positional | 54 % | 54 % | 35 % |

Saccade-2 handles icons much better, but naming the visible text is still the safest choice. Use English for the
words around it. Saccade-2 does not use the structure assist and returns no confidence.

### Saccade-1-29M with structure assist (FoveaBench-Real v1)

| Instruction style | Example | Hit rate |
|---|---|---|
| **literal** | `Versionsgeschichte` | **91 %** |
| **guided** | `the 'Code' tab` | 67 % |
| functional | `reload the page` | 28 % |
| positional | `the third tab from the left` | 20 % |
| icon | `the hamburger menu icon` | 15 % |

For Saccade-1, icons described only by their look are the weakest case. If an icon has a tooltip or an accessible name, use
the **structure assist** (on by default in `saccade screen` and the MCP server on Windows), so that name can be
matched.

## Copy this into your model's system prompt

```text
You can click on the screen with the tool `click_element` (or find coordinates with `find_element`).
Describe the target by its VISIBLE TEXT, quoted exactly as shown (e.g. "Anmelden", "the 'Save' button"),
optionally with its type or area ("the 'Code' tab", "the search field in the top bar").
Only if there is no text, describe the icon's look ("the gear icon", "the X at the top right").
Never describe what the element does. After each click, look at the screen again to check the result.
```

## Tips

- **One element per instruction.** If a text appears twice, add the area: `the 'Edit' link in the sidebar`.
- **Quote exactly**, including the UI language: `"Einstellungen"`, not `"Settings"`, on a German UI.
- **Check, then continue.** Saccade-1 returns a `confidence`. It is a rough guide, not a guarantee: take a new
  screenshot after clicking.
- **Big screens are fine.** OCR runs at full resolution, 1440p and 4K screenshots work.
