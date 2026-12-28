# dual-mac-router

Workload-aware local OpenAI-compatible router for Dual 512 GB Mac Studio clusters combining a fast native-NAX long-context prefill node (`oMLX`) with a RAM-efficient Vision + Native MTP node (`llama-server`).

## Check the routing boundary with no model

From the repository root, run these two commands with Python 3.13. Leave `--route-only` in place so neither command sends a request to a server.

```bash
python3.13 adaptive_dual_mac_router.py --prompt "Write a SQL schema for orders." --route-only --long-ctx-threshold 8
python3.13 adaptive_dual_mac_router.py --prompt "Write a SQL schema for orders." --route-only --long-ctx-threshold 7
```

Both runs should report `est_tokens: 7`. Check `target` in the JSON output.

| Threshold | Expected target |
| ---: | --- |
| 8 | `mac1` |
| 7 | `mac2` |

This 30-character prompt gives an estimate of 7 by integer division by 4. The router selects `mac2` at equality. Explicit thresholds override the environment setting. This tests the decision only. It does not measure model speed, actual token count or memory use.

![dual-mac-router Obsidian & Sapphire Overview](./docs/preview.png)

> **Want this on your own data?** Free hardware check: https://www.stevenkramp.de/check/?src=gh

- **Full bare-metal scaling study:** [243.8K Long-Context Scaling & 3.0× Split-Router](https://www.stevenkramp.de/lab/nax-244k-long-context-scaling/)
- **YouTube walkthrough (Dual-Mac chapter at 3:31):** [Apple M5 Ultra 512GB Local LLM Test: 422B Model, 0 Swap, 35 tok/s](https://youtu.be/58EFBd-KIh4?t=211)

## Benchmark Walkthrough (YouTube)

[![Watch on YouTube: Dual-Mac 3.0x Smart Routing & 422B M5 Ultra Walkthrough](https://i.ytimg.com/vi/58EFBd-KIh4/maxresdefault.jpg)](https://youtu.be/58EFBd-KIh4?t=211)

*Starts directly at the Dual-Mac smart routing chapter (`3:31`, `81.96 s -> 27.28 s`, `3.0×` faster across 16 mixed jobs) on [@SelfHostedSI](https://www.youtube.com/@SelfHostedSI), or watch the [full 4:51 M5 Ultra 422B walkthrough](https://youtu.be/58EFBd-KIh4).*

## Measured Bare-Metal Impact (Dec 18, 2026)

On a live 16-job heterogeneous queue (`6× 14K` long-context + `6×` short JSON + `4×` Pixtral Vision OCR):
- **Naive Round-Robin:** `81.96 s` total wall (`p95 = 60.75 s`)
- **Adaptive Split Routing:** **`27.28 s` total wall (`3.0× faster`, `66.7%` time saved, `p95 = 15.61 s` — `3.89×` better)**

## Quick Start

```bash
# Dry-run a routing decision without hitting live servers
python3 adaptive_dual_mac_router.py --prompt "Write a SQL schema for orders." --route-only

# Configure custom local endpoints via environment variables
DUAL_MAC_NODE1_URL=http://127.0.0.1:8080/v1/chat/completions \
DUAL_MAC_NODE2_URL=http://127.0.0.1:8081/v1/chat/completions \
python3 adaptive_dual_mac_router.py --prompt "Summarize this contract..." --mode auto
```

If a node drops the connection or sends an unusable response, the command prints `error:` to stderr and exits with code 2.

## Run Tests

```bash
python3 -B -W error -m unittest discover -s tests -v
```

- **Dependencies:** None (Python 3.13 stdlib only)
- **License:** MIT
