# dual-mac-router

Workload-aware local OpenAI-compatible router for Dual 512 GB Mac Studio clusters combining a fast native-NAX long-context prefill node (`oMLX`) with a RAM-efficient Vision + Native MTP node (`llama-server`).

- **Full bare-metal scaling study:** [243.8K Long-Context Scaling & 3.0× Split-Router](https://www.stevenkramp.de/lab/nax-244k-long-context-scaling/)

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

## Run Tests

```bash
python3 -B -W error -m unittest discover -s tests -v
```

- **Dependencies:** None (Python 3.13 stdlib only)
- **License:** MIT
