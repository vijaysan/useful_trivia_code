# Cumulative Human Population Model & MCP Backend Service

This repository hosts a piecewise-exponential mathematical model for estimating the cumulative number of human beings who have ever lived (`N_ever`), along with a Model Context Protocol (MCP) backend service exposing the model with fully documented JSON schemas.

## Files

- `cumulative_human_population.py` — Core demographic model, PRB-style 7-era benchmark schedule, and Monte Carlo uncertainty/sensitivity engine.
- `mcp_server.py` — MCP v2 (`MCPServer`) backend service exposing tools, a resource, and a `/health` HTTP endpoint.
- `requirements.txt` — Python runtime dependencies (`numpy`, `mcp>=2.0,<3.0`, `pydantic`, `starlette`, `uvicorn`).

## Installation

```bash
pip install -r requirements.txt
```

## Running the Model Directly

```bash
python3 cumulative_human_population.py
```

## Running the MCP Backend Service

Streamable HTTP (default, serves MCP at `http://127.0.0.1:8000/mcp` and health check at `http://127.0.0.1:8000/health`):

```bash
python3 mcp_server.py
```

Custom host, port, path, or transport (`streamable-http`, `sse`, `stdio`):

```bash
python3 mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8000 --path /mcp
python3 mcp_server.py --transport stdio
```

Environment variable equivalents: `MCP_TRANSPORT`, `MCP_HOST`, `MCP_PORT`, `MCP_PATH`.

## Exposed MCP Interface

### Tools

- `get_default_schedule` — Returns a built-in era schedule template (`preset`: `"prb_standard"` for the 7-era PRB-style schedule from `-190000` to `2026`, or `"early_agriculture_20k"` for the 8-era schedule with Early Agriculture spanning `-20000` to `-2500` and a Bronze & Iron Age transition).
- `compute_single_era_births` — Computes exponential growth rate `r_k` and integrated births `B_k` for one era given `p_start`, `p_end`, `duration_years`, and either `birth_rate` (annual per person) or `life_expectancy` (fallback `b ≈ 1 / e_0`).
- `estimate_population_at_year` — Interpolates estimated living population `P(year)` plus cumulative births/deaths up to a specified `year` (negative for BCE) across `eras` or the selected `preset`.
- `estimate_population` — Runs the deterministic piecewise-exponential calculation across contiguous `eras` (or the selected `preset` when `eras` is omitted).
- `run_population_monte_carlo` — Runs Monte Carlo uncertainty propagation (`n_samples` in `[100, 200000]`, `seed >= 0`) over `eras` or the selected `preset` and reports mean, median, 50%/90% credible intervals, and per-era `R²` variance-share sensitivity.

### Resources

- `model://framework` — Mathematical framework equations and modeling notes from `cumulative_human_population.py`.

### HTTP Health Endpoint

- `GET /health` — Returns JSON service status and registered tool/resource names.
