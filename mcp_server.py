"""
MCP Backend Service for the Cumulative Human Population Estimator (N_ever)
==========================================================================

Exposes the mathematical model in `cumulative_human_population.py` as a
well-documented Model Context Protocol (MCP) server built with MCP Python SDK
v2 (`MCPServer`).

Supported transports:
  - streamable-http (default): serves MCP at http://<host>:<port>/mcp
  - sse: serves legacy SSE MCP transport
  - stdio: runs over standard input/output for local MCP clients

A lightweight HTTP health endpoint is also exposed at GET /health when running
over HTTP transports.
"""

from __future__ import annotations

import argparse
import os
from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.requests import Request
from starlette.responses import JSONResponse

import cumulative_human_population as chp
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


# ---------------------------------------------------------------------------
# Pydantic Input / Output Schemas (self-documenting JSON Schema for MCP)
# ---------------------------------------------------------------------------


class EraInput(BaseModel):
    """Parameters defining a single contiguous demographic epoch [start_year, end_year]."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    name: str = Field(
        ...,
        min_length=1,
        description="Human-readable label for the historical era (e.g., 'Early Agriculture to 1 CE').",
        examples=["Early Agriculture to 1 CE"],
    )
    start_year: float = Field(
        ...,
        description=(
            "Epoch start year on the astronomical/CE timeline. Use negative values for BCE "
            "(e.g., -190000 for 190,000 BCE, -8000 for 8,000 BCE, 1950 for 1950 CE)."
        ),
        examples=[-8000],
    )
    end_year: float = Field(
        ...,
        description="Epoch end year on the same timeline; must be strictly greater than start_year.",
        examples=[1],
    )
    start_pop: float = Field(
        ...,
        gt=0,
        description="Estimated living human population at start_year (must be > 0).",
        examples=[5_000_000],
    )
    end_pop: float = Field(
        ...,
        gt=0,
        description="Estimated living human population at end_year (must be > 0).",
        examples=[300_000_000],
    )
    birth_rate: Optional[float] = Field(
        default=None,
        ge=0,
        le=0.5,
        description=(
            "Constant crude annual birth rate in births per person per year (NOT per 1,000). "
            "For example, 0.050 equals 50 births per 1,000 people per year. If omitted, "
            "`life_expectancy` must be supplied to use the stationary approximation b ≈ 1 / e_0."
        ),
        examples=[0.080],
    )
    life_expectancy: Optional[float] = Field(
        default=None,
        gt=0,
        le=200,
        description=(
            "Average life expectancy at birth (e_0) in years. Used only when `birth_rate` is null "
            "via the stationary population approximation b ≈ 1 / e_0."
        ),
        examples=[25.0],
    )
    pop_rel_sd: float = Field(
        default=0.20,
        ge=0,
        le=5.0,
        description=(
            "Relative standard deviation on population anchor values for Monte Carlo log-normal "
            "sampling (e.g., 0.20 represents 20% uncertainty). For the first era, this also sets "
            "uncertainty on `start_pop`."
        ),
        examples=[0.25],
    )
    birth_rate_sd: float = Field(
        default=0.005,
        ge=0,
        le=0.2,
        description=(
            "Absolute standard deviation on annual crude birth rate (births per person per year) "
            "for truncated-normal Monte Carlo sampling."
        ),
        examples=[0.010],
    )

    @model_validator(mode="after")
    def validate_era(self) -> "EraInput":
        if self.end_year <= self.start_year:
            raise ValueError(
                f"Era '{self.name}': end_year ({self.end_year}) must be > start_year ({self.start_year})."
            )
        if self.birth_rate is None and self.life_expectancy is None:
            raise ValueError(
                f"Era '{self.name}' requires either `birth_rate` or positive `life_expectancy`."
            )
        return self

    def to_domain(self) -> chp.HistoricalEra:
        return chp.HistoricalEra(
            name=self.name,
            start_year=self.start_year,
            end_year=self.end_year,
            start_pop=self.start_pop,
            end_pop=self.end_pop,
            birth_rate=self.birth_rate,
            life_expectancy=self.life_expectancy,
            pop_rel_sd=self.pop_rel_sd,
            birth_rate_sd=self.birth_rate_sd,
        )


class SingleEraResult(BaseModel):
    """Output for a single-era piecewise-exponential birth calculation."""

    growth_rate_per_year: float = Field(description="Instantaneous annual exponential growth rate r_k.")
    growth_rate_pct_per_year: float = Field(description="Annual exponential growth rate as a percentage.")
    resolved_birth_rate: float = Field(description="Annual crude birth rate used (births per person per year).")
    birth_rate_per_1000: float = Field(description="Annual crude birth rate expressed per 1,000 people.")
    era_births: float = Field(description="Total births B_k integrated across the era.")
    era_births_billions: float = Field(description="Total births B_k in billions.")
    used_stationary_approximation: bool = Field(
        description="True if birth rate was derived from 1 / life_expectancy rather than explicitly given."
    )


class EraBreakdownRow(BaseModel):
    """Per-era summary row within a cumulative population estimate."""

    era: str
    years: str
    duration_yr: float
    growth_rate_pct: float
    birth_rate_per_1000: float
    era_births: float
    era_births_billions: float
    cumulative_births: float
    cumulative_births_billions: float


class EstimateResult(BaseModel):
    """Deterministic cumulative human population estimate summary."""

    N_ever: float = Field(description="Estimated total humans ever born (P_0 + sum B_k).")
    N_ever_billions: float = Field(description="Estimated total humans ever born, in billions.")
    N_dead: float = Field(description="Estimated total humans who have ever died (N_ever - P_now).")
    N_dead_billions: float = Field(description="Estimated total humans who have ever died, in billions.")
    P_now: float = Field(description="Living population at the end of the final era.")
    P_now_billions: float = Field(description="Living population at the end of the final era, in billions.")
    pct_currently_alive: float = Field(description="Percentage of all humans ever born who are currently alive.")
    used_default_schedule: bool = Field(description="True if the built-in PRB-style schedule was used.")
    breakdown: List[EraBreakdownRow] = Field(description="Ordered per-era calculation breakdown.")


class PopulationAtYearResult(BaseModel):
    """Estimated living population and cumulative totals at a specific year."""

    year: float = Field(description="Requested year on the astronomical/CE timeline (negative for BCE).")
    era: str = Field(description="Name of the historical era containing `year`.")
    era_years: str = Field(description="Year range of the matching era.")
    era_start_pop: float = Field(description="Anchor population at the start of the matching era.")
    era_end_pop: float = Field(description="Anchor population at the end of the matching era.")
    growth_rate_per_year: float = Field(description="Instantaneous annual exponential growth rate r_k.")
    growth_rate_pct_per_year: float = Field(description="Annual exponential growth rate as a percentage.")
    birth_rate_per_1000: float = Field(description="Annual crude birth rate expressed per 1,000 people.")
    population: float = Field(description="Interpolated living human population P(year).")
    population_millions: float = Field(description="Interpolated living human population in millions.")
    population_billions: float = Field(description="Interpolated living human population in billions.")
    cumulative_births: float = Field(description="Cumulative humans ever born up to `year`.")
    cumulative_births_billions: float = Field(description="Cumulative humans ever born up to `year`, in billions.")
    cumulative_dead: float = Field(description="Cumulative humans ever died up to `year`.")
    cumulative_dead_billions: float = Field(description="Cumulative humans ever died up to `year`, in billions.")
    used_default_schedule: bool = Field(description="True if a built-in preset schedule was used.")


class MonteCarloResult(BaseModel):
    """Monte Carlo uncertainty and variance-share sensitivity results."""

    n_samples: int = Field(description="Number of Monte Carlo draws executed.")
    seed: int = Field(description="PRNG seed used for reproducibility.")
    used_default_schedule: bool = Field(description="True if the built-in PRB-style schedule was used.")
    mean: float = Field(description="Mean simulated N_ever.")
    mean_billions: float = Field(description="Mean simulated N_ever, in billions.")
    median: float = Field(description="Median simulated N_ever.")
    median_billions: float = Field(description="Median simulated N_ever, in billions.")
    ci_50: tuple[float, float] = Field(description="50% credible interval [25th, 75th percentile] for N_ever.")
    ci_50_billions: tuple[float, float] = Field(description="50% credible interval in billions.")
    ci_90: tuple[float, float] = Field(description="90% credible interval [5th, 95th percentile] for N_ever.")
    ci_90_billions: tuple[float, float] = Field(description="90% credible interval in billions.")
    era_r2_sensitivity: dict[str, float] = Field(
        description=(
            "First-order sensitivity per era measured as squared Pearson correlation (R^2) "
            "between that era's births and total simulated N_ever."
        )
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


PresetName = Literal["prb_standard", "early_agriculture_20k"]


def _resolve_eras(
    eras: Optional[List[EraInput]],
    preset: PresetName = "prb_standard",
) -> tuple[List[chp.HistoricalEra], bool]:
    """Converts validated EraInput list to domain objects or loads the selected preset schedule."""
    if eras is None:
        return chp.SCHEDULE_PRESETS[preset](), True
    if not eras:
        raise ToolError("`eras` cannot be empty. Omit `eras` to use a built-in preset schedule.")
    domain_eras = [e.to_domain() for e in eras]
    try:
        chp._validate_eras(domain_eras)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return domain_eras, False


# ---------------------------------------------------------------------------
# MCP Server Definition
# ---------------------------------------------------------------------------

mcp = MCPServer(
    name="cumulative-human-population",
    title="Cumulative Human Population Estimator",
    description=(
        "Mathematical framework and Monte Carlo uncertainty engine for estimating "
        "the total number of humans who have ever lived (N_ever) using piecewise-exponential "
        "demographic era discretization."
    ),
    instructions=(
        "Use `get_default_schedule` to inspect built-in presets (`prb_standard` 7-era "
        "benchmark or `early_agriculture_20k` 8-era schedule with Early Agriculture from "
        "20,000 BCE to 2,500 BCE), `estimate_population_at_year` for the interpolated living "
        "population P(year) and cumulative totals at a specific year, `estimate_population` "
        "for deterministic N_ever/N_dead estimates, `run_population_monte_carlo` for credible "
        "intervals and R^2 sensitivity, and `compute_single_era_births` for isolated era "
        "integrals. Note: `birth_rate` is annual births per person (e.g., 0.050 = 50 per "
        "1,000), and negative years denote BCE."
    ),
    version="1.0.0",
)


@mcp.resource(
    "model://framework",
    name="Mathematical Framework",
    description="Core equations and modeling assumptions from cumulative_human_population.py.",
    mime_type="text/plain",
)
def get_mathematical_framework() -> str:
    """Returns the module docstring documenting the demographic equations and assumptions."""
    return (chp.__doc__ or "").strip()


@mcp.tool(
    title="Get Built-In Era Schedule Preset",
    description=(
        "Returns a built-in era schedule preset. Available presets: "
        "`prb_standard` (7-era PRB-style benchmark, 190,000 BCE–2026 CE) and "
        "`early_agriculture_20k` (8-era schedule with Early Agriculture 20,000–2,500 BCE, "
        "re-anchored at 3M → 50M → 300M, plus Bronze & Iron Age transition)."
    ),
)
def get_default_schedule(
    preset: Annotated[
        PresetName,
        Field(
            description=(
                "Built-in schedule preset to return: 'prb_standard' (default 7-era PRB-style) "
                "or 'early_agriculture_20k' (8-era schedule with Early Agriculture 20k–2.5k BCE)."
            )
        ),
    ] = "prb_standard",
) -> List[EraInput]:
    """Returns the selected built-in historical era schedule."""
    return [
        EraInput(
            name=era.name,
            start_year=era.start_year,
            end_year=era.end_year,
            start_pop=era.start_pop,
            end_pop=era.end_pop,
            birth_rate=era.birth_rate,
            life_expectancy=era.life_expectancy,
            pop_rel_sd=era.pop_rel_sd,
            birth_rate_sd=era.birth_rate_sd,
        )
        for era in chp.SCHEDULE_PRESETS[preset]()
    ]


@mcp.tool(
    title="Compute Single-Era Births",
    description=(
        "Computes the net exponential growth rate r_k = ln(P_end / P_start) / dt and exact "
        "integrated births B_k for a single demographic era. Supply either `birth_rate` "
        "(per person per year) or `life_expectancy` (years, using b ≈ 1 / e_0)."
    ),
)
def compute_single_era_births(
    p_start: Annotated[
        float,
        Field(gt=0, description="Living population at the start of the era (must be > 0)."),
    ],
    p_end: Annotated[
        float,
        Field(gt=0, description="Living population at the end of the era (must be > 0)."),
    ],
    duration_years: Annotated[
        float,
        Field(gt=0, description="Duration of the era in years, dt = t_end - t_start (must be > 0)."),
    ],
    birth_rate: Annotated[
        Optional[float],
        Field(
            ge=0,
            le=0.5,
            description=(
                "Explicit crude annual birth rate per person (NOT per 1,000), e.g. 0.060 = 60/1,000. "
                "Required unless `life_expectancy` is provided."
            ),
        ),
    ] = None,
    life_expectancy: Annotated[
        Optional[float],
        Field(
            gt=0,
            le=200,
            description=(
                "Average life expectancy at birth e_0 in years. Used as stationary fallback "
                "b ≈ 1 / e_0 when `birth_rate` is omitted."
            ),
        ),
    ] = None,
    r_tol: Annotated[
        float,
        Field(
            gt=0,
            le=1e-3,
            description="Tolerance below which |r_k| is treated as zero (stationary limit).",
        ),
    ] = 1e-12,
) -> SingleEraResult:
    """Calculates r_k and total births B_k over one era."""
    used_stationary = False
    if birth_rate is not None:
        resolved_b = birth_rate
    elif life_expectancy is not None:
        resolved_b = 1.0 / life_expectancy
        used_stationary = True
    else:
        raise ToolError("Provide either `birth_rate` or positive `life_expectancy`.")

    r_k, b_total = chp.compute_era_births(
        p_start=p_start,
        p_end=p_end,
        dt=duration_years,
        birth_rate=resolved_b,
        r_tol=r_tol,
    )
    return SingleEraResult(
        growth_rate_per_year=r_k,
        growth_rate_pct_per_year=r_k * 100.0,
        resolved_birth_rate=resolved_b,
        birth_rate_per_1000=resolved_b * 1000.0,
        era_births=b_total,
        era_births_billions=b_total / 1e9,
        used_stationary_approximation=used_stationary,
    )


@mcp.tool(
    title="Estimate Population at a Specific Year",
    description=(
        "Interpolates the estimated living human population P(year) and cumulative births/deaths "
        "up to `year` (negative for BCE, e.g. -3000 for 3000 BCE) using the piecewise-exponential "
        "model across contiguous historical eras. Omit `eras` to use a built-in `preset`."
    ),
)
def estimate_population_at_year(
    year: Annotated[
        float,
        Field(
            description=(
                "Target year on the astronomical/CE timeline. Use negative values for BCE "
                "(e.g., -3000 for 3000 BCE, 1 for 1 CE, 1950 for 1950 CE)."
            ),
            examples=[-3000],
        ),
    ],
    eras: Annotated[
        Optional[List[EraInput]],
        Field(
            description=(
                "Ordered list of contiguous HistoricalEra definitions. Omit (null) to use the "
                "built-in schedule selected by `preset`."
            )
        ),
    ] = None,
    preset: Annotated[
        PresetName,
        Field(
            description=(
                "Built-in schedule preset used when `eras` is omitted: 'prb_standard' "
                "(default 7-era PRB-style) or 'early_agriculture_20k' (8-era schedule with "
                "Early Agriculture 20,000–2,500 BCE)."
            )
        ),
    ] = "prb_standard",
) -> PopulationAtYearResult:
    """Estimates living population and cumulative births/deaths at `year`."""
    domain_eras, used_default = _resolve_eras(eras, preset=preset)
    try:
        raw = chp.estimate_population_at_year(domain_eras, year=year)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc

    pop = float(raw["population"])
    cum_births = float(raw["cumulative_births"])
    cum_dead = float(raw["cumulative_dead"])

    return PopulationAtYearResult(
        year=float(raw["year"]),
        era=str(raw["era"]),
        era_years=str(raw["era_years"]),
        era_start_pop=float(raw["era_start_pop"]),
        era_end_pop=float(raw["era_end_pop"]),
        growth_rate_per_year=float(raw["growth_rate_per_year"]),
        growth_rate_pct_per_year=float(raw["growth_rate_pct_per_year"]),
        birth_rate_per_1000=float(raw["birth_rate_per_1000"]),
        population=pop,
        population_millions=pop / 1e6,
        population_billions=pop / 1e9,
        cumulative_births=cum_births,
        cumulative_births_billions=cum_births / 1e9,
        cumulative_dead=cum_dead,
        cumulative_dead_billions=cum_dead / 1e9,
        used_default_schedule=used_default,
    )


@mcp.tool(
    title="Estimate Cumulative Human Population",
    description=(
        "Runs the deterministic piecewise-exponential calculation across sequential, contiguous "
        "historical eras to estimate total humans ever born (N_ever), total ever died (N_dead), "
        "and the fraction currently alive. Omit `eras` to use a built-in `preset`."
    ),
)
def estimate_population(
    eras: Annotated[
        Optional[List[EraInput]],
        Field(
            description=(
                "Ordered list of contiguous HistoricalEra definitions where each era's "
                "`start_year` equals the previous era's `end_year`. Omit (null) to run with "
                "the built-in schedule selected by `preset`."
            )
        ),
    ] = None,
    preset: Annotated[
        PresetName,
        Field(
            description=(
                "Built-in schedule preset used when `eras` is omitted: 'prb_standard' "
                "(default 7-era PRB-style) or 'early_agriculture_20k' (8-era schedule with "
                "Early Agriculture 20,000–2,500 BCE)."
            )
        ),
    ] = "prb_standard",
) -> EstimateResult:
    """Runs deterministic piecewise-exponential cumulative population estimation."""
    domain_eras, used_default = _resolve_eras(eras, preset=preset)
    raw = chp.estimate_cumulative_population(domain_eras)

    breakdown = [
        EraBreakdownRow(
            era=row["era"],
            years=row["years"],
            duration_yr=row["duration_yr"],
            growth_rate_pct=row["growth_rate_pct"],
            birth_rate_per_1000=row["birth_rate_per_1000"],
            era_births=row["era_births"],
            era_births_billions=row["era_births"] / 1e9,
            cumulative_births=row["cumulative_births"],
            cumulative_births_billions=row["cumulative_births"] / 1e9,
        )
        for row in raw["breakdown"]
    ]
    n_ever = float(raw["N_ever"])
    n_dead = float(raw["N_dead"])
    p_now = float(raw["P_now"])

    return EstimateResult(
        N_ever=n_ever,
        N_ever_billions=n_ever / 1e9,
        N_dead=n_dead,
        N_dead_billions=n_dead / 1e9,
        P_now=p_now,
        P_now_billions=p_now / 1e9,
        pct_currently_alive=float(raw["pct_currently_alive"]),
        used_default_schedule=used_default,
        breakdown=breakdown,
    )


@mcp.tool(
    title="Run Monte Carlo Population Uncertainty Analysis",
    description=(
        "Propagates uncertainty in anchor populations (log-normal multipliers) and crude birth "
        "rates (truncated normal draws >= 0) across eras via Monte Carlo simulation. Returns "
        "mean, median, 50% and 90% credible intervals, and per-era R^2 variance-share sensitivity."
    ),
)
def run_population_monte_carlo(
    eras: Annotated[
        Optional[List[EraInput]],
        Field(
            description=(
                "Ordered list of contiguous HistoricalEra definitions including `pop_rel_sd` and "
                "`birth_rate_sd` priors. Omit (null) to use the built-in schedule selected by `preset`."
            )
        ),
    ] = None,
    preset: Annotated[
        PresetName,
        Field(
            description=(
                "Built-in schedule preset used when `eras` is omitted: 'prb_standard' "
                "(default 7-era PRB-style) or 'early_agriculture_20k' (8-era schedule with "
                "Early Agriculture 20,000–2,500 BCE)."
            )
        ),
    ] = "prb_standard",
    n_samples: Annotated[
        int,
        Field(
            ge=100,
            le=200_000,
            description="Number of Monte Carlo draws to simulate (100 to 200,000).",
        ),
    ] = 10_000,
    seed: Annotated[
        int,
        Field(
            ge=0,
            description="Non-negative integer seed for reproducible numpy random sampling.",
        ),
    ] = 42,
) -> MonteCarloResult:
    """Executes Monte Carlo uncertainty propagation and sensitivity analysis."""
    domain_eras, used_default = _resolve_eras(eras, preset=preset)
    raw = chp.run_monte_carlo(domain_eras, n_samples=n_samples, seed=seed)
    ci_50 = raw["ci_50"]
    ci_90 = raw["ci_90"]

    return MonteCarloResult(
        n_samples=n_samples,
        seed=seed,
        used_default_schedule=used_default,
        mean=raw["mean"],
        mean_billions=raw["mean"] / 1e9,
        median=raw["median"],
        median_billions=raw["median"] / 1e9,
        ci_50=(ci_50[0], ci_50[1]),
        ci_50_billions=(ci_50[0] / 1e9, ci_50[1] / 1e9),
        ci_90=(ci_90[0], ci_90[1]),
        ci_90_billions=(ci_90[0] / 1e9, ci_90[1] / 1e9),
        era_r2_sensitivity=raw["era_r2_sensitivity"],
    )


@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request) -> JSONResponse:
    """Lightweight HTTP health check for the backend service."""
    return JSONResponse(
        {
            "status": "ok",
            "service": mcp.name,
            "version": mcp.version,
            "tools": [
                "get_default_schedule",
                "compute_single_era_births",
                "estimate_population_at_year",
                "estimate_population",
                "run_population_monte_carlo",
            ],
            "resources": ["model://framework"],
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Cumulative Human Population MCP backend service."
    )
    parser.add_argument(
        "--transport",
        choices=("streamable-http", "sse", "stdio"),
        default=os.getenv("MCP_TRANSPORT", "streamable-http"),
        help="MCP transport protocol (default: streamable-http).",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("MCP_HOST", "127.0.0.1"),
        help="Bind host for HTTP transports (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MCP_PORT", "8000")),
        help="Bind port for HTTP transports (default: 8000).",
    )
    parser.add_argument(
        "--path",
        default=os.getenv("MCP_PATH", "/mcp"),
        help="HTTP mount path for streamable-http transport (default: /mcp).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    elif args.transport == "sse":
        mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path=args.path,
        )


if __name__ == "__main__":
    main()
