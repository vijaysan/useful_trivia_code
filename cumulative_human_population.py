"""
Cumulative Human Population Estimator (N_ever)
==============================================
A mathematical framework to estimate the total number of human beings who have
ever lived on Earth from an initial origin cutoff t_0 up to the present (and
optional future horizons).

Core Mathematical Framework
---------------------------
1. Demographic Balance Equation:
       dP/dt = B(t) - D(t) = P(t) * [b(t) - d(t)]
   where:
       P(t) = living population at time t
       b(t) = instantaneous crude birth rate (births per person per year)
       d(t) = instantaneous crude death rate (deaths per person per year)

2. Cumulative Birth Integral:
       N_ever(t_now) = P(t_0) + integral_{t_0}^{t_now} P(t) * b(t) dt

3. Piecewise-Exponential Era Discretization:
   Partition [t_0, t_now] into K eras [t_{k-1}, t_k] of duration dt_k = t_k - t_{k-1}
   with anchor populations P_{k-1} and P_k and constant crude birth rate b_k.

   Within era k, the constant net exponential growth rate is:
       r_k = ln(P_k / P_{k-1}) / dt_k

   Integrating P_k(t) * b_k over [t_{k-1}, t_k] yields exact era births:
       B_k = b_k * (P_k - P_{k-1}) / r_k      if r_k != 0
       B_k = b_k * P_{k-1} * dt_k             if r_k == 0

   Summing across all K eras gives total humans ever born:
       N_ever = P_0 + sum_{k=1}^{K} B_k

   Total humans ever died:
       N_dead = N_ever - P(t_now)

4. Stationary / Life-Expectancy Approximation:
   When empirical birth rates b_k are unavailable in deep prehistory, a stationary
   population model approximates b_k ≈ 1 / e_{0,k}, where e_{0,k} is average
   life expectancy at birth (in years). Because pre-modern populations had high
   infant mortality and non-zero growth, explicit empirical birth rates (e.g.,
   0.05 to 0.08 births/person/year) generally yield higher totals (~117B) than
   pure 1 / e_{0,k} approximations (~90B).

5. Uncertainty & Sensitivity Propagation:
   Pre-modern anchor populations and birth rates carry wide uncertainty. This
   module includes a Monte Carlo engine that samples log-normal / normal priors
   across eras to compute credible intervals and variance-share sensitivity.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass
class HistoricalEra:
    """Represents a single demographic epoch [start_year, end_year]."""

    name: str
    start_year: float          # Negative for BCE (e.g., -50000 for 50,000 BCE)
    end_year: float            # e.g., 2026
    start_pop: float           # Living population at start_year
    end_pop: float             # Living population at end_year
    birth_rate: Optional[float] = None       # Annual births per person (e.g., 0.050 = 50 per 1,000)
    life_expectancy: Optional[float] = None  # Years; used if birth_rate is None (b ≈ 1 / e_0)
    pop_rel_sd: float = 0.20   # Relative std dev on end_pop for Monte Carlo (e.g., 0.20 = 20%)
    birth_rate_sd: float = 0.005  # Absolute std dev on annual birth_rate for Monte Carlo

    def resolved_birth_rate(self) -> float:
        """Returns explicit birth_rate if provided, else falls back to 1 / life_expectancy."""
        if self.birth_rate is not None:
            return self.birth_rate
        if self.life_expectancy is not None and self.life_expectancy > 0:
            return 1.0 / self.life_expectancy
        raise ValueError(f"Era '{self.name}' requires either birth_rate or positive life_expectancy.")


def compute_era_births(
    p_start: float,
    p_end: float,
    dt: float,
    birth_rate: float,
    r_tol: float = 1e-12,
) -> Tuple[float, float]:
    """
    Computes net exponential growth rate r_k and total births B_k for a single era.

    Parameters
    ----------
    p_start : float
        Population at start of era (must be > 0).
    p_end : float
        Population at end of era (must be > 0).
    dt : float
        Duration of era in years (must be > 0).
    birth_rate : float
        Crude annual birth rate per person (not per 1,000).
    r_tol : float
        Tolerance below which growth rate is treated as zero (stationary limit).

    Returns
    -------
    (r_k, B_k) : Tuple[float, float]
        Annual exponential growth rate and total births during the era.
    """
    if p_start <= 0 or p_end <= 0:
        raise ValueError("Anchor populations p_start and p_end must be strictly positive.")
    if dt <= 0:
        raise ValueError("Era duration dt must be strictly positive.")
    if birth_rate < 0:
        raise ValueError("Birth rate cannot be negative.")

    r_k = math.log(p_end / p_start) / dt

    if abs(r_k) < r_tol:
        b_k_total = birth_rate * p_start * dt
    else:
        b_k_total = birth_rate * (p_end - p_start) / r_k

    return r_k, b_k_total


def _validate_eras(eras: List[HistoricalEra]) -> None:
    """Validates non-emptiness, per-era bounds, and year/population continuity."""
    if not eras:
        raise ValueError("At least one HistoricalEra must be provided.")

    for idx, era in enumerate(eras):
        if era.end_year <= era.start_year:
            raise ValueError(
                f"Era '{era.name}': end_year ({era.end_year}) must be > start_year ({era.start_year})."
            )
        if era.start_pop <= 0 or era.end_pop <= 0:
            raise ValueError(
                f"Era '{era.name}': anchor populations start_pop and end_pop must be strictly positive."
            )
        era.resolved_birth_rate()
        if idx > 0:
            prev = eras[idx - 1]
            if not math.isclose(era.start_year, prev.end_year, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Discontinuity between '{prev.name}' end ({prev.end_year}) "
                    f"and '{era.name}' start ({era.start_year})."
                )
            if not math.isclose(era.start_pop, prev.end_pop, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"Population discontinuity between '{prev.name}' end_pop ({prev.end_pop}) "
                    f"and '{era.name}' start_pop ({era.start_pop})."
                )


def estimate_cumulative_population(eras: List[HistoricalEra]) -> Dict[str, object]:
    """
    Runs the deterministic piecewise-exponential calculation across sequential eras.

    Parameters
    ----------
    eras : List[HistoricalEra]
        Ordered list of contiguous historical eras.

    Returns
    -------
    dict
        Summary metrics including N_ever, N_dead, alive_ratio, and per-era breakdown.
    """
    _validate_eras(eras)

    p_0 = eras[0].start_pop
    cumulative_births = p_0
    breakdown = []

    for era in eras:
        dt = era.end_year - era.start_year
        b_rate = era.resolved_birth_rate()
        r_k, era_births = compute_era_births(era.start_pop, era.end_pop, dt, b_rate)
        cumulative_births += era_births

        breakdown.append(
            {
                "era": era.name,
                "years": f"{int(era.start_year)} to {int(era.end_year)}",
                "duration_yr": dt,
                "growth_rate_pct": r_k * 100.0,
                "birth_rate_per_1000": b_rate * 1000.0,
                "era_births": era_births,
                "cumulative_births": cumulative_births,
            }
        )

    p_now = eras[-1].end_pop
    n_dead = cumulative_births - p_now

    return {
        "N_ever": cumulative_births,
        "N_dead": n_dead,
        "P_now": p_now,
        "pct_currently_alive": (p_now / cumulative_births) * 100.0,
        "breakdown": breakdown,
    }


def estimate_population_at_year(
    eras: List[HistoricalEra],
    year: float,
) -> Dict[str, object]:
    """
    Interpolates the living population P(year) and cumulative births/deaths up to
    `year` using the piecewise-exponential model across contiguous eras.
    """
    _validate_eras(eras)

    start_min = eras[0].start_year
    end_max = eras[-1].end_year
    if year < start_min or year > end_max:
        raise ValueError(
            f"Year {year} is outside the schedule range [{start_min}, {end_max}]."
        )

    cumulative_births = eras[0].start_pop
    for era in eras:
        dt = era.end_year - era.start_year
        b_rate = era.resolved_birth_rate()
        r_k, era_births = compute_era_births(era.start_pop, era.end_pop, dt, b_rate)

        if year > era.end_year:
            cumulative_births += era_births
            continue

        elapsed = year - era.start_year
        if math.isclose(year, era.start_year, rel_tol=1e-12, abs_tol=1e-12):
            pop_at_year = era.start_pop
            partial_births = 0.0
        elif math.isclose(year, era.end_year, rel_tol=1e-12, abs_tol=1e-12):
            pop_at_year = era.end_pop
            partial_births = era_births
        else:
            pop_at_year = era.start_pop * math.exp(r_k * elapsed)
            _, partial_births = compute_era_births(era.start_pop, pop_at_year, elapsed, b_rate)

        total_births_at_year = cumulative_births + partial_births
        return {
            "year": float(year),
            "era": era.name,
            "era_years": f"{int(era.start_year)} to {int(era.end_year)}",
            "era_start_pop": era.start_pop,
            "era_end_pop": era.end_pop,
            "growth_rate_per_year": r_k,
            "growth_rate_pct_per_year": r_k * 100.0,
            "birth_rate_per_1000": b_rate * 1000.0,
            "population": pop_at_year,
            "cumulative_births": total_births_at_year,
            "cumulative_dead": total_births_at_year - pop_at_year,
        }

    raise RuntimeError(f"Failed to locate era for year {year}.")


def run_monte_carlo(
    eras: List[HistoricalEra],
    n_samples: int = 10_000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Propagates uncertainty in anchor populations and birth rates via Monte Carlo simulation.

    Anchor populations are sampled using log-normal multipliers (preserving positivity).
    Crude birth rates are sampled from truncated normal distributions (>= 0).
    Also computes first-order sensitivity (correlation of each era's births with N_ever).
    """
    _validate_eras(eras)
    rng = np.random.default_rng(seed)
    n_eras = len(eras)

    # Sample initial population P_0
    p0_sigma = math.sqrt(math.log(1 + eras[0].pop_rel_sd ** 2))
    p0_samples = eras[0].start_pop * rng.lognormal(mean=-0.5 * p0_sigma**2, sigma=p0_sigma, size=n_samples)

    era_birth_matrix = np.zeros((n_samples, n_eras))
    prev_pop_samples = p0_samples.copy()

    for k, era in enumerate(eras):
        dt = era.end_year - era.start_year
        base_b = era.resolved_birth_rate()

        # Sample end population for era k (except keep final modern census tight if desired)
        sigma_p = math.sqrt(math.log(1 + era.pop_rel_sd ** 2))
        end_pop_samples = era.end_pop * rng.lognormal(
            mean=-0.5 * sigma_p**2, sigma=sigma_p, size=n_samples
        )

        # Sample birth rate for era k
        b_samples = np.clip(
            rng.normal(loc=base_b, scale=era.birth_rate_sd, size=n_samples),
            a_min=0.0,
            a_max=None,
        )

        r_samples = np.log(end_pop_samples / prev_pop_samples) / dt
        births_k = np.where(
            np.abs(r_samples) < 1e-12,
            b_samples * prev_pop_samples * dt,
            b_samples * (end_pop_samples - prev_pop_samples) / r_samples,
        )

        era_birth_matrix[:, k] = births_k
        prev_pop_samples = end_pop_samples

    total_ever_samples = p0_samples + era_birth_matrix.sum(axis=1)

    # Variance share / sensitivity via squared Pearson correlation with total N_ever
    sensitivities = {}
    for k, era in enumerate(eras):
        corr = np.corrcoef(era_birth_matrix[:, k], total_ever_samples)[0, 1]
        sensitivities[era.name] = float(corr**2)

    return {
        "mean": float(np.mean(total_ever_samples)),
        "median": float(np.median(total_ever_samples)),
        "ci_90": (
            float(np.percentile(total_ever_samples, 5)),
            float(np.percentile(total_ever_samples, 95)),
        ),
        "ci_50": (
            float(np.percentile(total_ever_samples, 25)),
            float(np.percentile(total_ever_samples, 75)),
        ),
        "era_r2_sensitivity": sensitivities,
    }


def build_standard_prb_style_schedule() -> List[HistoricalEra]:
    """
    Constructs a benchmark schedule inspired by Population Reference Bureau (PRB)
    assumptions (~190,000 BCE origin, explicit pre-modern crude birth rates of
    50-80 per 1,000, yielding ~117 billion humans ever born).
    """
    return [
        HistoricalEra(
            name="Early Homo sapiens",
            start_year=-190_000,
            end_year=-50_000,
            start_pop=2,
            end_pop=2_000_000,
            birth_rate=0.080,
            pop_rel_sd=0.50,
            birth_rate_sd=0.015,
        ),
        HistoricalEra(
            name="Upper Paleolithic",
            start_year=-50_000,
            end_year=-8_000,
            start_pop=2_000_000,
            end_pop=5_000_000,
            birth_rate=0.080,
            pop_rel_sd=0.35,
            birth_rate_sd=0.012,
        ),
        HistoricalEra(
            name="Early Agriculture to 1 CE",
            start_year=-8_000,
            end_year=1,
            start_pop=5_000_000,
            end_pop=300_000_000,
            birth_rate=0.080,
            pop_rel_sd=0.25,
            birth_rate_sd=0.010,
        ),
        HistoricalEra(
            name="Classical & Medieval",
            start_year=1,
            end_year=1650,
            start_pop=300_000_000,
            end_pop=500_000_000,
            birth_rate=0.060,
            pop_rel_sd=0.15,
            birth_rate_sd=0.008,
        ),
        HistoricalEra(
            name="Early Modern",
            start_year=1650,
            end_year=1850,
            start_pop=500_000_000,
            end_pop=1_200_000_000,
            birth_rate=0.045,
            pop_rel_sd=0.08,
            birth_rate_sd=0.005,
        ),
        HistoricalEra(
            name="Industrial & Demographic Transition",
            start_year=1850,
            end_year=1950,
            start_pop=1_200_000_000,
            end_pop=2_500_000_000,
            birth_rate=0.036,
            pop_rel_sd=0.03,
            birth_rate_sd=0.003,
        ),
        HistoricalEra(
            name="Modern Era",
            start_year=1950,
            end_year=2026,
            start_pop=2_500_000_000,
            end_pop=8_200_000_000,
            birth_rate=0.025,
            pop_rel_sd=0.01,
            birth_rate_sd=0.001,
        ),
    ]


def build_early_agriculture_20k_schedule() -> List[HistoricalEra]:
    """
    Constructs an 8-era schedule where Early Agriculture spans 20,000 BCE to
    2,500 BCE with re-anchored historical population estimates (3M at 20,000 BCE,
    50M at 2,500 BCE, 300M at 1 CE) and a Bronze & Iron Age transition era
    (2,500 BCE to 1 CE, crude birth rate 60 per 1,000).
    """
    base = build_standard_prb_style_schedule()
    return [
        base[0],  # Early Homo sapiens (-190,000 to -50,000)
        HistoricalEra(
            name="Upper Paleolithic",
            start_year=-50_000,
            end_year=-20_000,
            start_pop=2_000_000,
            end_pop=3_000_000,
            birth_rate=0.080,
            pop_rel_sd=0.35,
            birth_rate_sd=0.012,
        ),
        HistoricalEra(
            name="Early Agriculture",
            start_year=-20_000,
            end_year=-2_500,
            start_pop=3_000_000,
            end_pop=50_000_000,
            birth_rate=0.080,
            pop_rel_sd=0.25,
            birth_rate_sd=0.010,
        ),
        HistoricalEra(
            name="Bronze & Iron Age",
            start_year=-2_500,
            end_year=1,
            start_pop=50_000_000,
            end_pop=300_000_000,
            birth_rate=0.060,
            pop_rel_sd=0.20,
            birth_rate_sd=0.008,
        ),
        *base[3:],  # Classical & Medieval through Modern Era
    ]


SCHEDULE_PRESETS = {
    "prb_standard": build_standard_prb_style_schedule,
    "early_agriculture_20k": build_early_agriculture_20k_schedule,
}


if __name__ == "__main__":
    schedule = build_standard_prb_style_schedule()
    results = estimate_cumulative_population(schedule)

    print("=== DETERMINISTIC CUMULATIVE HUMAN POPULATION ESTIMATE ===")
    print(f"Total Ever Born (N_ever): {results['N_ever'] / 1e9:.2f} billion")
    print(f"Total Ever Died (N_dead): {results['N_dead'] / 1e9:.2f} billion")
    print(f"Currently Alive (P_now) : {results['P_now'] / 1e9:.2f} billion ({results['pct_currently_alive']:.2f}%)\n")

    print(f"{'Era':<36} {'Years':<18} {'Births (B)':>12} {'Cumul. (B)':>12}")
    print("-" * 82)
    for row in results["breakdown"]:
        print(
            f"{row['era']:<36} {row['years']:<18} "
            f"{row['era_births'] / 1e9:>12.2f} {row['cumulative_births'] / 1e9:>12.2f}"
        )

    mc = run_monte_carlo(schedule, n_samples=20_000, seed=42)
    print("\n=== MONTE CARLO UNCERTAINTY (20,000 DRAWS) ===")
    print(f"Median Estimate : {mc['median'] / 1e9:.2f} billion")
    print(f"50% Credible Int: [{mc['ci_50'][0] / 1e9:.2f}B, {mc['ci_50'][1] / 1e9:.2f}B]")
    print(f"90% Credible Int: [{mc['ci_90'][0] / 1e9:.2f}B, {mc['ci_90'][1] / 1e9:.2f}B]")
    print("\nVariance Share (R^2) by Era:")
    for era_name, r2 in sorted(mc["era_r2_sensitivity"].items(), key=lambda x: -x[1]):
        print(f"  - {era_name:<35}: {r2 * 100:>5.1f}%")
