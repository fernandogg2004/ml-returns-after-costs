"""GARCH tests: hand cases, closed-form forecast, simulation recovery (risk_models.md §6.1-6.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from project.risk.garch import (
    GarchFit,
    filter_sigma2,
    fit_garch,
    loglik_terms,
    monthly_forecast,
    simulate,
)

TRUE = (1e-6, 0.08, 0.90)


def test_filter_hand_case() -> None:
    eps = np.array([0.01, -0.02])
    s2 = filter_sigma2(eps, 1e-6, 0.1, 0.8)
    v = float(np.var(eps))  # sigma_0^2
    assert s2[0] == v
    assert s2[1] == pytest.approx(1e-6 + 0.1 * 1e-4 + 0.8 * v)
    assert s2[2] == pytest.approx(1e-6 + 0.1 * 4e-4 + 0.8 * s2[1])


def test_t_loglik_tends_to_gaussian_as_nu_grows() -> None:
    eps = np.random.default_rng(0).normal(0, 0.01, 50)
    g = loglik_terms(eps, *TRUE, math.inf).sum()
    t = loglik_terms(eps, *TRUE, 1e6).sum()
    assert t == pytest.approx(g, rel=1e-5)


def test_t_loglik_outside_parameter_space_is_minus_inf() -> None:
    """Regression: nu = 2 (exp underflow in the reparameterization) raised a domain error."""
    eps = np.random.default_rng(0).normal(0, 0.01, 10)
    assert np.all(loglik_terms(eps, *TRUE, 2.0) == -np.inf)
    fit = fit_garch(np.random.default_rng(1).normal(0, 0.01, 3000), dist="t", se=False)
    assert fit.converged and fit.nu > 2  # Gaussian data: nu large, no crash


def test_monthly_forecast_matches_explicit_recursion() -> None:
    fit = GarchFit(*TRUE, math.inf, 0.0, True, np.full(3, np.nan))
    s_next, total = 3e-4, 0.0
    s = s_next
    for _ in range(21):
        total += s
        s = TRUE[0] + (TRUE[1] + TRUE[2]) * s  # E_t recursion: E eps^2 = E sigma^2
    assert monthly_forecast(fit, s_next, 21) == pytest.approx(total, rel=1e-12)


def test_degenerate_input_reports_failure() -> None:
    fit = fit_garch(np.zeros(100))
    assert not fit.converged and math.isnan(fit.alpha)


def test_recovery_rate_and_coverage() -> None:
    """RMSE of (alpha, beta) ~ T^{-1/2}; sandwich 95% CI coverage near nominal at large T."""
    rng = np.random.default_rng(2026)
    sizes, reps = (2_500, 10_000, 40_000), 40
    rmse = []
    cover = 0
    for n in sizes:
        err = []
        for _ in range(reps):
            fit = fit_garch(simulate(n, *TRUE, rng), se=(n == sizes[-1]))
            assert fit.converged and fit.persistence < 1
            err.append([fit.alpha - TRUE[1], fit.beta - TRUE[2]])
            if n == sizes[-1]:
                cover += int(abs(fit.alpha - TRUE[1]) <= 1.96 * fit.se[1])
        rmse.append(float(np.sqrt(np.mean(np.square(err)))))
    slope = np.polyfit(np.log(sizes), np.log(rmse), 1)[0]
    assert -0.65 <= slope <= -0.35, f"log-log slope {slope:.2f}, rmse {rmse}"
    assert abs(cover / reps - 0.95) <= 3 * math.sqrt(0.95 * 0.05 / reps) + 0.02


def test_student_t_mle_recovers_nu() -> None:
    rng = np.random.default_rng(7)
    fit = fit_garch(simulate(20_000, *TRUE, rng, nu=6.0), dist="t", se=False)
    assert fit.converged and 4.5 < fit.nu < 8.0
    assert abs(fit.alpha - TRUE[1]) < 0.02 and abs(fit.beta - TRUE[2]) < 0.025
