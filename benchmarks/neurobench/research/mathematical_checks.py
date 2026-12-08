"""Fixed algebraic witnesses and examples. Not a new theorem or neural experiment."""

from __future__ import annotations

from typing import Any

import numpy as np


def kl(p: float, q: float) -> float:
    return float(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))


def findings() -> dict:
    # Every number is calculated here; no fitted model or search is involved.
    y_a, y_b = np.array([1.0, -1.0]), np.array([-1.0, 1.0])
    f_r, f_h = y_a.copy(), y_b.copy()
    gains = [float(np.mean((y - f_r) ** 2 - (y - f_h) ** 2)) for y in [y_a, y_b]]
    x, delta = 1000.0, 0.1
    n, alpha, p, radius = 4096, 0.05, 1.0, 1.0
    logarithm = np.log(np.pi**2 * n**2 / (3 * alpha))
    variance, increment = n * radius**2 / (4 * p), radius * (1 + 1 / p) / 2
    boundary = (np.sqrt(2 * variance * logarithm) + 2 * increment * logarithm / 3) / n
    baseline, candidate = np.ones(100) * 0.1, np.r_[1.0, np.zeros(99)]
    good, bad = 0.6, 0.4
    lower = kl(1 - alpha, alpha) / kl(good, bad)
    result: dict[str, Any] = dict(
        classification="Established identities/limits re-derived for this research; no novelty claim",
        indistinguishable_neural_worlds=dict(
            same_X=True,
            gain_world_A=gains[0],
            gain_world_B=gains[1],
            assumption_challenged="unlabelled similarity determines semantic correction",
        ),
        bounded_coefficients_not_bounded_harm=dict(
            coefficient_change=delta,
            input=x,
            output_change=x * delta,
            squared_error=(x * delta) ** 2,
            assumption_challenged="coefficient cap alone guarantees safe loss",
        ),
        missing_support=dict(
            true_mean_gain=float(np.mean([0.1, -0.5])),
            queried_region_gain=0.1,
            minimum_propensity=0.0,
            assumption_challenged="queried performance represents unqueried contexts without positivity",
        ),
        feedback_bias=dict(
            true_gain=-0.5,
            observed_gain=0.5,
            assumption_challenged="bounded feedback is sufficient without semantic unbiasedness",
        ),
        training_as_verification=dict(
            training_gain=1.0,
            future_gain=-3.0,
            assumption_challenged="a fitted map is verified by its own training label",
        ),
        retrospective_not_future=dict(
            n=n,
            true_past_mean=0.2,
            lower=0.2 - float(boundary),
            future_mean=-0.2,
            running_CS_can_be_correct=True,
            assumption_challenged="a valid past-average CS certifies unrestricted future risk",
        ),
        cumulative_gain_not_no_harm=dict(
            total_gain=float((baseline - candidate).sum()),
            worst_harm=float((candidate - baseline).max()),
            assumption_challenged="cumulative expert regret implies every decision is safe",
        ),
        current_context_normalization=dict(
            mean_gain=float(np.mean([0.1, -0.2])),
            mean_rescaled_gain=float(np.mean(np.array([0.1, -0.2]) / np.array([0.1, 1.0]))),
            assumption_challenged="context-dependent normalization preserves marginal gain sign",
        ),
        one_prior=dict(
            unique_solution=(10 + 2 + 2) / (10 + 1 + 1),
            repeated_posterior_solution=(10 + 10 + 2 + 2) / (10 + 10 + 1 + 1),
            assumption_challenged="a posterior can be appended as independent historical likelihood",
        ),
        portfolio_log_bound=dict(
            component_H=20.0,
            component_R=1.0,
            mixture=10.5,
            log_regret=float(np.log(20) - np.log(10.5)),
            bound=float(np.log(2)),
            assumption_challenged="a log-evidence penalty means at most twice as many labels",
        ),
        label_requirement=dict(
            p_good=good,
            p_bad=bad,
            alpha=alpha,
            KL_per_label=kl(good, bad),
            expected_label_lower_bound=lower,
            twenty_labels_sufficient_for_this_required_error=False,
            assumptions=(
                "i.i.d. Bernoulli worlds, sequential finite expected stopping and both errors<=alpha; "
                "not PRI-T trial payloads"
            ),
        ),
        educational_examples=dict(
            prior_curvature_history=100.0,
            current_curvature=10.0,
            response_with_history=1 / (10 + 100 + 10),
            response_reset=1 / (10 + 10),
            relative_response=(10 + 10) / (10 + 100 + 10),
            bounded_prior_displacement=10 / (10 + 10) * 0.4,
            ipw_probability=0.25,
            queried_gain=0.2,
            queried_estimate=0.2 / 0.25,
            expected_estimate=0.25 * (0.2 / 0.25),
            log2=float(np.log(2)),
        ),
    )
    assert gains[0] < 0 < gains[1]
    assert result["retrospective_not_future"]["lower"] > 0
    assert result["current_context_normalization"]["mean_gain"] < 0
    assert result["current_context_normalization"]["mean_rescaled_gain"] > 0
    assert lower > 20
    assert result["portfolio_log_bound"]["log_regret"] <= np.log(2)
    return result
