"""Mayfly optimization for bounded, continuous parameter searches.

The API follows the ``MA(problem, ...)`` call pattern used by this project’s
notebooks. The objective is supplied as ``problem['CostFunction']`` and should
return a particle dictionary containing a numeric ``'cost'`` (lower is better).
"""

from __future__ import annotations

import time
from collections.abc import Callable, MutableMapping, Sequence
from typing import Any

import numpy as np


def continuous_crossover(
    position_a: np.ndarray,
    position_b: np.ndarray,
    gamma: float = 0.4,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create two continuous crossover children from a pair of positions."""
    generator = rng if rng is not None else np.random.default_rng()
    alpha = generator.uniform(-gamma, 1.0 + gamma, size=position_a.shape)
    return (
        alpha * position_a + (1.0 - alpha) * position_b,
        alpha * position_b + (1.0 - alpha) * position_a,
    )


def continuous_mutation(
    position: np.ndarray,
    lower_bound: np.ndarray | float,
    upper_bound: np.ndarray | float,
    sigma: float = 0.1,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply Gaussian mutation and clip the result to the search bounds."""
    generator = rng if rng is not None else np.random.default_rng()
    mutated = position + generator.normal(0.0, sigma, size=position.shape)
    return np.clip(mutated, lower_bound, upper_bound)


def _copy_particle(particle: MutableMapping[str, Any]) -> dict[str, Any]:
    copied = dict(particle)
    for key in ("position", "velocity", "best_position"):
        value = copied.get(key)
        if value is not None:
            copied[key] = np.array(value, copy=True)
    return copied


def _evaluate(
    cost_function: Callable[[dict[str, Any], dict[str, Any]], MutableMapping[str, Any]],
    particle: dict[str, Any],
    problem: dict[str, Any],
) -> dict[str, Any]:
    evaluated = cost_function(particle, problem)
    if not isinstance(evaluated, MutableMapping):
        raise TypeError("CostFunction must return a particle dictionary.")
    if "cost" not in evaluated:
        raise KeyError("CostFunction must set particle['cost'].")
    evaluated["cost"] = float(evaluated["cost"])
    if np.isnan(evaluated["cost"]):
        evaluated["cost"] = float("inf")
    return dict(evaluated)


def MA(
    problem: dict[str, Any],
    IterPrint: int | None,
    MaxIter: int,
    MaxFuncEvals: int,
    curtrial: Any,
    initialpop: Sequence[dict[str, Any]],
    mPopSize: int,
    fPopSize: int,
    a1: float = 1.0,
    a2: float = 1.5,
    a3: float = 1.5,
    beta: float = 2.0,
    dance: float = 5.0,
    fl: float = 1.0,
    dance_damp: float = 0.8,
    fl_damp: float = 0.99,
    nc: int = 10,
    gmax: float = 0.8,
    gmin: float = 0.8,
    gamma: float = 0.4,
    *,
    early_stop_patience: int | None = None,
    early_stop_tol: float = 1e-12,
    history: MutableMapping[str, list[Any]] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[str, np.ndarray, float, float]:
    """Run the Mayfly Algorithm and return its best position and cost.

    ``problem`` must contain ``VarMin``, ``VarMax``, and ``CostFunction``. The
    cost function receives ``(particle, problem)`` and returns the particle
    with its ``cost`` set. ``initialpop`` must have at least ``mPopSize +
    fPopSize`` dictionaries, each with a ``position`` array.

    The optional ``history`` mapping receives per-iteration ``iteration``,
    ``best_position``, and ``best_cost`` lists. ``early_stop_patience`` can be
    set to stop after that many iterations without a meaningful improvement.
    The return tuple is ``(name, best_position, best_cost, elapsed_seconds)``.
    ``nc`` and ``gamma`` are accepted for compatibility with the notebook
    implementation; the mating helpers are available separately.
    """
    del nc, gamma  # Retained in the signature for notebook-call compatibility.
    if "CostFunction" not in problem:
        raise KeyError("problem must contain 'CostFunction'.")
    if "VarMin" not in problem or "VarMax" not in problem:
        raise KeyError("problem must contain 'VarMin' and 'VarMax'.")
    if mPopSize < 1 or fPopSize < 1:
        raise ValueError("Male and female population sizes must both be positive.")
    if len(initialpop) < mPopSize + fPopSize:
        raise ValueError("initialpop must contain both populations.")
    if MaxIter < 0 or MaxFuncEvals < mPopSize + fPopSize:
        raise ValueError("The evaluation budget must cover the initial population.")
    if early_stop_patience is not None and early_stop_patience < 1:
        raise ValueError("early_stop_patience must be positive or None.")

    generator = rng if rng is not None else np.random.default_rng()
    lower = np.asarray(problem["VarMin"], dtype=float)
    upper = np.asarray(problem["VarMax"], dtype=float)
    first_position = np.asarray(initialpop[0]["position"], dtype=float)
    try:
        position_shape = np.broadcast_shapes(first_position.shape, lower.shape, upper.shape)
        lower = np.broadcast_to(lower, position_shape)
        upper = np.broadcast_to(upper, position_shape)
    except ValueError as error:
        raise ValueError("Bounds must be broadcastable to the initial position shape.") from error
    if np.any(lower > upper):
        raise ValueError("Every VarMin value must be less than or equal to VarMax.")
    cost_function = problem["CostFunction"]
    velocity_max: np.ndarray | float = 0.1 * (upper - lower)
    velocity_min: np.ndarray | float = -velocity_max
    gravity = float(gmax)
    dance_strength = float(dance)
    flight_strength = float(fl)
    function_evaluations = 0
    iteration = 0
    started_at = time.perf_counter()

    def make_particle(index: int) -> dict[str, Any]:
        position = np.asarray(initialpop[index]["position"], dtype=float).copy()
        try:
            position = np.broadcast_to(position, position_shape).copy()
        except ValueError as error:
            raise ValueError("All initial positions must match the search dimensions.") from error
        if np.any(position < lower) or np.any(position > upper):
            position = np.clip(position, lower, upper)
        particle = {"position": position, "velocity": np.zeros_like(position)}
        return _evaluate(cost_function, particle, problem)

    males: list[dict[str, Any]] = []
    females: list[dict[str, Any]] = []
    best: dict[str, Any] = {"position": None, "cost": float("inf")}

    for index in range(mPopSize):
        male = make_particle(index)
        male["best_position"] = np.array(male["position"], copy=True)
        male["best_cost"] = male["cost"]
        males.append(male)
        function_evaluations += 1
        if best["position"] is None or male["cost"] < best["cost"]:
            best = _copy_particle(male)

    for index in range(fPopSize):
        female = make_particle(index + mPopSize)
        females.append(female)
        function_evaluations += 1
        if best["position"] is None or female["cost"] < best["cost"]:
            best = _copy_particle(female)

    stagnant_iterations = 0
    last_best_cost = best["cost"]
    while iteration < MaxIter and function_evaluations < MaxFuncEvals:
        iteration += 1

        for female_index, female in enumerate(females):
            if function_evaluations >= MaxFuncEvals:
                break
            matched_male = males[female_index % mPopSize]
            if matched_male["cost"] < female["cost"]:
                distance = np.abs(matched_male["position"] - female["position"])
                attraction = a3 * np.exp(-beta * distance**2) * (
                    matched_male["position"] - female["position"]
                )
                female["velocity"] = gravity * female["velocity"] + attraction
            else:
                random_flight = generator.uniform(-1.0, 1.0, size=female["position"].shape)
                female["velocity"] = gravity * female["velocity"] + flight_strength * random_flight
            female["velocity"] = np.clip(female["velocity"], velocity_min, velocity_max)
            female["position"] = np.clip(
                female["position"] + female["velocity"], lower, upper
            )
            female = _evaluate(cost_function, female, problem)
            females[female_index] = female
            function_evaluations += 1
            if female["cost"] < best["cost"]:
                best = _copy_particle(female)

        for male in males:
            if function_evaluations >= MaxFuncEvals:
                break
            if male["cost"] > best["cost"]:
                personal_distance = np.abs(male["best_position"] - male["position"])
                global_distance = np.abs(best["position"] - male["position"])
                personal_attraction = a1 * np.exp(-beta * personal_distance**2) * (
                    male["best_position"] - male["position"]
                )
                global_attraction = a2 * np.exp(-beta * global_distance**2) * (
                    best["position"] - male["position"]
                )
                male["velocity"] = (
                    gravity * male["velocity"] + personal_attraction + global_attraction
                )
            else:
                male_dance = generator.uniform(-1.0, 1.0, size=male["position"].shape)
                male["velocity"] = gravity * male["velocity"] + dance_strength * male_dance
            male["velocity"] = np.clip(male["velocity"], velocity_min, velocity_max)
            male["position"] = np.clip(male["position"] + male["velocity"], lower, upper)
            male = _evaluate(cost_function, male, problem)
            function_evaluations += 1
            if male["cost"] < male["best_cost"]:
                male["best_position"] = np.array(male["position"], copy=True)
                male["best_cost"] = male["cost"]
            if male["cost"] < best["cost"]:
                best = _copy_particle(male)

        progress = min(function_evaluations / MaxFuncEvals, 1.0)
        gravity = gmax - (gmax - gmin) * progress
        dance_strength *= dance_damp
        flight_strength *= fl_damp

        if history is not None:
            history.setdefault("iteration", []).append(iteration)
            history.setdefault("best_position", []).append(
                np.array(best["position"], copy=True)
            )
            history.setdefault("best_cost", []).append(float(best["cost"]))

        if IterPrint is not None and IterPrint > 0 and iteration % IterPrint == 0:
            trial_label = f" | trial {curtrial}" if curtrial is not None else ""
            print(
                f"[MA] Iter {iteration} | Evals {function_evaluations}"
                f" | Best cost {best['cost']:.5f}{trial_label}"
            )

        if early_stop_patience is not None:
            if np.isclose(best["cost"], last_best_cost, atol=early_stop_tol, rtol=0.0):
                stagnant_iterations += 1
            else:
                last_best_cost = best["cost"]
                stagnant_iterations = 0
            if stagnant_iterations >= early_stop_patience:
                break

    elapsed = time.perf_counter() - started_at
    return "MA", np.array(best["position"], copy=True), float(best["cost"]), elapsed


__all__ = ["MA", "continuous_crossover", "continuous_mutation"]
