"""Cost declarations for methods and runners.

Every method declares how expensive it is so a user can choose a budget and
know what they are buying. Costs are coarse on purpose: they are planning
hints, not benchmark promises.
"""

from __future__ import annotations

from enum import StrEnum


class Cost(StrEnum):
    """Coarse cost class for a method."""

    CHEAP = "cheap"
    MODERATE = "moderate"
    EXPENSIVE = "expensive"


# Ordering used by budget filters.
_COST_ORDER: dict[Cost, int] = {
    Cost.CHEAP: 0,
    Cost.MODERATE: 1,
    Cost.EXPENSIVE: 2,
}


def within_budget(cost: Cost | str, budget: Cost | str) -> bool:
    """True when `cost` is at or below `budget`.

    Unknown costs are treated as expensive so they are never silently included.
    """
    try:
        cost_class = Cost(cost)
    except ValueError:
        return False
    try:
        budget_class = Cost(budget)
    except ValueError:
        return False
    return _COST_ORDER[cost_class] <= _COST_ORDER[budget_class]


def filter_by_budget(
    methods: list[tuple[str, Cost | str]], budget: Cost | str
) -> list[str]:
    """Return the method names that fit within a budget."""
    return [name for name, cost in methods if within_budget(cost, budget)]
