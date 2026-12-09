"""Named comparisons of related models, kept separate from solver internals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Mapping, Optional


from .numerics import Numerics
from .results import Result
from .spec import Model


@dataclass(frozen=True)
class ScenarioResult:
    """One scenario of a comparison: a named model, its result, and its cost against the baseline.

    A COMPARISON scenario, not a continuation point -- it carries baseline-relative costs, which
    only mean anything against a named baseline, and it has no predictor or branch fields because
    the scenarios are solved independently rather than along a path.  It shares CONVENTIONS with
    SweepPoint, not identity: both are frozen dataclasses, both carry result / seconds /
    evaluations / converged under those names, and both expose to_dict().
    """
    name: str
    model: Model
    result: Result
    baseline_costs: Mapping[str, float]
    adjustment: float = 0.5

    #  the fields shared with SweepPoint, read from the result rather than stored twice
    @property
    def seconds(self) -> float:
        return float(self.result.seconds)

    @property
    def evaluations(self) -> int:
        return int(self.result.evaluations)

    @property
    def converged(self) -> bool:
        return bool(self.result.converged)

    @property
    def total_cost(self) -> float:
        return float(sum(self.result.costs.values()))

    @property
    def total_change(self) -> float:
        return self.total_cost - float(sum(self.baseline_costs.values()))

    @property
    def total_change_fraction(self) -> float:
        base = float(sum(self.baseline_costs.values()))
        return self.total_change / base if base else float("nan")

    @property
    def cost_changes(self) -> Dict[str, dict]:
        out = {}
        for agent, value in self.result.costs.items():
            base = float(self.baseline_costs[agent])
            out[agent] = {"value": float(value), "change": float(value - base),
                          "change_fraction": float((value - base) / max(abs(base), 1e-300))}
        return out

    @property
    def dynamics(self) -> Optional[dict]:
        """The response dynamics of this scenario, or None when stability() was not run.

        The classification is gated at the source (Result.stability): it appears only for a
        VERIFIED equilibrium, and the evidence -- the residual, its norm and tolerance, and the
        reasons when unverified -- travels with it.  This property no longer decides anything; it
        reports.  It used to compute a classification for any scenario, including one that never
        converged, and to drop the fixed_point_residual that would have revealed it.
        """
        rep = getattr(self.result, "stability_report", None)
        return None if rep is None else rep.to_dict()

    def to_dict(self, *, include_result: bool = True) -> dict:
        #  `converged` is read from the result rather than from the "solve" diagnostic category:
        #  the attribute is always there, while the check is absent when the solve ran with
        #  diagnostics off.
        out = {"name": self.name, "total_cost": self.total_cost, "total_change": self.total_change,
               "total_change_fraction": self.total_change_fraction, "costs": self.cost_changes,
               "converged": self.converged, "seconds": self.seconds, "evaluations": self.evaluations,
               "assessment": self.result.diagnostics.assess().to_dict(),
               "dynamics": self.dynamics}
        if include_result:
            out["result"] = self.result.to_dict()
        return out


    def __repr__(self) -> str:
        st = "ok" if self.converged else "not converged"
        return f"<ScenarioResult {self.name!r}: total_cost={self.total_cost:.6g}, {st}, {self.evaluations} evals>"


class ComparisonResult:
    """Results for named scenarios with changes measured against one baseline."""

    def __init__(self, cases: Mapping[str, tuple], baseline: str, adjustment: float):
        self.baseline = baseline
        base_costs = cases[baseline][1].costs
        self.cases = {name: ScenarioResult(name, model, result, base_costs, adjustment)
                      for name, (model, result) in cases.items()}

    def __getitem__(self, name: str) -> ScenarioResult:
        return self.cases[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.cases)

    def __len__(self) -> int:
        return len(self.cases)

    def to_dict(self, *, include_results: bool = True) -> dict:
        return {"baseline": self.baseline,
                "scenarios": [case.to_dict(include_result=include_results) for case in self.cases.values()]}

    HEAD = ("scenario", "total cost", "vs baseline", "solve", "assessment", "full response")
    ALIGN = "<>><<<"           # the name left, the two numbers right, the verdicts left

    @staticmethod
    def _response(dyn) -> str:
        """The response column.  A classification only exists for a VERIFIED equilibrium, so the
        column distinguishes three things a single word used to conflate: not run at all, run but
        the point is not established as an equilibrium, and the actual classification."""
        if dyn is None:
            return "not checked"
        if not dyn["verified"]:
            return "not verified"
        return dyn["full_response"]

    def summary(self, policy=None) -> str:
        """The comparison as a table: cost, change against the baseline, and the verdicts apart.

        The assessment column names the first blocking check rather than collapsing the checks to
        a word: "unsupported: resolution" and "failed: resolution" call for different actions, and
        a single verdict word cannot say which happened.  Response dynamics are a column of their
        own -- an unstable best response is usually the finding, not a fault in the numbers.
        """
        from .diagnostics import Policy
        policy = policy or Policy.PUBLICATION
        rows = []
        for name, case in self.cases.items():
            data = case.to_dict(include_result=False)
            verdict = case.result.diagnostics.assess(policy)
            assessed = ("ok" if verdict.accepted
                        else f"{verdict.blocking[0].status}: {verdict.blocking[0].check}")
            rows.append((name, f"{case.total_cost:.5f}",
                         "baseline" if name == self.baseline else f"{case.total_change_fraction:+.2%}",
                         "ok" if data["converged"] else "failed", assessed,
                         self._response(data["dynamics"])))
        width = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
                 for i, h in enumerate(self.HEAD)]
        def line(cells):
            return "  ".join(f"{c:{self.ALIGN[i]}{width[i]}}" for i, c in enumerate(cells)).rstrip()
        return "\n".join([line(self.HEAD)] + [line(r) for r in rows])

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()


def compare(models: Mapping[str, object], *, baseline: Optional[str] = None, numerics=None,
            stability: bool = False, adjustment: float = 0.5, **options) -> ComparisonResult:
    """Solve named models independently and compare their costs with one baseline.  The other keywords are
    solve()'s options (numerics fields such as nodes=12 among them), used for every scenario.

    Scenarios must have the same agents, horizon kind, discount, window and cost
    convention.  ``stability=True`` adds the response-dynamics classification;
    ``adjustment`` is the fraction of each best response applied in the damped
    counterfactual.
    """
    from . import as_model, solve

    if not isinstance(models, Mapping) or not models:
        raise ValueError("compare(): models must be a non-empty mapping of scenario names to models")
    names = list(models)
    if any(not isinstance(n, str) or not n for n in names):
        raise ValueError("compare(): every scenario name must be a non-empty string")
    baseline = names[0] if baseline is None else baseline
    if baseline not in models:
        raise ValueError(f"compare(): baseline {baseline!r} is not a scenario; choose from {names}")
    if not 0 < adjustment <= 1:
        raise ValueError("compare(): adjustment must be in (0, 1]")

    prepared = {name: as_model(value) for name, value in models.items()}
    first = prepared[baseline]
    signature = (tuple(a.name for a in first.agents), first.horizon.kind,
                 float(first.horizon.discount), first.horizon.window, first.horizon.T)
    for name, model in prepared.items():
        here = (tuple(a.name for a in model.agents), model.horizon.kind,
                float(model.horizon.discount), model.horizon.window, model.horizon.T)
        if here != signature:
            fields_ = ("agents", "horizon kind", "discount", "window", "T")
            diffs = [f"{lbl} ({a!r} vs {b!r})" for lbl, a, b in zip(fields_, signature, here) if a != b]
            raise ValueError(f"compare(): scenario {name!r} is incompatible with baseline {baseline!r}: "
                             + ", ".join(diffs) + " differ")

    solved = {}
    expected_cost_kind = None
    for name, model in prepared.items():
        result = solve(model, Numerics.of(numerics), **options)
        if expected_cost_kind is None:
            expected_cost_kind = result.cost_kind
        elif result.cost_kind != expected_cost_kind:
            raise ValueError(f"compare(): scenario {name!r} has incompatible cost convention {result.cost_kind!r}")
        if stability:
            result.stability(adjustment=adjustment)
        solved[name] = (model, result)
    return ComparisonResult(solved, baseline, adjustment)
