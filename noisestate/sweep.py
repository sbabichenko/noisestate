"""Parameter sweeps with warm starts, and JSON-ready results.

    from noisestate import sweep
    rows = sweep("examples/ch4_kyle_back.yaml", "eps", [0.2, 0.1, 0.05, 0.02])
    rows[0].result.summary(); rows[0].result.to_dict(); rows[0].seconds

Each point starts from the previous point's equilibrium (raw maps for the stationary engine,
action kernels for the spectral finite engine), which is what makes a slider in an interactive
front end cheap: after the first point, a step costs a few best responses.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Iterable, List, Optional, Union

import numpy as np

from .spec import Model
from .numerics import Numerics
from .past import Past
from .results import TriangleResult
from . import age_panels, engines
from .engines import default_start


#  The two horizon lengths a sweep can move.  They are separate parameters because they are
#  separate quantities: L is how far back a kernel is carried, T is when the game ends.
HORIZON_LENGTHS = ("horizon.window", "horizon.T")


def _load_dict(model: Union[str, dict, Model]) -> dict:
    if isinstance(model, dict):
        return copy.deepcopy(model)
    from .spec import as_model
    return as_model(model).to_dict()          # a path through load(): its name default and its relative past



def warm_start(prev) -> Optional[dict]:
    """The object the next solve should start from, for a previous result of the same engine."""
    if prev is None:
        return None
    if isinstance(prev, TriangleResult):
        c = prev.compiled
        return {a.name: np.stack([prev.world[c.block(u)] for u in a.controls]) for a in prev.model.agents}
    return prev.maps


@dataclass(frozen=True)
class SweepPoint:
    """One point of a sweep: the model at one parameter value, and what solving it there took.

    A CONTINUATION point, not a comparison scenario -- it carries the predictor and branch fields
    (`change`, `jump`) that only make sense along a path.  It shares CONVENTIONS with
    ScenarioResult, not identity: both are frozen dataclasses, both carry result / seconds /
    evaluations / converged under those names, and both expose to_dict().  Making them one type
    would merge two different objects; giving them different field names for the same thing would
    make a reader check which is which.
    """
    param: str
    value: float
    result: object
    seconds: float
    evaluations: int
    converged: bool
    change: Optional[float] = None      # strategy change from the previous point on the same grid
    jump: bool = False                  # that change far above the sweep's typical: a branch jump?

    def to_dict(self) -> dict:
        return {"param": self.param, "value": self.value, "seconds": self.seconds,
                "evaluations": self.evaluations, "converged": self.converged,
                "change": self.change, "jump": self.jump, "result": self.result.to_dict()}

    def __repr__(self) -> str:
        costs = ", ".join(f"{a}={c:.5g}" for a, c in list(self.result.costs.items())[:3])
        return (f"SweepPoint({self.param}={self.value:g}: {self.result.status}, {self.evaluations} evaluations, "
                f"{self.seconds:.1f}s; costs {costs}" + ("; possible branch jump" if self.jump else "") + ")")


class Sweep(list):
    """What sweep() returns: the list of SweepPoints it always was, with the columns a figure script wants.
        sw.values                    the parameter values, an array
        sw.costs["player1"]          that agent's cost at each value, an array
        sw.converged / sw.results    per point
        print(sw.table())            one row per point"""

    @property
    def param(self) -> Optional[str]:
        return self[0].param if self else None

    @property
    def values(self) -> np.ndarray:
        return np.array([p.value for p in self], dtype=float)

    @property
    def results(self) -> list:
        return [p.result for p in self]

    @property
    def converged(self) -> np.ndarray:
        return np.array([p.converged for p in self], dtype=bool)

    @property
    def costs(self) -> dict:
        agents = list(self[0].result.costs) if self else []
        return {a: np.array([p.result.costs.get(a, np.nan) for p in self], dtype=float) for a in agents}

    @property
    def residuals(self) -> np.ndarray:
        return np.array([p.result.residual for p in self], dtype=float)

    @property
    def entropic_costs(self) -> dict:
        agents = list(self[0].result.entropic_costs) if (self and getattr(self[0].result, "entropic_costs", None)) else []
        return {a: np.array([p.result.entropic_costs.get(a, np.nan) for p in self], dtype=float) for a in agents}

    def to_dict(self) -> list:
        return [p.to_dict() for p in self]

    def save(self, path) -> None:
        """Write the sweep points as JSON (the format `noisestate plot-sweep` reads)."""
        import json, os
        with open(os.fspath(path), "w") as fh:
            json.dump(self.to_dict(), fh)

    def plot(self, path=None):
        """Plot costs, residuals, strategy changes and runtime across the sweep; saves when `path` is given."""
        import os
        from .plotting import plot_sweep_payload
        return plot_sweep_payload(self.to_dict(), None if path is None else os.fspath(path))

    def table(self) -> str:
        """One row per point: the value, the status, the evaluations and seconds, each agent's cost, a jump flag."""
        agents = list(self.costs)
        head = [self.param or "value", "status", "evals", "seconds"] + agents
        rows = [[f"{p.value:g}", p.result.status, str(p.evaluations), f"{p.seconds:.2f}"]
                + [f"{p.result.costs.get(a, float('nan')):.6g}" for a in agents] + (["jump?"] if p.jump else []) for p in self]
        width = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
        fmt = lambda r: "  ".join(c.rjust(w) for c, w in zip(r, width)) + ("  " + r[-1] if len(r) > len(head) else "")
        return "\n".join([fmt(head)] + [fmt(r) for r in rows])

    def __repr__(self) -> str:
        if not self:
            return "Sweep([])"
        bad = int((~self.converged).sum())
        return (f"<Sweep {self.param} over {len(self)} values [{self.values[0]:g} .. {self.values[-1]:g}]: "
                + (f"{bad} not converged" if bad else "all converged")
                + (f", {sum(p.jump for p in self)} possible branch jump(s)" if any(p.jump for p in self) else "") + ">")


def sweep(model: Union[str, dict, Model], param: str, values: Iterable[float], numerics=None, *, past=None,
          continuation=None, verbose: bool = False, **options) -> "Sweep":
    """Solve the model at each value of `param` (a key of `params`, or "horizon.window" / "horizon.T": the
    stationary model, the horizon T of a finite one or of a transition, which then warm-starts each point from
    the previous maps read on the new grid, the stationary maps beyond it), warm-starting each point from
    the linear extrapolation of the last two equilibria in the parameter (a secant predictor;
    markedly more robust at hard points such as a small trading cost).  The options are solve()'s: numerics
    (a Numerics or a dict of its fields, or its fields given directly, nodes=12) is laid over the model's own
    at every point; past and continuation go to each point's engine; the rest (max_evaluations, deadline,
    progress, diagnostics, start_policy) to each point's solve.  A point stopped at a bound is a row with
    converged False, and the sweep goes on.
    Returns a Sweep: the list of SweepPoints (param, value, result, seconds, evaluations, converged, change, jump)
    in the given order, with .values, .costs[agent], .converged, .results and .table(); "change" is the relative change of the strategy from the previous point on the same grid
    (the raw maps; the action kernels on the finite spectral engine)
    and "jump" flags a change more than five times the sweep's median (a possible branch jump).  A transition
    model's past is solved once and shared by every point (past= gives it); its continuation, the new model's
    stationary equilibrium, is solved at each point."""
    base = _load_dict(model)
    param = getattr(param, "name", param)
    if param not in HORIZON_LENGTHS and param not in (base.get("params") or {}):
        from .names import nearest
        params_list = sorted((base.get("params") or {}))
        hint = nearest(str(param), params_list + list(HORIZON_LENGTHS))
        did = f"; did you mean {hint!r}?" if hint else ""
        raise ValueError(f"{param!r} is not a parameter of the model{did} (params: {params_list}; "
                         "'horizon.window' sweeps the lag window L, 'horizon.T' the terminal time)")
    grid = {k: options.pop(k) for k in list(options) if k in Numerics.field_names()}
    if grid:
        numerics = Numerics.of(numerics).merged(Numerics.of(grid))      # sweep(..., nodes=12), as in solve()
    if (base.get("horizon") or {}).get("kind") == "transition" and past is None:
        past = Past.from_block(Model.from_dict(base).horizon.past)      # the past solved once for every point
    solver_kw = {k: v for k, v in (("past", past), ("continuation", continuation)) if v is not None}
    built: List[dict] = []
    prev = prev2 = None
    chosen = None                                   # the automatic grid of the first point (age_panels), kept for the rest
    values = list(values)
    for i, v in enumerate(values):
        try:
            d = copy.deepcopy(base)
            if param in HORIZON_LENGTHS:
                d.setdefault("horizon", {})[param.split(".", 1)[1]] = float(v)
            else:
                d.setdefault("params", {})[param] = float(v)
            m = Model.from_dict(d)
            if not solver_kw and age_panels.eligible(m, numerics) and (chosen is None or param in HORIZON_LENGTHS):
                # no grid given: the first point's age panels chosen automatically (age_panels.py) and kept for the
                # rest, one grid for the warm starts along the sweep (a sweep over the window chooses at every point)
                t0 = time.time()
                kw = {**Numerics.of(numerics).solve_kw(), **options}
                res = age_panels.solve(m, Numerics.of(numerics), None, kw.pop("start_policy", None), kw,
                                       kw.pop("diagnostics", True), build=lambda mm, nn: engines._build(mm, nn))
                chosen = Numerics(breakpoints=res.panels["breakpoints"], nodes=res.panels["nodes"])
                built.append(dict(param=param, value=float(v), result=res, seconds=time.time() - t0,
                                  evaluations=int(res.evaluations), converged=bool(res.converged), change=None))
                if verbose:
                    print(f"{param} = {v:g}: {'ok' if res.converged else 'NOT converged'} in {res.evaluations} evaluations, "
                          f"{time.time()-t0:.1f}s (age panels: N = {res.compiled.N})", flush=True)
                prev2, prev = prev, res
                continue
            S, num = engines._build(m, numerics if chosen is None else Numerics.of(numerics).merged(chosen), **solver_kw)
            t0 = time.time()
            start_from = None
            if prev is not None and not S.same_grid(prev.compiled) and hasattr(S, "warm_maps_from"):
                start_from = S.warm_maps_from(prev)                    # another grid of the same model (a sweep over T)
            if prev is not None and S.same_grid(prev.compiled):
                w1 = warm_start(prev)
                if prev2 is not None and S.same_grid(prev2.compiled):
                    w0 = warm_start(prev2); e1, e0 = built[-1]["value"], built[-2]["value"]
                    if abs(e1 - e0) > 0:
                        start_from = {k: w1[k] + (w1[k] - w0[k]) * (float(v) - e1) / (e1 - e0) for k in w1}
                if start_from is None:
                    start_from = w1
            kw = {**num.solve_kw(), **options}
            if start_from is None:
                kw["start_policy"] = default_start(S, kw.get("start_policy"))
            res = S.solve(start_from=start_from, **kw)
            change = None
            if prev is not None and S.same_grid(prev.compiled):
                a1, a0 = warm_start(res), warm_start(prev)
                num = max(np.abs(a1[k] - a0[k]).max() for k in a1); den = max(max(np.abs(a0[k]).max() for k in a0), 1e-12)
                change = float(num / den)
            built.append(dict(param=param, value=float(v), result=res, seconds=time.time() - t0,
                              evaluations=int(res.evaluations), converged=bool(res.converged), change=change))
            if verbose:
                print(f"{param} = {v:g}: {'ok' if res.converged else 'NOT converged'} in {res.evaluations} evaluations, {time.time()-t0:.1f}s", flush=True)
            prev2, prev = prev, res
        except Exception as exc:
            # a point that raises (a model its value makes invalid, a singular best response, a risk breakdown) ends the sweep
            # as before, but no longer silently discards the points before it or leaves the value to be guessed
            exc.partial = _rows(built, param, False)
            note = (f"sweep: at {param} = {v}, point {i + 1} of {len(values)}; the {len(built)} point(s) before it "
                    "solved and are on this exception's .partial (a Sweep)")
            if hasattr(exc, "add_note"):
                exc.add_note(note)
            else:
                exc.__notes__ = [*getattr(exc, "__notes__", ()), note]
            raise
    return _rows(built, param, verbose)


def _rows(built: List[dict], param: str, verbose: bool) -> "Sweep":
    """The Sweep of the solved points, with each point's jump flag against the sweep's median change."""
    # continuity: a point whose change from its predecessor is far above the sweep's typical change is a
    # candidate branch jump (the change per point, not per unit of parameter: a geometric sweep moves
    # the same amount per point).  It is computed BEFORE the points are built: a SweepPoint is frozen,
    # so a field cannot be patched in afterwards, which is what the mutable rows used to do.
    changes = [b["change"] for b in built if b["change"] is not None]
    med = float(np.median(changes)) if changes else 0.0
    rows = [SweepPoint(**b, jump=bool(b["change"] is not None and med > 0 and b["change"] > 5 * med))
            for b in built]
    if verbose:
        for r in rows:
            if r.jump:
                print(f"  {param} = {r.value:g}: change {r.change:.2g} against a typical {med:.2g}: possible branch jump", flush=True)
    return Sweep(rows)
