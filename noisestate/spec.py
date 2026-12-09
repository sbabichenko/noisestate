"""Model specification: the game as data.

A model is a finite set of Brownian shocks, linear state dynamics, algebraic
definitions, and agents.  Each agent has controls, signal rows (noisy linear
observations of states and of other agents' controls, possibly delayed), and a
quadratic flow loss.  Every coefficient may be a number or a string evaluated
against the model's parameters.

Atoms.  A quantity at a lag is written ``name@tau``: ``P@0.5`` is the control P
half a unit of time ago, ``P@-0.5`` is P half a unit ahead (a lead), ``P`` is
P now.  ``name`` may be a state, a control, or a definition.

Losses.  ``loss`` is a list of terms ``[coef, a, b]`` (quadratic) or
``[coef, a]`` (linear); the flow loss is their sum and the agent minimises
E int e^{-rho t} loss_t dt (rho = 0 is average cost).  A target theta on X is
the terms of (X - theta)^2 less its constant: ``[1, X, X], [-2*theta, X]``.

Means.  Linear loss terms, a constant in a state's drift (the key ``const``:
``drift: {X: -a, D: 1.0, const: 0.3}``) and, on a finite horizon, a state's
``initial`` value (``X: {drift: ..., noise: ..., initial: 1.0}``; zero by
default, and not allowed in a stationary model) move the means of the states
and controls, deterministic and common knowledge; the kernels do not depend
on them.  The stationary engine solves the means as constants and the finite
engines as paths on [0, T] (res.means, res.cost_parts).
"""
from __future__ import annotations

import copy
import os

import ast
import functools
import math
import re
import warnings

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple, Union

Number = Union[int, float, str]
Atom = Tuple[str, float]          # (primary name, lag); lag > 0 past, < 0 future
Expr = Dict[Atom, float]          # linear combination of primary atoms
CONST = "const"                   # the key of a constant in a state's drift (a quantity may not carry this name)


_ATOM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:@\s*([-+]?[0-9.eE+-]+|[A-Za-z_][A-Za-z0-9_]*))?\s*$")


@functools.lru_cache(maxsize=65536)
def _atom_parts(s: str):
    """(name, lag string or None) of an atom string, or None when it is not one: the regular expression once per string."""
    m = _ATOM_RE.match(s)
    return (m.group(1), m.group(2)) if m else None


def parse_atom(s: str, params: Dict[str, float]) -> Atom:
    parts = _atom_parts(s) if isinstance(s, str) else _ATOM_RE.match(s)        # (a non-string raises re's TypeError, as before)
    if parts is None:
        raise ValueError(f"bad atom {s!r}; expected 'name' or 'name@lag'")
    name, lag = parts
    if lag is None:
        return (name, 0.0)
    try:
        return (name, float(lag))
    except ValueError:
        if lag in params:
            return (name, float(params[lag]))
        raise ValueError(f"unknown lag parameter {lag!r} in atom {s!r}")


_FUNCS = {"sqrt": math.sqrt, "exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos,
          "tanh": math.tanh, "abs": abs, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
_UNOPS = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def safe_eval(expr: str, params: Dict[str, float]) -> float:
    """Evaluate an arithmetic expression over the parameters: numbers, + - * / **, unary signs,
    the functions sqrt exp log sin cos tanh abs min max, and the constants pi and e.  Anything
    else (attribute access, subscripts, names that are not parameters, calls to other functions)
    is rejected, so model files from untrusted sources cannot run code."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"cannot parse coefficient {expr!r}: {exc.msg}") from None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in params:
                return float(params[node.id])
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise ValueError(f"unknown parameter {node.id!r} in coefficient {expr!r}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return float(_FUNCS[node.func.id](*[ev(a) for a in node.args]))
        raise ValueError(f"unsupported expression in coefficient {expr!r}: {ast.dump(node)[:60]}")
    # the arithmetic's own failures are the coefficient's, named with it: they reached the caller as a bare
    # ZeroDivisionError, OverflowError or "math domain error", and a negative base to a fractional power as a complex
    try:
        value = ev(tree)
    except (ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"cannot evaluate coefficient {expr!r} at the parameters: {exc}") from None
    except ValueError as exc:
        if "math domain error" not in str(exc):
            raise
        raise ValueError(f"cannot evaluate coefficient {expr!r} at the parameters: a function outside its domain "
                         "(sqrt or log of a negative number, log of 0)") from None
    if isinstance(value, complex):
        raise ValueError(f"cannot evaluate coefficient {expr!r} at the parameters: a negative number to a fractional "
                         "power is not real")
    return float(value)


def eval_coef(c: Number, params: Dict[str, float]) -> float:
    if isinstance(c, bool):
        raise ValueError(f"coefficient must be a number or an expression, got {c!r}")
    if isinstance(c, (int, float)):
        return float(c)
    return safe_eval(str(c), params)


def parse_expr(spec, params: Dict[str, float]) -> Dict[str, float]:
    """A linear expression as {atom string: coef}; accepts a dict or a list of [coef, atom]."""
    out: Dict[str, float] = {}
    if spec is None:
        return out
    if isinstance(spec, dict):
        items = [(k, v) for k, v in spec.items()]
    else:
        items = [(a, c) for c, a in spec]
    for atom, coef in items:
        out[atom] = out.get(atom, 0.0) + eval_coef(coef, params)
    return out


def eval_params(pdict) -> Dict[str, float]:
    """The params block's values, in order: a parameter may be a number or an expression in earlier ones.  Shared by the
    grammar (Model.from_dict) and the equations form, which built its Params from the raw values and so refused an
    expression parameter ("the value must be a number") that the same file in the grammar accepted."""
    params: Dict[str, float] = {}
    pdict = pdict or {}
    if not isinstance(pdict, dict):
        raise ValueError("params must be a mapping of name to number or expression")
    for k, v in pdict.items():                                # a parameter may be an expression in earlier ones
        try:
            params[k] = eval_coef(v, params)
        except ValueError as exc:
            later = [n for n in pdict if n not in params and n != k and f"'{n}'" in str(exc)]
            if later:
                raise ValueError(f"parameter {k!r} uses {later[0]!r}, which is defined after it; parameters are "
                                 "evaluated in order, so move it up") from None
            raise
    return params


class _Recording(dict):
    """A parameter dict that remembers which keys were looked up."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.used = set()

    def __getitem__(self, k):
        self.used.add(k); return super().__getitem__(k)

    def __contains__(self, k):
        if super().__contains__(k):
            self.used.add(k)
        return super().__contains__(k)


@dataclass
class State:
    name: str
    drift: Dict[str, float] = field(default_factory=dict)   # linear in atoms (states, controls, defs, lags)
    noise: Dict[str, float] = field(default_factory=dict)   # channel -> loading (sigma row)
    initial: Optional[float] = None                         # value at t = 0 (finite horizon; it moves the means only); None: not
                                                            # given (zero, or with a past the past's constant mean)


@dataclass
class Definition:
    name: str
    expr: Dict[str, float]


@dataclass
class SignalRow:
    name: str
    drift: Dict[str, float] = field(default_factory=dict)
    noise: Dict[str, float] = field(default_factory=dict)   # channel -> loading (E row)
    delay: float = 0.0                                      # observed with this delay
    level: str = ""                                         # a level row: the path of this quantity, seen exactly and
                                                            # filtered (its increments are the row: drift the kernel's
                                                            # rate of change, noise its jump at age 0, both equilibrium)


@dataclass
class Agent:
    name: str
    controls: List[str]
    signals: List[SignalRow]
    loss: List[list]                  # [[coef, a, b], [coef, a], ...] with atoms as strings
    myopic: bool = False              # competitive: ignore continuation effects of own action
    constant: float = 0.0             # the loss's constant: moves no strategy, but is part of the cost
    terminal: List[list] = field(default_factory=list)   # the loss at T (finite horizon): [[coef, a, b], [coef, a]], states only
    terminal_constant: float = 0.0    # the terminal loss's constant
    monitors: List[str] = field(default_factory=list)   # the agents whose deviations this one is privy to (Chapter 6's j |> i)
    instant: List[str] = field(default_factory=list)    # other agents' controls whose current level this one sees and reacts to at once
    risk_aversion: float = 0.0        # theta >= 0: minimise theta^-1 log E exp(theta C), C the realised cost (CARA); 0 is E C
    integrals: List[list] = field(default_factory=list)  # [[coef, a, shock]]: coef int e^{-rho t} a dW_shock in the realised cost (mean zero)


@dataclass
class Horizon:
    """The horizon block: the economics of time (kind, discount, window or T, a transition's past and
    continuation).  How the model is solved is Model.numerics, apart from it."""
    kind: str = "stationary"          # "stationary" | "finite" (a finite horizon) | "transition"
    discount: float = 0.0
    #  TWO DISTINCT QUANTITIES, never aliased.  Before 0.8 one `window` field held both, and the
    #  comment on it read "L for stationary; T for finite and transition" -- so a transition's own
    #  lag window had nowhere to live and was exiled to the nested `stationary` block.
    window: Optional[float] = None    # L, the lag-truncation length: stationary only (a transition's is its past's)
    T: Optional[float] = None         # the terminal time: finite and transition
    # kind "transition" only: the past ({"model": a path or an inline stationary model dict, "initial": [shocks]})
    # and the continuation ("stationary", the default, or "end"; on the past's window)
    past: Optional[dict] = None
    continuation: Optional[str] = None
    settle: Optional[float] = None    # kind "transition" only: in place of T, the settle tolerance the horizon T is found for (a march in T)

    @property
    def extent_known(self) -> bool:
        """Whether the primary axis has a length yet.

        False for exactly one thing: a transition given `settle` instead of T, whose terminal time
        the march finds.  The extent-dependent checks (lags, leads, unit_range, breakpoints) are
        deferred there rather than run against a stand-in -- the march builds a real model at each
        T, and each of those is validated.
        """
        return self.window is not None if self.kind == "stationary" else self.T is not None

    @property
    def extent(self) -> float:
        """The length of the PRIMARY COMPUTATIONAL AXIS: T for a finite horizon or a transition,
        the lag window L for a stationary model.

        A derived quantity, not a third field and not an alias: it SELECTS whichever of T and
        window a given operation needs.  Grid construction, breakpoints and unit_range want this;
        a transition's continuation wants `window` and must never take extent, which there is T.
        """
        if self.kind == "stationary":
            return float(self.window)
        if self.T is not None:
            return float(self.T)
        raise ValueError("this transition has no terminal time T: its extent is not determined until the settle "
                         "march sets T")



def _file_dumper():
    """A SafeDumper that writes a list of plain values and a map of numbers on one line (shocks: [w0, w1],
    params: {p1: 3.0}), and everything else in block style."""
    import yaml

    class D(yaml.SafeDumper):
        pass

    def seq(dumper, data):
        flow = bool(data) and not any(isinstance(v, (dict, list)) for v in data)
        return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)

    def mapping(dumper, data):
        flow = bool(data) and all(isinstance(v, (int, float)) for v in data.values())
        return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=flow)
    D.add_representer(list, seq)
    D.add_representer(dict, mapping)
    return D


@dataclass(init=False)
class Model:
    """The game as data.  Built from its equations in Python (`ns.Game(...)` with State, Control, Signal, Agent and
    Param objects), from a file (`ns.load`), or from its dict (`Model.from_dict`, either form).  Every route compiles to the same fields,
    the file's structure: shocks, states, agents, horizon, definitions, ties, params; `to_dict()` is the file."""
    name: str
    shocks: List[str]
    states: List[State]
    agents: List[Agent]
    horizon: Horizon
    definitions: List[Definition] = field(default_factory=list)
    ties: List[List[str]] = field(default_factory=list)      # groups of agents sharing one strategy
    params: Dict[str, float] = field(default_factory=dict)
    numerics: object = None                                   # a Numerics: how the model is solved (the fields given; nodes 16 when solved unless given)
    source: Optional[dict] = field(default=None, repr=False)  # the file structure with its expressions, if built from one

    def __init__(self, *args, **kwargs):
        raise TypeError("a Model is built by ns.Game(states, agents, T=... or window=...) from the Python form's "
                        "objects, by ns.load(path) from a file, or by Model.from_dict(d)")

    def _set_fields(self, name, shocks, states, agents, horizon, definitions, ties, params, source, numerics=None):
        from .numerics import Numerics
        self.name = name; self.shocks = list(shocks or []); self.states = list(states or []); self.agents = list(agents or [])
        self.horizon = horizon if horizon is not None else Horizon()
        self.definitions = list(definitions or []); self.ties = list(ties or [])
        self.params = params if params is not None else {}
        self.numerics = Numerics.of(numerics)                 # a field not given is None: the solve's default (Numerics.resolved)
        self.source = source

    @classmethod
    def _of_fields(cls, name: str = "model", shocks=None, states=None, agents=None, horizon=None, definitions=None,
                   ties=None, params=None, source=None, numerics=None) -> "Model":
        """A Model from the file structure's objects (spec.State, spec.Agent, Horizon, ...): from_dict's constructor."""
        m = object.__new__(cls)
        m._set_fields(name, shocks, states, agents, horizon, definitions, ties, params, source, numerics)
        return m

    def __repr__(self) -> str:
        """One line: the name, the horizon with its own lengths, and what the model holds.

        The generated dataclass repr expands every state, agent, signal row and loss term, which is
        the whole model file on one line in a notebook.  describe() is the readable long form and
        to_dict() the exact one; this is for the cell that just names a model.
        """
        hz = self.horizon
        parts = [hz.kind]
        if hz.kind == "stationary" and hz.window is not None:
            parts.append(f"window={hz.window:g}")            # L, the lag-truncation length
        else:
            if hz.T is not None:
                parts.append(f"T={hz.T:g}")
            elif hz.settle is not None:
                parts.append(f"settle={hz.settle:g}")        # T is the march's output, not yet known
            if hz.window is not None:
                parts.append(f"window={hz.window:g}")
        if hz.discount:
            parts.append(f"discount={hz.discount:g}")
        def _plural(n, word):
            return f"{n} {word}" + ("" if n == 1 else "s")
        held = [_plural(len(self.states), "state"), _plural(len(self.agents), "agent"),
                _plural(len(self.shocks), "shock")]
        if self.definitions:
            held.append(_plural(len(self.definitions), "definition"))
        if self.ties:
            held.append(_plural(len(self.ties), "tie"))
        return f"<Model {self.name!r} {' '.join(parts)}: {', '.join(held)}>"

    # ------------------------------------------------------------ the expression form's conveniences
    def describe(self):
        """Return a readable summary of the model as it now stands.

        Uses the current evaluated coefficients, without compiling or solving.
        The value is a string: print it in a terminal for aligned plain text,
        or return it from a notebook cell for the same content as HTML.
        The notes describe conventions, not a certification of solvability.
        """
        from .description import describe
        return describe(self)

    def solve(self, numerics=None, **solve_kw):
        """noisestate.solve(self, numerics, **solve_kw): `game.solve(nodes=24)`."""
        from . import solve
        return solve(self, numerics, **solve_kw)

    def sweep(self, numerics=None, **kw):
        """noisestate.sweep over the one parameter given by keyword, `model.sweep(p1=[0.3, 1, 3], nodes=12)`; the
        other keywords are sweep()'s options.  The rows, each with .value, .result, .jump (a SweepPoint)."""
        from . import sweep
        swept = [k for k in kw if k in self.params]
        if len(swept) != 1:
            raise ValueError(f"sweep() takes exactly one parameter by keyword, e.g. sweep(p1=[...]); got {swept}")
        param = swept[0]
        return sweep(self, param, list(kw.pop(param)), numerics, **kw)

    def with_finite(self, T: float, **fields) -> "Model":
        """The same model on the finite horizon [0, T].  T is the terminal time, not a lag window."""
        return self._patch_horizon(kind="finite", T=T, window=None, **fields)

    def with_stationary(self, window: float, **fields) -> "Model":
        """The same model on a stationary horizon with lag-truncation length L = `window`."""
        return self._patch_horizon(kind="stationary", window=window, T=None, **fields)

    def with_transition(self, T: float, past, **fields) -> "Model":
        """The same model as a transition on [0, T] from `past`.  Its lag window is the past's."""
        return self._patch_horizon(kind="transition", T=T, past=past, window=None, **fields)

    def to_equations(self) -> dict:
        """The model written as equations (noisestate.equations): the form a person reads, and save() writes."""
        from . import equations
        return equations.from_grammar(self.to_dict())

    def save(self, path: str, form: str = "equations") -> None:
        """Write the model file as YAML, the parameter expressions intact: written as equations (to_equations(),
        the default, the form a person reads) or in the grammar (form="grammar", to_dict()).  load() reads both.

        A transition's past that lies under this file's own directory is written relative to it, so the
        pair travels together; a past elsewhere keeps its absolute path, which is what it means (that
        file, not whatever happens to sit beside the copy)."""
        import yaml
        if form not in ("equations", "grammar"):
            raise ValueError(f"save(): form is 'equations' or 'grammar', not {form!r}")
        d = self.to_equations() if form == "equations" else self.to_dict()
        hzd = d.get("horizon") or {}
        past = hzd.get("past")
        where = (hzd, "past") if isinstance(past, str) else (past, "model") if isinstance(past, dict) else (None, None)
        if where[0] is not None and isinstance(where[0].get(where[1]), str):    # the equations form writes past: path
            base = os.path.dirname(os.path.abspath(path)) or os.curdir
            try:
                rel = os.path.relpath(where[0][where[1]], base)
            except ValueError:                    # another drive on Windows: no relative path exists
                rel = None
            if rel is not None and not rel.startswith(os.pardir + os.sep) and rel != os.pardir:
                where[0][where[1]] = rel
        with open(path, "w") as fh:
            yaml.dump(d, fh, Dumper=_file_dumper(), sort_keys=False, width=110)

    # ------------------------------------------------------------ numerics
    def _rebuilt(self, d: dict) -> "Model":
        """from_dict(d).  source is not carried: from_dict() rebuilds it from d, which is how with_params() keeps
        the parameter expressions intact."""
        return Model.from_dict(d)

    def _with_window_grid(self, window: float, breakpoints) -> "Model":
        """Internal: the stationary window and numerics.breakpoints changed together.  One after the other fails in
        between whenever the model's numerics give breakpoints (they must end at the horizon's extent), which a model
        solved on automatic age panels always does."""
        from .numerics import Numerics
        d = self.to_dict(); d.setdefault("horizon", {})
        d["horizon"]["window"] = float(window)
        d["numerics"] = self.numerics.merged(Numerics.of({"breakpoints": [float(b) for b in breakpoints]})).to_dict()
        return self._rebuilt(d)

    def with_default_nodes(self) -> "Model":
        """The model itself when its numerics give nodes, else the same with the default 16 (what an engine built on it
        directly, not through solve(), runs with; solve() resolves the grid first, age_panels.py for a stationary model)."""
        return self if self.numerics.nodes is not None else self.with_numerics(nodes=16)

    def with_numerics(self, numerics=None, **fields) -> "Model":
        """A new model with these numerics fields (a Numerics or dict, and/or keywords) laid over its own:
        the model's problem is unchanged, its resolution, engine or tolerances are not."""
        from .numerics import Numerics
        num = Numerics.of(numerics).merged(Numerics.of(fields)) if fields else Numerics.of(numerics)
        d = self.to_dict()
        d["numerics"] = self.numerics.merged(num).to_dict()
        return self._rebuilt(d)

    # ------------------------------------------------------------ lookups
    @property
    def state_names(self) -> List[str]:
        return [s.name for s in self.states]

    @property
    def control_names(self) -> List[str]:
        return [u for a in self.agents for u in a.controls]

    @property
    def def_names(self) -> List[str]:
        return [d.name for d in self.definitions]

    def owner_of(self, control: str) -> Agent:
        for a in self.agents:
            if control in a.controls:
                return a
        raise KeyError(control)

    # ---------------------------------------------------------- expansion
    def _expanded_defs(self) -> Tuple[set, Dict[str, List[Tuple[str, float, float]]]]:
        """Cache each definition's full expansion into primary (name, lag, coef) tuples on the model."""
        pkey = tuple(self.params.items())
        hit = self.__dict__.get("_exp_defs_cache")
        if hit is not None and hit[0] == pkey and hit[1] == len(self.definitions):
            return hit[2], hit[3]
        defs = {d.name: d.expr for d in self.definitions}
        prim = set(self.state_names); prim.update(self.control_names)
        parsed: Dict[str, list] = {}
        memo: Dict[str, List[Tuple[str, float, float]]] = {}

        def resolve(dname: str, visiting: set) -> List[Tuple[str, float, float]]:
            if dname in memo:
                return memo[dname]
            if dname in visiting or len(visiting) > 50:
                raise ValueError(f"definition cycle involving {dname!r}")
            visiting.add(dname)
            terms = parsed.get(dname)
            if terms is None:
                terms = parsed[dname] = [(parse_atom(sub, self.params), c2) for sub, c2 in defs[dname].items()]
            acc: Dict[Tuple[str, float], float] = {}
            for (n2, l2), c2 in terms:
                if n2 == CONST:
                    if l2 != 0:
                        raise ValueError(f"a constant has no lag: write {CONST}, not {CONST}@{l2:g}")
                elif n2 in defs:
                    for pn, pl, pc in resolve(n2, visiting):
                        key = (pn, float(l2 + pl))
                        acc[key] = acc.get(key, 0.0) + c2 * pc
                elif n2 in prim:
                    key = (n2, float(l2))
                    acc[key] = acc.get(key, 0.0) + c2
                else:
                    from .names import unknown
                    raise ValueError(unknown("quantity", n2, self.state_names + self.control_names + list(defs),
                                             "states, controls and definitions"))
            visiting.remove(dname)
            res = [(k[0], k[1], v) for k, v in acc.items() if v != 0.0]
            memo[dname] = res
            return res

        for dname in defs:
            resolve(dname, set())
        self.__dict__["_exp_defs_cache"] = (pkey, len(self.definitions), prim, memo)
        return prim, memo

    def expand(self, expr: Dict[str, float]) -> Expr:
        """Expand an expression over atom strings into primary atoms (states, controls): the linear part;
        a constant (the key `const`, allowed in a state's drift, see constant()) is left out."""
        prim, expanded_defs = self._expanded_defs()
        out: Expr = {}
        for atom, coef in expr.items():
            n, l = parse_atom(atom, self.params)
            if n == CONST:
                if l != 0:
                    raise ValueError(f"a constant has no lag: write {CONST}, not {CONST}@{l:g}")
            elif n in expanded_defs:
                for pn, pl, pc in expanded_defs[n]:
                    key = (pn, float(l + pl))
                    out[key] = out.get(key, 0.0) + coef * pc
            elif n in prim:
                key = (n, float(l))
                out[key] = out.get(key, 0.0) + coef
            else:
                from .names import unknown
                raise ValueError(unknown("quantity", n, self.state_names + self.control_names + list(expanded_defs),
                                         "states, controls and definitions"))
        return {k: v for k, v in out.items() if v != 0.0}

    def constant(self, expr: Dict[str, float]) -> float:
        """The constant part of an expression: the coefficient under the key `const` (zero when absent)."""
        return float(sum(c for atom, c in expr.items() if parse_atom(atom, self.params)[0] == CONST))

    @property
    def drives_means(self) -> bool:
        """Whether anything moves the means: a linear loss term, a constant in a state's drift, an initial state."""
        return (any(len(t) == 2 for a in self.agents for t in a.loss) or any(self.constant(s.drift) != 0 for s in self.states)
                or any(s.initial for s in self.states))

    def all_lags(self) -> List[float]:
        """Every distinct positive lag or observation delay in the model."""
        lags = set()
        for s in self.states:
            for (n, l) in self.expand(s.drift):
                if l > 0:
                    lags.add(l)
        for a in self.agents:
            for r in a.signals:
                if r.delay > 0:
                    lags.add(r.delay)
                for (n, l) in self.expand(r.drift):
                    if l > 0:
                        lags.add(l)
                    if r.delay + l > 0:
                        lags.add(round(r.delay + l, 12))        # a delayed row reads the quantity at delay + lag
            for term in a.loss:
                for atom in term[1:]:
                    for (n, l) in self.expand({atom: 1.0}):
                        if l != 0:
                            lags.add(abs(l))
        return sorted(lags)

    def _state_users(self) -> Dict[str, set]:
        """Per state, the agents whose rows or loss read it (a state one agent reads is its private state)."""
        users: Dict[str, set] = {}
        states = set(self.state_names)
        for ag in self.agents:
            exprs = [self.expand(r.drift) for r in ag.signals] + [self.expand({s: 1.0}) for t in ag.loss for s in t[1:]]
            for e in exprs:
                for (n, l) in e:
                    if n in states:
                        users.setdefault(n, set()).add(ag.name)
        return users

    def _agent_signature(self, a: "Agent", users: Optional[Dict[str, set]] = None):
        """Structure of an agent's problem up to relabelling of its own controls, rows, channels and of
        the other agents' controls: what a tie must preserve.  `users`: _state_users(), when the caller has it."""
        own = {u: f"own{i}" for i, u in enumerate(a.controls)}
        others = set(self.control_names) - set(a.controls)
        # states referenced by one agent only are that agent's private states: compared by role, not name
        if users is None:
            users = self._state_users()

        states = {s.name: s for s in self.states}

        def cls(name, depth=0):
            if name in own:
                return own[name]
            if name in others:
                return "other_control"
            if len(users.get(name, set())) <= 1:
                # a private state is compared by its dynamics: drift (canonicalised, with its constant) and noise loadings
                s = states[name]
                drift = canon(self.expand(s.drift), depth + 1) if depth < 3 else "..."
                return "private_state:" + repr((drift, round(self.constant(s.drift), 9), round(s.initial or 0.0, 9),
                                                tuple(sorted(round(v, 9) for v in s.noise.values()))))
            return "state:" + name

        def canon(expr, depth=0):
            return tuple(sorted((cls(n, depth), round(l, 9), round(c, 9)) for (n, l), c in expr.items()))

        def noise_sig(noise):
            # a row's noise channel may also drive a state: shared with a private state of this agent, a
            # public state, or nothing; the tie must preserve that
            out = []
            for ch, v in noise.items():
                drives = [s.name for s in self.states if ch in s.noise]
                kind = tuple(sorted(("private" if len(users.get(n, set())) <= 1 else "state:" + n) for n in drives))
                out.append((round(v, 9), kind))
            return tuple(sorted(out))
        rows = tuple((canon(self.expand(r.drift)), noise_sig(r.noise), round(r.delay, 9)) for r in a.signals)
        loss = []
        for term in a.loss:
            ex = [canon(self.expand({s: 1.0})) for s in term[1:]]
            loss.append((round(float(term[0]), 9), tuple(sorted(ex))))
        return (len(a.controls), a.myopic, round(float(a.risk_aversion), 9), rows, tuple(sorted(loss)))

    @property
    def notes(self) -> List[str]:
        """Conventions that apply to this particular model and are easy to misread."""
        out = []
        for a in self.agents:
            for r in a.signals:
                obs = [n for (n, l) in self.expand(r.drift) if n in self.control_names and l == 0]
                if obs:
                    out.append(f"row {a.name}.{r.name} observes the control(s) {obs}: only their regular (predictable) part is "
                               "seen; a quantity with a white component (a price that loads on a shock) is observed "
                               "through that shock, e.g. a row with the shock as its noise")
            if a.myopic:
                out.append(f"agent {a.name} is myopic: it ignores the effect of its action on future flows (a competitive pricing agent)")
            if a.risk_aversion:
                out.append(f"agent {a.name} is risk averse (theta = {a.risk_aversion:g}): it minimises theta^-1 log E exp(theta C) of its "
                           "realised cost C, the loss integrated (discounted) as the risk-neutral objective integrates it, no 1/2 added, "
                           "plus the terminal loss; with a profit-type "
                           "loss (minus wealth) theta is the CARA coefficient")
            lin = [t for t in a.loss if len(t) == 2]
            if lin:
                out.append(f"agent {a.name}: the linear loss term(s) {lin} move only the means (the kernels do not depend on them)"
                           + self._means_note())
        for s in self.states:
            k = self.constant(s.drift)
            if k != 0:
                out.append(f"state {s.name}: the constant drift {k:g} moves only the means (the kernels do not depend on it)" + self._means_note())
            if s.initial:
                out.append(f"state {s.name}: the initial value {s.initial:g} moves only the means (the kernels do not depend on it)" + self._means_note())
        if self.horizon.kind == "stationary" and self.drives_means:
            walks = [s.name for s in self.states if not self.expand(s.drift) and self.constant(s.drift) == 0]
            if walks:
                out.append(f"state(s) {walks} are random walks with no inputs, which have no stationary mean: their means "
                           "are taken as 0, so the means of the quantities they enter are relative to their levels")
        if self.horizon.kind == "stationary":
            out.append("costs are stationary flow losses per unit time" + (" (the discount rate enters the best responses, not the reported cost)" if self.horizon.discount else ""))
        else:
            out.append("costs are discounted integrals over [0, T]")
        return out

    def _means_note(self) -> str:
        if self.horizon.kind == "stationary":
            return ("; the stationary engine solves the means of every state and control from each control's mean first-order "
                    "condition and the mean dynamics, one linear system (res.means; res.cost_parts splits each cost into its "
                    "variance and mean parts)")
        return ("; the finite engines solve the mean paths of every state and control on [0, T] from each control's mean "
                "first-order condition and the mean dynamics, one linear system (res.means on the time nodes res.mean_times; "
                "res.cost_parts splits each cost into its variance and mean parts)")

    # --------------------------------------------------------- validation
    def validate(self) -> None:
        """Every structural rule of a model, checked in a fixed order, each by one named check below (the
        first failing rule raises its ValueError; the one warning is a control with no positive own quadratic
        term).  Compile calls this on every engine; from_dict calls it before the unused-parameter check.

        A model is validated up to three times on its way to a solve (from_dict, then twice in the compile), and each
        call warned again from a different line, which Python's once-per-location filter does not merge: a user saw
        every model warning three times.  The warnings are collected and each is shown once per model object."""
        caught = []
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self._checks()
        finally:                                       # the user's filters are back here, and a check that raised still warns
            shown = self.__dict__.setdefault("_warnings_shown", set())
            for w in caught:
                if (w.category, str(w.message)) not in shown:
                    shown.add((w.category, str(w.message)))
                    warnings.warn(w.message, stacklevel=2)

    def _checks(self) -> None:
        """The checks of validate(), in order."""
        self._check_names()
        self._check_finite()
        self._check_states()
        self._check_definitions()
        self._check_agents()
        self._check_ties()
        self._check_monitoring()
        self._check_instant()
        self._check_seen_levels()
        self._check_channels_used()
        self._check_shock_names()
        self._check_control_terms()
        self._check_horizon()
        self._check_transition()

    def _check_monitoring(self) -> None:
        """The monitoring relation (Chapter 6, Definition 6.1): `monitors` names other agents, and the relation is
        transitive (Assumption 6.4: k monitors j and j monitors i imply k monitors i -- no player sees a response
        without seeing the deviation that caused it).  Reflexivity is implicit: every agent knows its own deviations."""
        names = [a.name for a in self.agents]
        mon = {a.name: set(a.monitors) for a in self.agents}
        for a in self.agents:
            bad = sorted(set(a.monitors) - set(names))
            if bad:
                raise ValueError(f"agent {a.name}: monitors unknown agent(s) {bad}; the agents are {names}")
            if a.name in a.monitors:
                raise ValueError(f"agent {a.name}: monitors itself; every agent knows its own deviations, leave it out")
        for k in names:
            for j in mon[k]:
                for i in mon[j]:
                    if i != k and i not in mon[k]:
                        raise ValueError(f"monitoring is not transitive: {k} monitors {j}, who monitors {i}, but {k} does not "
                                         f"monitor {i} -- {k} would see {j}'s response to a deviation of {i} without seeing "
                                         f"its origin (Assumption 6.4); add {i} to {k}'s monitors or drop {j}")

    def _check_seen_levels(self) -> None:
        """Warn when an agent sees the level of another's control (instantly or on a level row) without being privy to
        its owner, while its other rows share what the owner observes: then it can hold the quote against what moves
        the quote, and a quote off the owner's rule is a deviation it can see.  Such a player is privy (seeing the
        price and the order flow is what makes a trader privy, Chapter 6); a naive one sees the price alone.  Built
        naive anyway, its off-path reading is not pinned down (a quote inconsistent with what it sees has probability
        zero), and the strategy noisestate splits for it carries a stand-in for the quote built from the shared rows."""
        owner = {u: a.name for a in self.agents for u in a.controls}
        agents = {a.name: a for a in self.agents}

        def reads(rows, skip):
            names, chans = set(), set()
            for r in rows:
                if r.level:
                    continue
                names |= {n for (n, _) in self.expand(r.drift)} - skip
                chans |= {ch for ch, v in r.noise.items() if v}
            return names, chans
        for a in self.agents:
            seen = set(a.instant) | {r.level for r in a.signals if r.level and r.level in owner}
            for u in sorted(seen):
                o = owner[u]
                if a.name in self.privy(o):
                    continue
                mine = reads(a.signals, set(a.controls) | {u})
                theirs = reads(agents[o].signals, set(a.controls) | {u})
                shared = sorted((mine[0] & theirs[0]) | (mine[1] & theirs[1]))
                if shared:
                    warnings.warn(f"agent {a.name} sees the level of {o}'s {u} and also {shared}, which {o} observes too, "
                                  f"without monitoring {o}: it can then tell a {u} off {o}'s rule, so it is privy "
                                  f"(add monitors: [{o}]); a naive one sees {u} alone (a level row, filter: true) "
                                  "and not what moves it", UserWarning, stacklevel=3)

    def _check_instant(self) -> None:
        """An instant observation (`observes: {quote: {level: P}}`) is of another agent's control, and the instant
        reactions have no cycle: within an instant someone moves first (the quote, then the order on it)."""
        owner = {u: a.name for a in self.agents for u in a.controls}
        for a in self.agents:
            for u in a.instant:
                if u not in owner:
                    raise ValueError(f"agent {a.name}: sees the level of {u!r}, which is not a control; an instant observation "
                                     "is of another agent's control (a state's level is continuous: observe it as a signal)")
                if owner[u] == a.name:
                    raise ValueError(f"agent {a.name}: sees the level of its own control {u!r}")
        # the reaction graph between agents: an edge from the observed control's owner to the observer
        edges = {a.name: {owner[u] for u in a.instant} for a in self.agents}
        state = {}

        def visit(n, path):
            if state.get(n) == 1:
                cyc = path[path.index(n):] + [n]
                raise ValueError(f"instant reactions form a cycle {' -> '.join(cyc)}: within an instant someone must move "
                                 "first; make one of these observations a signal (a predictable reaction)")
            if state.get(n) == 2:
                return
            state[n] = 1
            for m in edges[n]:
                visit(m, path + [n])
            state[n] = 2
        for n in edges:
            visit(n, [])

    def privy(self, origin: str) -> List[str]:
        """The agents privy to deviations of `origin`, the origin itself first (Chapter 6's P_i)."""
        return [origin] + [a.name for a in self.agents if origin in a.monitors]

    def _check_names(self) -> None:
        """Quantity names (states, controls, definitions) are distinct and none is the reserved `const`;
        channel names and agent names are distinct."""
        names = self.state_names + self.control_names + self.def_names
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate quantity names {dup}")
        if CONST in names:
            raise ValueError(f"{CONST!r} is reserved for a constant in a state's drift; name the quantity otherwise")
        if len(set(self.shocks)) != len(self.shocks):
            raise ValueError("duplicate shock names")
        agent_names = [a.name for a in self.agents]
        if len(set(agent_names)) != len(agent_names):
            raise ValueError("duplicate agent names")

    def _check_finite(self) -> None:
        """Every number of the model is finite: the parameters and every coefficient, delay, constant and length
        evaluated from them.  A NaN passes every sign check (each comparison with it is False) and flows into the
        solve, which then reported a converged result with a NaN cost and every check passed; an infinity reached
        the best response as a singular system.  Each is named here with the field it sits in."""
        def bad(x) -> bool:
            return isinstance(x, (int, float)) and not isinstance(x, bool) and not math.isfinite(x)

        def check(where: str, x) -> None:
            if bad(x):
                raise ValueError(f"{where} is {x!r}; it must be a finite number, as every number of a model (check the "
                                 "parameters it is computed from)")

        for k, v in self.params.items():
            check(f"parameter {k}", v)
        for s in self.states:
            for atom, c in list(s.drift.items()) + list(s.noise.items()):
                check(f"state {s.name}: the coefficient of {atom}", c)
            check(f"state {s.name}: initial", s.initial)
        for d in self.definitions:
            for atom, c in d.expr.items():
                check(f"definition {d.name}: the coefficient of {atom}", c)
        for a in self.agents:
            for r in a.signals:
                for atom, c in list(r.drift.items()) + list(r.noise.items()):
                    check(f"row {a.name}.{r.name}: the coefficient of {atom}", c)
                check(f"row {a.name}.{r.name}: delay", r.delay)
            for what, terms in (("loss", a.loss), ("terminal", a.terminal), ("integral", a.integrals)):
                for term in terms:
                    if term:
                        check(f"agent {a.name}: the coefficient of {what} term {term[1:]}", term[0])
            check(f"agent {a.name}: constant", a.constant)
            check(f"agent {a.name}: terminal_constant", a.terminal_constant)
        hz = self.horizon
        for what in ("discount", "window", "T", "settle"):
            check(f"horizon.{what}", getattr(hz, what))
        for sh in ((hz.past or {}).get("initial") or []) if isinstance(hz.past, dict) else []:
            for key in ("loads", "rows"):
                for k, v in (sh.get(key) or {}).items() if isinstance(sh, dict) else []:
                    check(f"initial shock {sh.get('name')!r}: {key}.{k}", v)
        nm = self.numerics
        for what in ("unit", "unit_range", "tol", "damping"):
            check(f"numerics.{what}", getattr(nm, what))
        for b in nm.breakpoints or []:
            check("numerics.breakpoints", b)

    def _check_states(self) -> None:
        """Each state loads known channels only, its drift is causal (no lead), its initial value is a finite
        number, and an initial value appears only on a finite horizon."""
        for s in self.states:
            for ch in s.noise:
                if ch not in self.shocks:
                    raise ValueError(f"state {s.name}: unknown shock {ch}")
            for (n, l) in self.expand(s.drift):
                if l < 0:
                    raise ValueError(f"state {s.name}: its drift depends on the future value {n}@{l}; drifts must be causal")
            if s.initial is not None and (isinstance(s.initial, bool) or not isinstance(s.initial, (int, float)) or not math.isfinite(s.initial)):
                raise ValueError(f"state {s.name}: initial must be a finite number, got {s.initial!r}")
            if s.initial and self.horizon.kind == "stationary":
                raise ValueError(f"state {s.name}: an initial value ({s.initial:g}) has no meaning in a stationary model, which "
                                 "has no initial time; drop it, or solve a finite horizon")

    def _check_definitions(self) -> None:
        """Each definition expands (known quantities, no cycle) and carries no constant."""
        for d in self.definitions:
            self.expand({d.name: 1.0})
            if self.constant(d.expr) != 0:
                raise ValueError(f"definition {d.name}: a constant ({CONST}) is allowed in a state's drift only; a target is a "
                                 "linear loss term, [-2*theta, X] beside [1, X, X]")

    def _check_agents(self) -> None:
        """Each agent, in order: its controls are a non-empty list of names and myopic is a bool, then its
        signal rows (_check_signals) and its loss terms (_check_losses)."""
        for a in self.agents:
            if not isinstance(a.controls, list) or not all(isinstance(u, str) for u in a.controls):
                raise ValueError(f"agent {a.name}: controls must be a list of names, got {a.controls!r}")
            if not a.controls:
                raise ValueError(f"agent {a.name} has no controls")
            if not isinstance(a.myopic, bool):
                raise ValueError(f"agent {a.name}: myopic must be true or false, got {a.myopic!r}")
            if not (isinstance(a.risk_aversion, (int, float)) and not isinstance(a.risk_aversion, bool)
                    and 0.0 <= a.risk_aversion < float("inf")):
                raise ValueError(f"agent {a.name}: risk_aversion is the CARA coefficient theta, a finite number >= 0 "
                                 f"(0 is risk neutral), got {a.risk_aversion!r}")
            self._check_signals(a)
            self._check_losses(a)

    def _check_level_row(self, a: "Agent", r: "SignalRow") -> None:
        """A level row (`{level: P, filter: true}`): the exact path of a state or of another agent's control, filtered
        through its increments.  Their noise loading is the quantity's kernel at age 0 and their drift its rate of change,
        both set by the equilibrium; the stationary engine solves them, on a model without lags or delays (a lag makes
        kernels jump inside the window, where the rate of change would need the jumps too)."""
        where = f"row {a.name}.{r.name}"
        if r.level not in self.state_names + self.control_names:
            raise ValueError(f"{where}: {r.level!r} is not a state or a control; a level row observes one of them exactly")
        if r.level in a.controls:
            raise ValueError(f"{where}: sees the level of its own control {r.level!r}")
        if r.delay:
            raise ValueError(f"{where}: a level row is seen at once (delay 0)")
        if self.horizon.kind != "stationary":
            raise ValueError(f"{where}: level rows are solved on the stationary engine only so far (this horizon is {self.horizon.kind})")
        if self.all_lags() or any(s.delay for b in self.agents for s in b.signals):
            raise ValueError(f"{where}: level rows need a model without lags or delays so far (a lag makes a kernel jump inside "
                             "the window, and the row's rate of change would have to carry the jump)")
        if self.ties:
            raise ValueError(f"{where}: level rows are not solved with ties yet; drop the ties")

    def _check_signals(self, a: "Agent") -> None:
        """The agent has at least one signal row, and each row loads known channels, has a nonzero noise
        loading (exact rows are not supported), a non-negative delay, a causal drift and no constant."""
        if not a.signals:
            raise ValueError(f"agent {a.name} has no signal rows: a strategy reads its rows, so there is "
                             f"nothing to solve for (give it a row, or drop the agent and its controls)")
        for r in a.signals:
            if r.level:
                self._check_level_row(a, r)
                continue
            for ch in r.noise:
                if ch not in self.shocks:
                    raise ValueError(f"row {a.name}.{r.name}: unknown shock {ch}")
            if not r.noise:
                raise ValueError(f"row {a.name}.{r.name} needs a noise loading (exact rows are not supported)")
            if all(v == 0 for v in r.noise.values()):
                raise ValueError(f"row {a.name}.{r.name} has a zero noise loading (exact rows are not supported)")
            if r.delay < 0:
                raise ValueError(f"row {a.name}.{r.name}: delay must be non-negative")
            # own controls may appear in own rows (the agent knows them; they drop out of its passive rows)
            for (n, l) in self.expand(r.drift):
                if l < 0:
                    raise ValueError(f"row {a.name}.{r.name} observes a future quantity {n}@{l}")
            if self.constant(r.drift) != 0:
                raise ValueError(f"row {a.name}.{r.name}: a constant in a signal row carries no information (the agent "
                                 "knows it); leave it out")

    def _check_terminal(self, a: "Agent") -> None:
        """A terminal loss is paid at T: a finite horizon ending there (no continuation after T), and terms in the
        states or in definitions of them, at T itself (no lag, no control: a control at one instant costs nothing)."""
        if not a.terminal and not a.terminal_constant:
            return
        hz = self.horizon
        if hz.kind != "finite" and not (hz.kind == "transition" and (hz.continuation or "stationary") == "end"):
            raise ValueError(f"agent {a.name}: a terminal loss needs a game that ends at T (horizon kind finite, or a "
                             f"transition with continuation 'end'), not {hz.kind!r}")
        for term in a.terminal:
            if len(term) not in (2, 3):
                raise ValueError(f"agent {a.name}: terminal term {term} must be [coef, a] or [coef, a, b]")
            for atom in term[1:]:
                for (n, l) in self.expand({str(atom): 1.0}):
                    if n == CONST:
                        raise ValueError(f"agent {a.name}: terminal term {term} reads the constant; write it as terminal_constant")
                    if l != 0:
                        raise ValueError(f"agent {a.name}: terminal term {term} reads {n} at a lag; a terminal loss is on the states at T")
                    if n in self.control_names:
                        raise ValueError(f"agent {a.name}: terminal term {term} reads the control {n}; a terminal loss is on the "
                                         "states at T (a control at one instant costs nothing)")

    def _check_integrals(self, a: "Agent") -> None:
        """Each stochastic-integral term is [coef, quantity, shock]: a shock of the model and a quantity that reads no constant and
        no lead.  The quantity may be the agent's own current control (a market maker's noise-trade P&L): its spike then loads
        on the shock of its own instant, which the finite engine's risk-averse agents carry (risk.Tilt.Ldelta) and the
        stationary engine refuses."""
        for term in a.integrals:
            if len(term) != 3:
                raise ValueError(f"agent {a.name}: integral term {term} must be [coef, quantity, shock]")
            if str(term[2]) not in self.shocks:
                raise ValueError(f"agent {a.name}: integral term {term}: {term[2]!r} is not a shock ({', '.join(self.shocks)})")
            if parse_atom(str(term[1]), self.params)[0] == CONST:
                raise ValueError(f"agent {a.name}: integral term {term} reads the constant")
            for (n, lag) in self.expand({str(term[1]): 1.0}):
                if lag < 0:
                    raise ValueError(f"agent {a.name}: integral term {term} reads {n} at a lead")

    def _check_losses(self, a: "Agent") -> None:
        """Each loss term of the agent is [coef, a] or [coef, a, b], reads no constant, and a lead appears only
        in a cross term with the agent's own current control."""
        self._check_terminal(a)
        self._check_integrals(a)
        for term in a.loss:
            if len(term) not in (2, 3):
                raise ValueError(f"agent {a.name}: loss term {term} must be [coef, a] or [coef, a, b]")
            if any(parse_atom(str(atom), self.params)[0] == CONST for atom in term[1:]):
                raise ValueError(f"agent {a.name}: loss term {term} reads the constant; a linear term is [coef, X] and a "
                                 "constant in the loss moves nothing")
            ex = [self.expand({atom: 1.0}) for atom in term[1:]]
            led = [i for i, e in enumerate(ex) if any(l < 0 for (n, l) in e)]
            if led:
                # a value tau ahead also loads on shocks that arrive after t, which the age grid does not
                # carry; only its covariance with the agent's own current action is computed exactly
                other = [e for i, e in enumerate(ex) if i not in led]
                ok = (len(term) == 3 and len(led) == 1
                      and all(n in a.controls and l == 0 for (n, l) in other[0]))
                if not ok:
                    raise ValueError(f"agent {a.name}: loss term {term} uses a lead (name@-tau) outside a cross term with "
                                     "the agent's own current control; a led quantity squared, or a lead on a control, "
                                     "is not supported: write the flow with lags instead (at discount 0 the time "
                                     "average of X(t+tau)^2 equals that of X(t)^2)")

    def _check_ties(self) -> None:
        """Each tie group names known agents that are structurally identical up to relabelling."""
        agent_names = [a.name for a in self.agents]
        seen = {}
        for group in self.ties:
            for n in group:
                if n not in agent_names:
                    raise ValueError(f"tie group names unknown agent {n}")
                # the first of a group is its representative and the rest copy it, so an agent in two groups (or twice
                # in one) would be both a copy and a representative: merge the groups into one instead
                if n in seen:
                    raise ValueError(f"agent {n} is in tie groups {seen[n]} and {list(group)}; an agent belongs to one tie "
                                     "group, once (merge the groups)")
                seen[n] = list(group)
            ag = [next(a for a in self.agents if a.name == n) for n in group]
            users = self._state_users()
            sigs = [self._agent_signature(a, users) for a in ag]
            for a, sig in zip(ag[1:], sigs[1:]):
                if sig != sigs[0] and not self._cyclic_tie_verified():
                    raise ValueError(f"tied agents {group[0]} and {a.name} are not structurally identical "
                                     f"(same rows, losses and coefficients up to relabelling); untie them or fix the model")

    def _cyclic_tie_verified(self) -> bool:
        """Whether the model's one tie group, in its listed order, is a cycle of a relabelling that leaves the model
        unchanged (symmetry.find_cyclic_symmetry: found by matching and verified by rebuilding every state and agent
        under it).  The signature (_agent_signature) compares states two agents share by name, so a cycle that moves
        public states -- each player seeing its neighbour's state, read by two players and so public -- differs by
        name and was refused, though the relabelling carries every agent's problem onto the next one's; this is the
        exact test those signatures stand in for."""
        if len(self.ties) != 1:
            return False
        from .symmetry import find_cyclic_symmetry
        try:
            return find_cyclic_symmetry(self) is not None
        except Exception:                    # a structure the matcher cannot read is not a verified symmetry
            return False

    def _check_shock_names(self) -> None:
        """No shock is named so that 'd' + its name is another symbol: the equations form writes a shock's
        increment d<name>, and could not tell it from the quantity."""
        names = set(self.params) | set(self.state_names) | set(self.control_names) | set(self.def_names)
        clash = sorted(w for w in self.shocks if "d" + w in names)
        if clash:
            raise ValueError(f"shock(s) {clash}: 'd' + the shock's name is also the name of a parameter, state, control "
                             "or definition, so an equation could not tell the increment from the quantity; rename one")

    def _check_channels_used(self) -> None:
        """Every shock is loaded by a state or a signal row."""
        used = {ch for s in self.states for ch in s.noise} | {ch for a in self.agents for r in a.signals for ch in r.noise}
        unused = [ch for ch in self.shocks if ch not in used]
        if unused:
            raise ValueError(f"shock(s) {unused} are never loaded by a state or a signal row (misspelled?)")

    def _check_control_terms(self) -> None:
        """Every control of an agent enters its loss (else the best response is undetermined), and a control with
        no strictly positive quadratic term in its own current value (nor, for a non-myopic agent, in a lagged
        read) gets a UserWarning: its best-response system is usually singular."""
        for a in self.agents:
            atoms = {n for term in a.loss for atom in term[1:] for (n, l) in self.expand({atom: 1.0})}
            missing = [u for u in a.controls if u not in atoms]
            if missing:
                raise ValueError(f"agent {a.name}: control(s) {missing} do not enter its loss; the best response would be undetermined")
            for u in a.controls:
                own = {}                                           # lag -> coefficient of the square of u@lag
                for term in a.loss:
                    if len(term) != 3:
                        continue
                    try:
                        coef = float(term[0])
                    except (TypeError, ValueError):
                        continue
                    e1, e2 = (self.expand({atom: 1.0}) for atom in term[1:])
                    for (n, l), c1 in e1.items():
                        if n == u and l >= 0 and (n, l) in e2:
                            own[l] = own.get(l, 0.0) + coef * c1 * e2[(n, l)]
                cur = own.get(0.0, 0.0)
                lagged = sorted(l for l, v in own.items() if l > 0 and v > 0)
                if cur > 0 or (cur == 0 and lagged and not a.myopic):     # a lagged read pins a non-myopic agent's control
                    continue
                if cur == 0 and self._instant_curvature(a, u) > 0:        # the instant reactions it draws give it curvature
                    continue
                why = (f"; a negative coefficient makes the loss unbounded below in {u}" if cur < 0 else
                       f"; its quadratic term in the lagged read {u}@{lagged[0]:g} does not enter a myopic agent's "
                       "first-order condition" if lagged else "")
                warnings.warn(f"agent {a.name}: control {u} has no strictly positive quadratic term in its own current "
                              f"value in the loss (the coefficient of {u} squared is {cur:g}{why}); the first-order "
                              "condition then has no term in the control itself and determines it only through the "
                              "quantities it moves, so the best-response system is usually singular (every engine "
                              "refuses it) or the problem ill-posed", UserWarning)

    def _instant_curvature(self, a: "Agent", u: str) -> float:
        """c' Q c over the agent's current-value loss atoms, c the spike of u with the instant reactions it draws (a
        quote with no square of its own gets its curvature from the orders it draws at once, G^{MM,0} of Chapter 6)."""
        if not any(b.instant for b in self.agents):
            return 0.0
        import numpy as np
        from .compile import _composite, _quadratic
        try:
            loss = {b.name: _quadratic(self, b.loss) for b in self.agents}
            c = _composite(self, loss)[u]
        except (ValueError, np.linalg.LinAlgError):
            return 0.0
        atoms, Q, _ = loss[a.name]
        idx = {v: atoms.index((v, 0.0)) for v in c if (v, 0.0) in atoms}
        return float(sum(c[v] * Q[idx[v], idx[w]] * c[w] for v in idx for w in idx))

    def _check_horizon(self) -> None:
        """The horizon: nodes an integer of at least 2, every lag, delay and lead below the primary axis's
        extent, unit_range within it, unit positive, breakpoints increasing from 0 to it, each length
        positive where the kind has one, discount non-negative, kind one of the three horizons."""
        hz = self.horizon
        if self.numerics.nodes is not None and self.numerics.nodes != int(self.numerics.nodes):
            raise ValueError(f"numerics.nodes must be an integer, got {self.numerics.nodes!r}")
        if self.numerics.nodes is not None and self.numerics.nodes < 2:
            raise ValueError("numerics.nodes must be at least 2")
        if self.numerics.unit is not None and not self.numerics.unit > 0:
            raise ValueError("numerics.unit must be positive")
        if hz.discount < 0:
            raise ValueError("horizon.discount must be non-negative")
        if hz.kind not in ("stationary", "finite", "transition"):
            raise ValueError("horizon.kind must be 'stationary', 'finite' or 'transition' (the engine is numerics.engine)")
        if self.numerics.engine == "stationary" and hz.kind != "stationary":
            raise ValueError(f"numerics.engine 'stationary' solves horizon.kind 'stationary' only, not {hz.kind!r}")
        if self.numerics.engine == "spectral" and hz.kind == "stationary":
            raise ValueError("numerics.engine 'spectral' solves a finite horizon or a transition, not horizon.kind 'stationary'")

        #  Each LENGTH is checked where the kind has one: a stationary model has no T and a finite
        #  one has no lag window, so a blanket check on either would test None for one of the kinds.
        if hz.window is not None and not hz.window > 0:
            raise ValueError("horizon.window (the lag-truncation length L) must be positive")
        if hz.T is not None and not hz.T > 0:
            raise ValueError("horizon.T (the terminal time) must be positive")
        if hz.settle is None and hz.extent_known and not hz.extent > 0:
            raise ValueError(f"a {hz.kind} horizon needs a positive "
                             + ("window (the lag-truncation length L)" if hz.kind == "stationary" else "T"))

        #  The checks that need the primary axis's LENGTH.  A settle march's template has none yet
        #  -- the march finds T -- so these are deferred to the models it builds, each of which is
        #  validated in turn.  Only these are deferred: the kind, the discount and the engine
        #  pairing above are checked for every model, and guarding the whole method once hid the
        #  kind's own error behind this one.
        if not hz.extent_known:
            return
        far = [l for l in self.all_lags() if l >= hz.extent - 1e-12]
        if far:
            raise ValueError(
                f"lag(s)/delay(s) {far} are not below the horizon's extent {hz.extent}. This is a "
                "restriction of the current engines, not a statement that the model is ill-posed: a "
                "stationary kernel is truncated at the window, and the finite engines carry no "
                "history before t = 0. A transition does inherit a past, so whether a delayed row "
                "may cross the regime boundary is an open question (docs/api_spec.txt, "
                "INVESTIGATIONS): the past being represented does not establish that such a row is "
                "resolved correctly, which depends on the signal definitions and on how the two "
                "regimes join.")
        leads = [-l for s in self.states for (n, l) in self.expand(s.drift) if l < 0]
        for a in self.agents:
            for term in a.loss:
                leads += [-l for atom in term[1:] for (n, l) in self.expand({atom: 1.0}) if l < 0]
        if any(l >= hz.extent - 1e-12 for l in leads):
            raise ValueError(f"lead(s) {sorted(set(l for l in leads if l >= hz.extent - 1e-12))} are not below the horizon's extent {hz.extent}")
        if self.numerics.unit_range is not None and self.numerics.unit_range > hz.extent + 1e-12:
            raise ValueError(f"numerics.unit_range ({self.numerics.unit_range}) must not exceed the horizon's extent ({hz.extent})")
        if self.numerics.breakpoints is not None:
            bp = list(self.numerics.breakpoints)
            if len(bp) < 2 or abs(bp[0]) > 1e-12 or abs(bp[-1] - hz.extent) > 1e-9 * max(1.0, hz.extent) or any(b2 <= b1 for b1, b2 in zip(bp, bp[1:])):
                raise ValueError(f"numerics.breakpoints {bp} must increase from 0 to the horizon's extent ({hz.extent})")

    def _check_transition(self) -> None:
        """The transition blocks: kind 'transition' requires a past block (a `model`, a list of `initial` shocks,
        or both), its continuation is 'stationary' or 'end', its `stationary` block has a positive window and
        at least 2 nodes; the other kinds refuse all three blocks (a keyword past goes to solve(past=))."""
        hz = self.horizon
        if hz.kind != "transition":
            for k in ("past", "continuation", "settle"):
                if getattr(hz, k) is not None:
                    raise ValueError(f"horizon.{k} belongs to horizon.kind 'transition', not {hz.kind!r} (a past given by keyword goes "
                                     "to solve(model, past=...))")
            return
        if not isinstance(hz.past, dict) or not hz.past:
            raise ValueError("horizon.kind 'transition' needs a past block: horizon.past: {model: old.yaml | an inline stationary "
                             "model, initial: [{name, loads: {state: coef}, rows: {agent.row: coef}}, ...]}")
        self._check_keys("horizon.past", hz.past, {"model", "initial"})
        if hz.past.get("model") is None and not hz.past.get("initial"):
            raise ValueError("horizon.past needs a `model` (a path or an inline stationary model) or a list of `initial` shocks")
        if hz.past.get("model") is not None and not isinstance(hz.past["model"], (str, dict)):
            raise ValueError(f"horizon.past.model must be a path or an inline model dict, not {type(hz.past['model']).__name__}")
        if hz.past.get("initial") is not None and not isinstance(hz.past["initial"], list):
            raise ValueError("horizon.past.initial must be a list of shocks {name, loads, rows}")
        if hz.continuation is not None and hz.continuation not in ("stationary", "end"):
            raise ValueError(f"horizon.continuation must be 'stationary' or 'end', not {hz.continuation!r}")
        if hz.settle is not None:
            if not isinstance(hz.settle, (int, float)) or isinstance(hz.settle, bool) or not hz.settle > 0:
                raise ValueError("horizon.settle must be a positive tolerance (the relative distance of the best-response rules from "
                                 "the stationary ones the horizon T is found for)")
            if hz.continuation == "end":
                raise ValueError("horizon.settle needs continuation 'stationary': the march measures the rules against the new model's "
                                 "stationary equilibrium")

    # ------------------------------------------------------- construction
    _KEYS = {
        "model": {"name", "params", "shocks", "states", "definitions", "agents", "ties", "horizon", "numerics"},
        "horizon": {"kind", "discount", "window", "T", "past", "continuation", "settle"},
        "numerics": {"engine", "nodes", "unit", "unit_range", "breakpoints", "continuation_nodes", "tol", "damping", "max_newton",
                     "variable", "settings"},
        "state": {"drift", "noise", "initial"},
        "agent": {"controls", "signals", "loss", "myopic", "constant", "terminal", "terminal_constant", "monitors", "instant",
                  "risk_aversion", "integrals"},
        "signal": {"drift", "noise", "delay", "level"},
    }

    @staticmethod
    def _check_keys(what: str, d: dict, allowed: set, where: str = "") -> None:
        if not isinstance(d, dict):
            raise ValueError(f"{what}{where} must be a mapping, got {type(d).__name__}")
        bad = sorted(set(d) - allowed)
        if bad:
            from .names import nearest
            renamed = {"channels": "shocks"}                    # 1.x names (see the 2.0 changelog)
            hints = [f"{k!r} (renamed {renamed[k]!r} in 2.0)" if k in renamed
                     else f"{k!r} (did you mean {nearest(k, allowed, 1)[0]!r}?)" if nearest(k, allowed, 1) else repr(k) for k in bad]
            raise ValueError(f"unknown key(s) {', '.join(hints)} in {what}{where}; allowed: {sorted(allowed)}")

    def to_dict(self, numeric: bool = False) -> dict:
        """The file structure of this model.  When the model was built from a file or dict, that
        source (with its parameter expressions) is returned, so re-parametrising it works; with
        numeric=True, or when there is no source, coefficients are returned as numbers."""
        hz = self.horizon
        #  each kind writes the quantities it HAS; a finite horizon has no lag window and a
        #  stationary model has no terminal time, so neither is emitted as a null
        horizon = {"kind": hz.kind, "discount": hz.discount}
        if hz.window is not None:
            horizon["window"] = hz.window
        if hz.T is not None:
            horizon["T"] = hz.T
        if hz.settle is not None:                             # the horizon is the march's output: the file says settle, not T
            horizon = {"kind": hz.kind, "discount": hz.discount, "settle": hz.settle}
        for k in ("past", "continuation"):
            if getattr(hz, k) is not None:
                horizon[k] = copy.deepcopy(getattr(hz, k))
        numerics = self.numerics.to_dict()
        if self.source is not None and not numeric:
            # the source (parameter expressions intact) with the live horizon: horizon fields may be changed
            # on the object (the engines read them at compile time); parameters may not (coefficients are
            # numbers once built), so params come from the source and with_params() makes a new model
            d = copy.deepcopy(self.source)
            hsrc = d.get("horizon") or {}
            nsrc = dict(d.get("numerics") or {})
            seen: Dict[str, float] = {}
            for k, v in (d.get("params") or {}).items():
                seen[k] = eval_coef(v, seen)

            def same(src, v) -> bool:
                """Whether the source's spelling `src` (a number, an expression, a list, a block) evaluates to v."""
                if src == v:
                    return True
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    if isinstance(src, str):
                        try:
                            return abs(eval_coef(src, seen) - v) <= 1e-12 * max(1.0, abs(v))
                        except ValueError:
                            return False
                    return not isinstance(src, (list, str, bool, dict)) and src is not None and abs(float(src) - v) <= 1e-12 * max(1.0, abs(v))
                if isinstance(v, list) and isinstance(src, list) and len(src) == len(v):
                    return all(same(a, b) for a, b in zip(src, v))
                return False
            hout = {}
            for k, v in horizon.items():
                if k == "past" and k in hsrc and _eval_past_block(copy.deepcopy(hsrc[k]), seen) == v:
                    hout[k] = hsrc[k]; continue           # the past block with its expressions (the loadings evaluated agree)
                hout[k] = hsrc[k] if k in hsrc and same(hsrc[k], v) else v      # unchanged: keep the source's spelling (an expression)
            nout = {}
            for k, v in numerics.items():
                nout[k] = nsrc[k] if k in nsrc and same(nsrc[k], v) else v
            d["horizon"] = hout
            if nout:
                d["numerics"] = nout
            else:
                d.pop("numerics", None)
            # a block whose fields were changed on the object since it was built is written as it now is
            # (numbers), so save() and describe() never show a stale source for what solve() would use
            live = self.to_dict(numeric=True)
            if "_source_numeric" not in self.__dict__:
                self.__dict__["_source_numeric"] = Model.from_dict(self.source).to_dict(numeric=True)
            built = self.__dict__["_source_numeric"]
            for block in ("states", "definitions", "agents"):
                for k, v in (live.get(block) or {}).items():
                    if (built.get(block) or {}).get(k) != v:
                        d.setdefault(block, {})[k] = v
            return d
        # numeric form: parameter values are inlined, including the lags written as name@param
        p = self.params

        def atom(s: str) -> str:
            n, l = parse_atom(s, p)
            return n if l == 0 else f"{n}@{l:g}"

        def ex(e: Dict[str, float]) -> Dict[str, float]:
            return {atom(k): float(v) for k, v in e.items()}
        d = {"name": self.name, "shocks": list(self.shocks),
             "states": {s.name: {"drift": ex(s.drift), "noise": ex(s.noise), **({"initial": float(s.initial)} if s.initial is not None else {})}
                        for s in self.states},
             "definitions": {x.name: ex(x.expr) for x in self.definitions},
             "agents": {}, "ties": [list(g) for g in self.ties], "horizon": horizon, "numerics": numerics}
        for a in self.agents:
            d["agents"][a.name] = {"controls": list(a.controls), "myopic": a.myopic,
                                   "signals": {r.name: ({"level": r.level} if r.level else {"drift": ex(r.drift), "noise": ex(r.noise), "delay": r.delay}) for r in a.signals},
                                   "loss": [[float(t[0])] + [atom(x) for x in t[1:]] for t in a.loss]}
            if a.constant:
                d["agents"][a.name]["constant"] = float(a.constant)
            if a.terminal:
                d["agents"][a.name]["terminal"] = [[float(t[0])] + [atom(x) for x in t[1:]] for t in a.terminal]
            if a.terminal_constant:
                d["agents"][a.name]["terminal_constant"] = float(a.terminal_constant)
            if a.integrals:
                d["agents"][a.name]["integrals"] = [[float(t[0]), atom(t[1]), str(t[2])] for t in a.integrals]
            if a.monitors:
                d["agents"][a.name]["monitors"] = list(a.monitors)
            if a.instant:
                d["agents"][a.name]["instant"] = list(a.instant)
            if a.risk_aversion:
                d["agents"][a.name]["risk_aversion"] = float(a.risk_aversion)
        return d

    def with_params(self, **values) -> "Model":
        """A new model with these parameter values (numbers) replacing the source's; the other parameters
        keep their expressions and are re-evaluated."""
        d = self.to_dict()
        unknown = sorted(set(values) - set(d.get("params") or {}))
        if unknown:
            from .names import nearest
            known = sorted(d.get('params') or {})
            near = [f"{k!r} (did you mean {nearest(k, known, 1)[0]!r}?)" for k in unknown if nearest(k, known, 1)]
            raise ValueError(f"{unknown} are not parameters of the model" + (f": {', '.join(near)}" if near else "")
                             + f" (params: {known})")
        for k, v in values.items():
            d["params"][k] = float(v)
        return self._rebuilt(d)

    #  Three calling forms, spelled out for a reader and for a type checker.  The single
    #  implementation signature admits combinations none of them allows (a Signal AND a drift), and
    #  the runtime rejects those; these say which calls are actually meant.
    def with_signal(self, signal, equation: Optional[str] = None, *, delay: float = 0.0,
                    audience: Union[str, Iterable[str]] = "all") -> "Model":
        """Return a copy with one observation row added to the selected agents:

            model.with_signal("flow", "D1 dt + D2 dt + sigma_Z dw_flow")      # the row's name and its equation
            model.with_signal(Signal("flow", (D1 + D2) * dt + sigma_Z * dw_flow))   # the Python form's object

        The equation is written as in a model file's `observes:` (terms with dt are the drift, d<shock> terms
        the noise) and read by the same evaluator, in this model's parameters and names.  A shock it names
        that the model lacks is added.  ``delay`` delays the row; ``audience`` is ``"all"`` (the default), one
        agent name, or an iterable of agent names.  Adding a name an agent already has is an error, never a
        silent replacement: use without_signal() first.  The model itself is not changed."""
        from .expr import Signal as _Signal
        if isinstance(signal, _Signal):
            if equation is not None or delay:
                raise TypeError("with_signal(): a Signal carries its equation and delay; give it alone")
            return self.with_signals([signal], audience=audience)
        if not isinstance(signal, str) or not isinstance(equation, str):
            raise TypeError("with_signal(): give the row's name and its equation as strings, or a Signal")
        return self.with_signals({signal: {"d": equation, "delay": delay} if delay else equation}, audience=audience)

    def with_signals(self, rows, *, audience="all") -> "Model":
        """Return a copy with several observation rows added to an audience: a sequence of Signals, or a
        mapping of row name to its equation (a string, or {"d": equation, "delay": tau}), as a model file's
        `observes:` writes it.  See with_signal()."""
        import re
        from . import equations
        from .expr import Signal as _Signal
        if isinstance(rows, (list, tuple)):
            if not rows or not all(isinstance(r, _Signal) for r in rows):
                raise TypeError("with_signals(): a sequence must be a non-empty sequence of Signals")
            rows = {r.name: r for r in rows}
        if not isinstance(rows, dict) or not rows:
            raise ValueError("with_signals(): rows must be a non-empty mapping of signal names to equations, "
                             "or a non-empty sequence of Signals")
        known = [a.name for a in self.agents]
        if audience == "all":
            selected = known
        elif isinstance(audience, str):
            selected = [audience]
        else:
            try:
                selected = list(audience)
            except TypeError:
                raise TypeError("with_signals(): audience must be 'all', an agent name, or an iterable of agent names") from None
        if not selected:
            raise ValueError("with_signals(): audience is empty")
        if len(set(selected)) != len(selected):
            raise ValueError(f"with_signals(): audience repeats an agent name: {selected}")
        unknown = sorted(set(selected) - set(known))
        if unknown:
            raise ValueError(f"with_signals(): unknown agent(s) {unknown}; agents: {known}")

        g = self.to_dict()
        names = set(self.params) | set(self.state_names) | set(self.control_names) | set(self.def_names) | set(self.shocks)
        blocks = {}
        for row_name, row in rows.items():
            if not isinstance(row_name, str) or not row_name:
                raise ValueError(f"with_signals(): signal names must be non-empty strings, not {row_name!r}")
            if isinstance(row, _Signal):
                blocks[row_name] = row.compile()
                continue
            text = row["d"] if isinstance(row, dict) else row
            if not isinstance(text, str) or (isinstance(row, dict) and set(row) - {"d", "delay"}):
                raise ValueError(f"with_signals(): signal {row_name!r} is an equation string or {{d: ..., delay: ...}}")
            new = [t[1:] for t in re.findall(r"\b(d[A-Za-z_]\w*)", text) if t != "dt" and t not in names and t[1:] not in names]
            eq = self.to_equations()
            eq["shocks"] = list(eq.get("shocks") or []) + list(dict.fromkeys(new))   # a shock the row names is added
            blocks[row_name] = equations.signal_block(eq, row_name, row)          # the file's evaluator, in this model's names
        g.setdefault("shocks", [])
        for row_name, block in blocks.items():
            for shock in (block.get("noise") or {}):
                if shock not in g["shocks"]:
                    g["shocks"].append(shock)
            clean = copy.deepcopy(block)
            if not clean.get("delay"):
                clean.pop("delay", None)
            for agent in selected:
                signals = g["agents"][agent].setdefault("signals", {})
                if row_name in signals:
                    raise ValueError(f"with_signals(): agent {agent!r} already has a signal named {row_name!r}")
                signals[row_name] = copy.deepcopy(clean)
        return self._rebuilt(g)

    def without_signal(self, name: str, *, audience="all") -> "Model":
        """Return a copy with an observation row removed from the selected agents.

        The partner of with_signal(), which refuses a name an agent already has rather than
        replacing it silently: replacing is two decisions -- remove this, add that -- and a caller
        who means both should say both.  Removing a name an agent does not have is an error too,
        for the same reason a typo should not pass quietly.
        """
        d = self.to_dict()
        known = [a.name for a in self.agents]
        selected = known if audience == "all" else ([audience] if isinstance(audience, str) else list(audience))
        unknown = sorted(set(selected) - set(known))
        if unknown:
            raise ValueError(f"without_signal(): unknown agent(s) {unknown}; agents: {known}")
        for agent in selected:
            signals = d["agents"][agent].get("signals") or {}
            if name not in signals:
                raise ValueError(f"without_signal(): agent {agent!r} has no signal named {name!r}; "
                                 f"its rows are {sorted(signals)}")
            del signals[name]
            if not signals:
                raise ValueError(f"without_signal(): removing {name!r} would leave agent {agent!r} with no "
                                 "rows at all, and an agent that observes nothing cannot act")
        #  with_signals ADDS the channels a row loads, so removal drops the ones that are now
        #  unloaded -- the model refuses a channel nothing uses, and the two operations have to be
        #  each other's inverse or a round trip does not validate.
        used = {c for st in d["states"].values() for c in (st.get("noise") or {})}
        for spec in d["agents"].values():
            for row in (spec.get("signals") or {}).values():
                used |= set(row.get("noise") or {})
        d["shocks"] = [c for c in d.get("shocks", []) if c in used]
        return self._rebuilt(d)

    def with_horizon(self, horizon=None, **fields) -> "Model":
        """A new model on `horizon`: Stationary(...), Finite(...) or Transition(...).

        The horizon's ECONOMICS are REPLACED, not patched.  That is the point of taking an object:
        there is no rule about which of the old kind's quantities to retain, no way for a stationary
        lag window to survive as a finite horizon's terminal time, and no way for a transition's
        past to be carried into a kind that cannot hold one.  The type states which quantities
        exist, so the question of what to keep does not arise.

        The grid stays with with_numerics(); a change of kind drops the old kind's panel sizing
        (numerics.breakpoints, unit_range, engine), which a stationary grid does not share with a
        finite one.
        """
        from .expr import _Horizon
        if fields or horizon is None:
            #  The reasoning behind the object form is in this method's docstring, not in the
            #  message: what a caller who got here needs is the call that works.
            raise TypeError(
                "with_horizon() takes a horizon object, not keywords"
                + (f" (got {sorted(fields)})" if fields else "") + ". "
                "To change one field on the same kind: with_stationary(window), with_finite(T), "
                "with_transition(T, past). To replace the horizon: with_horizon(Stationary(window=3.0)), "
                "with_horizon(Finite(T=1.0)), with_horizon(Transition(T=1.0, past=...)).")
        if not isinstance(horizon, _Horizon):
            raise TypeError("with_horizon() takes a horizon object -- Stationary(window=...), "
                            "Finite(T=...) or Transition(T=..., past=...) -- not "
                            f"{type(horizon).__name__}. To change one field on the same kind, use "
                            "with_stationary(), with_finite() or with_transition().")
        d = self.to_dict(); d.setdefault("numerics", {})
        if horizon.kind != self.horizon.kind:
            for k in ("breakpoints", "unit_range", "engine"):
                d["numerics"].pop(k, None)
        d["horizon"] = horizon.compile()
        return self._rebuilt(d)

    def _patch_horizon(self, **fields) -> "Model":
        """Internal: change horizon fields, keeping the rest.

        A kind change must state BOTH lengths, so the caller says what each becomes rather than
        leaving the method to guess which of the old kind's quantities still apply.  That guess is
        what with_horizon(**fields) used to make, and it is why with_horizon now takes an object.
        """
        d = self.to_dict(); d.setdefault("horizon", {}); d.setdefault("numerics", {})
        bad = sorted(set(fields) - self._KEYS["horizon"])
        if bad:
            raise ValueError(f"unknown horizon field(s) {bad}; the numerics fields go to with_numerics()")
        changes_kind = fields.get("kind") is not None and fields["kind"] != self.horizon.kind
        if changes_kind:
            if not {"window", "T"} <= set(fields):
                raise ValueError("a kind change must state both horizon.window and horizon.T (either may be "
                                 "None): the lag-truncation length and the terminal time are different "
                                 "quantities and neither carries over by default")
            for k in ("breakpoints", "unit_range", "engine"):
                if k not in fields:
                    d["numerics"].pop(k, None)
        d["horizon"].update({k: v for k, v in fields.items() if v is not None})
        for key, value in fields.items():
            if value is None:
                d["horizon"].pop(key, None)
        return self._rebuilt(d)

    @classmethod
    def from_dict(cls, d: dict, base_dir: Optional[str] = None) -> "Model":
        """A Model from the file structure.  base_dir: the directory a relative path in horizon.past.model is
        resolved against (the model file's own directory when loaded from a file); None leaves it as given.
        A file written as equations (noisestate.equations: shocks, "(D1 + D2) dt + sigma dW0", ...) is read too."""
        from . import equations
        if equations.is_equation_form(d):
            d = equations.to_grammar(d)
        cls._check_keys("model", d, cls._KEYS["model"])
        cls._check_keys("horizon", d.get("horizon") or {}, cls._KEYS["horizon"])
        for k, v in (d.get("states") or {}).items():
            cls._check_keys("state", v or {}, cls._KEYS["state"], f" '{k}'")
        for k, v in (d.get("agents") or {}).items():
            if not v:
                raise ValueError(f"agent {k}: empty block; give it controls, signals and a loss")
            cls._check_keys("agent", v or {}, cls._KEYS["agent"], f" '{k}'")
            if not isinstance(v.get("signals") or {}, dict):
                raise ValueError(f"agent {k}: signals must be a mapping of row name to {{drift, noise, delay}}")
            if not isinstance(v.get("loss") or [], list):
                raise ValueError(f"agent {k}: loss must be a list of [coef, a, b] terms")
            if isinstance(v.get("controls"), str):
                raise ValueError(f"agent {k}: controls must be a list of names, e.g. [{v['controls']}]")
            for rk, rv in (v.get("signals") or {}).items():
                cls._check_keys("signal", rv or {}, cls._KEYS["signal"], f" '{k}.{rk}'")
        params = _Recording(eval_params(d.get("params")))       # records which parameters the model references
        hz = d.get("horizon") or {}
        if hz.get("settle") is not None and hz.get("T") is not None:
            raise ValueError("horizon takes exactly one of T (the terminal time) and settle (the tolerance the "
                             "horizon is found for by a march in T), not both")
        nm, kind = _numerics_block(d)
        from ._settings import Settings
        cls._check_keys("numerics", nm, cls._KEYS["numerics"])
        try:
            settings = Settings.of(nm.get("settings"))
        except TypeError as exc:
            raise ValueError(f"numerics.settings: {exc}") from None
        horizon = Horizon(kind=kind,
                          discount=eval_coef(hz.get("discount", 0.0), params),
                          #  the two quantities are read separately, and each kind is given the one
                          #  it has.  A file that spells a finite horizon's length `window` is
                          #  refused by name in _horizon_length below.
                          window=_horizon_length(hz, kind, params, "window"),
                          T=_horizon_length(hz, kind, params, "T"),
                          past=copy.deepcopy(hz["past"]) if hz.get("past") is not None else None,
                          continuation=hz.get("continuation"),
                          settle=None if hz.get("settle") is None else float(eval_coef(hz["settle"], params)))
        from .numerics import Numerics
        try:
            numerics = Numerics(
                engine=nm.get("engine"), nodes=nm.get("nodes"),
                breakpoints=[eval_coef(b, params) for b in nm["breakpoints"]] if nm.get("breakpoints") else None,
                unit=eval_coef(nm["unit"], params) if nm.get("unit") is not None else None,
                unit_range=eval_coef(nm["unit_range"], params) if nm.get("unit_range") is not None else None,
                continuation_nodes=nm.get("continuation_nodes"),
                tol=None if nm.get("tol") is None else float(eval_coef(nm["tol"], params)),
                damping=None if nm.get("damping") is None else float(eval_coef(nm["damping"], params)),
                max_newton=nm.get("max_newton"), variable=nm.get("variable"), settings=settings)
        except TypeError as exc:
            raise ValueError(str(exc)) from None
        if base_dir and isinstance(horizon.past, dict) and isinstance(horizon.past.get("model"), str) \
                and not os.path.isabs(horizon.past["model"]):
            horizon.past["model"] = os.path.normpath(os.path.join(base_dir, horizon.past["model"]))
        _eval_past_block(horizon.past, params)                 # an initial shock's loadings may be parameter expressions
        states = [State(name=k, drift=parse_expr(v.get("drift"), params), noise=parse_expr(v.get("noise"), params),
                        initial=eval_coef(v["initial"], params) if v.get("initial") is not None else None)
                  for k, v in (d.get("states") or {}).items()]
        defs = [Definition(name=k, expr=parse_expr(v, params)) for k, v in (d.get("definitions") or {}).items()]
        agents = []
        for k, v in (d.get("agents") or {}).items():
            rows = []
            for rk, rv in (v.get("signals") or {}).items():
                if "level" in rv:
                    rows.append(SignalRow(name=rk, level=str(rv["level"])))
                    continue
                rows.append(SignalRow(name=rk, drift=parse_expr(rv.get("drift"), params),
                                      noise=parse_expr(rv.get("noise"), params),
                                      delay=eval_coef(rv.get("delay", 0.0), params)))
            loss = []
            for term in (v.get("loss") or []):
                loss.append([eval_coef(term[0], params)] + [str(x) for x in term[1:]])
            agents.append(Agent(name=k, controls=list(v.get("controls") or []), signals=rows, loss=loss,
                                myopic=v.get("myopic", False), constant=eval_coef(v.get("constant", 0.0), params),
                                terminal=[[eval_coef(t[0], params)] + [str(x) for x in t[1:]] for t in (v.get("terminal") or [])],
                                terminal_constant=eval_coef(v.get("terminal_constant", 0.0), params),
                                monitors=[str(x) for x in ([v["monitors"]] if isinstance(v.get("monitors"), str) else (v.get("monitors") or []))],
                                instant=[str(x) for x in ([v["instant"]] if isinstance(v.get("instant"), str) else (v.get("instant") or []))],
                                risk_aversion=eval_coef(v.get("risk_aversion", 0.0), params),
                                integrals=[[eval_coef(t[0], params)] + [str(x) for x in t[1:]] for t in (v.get("integrals") or [])]))
        from types import MappingProxyType
        m = cls._of_fields(name=d.get("name", "model"), shocks=list(d.get("shocks") or []), states=states,
                agents=agents, horizon=horizon, definitions=defs, ties=[list(g) for g in (d.get("ties") or [])],
                params=MappingProxyType(params), source=_source_of(d), numerics=numerics)   # params read-only: see with_params()
        m.validate()                                           # structural errors first (its expansions also record
                                                               # the lag parameters, 'P@tau'); then the parameter check
        for k, v in (d.get("params") or {}).items():
            if isinstance(v, str):
                safe_eval(v, params)                           # a parameter used inside another one counts as used
        unused = sorted(set(params) - params.used)
        if unused:
            raise ValueError(f"parameter(s) {unused} are defined but never used in the model (misspelled somewhere?)")
        return m




def _horizon_length(hz: dict, kind: str, params, which: str):
    """`window` (the lag-truncation length L) or `T` (the terminal time), per kind.

    Before 0.8 one key carried both, so `window: 1.0` on a finite horizon meant T.  A file still
    spelling it that way is refused by the name that replaced it rather than silently read as an
    L the finite engines have no use for.
    """
    if kind not in ("stationary", "finite", "transition"):
        return None            # an unknown kind is the kind validator's to report, not this one
    wants_window = kind in ("stationary", "transition")
    wants_T = kind in ("finite", "transition")
    if which == "window":
        if not wants_window:
            if hz.get("window") is not None:
                raise ValueError(f"horizon.window is the lag-truncation length L and a {kind} horizon has none; "
                                 f"its length is horizon.T")
            return None
        if kind == "transition":
            #  a transition's L is its past's: the buffer after T is one window of the past, on which the
            #  stationary maps are read at the node's age, so there is no other value it could take
            if hz.get("window") is not None:
                raise ValueError("a transition's window is its past's (the lag window the old regime was solved on); "
                                 "drop horizon.window, and solve the past with a longer window to change it")
            return None
        return eval_coef(hz.get("window", 8.0), params)
    if not wants_T:
        if hz.get("T") is not None:
            raise ValueError(f"horizon.T is the terminal time and a {kind} horizon has none; "
                             f"its length is horizon.window (the lag-truncation length L)")
        return None
    if hz.get("T") is None and hz.get("settle") is None:
        raise ValueError(f"a {kind} horizon needs horizon.T (the terminal time)"
                         + ("; horizon.window there is the continuation's lag-truncation length L"
                            if kind == "transition" else ""))
    return None if hz.get("T") is None else eval_coef(hz["T"], params)


def _source_of(d: dict) -> dict:
    """A model dict as kept for Model.source: a copy, without an empty numerics block (a model with no numerics given
    writes none, so a saved and loaded model keeps the same source)."""
    out = copy.deepcopy(d)
    if isinstance(out.get("numerics"), dict) and not out["numerics"]:
        del out["numerics"]
    return out


def _numerics_block(d: dict):
    """The numerics of a model dict (its `numerics:` block) and the horizon kind."""
    hz = d.get("horizon") or {}
    nm = dict(d.get("numerics") or {}) if isinstance(d.get("numerics"), dict) or d.get("numerics") is None else d["numerics"]
    if not isinstance(nm, dict):
        raise ValueError(f"numerics must be a mapping of its fields, got {type(nm).__name__}")
    return nm, hz.get("kind", "stationary")


def _eval_past_block(block, params):
    """Evaluate the initial shocks' loadings (numbers or parameter expressions) of a horizon.past block in place;
    returns the block."""
    if isinstance(block, dict) and isinstance(block.get("initial"), list):
        for sh in block["initial"]:
            if isinstance(sh, dict):
                for key in ("loads", "rows"):
                    if isinstance(sh.get(key), dict):
                        sh[key] = {k: eval_coef(v, params) for k, v in sh[key].items()}
    return block


def yaml_load(fh, where: str = "the file"):
    """yaml.safe_load, refusing a key given twice in one mapping.  YAML's loaders keep the last silently, so a second
    `horizon:` block, or two agents of the same name, replaced the first with no word (the model solved was not the file
    as read)."""
    import yaml

    class _UniqueKeys(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        explicit = [k for k, _ in node.value if k.tag != "tag:yaml.org,2002:merge"]   # a merge (<<) may be overridden
        loader.flatten_mapping(node)
        seen = {}
        for key_node in explicit:
            key = loader.construct_object(key_node, deep=True)
            line = key_node.start_mark.line + 1
            try:
                first = seen.get(key)
            except TypeError:                              # an unhashable key: the base constructor says so
                break
            if first is not None:
                raise ValueError(f"{where}, line {line}: the key {key!r} is given twice in one mapping (first at line {first}); "
                                 "YAML would keep only the last, so merge the two")
            seen[key] = line
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    _UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return yaml.load(fh, Loader=_UniqueKeys)


def _read_yaml(path: str):
    with open(path) as fh:
        return yaml_load(fh, path)


def load(path: Union[str, os.PathLike]) -> Model:
    """The model of a YAML file, written as equations or in the grammar; a relative path in horizon.past.model
    is taken from the file's directory, and a file without a name is named after itself."""
    path = os.fspath(path)
    d = _read_yaml(path)
    if isinstance(d, dict) and "name" not in d:
        d = {"name": os.path.splitext(os.path.basename(path))[0], **d}
    return Model.from_dict(d, base_dir=os.path.dirname(os.path.abspath(path)))


def as_model(model) -> Model:
    """A Model from anything that names one: a Model, a dict (the grammar or the equations form) or a path to a
    YAML file.  Every entry point (solve, sweep, compare, transition, a past) reads its model through this."""
    if isinstance(model, (str, os.PathLike)):
        return load(model)
    if isinstance(model, dict):
        return Model.from_dict(model)
    if isinstance(model, Model):
        return model
    raise TypeError(f"expected a Model, a dict or a path to a model file, not {type(model).__name__}")
