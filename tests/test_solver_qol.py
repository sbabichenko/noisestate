"""The solver's quality-of-life surface: names that are not there say so at once with the nearest ones; the repr and
summary name what failed; a near miss is told from a failure; a result saves and reloads; verbose shows the phases;
the tuning constants stay out of completion; foc_residual checks Chapter 6's response kernels independently."""
import sys, os

import numpy as np
import pytest

import noisestate as ns

sys.path.insert(0, os.path.dirname(__file__))
from test_monitoring import market  # noqa: E402


@pytest.fixture(scope="module")
def two():
    return ns.solve(ns.load(ns.example("ch1_two_player_finite")))


def _monitored(nodes=16):
    d = ns.load(ns.example("ch1_two_player_finite")).to_dict()
    d["params"]["p2"] = 10.0; d["agents"]["player2"]["monitors"] = "player1"
    return ns.solve(ns.Model.from_dict(d).with_numerics(nodes=nodes))


def test_a_misspelled_name_fails_at_once_with_the_nearest(two):
    with pytest.raises(ValueError, match="did you mean 'X'"):
        two.response("Xx", to="w0")                                   # not at .over(): at the call
    with pytest.raises(KeyError, match="did you mean 'w0'"):
        two.response("X", to="W0")
    with pytest.raises(KeyError, match="unknown agent 'player3'"):
        two.response("X", to="w0", seen_by="player3")
    with pytest.raises(KeyError, match="names with a mean are"):
        two.mean("Xx", 0.5)
    with pytest.raises(ValueError, match="did you mean 'D1'"):
        two.kernel("d1")
    try:
        two.kernel("X", "W0")
    except KeyError as e:
        assert str(e).startswith("unknown shock")                     # printed as written, not quoted


def test_solve_suggests_the_option_meant():
    m = ns.load(ns.example("ch1_two_player_finite"))
    with pytest.raises(TypeError, match="did you mean max_evaluations"):
        ns.solve(m, max_iter=2)
    with pytest.raises(TypeError, match="did you mean verbose"):
        ns.solve(m, verbos=True)


def test_status_tells_a_near_miss_from_a_failure(two):
    import copy
    r = copy.copy(two)
    assert r.status == "converged"
    tol = r.solve_kw["tol"]
    r.converged, r.residual = False, 5 * tol
    assert r.status == "near tolerance" and "near tolerance" in repr(r) and "not a failure" in r.summary()
    r.residual = 1e3 * tol
    assert r.status == "not converged" and "NOT converged (residual" in repr(r)


def test_repr_and_summary_name_the_failed_checks():
    res = ns.solve(market(0.1, nodes=16))
    text = repr(res)
    assert "failed:" in text and "window too short" in text and "publication" not in text
    lines = res.summary().splitlines()
    assert any(l.startswith("  - WINDOW TOO SHORT") for l in lines)


def test_tuning_constants_stay_out_of_completion(two):
    names = dir(two)
    assert "response" in names and "status" in names and "STABILITY_K" not in names
    assert two.STABILITY_K == two.settings.stability_k


def test_a_saved_result_reloads_without_a_full_solve(two, tmp_path):
    p = str(tmp_path / "r.json")
    two.save(p)
    back = ns.load_result(p)
    assert back.converged and back.evaluations <= 3 < two.evaluations
    assert back.costs == pytest.approx(two.costs, abs=1e-8)
    t = np.array([0.2, 0.7])
    assert np.allclose(back.response("X", to="w0").over(t), two.response("X", to="w0").over(t), atol=1e-7)


def test_verbose_shows_the_phases_and_the_outcome(capsys):
    ns.solve(ns.load(ns.example("ch3_two_player")), verbose=True)
    out = capsys.readouterr().out
    assert "-- anderson" in out and "eval    1" in out and "-- done in" in out and "converged" in out


def test_foc_residual_holds_for_the_privy_responder_and_converges_with_the_grid():
    coarse_res, fine_res = _monitored(12), _monitored(16)
    coarse, fine = coarse_res.foc_residual("player2", seed="player1"), fine_res.foc_residual("player2", seed="player1")
    assert fine.relative < 1e-7 and fine.relative < coarse.relative
    assert fine_res.foc_residual("player1", seed="player1").relative < 1e-6


def test_foc_residual_on_the_market_and_its_refusals():
    res = ns.solve(market(0.1, nodes=24))
    assert res.foc_residual("trader", seed="mm").relative < 1e-8
    with pytest.raises(ValueError, match="privy"):
        res.foc_residual("mm", seed="trader")                            # nobody monitors the trader
    empty = ns.solve(market(0.0, nodes=16)).foc_residual("trader", seed="mm")
    assert np.isnan(empty.relative) and "nothing to check" in repr(empty)


# ------------------------------------------------------------------------------------------- second round
def test_a_misspelled_key_is_named_where_it_is(tmp_path):
    src = open(ns.example("ch1_two_player_finite")).read()
    p = tmp_path / "m.yaml"
    p.write_text(src.replace("controls: D1", "control: D1"))
    with pytest.raises(ValueError, match=r"agent player1: unknown key\(s\) 'control' \(did you mean 'controls'\?\)"):
        ns.load(str(p))                                              # not "state X: 'D1' is not a parameter"
    d = ns.load(ns.example("ch3_two_player")).to_dict(); d["agents"]["player1"]["myopc"] = True
    with pytest.raises(ValueError, match="did you mean 'myopic'"):
        ns.Model.from_dict(d)


def test_near_names_for_parameters_and_examples(tmp_path):
    m = ns.load(ns.example("ch1_two_player_finite"))
    with pytest.raises(ValueError, match="did you mean 'sigma'"):
        m.with_params(sigam=2)
    p = tmp_path / "m.yaml"
    p.write_text(open(ns.example("ch1_two_player_finite")).read().replace("r1 D1^2", "r3 D1^2"))
    with pytest.raises(ValueError, match="did you mean 'r1' or 'r2'"):                  # one edit away: difflib misses it
        ns.load(str(p))
    with pytest.raises(FileNotFoundError, match="ch1_two_player_finite"):
        ns.example("ch1_two_player")


def test_response_takes_lists_of_quantities_and_shocks(two):
    t = np.linspace(0, 1, 5)
    both = two.response(["X", "D1"], to=["w0", "w1", "w2"]).over(t)
    assert both.shape == (5, 2, 3)
    assert np.allclose(both[:, 1, 2], two.response("D1", to="w2").over(t))
    assert two.response("X", to=["w0", "w1"]).over(t).shape == (5, 2)
    with pytest.raises(KeyError, match="did you mean 'w1'"):
        two.response(["X", "D1"], to=["w0", "W1"])


def test_sweep_has_columns_and_a_table():
    sw = ns.sweep(ns.load(ns.example("ch1_two_player_finite")), "p2", [1.0, 3.0])
    assert isinstance(sw, list) and isinstance(sw, ns.Sweep)
    assert list(sw.values) == [1.0, 3.0] and sw.converged.all()
    assert sw.costs["player1"][1] == pytest.approx(sw[1].result.costs["player1"])
    assert len(sw.table().splitlines()) == 3 and "all converged" in repr(sw) and "p2=3" in repr(sw[1])


def test_kernels_of_expressions(two):
    t = np.linspace(0.1, 1, 4)
    assert np.allclose(two.kernel("X + 2 D1", "w0"), two.kernel("X", "w0") + 2 * two.kernel("D1", "w0"))
    X, D1 = ns.State("X"), ns.Control("D1")
    assert np.allclose(two.response(X - D1, to="w0").over(t), two.response("X", to="w0").over(t) - two.response("D1", to="w0").over(t))
    assert two.estimate("player2", "r1 * D1").shape == two.estimate("player2", "D1").shape
    with pytest.raises(ValueError, match="shock"):
        two.kernel("X + dw0")


def test_a_parameter_used_only_by_the_transitions_T_does_not_break_its_continuation():
    """The continuation is the transition's model with its horizon made stationary; a parameter only horizon.T used
    must go with T, or the unused-parameter check refuses the continuation (the site explorer's regime change)."""
    d = ns.load(ns.example("ch3_precision_change")).to_dict()
    d["params"]["T"] = 3.0
    d["horizon"]["T"] = "T"
    res = ns.solve(ns.Model.from_dict(d).with_numerics(nodes=8, continuation_nodes=8))
    assert res.converged and res.model.horizon.T == 3.0
    d["params"]["sigma"] = 1.0                                          # a parameter nothing uses is still refused
    with pytest.raises(ValueError, match=r"\['sigma'\] are defined but never used"):
        ns.Model.from_dict(d)


def test_the_settled_check_names_T_and_a_grid_mismatch():
    d = ns.load(ns.example("ch3_precision_change")).to_dict()
    d["horizon"]["T"] = 1.0
    res = ns.solve(ns.Model.from_dict(d).with_numerics(nodes=8, continuation_nodes=12), max_evaluations=1)
    flag = next(r["flag"] for r in res._check_rows() if r["name"] == "settled")
    assert "raise horizon.T" in flag and "8 nodes and its continuation's 12" in flag


def test_pathlib_schema_numerics_and_expr_qol(tmp_path):
    """PathLike entry points, schema validation for string Settings, Numerics.merged settings layering,
    single-row level equations, Model.describe on settle/level models, and expr.py paper cuts."""
    from pathlib import Path
    from noisestate import dt, Param, State, Control, Agent, Signal, shocks, Numerics, Transition, Game, schema
    from noisestate.cli import main

    p = Path(ns.example("ch3_two_player"))
    m = ns.as_model(p)
    assert isinstance(m, ns.Model) and ns.as_model(p).name == "ch3_two_player"
    res = ns.solve(p, nodes=6, diagnostics=False)
    out_json = tmp_path / "r.json"
    res.save(out_json)
    assert ns.load_result(out_json, diagnostics=False).costs == pytest.approx(res.costs, rel=1e-12)

    # schema accepts string Settings fields
    d = m.to_dict()
    d["numerics"] = {"nodes": 6, "settings": {"risk_planning": "consistent", "best_responses": "sequential"}}
    assert schema.validate(d, "model") == []

    # Numerics.merged layers settings instead of clobbering
    n1 = Numerics(nodes=12, settings={"anderson_m": 25})
    n2 = Numerics(settings={"risk_planning": "consistent"})
    merged = n1.merged(n2)
    assert merged.settings.anderson_m == 25 and merged.settings.risk_planning == "consistent"

    # single-row {level: ...} observation and Model.describe on level + settle models
    m_lvl = ns.Model.from_dict({
        "name": "lvl", "shocks": ["w0", "w1"], "states": {"X": "D1 dt + D2 dt + dw0"},
        "agents": {
            "a1": {"controls": "D1", "observes": "X dt + dw1", "loss": "X^2 + D1^2"},
            "a2": {"controls": "D2", "observes": {"level": "D1", "filter": True}, "loss": "X^2 + D2^2"},
        },
        "horizon": {"window": 4.0}, "numerics": {"nodes": 6},
    })
    desc = m_lvl.describe()
    assert "level D1 (filtered)" in desc and "lvl" in desc._repr_html_()

    # expr.py: Differential / 2, State vector with Param initial, Game(numerics=Numerics, nodes=), Transition(settle=), Agent integrals
    kp, r, s0 = Param("kp", 0.5), Param("r", 1.0), Param("s0", 0.2)
    w0, w1 = shocks("w0", "w1")
    Z = State("Z", 2, initial=s0)
    assert len(Z) == 2 and Z[0].initial is s0
    X = State("X"); D = Control("D")
    X.d = (D * dt + w0) / 2
    ag = Agent("a", D, observes=Signal("y", X * dt + w1), loss=X**2 + r * D**2,
               risk_aversion=0.1, integrals=[[kp, X, w0]])
    g = Game(X, [ag], window=4.0, numerics=Numerics(tol=1e-9), nodes=6)
    assert g.numerics.nodes == 6 and g.numerics.tol == 1e-9 and "kp" in g.params and "w0" in g.shocks
    assert g.agents[0].integrals == [[0.5, "X", "w0"]]
    tr_settle = Game(X, [ag], horizon=Transition(settle=1e-2, past=g), nodes=6)
    assert tr_settle.horizon.settle == 1e-2 and "settle 0.01" in tr_settle.describe()

    # CLI sweep without -o, plus --nodes
    assert main(["sweep", str(p), "p2", "3,5", "--nodes", "6"]) == 0


def test_diagnostics_stability_and_qol_readers(tmp_path):
    """Diagnostics.statuses False > None > True precedence, second_order '<' sign, TriangleResult.belief_error,
    Sweep.save/residuals/plot, compare(adjustment=), and reprs."""
    from noisestate.diagnostics import Status
    m_fin = ns.load(ns.example("ch1_two_player_finite")).with_numerics(nodes=6)
    res_fin = ns.solve(m_fin)
    be = res_fin.belief_error("player1", "X")
    assert be.shape == res_fin.times.shape and np.all(be >= -1e-12)

    # Sweep.save, .residuals, .plot
    sw = ns.sweep(m_fin, ns.Param("p2", 10.0), [3.0, 5.0])
    assert sw.residuals.shape == (2,)
    sw_path = tmp_path / "sw.json"
    sw.save(sw_path)
    assert sw_path.exists()

    # compare passes adjustment to stability and has readable repr
    m1 = ns.load(ns.example("ch3_two_player")).with_numerics(nodes=6)
    comp = ns.compare({"base": m1, "alt": m1.with_params(p2=5.0)}, stability=True, adjustment=0.3)
    assert "scenario" in repr(comp) and "ScenarioResult" in repr(comp["base"])
    assert comp["base"].result.stability_report.adjustment == 0.3 or comp["base"].result.stability_report.adjustment is None

    # Diagnostics.statuses: ok=None after ok=True must not be swallowed into PASSED
    orig = res_fin._check_rows
    def patched():
        rows = [r for r in orig() if not r["name"].startswith("second_order")]
        rows.append({"name": "second_order:player1", "ok": True, "value": 0.1, "threshold": -1e-4, "flag": ""})
        rows.append({"name": "second_order:player2", "ok": None, "value": None, "threshold": -1e-4, "flag": "not converged"})
        return rows
    res_fin._check_rows = patched
    assert res_fin.diagnostics.statuses["second_order"] is Status.MISSING

    # second_order FAIL prints '<' not '>'
    def patched_fail():
        rows = [r for r in orig() if not r["name"].startswith("second_order")]
        rows.append({"name": "second_order:player1", "ok": False, "value": -0.05, "threshold": -1e-4, "flag": "saddle"})
        return rows
    res_fin._check_rows = patched_fail
    assert "< -1.00e-04" in res_fin.diagnostics.summary()


def test_stability_edge_case_guards():
    """Slow-decay window_tail does not auto-pass window cost; signed Rayleigh quotient in power-iteration fallback
    preserves negative real oscillatory eigenvalues; stationary_risk._graph falls back to QR past GRAPH_L1_BOUND."""
    from noisestate.diagnostics import Status
    from noisestate.stationary_risk import StationaryTilt
    assert StationaryTilt.GRAPH_L1_BOUND <= 1e3

    # Slowly decaying stationary model on a short window: window_tail <= 0.02 yet cost_tail > 0.02 -> window cost must stay SKIPPED
    slow_decay = ns.Model.from_dict({
        "name": "slow_decay", "shocks": ["w0", "w1"],
        "states": {"X": {"drift": {"X": -0.04, "D": 1.0}, "noise": {"w0": 1.0}}},
        "agents": {"a": {"controls": ["D"], "signals": {"y": {"drift": {"X": 0.1}, "noise": {"w1": 1.0}}},
                         "loss": [[0.001, "X", "X"], [1.0, "D", "D"]]}},
        "horizon": {"kind": "stationary", "window": 3.0}, "numerics": {"nodes": 12},
    })
    rs = ns.solve(slow_decay).require_converged()
    assert rs.cost_tail["a"] > 0.02 and rs.window_tail > 1e-4
    assert rs.diagnostics.statuses["window cost"] is Status.SKIPPED

    # Power-iteration fallback preserves the minus sign of a negative real dominant eigenvalue
    m = ns.load(ns.example("ch3_two_player")).with_numerics(nodes=6)
    r = ns.solve(m, diagnostics=False).require_converged()
    from dataclasses import replace
    r.settings = replace(r.settings, stability_max_evaluations=3, stability_fallback=1)
    S = r._solver()
    z0 = S.pack(r.maps)
    orig_rm = S.response_map
    S.response_map = lambda mp: S.unpack(z0 - 1.5 * (S.pack(mp) - z0))
    try:
        rep = r.stability()
    finally:
        S.response_map = orig_rm
    assert "power iteration" in rep.method and rep.eigenvalues[0].real < -1.4
