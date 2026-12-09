"""The best response of the spectral finite engine: the first-order-condition system on the operators of
spectral_operators.py, its solve (factored within settings.foc_dense_max, matrix-free by GMRES beyond), the
world of the response and the checks at the solution (the decomposition, the second-order form).

  * the first-order conditions Amat gamma = -bvec with Amat = sum_k H_k Fu_u (sum_v Resp_v G_k gamma_v) are
    assembled and solved by FocSystem on the kept unknowns (a delayed row's unread nodes out, a Duffy
    triangle's degenerate corner rows tied to one unknown each with a past).  Up to settings.foc_dense_max
    unknowns nU nR N the system is assembled by applying the operator to blocks of the identity and
    LU-factored (_solve_regular's condition estimate refuses a singular one): at a few thousand unknowns a
    factorisation beats Krylov.  Beyond, it is solved by GMRES on the matvec to settings.foc_krylov_tol
    relative to the right-hand side, warm-started from the agent's last solution, preconditioned by the part
    of the operator that is block diagonal by time row: the own cost read instantaneously through the row
    operator and projected back, kron(Q_l, sum_k H_k D_l G_k) summed over the control's own lags l (the
    lag's read where it exists, D_l), assembled one time panel at a time from the rows of G_k and H_k
    (PanelRows) and LU-factored per time row (a singular block raises as the dense factorisation does);
  * best_response runs the whole thing for SpectralFiniteSolver (finite_spectral.py): the passive world and
    the impulse responses from the closed loop (closed_loop.py), the operators on the passive rows, the FOC
    system solved, the world of the response, the projection of the action kernels on the seen rows
    (maps_from_world, which reads the row operator's rows one panel at a time through panel_rows), and
    with want_decomp the decomposition and the second-order check (the representation error applies the
    row operator, reconstruction); the second-order check's form is applied by the same operators (a block
    of strategies at a time), assembled from their dense rows within second_order_dense.

The two solves are the same integrals and sums: they agree to BLAS rounding and the Krylov tolerance.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.linalg import get_lapack_funcs, lu_solve

from .engine import PSD_EXTREMES_MIN, dense_curvature_form, psd_extremes, singular_system_message, symmetrize
from .spec import Agent
from .spectral_operators import FocOps, InstantResp, PanelRows, PathOp, ProjOps, RespOps, RowOps, instant_resp

__all__ = ["FocSystem", "best_response", "reconstruction", "panel_rows",
           "PathOp", "RowOps", "ProjOps", "RespOps", "FocOps", "PanelRows"]


class FocSystem:
    """The first-order-condition system of an agent's best response as an operator on its kept map unknowns,
    Amat gamma = -bvec with Amat = sum_k H_k Fu Resp G_k, its right-hand side, the time-row preconditioner
    and the GMRES solve."""

    RISK_KRYLOV_REDUCTION = 1e-4    # a warm-started risk-averse solve stops at this fraction of its initial residual (solve)
    PREC_GROWTH = 1.3               # the kept time-row preconditioner is rebuilt once GMRES takes more than this times its steps at the build (+2)
    fresh_preconditioner = False    # set for a solve that must build its own (the equilibrium's decomposition)

    def __init__(self, solver, agent: Agent, rowops: RowOps, projops: ProjOps, resp: RespOps, foc: FocOps,
                 Zpass: np.ndarray, phi_past, tilt=None, shift=None, prox=None):
        """prox: (weight, the agent's action iterate), a risk-averse agent's proximal best response (_proximal)."""
        c = solver.c; self.solver = solver; self.c = c; self.agent = agent
        self.rowops, self.projops, self.resp, self.foc = rowops, projops, resp, foc
        self.N, self.nP, self.ncol, self.Nm = c.N, len(c.prim), c.ncol, solver.Nm
        self.nU, self.nR = len(agent.controls), len(agent.signals)
        self.nG = self.nU * self.nR * self.Nm
        # the kept unknowns, tied at a Duffy triangle's degenerate corner rows with a past (_solve_foc)
        keep = np.tile(solver._identified(agent), self.nU)
        self.kept = np.where(keep)[0]
        if c.past is not None:
            grp = solver._corner_index(agent)[self.kept]
            uniq, self.inv = np.unique(grp, return_inverse=True)
            self.n = uniq.size
        else:
            self.inv = np.arange(self.kept.size); self.n = self.kept.size
        self.matvecs = 0; self.iterations = 0; self.residual = 0.0; self.block_rcond = np.inf
        self.tilt = tilt                        # a risk-averse agent's correction (risk.Tilt), linear in the world
        self.shift = shift                      # ... or, under consistent planning, a shift frozen at the profile (nU, N, ncol)
        self.prox = prox                        # (weight, the agent's action iterate): the proximal term of _proximal
        self.mu = 0.0                           # its weight, set by solve() from the system's scale
        # the right-hand side: the FOC of the passive world projected on the rows
        Zp = Zpass.reshape(self.nP, self.N, self.ncol)
        a = foc.atoms_of(Zp)
        b = np.zeros((self.nU, self.nR, self.Nm))
        for ui in range(self.nU):
            phi = foc.foc(ui, a)
            d = None if tilt is None else tilt.delta(ui, Zp, a, phi) + tilt.delta_const(ui)   # before the past's part joins phi (in place)
            if phi_past is not None:
                phi[:, :c.nW] += phi_past[ui]
            if tilt is not None:
                phi = phi + d
            if shift is not None:
                phi = phi + shift[ui]
            b[ui] = projops.apply(phi)
        self.bvec = self.reduce(b.reshape(-1))

    # ---- the reduced space
    def expand(self, x: np.ndarray) -> np.ndarray:
        gamma = np.zeros(self.nG); gamma[self.kept] = x[self.inv]
        return gamma

    def reduce(self, r: np.ndarray) -> np.ndarray:
        return np.bincount(self.inv, weights=r[self.kept], minlength=self.n)

    # ---- the operator
    def world_of(self, gamma: np.ndarray) -> np.ndarray:
        """sum_v Resp_v G gamma_v: the world (nP, N, ncol[, B]) of the strategy gamma (nU, nR, Nm[, B]) (Zpass excluded)."""
        Zd = None
        for vi in range(self.nU):
            W = self.resp.apply(vi, self.rowops.apply(gamma[vi]))
            Zd = W if Zd is None else Zd + W
        return Zd

    def apply(self, gamma: np.ndarray) -> np.ndarray:
        """Amat gamma on the full unknowns (nG,), or on a block of them (nG, B)."""
        single = gamma.ndim == 1
        G = gamma.reshape(self.nU, self.nR, self.Nm, -1)
        Zd = self.world_of(G)
        a = self.foc.atoms_of(Zd)
        out = np.zeros((self.nU, self.nR, self.Nm, G.shape[3]))
        for ui in range(self.nU):
            phi = self.foc.foc(ui, a)
            if self.tilt is not None:
                phi = phi + self.tilt.delta(ui, Zd, a, phi)
            out[ui] = self.projops.apply(phi)
        out = out.reshape(self.nG, -1)
        if self.mu:
            out = out + self.mu * self._prox_apply(G)
        return out[:, 0] if single else out

    def _prox_apply(self, G: np.ndarray) -> np.ndarray:
        """(nG, B): the proximal term's operator on the strategy G (nU, nR, Nm, B), the projection on the rows of the action
        kernel the map makes, P (G_rows gamma): the metric of _proximal."""
        return np.stack([self.projops.apply(self.rowops.apply(G[ui])) for ui in range(self.nU)]).reshape(self.nG, -1)

    def matvec(self, x: np.ndarray) -> np.ndarray:
        self.matvecs += 1
        return self.reduce(self.apply(self.expand(np.asarray(x, dtype=float).ravel())))

    def matrix(self, with_tilt: bool = False) -> np.ndarray:
        """The system on the kept unknowns (n, n), assembled from the operators' dense rows: Amat[u, v] =
        sum_k H_k (Fu_u Resp_v) G_k over the columns of the world, restricted to the kept unknowns with a
        corner group's columns summed and its equations summed.  A risk-averse agent's correction is not in it
        (solve() handles it by preconditioned GMRES) unless with_tilt, which adds it column by column (the
        tests' check of that solve)."""
        N, ncol, nU, nR, Nm, nG = self.N, self.ncol, self.nU, self.nR, self.Nm, self.nG
        c = self.c
        if c.past is not None and c.P_lo > 0:
            # freeze_before: the kept unknowns lie on the panels from t_lo on, where the free maps act, the world
            # responds and the first-order conditions are projected (a lagged atom's read before t_lo meets a zero
            # response); every operator is built on those nodes only and the kept system is assembled directly:
            # the whole strip's products never exist
            lo = c._panel_ranges[c.P_lo][0]
            act = slice(lo, N); world = np.concatenate([p * N + np.arange(lo, N) for p in range(self.nP)])
            Gk = self.rowops.dense(lo, scratch="foc_rows"); H = self.projops.dense(lo, scratch="foc_proj")
            Resp = [self.resp.dense(vi, lo)[world][:, act] for vi in range(nU)]
            blk = nR * Nm
            kp = [self.kept[(self.kept >= ui * blk) & (self.kept < (ui + 1) * blk)] - ui * blk for ui in range(nU)]
            off = np.cumsum([0] + [k.size for k in kp])
            A = np.zeros((self.kept.size, self.kept.size))
            Gr = [[Gk[k][act][:, kp[vi]] for vi in range(nU)] for k in range(ncol)]
            for ui in range(nU):
                Fu = self.foc.dense(ui, lo, scratch="foc_foc")[act][:, world]
                Hr = [H[kp[ui]][:, k * N + lo:(k + 1) * N] for k in range(ncol)]
                for vi in range(nU):
                    FR = Fu @ Resp[vi]
                    A[off[ui]:off[ui + 1], off[vi]:off[vi + 1]] = sum(Hr[k] @ (FR @ Gr[k][vi]) for k in range(ncol))
            return self._tie(A)
        # the dense operators in work buffers (made and dropped once per best response): the rows, the projection, each
        # control's response and one control's FOC operator at a time
        Gk = self.rowops.dense(scratch="foc_rows"); H = self.projops.dense(scratch="foc_proj")
        Resp = [self.resp.dense(vi, scratch=f"foc_resp{vi}") for vi in range(nU)]
        Amat = self._tilt_matrix() if (with_tilt and self.tilt is not None) else np.zeros((nG, nG))
        nz = [k for k in range(ncol) if np.any(Gk[k]) and np.any(H[:, k * N:(k + 1) * N])]
        if nz:
            n_nz = len(nz)
            H_nz = (H if n_nz == ncol else
                    np.concatenate([H[:, k * N:(k + 1) * N] for k in nz], axis=1))
            G_nz = Gk if n_nz == ncol else Gk[nz]
            blk = nR * Nm
            for ui in range(nU):
                Fu = self.foc.dense(ui, scratch="foc_foc")
                rows_u = slice(ui * blk, (ui + 1) * blk)
                for vi in range(nU):
                    FR = Fu @ Resp[vi]
                    FG = np.matmul(FR, G_nz).reshape(n_nz * N, blk)
                    Amat[rows_u, vi * blk:(vi + 1) * blk] += H_nz @ FG
        if self.mu:
            Amat += self.mu * self._prox_apply(np.eye(nG).reshape(nU, nR, Nm, nG))
        if self.kept.size == nG:                        # every unknown kept: no copy of Amat
            return self._tie(Amat)
        return self._tie(Amat[np.ix_(self.kept, self.kept)])

    def _tie(self, A: np.ndarray) -> np.ndarray:
        """Rm A Rm' (a corner group's columns and equations summed); with no ties (Rm the identity) the two sparse
        products are the identity's, 0 + 1 a entry by entry: A + 0.0 in place, the same to the bit."""
        if self.n == self.kept.size and np.array_equal(self.inv, np.arange(self.n)):
            A += 0.0
            return A
        from scipy.sparse import csr_matrix
        Rm = csr_matrix((np.ones(self.kept.size), (self.inv, np.arange(self.kept.size))), shape=(self.n, self.kept.size))
        return np.asarray(Rm @ A @ Rm.T)

    def _tilt_matrix(self) -> np.ndarray:
        """(nG, nG): the risk-averse correction's part of Amat, sum_u H (Delta_u (sum_v Resp_v G gamma_v)), applied to
        the identity a block of unknowns at a time (the correction is linear in the world, not diagonal in its columns)."""
        nG = self.nG; out = np.zeros((nG, nG)); step = self.tilt.chunk
        for j0 in range(0, nG, step):
            j1 = min(nG, j0 + step)
            E = np.zeros((nG, j1 - j0)); E[np.arange(j0, j1), np.arange(j1 - j0)] = 1.0
            Zd = self.world_of(E.reshape(self.nU, self.nR, self.Nm, -1))
            for ui in range(self.nU):
                out[ui * self.nR * self.Nm:(ui + 1) * self.nR * self.Nm, j0:j1] = self.projops.apply(self.tilt.delta(ui, Zd)).reshape(-1, j1 - j0)
        return out

    def _proximal(self) -> None:
        """The proximal best response of a risk-averse agent: argmin J_frozen(g) + mu/2 |a(g) - a_prev|^2, a(g) the action
        kernel the strategy g makes and a_prev the agent's action in the profile (the action iterate of the fixed point),
        measured on the rows: the system Amat + mu P G, the right-hand side moved by mu P a_prev (_prox_apply).  At a fixed
        point of the action iteration a(g) = a_prev exactly and the term vanishes, so the equilibrium is the same; what it
        changes is the iteration.  (Anchored at the profile's raw map instead, it did not vanish: the map a projection
        makes of an action is not the strategy that made it, and on Chapter 1's game the equilibrium moved by 4e-4.)

        Why: the frozen best response solves E^Q[C''] g = ..., the expected cost's Hessian under the tilted measure with
        the profile's K; the entropic cost's own Hessian adds theta Var^Q(C'), positive semidefinite, which freezing K
        drops.  E^Q[C''] can go singular at an equilibrium whose entropic cost is convex (Kyle-Back with a prior at eps
        0.05: its smallest eigenvalue falls from 2e-2 of the largest at theta 1 through zero at theta 1.58, where the
        iteration's Jacobian has a pole) and the frozen iteration cannot cross it; mu P G, positive, stands in for the
        dropped term.  mu is prox[0] times the ratio of the system's scale to the metric's (|z'Amat z| over z'P G z on
        four fixed Rademacher probes).  Solved without it on a transition's frozen panels (a risk-averse agent has no
        such past)."""
        rel, a_prev = self.prox
        c = self.c
        if c.past is not None and c.P_lo > 0:
            return
        z = np.where(np.random.default_rng(0).random((self.n, 4)) < 0.5, -1.0, 1.0)
        Zf = np.zeros((self.nG, 4)); Zf[self.kept] = z[self.inv]
        sA = float(sum(abs(z[:, j] @ self.reduce(self.apply(Zf[:, j]))) for j in range(4)))
        sP = float(sum(abs(Zf[:, j] @ self._prox_apply(Zf[:, j].reshape(self.nU, self.nR, self.Nm, 1))[:, 0]) for j in range(4)))
        if not (sA > 0 and sP > 0):
            return
        self.mu = float(rel) * sA / sP
        pa = np.stack([self.projops.apply(np.asarray(a_prev[ui], dtype=float)) for ui in range(self.nU)]).reshape(-1)
        self.bvec = self.bvec - self.mu * self.reduce(pa)

    # ---- the preconditioner: the time-row-diagonal part of the operator
    def preconditioner(self):
        """Per time row (p, it) the block kron(Q_l, sum_k H_k D_l G_k) summed over the controls' own lags l on the
        row's kept unknowns (tied at the corners), LU-factored: [(reduced indices, lu)]."""
        c = self.c; g = c.g; N, Nm, nR, nU = self.N, self.Nm, self.nR, self.nU
        Ql = self._lag_forms()
        shifts = [c.panel_shift(c.rows[self.agent.name][r][3]) if c.rows[self.agent.name][r][3] > 0 else 0 for r in range(nR)]
        panel = PanelRows(self.solver, self.rowops, shifts)
        getrf, gecon = get_lapack_funcs(("getrf", "gecon"), (np.zeros((1, 1)),))
        hrows: Dict[tuple, tuple] = {}                          # (panel, row) -> the projection's rows of the row's map panel
        kept_pos = np.full(self.nG, -1, dtype=int); kept_pos[self.kept] = np.arange(self.kept.size)
        blocks = []
        ranges = c._panel_ranges
        for (p, it), idx in sorted(c.trow_by_pit.items()):
            if c.past is not None and (p >= c.P_T or p < c.P_lo):
                continue
            lo, hi = ranges[p]
            parts = []                                          # (row, map unknowns of the row at this time row)
            for r in range(nR):
                if p - shifts[r] < 0:
                    continue
                cr = [r * Nm + c.trow_by_pit[(p - shifts[r], it)]]
                if c.n_init:
                    cr.append(np.array([r * Nm + N + (p - shifts[r]) * g.nt + it]))
                parts.append((r, np.concatenate(cr)))
            if not parts:
                continue
            cols = np.concatenate([cr for _, cr in parts])
            P = self._time_row_block(p, idx, lo, hi, parts, cols, shifts, panel, hrows, Ql)
            # the kept unknowns of the block, tied at the corners
            full = np.concatenate([ui * nR * Nm + cols for ui in range(nU)])
            kp = kept_pos[full]
            sel = np.where(kp >= 0)[0]
            if sel.size == 0:
                continue
            uniq, loc = np.unique(self.inv[kp[sel]], return_inverse=True)
            B = P[np.ix_(sel, sel)]
            if uniq.size < sel.size:                            # corner ties: their columns and equations summed
                Rm = np.zeros((sel.size, uniq.size)); Rm[np.arange(sel.size), loc] = 1.0
                B = Rm.T @ B @ Rm
            # LAPACK's getrf, what lu_factor calls (an exactly zero pivot is caught by the condition test below)
            lu_, piv, info = getrf(B)
            if info < 0:
                raise ValueError(f"getrf: illegal value in argument {-info}")
            lu = (lu_, piv)
            rcond = float(gecon(lu[0], np.linalg.norm(B, 1))[0])
            if not rcond > self.solver.FOC_RCOND:
                # the dense path's condition test on the whole system, here on its time-row blocks (the causes named are the
                # same: a control with no quadratic term in its current value, two rows carrying the same information)
                raise ValueError(singular_system_message(self.agent.name) +
                                 f" (reciprocal condition estimate {rcond:.1e} of the time-row block at t = {g.t[idx[0]]:g})")
            self.block_rcond = min(self.block_rcond, rcond)
            blocks.append((uniq, lu))
        return blocks

    def _lag_forms(self) -> Dict[float, tuple]:
        """{lag l: (e^{-rho l} Q_l, D_l)} over the controls' own lags (FocOps.own_lags): Q_l the block of Q on the
        controls' atoms (u, l), (v, l), D_l where the lag's read exists (_lag_read); a lag whose block is zero is
        left out."""
        atoms, Q = self.foc.atoms, self.foc.Q
        ctrl = list(self.agent.controls); nU = self.nU
        composite = self.c.composite or {}
        Ql = {}
        for l, w in self.foc.own_lags().items():
            M = np.zeros((nU, nU))
            for ui, u in enumerate(ctrl):
                for vi, v in enumerate(ctrl):
                    if (u, l) in atoms and (v, l) in atoms:
                        M[ui, vi] = Q[atoms.index((u, l)), atoms.index((v, l))]
            if l == 0.0 and any(composite.get(u) for u in ctrl):
                # a control that draws instant reactions (a quote the traders see at once) moves them at its own node:
                # its instantaneous curvature is c_u' Q c_v over the spike with the reactions, as FocOps.inst puts it in
                # the operator.  With the own square alone, a quote with none (Chapter 6's market maker, whose curvature
                # is the orders it draws) had a zero block at t = 0 and the Krylov path refused a regular system
                C = np.zeros((nU, len(atoms)))
                for ui, u in enumerate(ctrl):
                    for x, coef in (composite.get(u) or {u: 1.0}).items():
                        if (x, 0.0) in atoms:
                            C[ui, atoms.index((x, 0.0))] += coef
                M = C @ Q @ C.T
            if np.any(M):
                Ql[l] = (w * M, self._lag_read(l))
        return Ql

    def _time_row_block(self, p: int, idx: np.ndarray, lo: int, hi: int, parts, cols: np.ndarray, shifts, panel: PanelRows,
                        hrows: Dict[tuple, tuple], Ql) -> np.ndarray:
        """P (nU ncols, nU ncols): the block kron(Q_l, sum_k H_k D_l G_k) of one time row on its map unknowns cols
        (parts: per seen row r its unknowns), summed over the lags of Ql, from the rows of G_k at the action
        nodes idx (panel.sub) and the rows of H_k at the map nodes (projops.rows per (panel, row), kept in hrows
        while the panel lasts)."""
        c = self.c; N, Nm, nU = self.N, self.Nm, self.nU
        ranges = c._panel_ranges
        Gsub = panel.sub(idx, cols)                                                  # (ncol, nidx, ncols)
        Hsub = np.zeros((self.ncol, cols.size, idx.size))                            # the projection's rows at the map nodes
        pos = 0
        for r, cr in parts:
            if (p, r) not in hrows:
                if any(k[0] != p for k in hrows):
                    hrows.clear()
                lo_r, hi_r = ranges[p - shifts[r]]
                hrows[(p, r)] = (lo_r, self.projops.rows(r, lo_r, hi_r, lo, hi))
            lo_r, (flow, disc) = hrows[(p, r)]
            nf = int(np.sum(cr < r * Nm + N))
            Hsub[:, pos:pos + nf] = flow[:, cr[:nf] - r * Nm - lo_r][:, :, idx - lo]
            if disc is not None and nf < cr.size:
                Hsub[:, pos + nf:pos + cr.size] = disc[:, cr[nf:] - r * Nm - N][:, :, idx - lo]
            pos += cr.size
        P = np.zeros((nU * cols.size, nU * cols.size))
        for l, (M, D) in Ql.items():
            S = np.zeros((cols.size, cols.size))
            Dl = D[idx]
            for k in range(self.ncol):
                S += Hsub[k] @ (Dl[:, None] * Gsub[k])
            P += M[0, 0] * S if M.shape == (1, 1) else np.kron(M, S)          # one control: the kron is the scaling
        return P

    def _lag_read(self, l: float) -> np.ndarray:
        """D_l (N,): where the control's read l later of its own map shifted back by l exists (1 inside, 0
        past the horizon or the window): the row sums of read(-l, -l) map_shift(l)."""
        if l == 0.0:
            return np.ones(self.N)
        return np.asarray((self.c.read_sparse(-l, -l) @ self.c.map_shift_sparse(l)).sum(axis=1)).ravel()

    def solve(self, x0: Optional[np.ndarray] = None):
        """gamma (nU, nR, Nm) solving the system, and the GMRES iteration count (0 when factored).  Within
        settings.foc_dense_max the system is assembled (matrix) and factored, a singular one refused by the
        condition estimate of _solve_regular; beyond, GMRES to settings.foc_krylov_tol (relative to the
        right-hand side) from the warm start x0 (a full gamma), a system that does not converge within
        foc_krylov_maxiter iterations raising the ValueError of a singular system."""
        n = self.n
        st = self.solver.settings
        tol, maxiter = st.foc_krylov_tol, st.foc_krylov_maxiter
        if self.prox is not None and not self.mu:
            self._proximal()
        if not self.solver.foc_free:
            A0 = self.matrix()
            if self.tilt is None:
                x = self.solver._solve_regular(self.agent, A0, -self.bvec)
                self.iterations = 0; self.residual = 0.0
                return self.expand(x).reshape(self.nU, self.nR, self.Nm), 0
            # a risk-averse agent: the risk-neutral system factored (its condition refused as always) preconditions GMRES
            # on the whole one, whose correction is applied (one application of Delta per iteration)
            lu = self.solver._factor_regular(self.agent, A0)
            prec = lambda r: lu_solve(lu, np.asarray(r, dtype=float).ravel(), check_finite=False)       # noqa: E731
        else:
            # the time-row blocks of the last best response of this agent while its GMRES count stays within PREC_GROWTH of
            # the count they were built at (they move with the maps by the outer residual, and a warm start near the fixed
            # point needs a few steps whatever): their build was 8-15% of a matrix-free finite solve.  A fresh build at a
            # cold start, for the equilibrium's decomposition, and when the count grows; its condition test with it.
            cache = self.solver.__dict__.setdefault("_prec_cache", {})
            hit = cache.get(self.agent.name)
            reuse = (hit is not None and x0 is not None and not self.fresh_preconditioner
                     and hit[2] <= self.PREC_GROWTH * hit[1] + 2)
            blocks = hit[0] if reuse else self.preconditioner()
            # LAPACK's getrs on each block's factors: what lu_solve calls, without its checks and wrappers (a few
            # microseconds a block, and a GMRES iteration solves every time row's block)
            getrs, = get_lapack_funcs(("getrs",), (np.zeros((1, 1)),))

            def prec(r):
                r = np.asarray(r, dtype=float).ravel(); x = r.copy()
                for (ix, (lu, piv)) in blocks:
                    x[ix], info = getrs(lu, piv, r[ix])
                    if info != 0:
                        raise ValueError(f"getrs: illegal value in argument {-info}")
                return x
        b = -self.bvec
        bn = float(np.linalg.norm(b))
        if bn == 0.0:
            return np.zeros((self.nU, self.nR, self.Nm)), 0
        xs = None
        if x0 is not None:
            xs = np.asarray(x0, dtype=float).ravel()[self.kept]
            xs = np.bincount(self.inv, weights=xs, minlength=n) / np.maximum(np.bincount(self.inv, minlength=n), 1)
        self.matvecs = 0
        restart = min(maxiter, 300)                       # scipy's maxiter counts the restarts
        # _gmres_left is scipy's left-preconditioned GMRES step for step, with each cycle's residual taken from the
        # products the cycle made rather than a product of its own, and no product to check the answer: that
        # residual is the check (within 1e-16 of |b| of a true product's)
        x = np.zeros(n) if xs is None else xs.copy()
        r = b.copy() if xs is None else b - self.matvec(x)
        atol = tol * bn
        if self.tilt is not None and xs is not None:
            # a risk-averse agent, warm-started: the residual is reduced by RISK_KRYLOV_REDUCTION from the warm
            # start's (or to foc_krylov_tol of the right-hand side, whichever is larger): far from the equilibrium the
            # warm start is far from this response and 1e-12 of b is precision the next best response discards; near
            # it the warm start's residual is small and the floor is foc_krylov_tol as before
            red = getattr(self.solver, "_risk_krylov_reduction", None) or self.RISK_KRYLOV_REDUCTION
            atol = max(atol, red * float(np.linalg.norm(r)))
        if self.tilt is not None:
            # a risk-averse agent: a cycle often stops early on the preconditioned residual (the risk-neutral LU leaves the
            # true one larger), and two cycles (maxiter / restart) left a warm-started solve short of its target near
            # the fixed point (Kyle-Back, eps 0.05, theta 1.75: 6.6e-7 after 9 steps); cycles until maxiter steps instead
            x, rnorm, self.iterations = _gmres_left(self.matvec, prec, b, x, r, atol, restart, maxiter, max_steps=maxiter)
        else:
            x, rnorm, self.iterations = _gmres_left(self.matvec, prec, b, x, r, atol, restart, -(-maxiter // restart))
        if self.solver.foc_free:
            cache[self.agent.name] = (blocks, hit[1], self.iterations) if reuse else (blocks, self.iterations, self.iterations)
        resid = rnorm / bn
        atol_rel = atol / (10.0 * bn)                   # the check below: 10 times the tolerance, relative to b
        if not resid <= 10 * max(tol, atol_rel) and self.solver.foc_free and reuse:
            # Stale cached preconditioner failed to converge: rebuild fresh preconditioner and retry once.
            cache.pop(self.agent.name, None)
            blocks = self.preconditioner()
            x = np.zeros(n) if xs is None else xs.copy()
            r = b.copy() if xs is None else b - self.matvec(x)
            if self.tilt is not None:
                x, rnorm, self.iterations = _gmres_left(self.matvec, prec, b, x, r, atol, restart, maxiter, max_steps=maxiter)
            else:
                x, rnorm, self.iterations = _gmres_left(self.matvec, prec, b, x, r, atol, restart, -(-maxiter // restart))
            cache[self.agent.name] = (blocks, self.iterations, self.iterations)
            resid = rnorm / bn
        self.residual = resid
        if not resid <= 10 * max(tol, atol_rel):
            raise ValueError(singular_system_message(self.agent.name) +
                             f" (GMRES did not converge: relative residual {resid:.1e} after {self.iterations} iterations)")
        return self.expand(x).reshape(self.nU, self.nR, self.Nm), self.iterations


def _gmres_left(matvec, psolve, b: np.ndarray, x: np.ndarray, r: np.ndarray, atol: float, restart: int, maxiter: int,
                max_steps: Optional[int] = None):
    """scipy.sparse.linalg.gmres (1.18) with the preconditioner psolve on the left: the same Arnoldi steps (modified
    Gram-Schmidt, Givens rotations), the same inner tolerance and its control, so the same iterates, from x with its
    residual r = b - A x given.  One difference: scipy checks each cycle's solution with a product of its own, b - A x;
    here that residual is r - (A V) y from the products the cycle made (A V, kept), the same vector up to round-off,
    so a solve costs one product fewer.  Returns (x, the norm of its residual, the Arnoldi steps taken)."""
    n = b.size
    eps = np.finfo(float).eps
    bnrm2 = float(np.linalg.norm(b))
    ptol_max_factor = 1.0
    ptol = float(np.linalg.norm(psolve(b))) * min(ptol_max_factor, atol / bnrm2)
    rnorm = float(np.linalg.norm(r))
    if rnorm < atol:
        return x, rnorm, 0
    lartg = get_lapack_funcs("lartg", dtype=x.dtype)
    v = np.empty([restart + 1, n]); av = np.empty([restart, n])
    h = np.zeros([restart, restart + 1]); givens = np.zeros([restart, 2])
    steps = 0; presid = 0.0
    for _ in range(maxiter):
        v[0, :] = psolve(r)
        tmp = np.linalg.norm(v[0, :])
        v[0, :] *= (1 / tmp)
        S = np.zeros(restart + 1); S[0] = tmp
        breakdown = False
        for col in range(restart):
            av[col, :] = matvec(v[col, :])
            w = psolve(av[col, :])
            h0 = np.linalg.norm(w)
            for k in range(col + 1):
                tmp = np.dot(v[k, :], w)
                h[col, k] = tmp
                w -= tmp * v[k, :]
            h1 = np.linalg.norm(w)
            h[col, col + 1] = h1
            v[col + 1, :] = w[:]
            if h1 <= eps * h0:
                h[col, col + 1] = 0
                breakdown = True
            else:
                v[col + 1, :] *= (1 / h1)
            for k in range(col):
                c, s = givens[k, 0], givens[k, 1]
                n0, n1 = h[col, [k, k + 1]]
                h[col, [k, k + 1]] = [c * n0 + s * n1, -s.conj() * n0 + c * n1]
            c, s, mag = lartg(h[col, col], h[col, col + 1])
            givens[col, :] = [c, s]
            h[col, [col, col + 1]] = mag, 0
            tmp = -np.conjugate(s) * S[col]
            S[[col, col + 1]] = [c * S[col], tmp]
            presid = np.abs(tmp)
            steps += 1
            if presid <= ptol or breakdown:
                break
        if h[col, col] == 0:
            S[col] = 0
        y = np.zeros([col + 1])
        y[:] = S[:col + 1]
        for k in range(col, 0, -1):
            if y[k] != 0:
                y[k] /= h[k, k]
                tmp = y[k]
                y[:k] -= tmp * h[k, :k]
        if y[0] != 0:
            y[0] /= h[0, 0]
        x += y @ v[:col + 1, :]
        r = r - y @ av[:col + 1, :]
        rnorm = float(np.linalg.norm(r))
        if rnorm <= atol or breakdown or (max_steps is not None and steps >= max_steps):
            break
        elif presid <= ptol:
            ptol_max_factor = max(eps, 0.25 * ptol_max_factor)
        else:
            ptol_max_factor = min(1.0, 1.5 * ptol_max_factor)
        ptol = presid * min(ptol_max_factor, atol / rnorm)
    return x, rnorm, steps


def best_response(solver, agent: Agent, maps: Dict[str, np.ndarray], want_decomp: bool = False, project: bool = True):
    """SpectralFiniteSolver.best_response (with or without a past): the passive world and the impulse responses
    from the closed loop, the operators on the passive rows, the FOC system solved (factored or by GMRES), the
    world of the response and the projection of the action kernels on the seen rows."""
    c = solver.c; N, ncol = c.N, c.ncol
    nU = len(agent.controls); nP = len(c.prim)
    # the on-path world is built with the ordinary spike responses R0 (the others' filters); the first-order
    # condition and the second-order form see the agent's deviations answered by the players privy to them (R)
    Zpass, R0 = solver._spikes(c, maps, agent)
    R = solver._impulse_responses(agent, maps, R0)
    Roff = R
    if c.cont is not None:                       # the envelope responses: the agent's own reaction off on the buffer too
        Roff = c.closed_loop(maps, excluded=agent.name, impulse_controls=agent.controls, own_frozen=False)[:, ncol:]
        Roff = solver._impulse_responses(agent, maps, Roff)
    Zpass = solver._passive_world(agent, maps, Zpass, R0)
    resp = instant_resp(solver, agent, RespOps(solver, agent, R0))
    if isinstance(resp, InstantResp):
        # the agent's own instant reactions (h times the levels it sees) are part of its passive world: its map is off,
        # the reaction its loss fixes is not; its best response is its map on the rows of that world
        Zpass = resp.close(Zpass.reshape(nP, N, ncol)).reshape(nP * N, ncol)
    ytil, yinst = solver._passive_rows(agent, Zpass)
    rowops = RowOps(solver, agent, ytil, yinst)
    projops = ProjOps(solver, agent, ytil, yinst)
    fixed = getattr(solver, "_fixed_actions", {}).get(agent.name)
    if fixed is not None:
        # freeze_before: the agent's own actions on the fixed panels are known; their response joins the passive
        # world the first-order conditions see (the right-hand side, the loss atoms), while the rows the free map
        # unknowns read stay the ones with the agent's strategy off everywhere on [0, T]: the same representation
        # as the whole strip's solve, whose fixed point this reproduces with the early unknowns moved to the right
        Zp = Zpass.reshape(nP, N, ncol).copy()
        for ui in range(nU):
            Zp += resp.apply(ui, fixed[ui])
        Zpass = Zp.reshape(nP * N, ncol)
    foc = FocOps(solver, agent, Roff)
    phi_past = solver._foc_affine(agent, foc)
    tilt = shift = None
    if agent.risk_aversion:
        if solver.settings.risk_planning == "consistent":
            shift = solver._consistent_shift(agent, maps)
        else:
            tilt = solver._tilt(agent, maps, foc, Roff)
    prox = None
    profile = getattr(solver, "_profile_actions", None)          # the action iterate (EngineBase.response_actions)
    if (tilt is not None or shift is not None) and getattr(solver, "_risk_prox", None) and not want_decomp \
            and profile is not None and profile.get(agent.name) is not None:
        prox = (solver._risk_prox, profile[agent.name])         # the retry of a risk-averse solve (SpectralFiniteSolver._risk_solve)
    system = FocSystem(solver, agent, rowops, projops, resp, foc, Zpass, phi_past, tilt, shift, prox)
    system.fresh_preconditioner = want_decomp
    gamma, iters = system.solve(solver._last_gamma.get(agent.name))
    if solver.foc_free or tilt is not None:
        solver._last_gamma[agent.name] = gamma
        solver._krylov_log.append((agent.name, iters, system.residual))
    cact = np.stack([rowops.apply(gamma[ui]) for ui in range(nU)])          # (nU, N, ncol)
    Zfull = Zpass.reshape(nP, N, ncol).copy()
    for ui in range(nU):
        Zfull += resp.apply(ui, cact[ui])
    Zfull = Zfull.reshape(nP * N, ncol)
    if c.cont is not None or isinstance(resp, InstantResp):
        # the action on the buffer (the frozen map's) is in the world, not in gamma; so is an instant reaction
        cact = np.stack([Zfull[c.block(u)] for u in agent.controls])
    out = {"gamma": gamma, "action": cact, "Zfull": Zfull, "krylov": iters}
    system.Zfull = Zfull                          # the world a risk-averse agent's second-order probe differentiates J in
    if want_decomp:
        if R is not R0:
            # the second-order form is about deviations; a monitored R carries an instant observer's own reactions
            system.resp = RespOps(solver, agent, R, keep_own=isinstance(resp, InstantResp))
        _decompose(solver, agent, out, system, maps)
        if phi_past is not None:
            for ui, u in enumerate(agent.controls):
                for part in ("foc", "physical"):
                    out["decomp"][u][part] = out["decomp"][u][part] + phi_past[ui]
    return (solver._project(agent, Zfull, solver._map_part(agent, Zfull, cact)) if project else None), out


def _decompose(solver, agent: Agent, out: dict, system: FocSystem, maps) -> None:
    """The second-order check on the operators' form and the FOC decomposition (foc / physical / wedge, the
    physical part through the impulse responses with every reaction off)."""
    c = solver.c; ncol = c.ncol; N = c.N; nP = len(c.prim)
    Zfull = out["Zfull"].reshape(nP, N, ncol)
    out["second_order"] = solver._shared_second_order(agent, lambda: _second_order(solver, agent, system))
    fphys = FocOps(solver, agent, solver._physical_responses(agent, ncol))
    a = system.foc.atoms_of(Zfull); ap = fphys.atoms_of(Zfull)
    dec = {}
    for ui, u in enumerate(agent.controls):
        phi = system.foc.foc(ui, a); phi_phys = fphys.foc(ui, ap)
        dec[u] = {"foc": phi, "physical": phi_phys, "wedge": phi - phi_phys}
        if system.tilt is not None or system.shift is not None:
            # a risk-averse agent: the kernel whose projection vanishes is S f, the risk-neutral one plus the
            # correction (risk.py; under consistent planning the shift frozen at the profile); physical + wedge + risk = foc
            risk = (system.tilt.delta(ui, Zfull) + system.tilt.delta_const(ui)) if system.tilt is not None else system.shift[ui]
            dec[u]["risk"] = risk
            dec[u]["foc"] = phi + risk
    out["decomp"] = dec


def _second_order(solver, agent: Agent, system: FocSystem) -> Optional[dict]:
    """_curvature_form's check, deferred to the first read of its numbers when the loss form is positive semidefinite
    (EngineBase._lazy_curvature: the check passes by that certificate; a risk-averse agent's form is then the bound
    "entropic").  The deferred form keeps only the operators it reads (the responses, the row operators and the loss
    atoms), not the best response's whole system."""
    if not solver._curvature_certified(agent):
        return _curvature_form(solver, agent, system)
    from types import SimpleNamespace
    held = SimpleNamespace(nU=system.nU, nR=system.nR, Nm=system.Nm, nG=system.nG, resp=system.resp, rowops=system.rowops,
                           foc=system.foc, tilt=None, shift=None)
    held.world_of = lambda gamma: FocSystem.world_of(held, gamma)             # the Lanczos branch's operator (_form_matvec)
    averse = system.tilt is not None or getattr(system, "shift", None) is not None
    out = solver._lazy_curvature(agent, lambda: _curvature_form(solver, agent, held, averse=averse, psd=True),
                                 {"bound": "entropic"} if averse else None)
    return out


def _curvature_form(solver, agent: Agent, system: FocSystem, averse: bool = False, psd: bool = False) -> Optional[dict]:
    """The second-order check (EngineBase._second_order's contract) on the operators: the form M = T' G T on
    the kept strategy, T the strategy -> world map (RowOps then RespOps), G the loss form (the atoms' kernels
    under Q and the sparse mass; a past's initial columns under the point form of the line s = 0, the time
    weights on the diagonal, as expected_cost integrates them).  Within second_order_dense the form is
    assembled from the operators' dense rows (_dense_form) and diagonalised; beyond, its extreme eigenvalues
    come from Lanczos on the matvec of the applied operators."""
    c = solver.c
    nU = system.nU
    idx = np.where(np.tile(solver._identified(agent), nU))[0]
    atoms, Q, _ = c.loss[agent.name]
    n = idx.size
    V = None
    if n <= solver.SECOND_ORDER_DENSE:
        Mfull = symmetrize(_dense_form(solver, agent, system, idx))
        ext = psd_extremes(Mfull) if psd and n >= PSD_EXTREMES_MIN else None     # a certified form (Curvature), large
        if ext is None and psd and n >= PSD_EXTREMES_MIN:
            Mfull = symmetrize(_dense_form(solver, agent, system, idx))       # its Cholesky failed (and consumed it)
        if ext is not None:
            (lo, hi), Mfull = ext, None
        elif not averse and system.tilt is None and getattr(system, "shift", None) is None:
            # LAPACK's syevd on the form itself (numpy's eigvalsh copies it: n^2 more at the peak); the directions are
            # asked of it only for a risk-averse agent's probe, below
            from scipy.linalg import eigh
            w = eigh(Mfull, eigvals_only=True, overwrite_a=True, check_finite=False, driver="evd")
            Mfull = None
        else:
            w = np.linalg.eigvalsh(Mfull)
        if ext is None:
            lo, hi = float(w[0]), float(w[-1])
    else:
        matvec = _form_matvec(solver, agent, system, idx)
        res = solver._lanczos_extremes(lambda v: matvec(v)[:, 0], n)
        if "message" in res:
            return res
        lo, hi = res["lo"], res["hi"]
    scale = max(abs(lo), abs(hi), 1e-300)
    out = {"min": lo / scale, "max": hi / scale, "ok": bool(lo >= -solver.SECOND_ORDER_TOL * scale), "converged": True}
    if averse or system.tilt is not None or getattr(system, "shift", None) is not None:
        # the entropic cost's curvature along a change d of the strategy is E^Q[C''] + theta Var^Q(C') >= E^Q[C''] =
        # tr(S B_d) >= tr(B_d) = E[C''], the form above, when the loss Hessian is positive semidefinite (B_d >= 0 and
        # S = (I - theta K)^-1 >= I): the expected cost's curvature is then a lower bound of the objective's
        QT = ((c.terminal or {}).get(agent.name) or (None, None, None))[1]
        psd = all(M is None or np.asarray(M).size == 0 or np.linalg.eigvalsh(0.5 * (M + M.T))[0] >= -1e-12 * max(1.0, np.abs(M).max())
                  for M in (Q, QT))
        if not psd:
            # no bound: the entropic cost itself, by its second differences in the world along the expected cost's lowest
            # and highest directions (the directions where a minimum is lost first, and the scale)
            if n <= solver.SECOND_ORDER_DENSE:
                V = np.linalg.eigh(Mfull)[1]                        # the directions (the eigenvalues above, eigvalsh's)
            if V is None or getattr(system, "Zfull", None) is None:
                return {"min": None, "max": None, "ok": None, "converged": False,
                        "message": f"{agent.name} is risk averse and its loss Hessian is not positive semidefinite: the expected cost's "
                                   "curvature does not bound the entropic cost's, and the strategy is too large for its probe "
                                   "(second_order_dense)"}
            return _entropic_probe(solver, agent, system, idx, V, lo / scale)
        out["bound"] = "entropic"          # the form is the expected cost's, a lower bound of the entropic cost's curvature
    return out


def _form_matvec(solver, agent: Agent, system: FocSystem, idx: np.ndarray):
    """The second-order form M = T' G T on the kept strategies idx as a block product, V (n, B) -> M V (n, B): the
    strategy's world through the row and response operators (FocSystem.world_of), the loss form on it (the atoms'
    kernels under Q and the sparse mass; a past's initial columns under the point form of the line s = 0; the
    terminal loss at T) and back through the adjoints."""
    c = solver.c
    nW, ncol, N, nP = c.nW, c.ncol, c.N, len(c.prim)
    nU, nR, Nm = system.nU, system.nR, system.Nm
    atoms, Q, _ = c.loss[agent.name]
    mass = c.cost_mass_sparse()
    imass = c.time_mass(c.rho)[:c.Nd] if ncol > nW else None
    AO = system.foc.AO

    mf = system.foc.m_flow
    terminal = (c.terminal or {}).get(agent.name)
    if terminal:
        IT, wT = c.terminal_quadrature
        tform = np.exp(-c.rho * c.T) * (IT.T @ (wT[:, None] * IT.toarray()))     # N x N: e^{-rho T} int f(T, T - s) g(T, T - s) ds
        tAO = system.foc.AO[mf:]
        if ncol > nW:
            r = c.terminal_point.toarray()
            tpoint = np.exp(-c.rho * c.T) * (r.T @ r)                           # N x N: e^{-rho T} f(T) g(T) on the line s = 0

    def GT(Zd):                                     # the loss form on the world (nP, N, ncol, B), column by column
        b = np.tensordot(Q, system.foc.atoms_of(Zd)[:mf], axes=1)      # (m, N, ncol, B)
        B = b.shape[3]
        Mb = np.zeros_like(b)
        for j in range(len(atoms)):
            Mb[j, :, :nW] = (mass @ b[j, :, :nW].reshape(N, -1)).reshape(N, nW, B)
        if imass is not None:
            Mb[:, c.diag, nW:] = imass[None, :, None, None] * b[:, c.diag, nW:]
        out = np.zeros((nP, N, ncol, B))
        for j, (p, A) in enumerate(AO[:mf]):
            out[p] += (A.T @ Mb[j].reshape(N, -1)).reshape(N, ncol, B)
        if terminal:                                # the terminal loss's form on the shocks' columns
            zt = system.foc.atoms_of(Zd)[mf:]
            bt = np.tensordot(terminal[1], zt, axes=1)
            for j, (p, A) in enumerate(tAO):
                Mt = (tform @ bt[j, :, :nW].reshape(N, -1)).reshape(N, nW, B)
                out[p, :, :nW] += (A.T @ Mt.reshape(N, -1)).reshape(N, nW, B)
                if ncol > nW:                       # the initial shocks' columns at T: the point form of the corner
                    Mi = (tpoint @ bt[j, :, nW:].reshape(N, -1)).reshape(N, ncol - nW, B)
                    out[p, :, nW:] += (A.T @ Mi.reshape(N, -1)).reshape(N, ncol - nW, B)
        return out

    def matvec(V):                                  # the form on a block of kept strategies (n, B)
        V = np.asarray(V, dtype=float)
        V = V.reshape(-1, 1) if V.ndim == 1 else V
        full = np.zeros((nU * nR * Nm, V.shape[1])); full[idx] = V
        GZ = GT(system.world_of(full.reshape(nU, nR, Nm, -1)))
        out = np.zeros((nU, nR, Nm, V.shape[1]))
        for ui in range(nU):
            out[ui] = system.rowops.adjoint(system.resp.adjoint(ui, GZ))
        return out.reshape(nU * nR * Nm, -1)[idx]
    return matvec


def _entropic_probe(solver, agent: Agent, system: FocSystem, idx: np.ndarray, V: np.ndarray, rn_min: float, h: float = 1e-3) -> dict:
    """The second-order check of a risk-averse agent whose loss Hessian is indefinite (Kyle's D P): the expected cost's form
    bounds nothing there, so the entropic cost J itself is probed, its second difference (J(Z + h dZ) - 2 J(Z) + J(Z - h dZ)) /
    h^2 in the world Z of the best response along dZ = the world of the form's lowest eigenvector (where a minimum is lost
    first) and, for the scale, of its highest.  "min" is the lowest one's curvature over the highest's (the expected cost's
    relative minimum is "expected_min"); a negative one means the entropic cost has no minimum in the agent's own strategy
    there: its risk-averse best response is a saddle.  A check along one direction: it can find a loss of the minimum, not
    prove its absence."""
    from .risk import RiskBreakdown
    c = solver.c; nP, N, ncol = len(c.prim), c.N, c.ncol
    Z = np.asarray(system.Zfull).reshape(nP, N, ncol)

    def J(Zx):
        W = Zx.reshape(nP * N, ncol)
        return solver.risk_report(agent, W, solver.expected_cost(agent, W))["entropic"]
    curv = []
    try:
        J0 = J(Z)
        for v in (V[:, 0], V[:, -1]):
            full = np.zeros(system.nG); full[idx] = v
            dZ = system.world_of(full.reshape(system.nU, system.nR, system.Nm))
            dZ = dZ / max(1e-300, float(np.abs(dZ).max()))
            curv.append((J(Z + h * dZ) - 2.0 * J0 + J(Z - h * dZ)) / h ** 2)
    except RiskBreakdown as exc:
        return {"min": None, "max": None, "ok": False, "converged": True, "expected_min": rn_min,
                "message": f"{agent.name}'s entropic cost is infinite next to its best response (theta lambda_max "
                           f"{exc.theta * exc.lam_max:.3f}): no minimum there"}
    top = max(abs(curv[1]), 1e-300)
    rel = curv[0] / top
    return {"min": rel, "max": curv[1] / top, "ok": bool(rel >= -solver.SECOND_ORDER_TOL), "converged": True,
            "expected_min": rn_min, "bound": "probe",
            **({} if rel >= -solver.SECOND_ORDER_TOL else
               {"message": f"{agent.name}'s entropic cost is concave along the expected cost's lowest direction (curvature {rel:.1e} of "
                           f"the highest; the expected cost's own {rn_min:.1e}): its risk-averse best response is a saddle"})}


def _dense_form(solver, agent: Agent, system: FocSystem, idx: np.ndarray) -> np.ndarray:
    """The second-order form on the kept strategies idx, (n, n), from the operators' dense rows: M[u, v] =
    sum_k G_k' (Resp_u' G_(k) Resp_v) G_k with G_(k) the column's loss form (the channels': the atoms' reads
    under kron(Q, mass); an initial shock's: under the point mass of the line s = 0), the inner form H_uv
    N x N through the responding primaries' nodes only, and the sum over the columns of one loss form one
    product of the stacked row operators restricted per column to the rows whose block of G_k is not zero."""
    from scipy.sparse import diags
    c = solver.c; N, nW, ncol, nP = c.N, c.nW, c.ncol, len(c.prim)
    nU, nR, Nm = system.nU, system.nR, system.Nm
    atoms, Q, _ = c.loss[agent.name]
    AO = system.foc.AO
    Resp = [system.resp.dense(ui) for ui in range(nU)]                                          # (nP N, N)

    def block_mass(mass):
        """mass (block diagonal by piece, cost_mass_sparse) as the product with its dense diagonal blocks, one batched
        product when the pieces are of one size and in order; else as the dense matrix."""
        pcs = sorted((pc.offset, pc.n) for pc in c.g.pieces)
        n0 = pcs[0][1] if pcs else 0
        if pcs and all(o == i * n0 and n == n0 for i, (o, n) in enumerate(pcs)) and len(pcs) * n0 == N:
            Mb = np.stack([mass[o:o + n0, o:o + n0].toarray() for o, _ in pcs])
            if sum(np.count_nonzero(b) for b in Mb) == mass.count_nonzero():
                P = len(pcs)
                return lambda Y: (Mb @ Y.reshape(P, n0, -1)).reshape(N, -1)
        Md = mass.toarray()
        return lambda Y: Md @ Y

    def loss_form(mass, Q=Q, AO=AO[:system.foc.m_flow]):                                       # AO' kron(Q, mass) AO, applied
        mass_at = block_mass(mass)
        def apply(X):                                                                           # to X (nP N, B): (nP N, B)
            out = np.zeros((nP * N, X.shape[1]))
            MA = {}                                                                             # mass Aj X_(p2), each once
            for i, (p, Ai) in enumerate(AO):
                acc = None
                for j, (p2, Aj) in enumerate(AO):
                    if Q[i, j] != 0.0:
                        if j not in MA:
                            MA[j] = mass_at(Aj @ X[p2 * N:(p2 + 1) * N])
                        acc = Q[i, j] * MA[j] if acc is None else acc + Q[i, j] * MA[j]
                if acc is not None:
                    out[p * N:(p + 1) * N] += Ai.T @ acc
            return out
        return apply

    def plus(F, H):
        return lambda X: F(X) + H(X)
    G0 = loss_form(c.cost_mass_sparse())
    terminal = (c.terminal or {}).get(agent.name)
    if terminal:                                    # the terminal loss's form on the shocks' columns, e^{-rho T} at T
        from scipy.sparse import csr_matrix
        IT, wT = c.terminal_quadrature
        tmass = csr_matrix(np.exp(-c.rho * c.T) * (IT.T @ (wT[:, None] * IT.toarray())))
        G0 = plus(G0, loss_form(tmass, terminal[1], AO[system.foc.m_flow:]))
    forms = [(G0, slice(0, nW))]
    if ncol > nW:
        w = np.zeros(N); w[c.diag] = c.time_mass(c.rho)[:c.Nd]
        Gi = loss_form(diags(w, format="csr"))
        if terminal:                                # an initial shock's column at T: the point form of the corner
            r = c.terminal_point.toarray()
            Gi = plus(Gi, loss_form(csr_matrix(np.exp(-c.rho * c.T) * (r.T @ r)), terminal[1], AO[system.foc.m_flow:]))
        forms.append((Gi, slice(nW, ncol)))
    # Resp is this function's own (consumed), and the row operators' rows (ncol, N, nR Nm) are made once the responses are gone
    return dense_curvature_form(Resp, system.rowops.sparse, forms, nU, nR, Nm, idx, consume=True, sparse=True)


def reconstruction(solver, agent: Agent, Zfull: np.ndarray, g: np.ndarray) -> np.ndarray:
    """The action kernels the raw maps g (nU, nR, Nm) reconstruct on the closed-loop rows of Zfull, (nU, N, ncol),
    with the row operator applied (the representation error compares them with the actions)."""
    rows, inst = solver._seen_rows(agent, Zfull, set())
    ops = RowOps(solver, agent, rows, inst)
    return np.stack([ops.apply(g[ui]) for ui in range(len(agent.controls))])


def panel_rows(solver, agent: Agent, Zfull: np.ndarray) -> PanelRows:
    """The row operator's rows one panel at a time on the closed-loop rows of Zfull (maps_from_world)."""
    c = solver.c
    rows, inst = solver._seen_rows(agent, Zfull, set())
    ops = RowOps(solver, agent, rows, inst)
    shifts = [c.panel_shift(c.rows[agent.name][r][3]) if c.rows[agent.name][r][3] > 0 else 0 for r in range(len(rows))]
    return PanelRows(solver, ops, shifts)
