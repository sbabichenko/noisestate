"""Piecewise-spectral representation of kernels K(t, s), 0 <= s <= t <= T.

Coordinates are time t and shock age a = t - s.  The domain 0 <= a <= t <= T is
cut by the same breakpoints in t and in a (multiples of the delays, and T),
which is where kernels kink: delay lines are the vertical lines a = k tau, and
the start of a delayed effect is the horizontal line t = k tau.  A piece with
age panel q below time panel p is a rectangle; the piece with q = p is the
triangle {t_p <= a <= t <= t_{p+1}}, parametrised by Duffy coordinates
a = t_p + theta (t - t_p), theta in [0, 1].  Each piece carries a tensor grid
of Chebyshev-Lobatto nodes, so a kernel that is analytic on every piece is
represented with spectral accuracy, and delays are exact.

Operators are dense matrices on the global nodal vector, built by Gauss
quadrature along lines with the integration range split at every piece
boundary the line crosses:

    interp(points)                    2-D barycentric interpolation at arbitrary (t, a)
    line_op(...)                      generic  F(node) = sum_q w_q phi(node, r_q) f(point(node, r_q))
    row_weights(t)                    quadrature over a on the row of pieces at time t
    mass                              2-D quadrature weights over the domain

With a window L (a transition from a known past) the domain is the strip
[0, T] x [0, L]: below the diagonal a = t today's pieces, unchanged in nodes and
order and cut off at age L (a shock is forgotten at age L, as on the stationary
grid); above it, t < a <= L, the shocks born before time 0 (s = t - a < 0): in
each time panel p with t_{p+1} <= L an upper Duffy triangle {t_p <= t <= a <=
t_{p+1}}, a = t + theta (t_{p+1} - t), and rectangles (p, q) with q > p, listed
after the panel's lower pieces so every panel's nodes stay contiguous.  The two
triangles of a square keep separate nodes on the diagonal, where kernels may jump
(s = 0+ against s = 0-): reads there take the lower side unless side_d says
otherwise.  Without a window nothing of this exists and the grid is today's.

With a buffer (a transition continued past its horizon T_b by one window, on which
the maps are frozen) the time panels from T_b on are the age panels shifted by T_b,
and their pieces are the strip's on [0, L] with the origin at T_b: below the second
diagonal a = t - T_b the shocks born after T_b, above it those born before, which
the excluded agent's passive world (its own strategy off before T_b, frozen after)
kinks along.  A switch of the maps at a time t0 (the regime change at 0, the passive
world's at T_b) reaches a state through a lag tau only at t0 + tau, so the kernels
kink, more weakly at each step, along every line s = t0 - k tau as well: above a
region's diagonal each square piece is therefore split along its own diagonal
a - a0 = t - t0 into two Duffy triangles (Piece.origin = t0 - a0), rectangles
remaining only where the panels are not square.  `upper` on a piece means above
its own diagonal; on the grid, `upper` marks the band (s < 0), `above` the nodes
above their piece's diagonal.
"""
from __future__ import annotations

from typing import Callable, List, Optional

from functools import cached_property

import math
import threading

import numpy as np
from numpy.polynomial import legendre

from .grid import bary_rows as _bary_rows, bary_weights, cheb_lobatto, clenshaw_curtis


class Piece:
    def __init__(self, p: int, q: int, t0: float, t1: float, a0: float, a1: float, nt: int, na: int, offset: int,
                 upper: bool = False, origin: float = 0.0, triangle: Optional[bool] = None, band: Optional[bool] = None):
        self.p, self.q = p, q
        self.t0, self.t1, self.a0, self.a1 = t0, t1, a0, a1
        self.origin = origin                 # the piece's diagonal is a = t - origin (0 today; t0 - a0 on a split square)
        self.triangle = (p == q) if triangle is None else triangle
        self.upper = upper                   # above the piece's diagonal; the upper triangle is a = t + theta (t1 - t) at origin 0
        self.band = upper if band is None else band      # holds shocks born before zero (s < 0)
        self.nt, self.na = nt, na
        self.offset = offset
        self.tn = cheb_lobatto(nt, t0, t1)
        self.xn = cheb_lobatto(na, 0.0, 1.0) if self.triangle else cheb_lobatto(na, a0, a1)   # theta or a
        self.wt, self.wx = bary_weights(nt), bary_weights(na)
        T, X = np.meshgrid(self.tn, self.xn, indexing="ij")          # (nt, na)
        if self.triangle and upper:                                  # a in [t - origin, a1]; a1 = t1 at the origin 0
            A = (T - origin) + X * (a1 - (T - origin))
        elif self.triangle:                                          # a in [a0, t - origin]; a0 = t0 at the origin 0
            A = a0 + X * (T - origin - a0)
        else:
            A = X
        self.t = T.reshape(-1); self.a = A.reshape(-1)
        self.n = nt * na

    def local_coords(self, t, a):
        """(t, x) with x = theta (triangle) or a (rectangle)."""
        if self.triangle and self.upper:
            tr = t - self.origin
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(self.a1 - tr > 1e-14, (a - tr) / (self.a1 - tr), 0.0)
            return t, np.clip(x, 0.0, 1.0)
        if self.triangle:
            tr = t - self.origin
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(tr - self.a0 > 1e-14, (a - self.a0) / (tr - self.a0), 0.0)
            return t, np.clip(x, 0.0, 1.0)
        return t, a

class TriangleGrid:
    def __init__(self, breakpoints, nt: int = 16, na: int = 16, T: Optional[float] = None, window: Optional[float] = None,
                 buffer: Optional[float] = None):
        """breakpoints: the shared sequence in t and in a, from 0 to max(T, L).  T (default the last
        breakpoint) ends the time axis, window L (None: no old shocks, no truncation) the age axis; both
        must be breakpoints.  buffer (with a window): the time T_b from which the panels are the age
        panels shifted (T = T_b + L) and the pieces have their origin at T_b (see the module docstring)."""
        bp = np.asarray(sorted(set(float(b) for b in breakpoints)))
        if bp[0] != 0.0 or len(bp) < 2:
            raise ValueError("breakpoints must start at 0 and end at T")
        self.bp = bp
        self.T = float(bp[-1]) if T is None else float(T)
        self.L = None if window is None else float(window)
        at = lambda x: int(np.argmin(np.abs(bp - x)))
        if abs(bp[at(self.T)] - self.T) > 1e-12 * max(1.0, bp[-1]):
            raise ValueError(f"the horizon T = {self.T} is not a breakpoint of {[float(b) for b in bp]}")
        self.P = at(self.T)                              # time panels
        if self.L is None:
            self.PL = self.P                             # age panels below the diagonal: all of them
        else:
            if self.L <= 0 or abs(bp[at(self.L)] - self.L) > 1e-12 * max(1.0, bp[-1]):
                raise ValueError(f"the window L = {self.L} is not a positive breakpoint of {[float(b) for b in bp]}")
            self.PL = at(self.L)
        self.Tb = None if buffer is None else float(buffer)
        self.P_T = self.P                                # time panels before the buffer
        if self.Tb is not None:
            if self.L is None:
                raise ValueError("a buffer needs a window")
            self.P_T = at(self.Tb)
            eps = 1e-9 * max(1.0, bp[-1])
            if abs(bp[self.P_T] - self.Tb) > eps or self.P_T + self.PL != self.P \
                    or any(abs(bp[self.P_T + q] - (self.Tb + bp[q])) > eps for q in range(self.PL + 1)):
                raise ValueError(f"the buffer's time panels must be the age panels shifted by {self.Tb:g}: breakpoints "
                                 f"{[float(b) for b in bp]}, window {self.L:g}")
        self.nt, self.na = nt, na
        self.pieces: List[Piece] = []
        eps = 1e-9 * max(1.0, bp[-1])
        self._split = np.zeros((self.P, max(self.PL, 1)), dtype=bool)        # (p, q) is a square above its region's diagonal, split
        off = 0
        for p in range(self.P):
            if self.L is None:
                for q in range(p + 1):
                    pc = Piece(p, q, bp[p], bp[p + 1], bp[q], bp[q + 1], nt, na, off)
                    self.pieces.append(pc); off += pc.n
                continue
            buf = self.Tb is not None and p >= self.P_T
            pr, org = (p - self.P_T, self.Tb) if buf else (p, 0.0)
            # the band, the old shocks (s < 0): before the buffer every piece above the diagonal; on the buffer
            # (a horizon T shorter than the window L keeps old shocks alive past T) the pieces above the line
            # s = 0, which runs along the diagonals of the squares (p, p) and below the panels q > p
            for q in range(min(pr, self.PL - 1) + 1):                      # below the region's diagonal
                pc = Piece(p, q, bp[p], bp[p + 1], bp[q], bp[q + 1], nt, na, off, origin=org, triangle=(q == pr), band=False)
                self.pieces.append(pc); off += pc.n
            for q in range(pr, self.PL):                                    # above it: the old shocks (band) or those born before T_b
                if q == pr:
                    pc = Piece(p, q, bp[p], bp[p + 1], bp[q], bp[q + 1], nt, na, off, upper=True, origin=org, triangle=True,
                               band=not buf or q == p)
                    self.pieces.append(pc); off += pc.n
                elif abs((bp[p + 1] - bp[p]) - (bp[q + 1] - bp[q])) < eps:   # a square: split along its diagonal
                    self._split[p, q] = True
                    for up in (False, True):
                        pc = Piece(p, q, bp[p], bp[p + 1], bp[q], bp[q + 1], nt, na, off, upper=up, origin=bp[p] - bp[q],
                                   triangle=True, band=not buf or q > p or (q == p and up))
                        self.pieces.append(pc); off += pc.n
                else:
                    if buf and bp[q] < bp[p + 1] - eps and bp[q + 1] > bp[p] + eps:
                        raise ValueError(f"the buffer's piece on time panel [{bp[p]:g}, {bp[p + 1]:g}] and age panel [{bp[q]:g}, "
                                         f"{bp[q + 1]:g}] straddles the line s = 0 (old shocks alive on the buffer, T = {self.Tb:g} "
                                         f"< L = {self.L:g}) and is not square: cut the panels below the window at a common unit")
                    pc = Piece(p, q, bp[p], bp[p + 1], bp[q], bp[q + 1], nt, na, off, upper=True, origin=org, triangle=False,
                               band=not buf or bp[q] >= bp[p + 1] - eps)
                    self.pieces.append(pc); off += pc.n
        self.N = off
        self.t = np.concatenate([pc.t for pc in self.pieces])
        self.a = np.concatenate([pc.a for pc in self.pieces])
        self.s = self.t - self.a
        self.a0 = np.concatenate([np.full(pc.n, pc.a0) for pc in self.pieces])      # age-panel start of each node's piece
        self.a1 = np.concatenate([np.full(pc.n, pc.a1) for pc in self.pieces])      # age-panel end of each node's piece
        self.above = np.concatenate([np.full(pc.n, pc.upper) for pc in self.pieces])   # nodes above their piece's diagonal
        self.origin = np.concatenate([np.full(pc.n, pc.origin) for pc in self.pieces])
        self.upper = np.concatenate([np.full(pc.n, pc.band) for pc in self.pieces])    # the band: nodes with s < 0
        self.origins = sorted({float(pc.origin) for pc in self.pieces if pc.triangle})   # the diagonals' origins, cut by paths
        self.side_d = np.where(self.above, 1, -1)                                     # side of the diagonal a node reads
        # the s-range of each node's piece (a square: [t0 - a1, t1 - a0]; a triangle below its diagonal s = origin:
        # [origin, t1 - a0], above it: [t0 - a1, origin]), and side_ds = (side_d, s_min, s_max): on a diagonal of
        # origin o a node reads the upper side when its piece lies at s <= o and the lower side at s >= o, side_d
        # deciding only when the piece straddles o.  With a horizon shorter than the window a node can sit on a
        # diagonal that is not its piece's own (the corner (T, T) of the buffer's first upper triangle lies on
        # s = 0), where the flag alone would read the wrong side (_locate).
        smin = np.concatenate([np.full(pc.n, pc.origin if (pc.triangle and not pc.upper) else pc.t0 - pc.a1) for pc in self.pieces])
        smax = np.concatenate([np.full(pc.n, pc.origin if (pc.triangle and pc.upper) else pc.t1 - pc.a0) for pc in self.pieces])
        self.side_ds = np.column_stack([self.side_d.astype(float), smin, smax])
        # a node on its piece's top age edge reads from below.  Without a window a lower triangle's nodes read from
        # above (its top corner (t1, t1) is on the diagonal; kept for bit identity); with one every piece's top
        # corner is at an age breakpoint where kernels may jump (the lower sub-triangle of a split square), and
        # its value is the limit from within the piece
        self.side_a = np.concatenate([np.where(np.abs(pc.a - pc.a1) < 1e-13, -1, 1) if not pc.triangle or pc.upper or self.L is not None
                                      else np.ones(pc.n, dtype=int) for pc in self.pieces])
        self.side_t = np.concatenate([np.where(np.abs(pc.t - pc.t1) < 1e-13, -1, 1) for pc in self.pieces])
        self._piece_by_pq = {(pc.p, pc.q): pc for pc in self.pieces if not pc.upper}
        self._upper_by_pq = {(pc.p, pc.q): pc for pc in self.pieces if pc.upper}
        self.mass_matrices = {}              # (rho, t_lo, t_hi) -> mass_sparse(...); there is no dense twin
        self.read_cache = {}                 # (dt, da) -> read matrix (filled by the spectral engine)
        self.paths = {}                      # key -> LinePath (filled by the spectral engine)
        self._row_weights = {}               # (t, side) -> row_weights(t, side)
        self._row_quad = {}                  # (t, side) -> row_quadrature(t, side)

    # ------------------------------------------------------------ lookup
    def panel_of(self, x, side=+1):
        """Panel containing x; at a breakpoint the side decides (+1 above, -1 below).  A point within
        round-off of a breakpoint is snapped to it first, so the choice is the side's and never the sign
        of the round-off (a read time t - a with t and a on the same panel edge lands an ulp off)."""
        x = np.array(x, dtype=float)
        eps = 1e-12 * max(1.0, self.T)
        for b in self.bp:
            x[np.abs(x - b) <= eps] = b
        if side > 0:
            p = np.searchsorted(self.bp, x, side="right") - 1
        else:
            p = np.searchsorted(self.bp, x, side="left") - 1
        return np.clip(p, 0, len(self.bp) - 2)

    def _locate(self, t, a, side_t, side_a, side_d):
        """Where the points (t, a) fall: (inside, time panel, age panel, above the diagonal, clipped t, clipped a).
        At a breakpoint the sides select the piece (+1: the piece above/right, -1: below/left); side_a None
        is the plain read: from the right, and at the window's edge a = L the edge value (the only one
        there).  With a window and side_a given, two rules for the reads a node makes with its own sides.
        On a diagonal (a region's a = t - origin, or a split square's own) the side is the one (side_t,
        side_a) imply when they are unambiguous: t+ with a- is the limit s -> s0+, the triangle below the
        diagonal; t- with a+ is s -> s0-, the one above; only when they agree does side_d (+1: the upper
        triangle, -1: the lower one, the default) decide.  And a point at age exactly L with side_a = +1
        is outside the window (the limit from beyond L: the shock is gone) and gets no piece.  Both
        matter to the shifted read of a lagged control, D(t - lag, a - lag) from every node: a node
        (T - lag, a - lag) reading (T, a) with side_t = -1 must land in the piece of the shock it reads, not
        the one side_d names for the reader, which sits on another diagonal, and the read of a node at
        age L - lag with side_a = +1 is zero, not the corner value from inside the window.  Without a
        window nothing here applies."""
        t = np.atleast_1d(np.asarray(t, dtype=float)); a = np.atleast_1d(np.asarray(a, dtype=float))
        st = np.broadcast_to(np.asarray(side_t), t.shape)
        sa = np.broadcast_to(np.asarray(+1 if side_a is None else side_a), a.shape)
        if self.L is None:
            inside = (a >= -1e-12) & (a <= t + 1e-12) & (t <= self.T + 1e-12) & (t >= -1e-12)
            tc = np.clip(t, 0.0, self.T); ac = np.clip(a, 0.0, tc)
            p = np.where(st > 0, self.panel_of(tc, +1), self.panel_of(tc, -1))
            q = np.where(sa > 0, self.panel_of(ac, +1), self.panel_of(ac, -1))
            return inside, p, np.minimum(q, p), np.zeros(len(t), dtype=bool), tc, ac
        side_d = np.asarray(side_d, dtype=float)
        ranged = side_d.ndim == 2                             # (side_d, s_min, s_max) per point: the reader's piece s-range
        sd = np.broadcast_to(side_d[:, 0] if ranged else side_d, t.shape)
        inside = (a >= -1e-12) & (a <= self.L + 1e-12) & (t <= self.T + 1e-12) & (t >= -1e-12)
        ss = np.zeros(t.shape, dtype=int)
        if side_a is not None:
            ss = np.where((st > 0) & (sa < 0), 1, np.where((st < 0) & (sa > 0), -1, 0))   # the s-side the sides imply
            sd = np.where(ss == 0, sd, -ss)
            inside = inside & ~((np.abs(a - self.L) <= 1e-12 * max(1.0, self.T)) & (sa > 0))
        eps_s = 1e-12 * max(1.0, self.T)

        def side_on(origin):
            """The side read on the diagonal s = origin: the sides' when unambiguous, else the reader's piece
            s-range (above when the piece lies at s <= origin, below at s >= origin), else side_d."""
            if not ranged:
                return sd
            by_range = np.where(side_d[:, 2] <= origin + eps_s, 1, np.where(side_d[:, 1] >= origin - eps_s, -1, sd))
            return np.where(ss == 0, by_range, sd)
        tc = np.clip(t, 0.0, self.T); ac = np.clip(a, 0.0, self.L)
        p = np.where(st > 0, self.panel_of(tc, +1), self.panel_of(tc, -1))
        if self.Tb is None:
            pr, tr, org = p, tc, np.zeros(t.shape)
        else:                                                # the buffer's panels count from T_b, its diagonal is a = t - T_b
            pr = np.where(p >= self.P_T, p - self.P_T, p); tr = np.where(p >= self.P_T, tc - self.Tb, tc)
            org = np.where(p >= self.P_T, self.Tb, 0.0)
        up = (ac > tr + 1e-12) | ((np.abs(ac - tr) <= 1e-12) & (side_on(org) > 0))
        ac = np.where(up, ac, np.minimum(ac, tr))
        q = np.where(sa > 0, self.panel_of(ac, +1), self.panel_of(ac, -1))
        q = np.where(up, np.maximum(q, pr), np.minimum(q, pr))
        # a square above the region's diagonal is two triangles along its own diagonal a - a0 = t - t0
        qc = np.minimum(q, self._split.shape[1] - 1)
        split = up & (q > pr) & self._split[p, qc]
        if split.any():
            d2 = (ac - self.bp[qc]) - (tc - self.bp[p])
            up = np.where(split, (d2 > 1e-12) | ((np.abs(d2) <= 1e-12) & (side_on(self.bp[p] - self.bp[qc]) > 0)), up)
        return inside, p, q, up, tc, ac

    def interp(self, t, a, side_t=+1, side_a=None, side_d=-1) -> np.ndarray:
        """Matrix I (npts x N): values of a kernel at (t, a).  Points outside the domain
        (a < 0, a > t without a window, a > L with one, t > T) get zero rows.  At a breakpoint, side
        selects the piece (+1: the piece above/right, -1: below/left) so one-sided limits are available;
        on the diagonal side_d picks the lower (-1, default) or the upper (+1) triangle, unless the sides
        given settle it (see _locate); side_a None reads from the right and, at a = L, the edge value."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        I = np.zeros((len(t), self.N))
        #  interp_factors is the traversal -- locating each point's piece and building its two
        #  barycentric rows -- and interp_sparse already went through it while this method kept its
        #  own copy of the same loop.  The outer product Rt Rx' is the row either way; only the sink
        #  differs, a dense block here and coo triples there.
        for pc, sel, Rt, Rx in self.interp_factors(t, a, side_t, side_a, side_d):
            I[np.ix_(sel, np.arange(pc.offset, pc.offset + pc.n))] = (Rt[:, :, None] * Rx[:, None, :]).reshape(len(sel), -1)
        return I

    def interp_factors(self, t, a, side_t=+1, side_a=None, side_d=-1):
        """The interpolation at (t, a) as its factors: [(piece, point indices, Rt (m, nt), Rx (m, na))] over the
        pieces the points fall in (a point outside the domain is in no piece); the interpolation row of a point is
        the outer product Rt Rx' over the piece's nodes."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        inside, p, q, up, tc, ac = self._locate(t, a, side_t, side_a, side_d)
        out = []
        for pc in self.pieces:
            sel = np.where(inside & (p == pc.p) & (q == pc.q) & (up == pc.upper))[0]
            if len(sel) == 0:
                continue
            tt, xx = pc.local_coords(tc[sel], ac[sel])
            out.append((pc, sel, _bary_rows(tt, pc.tn, pc.wt), _bary_rows(xx, pc.xn, pc.wx)))
        return out

    def interp_sparse(self, t, a, side_t=+1, side_a=None, factors=None, side_d=-1):
        """interp() as a CSR matrix built directly: each point touches one piece's nt x na nodes, so the
        dense form (npts x N) is wasteful for the tens of thousands of quadrature points of a path."""
        from scipy.sparse import csr_matrix
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if factors is None:
            factors = self.interp_factors(t, a, side_t, side_a, side_d)
        rows, cols, vals = [], [], []
        for pc, sel, Rt, Rx in factors:
            vals.append((Rt[:, :, None] * Rx[:, None, :]).reshape(len(sel), -1).ravel())
            rows.append(np.repeat(sel, pc.n)); cols.append(np.tile(np.arange(pc.offset, pc.offset + pc.n), len(sel)))
        if not rows:
            return csr_matrix((len(t), self.N))
        return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(t), self.N))

    def evaluate(self, f, t, a):
        return self.interp(t, a) @ f

    # --------------------------------------------------------- quadrature
    def row_weights(self, t: float, side=+1) -> np.ndarray:
        """Weights w (N,) with int_0^t f(t, a) da = w @ f (int_0^L with a window), for a time node t (exact on
        the row's polynomial spaces).  Uses Clenshaw-Curtis on each piece crossed at time t.
        Cached per (t, side): the array is shared, so index or copy it rather than write to it."""
        key = (float(t), int(side))
        if key not in self._row_weights:
            self._row_weights[key] = self._row_weights_at(float(t), side)
        return self._row_weights[key]

    def row_quadrature(self, t: float, side=+1):
        """(I, w): the interpolation I (nq, N) of a kernel at the Gauss points (t, a_q) of every piece crossed at
        time t (na + 2 per piece) and the weights w (nq,) with int f(t, a) da = w @ (I @ f), exact for the product
        of two interpolants (row_weights integrates the interpolant of nodal values).  Cached per (t, side)."""
        key = (float(t), int(side))
        if key not in self._row_quad:
            self._row_quad[key] = self._row_weights_at(float(t), side, points=True)
        return self._row_quad[key]

    def _row_weights_at(self, t: float, side=+1, points: bool = False):
        w = np.zeros(self.N)
        p = int(self.panel_of(t, side))
        Is, ws = [], []
        for pc in self.pieces:
            if pc.p != p:
                continue
            if pc.triangle:
                lo, hi = (t - pc.origin, pc.a1) if pc.upper else (pc.a0, t - pc.origin)
                if hi - lo < 1e-14:
                    continue
            else:
                lo, hi = pc.a0, pc.a1
            if points:                                        # Gauss points: exact for products of two interpolants
                xg, wg = legendre.leggauss(pc.na + 2)
                an = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo); wa = 0.5 * (hi - lo) * wg
            elif pc.triangle:
                an = lo + pc.xn * (hi - lo); wa = clenshaw_curtis(pc.na, lo, hi)
            else:
                an = pc.xn; wa = clenshaw_curtis(pc.na, pc.a0, pc.a1)
            # values at (t, an): interpolate in t on this piece's nodes only
            tt, xx = pc.local_coords(np.full(len(an), t), an)
            Rt = _bary_rows(tt, pc.tn, pc.wt)                  # (nq, nt)
            Rx = _bary_rows(xx, pc.xn, pc.wx)                  # (nq, na)
            W = (Rt[:, :, None] * Rx[:, None, :]).reshape(len(an), -1)   # (nq, n)
            if points:
                I = np.zeros((len(an), self.N)); I[:, pc.offset:pc.offset + pc.n] = W
                Is.append(I); ws.append(wa)
            else:
                w[pc.offset:pc.offset + pc.n] += wa @ W
        if points:
            return (np.concatenate(Is), np.concatenate(ws)) if Is else (np.zeros((0, self.N)), np.zeros(0))
        return w

    @cached_property
    def mass(self) -> np.ndarray:
        """Weights (N,) with int_0^T int_0^t f(t, a) da dt = mass @ f."""
        m = np.zeros(self.N)
        for p in range(self.P):
            tq, wq = legendre.leggauss(self.nt + 2)
            lo, hi = self.bp[p], self.bp[p + 1]
            for x, w in zip(0.5 * (hi - lo) * tq + 0.5 * (hi + lo), 0.5 * (hi - lo) * wq):
                m += w * self.row_weights(x)
        return m

    # ------------------------------------------------------ helpers
    @staticmethod
    def breakpoints(T: float, lags, unit: Optional[float] = None, unit_range: Optional[float] = None) -> List[float]:
        """Uniform time/age panels of width `unit` (default: the smallest lag) up to T, then T.  When T is
        not a multiple of the unit the last panel is the remainder, however short: nothing is merged, since
        a trailing breakpoint can itself be a lag (a delay of 0.9 on a window of 1), and the compile closes
        the panels under the lags anyway, which adds T - k unit back.  Only a remainder within round-off of
        the unit (T a multiple of it to 1e-9) is dropped.  With unit_range below T the unit panels stop
        there and geometrically growing ones (fill_geometric) reach T: the kink at the k-th delay line
        weakens with k, as on the stationary grid."""
        lags = [float(d) for d in lags if d and d > 0]
        if not lags:
            return [0.0, T]
        unit = unit or min(lags)
        if unit_range is not None and unit_range < T - 1e-12:
            return TriangleGrid.fill_geometric(set(np.arange(0.0, unit_range + 1e-12, unit)) | {T}, unit)
        bp = list(np.arange(0.0, T - 1e-12, unit)) + [T]
        if T - bp[-2] < 1e-9 * max(1.0, T):
            bp.pop(-2)
        return bp

    @staticmethod
    def fill_geometric(points, unit: float, growth: float = 2.0) -> List[float]:
        """The sorted points with every gap wider than the unit filled by panels growing geometrically from
        the unit (the stationary grid's rule: a last panel shorter than a quarter of the next width is
        merged into it), so the required breakpoints stay and the stretches between them are coarse."""
        pts = sorted(set(round(float(b), 12) for b in points))
        out = [pts[0]]
        for b in pts[1:]:
            w = unit
            while out[-1] < b - 1e-12:
                w *= growth
                nxt = min(b, out[-1] + w)
                if b - nxt < 0.25 * w:
                    nxt = b
                out.append(round(nxt, 12))
        return out

    def mass_sparse(self, rho: float = 0.0, t_lo: Optional[float] = None, t_hi: Optional[float] = None):
        """mass_matrix as a CSR matrix: the Gram is block diagonal by piece (the nodal basis functions of a piece
        vanish outside it), so its blocks are the pieces' own (nt na)^2 Gram matrices, built by the same
        quadrature (the matrix-free best response's cost and loss form; the dense one is N x N)."""
        from scipy.sparse import block_diag, csr_matrix
        key = ("sparse", round(float(rho), 12), t_lo, t_hi)
        if key in self.mass_matrices:
            return self.mass_matrices[key]
        weight_t = (lambda t: np.exp(-rho * t)) if rho else None
        xg, wg = legendre.leggauss(max(self.nt, self.na) + 2)
        eps = 1e-12 * max(1.0, self.T)
        blocks = []
        for pc in self.pieces:
            B = np.zeros((pc.n, pc.n))
            if not ((t_lo is not None and pc.t1 <= t_lo + eps) or (t_hi is not None and pc.t0 >= t_hi - eps)):
                tq = 0.5 * (pc.t1 - pc.t0) * xg + 0.5 * (pc.t1 + pc.t0); tw = 0.5 * (pc.t1 - pc.t0) * wg
                for t, wt in zip(tq, tw):
                    if pc.triangle:
                        lo, hi = (t - pc.origin, pc.a1) if pc.upper else (pc.a0, t - pc.origin)
                    else:
                        lo, hi = pc.a0, pc.a1
                    if hi - lo <= 1e-14:
                        continue
                    aq = 0.5 * (hi - lo) * xg + 0.5 * (hi + lo); aw = 0.5 * (hi - lo) * wg
                    tt, xx = pc.local_coords(np.full_like(aq, t), aq)
                    I = (_bary_rows(tt, pc.tn, pc.wt)[:, :, None] * _bary_rows(xx, pc.xn, pc.wx)[:, None, :]).reshape(len(aq), -1)
                    w = wt * aw * (weight_t(t) if weight_t is not None else 1.0)
                    B += (I * w[:, None]).T @ I
            blocks.append(csr_matrix(B))
        M = block_diag(blocks, format="csr") if blocks else csr_matrix((self.N, self.N))
        self.mass_matrices[key] = M
        return M

    # ---------------------------------------------------------- line ops
    def path(self, out_t, out_a, r_lo, r_hi, point_fn: Callable, known_fn: Optional[Callable] = None,
             extra_cuts: Optional[Callable] = None, m: Optional[int] = None, side_t=+1, side_a=+1,
             known_grid=None, side_d=-1) -> "LinePath":
        """Quadrature structure of a family of line integrals (one per output node):
            F_k = int_{r_lo[k]}^{r_hi[k]} w(k, r) f(point_fn(k, r)) dr,
        cut at every r where the read point crosses a breakpoint (and at extra_cuts).
        point_fn(k, r) -> (t, a) and known_fn(k, r) -> (t, a) (or -> ages with known_grid) are called with k
        an array of output nodes and r a value per node (the read point is linear in r on every node), and
        extra_cuts(k) with k an array returns a list of cut values, one array per cut.
        side_t may be one side per output node: a read at a breakpoint time (the node's own time, or its
        shift by a delay) then takes that node's side; side_d likewise for reads on the diagonal.
        The result caches the unknown's interpolation rows at the quadrature points and,
        if known_fn(k, r) -> (t, a) is given, the interpolation rows of a known kernel
        there, so operators for any weight are two sparse products (see LinePath).
        With known_grid (an AgeGrid, a known past's), known_fn(k, r) -> ages, the known is a
        kernel on that grid (its J has the grid's N columns) and the quadrature is also cut where
        the age crosses one of its breakpoints."""
        from scipy.sparse import csr_matrix
        out_t = np.atleast_1d(np.asarray(out_t, dtype=float)); out_a = np.atleast_1d(np.asarray(out_a, dtype=float))
        n_out = len(out_t)
        m = m or (max(self.nt, self.na) + 2)
        xg, wg = legendre.leggauss(m)
        lp = LinePath(n_out, self.N)
        lo_all = np.asarray(r_lo, dtype=float); hi_all = np.asarray(r_hi, dtype=float)
        K = np.where(hi_all - lo_all > 1e-13)[0]
        if K.size == 0:
            return lp
        lo, hi = lo_all[K], hi_all[K]
        # the cuts: (node, value) pairs from every family, rounded as _crossings did (to 13 decimals, a numpy
        # value by numpy's rounding, a Python float by Python's)
        cut_k, cut_r = self._crossings(point_fn, K, lo, hi)
        if known_fn is not None and known_grid is None:
            cut_k, cut_r = self._crossings(known_fn, K, lo, hi, cut_k, cut_r)
        elif known_fn is not None:
            cut_k, cut_r = self._crossings_1d(known_fn, K, lo, hi, known_grid.breakpoints, cut_k, cut_r)
        if extra_cuts is not None:
            for r in extra_cuts(K):
                r = np.broadcast_to(np.asarray(r, dtype=float), K.shape)
                keep = (lo + 1e-12 < r) & (r < hi - 1e-12)
                cut_k.append(K[keep]); cut_r.append(np.array([round(float(x), 13) for x in r[keep]], dtype=float))
        # the edges of every node: lo, hi and its cuts, sorted, the same value once
        ek = np.concatenate([K, K] + cut_k); er = np.concatenate([lo, hi] + cut_r)
        order = np.lexsort((er, ek)); ek, er = ek[order], er[order]
        first = np.ones(ek.size, dtype=bool); first[1:] = (ek[1:] != ek[:-1]) | (er[1:] != er[:-1])
        ek, er = ek[first], er[first]
        pair = ek[1:] == ek[:-1]                                                # consecutive edges of one node: an interval
        e0, e1, kk = er[:-1][pair], er[1:][pair], ek[:-1][pair]
        half = 0.5 * (e1 - e0)
        rq = half[:, None] * xg[None, :] + (0.5 * (e0 + e1))[:, None]
        lp.rows = np.repeat(kk, m); lp.r = rq.ravel(); lp.w = (half[:, None] * wg[None, :]).ravel()
        pt, pa = point_fn(lp.rows, lp.r)
        pt = np.broadcast_to(np.asarray(pt, dtype=float), lp.r.shape); pa = np.broadcast_to(np.asarray(pa, dtype=float), lp.r.shape)
        # a read at a breakpoint time (the output node's own time, or its shift by a delay) takes the
        # node's side of it (side_t per node), so a node on the top edge of its piece reads the time
        # row of its own limit, not the next panel's; every other read is interior to the cuts
        side_t = np.asarray(side_t)
        at_bp = lambda tt: np.min(np.abs(tt[:, None] - self.bp[None, :]), axis=1) < 1e-12
        st_I = np.where(at_bp(pt), side_t[lp.rows], +1) if side_t.ndim == 1 else side_t
        side_d = np.asarray(side_d)
        sd_I = side_d[lp.rows] if side_d.ndim >= 1 else side_d                 # per node (N,) or (N, 3) with the piece s-range
        lp.If = Factors(self.interp_factors(pt, pa, side_t=st_I, side_a=side_a, side_d=sd_I), len(lp.rows))
        if known_fn is not None and known_grid is not None:
            ages = np.broadcast_to(np.asarray(known_fn(lp.rows, lp.r), dtype=float), lp.r.shape)
            lp.J = known_grid.interp(ages)                              # dense (nq, N_past): the known past kernel
        elif known_fn is not None:
            kt, ka = known_fn(lp.rows, lp.r)
            kt = np.broadcast_to(np.asarray(kt, dtype=float), lp.r.shape); ka = np.broadcast_to(np.asarray(ka, dtype=float), lp.r.shape)
            st_J = np.where(at_bp(kt), side_t[lp.rows], +1) if side_t.ndim == 1 else +1
            # the known kernel is read through its factors; a known read on the diagonal (an impulse response
            # at (r, r) from a node at t = 0) is the new-shock side: the node's side_d is the unknown's
            lp.Jf = Factors(self.interp_factors(kt, ka, side_t=st_J), len(lp.rows))
        lp.out_t = out_t; lp.out_a = out_a
        lp.R = csr_matrix((np.ones(len(lp.rows)), (lp.rows, np.arange(len(lp.rows)))), shape=(n_out, len(lp.rows)))
        return lp

    @staticmethod
    def _cut_values(K, lo, hi, r, cut_k, cut_r, pyfloat: bool):
        """Append the candidate cuts r (nk, ncand) of the nodes K within (lo + 1e-12, hi - 1e-12) to (cut_k, cut_r),
        rounded to 13 decimals as a numpy value (np.round, what round() on a numpy float does) or, for a
        breakpoint list of Python floats, as a Python float (round(); the two roundings can differ in the
        last bit)."""
        keep = (lo[:, None] + 1e-12 < r) & (r < hi[:, None] - 1e-12)
        ks, js = np.nonzero(keep)
        vals = r[ks, js]
        cut_k.append(K[ks])
        cut_r.append(np.array([round(float(x), 13) for x in vals], dtype=float) if pyfloat else np.round(vals, 13))
        return cut_k, cut_r

    def _crossings(self, fn: Callable, K, lo, hi, cut_k=None, cut_r=None):
        """Parameter values r in (lo, hi) at which the read point fn(K, r) (linear in r) crosses a breakpoint
        (or, with a window, the diagonal a = t - origin of a triangle), for the nodes K at once: appended to
        (cut_k, cut_r) as (node, value) arrays."""
        cut_k = [] if cut_k is None else cut_k; cut_r = [] if cut_r is None else cut_r
        t0, a0 = fn(K, lo); t1, a1 = fn(K, hi)
        t0, a0, t1, a1 = (np.broadcast_to(np.asarray(v, dtype=float), K.shape) for v in (t0, a0, t1, a1))
        span = hi - lo
        bp = np.asarray(self.bp, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            for (v0, v1) in ((t0, t1), (a0, a1)):
                dv = v1 - v0
                r = lo[:, None] + (bp[None, :] - v0[:, None]) / dv[:, None] * span[:, None]
                r = np.where((np.abs(dv) > 1e-14)[:, None], r, np.nan)
                cut_k, cut_r = self._cut_values(K, lo, hi, r, cut_k, cut_r, pyfloat=False)
            if self.L is not None and self.origins:
                org = np.asarray(self.origins, dtype=float)
                v0 = a0[:, None] - (t0[:, None] - org[None, :]); v1 = a1[:, None] - (t1[:, None] - org[None, :])
                dv = v1 - v0
                r = lo[:, None] + (0.0 - v0) / dv * span[:, None]
                r = np.where(np.abs(dv) > 1e-14, r, np.nan)
                cut_k, cut_r = self._cut_values(K, lo, hi, r, cut_k, cut_r, pyfloat=False)
        return cut_k, cut_r

    def _crossings_1d(self, fn: Callable, K, lo, hi, breakpoints, cut_k, cut_r):
        """Parameter values r in (lo, hi) at which the age fn(K, r) (linear in r) crosses a breakpoint of a 1-D
        grid, for the nodes K at once, appended to (cut_k, cut_r)."""
        x0 = np.broadcast_to(np.asarray(fn(K, lo), dtype=float), K.shape); x1 = np.broadcast_to(np.asarray(fn(K, hi), dtype=float), K.shape)
        dx = x1 - x0
        bpk = list(breakpoints)
        pyfloat = all(isinstance(b, float) and not isinstance(b, np.floating) for b in bpk)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = lo[:, None] + (np.asarray(bpk, dtype=float)[None, :] - x0[:, None]) / dx[:, None] * (hi - lo)[:, None]
            r = np.where((np.abs(dx) > 1e-14)[:, None], r, np.nan)
        return self._cut_values(K, lo, hi, r, cut_k, cut_r, pyfloat=pyfloat)

    def line_op(self, out_t, out_a, r_lo, r_hi, point_fn: Callable, weight_fn: Optional[Callable] = None,
                extra_cuts: Optional[Callable] = None, m: Optional[int] = None, side_t=+1, side_a=+1) -> np.ndarray:
        """Dense (n_out x N) operator for one weight function (convenience over path())."""
        lp = self.path(out_t, out_a, r_lo, r_hi, point_fn, None, extra_cuts, m, side_t, side_a)
        if lp.rows is None:
            return np.zeros((len(np.atleast_1d(out_t)), self.N))
        w = lp.w.astype(float)
        if weight_fn is not None:
            wf = np.empty(len(lp.r))
            for k in np.unique(lp.rows):
                sel = lp.rows == k
                wf[sel] = weight_fn(int(k), lp.r[sel])
            w = w * wf
            return lp.apply_weights(w)
        return lp.apply_weights(w)


_SCRATCH = threading.local()


def _scratch(name: str, shape) -> np.ndarray:
    """A float work buffer of `shape`, one per name and thread, grown as needed and kept: the line paths' products
    write their large temporaries (hundreds of kB each, thousands per solve) into it instead of fresh arrays, which
    glibc would map and fault in anew on every call above its mmap threshold.  A buffer's contents are dead once the
    caller that asked for it returns; two live at once must have different names."""
    pool = getattr(_SCRATCH, "pool", None)
    if pool is None:
        pool = _SCRATCH.pool = {}
    n = math.prod(shape)
    buf = pool.get(name)
    if buf is None or buf.size < n:
        buf = pool[name] = np.empty(n)
    return buf[:n].reshape(shape)


def clear_scratch() -> None:
    """Release the thread's scratch buffers (called by grid_cache.clear())."""
    pool = getattr(_SCRATCH, "pool", None)
    if pool is not None:
        pool.clear()
    owner = getattr(_SCRATCH, "owner", None)
    if owner is not None:
        owner.clear()


def _scratch_owner() -> dict:
    """The thread's {buffer name: id of the object whose contents it holds}, for a buffer whose contents outlive a
    call (PanelRows' block): an object finding another's id there knows its contents are gone."""
    return _SCRATCH.__dict__.setdefault("owner", {})


_ROW_HASH = np.random.default_rng(20260928).integers(1, 2**63, size=64, dtype=np.uint64) | np.uint64(1)


def _distinct_rows(X: np.ndarray):
    """(first, inv) of X's distinct rows by their bytes, as np.unique on the rows' void view gives them (first: each
    group's first row, inv: each row's group; the groups numbered in any order): the rows sorted (stably) by a hash of
    their 64-bit words, the groups the runs of one hash, checked equal word for word (a collision falls back to
    np.unique).  The void sort compares 128-byte keys by memcmp; this sorts integers."""
    m, w = X.shape
    K = X.view(np.uint64)
    if m == 0 or w > _ROW_HASH.size:
        key = X.view(np.dtype((np.void, X.shape[1] * X.itemsize))).ravel()
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        return first, inv.ravel()
    h = (K * _ROW_HASH[:w]).sum(axis=1, dtype=np.uint64)     # wraps modulo 2^64
    o = np.argsort(h, kind="stable")
    hs = h[o]
    brk = np.empty(m, dtype=bool); brk[:1] = True
    np.not_equal(hs[1:], hs[:-1], out=brk[1:])
    Ks = K[o]; same = ~brk[1:]
    if np.any(Ks[1:][same] != Ks[:-1][same]):                  # two different rows of one hash
        key = X.view(np.dtype((np.void, X.shape[1] * X.itemsize))).ravel()
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        return first, inv.ravel()
    inv = np.empty(m, dtype=np.intp); inv[o] = np.cumsum(brk) - 1
    return o[brk], inv


class Factors:
    """An interpolation at many points (interp_factors') held with each piece's repeated points once: a path's
    quadrature points repeat (every output node of one time row integrates over the same whole panels below its own),
    and a point's interpolation row is the outer product of its time and age rows, so the same rows to the bit are the
    same read.  entries [(piece, point indices sel, Rt, Rx, start)] with Rt, Rx the rows of the piece's distinct points
    (in order of first appearance); at (nq + 1,) each point's distinct row counted over the pieces in order, start the
    entry's first (a point in no piece, and the padding point nq, get the row n past the last: zero where it is read).
    With pieces of one shape the rows are stacked once, a zero row last (stacked(); the entries are views of them),
    and the age rows are also kept as columns (age_columns(), made on first use), the layout of LinePath._distinct's
    one sum over every point.  Iterating gives interp_factors' list back, (piece, sel, Rt, Rx) with every point's own
    rows (built on demand, for the expanded I)."""

    def __init__(self, factors, nq: int):
        parts, n = [], 0
        dt_at = np.int32 if nq < 2**31 - 1 else np.intp
        self.at = np.empty(nq + 1, dtype=dt_at)
        mask = np.ones(nq + 1, dtype=bool)
        for pc, sel, Rt, Rx in factors:
            X = np.ascontiguousarray(np.concatenate([Rt, Rx], axis=1))
            first, inv = _distinct_rows(X)
            order = np.argsort(first)                            # distinct rows in order of first appearance
            rank = np.empty_like(order); rank[order] = np.arange(order.size)
            keep = first[order]
            if keep.size < len(sel):
                Rt, Rx = Rt[keep], Rx[keep]
            parts.append((pc, sel, Rt, Rx, n))
            self.at[sel] = n + rank[inv.ravel()]; mask[sel] = False
            n += keep.size
        self.at[mask] = n
        self.n = n
        shapes = {(pc.nt, pc.na) for pc, *_ in parts}
        self._stacked = None
        self._rx_t = None
        if len(shapes) == 1:
            nt, na = shapes.pop()
            Rt_all = np.concatenate([p[2] for p in parts] + [np.zeros((1, nt))])
            # Store age rows transposed (na, n + 1) C-ordered so age_columns() is a zero-copy view
            # for _distinct and _factor_sum gathers along axis=1 (contiguous rows), avoiding a duplicate
            # (n + 1, na) copy (31.5 MiB on high-precision wedge solves).
            Rx_T = np.empty((na, n + 1))
            for _, _, _, Rx, s in parts:
                Rx_T[:, s:s + len(Rx)] = Rx.T
            Rx_T[:, n] = 0.0
            Rx_all = Rx_T.T
            self._rx_t = Rx_T
            self.entries = [(pc, sel, Rt_all[s:s + len(Rt)], Rx_all[s:s + len(Rt)], s) for pc, sel, Rt, _, s in parts]
            self._stacked = (Rt_all, Rx_all)
        else:
            self.entries = [(pc, sel, np.ascontiguousarray(Rt), np.ascontiguousarray(Rx), s) for pc, sel, Rt, Rx, s in parts]

    def stacked(self):
        """(Rt_all (n + 1, nt), Rx_all (n + 1, na)): every entry's rows stacked, a zero row last, for pieces of one
        shape; None otherwise."""
        return self._stacked

    def age_columns(self) -> np.ndarray:
        """The distinct points' age rows as columns, (na, n), a zero-copy view of the stacked age array."""
        return self._rx_t[:, :self.n]

    def __iter__(self):
        for pc, sel, Rt, Rx, s in self.entries:
            loc = self.at[sel] - s
            yield pc, sel, Rt[loc], Rx[loc]

    def __len__(self):
        return len(self.entries)


class LinePath:
    """Cached quadrature of a family of line integrals; see TriangleGrid.path."""

    def __init__(self, n_out: int, N: int):
        self.n_out, self.N = n_out, N
        self.rows = None; self.r = None; self.w = None; self.R = None
        self._I = None; self._J = None; self.Jf = None; self.If = None

    @staticmethod
    def _expand(factors, nq, N):
        """The interpolation the factors describe, as the CSR matrix interp_sparse builds (the same entries in
        the same order, so the sums that read it are unchanged to the bit).

        A quadrature point lies in one piece and touches its nt x na nodes at ascending columns, so the row
        layout is known before anything is built: order the points by their output row (a stable sort of the
        points, not of the entries) and the blocks are already the CSR data.  Going through COO instead
        builds the row and column index of every entry and sorts those, an order of magnitude more of them."""
        from scipy.sparse import csr_matrix
        widths = {pc.n for pc, _, _, _ in factors}
        if len(widths) != 1:                                  # pieces of different sizes: the general build
            rows, cols, vals = [], [], []
            for pc, sel, Rt, Rx in factors:
                vals.append((Rt[:, :, None] * Rx[:, None, :]).reshape(len(sel), -1).ravel())
                rows.append(np.repeat(sel, pc.n)); cols.append(np.tile(np.arange(pc.offset, pc.offset + pc.n), len(sel)))
            if not rows:
                return csr_matrix((nq, N))
            return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nq, N))
        w = widths.pop()
        blocks = np.concatenate([(Rt[:, :, None] * Rx[:, None, :]).reshape(len(sel), -1) for _, sel, Rt, Rx in factors])
        rows = np.concatenate([sel for _, sel, _, _ in factors])
        offsets = np.concatenate([np.full(len(sel), pc.offset) for pc, sel, _, _ in factors])
        order = np.argsort(rows, kind="stable")
        counts = np.zeros(nq, dtype=np.int64); counts[rows] = w
        indptr = np.zeros(nq + 1, dtype=np.int64); np.cumsum(counts, out=indptr[1:])
        indices = (offsets[order][:, None] + np.arange(w)).ravel().astype(np.int32)
        return csr_matrix((blocks[order].ravel(), indices, indptr), shape=(nq, N))

    def _matrix(self, held, factors):
        """The expanded matrix, built once on first use.  Half the paths of a solve never touch one (every
        use of theirs goes through the factors), and those never pay for it."""
        if held is None and factors is not None and self.rows is not None:
            held = self._expand(factors, len(self.rows), self.N)
        return held

    @property
    def I(self):
        self._I = self._matrix(self._I, self.If)
        return self._I

    @I.setter
    def I(self, value):
        self._I = value

    @property
    def J(self):
        self._J = self._matrix(self._J, self.Jf)
        return self._J

    @J.setter
    def J(self, value):
        self._J = value

    def _through(self, factors, kernels: np.ndarray, scratch: bool = False) -> np.ndarray:
        """M @ kernels (nq, m) for kernels (N, m) and M the interpolation `factors` describe: read piece by piece
        as the dense products Rt (K_piece) Rx', associating over the piece's time nodes first.  The interpolation
        row of a point is the outer product Rt Rx', so this is the sparse product's sums in another order and
        agrees with it to round-off, at a fraction of the cost (dense blocks, no index indirection).  A point that
        repeats within a piece is read once (Factors; a path's own factors are held that way, a list of
        interp_factors' is converted once and kept beside it) and taken for every point.  scratch=True returns a
        work buffer (_scratch), for a caller that uses the result before any other read."""
        nq = len(self.rows)
        if not isinstance(factors, Factors):                             # a list of interp_factors' (risk._Interp): kept
            hit = self.__dict__.get("_factors")                          # beside it, made once
            if hit is None or hit[0] is not factors:
                hit = self._factors = (factors, Factors(factors, nq))
            factors = hit[1]
        U = LinePath._distinct(factors, kernels if kernels.ndim == 2 else kernels[:, None])     # self may be a risk._Interp
        F = np.take(U, factors.at[:nq], axis=0, out=_scratch("read", (nq, U.shape[1])) if scratch else None)
        return F if kernels.ndim == 2 else F[:, 0]

    @staticmethod
    def _distinct(factors: "Factors", K: np.ndarray) -> np.ndarray:
        """The kernels K (N, m) at the distinct points of `factors`, (n + 1, m) with a zero row last, in a work buffer
        ("read_distinct": dead at the next read).  Per piece the product (K_piece' Rt') over its time nodes, written
        into one (na, m, n) buffer with the points along the contiguous axis; then the sum over the age nodes for every
        point at once (na vector products of the points' length), the same terms as Rx (Rt K_piece) per point in
        another order (pieces of different shapes: per piece, per point)."""
        m = K.shape[1]; n = factors.n
        U = _scratch("read_distinct", (n + 1, m)); U[n] = 0.0
        if factors.stacked() is not None and factors.entries:
            na = factors.entries[0][0].na
            RxT = factors.age_columns()
            budget = max(1, (1 << 19) // (na * m))                 # points a sum takes at once: the buffer about 4 MB
            e, E = 0, len(factors.entries)
            while e < E:                                          # consecutive pieces while they fit (or slices of a big piece)
                pc, sel, Rt, Rx, start = factors.entries[e]
                if len(Rt) > budget:
                    KB = K[pc.offset:pc.offset + pc.n].reshape(pc.nt, na * m)
                    KBT = KB.T
                    for p0 in range(0, len(Rt), budget):
                        p1 = min(len(Rt), p0 + budget)
                        ln = p1 - p0
                        AT = _scratch("through", (na * m, ln))
                        np.matmul(KBT, Rt[p0:p1].T, out=AT)
                        q0, q1 = start + p0, start + p1
                        U[q0:q1] = np.einsum("jq,jcq->cq", RxT[:, q0:q1], AT.reshape(na, m, ln),
                                             out=_scratch("through_sum", (m, ln))).T
                    e += 1
                    continue
                s0 = start; f = e + 1
                while f < E and factors.entries[f][4] + len(factors.entries[f][2]) - s0 <= budget:
                    f += 1
                s1 = factors.entries[f - 1][4] + len(factors.entries[f - 1][2])
                AT = _scratch("through", (na * m, s1 - s0))
                for pc, sel, Rt, Rx, st in factors.entries[e:f]:
                    KB = K[pc.offset:pc.offset + pc.n].reshape(pc.nt, na * m)
                    np.matmul(KB.T, Rt.T, out=AT[:, st - s0:st - s0 + len(Rt)])
                U[s0:s1] = np.einsum("jq,jcq->cq", RxT[:, s0:s1], AT.reshape(na, m, s1 - s0),
                                     out=_scratch("through_sum", (m, s1 - s0))).T
                e = f
            return U
        for pc, sel, Rt, Rx, start in factors.entries:
            KB = K[pc.offset:pc.offset + pc.n].reshape(pc.nt, pc.na * m)
            A = np.matmul(Rt, KB, out=_scratch("through", (len(Rt), pc.na * m))).reshape(len(Rt), pc.na, m)
            Us = U[start:start + len(Rt)]
            if m > 1:
                np.matmul(Rx[:, None, :], A, out=Us[:, None, :])
            else:
                np.einsum("qjc,qj->qc", A, Rx, out=Us)
        return U

    def read_distinct(self, V: np.ndarray, scratch: bool = False) -> np.ndarray:
        """The unknown V (N, ...) at I's distinct points, (n + 1, ...) with a zero row last (Factors), for the operators
        folded onto them (distinct_layout); into a work buffer with scratch=True (dead at the next read)."""
        U = self._distinct(self.If, V.reshape(V.shape[0], -1)).reshape((self.If.n + 1,) + V.shape[1:])
        return U if scratch else U.copy()

    def distinct_layout(self):
        """(indices, indptr, n + 1): the CSR layout of R diag(d) I's point reads folded onto I's distinct points, a
        row per output node with its points in order, each at its distinct point's column (the zero row's for a point
        in no piece): R diag(d) (I V) is then the CSR matrix of data d on this layout times read_distinct(V), the same
        products summed in the same order.  None when I is not held as Factors."""
        if not isinstance(self.If, Factors) or self.rows is None:
            return None
        if "_layout" not in self.__dict__:
            nq = len(self.rows)
            dt = np.int32 if max(nq, self.If.n + 1) < 2**31 - 1 else np.int64
            at_idx = self.If.at[:nq] if self.If.at.dtype == dt else self.If.at[:nq].astype(dt)
            self._layout = (at_idx, self.R.indptr.astype(dt), self.If.n + 1)
        return self._layout

    def read_known(self, kernel: np.ndarray) -> np.ndarray:
        """The known kernel at every quadrature point, as with_known reads it (None on a path without points)."""
        if self.rows is None:
            return None
        return self.read(kernel) if self.Jf is not None else self.J @ kernel

    def read(self, kernels: np.ndarray) -> np.ndarray:
        """J @ kernels: the known kernels at the quadrature points, through J's factors."""
        return self._through(self.Jf, kernels)

    def read_unknown(self, V: np.ndarray, scratch: bool = False) -> np.ndarray:
        """I @ V: the unknown at the quadrature points, through I's factors when the path kept them (into a work
        buffer with scratch=True, see _through)."""
        return self._through(self.If, V, scratch) if self.If is not None else self.I @ V

    def swapped(self) -> "LinePath":
        """The same path with the unknown's and the known's read matrices exchanged: the integral of a
        product of two kernels along the same line, with the other factor as the unknown.  Shares every
        array (nothing is copied), so the two operators of a geometry cost one set of read matrices."""
        lp = LinePath(self.n_out, self.N)
        lp.rows, lp.r, lp.w, lp.R = self.rows, self.r, self.w, self.R
        lp._I, lp._J = self._J, self._I            # whatever is already expanded, exchanged; the rest on demand
        lp.If, lp.Jf = self.Jf, self.If
        lp.out_t = getattr(self, "out_t", None); lp.out_a = getattr(self, "out_a", None)
        return lp

    def apply_weights(self, wts: np.ndarray) -> np.ndarray:
        """Operator with total quadrature weights wts (already including the base weights)."""
        if self.rows is None:
            return np.zeros((self.n_out, self.N))
        return self._weighted_sum(np.asarray(wts, dtype=float))

    @cached_property
    def _sum_layout(self):
        """Layout of the weighted row sum R (diag(d) I): the quadrature points are grouped by output node in
        increasing order, so the sum is the CSR matrix with I's data scaled row by row and the row pointers
        of each node's group collapsed into one row, made dense (duplicate columns add in point order, which
        is also the order the sparse product accumulates in: the two agree to the bit).  Returns (indptr of
        the collapsed rows, per-entry row index or None when every row of I has the same count)."""
        if not np.all(np.diff(self.rows) >= 0):
            return None
        nq = len(self.rows)
        starts = np.searchsorted(self.rows, np.arange(self.n_out + 1))
        indptr = self.I.indptr[starts]
        counts = np.diff(self.I.indptr)
        uniform = counts.size > 0 and bool(np.all(counts == counts[0]))
        rowidx = None if uniform else np.repeat(np.arange(nq), counts)
        return indptr, rowidx

    @cached_property
    def _sum_factors(self):
        """The weighted row sum R (diag(d) I) from I's factors instead of the expanded I (whose entries every path
        of a solve would hold: most of a refinement's peak memory), or None where they do not serve (I held without
        factors, pieces of different shapes, points not grouped by output node).  Every point's interpolation row is
        Rt Rx' over its piece's nodes, so the block of output node k on the nodes of one piece is Rt_S' diag(d_S)
        Rx_S over k's points S in that piece: one small product per (node, piece) segment.  Returns (Rt, Rx: the
        distinct rows stacked, a zero row last (Factors.stacked); each point's row in them (nq + 1, the padding's the zero row); the
        segments' points (nseg, longest) padded with nq; each segment's output node and piece offset; the first
        segment of every node; nt, na)."""
        if self.If is None or self.rows is None or not np.all(np.diff(self.rows) >= 0):
            return None
        stk = self.If.stacked() if isinstance(self.If, Factors) else None
        if stk is None:
            return None
        Rt, Rx = stk
        nt, na = Rt.shape[1], Rx.shape[1]
        nq = len(self.rows)
        at = self.If.at                                          # each point's stacked row (outside any piece: the zero row)
        off = np.full(nq, -1, dtype=np.int64)
        for pc, sel, _, _, _ in self.If.entries:
            off[sel] = pc.offset
        pts = np.flatnonzero(off >= 0)                           # a point outside the domain is in no piece
        pts = pts[np.lexsort((off[pts], self.rows[pts]))]        # by node, then piece, stably: point order within
        k, o = self.rows[pts], off[pts]
        brk = np.ones(pts.size, dtype=bool); brk[1:] = (k[1:] != k[:-1]) | (o[1:] != o[:-1])
        first = np.flatnonzero(brk)
        n = np.diff(np.append(first, pts.size))
        dt_i = np.int32 if max(nq + 1, self.n_out, self.N) < 2**31 - 1 else np.int64
        seg = np.full((first.size, int(n.max()) if n.size else 0), nq, dtype=dt_i)
        seg[np.repeat(np.arange(first.size), n), np.arange(pts.size) - np.repeat(first, n)] = pts
        seg_k, seg_off = k[first].astype(dt_i), o[first].astype(dt_i)
        kseg = np.searchsorted(seg_k, np.arange(self.n_out + 1))
        return Rt, Rx, at, seg, seg_k, seg_off, kseg, nt, na

    @cached_property
    def _starts(self):
        """First quadrature point of every output node (and the total), the points being grouped by node."""
        return np.searchsorted(self.rows, np.arange(self.n_out + 1))

    def points(self, rows):
        """The quadrature-point range [i0, i1) of the output nodes [lo, hi) = rows."""
        lo, hi = rows
        return int(self._starts[lo]), int(self._starts[hi])

    def _weighted_sum(self, d: np.ndarray, rows=None, cols=None) -> np.ndarray:
        """R @ (diag(d) @ I) as a dense (n_out, N) array; with rows = (lo, hi) the rows of the output nodes
        [lo, hi) only, (hi - lo, N), from d at their quadrature points (d given at every point, or at
        theirs).  The rows are the same sums in the same order whether or not the others are built.  Where I's
        factors serve (_sum_factors) the rows are made from them and I is never expanded; otherwise from I."""
        if rows is None:
            lo, hi = 0, self.n_out
        else:
            lo, hi = rows
        sf = self._sum_factors if np.issubdtype(d.dtype, np.floating) else None
        if sf is not None:
            return self._factor_sum(sf, d, lo, hi, cols)
        if cols is not None:
            return self._weighted_sum(d, rows)[:, cols[0]:cols[1]]
        layout = self._sum_layout
        if layout is None or not np.issubdtype(d.dtype, np.floating):
            from scipy.sparse import diags
            R = self.R if rows is None else self.R[lo:hi]
            return (R @ (diags(d) @ self.I)).toarray()
        indptr, rowidx = layout
        I = self.I
        i0, i1 = (0, len(self.rows)) if rows is None else self.points(rows)
        if i1 == i0:
            return np.zeros((hi - lo, self.N))
        if len(d) != i1 - i0:
            d = d[i0:i1]
        j0, j1 = int(indptr[lo]), int(indptr[hi])
        if rowidx is None:
            data = (I.data[j0:j1].reshape(i1 - i0, -1) * d[:, None]).reshape(-1)
        else:
            data = I.data[j0:j1] * d[rowidx[j0:j1] - i0]
        from scipy.sparse import _sparsetools
        out = np.zeros((hi - lo, self.N))
        _sparsetools.csr_todense(hi - lo, self.N, indptr[lo:hi + 1] - j0, I.indices[j0:j1], data, out)
        return out

    def _factor_sum(self, sf, d: np.ndarray, lo: int, hi: int, cols=None) -> np.ndarray:
        """_weighted_sum from the factors (_sum_factors): the rows [lo, hi) as (hi - lo, N), or their columns
        [c0, c1) = cols only, each (node, piece) block the batched product Rt_S' diag(d_S) Rx_S (the padding's zero
        rows add nothing).  The CSR sum it replaces adds the same terms point by point: the two agree to round-off,
        and a row is the same whichever other rows or columns are built."""
        Rt, Rx, at, seg, seg_k, seg_off, kseg, nt, na = sf
        c0, c1 = (0, self.N) if cols is None else cols
        out = np.zeros((hi - lo, c1 - c0))
        s0, s1 = int(kseg[lo]), int(kseg[hi])
        if s1 == s0:
            return out
        i0, i1 = int(self._starts[lo]), int(self._starts[hi])
        dz = np.zeros(i1 - i0 + 1)                               # d at the rows' points, zero at the padding (last)
        dz[:-1] = d if len(d) == i1 - i0 else d[i0:i1]
        w = nt * na
        tile = self.N % w == 0 and c0 % w == 0 and c1 % w == 0 and not np.any(seg_off[s0:s1] % w)
        out3 = out.reshape(hi - lo, (c1 - c0) // w, w) if tile else None
        # the segments a chunk at a time (each is its own product), so the work buffers stay about 1 MB
        ch = max(1, (1 << 17) // max(seg.shape[1] * max(nt, na), w))
        for a in range(s0, s1, ch):
            b = min(s1, a + ch)
            P = seg[a:b]
            dP = dz[np.minimum(P - i0, i1 - i0)]                 # the padding (nq) is past i1
            A = at[P]                                            # the points' stacked rows
            # the products' operands and result in work buffers (_scratch): the same operations as
            # matmul((Rt[A] * dP).transpose(0, 2, 1), Rx[A]), without their temporaries.  Rx is held as Rx_T.T
            # (Fortran-ordered), so gathering Rx.T along axis=1 reads contiguous rows of Rx_T.
            RtA = np.take(Rt, A, axis=0, out=_scratch("sum_t", A.shape + (nt,)), mode="clip")      # "clip": no bounds
            np.multiply(RtA, dP[:, :, None], out=RtA)                                                 # copy (A is in range)
            RxTA = np.take(Rx.T, A, axis=1, out=_scratch("sum_x", (na,) + A.shape), mode="clip")
            blocks = np.matmul(RtA.transpose(0, 2, 1), RxTA.transpose(1, 2, 0),
                               out=_scratch("sum_b", (b - a, nt, na))).reshape(-1, w)
            if tile:
                # pieces tile the nodes in blocks of w: scatter whole blocks, (node, piece) indices only
                pix = seg_off[a:b] // w - c0 // w; rix = seg_k[a:b] - lo
                if cols is None:
                    out3[rix, pix] = blocks
                else:
                    keep = (pix >= 0) & (pix < (c1 - c0) // w)
                    out3[rix[keep], pix[keep]] = blocks[keep]
                continue
            rix = (seg_k[a:b] - lo)[:, None]; cix = seg_off[a:b][:, None] + np.arange(w) - c0
            if cols is None:
                out[rix, cix] = blocks
            else:
                keep = (cix >= 0) & (cix < c1 - c0)
                out[np.broadcast_to(rix, cix.shape)[keep], cix[keep]] = blocks[keep]
        return out

    def apply(self, factor: np.ndarray, rows=None) -> np.ndarray:
        """Operator with weight = base weight x factor (factor evaluated at the quadrature points); with
        rows = (lo, hi) the rows of those output nodes only, from the factor at every point or at theirs."""
        if self.rows is None:
            n = self.n_out if rows is None else rows[1] - rows[0]
            return np.zeros((n, self.N), dtype=np.result_type(factor, float))
        if rows is None:
            return self._weighted_sum(self.w * factor)
        i0, i1 = self.points(rows)
        f = factor if len(factor) == i1 - i0 else factor[i0:i1]
        return self._weighted_sum(self.w[i0:i1] * f, rows)

    def bilinear(self, f: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """The integrals with both factors known: (n_out, m) for the unknown's nodal vector f (N,) and the
        known's kernel (N_known, m) (or (N_known,) -> (n_out,)); every value is the same sum as
        with_known(kernel[:, j]) @ f, associated pointwise."""
        if self.rows is None:
            return np.zeros((self.n_out,) + kernel.shape[1:])
        g = self.read_unknown(f)
        K = self.read(kernel) if self.Jf is not None else self.J @ kernel
        prod = (self.w * g)[:, None] * K if K.ndim == 2 else self.w * g * K
        return self.R @ prod

    def with_known(self, kernel: np.ndarray, extra: Optional[np.ndarray] = None, rows=None, known=None) -> np.ndarray:
        """Operator whose weight is the known kernel read along the path (times `extra` per point); with
        rows = (lo, hi) the rows of those output nodes only, (hi - lo, N), the known read at their points.  known:
        read_known(kernel), for a caller asking for several row ranges of one kernel."""
        if self.rows is None:
            n = self.n_out if rows is None else rows[1] - rows[0]
            return np.zeros((n, self.N))
        if rows is not None:
            i0, i1 = self.points(rows)
            if known is not None:
                f = known[i0:i1]
            else:
                f = self.read(kernel)[i0:i1] if self.Jf is not None else self.J[i0:i1] @ kernel
            if extra is not None:
                f = f * extra[i0:i1]
            return self.apply(f, rows)
        f = self.read(kernel) if self.Jf is not None else self.J @ kernel
        if extra is not None:
            f = f * extra
        return self.apply(f)
