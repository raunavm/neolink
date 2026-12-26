"""Tracklet linking over nights and stations, in compiled code.

Each tracklet is a "normal point": a direction and an angular rate at its mean time, plus the observer's position
and velocity then. Two of these numbers are missing for an orbit, the distance and its rate. For every tracklet in
turn (the anchor) the linker

1. lays a grid over (distance, distance rate) and keeps the nodes that are bound orbits with a small enough q;
2. pairs the anchor with every later or earlier tracklet that lies where some node puts it and moves as that node
   says, and fits an orbit to the two;
3. predicts, from each pair's orbit and covariance, where a third night must be, and refits with every tracklet found;
4. adds further tracklets while the fit stays good.

Motion is two-body here; the survivors are refitted with full n-body dynamics in `astro.engine_a`.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from ..astro.ephem import ARCSEC, C_AU_DAY, EARTH, bodies, sun_state
from ..astro.kepler import MU, njit, propagate, shape


@njit
def tangent_basis(u, ea, ed):
    c = math.sqrt(u[0] ** 2 + u[1] ** 2)
    if c < 1e-9:
        c = 1e-9
    ea[0] = -u[1] / c
    ea[1] = u[0] / c
    ea[2] = 0.0
    ed[0] = -u[2] * ea[1]
    ed[1] = u[2] * ea[0]
    ed[2] = u[0] * ea[1] - u[1] * ea[0]


@njit
def state_of(p, uA, eaA, edA, RA, VA, r, v):
    """p = (x, y [rad on A's tangent plane], xdot, ydot [rad/d], ln rho, rhodot) -> heliocentric state_of at t_A - rho/c"""
    rho = math.exp(p[4])
    u = np.empty(3)
    n = 0.0
    for k in range(3):
        u[k] = uA[k] + p[0] * eaA[k] + p[1] * edA[k]
        n += u[k] ** 2
    n = math.sqrt(n)
    s = 0.0
    for k in range(3):
        u[k] /= n
    ud = np.empty(3)
    for k in range(3):
        ud[k] = p[2] * eaA[k] + p[3] * edA[k]
        s += ud[k] * u[k]
    for k in range(3):
        ud[k] = (ud[k] - s * u[k]) / n
    for k in range(3):
        r[k] = RA[k] + rho * u[k]
        v[k] = VA[k] + p[5] * u[k] + rho * ud[k]
    return rho / C_AU_DAY


@njit
def predict(r, v, dt, R, V, u0, ea, ed, o):
    """predicted (x, y, xdot, ydot) on the tangent plane at u0 for state_of (r, v) propagated by dt (emission time already relative)."""
    ro = np.empty(3)
    vo = np.empty(3)
    propagate(r, v, dt, ro, vo)
    tau = 0.0
    rn3 = (ro[0] ** 2 + ro[1] ** 2 + ro[2] ** 2) ** 1.5
    d = np.empty(3)
    w = np.empty(3)
    for _ in range(3):
        n = 0.0
        for k in range(3):
            d[k] = ro[k] - vo[k] * tau - 0.5 * MU * ro[k] / rn3 * tau * tau - R[k]
            n += d[k] ** 2
        n = math.sqrt(n)
        tau = n / C_AU_DAY
    c = 0.0
    cd = 0.0
    for k in range(3):
        w[k] = vo[k] + MU * ro[k] / rn3 * tau - V[k]
    rr = 0.0
    for k in range(3):
        rr += w[k] * d[k] / n
    g = 1 - rr / C_AU_DAY  # light-time derivative on the object's velocity (small)
    for k in range(3):
        w[k] = (vo[k] + MU * ro[k] / rn3 * tau) * g - V[k]
    for k in range(3):
        c += d[k] * u0[k]
        cd += w[k] * u0[k]
    if c <= 0:
        o[:] = 1e3
        return n
    x = 0.0
    y = 0.0
    xd = 0.0
    yd = 0.0
    for k in range(3):
        x += d[k] * ea[k]
        y += d[k] * ed[k]
        xd += w[k] * ea[k]
        yd += w[k] * ed[k]
    o[0] = x / c
    o[1] = y / c
    o[2] = (xd - o[0] * cd) / c
    o[3] = (yd - o[1] * cd) / c
    return n


@njit
def _residuals(p, A, idx, m, H, res):
    """normalised residuals of the m tracklets idx (first = the anchor packet A)."""
    uA, eaA, edA, RA, VA, tA = A
    T, UU, EA, ED, UD, R, V, SP, SR = H
    r = np.empty(3)
    v = np.empty(3)
    o = np.empty(4)
    tau = state_of(p, uA, eaA, edA, RA, VA, r, v)
    for j in range(m):
        k = idx[j]
        predict(r, v, T[k] - tA + tau, R[k], V[k], UU[k], EA[k], ED[k], o)
        res[4 * j] = o[0] / SP[k]
        res[4 * j + 1] = o[1] / SP[k]
        res[4 * j + 2] = (o[2] - UD[k, 0]) / SR[k]
        res[4 * j + 3] = (o[3] - UD[k, 1]) / SR[k]


_STEP = np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-5, 1e-7])


@njit
def _solve6(M, b):
    """symmetric positive solve by Cholesky with diagonal scaling; returns ok flag, x"""
    n = 6
    d = np.empty(n)
    L = np.zeros((n, n))
    x = np.zeros(n)
    for i in range(n):
        if not M[i, i] > 0:
            return False, x
        d[i] = 1 / math.sqrt(M[i, i])
    for i in range(n):
        for j in range(i + 1):
            s = M[i, j] * d[i] * d[j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 1e-15:
                    return False, x
                L[i, i] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    for i in range(n):
        s = b[i] * d[i]
        for k in range(i):
            s -= L[i, k] * x[k]
        x[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for k in range(i + 1, n):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]
    for i in range(n):
        x[i] *= d[i]
    return True, x


@njit
def refine(p, A, idx, m, H, nit, N):
    """LM in place; N returns J^T J. weak priors (ln rho sigma 5 about 0.3 au, rhodot sigma 0.1) only regularise."""
    M4 = 4 * m
    res = np.empty(M4)
    r2 = np.empty(M4)
    J = np.empty((M4, 6))
    _residuals(p, A, idx, m, H, res)
    lam = 1e-3

    def pr(q):
        return ((q[4] + 1.2) / 5) ** 2 + (q[5] / 0.1) ** 2

    c = (res * res).sum() + pr(p)
    pn = np.empty(6)
    g = np.empty(6)
    M = np.empty((6, 6))
    for it in range(nit):
        for k in range(6):
            pn[:] = p
            pn[k] += _STEP[k]
            _residuals(pn, A, idx, m, H, r2)
            for a in range(M4):
                J[a, k] = (r2[a] - res[a]) / _STEP[k]
        for i in range(6):
            g[i] = 0.0
            for a in range(M4):
                g[i] -= J[a, i] * res[a]
            for j in range(6):
                s = 0.0
                for a in range(M4):
                    s += J[a, i] * J[a, j]
                N[i, j] = s
        N[4, 4] += 1 / 25.0
        N[5, 5] += 100.0
        g[4] -= (p[4] + 1.2) / 25.0
        g[5] -= p[5] * 100.0
        done = True
        for _ in range(8):
            M[:] = N
            for i in range(6):
                M[i, i] *= 1 + lam
            ok, dx = _solve6(M, g)
            if ok:
                f = 1.0
                if abs(dx[4]) > 0.7:
                    f = 0.7 / abs(dx[4])
                if abs(dx[5]) * f > 0.01:
                    f = 0.01 / abs(dx[5])
                for i in range(6):
                    pn[i] = p[i] + f * dx[i]
                _residuals(pn, A, idx, m, H, r2)
                c2 = (r2 * r2).sum() + pr(pn)
                if c2 < c:
                    dc = c - c2
                    p[:] = pn
                    res[:] = r2
                    c = c2
                    lam = max(lam * 0.2, 1e-9)
                    done = dc < 1e-3 * (1 + 1e-3 * c)
                    break
            lam *= 6.0
        if done:
            break
    return c - pr(p)


@njit
def _invert6(N, C):
    b = np.zeros(6)
    for i in range(6):
        b[:] = 0
        b[i] = 1
        ok, x = _solve6(N, b)
        if not ok:
            return False
        C[:, i] = x
    return True


RHO_MIN = 0.03  # domain: every linked tracklet at topocentric distance >= 0.03 au (H < 24 there would be V < 17)
RHO_GRID = np.exp(np.linspace(math.log(RHO_MIN), math.log(3.0), 36))
RHODOT_GRID = np.linspace(-0.027, 0.027, 25)


@njit
def _bound_nodes(A, udA, QN, P, X, G):
    """start nodes; P params, X heliocentric states at t_A, G grid indices. returns count"""
    uA, eaA, edA, RA, VA, tA = A
    n = 0
    r = np.empty(3)
    v = np.empty(3)
    for i in range(len(RHO_GRID)):
        for j in range(len(RHODOT_GRID)):
            P[n, 0] = 0
            P[n, 1] = 0
            P[n, 2] = udA[0]
            P[n, 3] = udA[1]
            P[n, 4] = math.log(RHO_GRID[i])
            P[n, 5] = RHODOT_GRID[j]
            state_of(P[n], uA, eaA, edA, RA, VA, r, v)
            a, e, q, inc = shape(r, v)
            if a > 0 and e < 1 and q < QN:
                X[n, :3] = r
                X[n, 3:] = v
                G[n, 0] = i
                G[n, 1] = j
                n += 1
    return n


@njit
def _node_view(X, h, R, V, u0, ea, ed, o):
    """table state_of X advanced by h (|h| <= 0.5 d, second order) seen from (R, V): tangent-plane x, y, xdot, ydot at u0."""
    r2 = X[0] ** 2 + X[1] ** 2 + X[2] ** 2
    g = MU / (r2 * math.sqrt(r2))
    f = 1 - 0.5 * g * h * h
    c = 0.0
    cd = 0.0
    x = 0.0
    y = 0.0
    xd = 0.0
    yd = 0.0
    for k in range(3):
        d = X[k] * f + X[k + 3] * h - R[k]
        w = X[k + 3] - g * h * X[k] - V[k]
        c += d * u0[k]
        cd += w * u0[k]
        x += d * ea[k]
        y += d * ed[k]
        xd += w * ea[k]
        yd += w * ed[k]
    o[0] = x / c
    o[1] = y / c
    o[2] = (xd - o[0] * cd) / c
    o[3] = (yd - o[1] * cd) / c


RATE_NONLINEARITY = 0.05  # error of the linear rate prediction inside a grid cell, as a fraction of the cell
PAIR_GATE = 25.0  # chi2 (2 dof) of the linear pair test
MAX_THIRD = 40  # best third sightings tried for each pair
MAX_MEMBERS = 12
N_OUT = 15 + MAX_MEMBERS  # m, chi2, a, e, q, i, sigma_q, p(6), pair chi2, d2 of the third, members


def earth_table(t_min: float, t_max: float) -> tuple[float, np.ndarray]:
    """Heliocentric Earth (position, velocity) on whole days covering the interval."""
    first = math.floor(t_min) - 1.0
    t = first + np.arange(int(math.ceil(t_max - first)) + 2)
    sun_p, sun_v = sun_state(t)
    earth = bodies(t)[:, EARTH]
    h = 0.01
    vel = (bodies(t + h)[:, EARTH] - bodies(t - h)[:, EARTH]) / (2 * h)
    return first, np.concatenate([earth - sun_p, vel - sun_v], 1)


@njit
def _earth_at(t, earth, r, v):
    first, table = earth
    i = int(round(t - first))
    h = t - first - i
    r2 = table[i, 0] ** 2 + table[i, 1] ** 2 + table[i, 2] ** 2
    g = MU / (r2 * math.sqrt(r2))
    for k in range(3):
        r[k] = table[i, k] + table[i, 3 + k] * h - 0.5 * g * h * h * table[i, k]
        v[k] = table[i, 3 + k] - g * h * table[i, k]


@njit
def _prepare(A, udA, sr_anchor, g, QN, earth, P, X, G, gid, TAB, GATE, cen, rad, DIR):
    """Bound nodes, their states on every integer day within g days, and the size of each grid cell on the sky."""
    uA, eaA, edA, RA, VA, tA = A
    nn = _bound_nodes(A, udA, QN, P, X, G)
    if nn == 0:
        return 0
    r = np.empty(3)
    v = np.empty(3)
    nd = 2 * g + 1
    # ephemeris table of every node on integer days about t_A
    for d in range(nd):
        for a in range(nn):
            propagate(X[a, :3], X[a, 3:], float(d - g), r, v)
            TAB[d, a, :3] = r
            TAB[d, a, 3:] = v
    gid[:] = -1
    for a in range(nn):
        gid[G[a, 0], G[a, 1]] = a
    # seen from Earth's centre: enough for the size of the grid cells and for a safe first cut on the sky
    R0 = np.empty(3)
    V0 = np.empty(3)
    u = np.empty((nn, 3))
    for d in range(nd):
        _earth_at(tA + d - g, earth, R0, V0)
        cx = np.zeros(3)
        for a in range(nn):
            n2 = 0.0
            for k in range(3):
                u[a, k] = TAB[d, a, k] - R0[k]
                n2 += u[a, k] ** 2
            n2 = math.sqrt(n2)
            w2 = 0.0
            wr = 0.0
            for k in range(3):
                u[a, k] /= n2
                cx[k] += u[a, k]
                w = TAB[d, a, 3 + k] - V0[k]
                w2 += w * w
                wr += w * u[a, k]
            for k in range(3):
                DIR[d, a, k] = u[a, k]
                DIR[d, a, 3 + k] = (TAB[d, a, 3 + k] - V0[k] - wr * u[a, k]) / n2
            turn = 0.5 * math.sqrt(w2) / n2  # largest angle moved within half a day
            DIR[d, a, 6] = 2.0 if turn > 0.4 else 1.5 * turn * turn + 1.2e-4 / n2
        c = math.sqrt((cx * cx).sum()) + 1e-12
        rm = 0.0
        for a in range(nn):
            m2 = 0.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
                i, j = G[a, 0] + di, G[a, 1] + dj
                if 0 <= i < len(RHO_GRID) and 0 <= j < len(RHODOT_GRID) and gid[i, j] >= 0:
                    b = gid[i, j]
                    s = 0.0
                    for k in range(3):
                        s += (u[a, k] - u[b, k]) ** 2
                    m2 = max(m2, s)
            GATE[d, a] = 0.75 * math.sqrt(m2) + 0.001 + 5 * sr_anchor * abs(d - g)
            s = 0.0
            for k in range(3):
                s += (u[a, k] - cx[k] / c) ** 2
            rm = max(rm, math.sqrt(s) + GATE[d, a])
            DIR[d, a, 6] = (DIR[d, a, 6] + GATE[d, a]) ** 2
        cen[d] = cx / c
        rad[d] = rm + 0.02
    return nn


@njit
def _find_pairs(A, selfk, H, lo, hi, g, nn, GAP, DTMIN, C2, W, PB, PP, PC, stat):
    """Two-night orbits of the anchor with every compatible tracklet."""
    uA, eaA, edA, RA, VA, tA = A
    T, UU, EA, ED, UD, R, V, SP, SR = H
    P, X, G, gid, TAB, GATE, cen, rad, DIR = W
    r = np.empty(3)
    v = np.empty(3)
    f0 = np.empty(4)
    f1 = np.empty(4)
    f2 = np.empty(4)
    npair = 0
    idx = np.empty(MAX_MEMBERS, np.int64)
    N = np.empty((6, 6))
    p = np.empty(6)
    ntry = 0
    idx[0] = selfk
    for b in range(lo, hi):
        dt = T[b] - tA
        if abs(dt) < DTMIN or abs(dt) > GAP or b == selfk:
            continue
        d = int(round(dt)) + g
        h = dt - (d - g)
        s = 0.0
        for k in range(3):
            s += (UU[b, k] - cen[d, k]) ** 2
        if s > rad[d] ** 2:
            continue
        best = 1.0
        ba = -1
        bal = 0.0
        bbe = 0.0
        ub = UU[b]
        wB = math.hypot(UD[b, 0], UD[b, 1])
        near = DIR[d]
        for a in range(nn):
            q0 = near[a, 0] + near[a, 3] * h - ub[0]
            q1 = near[a, 1] + near[a, 4] * h - ub[1]
            q2 = near[a, 2] + near[a, 5] * h - ub[2]
            if q0 * q0 + q1 * q1 + q2 * q2 > near[a, 6]:
                continue
            r2 = TAB[d, a, 0] ** 2 + TAB[d, a, 1] ** 2 + TAB[d, a, 2] ** 2
            f = 1 - 0.5 * MU * h * h / (r2 * math.sqrt(r2))
            dd0 = TAB[d, a, 0] * f + TAB[d, a, 3] * h - R[b, 0]
            dd1 = TAB[d, a, 1] * f + TAB[d, a, 4] * h - R[b, 1]
            dd2 = TAB[d, a, 2] * f + TAB[d, a, 5] * h - R[b, 2]
            n2 = math.sqrt(dd0 * dd0 + dd1 * dd1 + dd2 * dd2)
            s = (dd0 / n2 - ub[0]) ** 2 + (dd1 / n2 - ub[1]) ** 2 + (dd2 / n2 - ub[2]) ** 2
            if n2 < RHO_MIN or s > GATE[d, a] ** 2:
                continue
            # local linear solution for (ln rho, rhodot) that puts the object at B, then its predicted rate against B's measured rate
            i, j = G[a, 0], G[a, 1]
            b1 = -1
            b2 = -1
            s1 = 1
            s2 = 1
            if i + 1 < len(RHO_GRID) and gid[i + 1, j] >= 0:
                b1 = gid[i + 1, j]
            elif i > 0 and gid[i - 1, j] >= 0:
                b1 = gid[i - 1, j]
                s1 = -1
            if j + 1 < len(RHODOT_GRID) and gid[i, j + 1] >= 0:
                b2 = gid[i, j + 1]
            elif j > 0 and gid[i, j - 1] >= 0:
                b2 = gid[i, j - 1]
                s2 = -1
            _node_view(TAB[d, a], h, R[b], V[b], ub, EA[b], ED[b], f0)
            al = 0.0
            be = 0.0
            if b1 >= 0 and b2 >= 0:
                _node_view(TAB[d, b1], h, R[b], V[b], ub, EA[b], ED[b], f1)
                _node_view(TAB[d, b2], h, R[b], V[b], ub, EA[b], ED[b], f2)
                a1 = f1[0] - f0[0]
                a2 = f1[1] - f0[1]
                c1 = f2[0] - f0[0]
                c3 = f2[1] - f0[1]
                det = a1 * c3 - a2 * c1
                nr = math.hypot(a1, a2) * math.hypot(c1, c3)
                if abs(det) > 0.03 * nr and nr > 0:
                    al = (-f0[0] * c3 + f0[1] * c1) / det
                    be = (-a1 * f0[1] + a2 * f0[0]) / det
                else:  # sheet seen edge-on: along the longer direction only
                    l1 = a1 * a1 + a2 * a2
                    l2 = c1 * c1 + c3 * c3
                    if l1 >= l2:
                        al = -(f0[0] * a1 + f0[1] * a2) / l1
                    else:
                        be = -(f0[0] * c1 + f0[1] * c3) / l2
                mxx = max(abs(al), abs(be))
                if mxx > 1.5:
                    al *= 1.5 / mxx
                    be *= 1.5 / mxx
                d1 = f1[2] - f0[2]
                d2_ = f1[3] - f0[3]
                e1 = f2[2] - f0[2]
                e2 = f2[3] - f0[3]
                w0 = f0[2] + al * d1 + be * e1 - UD[b, 0]
                w1 = f0[3] + al * d2_ + be * e2 - UD[b, 1]
                rx = f0[0] + al * a1 + be * c1
                ry = f0[1] + al * a2 + be * c3
                # A's rate error moves B by dt*dw and is re-absorbed by (al, be): rate residual responds as M = 1 - dt * Jw Jp^-1
                sA = SR[selfk]
                m00 = 1.0
                m01 = 0.0
                m10 = 0.0
                m11 = 1.0
                if abs(det) > 0.03 * nr and nr > 0:
                    m00 -= dt * (d1 * c3 - e1 * a2) / det
                    m01 -= dt * (-d1 * c1 + e1 * a1) / det
                    m10 -= dt * (d2_ * c3 - e2 * a2) / det
                    m11 -= dt * (-d2_ * c1 + e2 * a1) / det
                nl = RATE_NONLINEARITY * (math.hypot(d1, d2_) + math.hypot(e1, e2)) * (0.3 + abs(al) + abs(be))
                v0 = SR[b] ** 2 + nl * nl
                if nl > 0.1 * max(wB, 0.0035):
                    continue  # cell too coarse for this epoch gap: left to the pairs with a smaller gap
                c00 = v0 + sA * sA * (m00 * m00 + m01 * m01)
                c11 = v0 + sA * sA * (m10 * m10 + m11 * m11)
                c01 = sA * sA * (m00 * m10 + m01 * m11)
                dd = c00 * c11 - c01 * c01
                cg = (w0 * w0 * c11 - 2 * w0 * w1 * c01 + w1 * w1 * c00) / dd
                rt = 0.15 * (math.sqrt(a1 * a1 + a2 * a2) + math.sqrt(c1 * c1 + c3 * c3)) + 5 * sA * abs(dt) + 1e-4
                z = max(cg / PAIR_GATE, (rx * rx + ry * ry) / (rt * rt))
            else:
                continue
            if z < best:
                best = z
                ba = a
                bal = al * s1
                bbe = be * s2
        if ba < 0:
            continue
        ntry += 1
        p[:] = P[ba]
        p[4] += bal * (math.log(RHO_GRID[1]) - math.log(RHO_GRID[0]))
        p[5] += bbe * (RHODOT_GRID[1] - RHODOT_GRID[0])
        idx[1] = b
        c2 = refine(p, A, idx, 2, H, 10, N)
        if not c2 <= C2:
            continue
        state_of(p, uA, eaA, edA, RA, VA, r, v)
        a_, e_, q_, i_ = shape(r, v)
        if not (e_ < 1.05):
            continue
        if npair < len(PB):
            PB[npair] = b
            PP[npair] = p
            PC[npair] = c2
            npair += 1
        else:
            stat[4] += 1
    stat[1] = ntry
    stat[2] = npair
    return npair


@njit
def _grow(A, selfk, H, lo, hi, g, GAP, WINDOW, DTMIN, ARCMIN, D3, C3, npair, PB, PP, PC, out, stat):
    """Third and further nights for every pair orbit; returns the number of links written to `out`."""
    uA, eaA, edA, RA, VA, tA = A
    T, UU, EA, ED, UD, R, V, SP, SR = H
    nd = 2 * g + 1
    r = np.empty(3)
    v = np.empty(3)
    p = np.empty(6)
    N = np.empty((6, 6))
    idx = np.empty(MAX_MEMBERS, np.int64)
    idx[0] = selfk
    C = np.empty((6, 6))
    JT = np.empty((nd, 7, 6))
    o = np.empty(4)
    o2 = np.empty(4)
    J = np.empty((4, 6))
    S = np.empty((4, 4))
    nout = 0
    seen = set()
    for ip in range(npair):
        b = PB[ip]
        p[:] = PP[ip]
        idx[1] = b
        refine(p, A, idx, 2, H, 2, N)
        if not _invert6(N, C):
            continue
        tau = state_of(p, uA, eaA, edA, RA, VA, r, v)
        r1 = np.empty(3)
        v1 = np.empty(3)
        pn = np.empty(6)
        for k in range(7):
            pn[:] = p
            if k:
                pn[k - 1] += _STEP[k - 1]
            tk = state_of(pn, uA, eaA, edA, RA, VA, r1, v1)
            for d in range(nd):
                propagate(r1, v1, d - g + tk, r, v)
                JT[d, k, :3] = r
                JT[d, k, 3:] = v
        cc = []
        for q in range(lo, hi):
            dt = T[q] - tA
            if abs(dt) < DTMIN or abs(dt) > GAP or abs(T[q] - T[b]) < DTMIN or q == selfk:
                continue
            if max(dt, T[b] - tA, 0.0) - min(dt, T[b] - tA, 0.0) > WINDOW:
                continue
            d = int(round(dt)) + g
            h = dt - (d - g)
            uq = UU[q]
            far = False
            for k in range(7):
                r2 = JT[d, k, 0] ** 2 + JT[d, k, 1] ** 2 + JT[d, k, 2] ** 2
                gm = MU / (r2 * math.sqrt(r2))
                n2 = 0.0
                hh = h
                for _ in range(2):
                    f = 1 - 0.5 * gm * hh * hh
                    dx = JT[d, k, 0] * f + JT[d, k, 3] * hh - R[q, 0]
                    dy = JT[d, k, 1] * f + JT[d, k, 4] * hh - R[q, 1]
                    dz = JT[d, k, 2] * f + JT[d, k, 5] * hh - R[q, 2]
                    n2 = math.sqrt(dx * dx + dy * dy + dz * dz)
                    hh = h - n2 / C_AU_DAY
                if k == 0 and (dx / n2 - uq[0]) ** 2 + (dy / n2 - uq[1]) ** 2 + (dz / n2 - uq[2]) ** 2 > 0.0055:
                    far = True
                    break  # 4.2 deg
                w0 = JT[d, k, 3] - gm * hh * JT[d, k, 0] - V[q, 0]
                w1 = JT[d, k, 4] - gm * hh * JT[d, k, 1] - V[q, 1]
                w2 = JT[d, k, 5] - gm * hh * JT[d, k, 2] - V[q, 2]
                c = dx * uq[0] + dy * uq[1] + dz * uq[2]
                cd = w0 * uq[0] + w1 * uq[1] + w2 * uq[2]
                o2[0] = (dx * EA[q, 0] + dy * EA[q, 1]) / c
                o2[1] = (dx * ED[q, 0] + dy * ED[q, 1] + dz * ED[q, 2]) / c
                o2[2] = (w0 * EA[q, 0] + w1 * EA[q, 1] - o2[0] * cd) / c
                o2[3] = (w0 * ED[q, 0] + w1 * ED[q, 1] + w2 * ED[q, 2] - o2[1] * cd) / c
                if k == 0:
                    o[:] = o2
                else:
                    for a in range(4):
                        J[a, k - 1] = (o2[a] - o[a]) / _STEP[k - 1]
            if far:
                continue
            # 4-d Mahalanobis with the pair covariance (x2 inflation for nonlinearity)
            for a in range(4):
                for c_ in range(4):
                    s = 0.0
                    for i in range(6):
                        for j in range(6):
                            s += J[a, i] * C[i, j] * J[c_, j]
                    S[a, c_] = 2 * s
            S[0, 0] += SP[q] ** 2 + (3 * ARCSEC) ** 2
            S[1, 1] += SP[q] ** 2 + (3 * ARCSEC) ** 2
            S[2, 2] += SR[q] ** 2
            S[3, 3] += SR[q] ** 2
            y0 = np.array([o[0], o[1], o[2] - UD[q, 0], o[3] - UD[q, 1]])
            sc = np.empty(4)
            for a in range(4):
                sc[a] = 1 / math.sqrt(S[a, a])
            for a in range(4):
                y0[a] *= sc[a]
                for c_ in range(4):
                    S[a, c_] *= sc[a] * sc[c_]
            for a in range(4):
                S[a, a] += 1e-9
            d2 = (y0 * np.linalg.solve(S, y0)).sum()
            if d2 <= D3:
                cc.append((d2, q))
        cc.sort()
        if len(cc) > MAX_THIRD:
            stat[4] += 1  # counted as a limit that was reached: the search is not complete for this anchor
        for d2, q in cc[:MAX_THIRD]:
            idx[1] = b
            idx[2] = q
            p[:] = PP[ip]
            c3 = refine(p, A, idx, 3, H, 15, N)
            stat[3] += 1
            if not c3 <= C3:
                continue
            arc = max(T[b], T[q], tA) - min(T[b], T[q], tA)
            if arc < ARCMIN:
                continue
            m = 3
            ch = c3
            # greedy extension: predicted residual with the current orbit (position within 5 sigma after refit)
            used = {b, q, selfk}
            while m < MAX_MEMBERS:
                tau = state_of(p, uA, eaA, edA, RA, VA, r, v)
                bz = 1e9
                bk = -1
                _invert6(N, C)
                for z in range(lo, hi):
                    if z in used or abs(T[z] - tA) > GAP:
                        continue
                    same = False
                    for k in range(m):
                        if abs(T[z] - T[idx[k]]) < 1e-6:
                            same = True
                    if same:
                        continue
                    d = int(round(T[z] - tA)) + g
                    h = T[z] - tA - (d - g)
                    s = 0.0
                    n2 = 0.0  # coarse sky cut (3.1 deg) with the pair orbit's day table
                    for k in range(3):
                        n2 += (JT[d, 0, k] + JT[d, 0, k + 3] * h - R[z, k]) ** 2
                    n2 = math.sqrt(n2)
                    for k in range(3):
                        s += ((JT[d, 0, k] + JT[d, 0, k + 3] * h - R[z, k]) / n2 - UU[z, k]) ** 2
                    if s > 0.003:
                        continue
                    predict(r, v, T[z] - tA + tau, R[z], V[z], UU[z], EA[z], ED[z], o)
                    s = math.hypot(o[0], o[1]) / ARCSEC
                    if s < 120.0 and math.hypot(o[2] - UD[z, 0], o[3] - UD[z, 1]) < 6 * SR[z] + 60 * ARCSEC and s < bz:
                        bz = s
                        bk = z
                if bk < 0:
                    break
                used.add(bk)
                pn[:] = p
                idx[m] = bk
                c4 = refine(pn, A, idx, m + 1, H, 15, N)
                if c4 - ch <= 25.0 and c4 <= C3 + 9.0 * (m - 2):
                    p[:] = pn
                    ch = c4
                    m += 1
            c3 = refine(p, A, idx, m, H, 3, N)
            state_of(p, uA, eaA, edA, RA, VA, r, v)
            a_, e_, q_, i_ = shape(r, v)
            if not e_ < 1.0:
                continue
            key = 0
            for k in range(m):
                key += (idx[k] + 1) * (idx[k] + 7919) % 1000003 * 31 + idx[k]
            if key in seen:
                continue
            seen.add(key)
            sq = 9.0
            if _invert6(N, C):  # sigma_q by numerical gradient
                gq = np.empty(6)
                for k in range(6):
                    pn[:] = p
                    pn[k] += _STEP[k]
                    state_of(pn, uA, eaA, edA, RA, VA, r, v)
                    gq[k] = (shape(r, v)[2] - q_) / _STEP[k]
                s = 0.0
                for i in range(6):
                    for j in range(6):
                        s += gq[i] * C[i, j] * gq[j]
                sq = math.sqrt(max(s, 0.0))
            if nout < len(out):
                w = out[nout]
                w[:] = -1
                w[0] = m
                w[1] = c3
                w[2] = a_
                w[3] = e_
                w[4] = q_
                w[5] = i_
                w[6] = sq
                w[7:13] = p
                w[13] = PC[ip]
                w[14] = d2
                for k in range(m):
                    w[15 + k] = idx[k]
                nout += 1
            else:
                stat[5] += 1
    return nout


@njit
def link_anchor(A, udA, selfk, H, lo, hi, opt, earth, max_pairs, out, stat):
    """All links of one anchor. Row `selfk` of H is the anchor itself. stat: nodes, pairs tried, pairs kept, triples
    tried, pairs lost to the cap, links lost to the cap."""
    GAP, WINDOW, DTMIN, ARCMIN, QN, C2, D3, C3 = opt
    n = len(RHO_GRID) * len(RHODOT_GRID)
    g = int(GAP) + 1
    nd = 2 * g + 1
    P = np.empty((n, 6))
    X = np.empty((n, 6))
    G = np.empty((n, 2), np.int64)
    gid = np.empty((len(RHO_GRID), len(RHODOT_GRID)), np.int64)
    TAB = np.empty((nd, n, 6))
    GATE = np.empty((nd, n))
    cen = np.empty((nd, 3))
    rad = np.empty(nd)
    DIR = np.empty((nd, n, 7))  # direction and its rate per node and day, and the squared safe radius
    nn = _prepare(A, udA, H[8][selfk], g, QN, earth, P, X, G, gid, TAB, GATE, cen, rad, DIR)
    stat[0] = nn
    if nn == 0:
        return 0
    PB = np.empty(max_pairs, np.int64)
    PP = np.empty((max_pairs, 6))
    PC = np.empty(max_pairs)
    W = (P, X, G, gid, TAB, GATE, cen, rad, DIR)
    npair = _find_pairs(A, selfk, H, lo, hi, g, nn, GAP, DTMIN, C2, W, PB, PP, PC, stat)
    if npair == 0:
        return 0
    return _grow(A, selfk, H, lo, hi, g, GAP, WINDOW, DTMIN, ARCMIN, D3, C3, npair, PB, PP, PC, out, stat)


@nb.njit(parallel=True, cache=True, error_model="numpy")
def link_block(anchors, H, n_hay, opt, earth, max_pairs, max_links):
    """Links of many anchors at once. Rows of H beyond n_hay are null anchors: searched for, never searched in."""
    n = len(anchors)
    out = np.empty((n, max_links, N_OUT))
    count = np.zeros(n, np.int64)
    stats = np.zeros((n, 6), np.int64)
    T, UU, EA, ED, UD, R, V = H[0], H[1], H[2], H[3], H[4], H[5], H[6]
    for i in nb.prange(n):
        k = anchors[i]
        A = (UU[k].copy(), EA[k].copy(), ED[k].copy(), R[k].copy(), V[k].copy(), T[k])
        lo = np.searchsorted(T[:n_hay], T[k] - opt[0])
        hi = np.searchsorted(T[:n_hay], T[k] + opt[0])
        count[i] = link_anchor(A, UD[k].copy(), k, H, lo, hi, opt, earth, max_pairs, out[i], stats[i])
    return out, count, stats
