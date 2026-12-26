"""Two-body motion in compiled code (heliocentric, au, days)."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from .ephem import GM_SUN, OBLIQUITY

MU = GM_SUN
SQRT_MU = math.sqrt(MU)
COS_EPS, SIN_EPS = math.cos(OBLIQUITY), math.sin(OBLIQUITY)
njit = nb.njit(cache=True, error_model="numpy")


@njit
def propagate(r, v, dt, r_out, v_out):
    """Universal-variable propagation of one state by dt; works for any conic."""
    r0 = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    vr = (r[0] * v[0] + r[1] * v[1] + r[2] * v[2]) / r0
    alpha = 2 / r0 - v2 / MU
    x = SQRT_MU * abs(alpha) * dt if abs(alpha) > 1e-6 else SQRT_MU * dt / r0
    c = 0.5
    s = 1 / 6
    for _ in range(40):
        z = alpha * x * x
        if z > 1e-6:
            w = math.sqrt(z)
            c = (1 - math.cos(w)) / z
            s = (w - math.sin(w)) / (w * z)
        elif z < -1e-6:
            w = min(math.sqrt(-z), 50.0)
            c = (math.cosh(w) - 1) / (-z)
            s = (math.sinh(w) - w) / (w * -z)
        else:
            c = 0.5 - z / 24
            s = 1 / 6 - z / 120
        f = r0 * vr / SQRT_MU * x * x * c + (1 - alpha * r0) * x**3 * s + r0 * x - SQRT_MU * dt
        df = r0 * vr / SQRT_MU * x * (1 - alpha * x * x * s) + (1 - alpha * r0) * x * x * c + r0
        d = f / df
        x -= d
        if abs(d) < 1e-12:
            break
    f = 1 - x * x / r0 * c
    g = dt - x**3 / SQRT_MU * s
    for k in range(3):
        r_out[k] = f * r[k] + g * v[k]
    rn = math.sqrt(r_out[0] ** 2 + r_out[1] ** 2 + r_out[2] ** 2)
    fd = SQRT_MU / (rn * r0) * (alpha * x**3 * s - x)
    gd = 1 - x * x / rn * c
    for k in range(3):
        v_out[k] = fd * r[k] + gd * v[k]


@njit
def shape(r, v):
    """a, e, q, inclination [deg, ecliptic]; a < 0 when unbound."""
    rn = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    energy = v2 / 2 - MU / rn
    a = -MU / (2 * energy)
    hx = r[1] * v[2] - r[2] * v[1]
    hy = r[2] * v[0] - r[0] * v[2]
    hz = r[0] * v[1] - r[1] * v[0]
    h2 = hx * hx + hy * hy + hz * hz
    e = math.sqrt(max(0.0, 1 + 2 * energy * h2 / MU**2))
    q = h2 / MU / (1 + e)
    ze = -hy * SIN_EPS + hz * COS_EPS
    return a, e, q, math.degrees(math.acos(max(-1.0, min(1.0, ze / math.sqrt(h2)))))


@njit
def shapes(states):
    """shape() of many heliocentric states (n, 6) -> (n, 4)."""
    out = np.empty((len(states), 4))
    for i in range(len(states)):
        out[i] = shape(states[i, :3], states[i, 3:])
    return out


def to_elements(state, epoch: float) -> dict:
    """Keplerian elements (heliocentric, ecliptic J2000, degrees, JD) in the MPC's field names."""
    rot = np.array([[1, 0, 0], [0, COS_EPS, SIN_EPS], [0, -SIN_EPS, COS_EPS]])
    r, v = rot @ np.asarray(state[:3], float), rot @ np.asarray(state[3:], float)
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    node = np.array([-h[1], h[0], 0.0])
    ev = np.cross(v, h) / MU - r / rn
    e = np.linalg.norm(ev)
    a = 1 / (2 / rn - v @ v / MU)
    if not (0 < e < 1 and a > 0):
        raise ValueError("elements are only written for bound, non-circular orbits")
    hu = h / np.linalg.norm(h)
    argp = np.arctan2(np.cross(node, ev) @ hu, node @ ev)
    nu = np.arctan2(np.cross(ev, r) @ hu, ev @ r)
    ecc = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    return dict(
        arg_pericenter=float(np.degrees(argp) % 360),
        eccentricity=float(e),
        epoch=float(epoch),
        inclination=float(np.degrees(np.arccos(np.clip(hu[2], -1, 1)))),
        lon_asc_node=float(np.degrees(np.arctan2(node[1], node[0])) % 360),
        pericenter_distance=float(a * (1 - e)),
        pericenter_time=float(epoch - (ecc - e * np.sin(ecc)) / np.sqrt(MU / a**3)),
    )


def from_elements(el: dict) -> np.ndarray:
    """Inverse of to_elements: heliocentric equatorial state at el['epoch']."""
    e, q = el["eccentricity"], el["pericenter_distance"]
    a = q / (1 - e)
    n = np.sqrt(MU / a**3)
    m = n * (el["epoch"] - el["pericenter_time"])
    m = (m + np.pi) % (2 * np.pi) - np.pi
    ecc = m + 0.85 * e * np.sign(m)  # Danby's start: safe for every e below 1
    for _ in range(50):
        step = (ecc - e * np.sin(ecc) - m) / (1 - e * np.cos(ecc))
        ecc -= step
        if abs(step) < 1e-14:
            break
    w, o, i = (np.radians(el[k]) for k in ("arg_pericenter", "lon_asc_node", "inclination"))
    cw, sw, co, so, ci, si = np.cos(w), np.sin(w), np.cos(o), np.sin(o), np.cos(i), np.sin(i)
    p = np.array([cw * co - sw * so * ci, cw * so + sw * co * ci, sw * si])
    s = np.array([-sw * co - cw * so * ci, -sw * so + cw * co * ci, cw * si])
    b = a * np.sqrt(1 - e * e)
    rate = n / (1 - e * np.cos(ecc))
    r = a * (np.cos(ecc) - e) * p + b * np.sin(ecc) * s
    v = -a * np.sin(ecc) * rate * p + b * np.cos(ecc) * rate * s
    back = np.array([[1, 0, 0], [0, COS_EPS, -SIN_EPS], [0, SIN_EPS, COS_EPS]])
    return np.r_[back @ r, back @ v]
