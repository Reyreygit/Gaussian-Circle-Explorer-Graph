"""
Gauss Circle Conjecture Explorer
--------------------------------
Interactive experimental number theory workstation for the Gauss Circle Problem:
    E(r) = N(r) - pi * r^2

Optional scientific accelerators: pip install numpy numba mpmath sympy
"""

import argparse
import csv
from decimal import Decimal, ROUND_FLOOR, getcontext
from functools import lru_cache
import math
from pathlib import Path
import threading
import time
import tkinter as tk
import traceback
from tkinter import ttk

try:
    import numpy as np
except ImportError:
    np = None
    HAS_NUMPY = False
else:
    HAS_NUMPY = True

try:
    import numba
except ImportError:
    numba = None
    HAS_NUMBA = False
else:
    HAS_NUMBA = HAS_NUMPY

try:
    import mpmath as mp
except ImportError:
    mp = None
    HAS_MPMATH = False
else:
    HAS_MPMATH = True
    mp.mp.dps = 50

try:
    import sympy as sp
    from sympy.ntheory import factorint as sympy_factorint
    from sympy.solvers.diophantine.diophantine import diop_general_sum_of_squares
except ImportError:
    sp = None
    sympy_factorint = None
    diop_general_sum_of_squares = None
    HAS_SYMPY = False
else:
    HAS_SYMPY = True

getcontext().prec = 50
PI_DEC = Decimal("3.14159265358979323846264338327950288419716939937510")
MEAN_SQUARE_CONST = 0.4517521593
DEFAULT_MAX_R = 10_000_000 if HAS_NUMBA else 1_000_000

if HAS_NUMBA:
    @numba.njit(inline="always")
    def _numba_isqrt64(n):
        """Bitwise integer square root, exact for nonnegative signed int64."""
        result = 0
        bit = 1 << 62
        while bit > n:
            bit >>= 2
        while bit:
            if n >= result + bit:
                n -= result + bit
                result = (result >> 1) + bit
            else:
                result >>= 1
            bit >>= 2
        return result

    @numba.njit(parallel=True, fastmath=False)
    def _numba_octant_tail(r_sq, diag, r_int):
        total = 0
        for x in numba.prange(diag + 1, r_int + 1):
            total += _numba_isqrt64(r_sq - x * x)
        return total


def to_decimal_r(r_val):
    if isinstance(r_val, Decimal):
        return r_val
    if isinstance(r_val, (int, str)):
        return Decimal(str(r_val))
    return Decimal(str(float(r_val)))


def _floor_r_sq(r_val):
    """Return floor(r^2), preserving the decimal representation of r."""
    return int(
        (to_decimal_r(r_val) ** 2).to_integral_value(rounding=ROUND_FLOOR)
    )


def exact_error_decimal(n_pts, r_val):
    return eval_n_and_error(r_val, n_override=n_pts)[1]


def exact_error_at_sqrt_k(n_pts, k):
    return eval_n_and_error(
        Decimal(k).sqrt(), n_override=n_pts, r_sq_override=k
    )[1]


@lru_cache(maxsize=8192)
def _count_from_r_sq(r_sq):
    """Return exact N(r) from floor(r^2), using only Python's integer square root."""
    if r_sq < 0:
        return 0
    if r_sq == 0:
        return 1
    r_int = math.isqrt(r_sq)
    diag = math.isqrt(r_sq >> 1)
    if r_int > diag:
        isqrt = math.isqrt
        octant_tail = sum(
            map(isqrt, (r_sq - x * x for x in range(diag + 1, r_int + 1)))
        )
    else:
        octant_tail = 0
    octant_pts = ((diag * (diag - 1)) >> 1) + octant_tail
    return 1 + 4 * r_int + 4 * diag + 8 * octant_pts


def eval_n_and_error(r, *, n_override=None, r_sq_override=None):
    """Evaluate N(r) and E(r) through the shared Decimal-based pipeline.

    Overrides support exact one-sided values at symbolic sqrt(k) jump points.
    """
    r_dec = to_decimal_r(r)
    if r_dec < 0:
        return 0, 0.0
    r_sq = int((r_dec * r_dec).to_integral_value(rounding=ROUND_FLOOR))
    if r_sq_override is not None:
        r_sq = int(r_sq_override)
    n_pts = _count_from_r_sq(r_sq) if n_override is None else int(n_override)
    area_sq = Decimal(r_sq) if r_sq_override is not None else r_dec * r_dec
    err = float(Decimal(n_pts) - PI_DEC * area_sq)
    return n_pts, err


def count_lattice_points(r):
    """Return exact N(r) using the shared Decimal-based evaluation pipeline."""
    return eval_n_and_error(r)[0]


def verify_oeis_a000328():
    """Run non-fatal checks of known counts and half-integer error values."""
    passed = True

    def report(message):
        nonlocal passed
        passed = False
        print(f"[SELF-TEST] {message}")

    known_values = {
        0: 1, 1: 5, 2: 13, 3: 29, 4: 49, 5: 81,
        10: 317, 100: 31417, 1000: 3141549,
    }
    for radius, expected in known_values.items():
        try:
            actual = count_lattice_points(radius)
            if actual != expected:
                report(f"OEIS A000328 mismatch at r={radius}: {actual} != {expected}")
        except Exception as exc:
            report(f"OEIS check failed at r={radius}: {exc}")

    try:
        n_small, e_small = eval_n_and_error(1000.5)
        if n_small != 3144725:
            report(f"r=1000.5 count mismatch: {n_small} != 3144725")
        if abs(e_small - (3144725 - float(PI_DEC * Decimal("1001000.25")))) > 1e-9:
            report(f"r=1000.5 error mismatch: E={e_small:+.12f}")
        print(f"[SELF-TEST] r=1000.5: N={n_small}, E={e_small:+.6f}")
    except Exception as exc:
        report(f"half-integer check failed at r=1000.5: {exc}")

    try:
        n_large, e_large = eval_n_and_error(100000.5)
        if n_large != 31416240789:
            report(f"r=100000.5 count mismatch: {n_large} != 31416240789")
        if abs(e_large - (31416240789 - float(PI_DEC * Decimal("10000100000.25")))) > 1e-9:
            report(f"r=100000.5 error mismatch: E={e_large:+.12f}")
        print(f"[SELF-TEST] r=100000.5: N={n_large}, E={e_large:+.6f}")
    except Exception as exc:
        report(f"half-integer check failed at r=100000.5: {exc}")
    if passed:
        print("[SELF-TEST] Exact lattice-count checks passed.")
    return passed


@lru_cache(maxsize=16384)
def r2_exact(k):
    """Cached exact number of integer solutions (x, y) to x^2 + y^2 = k."""
    if k <= 0:
        return 1 if k == 0 else 0
    if HAS_SYMPY:
        try:
            factors = sympy_factorint(int(k))
            mult = 1
            for prime, exponent in factors.items():
                prime, exponent = int(prime), int(exponent)
                if prime % 4 == 3 and exponent % 2:
                    return 0
                if prime % 4 == 1:
                    mult *= exponent + 1
            return 4 * mult
        except (ArithmeticError, TypeError, ValueError):
            pass
    n = k
    while (n & 1) == 0:
        n >>= 1
    mult = 1
    d = 3
    while d * d <= n:
        if n % d == 0:
            exp = 0
            while n % d == 0:
                exp += 1
                n //= d
            if (d & 3) == 1:
                mult *= exp + 1
            elif (exp & 1) == 1:
                return 0
        d += 2
    if n > 1:
        if (n & 3) == 1:
            mult *= 2
        else:
            return 0
    return 4 * mult


def find_two_square_representations(k):
    if k < 0:
        return []
    if HAS_SYMPY:
        try:
            solutions = diop_general_sum_of_squares(2, int(k))
            pairs = {
                tuple(sorted((abs(int(x)), abs(int(y)))))
                for x, y in solutions
            }
            return sorted(pairs)
        except (ArithmeticError, TypeError, ValueError, NotImplementedError):
            pass
    pairs = []
    limit = math.isqrt(k >> 1)
    isqrt = math.isqrt
    for x in range(limit + 1):
        rem = k - x * x
        y = isqrt(rem)
        if y * y == rem and x <= y:
            pairs.append((x, y))
    return pairs


def bessel_j1(z):
    if HAS_MPMATH:
        return float(mp.besselj(1, mp.mpf(z)))
    if z == 0.0:
        return 0.0
    sign = -1.0 if z < 0.0 else 1.0
    x = abs(z)
    if x <= 18.0:
        half_x = 0.5 * x
        term = half_x
        total = term
        neg_half_x_sq = -half_x * half_x
        for m in range(1, 45):
            term *= neg_half_x_sq / (m * (m + 1))
            total += term
            if abs(term) <= 1e-15 * abs(total):
                break
        return sign * total
    amp = math.sqrt(2.0 / (math.pi * x))
    phase = x - 0.75 * math.pi
    inv_x2 = 1.0 / (x * x)
    p_val = 1.0 - 0.1171875 * inv_x2
    q_val = 0.375 / x + 0.1025390625 / (x * x * x)
    return sign * amp * (p_val * math.cos(phase) - q_val * math.sin(phase))


def epstein_zeta_critical_analysis(t_val=14.134725141734693):
    """Evaluate the critical-line value and check the pole residue at s=1."""
    if not HAS_MPMATH:
        return "mpmath unavailable; pip install mpmath unlocks live ζ_Z²(s) evaluations."

    chi4 = [0, 1, 0, -1]
    s = mp.mpf("0.5") + mp.j * mp.mpf(str(t_val))
    zeta_l_value = 4 * mp.zeta(s) * mp.dirichlet(s, chi4)
    theoretical_residue = 4 * mp.dirichlet(1, chi4)  # equals π
    eps = mp.mpf("1e-20")
    residue_estimate = eps * 4 * mp.zeta(1 + eps) * mp.dirichlet(1 + eps, chi4)
    residue_difference = abs(residue_estimate - theoretical_residue)
    return (
        f"|ζ_Z²(½+iγ₁)|: {mp.nstr(abs(zeta_l_value), 9)}\n"
        f"Res(s=1): {mp.nstr(theoretical_residue, 9)} (π); "
        f"limit check Δ={mp.nstr(residue_difference, 3)}"
    )


@lru_cache(maxsize=8)
def epstein_zeta_critical_value(s_imag=14.134725141734693):
    return epstein_zeta_critical_analysis(s_imag)


def hardy_bessel_approx(r, num_terms=40):
    if r <= 0:
        return 0.0
    two_pi_r = 2.0 * math.pi * r
    acc = 0.0
    for n in range(1, num_terms + 1):
        rn = r2_exact(n)
        if rn:
            sn = math.sqrt(n)
            acc += (rn / sn) * bessel_j1(two_pi_r * sn)
    return (r / math.pi) * acc


def hardy_landau_denom(r):
    if r <= math.e:
        return math.sqrt(max(r, 1e-9))
    return math.sqrt(r) * (math.log(r) ** 0.25)


def scale_value(e_val, r_val, mode):
    if mode == "raw":
        return e_val
    if mode == "sqrt":
        return e_val / math.sqrt(max(r_val, 1e-9))
    return e_val / hardy_landau_denom(r_val)
def analyze_phase_resonance(r_val, num_modes=36):
    two_pi_r = 2.0 * math.pi * float(r_val)
    w_cos, w_sin, w_tot = 0.0, 0.0, 0.0
    raw_phasors = []
    for n in range(1, num_modes + 1):
        rn = r2_exact(n)
        if not rn:
            continue
        sn = math.sqrt(n)
        weight = rn / (n**0.75)
        angle = (two_pi_r * sn - 0.75 * math.pi) % (2.0 * math.pi)
        w_cos += weight * math.cos(angle)
        w_sin += weight * math.sin(angle)
        w_tot += weight
        raw_phasors.append((n, rn, angle, weight))
    max_w = max((p[3] for p in raw_phasors), default=1.0)
    phasors = [(n, rn, ang, w / max_w) for n, rn, ang, w in raw_phasors]
    coherence = math.hypot(w_cos, w_sin) / max(w_tot, 1e-12)
    return coherence, phasors


def build_window_jumps(r0, r1, max_k_span=25_000):
    k_start = max(1, _floor_r_sq(r0))
    k_end = min(max(k_start, _floor_r_sq(r1) + 1), k_start + max_k_span)
    size = k_end - k_start + 1
    local_r2 = [0] * size
    isqrt = math.isqrt
    max_x = isqrt(k_end)
    for x in range(1, max_x + 1):
        x_sq = x * x
        if k_start <= x_sq <= k_end:
            local_r2[x_sq - k_start] += 4
        rem_min = max(0, k_start - x_sq)
        y_min = max(x + 1, isqrt(rem_min))
        y_max = isqrt(k_end - x_sq)
        for y in range(y_min, y_max + 1):
            local_r2[x_sq + y * y - k_start] += 8
    base_r = math.sqrt(k_start - 1) if k_start > 1 else 0.0
    n_base = count_lattice_points(base_r)
    return k_start, local_r2, n_base


def scan_zero_jump_deserts(r0, r1, max_k_span=25_000):
    """Fast bytearray presence sieve for r_2(k) == 0 deserts."""
    k_start = max(1, _floor_r_sq(r0))
    k_end = min(max(k_start, _floor_r_sq(r1) + 1), k_start + max_k_span)
    size = k_end - k_start + 1
    has_rep = bytearray(size)
    isqrt = math.isqrt
    max_x = isqrt(k_end)
    for x in range(1, max_x + 1):
        x_sq = x * x
        if k_start <= x_sq <= k_end:
            has_rep[x_sq - k_start] = 1
        rem_min = max(0, k_start - x_sq)
        y_min = max(x + 1, isqrt(rem_min))
        y_max = isqrt(k_end - x_sq)
        for y in range(y_min, y_max + 1):
            has_rep[x_sq + y * y - k_start] = 1

    longest_zero_run = max(has_rep.split(b"\x01"), key=len, default=b"")
    best_len = len(longest_zero_run)
    if best_len > 0:
        offset = has_rep.find(longest_zero_run)
        best_start = k_start + offset
        best_end = best_start + best_len - 1
    else:
        best_start = best_end = k_start

    mid_k = 0.5 * (best_start + best_end)
    return {
        "length": best_len,
        "k_start": best_start,
        "k_end": best_end,
        "mid_r": math.sqrt(max(1.0, mid_k)),
        "drift_e": -math.pi * best_len,
        "exact_span": (int(r1 * r1) - int(r0 * r0)) <= max_k_span,
    }


def analyze_window_conjectures(r0, r1, samples=24):
    span = max(1e-9, r1 - r0)
    norm_vals = []
    peak_bins = [None] * 8
    sum_sq_e = 0.0
    max_norm = 0.0
    max_hl = 0.0
    xs, ys = [], []
    for i in range(samples):
        r = r0 + span * ((i + 0.5) / samples)
        _, e = eval_n_and_error(r)
        abs_e = abs(e)
        bin_idx = min(7, int(((r - r0) / span) * 8))
        if peak_bins[bin_idx] is None or abs_e > peak_bins[bin_idx][1]:
            peak_bins[bin_idx] = (r, abs_e)
        sum_sq_e += e * e
        z = e / math.sqrt(max(r, 1e-9))
        norm_vals.append(z)
        if abs(z) > max_norm:
            max_norm = abs(z)
        hl_v = abs_e / hardy_landau_denom(r)
        if hl_v > max_hl:
            max_hl = hl_v
        if abs_e > 1e-6 and r > 1.5:
            xs.append(math.log(r))
            ys.append(math.log(abs_e))

    n = max(1, len(norm_vals))
    mean_z = sum(norm_vals) / n
    var_z = sum((z - mean_z) ** 2 for z in norm_vals) / n
    std_z = math.sqrt(max(var_z, 1e-12))
    skew_z = sum(((z - mean_z) / std_z) ** 3 for z in norm_vals) / n
    kurt_z = (sum(((z - mean_z) / std_z) ** 4 for z in norm_vals) / n) - 3.0

    mean_e2 = sum_sq_e / n
    r_mid = 0.5 * (r0 + r1)
    epstein_rem = mean_e2 - MEAN_SQUARE_CONST * r_mid
    epstein_norm = epstein_rem / math.sqrt(max(r_mid, 1.0))

    alpha = 0.5
    if len(xs) > 6:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 1e-9:
            alpha = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

    peak_points = [
        (math.log(peak[0]), math.log(peak[1]))
        for peak in peak_bins
        if peak is not None and peak[0] > 0 and peak[1] > 0
    ]
    theta_peak = 0.5
    if len(peak_points) >= 2:
        peak_x = [point[0] for point in peak_points]
        peak_y = [point[1] for point in peak_points]
        mx, my = sum(peak_x) / len(peak_x), sum(peak_y) / len(peak_y)
        den = sum((x - mx) ** 2 for x in peak_x)
        if den > 1e-9:
            theta_peak = sum(
                (x - mx) * (y - my) for x, y in zip(peak_x, peak_y)
            ) / den

    return {
        "rms_e": math.sqrt(mean_e2),
        "max_norm": max_norm,
        "max_hl": max_hl,
        "alpha": alpha,
        "theta_peak": theta_peak,
        "norm_vals": norm_vals,
        "mean_z": mean_z,
        "std_z": std_z,
        "skew_z": skew_z,
        "kurt_z": kurt_z,
        "epstein_rem": epstein_rem,
        "epstein_norm": epstein_norm,
    }


def scan_exact_records(r0, r1, top_n=25, max_k_span=25_000):
    k_start, local_r2, n_pts = build_window_jumps(
        r0, r1, max_k_span=max_k_span
    )
    candidates = []
    peak_norm = None
    for offset, mult in enumerate(local_r2):
        if mult > 0:
            k = k_start + offset
            rk = math.sqrt(k)
            if r0 <= rk <= r1:
                e_pre = exact_error_at_sqrt_k(n_pts, k)
                norm_pre = abs(e_pre) / math.sqrt(rk)
                candidates.append({
                    "side": "pre (-)",
                    "r": rk,
                    "k": k,
                    "jump_r2": mult,
                    "N": n_pts,
                    "E": e_pre,
                    "norm_sqrt": norm_pre,
                    "norm_hl": abs(e_pre) / hardy_landau_denom(rk),
                })
                if peak_norm is None or norm_pre > peak_norm[2]:
                    peak_norm = (rk, e_pre, norm_pre, k, mult)
            n_pts += mult
            if r0 <= rk <= r1:
                e_post = exact_error_at_sqrt_k(n_pts, k)
                norm_post = abs(e_post) / math.sqrt(rk)
                candidates.append({
                    "side": "post (+)",
                    "r": rk,
                    "k": k,
                    "jump_r2": mult,
                    "N": n_pts,
                    "E": e_post,
                    "norm_sqrt": norm_post,
                    "norm_hl": abs(e_post) / hardy_landau_denom(rk),
                })
                if peak_norm is None or norm_post > peak_norm[2]:
                    peak_norm = (rk, e_post, norm_post, k, mult)
    candidates.sort(key=lambda item: item["norm_sqrt"], reverse=True)
    top_records = candidates[:top_n]
    for rec in top_records:
        pairs = find_two_square_representations(rec["k"])
        rec["xy_pairs"] = "; ".join(f"({x},{y})" for x, y in pairs)
    return peak_norm, top_records


def export_records_csv(records, filepath="gauss_circle_records.csv"):
    out_path = Path(filepath).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "side",
        "r",
        "k",
        "jump_r2",
        "N",
        "E",
        "norm_sqrt",
        "norm_hl",
        "xy_pairs",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, rec in enumerate(records, start=1):
            writer.writerow({"rank": idx, **rec})
    return str(out_path)


def build_overview_cache(max_r=DEFAULT_MAX_R, num_bins=128):
    """Build a lightweight overview cache using native float/integer sampling."""
    num_bins = 128
    max_r_float = max(2.0, float(max_r))
    r0 = 1.0
    span = max(1e-9, max_r_float - r0)
    saw_coords = []
    max_abs_e = math.sqrt(max_r_float)
    record_r = min(100.0, max_r_float)
    best_norm = 0.0

    for i in range(num_bins):
        radius = r0 + ((i + 0.38196601125) / num_bins) * span
        n_val = _count_from_r_sq(int(radius * radius))
        n_val, e = eval_n_and_error(radius)
        saw_coords.extend((radius, e))
        abs_e = abs(e)
        if abs_e > max_abs_e:
            max_abs_e = abs_e
        norm = abs_e / math.sqrt(max(radius, 1e-9))
        if norm > best_norm:
            best_norm = norm
            record_r = radius

    conj_stats = analyze_window_conjectures(1.0, max_r_float, samples=24)
    return {
        "saw": saw_coords,
        "max_e": max_abs_e,
        "conj": conj_stats,
        "record_r": record_r,
    }
def draw_interactive_plot(max_r=DEFAULT_MAX_R):
    root = tk.Tk()
    root.title(f"Gauss Circle Conjecture Explorer (1 to {max_r:,})")

    w = int(root.winfo_screenwidth() * 0.96)
    h = int(root.winfo_screenheight() * 0.88)
    root.geometry(f"{w}x{h}+{(root.winfo_screenwidth() - w) // 2}+12")
    root.configure(bg="#f8fafc")

    style = ttk.Style()
    if "clam" in style.theme_names():
        style.theme_use("clam")

    pad_l, pad_r, pad_t, pad_b = 64, 20, 24, 42
    cache = build_overview_cache(max_r, num_bins=64)

    state = {
        "w": w,
        "h": h,
        "r_min": 1.0,
        "r_max": float(max_r),
        "y_center": 0.0,
        "y_scale": 100.0,
        "auto_y": True,
        "show_saw": True,
        "show_env": True,
        "show_sqrt": True,
        "show_bessel": False,
        "scale_mode": "raw",
        "point_zoom": True,
        "cursor_locked": False,
        "drag_start_px": None,
        "drag_start_view": None,
        "drag_moved": False,
        "target_r": cache["record_r"],
        "desert_info": None,
        "window_cache": {},
        "render_scheduled": False,
        "active_data": None,
        "request_id": 0,
        "fetch_timer": None,
        "hover_timer": None,
        "last_motion_time": 0.0,
        "hover_exact_r": None,
    }

    topbar = tk.Frame(
        root,
        bg="#ffffff",
        height=44,
        highlightbackground="#e2e8f0",
        highlightthickness=1,
    )
    topbar.pack(fill="x", side="top")

    def make_chip_btn(parent, text, active=False, accent="#2563eb"):
        return tk.Button(
            parent,
            text=text,
            font=("Segoe UI", 9, "bold" if active else "normal"),
            bg=accent if active else "#f1f5f9",
            fg="#ffffff" if active else "#334155",
            activebackground=accent,
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=8,
            pady=4,
            cursor="hand2",
        )

    btn_saw = make_chip_btn(topbar, "E(r)", active=True, accent="#2563eb")
    btn_saw.pack(side="left", padx=(10, 3), pady=7)

    btn_env = make_chip_btn(topbar, "Envelope", active=True, accent="#ea580c")
    btn_env.pack(side="left", padx=3, pady=7)

    btn_sqrt = make_chip_btn(topbar, "Ref √r", active=True, accent="#dc2626")
    btn_sqrt.pack(side="left", padx=3, pady=7)

    btn_bessel = make_chip_btn(
        topbar, "Bessel J₁", active=False, accent="#16a34a"
    )
    btn_bessel.pack(side="left", padx=3, pady=7)

    tk.Frame(topbar, bg="#e2e8f0", width=1, height=22).pack(
        side="left", padx=6, pady=10
    )

    btn_scale = make_chip_btn(topbar, "Y: Raw", active=False, accent="#4f46e5")
    btn_scale.pack(side="left", padx=3, pady=7)

    btn_zoom_mode = make_chip_btn(
        topbar, "Zoom: Cursor", active=True, accent="#0284c7"
    )
    btn_zoom_mode.pack(side="left", padx=3, pady=7)

    btn_peak = make_chip_btn(
        topbar, "Peak Spike", active=False, accent="#db2777"
    )
    btn_peak.pack(side="left", padx=3, pady=7)

    btn_desert = make_chip_btn(
        topbar, "Max Desert", active=False, accent="#d97706"
    )
    btn_desert.pack(side="left", padx=3, pady=7)

    btn_preset_325 = make_chip_btn(
        topbar, "√325", active=False, accent="#7c3aed"
    )
    btn_preset_325.pack(side="left", padx=3, pady=7)

    goto_box = tk.Frame(
        topbar, bg="#f8fafc", highlightbackground="#cbd5e1", highlightthickness=1
    )
    goto_box.pack(side="left", padx=(6, 3), pady=7)
    tk.Label(
        goto_box,
        text="r =",
        bg="#f8fafc",
        fg="#475569",
        font=("Consolas", 9, "bold"),
    ).pack(side="left", padx=(6, 2))
    entry_r = tk.Entry(
        goto_box,
        width=8,
        font=("Consolas", 9),
        relief="flat",
        bg="#f8fafc",
        fg="#0f172a",
        justify="right",
    )
    entry_r.pack(side="left", pady=2)
    entry_r.insert(0, f"{cache['record_r']:.2f}")
    btn_goto = tk.Button(
        goto_box,
        text="Go",
        font=("Segoe UI", 8, "bold"),
        bg="#e2e8f0",
        fg="#0f172a",
        relief="flat",
        padx=6,
        pady=1,
        cursor="hand2",
    )
    btn_goto.pack(side="left", padx=3, pady=2)

    btn_export = make_chip_btn(topbar, "CSV", active=False, accent="#0f766e")
    btn_export.pack(side="left", padx=3, pady=7)

    def show_math_controls_guide():
        guide = tk.Toplevel(root)
        guide.title("Math & Controls Guide")
        guide.configure(bg="#f8fafc")
        guide.resizable(False, False)
        guide.transient(root)

        content = tk.Frame(guide, bg="#f8fafc", padx=22, pady=18)
        content.pack(fill="both", expand=True)
        tk.Label(
            content,
            text="Math & Controls Guide",
            font=("Segoe UI", 16, "bold"),
            bg="#f8fafc",
            fg="#0f172a",
        ).pack(anchor="w", pady=(0, 12))

        guide_items = (
            ("Controls", "Hover to inspect r · Right-click to lock/unlock crosshair · Left-drag to pan · Scroll to zoom · R to reset · CSV exports top spikes."),
            ("Conjecture Lab Panels", "Hardy–Voronoi Bessel J₁ Phase Coherence: measures alignment of the oscillatory Bessel phases in the Hardy–Voronoi expansion."),
            (None, "Bleher–Dyson E(r)/√r non-Gaussian density: examines the normalized error distribution and its deviation from Gaussian behavior."),
            (None, "Zero-Jump Deserts: when r₂(k)=0, the curve has a pure −π·Δₖ parabolic drop."),
            (None, "Epstein Zeta second-moment remainder & Peak Slope θ: studies the remainder's second moment and its peak-growth exponent (Conjecture: 0.5000)."),
        )
        for heading, description in guide_items:
            if heading:
                tk.Label(
                    content,
                    text=heading,
                    font=("Segoe UI", 10, "bold"),
                    bg="#f8fafc",
                    fg="#334155",
                ).pack(anchor="w", pady=(5, 2))
            tk.Label(
                content,
                text=description,
                font=("Segoe UI", 9),
                bg="#f8fafc",
                fg="#475569",
                justify="left",
                wraplength=500,
            ).pack(anchor="w", fill="x", pady=(0, 3))

        tk.Button(
            content,
            text="Close",
            command=guide.destroy,
            font=("Segoe UI", 9, "bold"),
            bg="#2563eb",
            fg="#ffffff",
            activebackground="#1d4ed8",
            activeforeground="#ffffff",
            relief="flat",
            padx=14,
            pady=5,
            cursor="hand2",
        ).pack(anchor="e", pady=(12, 0))
        guide.update_idletasks()
        x = root.winfo_rootx() + (root.winfo_width() - guide.winfo_width()) // 2
        y = root.winfo_rooty() + (root.winfo_height() - guide.winfo_height()) // 2
        guide.geometry(f"+{max(0, x)}+{max(0, y)}")
        guide.grab_set()
        guide.focus_set()

    right_ctrl = tk.Frame(topbar, bg="#ffffff")
    right_ctrl.pack(side="right", padx=10, pady=7)

    zoom_label = tk.Label(
        right_ctrl,
        text=f"1.0 – {float(max_r):.0f}",
        bg="#f1f5f9",
        fg="#0f172a",
        font=("Consolas", 9, "bold"),
        padx=8,
        pady=3,
    )
    zoom_label.pack(side="left", padx=(0, 6))

    def make_nav_btn(lbl):
        return tk.Button(
            right_ctrl,
            text=lbl,
            font=("Segoe UI", 9, "bold"),
            bg="#f1f5f9",
            fg="#1e293b",
            relief="flat",
            bd=0,
            padx=7 if len(lbl) > 1 else 6,
            pady=3,
            cursor="hand2",
        )

    btn_pan_l = make_nav_btn("◀")
    btn_pan_l.pack(side="left", padx=2)
    btn_pan_r = make_nav_btn("▶")
    btn_pan_r.pack(side="left", padx=2)
    btn_zoom_in = make_nav_btn("+")
    btn_zoom_in.pack(side="left", padx=2)
    btn_zoom_out = make_nav_btn("−")
    btn_zoom_out.pack(side="left", padx=2)
    btn_reset = make_nav_btn("Reset")
    btn_reset.pack(side="left", padx=2)
    btn_help = make_nav_btn("?")
    btn_help.configure(command=show_math_controls_guide, width=2)
    btn_help.pack(side="left", padx=(4, 0))

    status_var = tk.StringVar(
        value="Move cursor to inspect r · Click to lock r · Drag to pan · Scroll to zoom · R to reset"
    )
    status_bar = tk.Frame(root, bg="#f8fafc", height=24)
    status_bar.pack(fill="x", side="bottom")
    tk.Label(
        status_bar,
        textvariable=status_var,
        bg="#f8fafc",
        fg="#64748b",
        font=("Segoe UI", 8),
    ).pack(side="left", padx=12)

    workspace = tk.Frame(root, bg="#f8fafc")
    workspace.pack(fill="both", expand=True)

    side_panel = tk.Frame(
        workspace,
        width=310,
        bg="#ffffff",
        highlightbackground="#e2e8f0",
        highlightthickness=1,
    )
    side_panel.pack(side="right", fill="y")
    side_panel.pack_propagate(False)

    canvas = tk.Canvas(workspace, bg="#ffffff", highlightthickness=0)
    canvas.pack(side="left", fill="both", expand=True)

    tk.Label(
        side_panel,
        text="CONJECTURE LAB",
        font=("Segoe UI", 9, "bold"),
        bg="#f1f5f9",
        fg="#0f172a",
        anchor="w",
        padx=12,
        pady=6,
    ).pack(fill="x")

    engine_badge = (
        f"JIT: {'Numba' if HAS_NUMBA else 'Stdlib'} | "
        f"Analytic: {'mpmath' if HAS_MPMATH else 'Stdlib'} | "
        f"CAS: {'SymPy' if HAS_SYMPY else 'Stdlib'}"
    )
    tk.Label(
        side_panel,
        text=engine_badge,
        font=("Consolas", 7, "bold"),
        bg="#ecfeff",
        fg="#0f766e",
        anchor="w",
        padx=12,
        pady=4,
    ).pack(fill="x")

    tk.Label(
        side_panel,
        text="1. Hardy–Voronoi Phase Resonance",
        font=("Segoe UI", 8, "bold"),
        bg="#ffffff",
        fg="#1e293b",
        anchor="w",
        padx=12,
    ).pack(fill="x", pady=(8, 2))
    phase_canvas = tk.Canvas(
        side_panel, width=286, height=126, bg="#f8fafc", highlightthickness=0
    )
    phase_canvas.pack(padx=12, pady=2)
    phase_canvas.create_oval(18, 17, 110, 109, outline="#cbd5e1", width=1.2)
    phase_canvas.create_line(18, 63, 110, 63, fill="#e2e8f0")
    phase_canvas.create_line(64, 17, 64, 109, fill="#e2e8f0")
    phase_vector_ids = [
        phase_canvas.create_line(64, 63, 64, 63, fill="#93c5fd", width=1.1)
        for _ in range(18)
    ]
    phase_result_id = phase_canvas.create_line(
        64, 63, 64, 63, fill="#db2777", width=2.4, arrow=tk.LAST
    )
    phase_text_ids = [
        phase_canvas.create_text(126, y, anchor="w", text="", font=font, fill=color)
        for y, font, color in (
            (24, ("Consolas", 8, "bold"), "#0f172a"),
            (46, ("Consolas", 8, "bold"), "#2563eb"),
            (68, ("Consolas", 8), "#475569"),
        )
    ]
    lbl_phase = tk.Label(
        side_panel,
        text="Coherence: --",
        font=("Consolas", 8),
        bg="#ffffff",
        fg="#475569",
        justify="left",
        anchor="w",
        padx=12,
    )
    lbl_phase.pack(fill="x")

    tk.Frame(side_panel, bg="#e2e8f0", height=1).pack(
        fill="x", padx=12, pady=6
    )

    tk.Label(
        side_panel,
        text="2. Bleher–Dyson Density E(r)/√r",
        font=("Segoe UI", 8, "bold"),
        bg="#ffffff",
        fg="#1e293b",
        anchor="w",
        padx=12,
    ).pack(fill="x", pady=(2, 2))
    hist_canvas = tk.Canvas(
        side_panel, width=286, height=110, bg="#f8fafc", highlightthickness=0
    )
    hist_canvas.pack(padx=12, pady=2)
    lbl_bd = tk.Label(
        side_panel,
        text="Kurtosis: --",
        font=("Consolas", 8),
        bg="#ffffff",
        fg="#475569",
        justify="left",
        anchor="w",
        padx=12,
    )
    lbl_bd.pack(fill="x")

    tk.Frame(side_panel, bg="#e2e8f0", height=1).pack(
        fill="x", padx=12, pady=6
    )

    tk.Label(
        side_panel,
        text="3. Zero-Jump Desert (r₂(k) = 0)",
        font=("Segoe UI", 8, "bold"),
        bg="#ffffff",
        fg="#1e293b",
        anchor="w",
        padx=12,
    ).pack(fill="x", pady=(2, 2))
    lbl_desert = tk.Label(
        side_panel,
        text="Scanning...",
        font=("Consolas", 8),
        bg="#f8fafc",
        fg="#334155",
        justify="left",
        anchor="w",
        padx=8,
        pady=6,
    )
    lbl_desert.pack(fill="x", padx=12, pady=2)

    tk.Frame(side_panel, bg="#e2e8f0", height=1).pack(
        fill="x", padx=12, pady=6
    )

    tk.Label(
        side_panel,
        text="4. Epstein Zeta 2nd-Moment Remainder",
        font=("Segoe UI", 8, "bold"),
        bg="#ffffff",
        fg="#1e293b",
        anchor="w",
        padx=12,
    ).pack(fill="x", pady=(2, 2))
    lbl_epstein = tk.Label(
        side_panel,
        text="Computing...",
        font=("Consolas", 8),
        bg="#f8fafc",
        fg="#334155",
        justify="left",
        anchor="w",
        padx=8,
        pady=6,
    )
    lbl_epstein.pack(fill="x", padx=12, pady=2)
    epstein_engine = "mpmath 50-dps" if HAS_MPMATH else "stdlib float"
    lbl_epstein_zeta = tk.Label(
        side_panel,
        text=f"Engine: {epstein_engine}\n{epstein_zeta_critical_value()}",
        font=("Consolas", 7),
        bg="#ffffff",
        fg="#475569",
        justify="left",
        anchor="w",
        padx=12,
        wraplength=286,
    )
    lbl_epstein_zeta.pack(fill="x", pady=(0, 4))
    def geom():
        cur_w = max(240, int(canvas.winfo_width() or (state["w"] - 310)))
        cur_h = max(200, int(canvas.winfo_height() or (state["h"] - 68)))
        p_w = max(100, cur_w - pad_l - pad_r)
        p_h = max(60, cur_h - pad_t - pad_b)
        return cur_w, cur_h, p_w, p_h

    def to_px(r, y_val, r0=None, r1=None, yc=None, ys=None):
        _, _, p_w, p_h = geom()
        r0 = state["r_min"] if r0 is None else r0
        r1 = state["r_max"] if r1 is None else r1
        yc = state["y_center"] if yc is None else yc
        ys = max(1e-3, state["y_scale"] if ys is None else ys)
        span_r = max(1e-9, r1 - r0)
        x = pad_l + ((r - r0) / span_r) * p_w
        y0 = pad_t + (0.5 + yc / (2.0 * ys)) * p_h
        y = y0 - (y_val / (2.0 * ys)) * p_h
        x = max(-5000.0, min(5000.0, x))
        y = max(-5000.0, min(5000.0, y))
        return x, y

    def from_px_x(x):
        _, _, p_w, _ = geom()
        return state["r_min"] + ((x - pad_l) / p_w) * (
            state["r_max"] - state["r_min"]
        )

    def get_window_data(r0, r1, mode):
        key = (round(r0, 4), round(r1, 4), mode)
        cached = state["window_cache"].get(key)
        if cached is not None:
            return cached

        span = max(1e-9, r1 - r0)

        def sampled_curve(num_bins):
            if HAS_NUMBA:
                radii = np.linspace(r0, r1, num_bins)
                counts = np.fromiter(
                    (_count_from_r_sq(int(float(radius) * float(radius))) for radius in radii),
                    dtype=np.int64,
                    count=num_bins,
                )
                errors = counts - np.pi * radii * radii
                if mode == "sqrt":
                    errors = errors / np.sqrt(np.maximum(radii, 1e-9))
                elif mode == "hl":
                    denom = np.sqrt(np.maximum(radii, 1e-9)) * np.power(
                        np.maximum(np.log(np.maximum(radii, math.e)), 1e-9), 0.25
                    )
                    errors = errors / denom
                return [value for pair in zip(radii.tolist(), errors.tolist()) for value in pair]
            coords = []
            for i in range(num_bins):
                radius = r0 + (i / max(1, num_bins - 1)) * span
                _, error = eval_n_and_error(radius)
                coords.extend((radius, scale_value(error, radius, mode)))
            return coords

        is_full_view = abs(r0 - 1.0) < 1e-6 and abs(r1 - max_r) < 1e-6
        k_span = max(0.0, r1 * r1 - r0 * r0)
        exact_mode = (not is_full_view) and (k_span <= 25_000)

        if is_full_view:
            raw_saw = cache["saw"]
            saw_coords = []
            for idx in range(0, len(raw_saw), 2):
                rp, ep = raw_saw[idx], raw_saw[idx + 1]
                saw_coords.extend((rp, scale_value(ep, rp, mode)))
            conj = cache["conj"]
        elif exact_mode:
            saw_coords = []
            k_start, local_r2, n_pts = build_window_jumps(
                r0, r1, max_k_span=25_000
            )
            _, e_start = eval_n_and_error(r0, n_override=n_pts)
            saw_coords.extend((r0, scale_value(e_start, r0, mode)))

            for offset, mult in enumerate(local_r2):
                if mult > 0:
                    k = k_start + offset
                    rk = math.sqrt(k)
                    if r0 <= rk <= r1:
                        area = math.pi * k
                        e_before = eval_n_and_error(
                            rk, n_override=n_pts, r_sq_override=k
                        )[1]
                        n_pts += mult
                        e_after = eval_n_and_error(
                            rk, n_override=n_pts, r_sq_override=k
                        )[1]
                        saw_coords.extend((
                            rk,
                            scale_value(e_before, rk, mode),
                            rk,
                            scale_value(e_after, rk, mode),
                        ))
                    else:
                        n_pts += mult

            _, e_end = eval_n_and_error(r1)
            saw_coords.extend((r1, scale_value(e_end, r1, mode)))
            if len(saw_coords) // 2 < 6:
                saw_coords = []
                for i in range(50):
                    r_sample = r0 + (i / 49.0) * span
                    _, e_sample = eval_n_and_error(r_sample)
                    saw_coords.extend((r_sample, scale_value(e_sample, r_sample, mode)))
            conj = analyze_window_conjectures(r0, r1, samples=24)
        else:
            num_bins = 180 if span > 100_000 else 140
            saw_coords = sampled_curve(num_bins)
            conj = analyze_window_conjectures(r0, r1, samples=20)

        if len(saw_coords) < 8:
            saw_coords = sampled_curve(60)

        upper_env, lower_env = [], []
        win_half = max(span / 24.0, (span / 48.0) * 1.5)
        saw_points = list(zip(saw_coords[::2], saw_coords[1::2]))
        for i in range(48):
            r_mid = r0 + (i / 47.0) * span
            left = max(r0, r_mid - win_half)
            right = min(r1, r_mid + win_half)
            bucket_y = [y for r, y in saw_points if left <= r <= right]
            if bucket_y:
                upper_env.append((r_mid, max(bucket_y)))
                lower_env.append((r_mid, min(bucket_y)))

        desert = scan_zero_jump_deserts(r0, r1, max_k_span=25_000)

        ys_all = [saw_coords[idx] for idx in range(1, len(saw_coords), 2)]
        if upper_env:
            ys_all.extend(y for _, y in upper_env)
            ys_all.extend(y for _, y in lower_env)
        if not ys_all:
            ys_all = [-1.0, 1.0]

        y_lo, y_hi = min(ys_all), max(ys_all)
        if mode == "raw":
            y_lo = min(y_lo, -math.sqrt(max(r1, 1.0)))
            y_hi = max(y_hi, math.sqrt(max(r1, 1.0)))
        else:
            y_lo = min(y_lo, -1.2)
            y_hi = max(y_hi, 1.2)

        result = {
            "saw": saw_coords,
            "up": upper_env,
            "lo": lower_env,
            "conj": conj,
            "desert": desert,
            "y_bounds": (y_lo, y_hi),
            "exact": exact_mode,
        }
        if len(state["window_cache"]) > 120:
            state["window_cache"].clear()
        state["window_cache"][key] = result
        return result

    def update_phase_dial(tr):
        cx, cy, rad = 64, 63, 46
        coherence, phasors = analyze_phase_resonance(tr, num_modes=36)

        vx_sum, vy_sum = 0.0, 0.0
        for idx, item_id in enumerate(phase_vector_ids):
            if idx < len(phasors[:18]):
                n, rn, ang, rel_w = phasors[idx]
            else:
                ang, rel_w = 0.0, 0.0
            px = cx + rad * rel_w * math.cos(ang)
            py = cy - rad * rel_w * math.sin(ang)
            phase_canvas.coords(item_id, cx, cy, px, py)
            vx_sum += rel_w * math.cos(ang)
            vy_sum += rel_w * math.sin(ang)

        norm_v = max(1e-9, math.hypot(vx_sum, vy_sum))
        rx = cx + rad * coherence * (vx_sum / norm_v)
        ry = cy - rad * coherence * (vy_sum / norm_v)
        phase_canvas.coords(phase_result_id, cx, cy, rx, ry)
        phase_canvas.itemconfig(phase_text_ids[0], text=f"Target r = {tr:.4f}")
        phase_canvas.itemconfig(
            phase_text_ids[1], text=f"Coherence: {coherence:.3f}",
            fill="#db2777" if coherence > 0.55 else "#2563eb",
        )
        regime = (
            "CONSTRUCTIVE SPIKE"
            if coherence > 0.55
            else ("DESTRUCTIVE" if coherence < 0.20 else "MIXED PHASES")
        )
        phase_canvas.itemconfig(phase_text_ids[2], text=regime)
        lbl_phase.config(
            text=f"Top 36 Bessel modes aligned at {coherence * 100:.1f}%"
        )

    def render_side_panel(conj, desert):
        tr = state["target_r"] or 0.5 * (state["r_min"] + state["r_max"])
        update_phase_dial(tr)
        hist_canvas.delete("all")
        vals = conj["norm_vals"]
        bins = 16
        lo_b, hi_b = -2.2, 2.2
        counts = [0] * bins
        for v in vals:
            idx = int(((v - lo_b) / (hi_b - lo_b)) * bins)
            idx = max(0, min(bins - 1, idx))
            counts[idx] += 1
        max_c = max(counts) if counts else 1
        bw = 266 / bins
        for i, c in enumerate(counts):
            x0 = 10 + i * bw
            x1 = x0 + bw - 2
            bh = (c / max_c) * 86
            hist_canvas.create_rectangle(
                x0, 96 - bh, x1, 96, fill="#4f46e5", outline=""
            )
        zx = 10 + 0.5 * 266
        hist_canvas.create_line(
            zx, 8, zx, 98, fill="#dc2626", dash=(3, 2), width=1.2
        )
        lbl_bd.config(
            text=(
                f"σ={conj['std_z']:.3f}  Skew={conj['skew_z']:+.2f}  "
                f"ExKurt={conj['kurt_z']:+.2f} (Gauss=0)"
            )
        )

        state["desert_info"] = desert
        scope_tag = "EXACT" if desert["exact_span"] else "HEAD WINDOW"
        lbl_desert.config(
            text=(
                f"Max Gap ({scope_tag}): {desert['length']} integers\n"
                f"k ∈ [{desert['k_start']}, {desert['k_end']}] (r ≈ {desert['mid_r']:.3f})\n"
                f"Pure Parabolic Drift: ΔE = {desert['drift_e']:.2f}"
            )
        )

        lbl_epstein.config(
            text=(
                f"Exp. Slope α: {conj['alpha']:.4f} (Conj: 0.5000)\n"
                f"RMS |E(r)|: {conj['rms_e']:.2f} | Max|E|/√r: {conj['max_norm']:.3f}\n"
                f"ζ_Z² Rem/√r: {conj['epstein_norm']:+.3f}"
            )
        )
    def create_finite_plot_line(coords, **kwargs):
        finite_coords = []
        for idx in range(0, len(coords) - 1, 2):
            x, y = coords[idx], coords[idx + 1]
            if math.isfinite(x) and math.isfinite(y):
                finite_coords.extend((x, y))
        if len(finite_coords) >= 4:
            canvas.create_line(*finite_coords, **kwargs)

    def _render_now_body():
        state["render_scheduled"] = False
        canvas.delete("plot")

        cur_w, cur_h, _, _ = geom()
        r0, r1 = state["r_min"], state["r_max"]
        span = max(1e-9, r1 - r0)
        mode = state["scale_mode"]
        zoom_label.config(text=f"{r0:.1f} – {r1:.1f}")

        wdata = state["active_data"]
        if wdata is not None and wdata["mode"] != mode:
            wdata = None
        if wdata is None:
            wdata = get_window_data(r0, r1, mode)
            wdata["mode"] = mode
            wdata["bounds"] = (r0, r1)
            state["active_data"] = wdata
        saw_coords = wdata["saw"]
        upper_env = wdata["up"]
        lower_env = wdata["lo"]

        if state["auto_y"] and wdata is not None:
            y_lo, y_hi = wdata["y_bounds"]
            state["y_center"] = 0.0
            state["y_scale"] = max(1e-3, max(abs(y_lo), abs(y_hi)) * 1.15)

        _, y0 = to_px(r0, 0.0)
        if pad_t <= y0 <= cur_h - pad_b:
            create_finite_plot_line(
                [pad_l, y0, cur_w - pad_r, y0],
                fill="#94a3b8", width=1.2, tags="plot"
            )

        for i in range(13):
            r_tick = r0 + span * (i / 12.0)
            tx, _ = to_px(r_tick, state["y_center"])
            create_finite_plot_line(
                [tx, pad_t, tx, cur_h - pad_b], fill="#f1f5f9", tags="plot"
            )
            lbl = (
                f"{r_tick:.2f}"
                if span < 20
                else (f"{r_tick:.1f}" if span < 100 else f"{int(round(r_tick))}")
            )
            canvas.create_text(
                tx,
                cur_h - pad_b + 14,
                text=lbl,
                font=("Segoe UI", 8),
                fill="#64748b",
                tags="plot",
            )

        for step in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
            y_tick = state["y_center"] + (step / 4.0) * state["y_scale"]
            _, ty = to_px(r0, y_tick)
            if pad_t <= ty <= cur_h - pad_b:
                if step != 0:
                    create_finite_plot_line(
                        [pad_l, ty, cur_w - pad_r, ty],
                        fill="#f1f5f9", tags="plot"
                    )
                fmt_tick = (
                    f"{y_tick:+.2f}" if mode != "raw" else f"{y_tick:+.0f}"
                )
                canvas.create_text(
                    pad_l - 8,
                    ty,
                    anchor="e",
                    text=fmt_tick,
                    font=("Segoe UI", 8),
                    fill="#64748b",
                    tags="plot",
                )

        if state["show_saw"] and len(saw_coords) >= 4:
            px_saw = []
            for idx in range(0, len(saw_coords), 2):
                px_saw.extend(to_px(saw_coords[idx], saw_coords[idx + 1]))
            create_finite_plot_line(
                px_saw, fill="#2563eb", width=1.4, tags="plot"
            )

        if state["show_bessel"] and span <= 120.0:
            bessel_px = []
            b_steps = 160
            for s_idx in range(b_steps + 1):
                rb = r0 + span * (s_idx / b_steps)
                eb = hardy_bessel_approx(rb, num_terms=40)
                yb = scale_value(eb, rb, mode)
                bessel_px.extend(to_px(rb, yb))
            if len(bessel_px) >= 4:
                create_finite_plot_line(
                    bessel_px, fill="#16a34a", width=2.0, tags="plot"
                )

        if state["show_env"] and len(upper_env) >= 2:
            up_px, lo_px = [], []
            for r_pt, y_pt in upper_env:
                up_px.extend(to_px(r_pt, y_pt))
            for r_pt, y_pt in lower_env:
                lo_px.extend(to_px(r_pt, y_pt))
            create_finite_plot_line(
                up_px, fill="#ea580c", width=1.8, tags="plot"
            )
            create_finite_plot_line(
                lo_px, fill="#7c3aed", width=1.8, tags="plot"
            )

        if state["show_sqrt"]:
            env_pos, env_neg = [], []
            for step in range(121):
                r_pt = r0 + span * (step / 120.0)
                ref_val = math.sqrt(max(r_pt, 1e-9)) if mode == "raw" else 1.0
                env_pos.extend(to_px(r_pt, ref_val))
                env_neg.extend(to_px(r_pt, -ref_val))
            create_finite_plot_line(
                env_pos, fill="#dc2626", dash=(6, 4), width=1.6, tags="plot"
            )
            create_finite_plot_line(
                env_neg, fill="#dc2626", dash=(6, 4), width=1.6, tags="plot"
            )

        def update_crosshair(tr_val, n_val=None, t_e=None):
            canvas.delete("crosshair")
            if tr_val is not None and r0 <= tr_val <= r1:
                if n_val is None:
                    n_val = _count_from_r_sq(int(tr_val * tr_val))
                if t_e is None:
                    t_e = n_val - math.pi * tr_val * tr_val
                tx, ty = to_px(tr_val, scale_value(t_e, tr_val, mode))
                visible = pad_l <= tx <= cur_w - pad_r
                if visible:
                    canvas.create_line(
                        tx, pad_t, tx, cur_h - pad_b,
                        fill="#d97706" if state["cursor_locked"] else "#db2777",
                        dash="" if state["cursor_locked"] else (4, 3),
                        width=1.6 if state["cursor_locked"] else 1.2,
                        tags="crosshair",
                    )
                    if pad_t <= ty <= cur_h - pad_b:
                        canvas.create_oval(
                            tx - 4, ty - 4, tx + 4, ty + 4,
                            fill="#f97316", outline="#ffffff", width=1.5,
                            tags="crosshair",
                        )
                badge_txt = (
                    f"{'[LOCKED] ' if state['cursor_locked'] else ''}"
                    f"r = {tr_val:.6f} | N(r) = {n_val} | E(r) = {t_e:+.6f}"
                )
                canvas.create_text(
                    pad_l + 8, pad_t + 10, anchor="nw", text=badge_txt,
                    fill="#0f172a", font=("Segoe UI", 9, "bold"),
                    tags="crosshair",
                )
            canvas.tag_raise("crosshair")

        state["update_crosshair"] = update_crosshair
        update_crosshair(state["target_r"])
        if wdata is not None:
            render_side_panel(wdata["conj"], wdata["desert"])

    def render_now():
        try:
            _render_now_body()
        except Exception:
            state["render_scheduled"] = False
            status_var.set("Plot render error:\n" + traceback.format_exc())

    def schedule_render():
        if not state["render_scheduled"]:
            state["render_scheduled"] = True
            root.after_idle(render_now)

    def apply_window_data(request_id, r0, r1, mode, result):
        if request_id != state["request_id"]:
            return
        if (
            (r0, r1) != (state["r_min"], state["r_max"])
            or mode != state["scale_mode"]
        ):
            return
        result["mode"] = mode
        result["bounds"] = (r0, r1)
        state["active_data"] = result
        schedule_render()

    def trigger_async_fetch():
        state["fetch_timer"] = None
        state["request_id"] += 1
        request_id = state["request_id"]
        r0, r1, mode = state["r_min"], state["r_max"], state["scale_mode"]

        def fetch():
            try:
                result = get_window_data(r0, r1, mode)
            except Exception:
                return
            root.after(0, lambda: apply_window_data(request_id, r0, r1, mode, result))

        threading.Thread(target=fetch, daemon=True).start()

    def debounce_fetch():
        timer = state["fetch_timer"]
        if timer is not None:
            root.after_cancel(timer)
        state["fetch_timer"] = root.after(100, trigger_async_fetch)

    def set_window(new_r0, new_r1):
        new_span = max(0.05, new_r1 - new_r0)
        if new_r0 < 1.0:
            new_r0 = 1.0
            new_r1 = min(float(max_r), 1.0 + new_span)
        else:
            new_r0 = min(float(max_r) - 0.05, new_r0)
            new_r1 = max(new_r0 + 0.05, min(float(max_r), new_r1))
        state["r_min"] = new_r0
        state["r_max"] = new_r1
        schedule_render()
        debounce_fetch()

    def toggle_btn(btn, key, accent):
        state[key] = not state[key]
        active = state[key]
        btn.config(
            bg=accent if active else "#f1f5f9",
            fg="#ffffff" if active else "#334155",
            font=("Segoe UI", 9, "bold" if active else "normal"),
        )
        schedule_render()

    btn_saw.config(command=lambda: toggle_btn(btn_saw, "show_saw", "#2563eb"))
    btn_env.config(command=lambda: toggle_btn(btn_env, "show_env", "#ea580c"))
    btn_sqrt.config(command=lambda: toggle_btn(btn_sqrt, "show_sqrt", "#dc2626"))
    btn_bessel.config(
        command=lambda: toggle_btn(btn_bessel, "show_bessel", "#16a34a")
    )

    def cycle_scale():
        modes = [("raw", "Y: Raw"), ("sqrt", "Y: E/√r"), ("hl", "Y: Hardy-Landau")]
        cur_idx = [m[0] for m in modes].index(state["scale_mode"])
        nxt = modes[(cur_idx + 1) % len(modes)]
        state["scale_mode"] = nxt[0]
        btn_scale.config(
            text=nxt[1],
            bg="#4f46e5" if nxt[0] != "raw" else "#f1f5f9",
            fg="#ffffff" if nxt[0] != "raw" else "#334155",
        )
        schedule_render()

    btn_scale.config(command=cycle_scale)

    def toggle_zoom_mode():
        state["point_zoom"] = not state["point_zoom"]
        point_zoom = state["point_zoom"]
        btn_zoom_mode.config(
            text="Zoom: Cursor" if point_zoom else "Zoom: Center",
            bg="#0284c7" if point_zoom else "#f1f5f9",
            fg="#ffffff" if point_zoom else "#334155",
            font=("Segoe UI", 9, "bold" if point_zoom else "normal"),
        )
        status_var.set(
            "Zoom mode: cursor-anchored"
            if point_zoom else "Zoom mode: centered on the current view"
        )

    btn_zoom_mode.config(command=toggle_zoom_mode)

    def jump_to_r(r_val, half_span=15.0):
        state["target_r"] = r_val
        entry_r.delete(0, tk.END)
        entry_r.insert(0, f"{r_val:.4f}")
        set_window(r_val - half_span, r_val + half_span)
        if half_span <= 60.0 and not state["show_bessel"]:
            toggle_btn(btn_bessel, "show_bessel", "#16a34a")

    btn_peak.config(
        command=lambda: jump_to_r(cache["record_r"], half_span=12.0)
    )
    btn_preset_325.config(
        command=lambda: jump_to_r(math.sqrt(325), half_span=6.0)
    )

    def jump_to_desert():
        d = state["desert_info"]
        if d:
            span_r = max(2.0, math.sqrt(d["k_end"]) - math.sqrt(d["k_start"]) + 2.0)
            jump_to_r(d["mid_r"], half_span=span_r)

    btn_desert.config(command=jump_to_desert)

    def on_goto(_evt=None):
        try:
            val = float(entry_r.get().strip())
            if 1.0 <= val <= max_r:
                span = max(2.0, min(50.0, (state["r_max"] - state["r_min"]) * 0.25))
                jump_to_r(val, half_span=span)
        except ValueError:
            status_var.set("Invalid radius r entered.")

    btn_goto.config(command=on_goto)
    entry_r.bind("<Return>", on_goto)

    def on_export_csv():
        r0, r1 = state["r_min"], state["r_max"]
        if (r1 * r1 - r0 * r0) > 25_000:
            r0 = max(1.0, (state["target_r"] or 100.0) - 25.0)
            r1 = r0 + 50.0
        _, records = scan_exact_records(r0, r1, top_n=30)
        path = export_records_csv(records)
        status_var.set(
            f"Exported {len(records)} exact spike records in [{r0:.1f}, {r1:.1f}] to {path}"
        )

    btn_export.config(command=on_export_csv)

    def zoom_factor(factor, anchor_r=None):
        r0, r1 = state["r_min"], state["r_max"]
        if anchor_r is None:
            anchor_r = 0.5 * (r0 + r1)
        left_frac = (anchor_r - r0) / max(1e-9, r1 - r0)
        new_span = (r1 - r0) * factor
        set_window(anchor_r - left_frac * new_span, anchor_r + (1.0 - left_frac) * new_span)

    def zoom_wheel(direction, anchor_r):
        r0, r1 = state["r_min"], state["r_max"]
        cur_span = r1 - r0
        left_frac = (anchor_r - r0) / max(1e-9, cur_span)
        if direction > 0:
            new_span = max(0.05, cur_span * 0.85)
        else:
            new_span = min(float(max_r) - 1.0, cur_span / 0.85)
        new_r0 = anchor_r - left_frac * new_span
        new_r1 = new_r0 + new_span
        set_window(new_r0, new_r1)

    def pan_frac(frac):
        span = state["r_max"] - state["r_min"]
        set_window(state["r_min"] + frac * span, state["r_max"] + frac * span)

    btn_pan_l.config(command=lambda: pan_frac(-0.25))
    btn_pan_r.config(command=lambda: pan_frac(0.25))
    btn_zoom_in.config(command=lambda: zoom_factor(0.5))
    btn_zoom_out.config(command=lambda: zoom_factor(2.0))
    btn_reset.config(command=lambda: set_window(1.0, float(max_r)))

    def on_mouse_down(evt):
        state["drag_start_px"] = evt.x
        state["drag_start_view"] = (state["r_min"], state["r_max"])
        state["drag_moved"] = False

    def on_mouse_drag(evt):
        if state["drag_start_px"] is None:
            return
        dx = evt.x - state["drag_start_px"]
        if abs(dx) > 4:
            state["drag_moved"] = True
        _, _, p_w, _ = geom()
        r0, r1 = state["drag_start_view"]
        dr = -(dx / max(1, p_w)) * (r1 - r0)
        set_window(r0 + dr, r1 + dr)

    def on_mouse_move(evt):
        if state["cursor_locked"]:
            return
        if state["drag_start_px"] is not None:
            return
        now = time.perf_counter()
        if now - state["last_motion_time"] < 0.008:
            return
        state["last_motion_time"] = now
        cur_w, _, _, _ = geom()
        if pad_l <= evt.x <= cur_w - pad_r:
            r_hover = from_px_x(evt.x)
            if 1.0 <= r_hover <= max_r:
                state["target_r"] = r_hover
                wdata = state.get("active_data")
                saw = wdata["saw"] if wdata is not None else ()
                estimate = None
                for idx in range(0, len(saw) - 2, 2):
                    r_a, e_a = saw[idx], saw[idx + 1]
                    r_b, e_b = saw[idx + 2], saw[idx + 3]
                    if r_a <= r_hover <= r_b and r_b > r_a:
                        fraction = (r_hover - r_a) / (r_b - r_a)
                        estimate = e_a + fraction * (e_b - e_a)
                        break
                if estimate is None and len(saw) >= 2:
                    estimate = saw[-1] if r_hover >= saw[-2] else saw[1]
                if estimate is None:
                    estimate = 0.0
                mode = state["scale_mode"]
                if mode == "sqrt":
                    estimate *= math.sqrt(max(r_hover, 1e-9))
                elif mode == "hl":
                    estimate *= hardy_landau_denom(r_hover)
                n_est = round(math.pi * r_hover * r_hover + estimate)
                e_est = n_est - math.pi * r_hover * r_hover
                if "update_crosshair" in state:
                    state["update_crosshair"](r_hover, n_est, e_est)

                timer = state["hover_timer"]
                if timer is not None:
                    root.after_cancel(timer)
                state["hover_exact_r"] = r_hover

                def evaluate_hover():
                    state["hover_timer"] = None
                    exact_r = state["hover_exact_r"]
                    if exact_r is None:
                        return
                    exact_n = count_lattice_points(exact_r)
                    exact_e = exact_n - math.pi * exact_r * exact_r
                    if "update_crosshair" in state:
                        state["update_crosshair"](exact_r, exact_n, exact_e)
                    update_phase_dial(exact_r)

                state["hover_timer"] = root.after(80, evaluate_hover)

    def on_right_click(evt):
        state["cursor_locked"] = not state["cursor_locked"]
        if state["cursor_locked"]:
            r_clicked = from_px_x(evt.x)
            if 1.0 <= r_clicked <= max_r:
                state["target_r"] = r_clicked
            target_r = state["target_r"]
            entry_r.delete(0, tk.END)
            entry_r.insert(0, f"{target_r:.4f}")

            timer = state["hover_timer"]
            if timer is not None:
                root.after_cancel(timer)
                state["hover_timer"] = None
            state["hover_exact_r"] = None

            exact_n, exact_e = eval_n_and_error(Decimal(str(target_r)))
            if "update_crosshair" in state:
                state["update_crosshair"](target_r, exact_n, exact_e)
            update_phase_dial(target_r)
            status_var.set(
                f"Cursor LOCKED at r = {target_r:.6f} "
                "(Right-click again to unlock)"
            )
        else:
            if "update_crosshair" in state:
                state["update_crosshair"](state["target_r"])
            status_var.set("Cursor unlocked; live cursor tracking resumed.")

    def on_mouse_up(evt):
        if not state["drag_moved"]:
            r_clicked = from_px_x(evt.x)
            if 1.0 <= r_clicked <= max_r:
                state["target_r"] = r_clicked
                entry_r.delete(0, tk.END)
                entry_r.insert(0, f"{r_clicked:.4f}")
        state["drag_start_px"] = None

    def on_wheel(evt):
        if evt.delta > 0 or getattr(evt, "num", None) == 4:
            direction = 1
        elif evt.delta < 0 or getattr(evt, "num", None) == 5:
            direction = -1
        else:
            return
        anchor_r = (
            from_px_x(evt.x) if state["point_zoom"]
            else 0.5 * (state["r_min"] + state["r_max"])
        )
        zoom_wheel(direction, anchor_r=anchor_r)

    def on_wheel_button(evt, direction):
        anchor_r = (
            from_px_x(evt.x) if state["point_zoom"]
            else 0.5 * (state["r_min"] + state["r_max"])
        )
        zoom_wheel(direction, anchor_r=anchor_r)

    canvas.bind("<Motion>", on_mouse_move)
    canvas.bind("<ButtonPress-1>", on_mouse_down)
    canvas.bind("<B1-Motion>", on_mouse_drag)
    canvas.bind("<ButtonRelease-1>", on_mouse_up)
    canvas.bind("<MouseWheel>", on_wheel)
    canvas.bind("<Button-4>", lambda e: on_wheel_button(e, 1))
    canvas.bind("<Button-5>", lambda e: on_wheel_button(e, -1))
    canvas.bind("<Button-3>", on_right_click)
    canvas.bind("<Button-2>", on_right_click)
    canvas.bind("<Configure>", lambda _e: schedule_render())
    root.bind("<Key-r>", lambda _e: set_window(1.0, float(max_r)))
    root.bind("<Key-R>", lambda _e: set_window(1.0, float(max_r)))

    root.update_idletasks()
    initial_data = get_window_data(
        state["r_min"], state["r_max"], state["scale_mode"]
    )
    initial_data["mode"] = state["scale_mode"]
    initial_data["bounds"] = (state["r_min"], state["r_max"])
    state["active_data"] = initial_data
    schedule_render()
    root.mainloop()


if __name__ == "__main__":
    verify_oeis_a000328()
    draw_interactive_plot()