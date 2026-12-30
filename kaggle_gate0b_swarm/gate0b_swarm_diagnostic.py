#!/usr/bin/env python3
"""
Gate-0B Diagnostic — Scenario B ONLY (6-DoF Spacecraft Swarm, M in {4, 5, 6}).

Closes 5 specific engineering & statistical gaps before Stage-1 dataset generation:
  1. Diagnoses & fixes the 62/100 offline reference failures (root cause: quaternion
     double-cover q <-> -q sign flips in dynamics defects + BC verification, NOT physical
     infeasibility) and checks generator BC validity without weakening STL/KOZ hardness.
  2. Builds a strictly balanced sample of n = 180 solved problems (60 each for M=4,5,6).
  3. Profiles t_lin_ms / t_build_ms / t_qoco_ms / t_fallback_ms, eliminates the Python
     COO add_scalar assembly bottleneck (+690 ms anomaly in V3@15%), and replaces the
     expensive full-Jacobian exit check with a forward-only peak-CT check.
  4. Calibrates an early OOD wrong-branch detector on iterations 1-2 (separate 20-problem
     calibration set, both true & wrong branches) using ||v||_1, ||s||_1 and decay ratio.
  5. Evaluates joint V23 (V2 + V3) with 4-class homotopy c_k = max(c_final, c_0 * gamma^k)
     across {R0, R1, R2, R3}, exact Wilson 95% CIs, exact paired McNemar tests, per-M
     breakdowns, and strict automatic STAGE-1 GO / HOLD-FIX verdict.

Zero neural network training. Zero dual warm-start into QOCO/Clarabel.
Independent DOP853 verification (rtol=1e-9, atol=1e-11, >=2001 points) on every solve.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. Auto-install packages & pin BLAS threads
# ---------------------------------------------------------------------------
def _ensure_packages() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    is_kaggle = os.path.exists("/kaggle/working")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    def _has(mod: str) -> bool:
        try:
            __import__(mod)
            return True
        except Exception:
            return False

    def _pip(pkgs: List[str]) -> bool:
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-input", *pkgs],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception:
            return False

    if is_kaggle and (not _has("clarabel") or not _has("cvxpy")):
        _pip(["clarabel", "cvxpy"])
    if is_kaggle and not _has("qoco"):
        info["qoco_pip_ok"] = _pip(["qoco"])
    else:
        info["qoco_pip_ok"] = _has("qoco")

    for pkg in ("numpy", "scipy", "qoco", "clarabel", "cvxpy", "openscvx", "numba", "jax"):
        try:
            info[f"{pkg}_version"] = importlib.metadata.version(pkg)
        except Exception:
            info[f"{pkg}_version"] = None
    return info


_PKG_INFO = _ensure_packages()

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
from scipy.stats import binom

try:
    import qoco as _qoco_mod
    _HAS_QOCO = True
except Exception:
    _qoco_mod = None
    _HAS_QOCO = False

try:
    import clarabel as _clarabel_mod
    _HAS_CLARABEL = True
except Exception:
    _clarabel_mod = None
    _HAS_CLARABEL = False

if not (_HAS_QOCO or _HAS_CLARABEL):
    raise RuntimeError("Neither qoco nor clarabel is available!")

PRIMARY_SOLVER = "qoco" if _HAS_QOCO else "clarabel"


def get_system_info() -> Dict[str, Any]:
    ram_gb = None
    cpu_model = platform.processor() or "unknown"
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                        break
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        cpu_model = line.split(":", 1)[1].strip()
                        break
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb,
        "primary_solver": PRIMARY_SOLVER,
        "fallback_solver": "clarabel" if (_HAS_QOCO and _HAS_CLARABEL) else None,
        "dual_warm_start": False,
        "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "packages": _PKG_INFO,
        "is_kaggle": os.path.exists("/kaggle/working"),
    }


# ---------------------------------------------------------------------------
# 1. Direct Conic SOCP Solver (ZERO dual warm-start!)
# ---------------------------------------------------------------------------
def _solve_conic_raw(
    n: int,
    c: np.ndarray,
    A_eq: sp.csc_matrix,
    b_eq: np.ndarray,
    G_lin: Optional[sp.csc_matrix],
    h_lin: Optional[np.ndarray],
    G_soc: Optional[sp.csc_matrix],
    h_soc: Optional[np.ndarray],
    soc_dims: List[int],
    solver_name: str = PRIMARY_SOLVER,
) -> Tuple[bool, Optional[np.ndarray], float, int, str]:
    l = 0 if G_lin is None or G_lin.shape[0] == 0 else G_lin.shape[0]
    p = A_eq.shape[0]
    blocks_G = []
    blocks_h = []
    if l > 0:
        blocks_G.append(G_lin)
        blocks_h.append(h_lin)
    if G_soc is not None and G_soc.shape[0] > 0:
        blocks_G.append(G_soc)
        blocks_h.append(h_soc)
    if blocks_G:
        G_all = sp.vstack(blocks_G, format="csc")
        h_all = np.concatenate(blocks_h).astype(np.float64, copy=False)
    else:
        G_all = sp.csc_matrix((0, n), dtype=np.float64)
        h_all = np.zeros(0, dtype=np.float64)
    m = G_all.shape[0]

    def _run_qoco():
        prob = _qoco_mod.QOCO()
        q_arr = np.array(soc_dims, dtype=np.int32) if soc_dims else np.zeros(0, dtype=np.int32)
        prob.setup(
            n, m, p,
            None,
            c.astype(np.float64, copy=False),
            A_eq if p > 0 else None, b_eq if p > 0 else None,
            G_all if m > 0 else None, h_all if m > 0 else None,
            l, len(soc_dims), q_arr,
            verbose=False,
            abstol=1e-6,
            reltol=1e-6,
            abstol_inacc=1e-4,
            reltol_inacc=1e-4,
            max_iters=120,
        )
        res = prob.solve()
        st = str(res.status)
        ok = bool(st in ("QOCO_SOLVED", "QOCO_SOLVED_INACCURATE") and res.x is not None and np.all(np.isfinite(res.x)))
        return ok, (np.asarray(res.x, dtype=np.float64) if ok else None), float(res.obj) if ok else float("inf"), int(res.iters), st

    def _run_clarabel():
        P = sp.csc_matrix((n, n), dtype=np.float64)
        A_cb = sp.vstack([A_eq, G_all], format="csc") if p > 0 and m > 0 else (A_eq if p > 0 else G_all)
        b_cb = np.concatenate([b_eq, h_all]) if p > 0 and m > 0 else (b_eq if p > 0 else h_all)
        cones = []
        if p > 0:
            cones.append(_clarabel_mod.ZeroConeT(p))
        if l > 0:
            cones.append(_clarabel_mod.NonnegativeConeT(l))
        for d in soc_dims:
            cones.append(_clarabel_mod.SecondOrderConeT(int(d)))
        settings = _clarabel_mod.DefaultSettings()
        settings.verbose = False
        settings.tol_gap_abs = 1e-6
        settings.tol_gap_rel = 1e-6
        settings.tol_feas = 1e-6
        settings.max_iter = 120
        settings.max_threads = 1
        settings.direct_solve_method = "qdldl"
        solver = _clarabel_mod.DefaultSolver(P, c.astype(np.float64, copy=False), A_cb, b_cb, cones, settings)
        sol = solver.solve()
        st = str(sol.status)
        ok = bool(("Solved" in st) and sol.x is not None and np.all(np.isfinite(sol.x)))
        return ok, (np.asarray(sol.x, dtype=np.float64) if ok else None), float(sol.obj_val) if ok else float("inf"), int(sol.iterations), st

    if solver_name == "qoco" and _HAS_QOCO:
        try:
            ok, x, obj, it, st = _run_qoco()
            if ok:
                return ok, x, obj, it, st
        except Exception as e:
            st = f"QOCO_EXC:{e}"
        if _HAS_CLARABEL:
            try:
                ok, x, obj, it, st2 = _run_clarabel()
                return ok, x, obj, it, f"FB_{st2}"
            except Exception as e:
                return False, None, float("inf"), 0, f"CB_EXC:{e}"
        return False, None, float("inf"), 0, st
    try:
        return _run_clarabel()
    except Exception as e:
        return False, None, float("inf"), 0, f"CB_EXC:{e}"


# ---------------------------------------------------------------------------
# 2. Quaternion & Smooth D-GMSR Helpers
# ---------------------------------------------------------------------------
def _smin(a: np.ndarray, b: np.ndarray, c: float) -> np.ndarray:
    m = np.minimum(a, b)
    ea = np.exp(np.clip(-(a - m) / c, -60.0, 0.0))
    eb = np.exp(np.clip(-(b - m) / c, -60.0, 0.0))
    return m - c * np.log(ea + eb)


def _simplic(p1: np.ndarray, p2: np.ndarray, q: np.ndarray, c: float) -> np.ndarray:
    """Compound implication (p1 > 0 AND p2 > 0) => q <= 0."""
    return _smin(_smin(p1, p2, c), q, c)


def quat_norm_batch(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


def quat_align_hemisphere(q_ref: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """Ensure dot(q_ref, q_tgt) >= 0 so q <-> -q double-cover NEVER flips defect."""
    dots = np.sum(q_ref * q_tgt, axis=-1, keepdims=True)
    return np.where(dots < 0.0, -q_tgt, q_tgt)


def quat_align_traj(q_seq: np.ndarray) -> np.ndarray:
    """Enforce continuous hemisphere along time axis 0 for shape (N, ..., 4)."""
    out = q_seq.copy()
    for k in range(1, out.shape[0]):
        dots = np.sum(out[k - 1] * out[k], axis=-1, keepdims=True)
        out[k] = np.where(dots < 0.0, -out[k], out[k])
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: np.ndarray) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return quat_norm_batch((1.0 - s[:, None]) * q0[None, :] + s[:, None] * q1[None, :])
    th0 = math.acos(dot)
    sn = math.sin(th0)
    w0 = np.sin((1.0 - s) * th0) / sn
    w1 = np.sin(s * th0) / sn
    return quat_norm_batch(w0[:, None] * q0[None, :] + w1[:, None] * q1[None, :])


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * th
    scale = np.where(th > 1e-8, np.sin(half) / np.maximum(th, 1e-8), 0.5)
    return np.concatenate([np.cos(half), rv * scale], axis=-1)


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    return np.array([math.cos(0.5 * angle), *(a * math.sin(0.5 * angle))], dtype=np.float64)


def quat_angle_err(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def _quat_align_z(target_dir: np.ndarray, sun_dir: np.ndarray) -> np.ndarray:
    z = target_dir / max(np.linalg.norm(target_dir), 1e-12)
    ref = -sun_dir
    x = ref - np.dot(ref, z) * z
    if np.linalg.norm(x) < 1e-4:
        ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = ref - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    tr = float(np.trace(R))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S])
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S])
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S])
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------------------
# 3. 4-Class Parameterized Homotopy Schedule c_k = max(c_final, c_0 * gamma^k)
# ---------------------------------------------------------------------------
B_C_FINAL = 0.004
HOMOTOPY_CLASSES: Dict[str, Tuple[float, float]] = {
    "R0": (B_C_FINAL, 1.00),  # sharp (exact equiv to V1)
    "R1": (0.060, 0.42),      # mild smoothing
    "R2": (0.220, 0.48),      # medium smoothing
    "R3": (0.550, 0.54),      # strong smoothing
}


def build_c_schedule(cls_name: str, max_len: int = 12) -> List[float]:
    c0, gam = HOMOTOPY_CLASSES[cls_name]
    if cls_name == "R0":
        return [B_C_FINAL]
    sched = []
    for k in range(max_len):
        val = max(B_C_FINAL, c0 * (gam ** k))
        sched.append(val)
        if val <= B_C_FINAL * 1.001:
            break
    if sched[-1] > B_C_FINAL:
        sched.append(B_C_FINAL)
    return sched


_SCHED_MAP = {k: build_c_schedule(k) for k in HOMOTOPY_CLASSES}
_B_HOMO_STD = _SCHED_MAP["R3"]

# ---------------------------------------------------------------------------
# 4. Scenario B Constants & Problem Definition (UNCHANGED hardness!)
# ---------------------------------------------------------------------------
B_NS = 13
B_NU_I = 6
B_N = 21
B_CT_MARGIN = 0.015

B_N_ORB = 0.14
B_S_J2 = 0.065
B_C_J2 = math.sqrt(1.0 + B_S_J2)
B_J_SC = np.array([0.45, 0.50, 0.35])
B_INV_J_SC = 1.0 / B_J_SC
B_A_MAX = 0.55
B_TAU_MAX = 0.25
B_W_MAX = 1.20
B_STL_K0 = 7
B_STL_K1 = 13

_X_SC = np.array([1.2, 1.2, 1.2, 0.8, 0.8, 0.8, 0.45, 0.45, 0.45, 0.45, 0.8, 0.8, 0.8])
_U_SC = np.array([0.45, 0.45, 0.45, 0.25, 0.25, 0.25])


@dataclass
class SwarmProblem:
    seed: int
    M: int
    T: float
    x0: np.ndarray        # (M, 13)
    xf: np.ndarray        # (M, 13)
    d_min: float
    koz_c: np.ndarray     # (3,)
    koz_R: float
    sun_dir: np.ndarray   # (3,)
    cos_sun_ko: float
    beacon_A: np.ndarray  # (3,)
    beacon_B: np.ndarray  # (3,)
    cos_beacon: float
    # Precomputed per-spacecraft KOZ corridor unit vectors (t_dir along start->end, n_p perp)
    koz_t: np.ndarray     # (M, 2)
    koz_n: np.ndarray     # (M, 2)


def _compute_koz_frames(x0: np.ndarray, xf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M = x0.shape[0]
    kt = np.zeros((M, 2), dtype=np.float64)
    kn = np.zeros((M, 2), dtype=np.float64)
    for i in range(M):
        d = xf[i, 0:2] - x0[i, 0:2]
        dn = float(np.linalg.norm(d))
        if dn > 1e-6:
            kt[i] = d / dn
            kn[i] = np.array([-kt[i, 1], kt[i, 0]])
        else:
            kt[i] = np.array([1.0, 0.0])
            kn[i] = np.array([0.0, 1.0])
    return kt, kn


def _raw_generate_swarm(seed: int, forced_M: Optional[int], align_quat_bc: bool = True) -> SwarmProblem:
    rng = np.random.default_rng(seed)
    M = int(forced_M) if forced_M is not None else int(rng.choice([4, 5, 6]))
    ang0 = rng.uniform(0.0, 2.0 * math.pi)
    rad = rng.uniform(2.6, 3.2)
    z_amp = rng.uniform(0.45, 0.85)
    angles = ang0 + np.linspace(0.0, 2.0 * math.pi, M, endpoint=False) + rng.uniform(-0.18, 0.18, size=M)
    r0 = np.stack([rad * np.cos(angles), rad * np.sin(angles), z_amp * np.sin(2.0 * angles)], axis=1)

    shift = int(rng.integers(1, M))
    if M % 2 == 0 and rng.random() < 0.7:
        shift = M // 2
    perm = (np.arange(M) + shift) % M
    rf = r0[perm].copy()
    rf[:, 0:2] += rng.uniform(-0.25, 0.25, size=(M, 2))
    rf[:, 2] = -rf[:, 2] * 0.8 + rng.uniform(-0.25, 0.25, size=M)

    s_az = rng.uniform(0.0, 2.0 * math.pi)
    s_el = rng.uniform(-0.35, 0.35)
    sun_dir = np.array([math.cos(s_el) * math.cos(s_az), math.cos(s_el) * math.sin(s_az), math.sin(s_el)])
    sun_dir /= np.linalg.norm(sun_dir)
    cos_sun_ko = math.cos(math.radians(38.0))

    def _safe_quat():
        for _ in range(50):
            ax = rng.normal(size=3)
            ax /= max(np.linalg.norm(ax), 1e-8)
            q = quat_from_axis_angle(ax, rng.uniform(0.0, 1.4))
            bx = quat_rot_vec(q, np.array([1.0, 0.0, 0.0]))
            if float(np.dot(bx, sun_dir)) < cos_sun_ko - 0.18:
                return q
        return np.array([1.0, 0.0, 0.0, 0.0])

    x0 = np.zeros((M, B_NS), dtype=np.float64)
    xf = np.zeros((M, B_NS), dtype=np.float64)
    x0[:, 0:3] = r0
    x0[:, 3:6] = rng.uniform(-0.08, 0.08, size=(M, 3))
    xf[:, 0:3] = rf
    xf[:, 3:6] = 0.0
    for i in range(M):
        x0[i, 6:10] = _safe_quat()
        qf = _safe_quat()
        if align_quat_bc:
            qf = quat_align_hemisphere(x0[i, 6:10], qf)
        xf[i, 6:10] = qf

    koz_c = np.array([rng.uniform(-0.28, 0.28), rng.uniform(-0.28, 0.28), rng.uniform(-0.20, 0.20)])
    koz_R = float(rng.uniform(0.92, 1.08) if M == 5 else rng.uniform(0.72, 0.90))
    d_min = float(rng.uniform(0.78, 0.94))

    b_az = s_az + math.pi * 0.5 + rng.uniform(-0.4, 0.4)
    beacon_A = np.array([5.5 * math.cos(b_az), 5.5 * math.sin(b_az), 7.5])
    beacon_B = np.array([-5.5 * math.cos(b_az), -5.5 * math.sin(b_az), 7.5])
    cos_beacon = math.cos(math.radians(34.0))

    T = float(rng.uniform(11.0, 12.6))
    kt, kn = _compute_koz_frames(x0, xf)
    return SwarmProblem(
        seed=seed, M=M, T=T, x0=x0, xf=xf, d_min=d_min,
        koz_c=koz_c, koz_R=koz_R, sun_dir=sun_dir, cos_sun_ko=cos_sun_ko,
        beacon_A=beacon_A, beacon_B=beacon_B, cos_beacon=cos_beacon,
        koz_t=kt, koz_n=kn,
    )


def check_bc_feasibility(prob: SwarmProblem) -> Tuple[bool, str]:
    """Reject ONLY physically impossible start/end slots or insufficient ballistic dv."""
    gc0, gs0, gk0, _ = _b_eval_constraints_frame(prob.x0, prob, False, B_C_FINAL, exact=True)
    gcf, gsf, gkf, _ = _b_eval_constraints_frame(prob.xf, prob, False, B_C_FINAL, exact=True)
    if float(np.max(gc0)) > -0.02 or float(np.max(gcf)) > -0.02:
        return False, "bc_collision"
    if float(np.max(gk0)) > -0.02 or float(np.max(gkf)) > -0.02:
        return False, "bc_koz"
    if float(np.max(gs0)) > -0.02 or float(np.max(gsf)) > -0.02:
        return False, "bc_sun"
    dist = np.linalg.norm(prob.xf[:, 0:3] - prob.x0[:, 0:3], axis=1)
    # Minimum bang-bang accel needed for rest-to-rest distance d in time T is 4*d/T^2
    if float(np.max(4.0 * dist / (prob.T ** 2))) > 0.72 * B_A_MAX:
        return False, "bc_low_dv"
    return True, "ok"


def generate_swarm_problem(seed: int, forced_M: int) -> SwarmProblem:
    """Valid physically-feasible generator (retains 100% of STL/KOZ/collision hardness)."""
    for attempt in range(50):
        prob = _raw_generate_swarm(seed + attempt * 1000003, forced_M=forced_M, align_quat_bc=True)
        ok, _ = check_bc_feasibility(prob)
        if ok:
            prob.seed = seed
            return prob
    prob = _raw_generate_swarm(seed, forced_M=forced_M, align_quat_bc=True)
    prob.seed = seed
    return prob


# ---------------------------------------------------------------------------
# 5. Dynamics, Constraints & Fast Precomputed-Template Solver
# ---------------------------------------------------------------------------
def _b_f_batch(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    r = x[..., 0:3]
    v = x[..., 3:6]
    q = x[..., 6:10]
    w = x[..., 10:13]
    a_cmd = u[..., 0:3]
    tau = u[..., 3:6]

    n = B_N_ORB
    c = B_C_J2
    s = B_S_J2
    dv = np.stack([
        3.0 * n * n * c * c * r[..., 0] + 2.0 * n * c * v[..., 1] + a_cmd[..., 0],
        -2.0 * n * c * v[..., 0] + a_cmd[..., 1],
        -n * n * (1.0 + s) * r[..., 2] + a_cmd[..., 2],
    ], axis=-1)

    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    dq = 0.5 * np.stack([
        -wx * qx - wy * qy - wz * qz,
        wx * qw + wz * qy - wy * qz,
        wy * qw - wz * qx + wx * qz,
        wz * qw + wy * qx - wx * qy,
    ], axis=-1)
    dw = (tau - np.cross(w, w * B_J_SC)) * B_INV_J_SC
    return np.concatenate([v, dv, dq, dw], axis=-1)


def _b_rk4_step_all(x: np.ndarray, u0: np.ndarray, u1: np.ndarray, dt: float, n_sub: int = 6) -> np.ndarray:
    h = dt / n_sub
    du = u1 - u0
    xc = x.copy()
    for s in range(n_sub):
        ua = u0 + (s / n_sub) * du
        um = u0 + ((s + 0.5) / n_sub) * du
        ub = u0 + ((s + 1.0) / n_sub) * du
        k1 = _b_f_batch(xc, ua)
        k2 = _b_f_batch(xc + 0.5 * h * k1, um)
        k3 = _b_f_batch(xc + 0.5 * h * k2, um)
        k4 = _b_f_batch(xc + h * k3, ub)
        xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xc[..., 6:10] = quat_norm_batch(xc[..., 6:10])
    return xc


def _b_eval_constraints_frame(
    xm: np.ndarray,
    prob: SwarmProblem,
    in_stl_window: bool,
    c: float,
    beacon_branch: Optional[np.ndarray] = None,
    koz_branch: Optional[np.ndarray] = None,
    margin: float = B_CT_MARGIN,
    exact: bool = False,
):
    M = prob.M
    r = xm[..., 0:3]
    q = quat_norm_batch(xm[..., 6:10])
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    bx = np.stack([
        1.0 - 2.0 * (qy * qy + qz * qz),
        2.0 * (qx * qy + qw * qz),
        2.0 * (qx * qz - qw * qy),
    ], axis=-1)
    bz = np.stack([
        2.0 * (qx * qz + qw * qy),
        2.0 * (qy * qz - qw * qx),
        1.0 - 2.0 * (qx * qx + qy * qy),
    ], axis=-1)

    m_use = 0.0 if exact else margin
    # 1. Pairwise collision avoidance
    pairs = []
    for i in range(M):
        for j in range(i + 1, M):
            diff = r[..., i, :] - r[..., j, :]
            dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
            pairs.append((prob.d_min + m_use - dist) / prob.d_min)
    g_col = np.stack(pairs, axis=-1)

    # 2. Sun keep-out cone
    g_sun = (np.sum(bx * prob.sun_dir, axis=-1) - prob.cos_sun_ko) + m_use

    # 3. Central KOZ sphere (or slab-gated lateral branch when pruned in V3/V23!)
    dr_k = r - prob.koz_c
    dist_k = np.sqrt(np.sum(dr_k * dr_k, axis=-1) + 1e-12)
    g_koz = (prob.koz_R + m_use - dist_k) / prob.koz_R
    if koz_branch is not None and not exact:
        # Vectorized slab-gated directional bypass: strictly implies sphere KOZ
        # Trigger: |z - zc| < R+m AND |along| < R+m  =>  koz_branch * proj >= R+m
        dxy = dr_k[..., 0:2]  # (..., M, 2)
        proj = np.sum(dxy * prob.koz_n, axis=-1)
        along = np.abs(np.sum(dxy * prob.koz_t, axis=-1))
        pz = (prob.koz_R + m_use - np.abs(dr_k[..., 2])) / prob.koz_R
        pal = (prob.koz_R + m_use - along) / prob.koz_R
        side = (prob.koz_R + m_use - koz_branch * proj) / prob.koz_R
        g_slab = _simplic(pz, pal, side, max(c, 0.02))
        mask_pruned = (koz_branch != 0)
        g_koz = np.where(mask_pruned, g_slab, g_koz)

    # 4. Disjunctive Beacon A OR Beacon B LOS in [t1, t2]
    if in_stl_window:
        la = prob.beacon_A - r
        lb = prob.beacon_B - r
        la = la / np.sqrt(np.sum(la * la, axis=-1, keepdims=True) + 1e-10)
        lb = lb / np.sqrt(np.sum(lb * lb, axis=-1, keepdims=True) + 1e-10)
        ga = (prob.cos_beacon - np.sum(bz * la, axis=-1)) + m_use
        gb = (prob.cos_beacon - np.sum(bz * lb, axis=-1)) + m_use
        if exact:
            g_stl = np.minimum(ga, gb)
        elif beacon_branch is not None:
            g_stl = np.where(beacon_branch >= 0, ga, gb)
        else:
            g_stl = _smin(ga, gb, c)
    else:
        g_stl = np.full(r.shape[:-1], -1.0, dtype=np.float64)

    return g_col, g_sun, g_koz, g_stl


def _b_stack_g(gc, gs, gk, gst):
    return np.concatenate([gc, gs, gk, gst], axis=-1)


def _b_forward_peak_check(X: np.ndarray, U: np.ndarray, prob: SwarmProblem, c: float, n_sub: int = 10) -> float:
    """Fast forward-only (NO Jacobians!) max unsmoothed CT violation check before DOP853."""
    K = B_N - 1
    dt = prob.T / K
    h = dt / n_sub
    xc = X[:-1].copy()
    u0, u1 = U[:-1], U[1:]
    du = u1 - u0
    max_g = -1e9
    for s in range(n_sub):
        ua = u0 + (s / n_sub) * du
        um = u0 + ((s + 0.5) / n_sub) * du
        ub = u0 + ((s + 1.0) / n_sub) * du
        k1 = _b_f_batch(xc, ua)
        k2 = _b_f_batch(xc + 0.5 * h * k1, um)
        k3 = _b_f_batch(xc + 0.5 * h * k2, um)
        k4 = _b_f_batch(xc + h * k3, ub)
        xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xc[..., 6:10] = quat_norm_batch(xc[..., 6:10])
        gc, gs, gk, _ = _b_eval_constraints_frame(xc, prob, False, c, margin=0.0, exact=True)
        mg = float(max(np.max(gc), np.max(gs), np.max(gk)))
        if mg > max_g:
            max_g = mg
        _, _, _, gst = _b_eval_constraints_frame(xc[B_STL_K0:B_STL_K1], prob, True, c, margin=0.0, exact=True)
        ms = float(np.max(gst))
        if ms > max_g:
            max_g = ms
    return max_g


def _b_linearize_all(
    X: np.ndarray,
    U: np.ndarray,
    prob: SwarmProblem,
    c: float,
    beacon_branch: Optional[np.ndarray],
    koz_branch: Optional[np.ndarray],
    n_sub: int = 6,
):
    M = prob.M
    K = B_N - 1
    dt = prob.T / K
    eps = 1e-5
    n_pairs = M * (M - 1) // 2
    n_g = n_pairs + 3 * M

    # Vectorized propagation across ALL K intervals AND ALL M spacecraft at once
    h = dt / n_sub
    x_cur = X[:-1].copy()
    u0, u1 = U[:-1], U[1:]
    du = u1 - u0
    g_peak = np.full((K, n_g), -1e9, dtype=np.float64)
    s_peak = np.zeros((K, n_g), dtype=np.float64)
    x_peak = np.zeros((K, n_g, M, B_NS), dtype=np.float64)

    for s in range(n_sub):
        ua = u0 + (s / n_sub) * du
        um = u0 + ((s + 0.5) / n_sub) * du
        ub = u0 + ((s + 1.0) / n_sub) * du
        k1 = _b_f_batch(x_cur, ua)
        k2 = _b_f_batch(x_cur + 0.5 * h * k1, um)
        k3 = _b_f_batch(x_cur + 0.5 * h * k2, um)
        k4 = _b_f_batch(x_cur + h * k3, ub)
        x_cur = x_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_cur[..., 6:10] = quat_norm_batch(x_cur[..., 6:10])
        tau1 = (s + 1.0) / n_sub
        # Evaluate non-STL constraints vectorized across ALL K intervals simultaneously
        gc_all, gs_all, gk_all, _ = _b_eval_constraints_frame(
            x_cur, prob, False, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        # Evaluate STL constraints ONLY on the STL window slice!
        gst_all = np.full((K, M), -1.0, dtype=np.float64)
        _, _, _, gst_w = _b_eval_constraints_frame(
            x_cur[B_STL_K0:B_STL_K1], prob, True, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        gst_all[B_STL_K0:B_STL_K1] = gst_w
        g_all = np.concatenate([gc_all, gs_all, gk_all, gst_all], axis=-1)  # (K, n_g)
        better = g_all > g_peak
        if np.any(better):
            kk, jj = np.nonzero(better)
            g_peak[kk, jj] = g_all[kk, jj]
            s_peak[kk, jj] = tau1
            x_peak[kk, jj] = x_cur[kk]

    # Align propagated x_end quaternion hemisphere to X[1:] so defects NEVER flip +/-q!
    x_end = x_cur.copy()
    x_end[..., 6:10] = quat_align_hemisphere(X[1:, :, 6:10], x_end[..., 6:10])

    # Batched decoupled dynamics Jacobians (25 perturbations vectorized over K*M)
    n_pert = B_NS + 2 * B_NU_I
    Xp = np.broadcast_to(X[:-1][None], (n_pert, K, M, B_NS)).copy()
    U0p = np.broadcast_to(U[:-1][None], (n_pert, K, M, B_NU_I)).copy()
    U1p = np.broadcast_to(U[1:][None], (n_pert, K, M, B_NU_I)).copy()
    for j in range(B_NS):
        Xp[j, ..., j] += eps
    for j in range(B_NU_I):
        U0p[B_NS + j, ..., j] += eps
        U1p[B_NS + B_NU_I + j, ..., j] += eps

    xc = _b_rk4_step_all(
        Xp.reshape(n_pert * K * M, B_NS),
        U0p.reshape(n_pert * K * M, B_NU_I),
        U1p.reshape(n_pert * K * M, B_NU_I),
        dt,
        n_sub=n_sub,
    ).reshape(n_pert, K, M, B_NS)
    # Match sign of xc quaternions to x_end!
    xc[..., 6:10] = quat_align_hemisphere(x_end[None, ..., 6:10], xc[..., 6:10])

    A_mat = np.moveaxis((xc[:B_NS] - x_end[None]) / eps, 0, -1)                  # (K, M, 13, 13)
    B_mat = np.moveaxis((xc[B_NS : B_NS + B_NU_I] - x_end[None]) / eps, 0, -1)   # (K, M, 13, 6)
    C_mat = np.moveaxis((xc[B_NS + B_NU_I :] - x_end[None]) / eps, 0, -1)        # (K, M, 13, 6)

    # Vectorized nodal constraint evaluation across ALL N nodes
    gc_n, gs_n, gk_n, _ = _b_eval_constraints_frame(
        X, prob, False, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
    )
    gst_n = np.full((B_N, M), -1.0, dtype=np.float64)
    _, _, _, gst_nw = _b_eval_constraints_frame(
        X[B_STL_K0 : B_STL_K1 + 1], prob, True, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
    )
    gst_n[B_STL_K0 : B_STL_K1 + 1] = gst_nw
    g_node = np.concatenate([gc_n, gs_n, gk_n, gst_n], axis=-1)

    return x_end, A_mat, B_mat, C_mat, g_node, g_peak, s_peak, x_peak


def _b_single_g_grad(
    xm: np.ndarray,
    prob: SwarmProblem,
    g_idx: int,
    in_win: bool,
    c: float,
    beacon_branch: Optional[np.ndarray],
    koz_branch: Optional[np.ndarray],
    pair_list: List[Tuple[int, int]],
) -> List[Tuple[int, np.ndarray]]:
    """Fast exact analytical gradient for a single constraint g_idx (zero xm.copy / FD!)."""
    M = prob.M
    n_pairs = len(pair_list)
    if g_idx < n_pairs:
        i, j = pair_list[g_idx]
        diff = xm[i, 0:3] - xm[j, 0:3]
        dist = math.sqrt(float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]) + 1e-12)
        inv = -1.0 / (dist * prob.d_min)
        gi = np.zeros(B_NS, dtype=np.float64)
        gj = np.zeros(B_NS, dtype=np.float64)
        gi[0] = diff[0] * inv; gi[1] = diff[1] * inv; gi[2] = diff[2] * inv
        gj[0] = -gi[0]; gj[1] = -gi[1]; gj[2] = -gi[2]
        return [(i, gi), (j, gj)]

    rem = g_idx - n_pairs
    grp = rem // M
    i = rem % M
    ri = xm[i, 0:3]
    qi = xm[i, 6:10]
    qn = math.sqrt(float(qi[0]*qi[0] + qi[1]*qi[1] + qi[2]*qi[2] + qi[3]*qi[3]) + 1e-24)
    w, x, y, z = qi[0] / qn, qi[1] / qn, qi[2] / qn, qi[3] / qn
    grad = np.zeros(B_NS, dtype=np.float64)

    def _proj_q_grad(dq_unit: np.ndarray):
        # Chain rule through q_unit = q / ||q||
        dot = float(dq_unit[0]*w + dq_unit[1]*x + dq_unit[2]*y + dq_unit[3]*z)
        grad[6] = (dq_unit[0] - dot * w) / qn
        grad[7] = (dq_unit[1] - dot * x) / qn
        grad[8] = (dq_unit[2] - dot * y) / qn
        grad[9] = (dq_unit[3] - dot * z) / qn

    if grp == 0:
        # Sun keep-out: g = bx(q_unit) . sun_dir - cos_sun_ko + m
        sx, sy, sz = float(prob.sun_dir[0]), float(prob.sun_dir[1]), float(prob.sun_dir[2])
        # bx = [1 - 2(y^2+z^2), 2(xy+wz), 2(xz-wy)]
        dq = np.array([
            2.0 * sy * z - 2.0 * sz * y,
            2.0 * sy * y + 2.0 * sz * z,
            -4.0 * sx * y + 2.0 * sy * x - 2.0 * sz * w,
            -4.0 * sx * z + 2.0 * sy * w + 2.0 * sz * x,
        ], dtype=np.float64)
        _proj_q_grad(dq)
        return [(i, grad)]

    if grp == 1:
        # Central KOZ sphere or slab-gated lateral branch
        dr = ri - prob.koz_c
        R = prob.koz_R
        if koz_branch is not None and koz_branch[i] != 0:
            kb = float(koz_branch[i])
            nx, ny = float(prob.koz_n[i, 0]), float(prob.koz_n[i, 1])
            tx, ty = float(prob.koz_t[i, 0]), float(prob.koz_t[i, 1])
            m_use = B_CT_MARGIN
            abs_z = abs(float(dr[2]))
            sgz = 1.0 if dr[2] >= 0.0 else -1.0
            dot_t = float(dr[0] * tx + dr[1] * ty)
            sgt = 1.0 if dot_t >= 0.0 else -1.0
            pz = (R + m_use - abs_z) / R
            pal = (R + m_use - abs(dot_t)) / R
            proj = float(dr[0] * nx + dr[1] * ny)
            side = (R + m_use - kb * proj) / R
            cc = max(c, 0.02)
            # smin(smin(pz, pal), side)
            m1 = min(pz, pal)
            e1a = math.exp(max(-60.0, -(pz - m1) / cc))
            e1b = math.exp(max(-60.0, -(pal - m1) / cc))
            s1 = e1a + e1b
            t1 = m1 - cc * math.log(s1)
            w_pz, w_pal = e1a / s1, e1b / s1
            m2 = min(t1, side)
            e2a = math.exp(max(-60.0, -(t1 - m2) / cc))
            e2b = math.exp(max(-60.0, -(side - m2) / cc))
            s2 = e2a + e2b
            w_t1, w_sd = e2a / s2, e2b / s2
            grad[0] = (w_t1 * w_pal * (-sgt * tx) + w_sd * (-kb * nx)) / R
            grad[1] = (w_t1 * w_pal * (-sgt * ty) + w_sd * (-kb * ny)) / R
            grad[2] = (w_t1 * w_pz * (-sgz)) / R
        else:
            dist = math.sqrt(float(dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2]) + 1e-12)
            inv = -1.0 / (dist * R)
            grad[0] = dr[0] * inv; grad[1] = dr[1] * inv; grad[2] = dr[2] * inv
        return [(i, grad)]

    # grp == 2: STL Beacon A OR Beacon B
    if not in_win:
        return [(i, grad)]
    bzx = 2.0 * (x * z + w * y)
    bzy = 2.0 * (y * z - w * x)
    bzz = 1.0 - 2.0 * (x * x + y * y)
    bz = np.array([bzx, bzy, bzz], dtype=np.float64)

    def _beacon_g_and_grad(b_pos: np.ndarray):
        dv = b_pos - ri
        d = math.sqrt(float(dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2]) + 1e-10)
        l = dv / d
        dot_bl = float(bz[0]*l[0] + bz[1]*l[1] + bz[2]*l[2])
        gval = (prob.cos_beacon - dot_bl) + B_CT_MARGIN
        # d(-bz.l)/dr = + (bz - (bz.l) l) / d
        gr = (bz - dot_bl * l) / d
        # d(-bz.l)/dq_unit = -l^T (dbz/dq_unit)
        lx, ly, lz = float(l[0]), float(l[1]), float(l[2])
        # bz = [2(xz+wy), 2(yz-wx), 1 - 2(x^2+y^2)]
        dq = np.array([
            -(2.0 * lx * y - 2.0 * ly * x),
            -(2.0 * lx * z - 2.0 * ly * w - 4.0 * lz * x),
            -(2.0 * lx * w + 2.0 * ly * z - 4.0 * lz * y),
            -(2.0 * lx * x + 2.0 * ly * y),
        ], dtype=np.float64)
        return gval, gr, dq

    if beacon_branch is not None:
        _, gr, dq = _beacon_g_and_grad(prob.beacon_A if beacon_branch[i] >= 0 else prob.beacon_B)
        grad[0:3] = gr
        _proj_q_grad(dq)
    else:
        ga, gra, dqa = _beacon_g_and_grad(prob.beacon_A)
        gb, grb, dqb = _beacon_g_and_grad(prob.beacon_B)
        m = min(ga, gb)
        ea = math.exp(max(-60.0, -(ga - m) / c))
        eb = math.exp(max(-60.0, -(gb - m) / c))
        s = ea + eb
        wa, wb = ea / s, eb / s
        grad[0:3] = wa * gra + wb * grb
        _proj_q_grad(wa * dqa + wb * dqb)
    return [(i, grad)]


# ---------------------------------------------------------------------------
# Precomputed Vectorized Sparse Template (eliminates the +690 ms add_scalar bottleneck!)
# ---------------------------------------------------------------------------
@dataclass
class _SwarmTemplate:
    M: int
    nx_tot: int
    nu_tot: int
    n_vk: int
    off_X: int
    off_U: int
    off_V: int
    off_tv: int
    off_sn: int
    # Static equality blocks (X[0]=x0, X[-1]=xf, I on X[k+1], -I on V[k])
    eq_r_static: np.ndarray
    eq_c_static: np.ndarray
    eq_v_static: np.ndarray
    eq_nrows: int
    # Precomputed block index templates for -A_mat (K,M,13,13), -B_mat, -C_mat
    dyn_r0: np.ndarray  # (K*M,)
    dyn_x0: np.ndarray
    dyn_u0: np.ndarray
    dyn_u1: np.ndarray
    # Static linear inequality template: |V| <= tv  and  box TR matrix (rows fixed, only h changes!)
    lin_r_static: np.ndarray
    lin_c_static: np.ndarray
    lin_v_static: np.ndarray
    lin_n_static: int
    tr_x_cols: np.ndarray
    tr_u_cols: np.ndarray
    tr_dx_scale: np.ndarray
    tr_du_scale: np.ndarray
    # Static SOC template
    soc_base_r: np.ndarray
    soc_base_c: np.ndarray
    soc_base_v: np.ndarray
    soc_base_h: np.ndarray
    soc_dims: List[int]
    soc_nrows: int
    pair_list: List[Tuple[int, int]]


_TMPL_CACHE: Dict[int, _SwarmTemplate] = {}


def _get_template(M: int) -> _SwarmTemplate:
    if M in _TMPL_CACHE:
        return _TMPL_CACHE[M]
    N = B_N
    K = N - 1
    nx_tot = M * B_NS
    nu_tot = M * B_NU_I
    n_vk = K * nx_tot
    off_X = 0
    off_U = N * nx_tot
    off_V = off_U + N * nu_tot
    off_tv = off_V + n_vk
    off_sn = off_tv + n_vk

    # Static equality structure
    eq_r = []
    eq_c = []
    eq_v = []
    # X[0] == x0
    i0 = np.arange(nx_tot, dtype=np.int32)
    eq_r.append(i0); eq_c.append(off_X + i0); eq_v.append(np.ones(nx_tot))
    # X[-1] == xf
    eq_r.append(nx_tot + i0); eq_c.append(off_X + (N - 1) * nx_tot + i0); eq_v.append(np.ones(nx_tot))
    # Dynamics rows: row_base = 2*nx_tot + (k*M + i)*B_NS
    km = np.arange(K * M, dtype=np.int32)
    dyn_r0 = 2 * nx_tot + km * B_NS
    k_arr = km // M
    i_arr = km % M
    dyn_x0 = off_X + (k_arr * M + i_arr) * B_NS
    dyn_x1 = off_X + ((k_arr + 1) * M + i_arr) * B_NS
    dyn_u0 = off_U + (k_arr * M + i_arr) * B_NU_I
    dyn_u1 = off_U + ((k_arr + 1) * M + i_arr) * B_NU_I
    # +I on X[k+1], -I on V[k]
    d_idx = np.arange(B_NS, dtype=np.int32)
    rr_id = (dyn_r0[:, None] + d_idx[None, :]).ravel()
    cc_x1 = (dyn_x1[:, None] + d_idx[None, :]).ravel()
    cc_v = (off_V + km[:, None] * B_NS + d_idx[None, :]).ravel()
    eq_r.append(rr_id); eq_c.append(cc_x1); eq_v.append(np.ones(rr_id.size))
    eq_r.append(rr_id); eq_c.append(cc_v); eq_v.append(-np.ones(rr_id.size))

    # Static linear inequality structure:
    #   [0 .. n_vk): V - tv <= 0
    #   [n_vk .. 2*n_vk): -V - tv <= 0
    #   [2*n_vk ..): TR box on X[1:-1] (+/-) and U[0:] (+/-)
    lin_r = []
    lin_c = []
    lin_v = []
    iv = np.arange(n_vk, dtype=np.int32)
    lin_r.extend([iv, iv, n_vk + iv, n_vk + iv])
    lin_c.extend([off_V + iv, off_tv + iv, off_V + iv, off_tv + iv])
    lin_v.extend([np.ones(n_vk), -np.ones(n_vk), -np.ones(n_vk), -np.ones(n_vk)])
    r_cur = 2 * n_vk

    tr_x_cols = np.arange(off_X + nx_tot, off_X + (N - 1) * nx_tot, dtype=np.int32)
    ntx = tr_x_cols.size
    rx = r_cur + np.arange(ntx, dtype=np.int32)
    lin_r.extend([rx, ntx + rx])
    lin_c.extend([tr_x_cols, tr_x_cols])
    lin_v.extend([np.ones(ntx), -np.ones(ntx)])
    r_cur += 2 * ntx
    tr_dx_scale = np.tile(_X_SC, (N - 2) * M)

    tr_u_cols = np.arange(off_U, off_U + N * nu_tot, dtype=np.int32)
    ntu = tr_u_cols.size
    ru = r_cur + np.arange(ntu, dtype=np.int32)
    lin_r.extend([ru, ntu + ru])
    lin_c.extend([tr_u_cols, tr_u_cols])
    lin_v.extend([np.ones(ntu), -np.ones(ntu)])
    r_cur += 2 * ntu
    tr_du_scale = np.tile(_U_SC, N * M)

    # Static SOC structure (relative offsets before slack shifts? We put sig_a, sig_t right after slacks;
    # here store relative marker -1/-2 for sig_a / sig_t indices, shifted in 1 vectorized op!)
    sr = []
    sc = []
    sv = []
    sh = []
    soc_dims: List[int] = []
    rs = 0
    for k in range(N):
        for i in range(M):
            ub = off_U + (k * M + i) * B_NU_I
            sa_tag = -(1 + k * M + i)           # resolved to off_sa + k*M + i
            st_tag = -(1 + N * M + k * M + i)   # resolved to off_st + k*M + i
            # ||a|| <= sig_a
            sr.extend([rs, rs + 1, rs + 2, rs + 3])
            sc.extend([sa_tag, ub, ub + 1, ub + 2])
            sv.extend([-1.0, -1.0, -1.0, -1.0])
            sh.extend([0.0, 0.0, 0.0, 0.0])
            soc_dims.append(4); rs += 4
            # ||a|| <= B_A_MAX
            sr.extend([rs + 1, rs + 2, rs + 3])
            sc.extend([ub, ub + 1, ub + 2])
            sv.extend([-1.0, -1.0, -1.0])
            sh.extend([B_A_MAX, 0.0, 0.0, 0.0])
            soc_dims.append(4); rs += 4
            # ||tau|| <= sig_t
            sr.extend([rs, rs + 1, rs + 2, rs + 3])
            sc.extend([st_tag, ub + 3, ub + 4, ub + 5])
            sv.extend([-1.0, -1.0, -1.0, -1.0])
            sh.extend([0.0, 0.0, 0.0, 0.0])
            soc_dims.append(4); rs += 4
            # ||tau|| <= B_TAU_MAX
            sr.extend([rs + 1, rs + 2, rs + 3])
            sc.extend([ub + 3, ub + 4, ub + 5])
            sv.extend([-1.0, -1.0, -1.0])
            sh.extend([B_TAU_MAX, 0.0, 0.0, 0.0])
            soc_dims.append(4); rs += 4
            if 0 < k < N - 1:
                xb = off_X + (k * M + i) * B_NS
                sr.extend([rs + 1, rs + 2, rs + 3])
                sc.extend([xb + 10, xb + 11, xb + 12])
                sv.extend([-1.0, -1.0, -1.0])
                sh.extend([B_W_MAX, 0.0, 0.0, 0.0])
                soc_dims.append(4); rs += 4

    tmpl = _SwarmTemplate(
        M=M, nx_tot=nx_tot, nu_tot=nu_tot, n_vk=n_vk,
        off_X=off_X, off_U=off_U, off_V=off_V, off_tv=off_tv, off_sn=off_sn,
        eq_r_static=np.concatenate(eq_r), eq_c_static=np.concatenate(eq_c), eq_v_static=np.concatenate(eq_v),
        eq_nrows=2 * nx_tot + n_vk,
        dyn_r0=dyn_r0, dyn_x0=dyn_x0, dyn_u0=dyn_u0, dyn_u1=dyn_u1,
        lin_r_static=np.concatenate(lin_r), lin_c_static=np.concatenate(lin_c), lin_v_static=np.concatenate(lin_v),
        lin_n_static=r_cur,
        tr_x_cols=tr_x_cols, tr_u_cols=tr_u_cols,
        tr_dx_scale=tr_dx_scale, tr_du_scale=tr_du_scale,
        soc_base_r=np.array(sr, dtype=np.int32),
        soc_base_c=np.array(sc, dtype=np.int32),
        soc_base_v=np.array(sv, dtype=np.float64),
        soc_base_h=np.array(sh, dtype=np.float64),
        soc_dims=soc_dims,
        soc_nrows=rs,
        pair_list=[(i, j) for i in range(M) for j in range(i + 1, M)],
    )
    _TMPL_CACHE[M] = tmpl
    return tmpl


def swarm_solve_subproblem(
    X: np.ndarray,
    U: np.ndarray,
    prob: SwarmProblem,
    lin_data,
    c: float,
    beacon_branch: Optional[np.ndarray],
    koz_branch: Optional[np.ndarray],
    r_tr: float,
    w_dyn: float,
    w_ct: float,
) -> Tuple[Optional[Tuple], float, float]:
    """
    Returns (sol_tuple_or_None, t_build_ms, t_qoco_ms).
    Uses precomputed vectorized templates (ZERO Python add_scalar triple loops!).
    """
    tb0 = time.perf_counter()
    x_end, A_mat, B_mat, C_mat, g_node, g_peak, s_peak, x_peak = lin_data
    M = prob.M
    tmpl = _get_template(M)
    N = B_N
    K = N - 1
    dt = prob.T / K
    n_pairs = len(tmpl.pair_list)
    n_g = n_pairs + 3 * M

    # Vectorized active-constraint detection
    node_mask = g_node[1:-1] > -0.35  # (N-2, n_g)
    if B_STL_K0 > 1:
        node_mask[: B_STL_K0 - 1, n_pairs + 2 * M :] = False
    if B_STL_K1 < N - 2:
        node_mask[B_STL_K1:, n_pairs + 2 * M :] = False
    ak_n, ag_n = np.nonzero(node_mask)
    ak_n = ak_n + 1  # shift back to 1..N-2
    n_an = int(ak_n.size)

    pk_mask = g_peak > -0.04
    pk_mask[:B_STL_K0, n_pairs + 2 * M :] = False
    pk_mask[B_STL_K1:, n_pairs + 2 * M :] = False
    ak_p, ag_p = np.nonzero(pk_mask)
    n_ap = int(ak_p.size)

    off_sp = tmpl.off_sn + n_an
    off_sa = off_sp + n_ap
    off_st = off_sa + N * M
    n_var = off_st + N * M

    # Objective vector
    c_obj = np.zeros(n_var, dtype=np.float64)
    w_trap = np.ones(N, dtype=np.float64)
    w_trap[0] = 0.5
    w_trap[-1] = 0.5
    c_obj[off_sa:off_st] = np.repeat(dt * w_trap, M)
    c_obj[off_st:n_var] = np.repeat(0.12 * dt * w_trap, M)
    c_obj[tmpl.off_tv : tmpl.off_sn] = w_dyn
    c_obj[tmpl.off_sn : off_sp] = w_ct
    c_obj[off_sp:off_sa] = w_ct * 1.25

    # Vectorized equality matrix assembly (-A, -B, -C blocks!)
    KM = K * M
    rx_i = np.arange(B_NS, dtype=np.int32)
    cx_j = np.arange(B_NS, dtype=np.int32)
    cu_j = np.arange(B_NU_I, dtype=np.int32)

    r_A = (tmpl.dyn_r0[:, None, None] + rx_i[None, :, None] + np.zeros((1, 1, B_NS), dtype=np.int32)).ravel()
    c_A = (tmpl.dyn_x0[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cx_j[None, None, :]).ravel()
    v_A = (-A_mat).ravel()

    r_B = (tmpl.dyn_r0[:, None, None] + rx_i[None, :, None] + np.zeros((1, 1, B_NU_I), dtype=np.int32)).ravel()
    c_B = (tmpl.dyn_u0[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cu_j[None, None, :]).ravel()
    v_B = (-B_mat).ravel()

    c_C = (tmpl.dyn_u1[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cu_j[None, None, :]).ravel()
    v_C = (-C_mat).ravel()

    eq_r = np.concatenate([tmpl.eq_r_static, r_A, r_B, r_B])
    eq_c = np.concatenate([tmpl.eq_c_static, c_A, c_B, c_C])
    eq_v = np.concatenate([tmpl.eq_v_static, v_A, v_B, v_C])
    A_eq = sp.csc_matrix((eq_v, (eq_r, eq_c)), shape=(tmpl.eq_nrows, n_var), dtype=np.float64)

    # Vectorized RHS for equalities
    rhs_dyn = (
        x_end.reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", A_mat, X[:-1]).reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", B_mat, U[:-1]).reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", C_mat, U[1:]).reshape(KM, B_NS)
    ).ravel()
    # Align terminal quaternion hemisphere to X[-2] so q <-> -q never creates a 2.0 wrap-around defect!
    xf_signed = prob.xf.copy()
    xf_signed[:, 6:10] = quat_align_hemisphere(X[-2, :, 6:10], xf_signed[:, 6:10])
    b_eq = np.concatenate([prob.x0.ravel(), xf_signed.ravel(), rhs_dyn])

    # Linear inequalities: static + slacks >= 0 + active nodal + active peak
    lin_r_parts = [tmpl.lin_r_static]
    lin_c_parts = [tmpl.lin_c_static]
    lin_v_parts = [tmpl.lin_v_static]

    x_int_flat = X[1:-1].ravel()
    u_all_flat = U.ravel()
    dx_b = r_tr * tmpl.tr_dx_scale
    du_b = r_tr * tmpl.tr_du_scale
    h_parts = [
        np.zeros(2 * tmpl.n_vk, dtype=np.float64),
        x_int_flat + dx_b,
        -x_int_flat + dx_b,
        u_all_flat + du_b,
        -u_all_flat + du_b,
    ]
    r_lin = tmpl.lin_n_static

    n_slacks = n_an + n_ap
    if n_slacks > 0:
        is_s = np.arange(n_slacks, dtype=np.int32)
        lin_r_parts.append(r_lin + is_s)
        lin_c_parts.append(tmpl.off_sn + is_s)
        lin_v_parts.append(-np.ones(n_slacks, dtype=np.float64))
        h_parts.append(np.zeros(n_slacks, dtype=np.float64))
        r_lin += n_slacks

    act_r = []
    act_c = []
    act_v = []
    act_h = []
    for a_i in range(n_an):
        k = int(ak_n[a_i])
        gi = int(ag_n[a_i])
        in_win = (B_STL_K0 <= k <= B_STL_K1)
        grads = _b_single_g_grad(X[k], prob, gi, in_win, c, beacon_branch, koz_branch, tmpl.pair_list)
        rhs = -float(g_node[k, gi])
        for sc_i, gvec in grads:
            nz = np.flatnonzero(np.abs(gvec) > 1e-13)
            if nz.size:
                base = tmpl.off_X + (k * M + sc_i) * B_NS
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32))
                act_c.append(base + nz.astype(np.int32))
                act_v.append(gvec[nz])
                rhs += float(gvec @ X[k, sc_i])
        act_r.append(np.array([r_lin], dtype=np.int32))
        act_c.append(np.array([tmpl.off_sn + a_i], dtype=np.int32))
        act_v.append(np.array([-1.0]))
        act_h.append(rhs)
        r_lin += 1

    for a_i in range(n_ap):
        k = int(ak_p[a_i])
        gi = int(ag_p[a_i])
        in_win = (B_STL_K0 <= k < B_STL_K1)
        alpha = float(s_peak[k, gi])
        w0, w1 = 1.0 - alpha, alpha
        grads = _b_single_g_grad(x_peak[k, gi], prob, gi, in_win, c, beacon_branch, koz_branch, tmpl.pair_list)
        rhs = -float(g_peak[k, gi])
        for sc_i, gvec in grads:
            nz = np.flatnonzero(np.abs(gvec) > 1e-13)
            if nz.size:
                b0 = tmpl.off_X + (k * M + sc_i) * B_NS
                b1 = tmpl.off_X + ((k + 1) * M + sc_i) * B_NS
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32))
                act_c.append(b0 + nz.astype(np.int32))
                act_v.append(w0 * gvec[nz])
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32))
                act_c.append(b1 + nz.astype(np.int32))
                act_v.append(w1 * gvec[nz])
                rhs += float(gvec @ (w0 * X[k, sc_i] + w1 * X[k + 1, sc_i]))
        act_r.append(np.array([r_lin], dtype=np.int32))
        act_c.append(np.array([off_sp + a_i], dtype=np.int32))
        act_v.append(np.array([-1.0]))
        act_h.append(rhs)
        r_lin += 1

    if act_r:
        lin_r_parts.extend(act_r)
        lin_c_parts.extend(act_c)
        lin_v_parts.extend(act_v)
        h_parts.append(np.array(act_h, dtype=np.float64))

    G_lin = sp.csc_matrix(
        (np.concatenate(lin_v_parts), (np.concatenate(lin_r_parts), np.concatenate(lin_c_parts))),
        shape=(r_lin, n_var),
        dtype=np.float64,
    )
    h_lin = np.concatenate(h_parts)

    # Resolve SOC template negative tags -> off_sa + idx (1 vectorized op!)
    soc_c = np.where(tmpl.soc_base_c < 0, off_sa + (-tmpl.soc_base_c - 1), tmpl.soc_base_c)
    G_soc = sp.csc_matrix((tmpl.soc_base_v, (tmpl.soc_base_r, soc_c)), shape=(tmpl.soc_nrows, n_var), dtype=np.float64)
    t_build_ms = (time.perf_counter() - tb0) * 1000.0

    tq0 = time.perf_counter()
    ok, z, _, ipm_it, status = _solve_conic_raw(
        n_var, c_obj, A_eq, b_eq, G_lin, h_lin, G_soc, tmpl.soc_base_h, tmpl.soc_dims, PRIMARY_SOLVER
    )
    t_qoco_ms = (time.perf_counter() - tq0) * 1000.0
    if not ok:
        return None, t_build_ms, t_qoco_ms

    Xn = z[tmpl.off_X : tmpl.off_U].reshape(N, M, B_NS)
    Un = z[tmpl.off_U : tmpl.off_V].reshape(N, M, B_NU_I)
    Xn[..., 6:10] = quat_norm_batch(Xn[..., 6:10])
    # Keep hemisphere continuous relative to reference X
    Xn[..., 6:10] = quat_align_hemisphere(X[..., 6:10], Xn[..., 6:10])
    V_new = z[tmpl.off_V : tmpl.off_tv]
    sn_new = z[tmpl.off_sn : off_sp] if n_an > 0 else np.zeros(0)
    sp_new = z[off_sp:off_sa] if n_ap > 0 else np.zeros(0)
    v_l1 = float(np.sum(np.abs(V_new)))
    s_l1 = float(np.sum(np.maximum(0.0, sn_new)) + np.sum(np.maximum(0.0, sp_new)))
    return (Xn, Un, v_l1, s_l1, ipm_it, status), t_build_ms, t_qoco_ms


# ---------------------------------------------------------------------------
# Independent DOP853 Verification (rtol=1e-9, atol=1e-11, >=2001 points)
# ---------------------------------------------------------------------------
def swarm_verify_dop853(X: np.ndarray, U: np.ndarray, prob: SwarmProblem, n_dense: int = 2001) -> Dict[str, Any]:
    M = prob.M
    dt = prob.T / (B_N - 1)
    t_eval = np.linspace(0.0, prob.T, max(2001, n_dense))
    t1 = B_STL_K0 * dt
    t2 = B_STL_K1 * dt

    def u_foh(t: float) -> np.ndarray:
        if t <= 0.0:
            return U[0]
        if t >= prob.T:
            return U[-1]
        idx = min(B_N - 2, int(t / dt))
        alpha = (t - idx * dt) / dt
        return (1.0 - alpha) * U[idx] + alpha * U[idx + 1]

    def ode(t: float, y: np.ndarray) -> np.ndarray:
        return _b_f_batch(y.reshape(M, B_NS), u_foh(t)).reshape(-1)

    sol = solve_ivp(ode, (0.0, prob.T), prob.x0.reshape(-1).copy(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success or sol.y.shape[1] != t_eval.size:
        return {"ok": False, "max_ct_viol": float("inf"), "ct_viol_flag": True, "term_err": float("inf")}

    Xt = sol.y.T.reshape(t_eval.size, M, B_NS)
    Xt[..., 6:10] = quat_norm_batch(Xt[..., 6:10])
    gc, gs, gk, _ = _b_eval_constraints_frame(Xt, prob, in_stl_window=False, c=1e-4, margin=0.0, exact=True)
    win_mask = (t_eval >= t1 - 1e-9) & (t_eval <= t2 + 1e-9)
    _, _, _, gst_w = _b_eval_constraints_frame(Xt[win_mask], prob, in_stl_window=True, c=1e-4, margin=0.0, exact=True)
    max_ct = float(max(
        np.max(np.maximum(0.0, gc)),
        np.max(np.maximum(0.0, gs)),
        np.max(np.maximum(0.0, gk)),
        np.max(np.maximum(0.0, gst_w)),
    ))
    pos_err = float(np.max(np.linalg.norm(Xt[-1, :, 0:3] - prob.xf[:, 0:3], axis=1)))
    vel_err = float(np.max(np.linalg.norm(Xt[-1, :, 3:6] - prob.xf[:, 3:6], axis=1)))
    att_err = float(max(quat_angle_err(Xt[-1, i, 6:10], prob.xf[i, 6:10]) for i in range(M)))
    w_err = float(np.max(np.linalg.norm(Xt[-1, :, 10:13] - prob.xf[:, 10:13], axis=1)))
    term_err = max(pos_err, vel_err, att_err, w_err)
    a_mag = np.linalg.norm(U[:, :, 0:3], axis=-1)
    fuel = float(dt * np.sum(0.5 * (a_mag[:-1] + a_mag[1:])))
    return {
        "ok": True, "max_ct_viol": max_ct, "ct_viol_flag": bool(max_ct > 1e-4),
        "pos_err": pos_err, "vel_err": vel_err, "att_err": att_err, "w_err": w_err,
        "term_err": term_err, "fuel": fuel,
    }


# ---------------------------------------------------------------------------
# Geometric Inits, Branch Detection & Perturbation
# ---------------------------------------------------------------------------
def swarm_geom_init(prob: SwarmProblem, mode: int) -> Tuple[np.ndarray, np.ndarray]:
    M = prob.M
    s = np.linspace(0.0, 1.0, B_N)
    bump = np.sin(math.pi * s)
    X = np.zeros((B_N, M, B_NS), dtype=np.float64)
    U = np.zeros((B_N, M, B_NU_I), dtype=np.float64)
    dt = prob.T / (B_N - 1)

    for i in range(M):
        r0 = prob.x0[i, 0:3]
        rf = prob.xf[i, 0:3]
        r = (1.0 - s[:, None]) * r0[None, :] + s[:, None] * rf[None, :]
        n_perp = prob.koz_n[i]
        side_sgn = 1.0 if (i % 2 == 0) else -1.0
        z_sgn = 1.0 if (i % 2 == 0) else -1.0
        beacon_choice = 1 if (i % 2 == 0) else -1

        if mode == 0:
            pass
        elif mode == 1:
            r[:, 0:2] += (1.35 * bump)[:, None] * n_perp[None, :]
            beacon_choice = 1
        elif mode == 2:
            r[:, 0:2] -= (1.35 * bump)[:, None] * n_perp[None, :]
            beacon_choice = -1
        elif mode == 3:
            r[:, 0:2] += (1.15 * side_sgn * bump)[:, None] * n_perp[None, :]
            r[:, 2] += 0.95 * z_sgn * bump
            beacon_choice = 1 if (i < M // 2) else -1
        elif mode == 4:
            r[:, 0:2] -= (1.25 * side_sgn * bump)[:, None] * n_perp[None, :]
            r[:, 2] -= 0.95 * z_sgn * bump
            beacon_choice = -1 if (i < M // 2) else 1
        elif mode == 5:
            th0, thf = math.atan2(r0[1], r0[0]), math.atan2(rf[1], rf[0])
            th = th0 + s * ((thf - th0) % (2.0 * math.pi))
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.35 * bump
            r[:, 0], r[:, 1] = rad * np.cos(th), rad * np.sin(th)
            r[:, 2] += 0.5 * z_sgn * bump
            beacon_choice = 1 if i % 2 == 0 else -1
        elif mode == 6:
            th0, thf = math.atan2(r0[1], r0[0]), math.atan2(rf[1], rf[0])
            th = th0 - s * ((th0 - thf) % (2.0 * math.pi))
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.35 * bump
            r[:, 0], r[:, 1] = rad * np.cos(th), rad * np.sin(th)
            r[:, 2] -= 0.5 * z_sgn * bump
            beacon_choice = -1 if i % 2 == 0 else 1
        else:
            rng = np.random.default_rng(prob.seed * 100 + mode * 17 + i)
            r[:, 0:2] += (rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8) * bump)[:, None] * n_perp[None, :]
            r[:, 2] += rng.uniform(-1.3, 1.3) * bump
            beacon_choice = int(rng.choice([-1, 1]))

        r[0], r[-1] = r0, rf
        v = np.gradient(r, dt, axis=0)
        v[0], v[-1] = prob.x0[i, 3:6], prob.xf[i, 3:6]

        r_mid = r[B_N // 2]
        b_tgt = prob.beacon_A if beacon_choice > 0 else prob.beacon_B
        q_mid = _quat_align_z(b_tgt - r_mid, prob.sun_dir)
        s1 = np.linspace(0.0, 1.0, B_N // 2 + 1)
        q1 = quat_slerp(prob.x0[i, 6:10], q_mid, s1)
        q2 = quat_slerp(q_mid, prob.xf[i, 6:10], s1)
        q = quat_align_traj(np.concatenate([q1, q2[1:]], axis=0))
        q[-1] = quat_align_hemisphere(q[-2], prob.xf[i, 6:10])
        X[:, i, 0:3], X[:, i, 3:6], X[:, i, 6:10] = r, v, q
    return X, U


def swarm_detect_branches(X: np.ndarray, prob: SwarmProblem) -> Tuple[np.ndarray, np.ndarray]:
    """Return (beacon_branch [+1 A / -1 B], koz_branch [+1 / -1 / 0 if far from KOZ slab])."""
    M = prob.M
    b_branch = np.ones(M, dtype=np.int32)
    k_branch = np.zeros(M, dtype=np.int32)
    for i in range(M):
        r_w = X[B_STL_K0 : B_STL_K1 + 1, i, 0:3]
        q_w = quat_norm_batch(X[B_STL_K0 : B_STL_K1 + 1, i, 6:10])
        bz = quat_rot_vec(q_w, np.array([0.0, 0.0, 1.0]))
        la = prob.beacon_A - r_w
        lb = prob.beacon_B - r_w
        la /= np.maximum(np.linalg.norm(la, axis=-1, keepdims=True), 1e-10)
        lb /= np.maximum(np.linalg.norm(lb, axis=-1, keepdims=True), 1e-10)
        b_branch[i] = 1 if float(np.mean(np.sum(bz * la, axis=-1))) >= float(np.mean(np.sum(bz * lb, axis=-1))) else -1

        # Detect KOZ bypass side relative to koz_n[i]
        ri = X[:, i, 0:3]
        idx = int(np.argmin(np.linalg.norm(ri - prob.koz_c, axis=1)))
        dxy = ri[idx, 0:2] - prob.koz_c[0:2]
        proj = float(np.dot(dxy, prob.koz_n[i]))
        dist_xy = float(np.linalg.norm(dxy))
        if dist_xy < prob.koz_R * 2.2:
            k_branch[i] = 1 if proj >= 0.0 else -1
    return b_branch, k_branch


def make_wrong_branch(b_ref: np.ndarray, k_ref: np.ndarray, prob: SwarmProblem, X_ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Flip the most-active KOZ bypass branch (inside the sphere slab!) + 1 beacon."""
    b_bad = b_ref.copy()
    k_bad = k_ref.copy()
    b_bad[0] = -b_bad[0]
    active_k = np.flatnonzero(k_ref != 0)
    if X_ref is not None and active_k.size > 0:
        # Sort active spacecraft by minimum Euclidean distance to KOZ center (most active first!)
        dists = [(float(np.min(np.linalg.norm(X_ref[:, i, 0:3] - prob.koz_c, axis=1))), int(i)) for i in active_k]
        dists.sort()
        for _, idx in dists[:2]:
            k_bad[idx] = -k_ref[idx]
    elif active_k.size > 0:
        for idx in active_k[:2]:
            k_bad[idx] = -k_ref[idx]
    else:
        d_min_sc = [float(np.linalg.norm(0.5 * (prob.x0[i, :3] + prob.xf[i, :3]) - prob.koz_c)) for i in range(prob.M)]
        k_bad[int(np.argmin(d_min_sc))] = 1
    return b_bad, k_bad


def swarm_perturb_warmstart(
    X_ref: np.ndarray,
    U_ref: np.ndarray,
    prob: SwarmProblem,
    sigma: float,
    cross_boundary: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    M = prob.M
    X = X_ref.copy()
    U = U_ref.copy()
    x_floor = np.array([0.8, 0.8, 0.8, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2])
    u_floor = np.array([0.12, 0.12, 0.12, 0.06, 0.06, 0.06])
    s_x = np.maximum(np.std(X_ref, axis=(0, 1)), x_floor)
    s_u = np.maximum(np.std(U_ref, axis=(0, 1)), u_floor)

    nx_n = rng.normal(0.0, sigma, size=(B_N - 2, M, B_NS)) * s_x[None, None, :]
    nx_n[..., 6:10] = 0.0
    X[1:-1] += nx_n
    rv = rng.normal(0.0, sigma * 0.70, size=(B_N - 2, M, 3))
    X[1:-1, :, 6:10] = quat_norm_batch(quat_mul(X[1:-1, :, 6:10], quat_from_rotvec(rv)))
    U += rng.normal(0.0, sigma, size=U.shape) * s_u[None, None, :]

    if cross_boundary:
        i = int(rng.integers(0, M))
        b_ref, _ = swarm_detect_branches(X_ref, prob)
        other_b = prob.beacon_B if b_ref[i] > 0 else prob.beacon_A
        s = np.linspace(0.0, 1.0, B_N)
        bump = np.exp(-((s - 0.5) / 0.16) ** 2)
        bump[0] = bump[-1] = 0.0
        r_mid = X_ref[B_N // 2, i, 0:3]
        X[:, i, 0:3] += (1.35 * bump)[:, None] * (prob.koz_c - r_mid)[None, :]
        q_other = _quat_align_z(other_b - r_mid, prob.sun_dir)
        for k in range(B_STL_K0, B_STL_K1 + 1):
            X[k, i, 6:10] = quat_align_hemisphere(X[k - 1, i, 6:10], q_other)

    X[0] = prob.x0.copy()
    X[-1] = prob.xf.copy()
    X[:, :, 6:10] = quat_align_traj(X[:, :, 6:10])
    return X, U


# ---------------------------------------------------------------------------
# 6. Main CT-SCvx Runner (with component timers + calibrated OOD detector)
# ---------------------------------------------------------------------------
def _should_abort_ood(v_hist: List[float], s_hist: List[float], det_cfg: Optional[Dict[str, float]]) -> bool:
    if det_cfg is None:
        return False
    it = len(v_hist)
    if it == 1:
        return (v_hist[0] > det_cfg["tau_v1"]) or (s_hist[0] > det_cfg["tau_s1"])
    if it == 2:
        if v_hist[1] > det_cfg["tau_v2"] and v_hist[1] > det_cfg["rho"] * max(v_hist[0], 1e-6):
            return True
        if s_hist[1] > det_cfg["tau_s2"]:
            return True
    return False


def swarm_run_ct_scvx(
    prob: SwarmProblem,
    X_init: np.ndarray,
    U_init: np.ndarray,
    c_schedule: List[float],
    beacon_branch: Optional[np.ndarray] = None,
    koz_branch: Optional[np.ndarray] = None,
    max_iters: int = 30,
    time_budget_s: float = 10.0,
    ood_cfg: Optional[Dict[str, float]] = None,
    record_iter12: bool = False,
    align_quat: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X = X_init.copy()
    U = U_init.copy()
    X[..., 6:10] = quat_norm_batch(X[..., 6:10])
    X[0] = prob.x0.copy()
    xf_s = prob.xf.copy()
    if align_quat:
        X[:-1, :, 6:10] = quat_align_traj(X[:-1, :, 6:10])
        xf_s[:, 6:10] = quat_align_hemisphere(X[-2, :, 6:10], xf_s[:, 6:10])
    X[-1] = xf_s

    r_tr = 1.2
    w_dyn = 35.0
    w_ct = 95.0
    c_final = float(c_schedule[-1])
    dt = prob.T / (B_N - 1)
    n_sub = 6

    t_lin_ms = 0.0
    t_build_ms = 0.0
    t_qoco_ms = 0.0
    v_hist: List[float] = []
    s_hist: List[float] = []

    def _merit(Xc: np.ndarray, Uc: np.ndarray, c_val: float):
        xe = _b_rk4_step_all(Xc[:-1], Uc[:-1], Uc[1:], dt, n_sub=n_sub)
        if align_quat:
            xe[..., 6:10] = quat_align_hemisphere(Xc[1:, :, 6:10], xe[..., 6:10])
        dyn_def = float(np.sum(np.abs(xe - Xc[1:])))
        gc, gs, gk, _ = _b_eval_constraints_frame(
            Xc[1:-1], prob, False, c_val, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        _, _, _, gst = _b_eval_constraints_frame(
            Xc[B_STL_K0 : B_STL_K1 + 1], prob, True, c_val, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        nod_viol = float(
            np.sum(np.maximum(0.0, gc)) + np.sum(np.maximum(0.0, gs))
            + np.sum(np.maximum(0.0, gk)) + np.sum(np.maximum(0.0, gst))
        )
        a_mag = np.linalg.norm(Uc[..., 0:3], axis=-1)
        fuel = float(dt * np.sum(0.5 * (a_mag[:-1] + a_mag[1:])))
        return fuel + w_dyn * dyn_def + w_ct * nod_viol, dyn_def, nod_viol, fuel

    converged = False
    aborted_ood = False
    iters_done = 0
    ipm_total = 0
    last_def = float("inf")
    last_nv = float("inf")
    c_idx = 0

    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        c_cur = float(c_schedule[min(c_idx, len(c_schedule) - 1)])
        tl0 = time.perf_counter()
        lin_data = _b_linearize_all(X, U, prob, c_cur, beacon_branch, koz_branch, n_sub=n_sub)
        t_lin_ms += (time.perf_counter() - tl0) * 1000.0

        res, tb, tq = swarm_solve_subproblem(X, U, prob, lin_data, c_cur, beacon_branch, koz_branch, r_tr, w_dyn, w_ct)
        t_build_ms += tb
        t_qoco_ms += tq
        iters_done = it
        if res is None:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break
            continue
        Xn, Un, v_l1, s_l1, ipm_it, _ = res
        ipm_total += ipm_it
        if it <= 2:
            v_hist.append(v_l1)
            s_hist.append(s_l1)
            if ood_cfg is not None and _should_abort_ood(v_hist, s_hist, ood_cfg):
                aborted_ood = True
                break
            if record_iter12 and it == 2:
                break

        J_old, dyn_old, nv_old, _ = _merit(X, U, c_cur)
        J_new, dyn_new, nv_new, _ = _merit(Xn, Un, c_cur)
        d_step = float(max(np.max(np.abs(Xn - X)), np.max(np.abs(Un - U))))

        accepted = (J_new <= J_old + 1e-4) or (dyn_new + nv_new < 0.78 * (dyn_old + nv_old))
        if accepted:
            X, U = Xn, Un
            last_def, last_nv = dyn_new, nv_new
            if c_idx < len(c_schedule) - 1:
                if (dyn_new < 0.35 and nv_new < 0.25) or it >= c_idx + 2:
                    c_idx += 1
            if J_new < J_old - 1e-4:
                r_tr = min(2.0, r_tr * 1.3)
            if c_cur <= c_final * 1.01 and dyn_new < 6e-3 and nv_new < 2e-3 and d_step < 0.14:
                # Forward-only check (NO Jacobians!) with strict 0.0 margin so DOP853 passes cleanly
                if _b_forward_peak_check(X, U, prob, c_final, n_sub=12) < 5e-5:
                    converged = True
                    break
        else:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break

        if it in (7, 13, 18) and (last_def > 1e-2 or nv_old > 5e-3):
            w_dyn = min(200.0, w_dyn * 1.45)
            w_ct = min(550.0, w_ct * 1.45)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ver = None
    if converged:
        ver = swarm_verify_dop853(X, U, prob)
        if not ver["ok"] or ver["term_err"] > 3e-2:
            converged = False
    return {
        "converged": converged,
        "aborted_ood": aborted_ood,
        "elapsed_ms": elapsed_ms,
        "t_lin_ms": t_lin_ms,
        "t_build_ms": t_build_ms,
        "t_qoco_ms": t_qoco_ms,
        "iters": iters_done,
        "ipm_iters": ipm_total,
        "last_def": last_def,
        "last_nv": last_nv,
        "v_hist": v_hist,
        "s_hist": s_hist,
        "X": X,
        "U": U,
        "verify": ver,
    }


# ---------------------------------------------------------------------------
# 7. Workers for Parallel Reference & V0 (par-4)
# ---------------------------------------------------------------------------
def _worker_ref_raw(args: Tuple[int, int, bool]) -> Dict[str, Any]:
    """Used for Part 1 generator diagnostic (both before & after quat fix)."""
    seed, M, align_bc = args
    prob = _raw_generate_swarm(seed, forced_M=M, align_quat_bc=align_bc)
    bc_ok, bc_reason = check_bc_feasibility(prob)
    t0 = time.perf_counter()
    best = None
    last_res = None
    for mode in range(6):
        rem = 14.0 - (time.perf_counter() - t0)
        if rem <= 0.4:
            break
        Xi, Ui = swarm_geom_init(prob, mode)
        res = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=30, time_budget_s=min(6.0, rem), align_quat=align_bc)
        last_res = res
        if res["converged"] and res["verify"] is not None and not res["verify"]["ct_viol_flag"]:
            best = res
            break
    if best is not None:
        return {"seed": seed, "M": M, "solved": True, "reason": "ok", "bc_ok": bc_ok, "bc_reason": bc_reason}
    if not bc_ok:
        reason = bc_reason
    else:
        # Check if failure was purely quaternion double-cover sign flip
        if last_res is not None:
            xe = _b_rk4_step_all(last_res["X"][:-1], last_res["U"][:-1], last_res["U"][1:], prob.T / (B_N - 1), n_sub=6)
            pos_d = float(np.sum(np.abs(xe[..., :3] - last_res["X"][1:, :, :3])))
            q_d = float(np.sum(np.abs(xe[..., 6:10] - last_res["X"][1:, :, 6:10])))
            if pos_d < 0.05 and q_d > 0.5:
                reason = "quat_double_cover_flip"
            else:
                reason = "solver_timeout_or_iter"
        else:
            reason = "solver_timeout_or_iter"
    return {"seed": seed, "M": M, "solved": False, "reason": reason, "bc_ok": bc_ok, "bc_reason": bc_reason}


def _worker_ref_valid(args: Tuple[int, int]) -> Dict[str, Any]:
    seed, M = args
    prob = generate_swarm_problem(seed, forced_M=M)
    t0 = time.perf_counter()
    best = None
    best_fuel = float("inf")
    for mode in range(8):
        rem = 16.0 - (time.perf_counter() - t0)
        if rem <= 0.4:
            break
        Xi, Ui = swarm_geom_init(prob, mode)
        res = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=32, time_budget_s=min(6.5, rem))
        if res["converged"] and res["verify"] is not None and not res["verify"]["ct_viol_flag"]:
            f = res["verify"]["fuel"]
            if f < best_fuel:
                best_fuel = f
                best = res
            if mode >= 1 and best is not None and (time.perf_counter() - t0) > 3.5:
                break
    b_br, k_br = swarm_detect_branches(best["X"], prob) if best is not None else (None, None)
    return {
        "seed": seed, "M": M, "solved": best is not None,
        "fuel": best_fuel if best is not None else None,
        "X": best["X"] if best is not None else None,
        "U": best["U"] if best is not None else None,
        "beacon_branch": b_br, "koz_branch": k_br,
        "max_ct_viol": best["verify"]["max_ct_viol"] if best is not None else None,
    }


def _worker_v0_single(args: Tuple[int, int, int]) -> Dict[str, Any]:
    seed, M, mode = args
    prob = generate_swarm_problem(seed, forced_M=M)
    tg = time.perf_counter()
    Xi, Ui = swarm_geom_init(prob, mode)
    gen_ms = (time.perf_counter() - tg) * 1000.0
    res = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=30, time_budget_s=8.0)
    return {
        "mode": mode, "converged": res["converged"],
        "elapsed_ms": gen_ms + res["elapsed_ms"],
        "t_lin_ms": res["t_lin_ms"], "t_build_ms": res["t_build_ms"], "t_qoco_ms": res["t_qoco_ms"],
        "iters": res["iters"],
        "fuel": res["verify"]["fuel"] if res["verify"] is not None else None,
        "ct_viol_flag": res["verify"]["ct_viol_flag"] if res["verify"] is not None else False,
        "max_ct_viol": res["verify"]["max_ct_viol"] if res["verify"] is not None else None,
    }


# ---------------------------------------------------------------------------
# 8. Statistics Helpers (Wilson 95% CI, Exact Paired McNemar Test)
# ---------------------------------------------------------------------------
def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def exact_mcnemar(a_conv: List[bool], b_conv: List[bool]) -> Dict[str, Any]:
    """Paired exact two-sided McNemar test comparing A vs B on identical problems."""
    b_cnt = sum(1 for a, b in zip(a_conv, b_conv) if a and not b)  # A wins
    c_cnt = sum(1 for a, b in zip(a_conv, b_conv) if b and not a)  # B wins
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        pval = 1.0
    else:
        pval = float(min(1.0, 2.0 * binom.cdf(min(b_cnt, c_cnt), n_disc, 0.5)))
    return {"b_wins": b_cnt, "c_losses": c_cnt, "n_discordant": n_disc, "p_value": round(pval, 6)}


def summarize(recs: List[Dict[str, Any]], ref_fuels: Dict[int, float]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0, "n_conv": 0, "conv_pct": 0.0, "ci95": [0.0, 0.0], "med_ms": 0.0,
                "p90_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "med_iters": 0.0, "fuel_gap_pct": 0.0,
                "ct_viol_pct": 0.0, "max_ct_viol": 0.0, "t_lin_ms": 0.0, "t_build_ms": 0.0,
                "t_qoco_ms": 0.0, "t_fallback_ms": 0.0}
    conv = [r for r in recs if r["converged"]]
    times = [r["elapsed_ms"] for r in recs]
    iters = [r["iters"] for r in recs]
    fgaps = [100.0 * (r["fuel"] - ref_fuels[r["seed"]]) / ref_fuels[r["seed"]]
             for r in conv if r.get("fuel") is not None and ref_fuels.get(r["seed"], 0) > 1e-6]
    viols = [r["max_ct_viol"] for r in conv if r.get("max_ct_viol") is not None]
    ct_flags = sum(1 for r in conv if r.get("ct_viol_flag"))
    lo, hi = wilson_ci95(len(conv), n)
    return {
        "n": n, "n_conv": len(conv), "conv_pct": round(100.0 * len(conv) / n, 2), "ci95": [lo, hi],
        "med_ms": round(float(np.median(times)), 2),
        "p90_ms": round(float(np.percentile(times, 90)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "med_iters": round(float(np.median(iters)), 2),
        "fuel_gap_pct": round(float(np.median(fgaps)) if fgaps else float("nan"), 3),
        "ct_viol_pct": round(100.0 * ct_flags / len(conv), 2) if conv else 0.0,
        "max_ct_viol": float(f"{(max(viols) if viols else 0.0):.3e}"),
        "t_lin_ms": round(float(np.median([r.get("t_lin_ms", 0.0) for r in recs])), 2),
        "t_build_ms": round(float(np.median([r.get("t_build_ms", 0.0) for r in recs])), 2),
        "t_qoco_ms": round(float(np.median([r.get("t_qoco_ms", 0.0) for r in recs])), 2),
        "t_fallback_ms": round(float(np.mean([r.get("t_fallback_ms", 0.0) for r in recs])), 2),
    }


def _save_json(path: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 9. OOD Detector Calibration (separate 20-problem set)
# ---------------------------------------------------------------------------
def calibrate_ood_detector(cal_refs: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    true_feats = []
    wrong_feats = []
    for ref in cal_refs:
        prob = generate_swarm_problem(ref["seed"], forced_M=ref["M"])
        rng = np.random.default_rng(ref["seed"] * 97 + 150)
        Xp, Up = swarm_perturb_warmstart(ref["X"], ref["U"], prob, 0.15, False, rng)
        bt, kt = ref["beacon_branch"], ref["koz_branch"]
        bw, kw = make_wrong_branch(bt, kt, prob, X_ref=ref["X"])
        rt = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP["R0"], beacon_branch=bt, koz_branch=kt, max_iters=3, record_iter12=True)
        rw = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP["R0"], beacon_branch=bw, koz_branch=kw, max_iters=3, record_iter12=True)
        if len(rt["v_hist"]) >= 1:
            true_feats.append((rt["v_hist"][0], rt["v_hist"][1] if len(rt["v_hist"]) > 1 else 0.0,
                               rt["s_hist"][0], rt["s_hist"][1] if len(rt["s_hist"]) > 1 else 0.0))
        if len(rw["v_hist"]) >= 1:
            wrong_feats.append((rw["v_hist"][0], rw["v_hist"][1] if len(rw["v_hist"]) > 1 else 0.0,
                                rw["s_hist"][0], rw["s_hist"][1] if len(rw["s_hist"]) > 1 else 0.0))

    tf = np.array(true_feats) if true_feats else np.zeros((1, 4))
    wf = np.array(wrong_feats) if wrong_feats else np.zeros((1, 4))

    # Deterministic threshold selection: pick high-margin percentiles above TRUE branch max
    # ensuring false_abort <= 5% and maximizing OOD early-detect!
    best_cfg = None
    best_score = (-1.0, -1.0)
    cand_v1 = np.unique(np.concatenate([np.outer(np.maximum(np.quantile(tf[:, 0], [0.95, 1.0]), 0.15), [1.3, 1.8, 2.5]).ravel(), [0.35, 0.50, 0.80, 1.20, 2.0, 4.0]]))
    cand_s1 = np.unique(np.concatenate([np.outer(np.maximum(np.quantile(tf[:, 2], [0.95, 1.0]), 0.25), [1.3, 1.8, 2.5]).ravel(), [0.40, 0.80, 1.50, 3.0, 6.0]]))
    for tv1 in cand_v1:
        for ts1 in cand_s1:
            tv2 = float(max(tv1 * 0.5, 0.20))
            ts2 = float(max(ts1 * 0.5, 0.30))
            cfg = {"tau_v1": float(tv1), "tau_s1": float(ts1), "tau_v2": tv2, "tau_s2": ts2, "rho": 0.45}
            fa = sum(1 for row in tf if _should_abort_ood([row[0], row[1]], [row[2], row[3]], cfg)) / max(1, len(tf))
            det = sum(1 for row in wf if _should_abort_ood([row[0], row[1]], [row[2], row[3]], cfg)) / max(1, len(wf))
            if fa <= 0.05:
                sc = (det, -fa)
                if sc > best_score:
                    best_score = sc
                    best_cfg = (cfg, det, fa)

    if best_cfg is None:
        cfg = {"tau_v1": 5.0, "tau_s1": 8.0, "tau_v2": 2.5, "tau_s2": 4.0, "rho": 0.45}
        fa = sum(1 for row in tf if _should_abort_ood([row[0], row[1]], [row[2], row[3]], cfg)) / max(1, len(tf))
        det = sum(1 for row in wf if _should_abort_ood([row[0], row[1]], [row[2], row[3]], cfg)) / max(1, len(wf))
    else:
        cfg, det, fa = best_cfg

    stats = {
        "n_true": len(true_feats),
        "n_wrong": len(wrong_feats),
        "true_v1_med_max": [round(float(np.median(tf[:, 0])), 4), round(float(np.max(tf[:, 0])), 4)],
        "true_s1_med_max": [round(float(np.median(tf[:, 2])), 4), round(float(np.max(tf[:, 2])), 4)],
        "wrong_v1_min_med": [round(float(np.min(wf[:, 0])), 4), round(float(np.median(wf[:, 0])), 4)],
        "wrong_s1_min_med": [round(float(np.min(wf[:, 2])), 4), round(float(np.median(wf[:, 2])), 4)],
        "cal_detect_pct": round(100.0 * det, 2),
        "cal_false_abort_pct": round(100.0 * fa, 2),
        "thresholds": {k: round(v, 4) for k, v in cfg.items()},
    }
    return cfg, stats


# ---------------------------------------------------------------------------
# 10. Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Gate-0B Swarm Diagnostic")
    parser.add_argument("--smoke", action="store_true", help="Fast 3-problem smoke test (M=4,5,6)")
    parser.add_argument("--per-m", type=int, default=60, help="Solved problems per M in {4,5,6}")
    parser.add_argument("--diag-per-m", type=int, default=20, help="Diagnostic problems per M")
    parser.add_argument("--cal-n", type=int, default=20, help="OOD calibration problems")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    args = parser.parse_args()

    if args.smoke:
        per_m, diag_per_m, cal_n, workers = 1, 1, 3, 1
        out_path = args.out or "gate0b_smoke_results.json"
    else:
        per_m, diag_per_m, cal_n = args.per_m, args.diag_per_m, args.cal_n
        workers = min(args.workers, max(1, os.cpu_count() or 1))
        out_path = args.out or ("/kaggle/working/gate0b_results.json" if os.path.exists("/kaggle/working") else "gate0b_results.json")

    sys_info = get_system_info()
    print("=== Gate-0B Swarm Diagnostic (M in {4,5,6}, 0% NN Training) ===", flush=True)
    print(f"OS: {sys_info['os']} | Python: {sys_info['python']}", flush=True)
    print(f"CPU: {sys_info['cpu_model']} ({sys_info['cpu_count']} cores) | RAM: {sys_info['ram_gb']} GB", flush=True)
    print(f"Primary solver: {sys_info['primary_solver']} | Dual warm-start: False", flush=True)
    print(f"Packages: {json.dumps(sys_info['packages'])}", flush=True)

    # Warm up templates for M=4,5,6 (excluded from all timings)
    for m in (4, 5, 6):
        pw = generate_swarm_problem(99000 + m, forced_M=m)
        Xw, Uw = swarm_geom_init(pw, 0)
        _b_linearize_all(Xw, Uw, pw, 0.004, None, None, n_sub=4)
        _get_template(m)

    payload: Dict[str, Any] = {
        "system": sys_info,
        "config": {
            "smoke": args.smoke, "per_m": per_m, "n_total": 3 * per_m,
            "B_N": B_N, "B_CT_MARGIN": B_CT_MARGIN,
            "homotopy_classes": HOMOTOPY_CLASSES,
            "dop853_rtol": 1e-9, "dop853_atol": 1e-11, "dop853_min_points": 2001,
        },
        "generator_diagnostic": None,
        "ood_calibration": None,
        "solve_rates": {},
        "by_M": {},
        "overall": {},
        "class_dist": {},
        "mcnemar": {},
        "verdict": None,
    }

    # --- Part 1: Generator Failure Diagnostic (before quat fix vs after quat fix) ---
    print(f"\n[Part 1] Running generator failure diagnostic ({diag_per_m} per M, before & after quat-hemisphere fix)...", flush=True)
    diag_args_before = [(10000 + m * 100 + i, m, False) for m in (4, 5, 6) for i in range(diag_per_m)]
    diag_args_after = [(10000 + m * 100 + i, m, True) for m in (4, 5, 6) for i in range(diag_per_m)]

    def _run_diag(dargs):
        if workers > 1 and len(dargs) > 3:
            with cf.ProcessPoolExecutor(max_workers=workers) as ex:
                return list(ex.map(_worker_ref_raw, dargs))
        return [_worker_ref_raw(a) for a in dargs]

    res_before = _run_diag(diag_args_before)
    res_after = _run_diag(diag_args_after)

    def _tally(rr):
        t: Dict[str, int] = {}
        for r in rr:
            t[r["reason"]] = t.get(r["reason"], 0) + 1
        by_m = {str(m): {"solved": sum(1 for r in rr if r["M"] == m and r["solved"]),
                         "n": sum(1 for r in rr if r["M"] == m)} for m in (4, 5, 6)}
        return {"total_solved": sum(1 for r in rr if r["solved"]), "total": len(rr), "reasons": t, "by_M": by_m}

    diag_summary = {"before_quat_fix": _tally(res_before), "after_quat_fix": _tally(res_after)}
    payload["generator_diagnostic"] = diag_summary
    print(f"[Part 1] Before fix: {diag_summary['before_quat_fix']}", flush=True)
    print(f"[Part 1] After fix:  {diag_summary['after_quat_fix']}", flush=True)
    _save_json(out_path, payload)

    # --- Part 2: Generate OOD Calibration Set (separate seeds) ---
    print(f"\n[Part 2] Generating separate OOD calibration set (target n={cal_n})...", flush=True)
    cal_refs: List[Dict[str, Any]] = []
    cal_seed = 80000
    while len(cal_refs) < cal_n and cal_seed < 80200:
        batch_args = [(cal_seed + j, (4, 5, 6)[(cal_seed + j) % 3]) for j in range(min(8, cal_n - len(cal_refs) + 2))]
        cal_seed += len(batch_args)
        if workers > 1 and len(batch_args) > 2:
            with cf.ProcessPoolExecutor(max_workers=workers) as ex:
                got = list(ex.map(_worker_ref_valid, batch_args))
        else:
            got = [_worker_ref_valid(a) for a in batch_args]
        for r in got:
            if r["solved"] and len(cal_refs) < cal_n:
                cal_refs.append(r)

    ood_cfg, ood_stats = calibrate_ood_detector(cal_refs)
    payload["ood_calibration"] = ood_stats
    print(f"[Part 2] OOD calibration: {json.dumps(ood_stats)}", flush=True)
    _save_json(out_path, payload)

    # --- Part 3: Balanced Evaluation across M=4, 5, 6 (60 solved each -> n=180) ---
    all_v0_seq, all_v0_par = [], []
    all_v1, all_v2, all_v3, all_v23 = [], [], [], []
    all_ref_fuels: Dict[int, float] = {}
    v2_cls_dist = {k: 0 for k in HOMOTOPY_CLASSES}
    v23_cls_dist = {k: 0 for k in HOMOTOPY_CLASSES}
    v3_ood_det = v3_ood_tot = v3_fa = v3_true_tot = 0
    v23_ood_det = v23_ood_tot = v23_fa = v23_true_tot = 0

    pool = cf.ProcessPoolExecutor(max_workers=4) if (workers >= 2 and per_m >= 2) else None
    try:
        for M in (4, 5, 6):
            tm0 = time.perf_counter()
            print(f"\n[M={M}] Collecting {per_m} solved offline references...", flush=True)
            solved_m: List[Dict[str, Any]] = []
            attempted = 0
            solved_actual = 0
            seed_cursor = 20000 + M * 10000
            max_attempts = max(12, int(per_m * 2.5))
            while len(solved_m) < per_m and attempted < max_attempts:
                need = per_m - len(solved_m)
                chunk = min(max(4, need), max_attempts - attempted, 16)
                b_args = [(seed_cursor + j, M) for j in range(chunk)]
                seed_cursor += chunk
                attempted += chunk
                if workers > 1 and chunk >= 2:
                    with cf.ProcessPoolExecutor(max_workers=workers) as ex_ref:
                        got = list(ex_ref.map(_worker_ref_valid, b_args))
                else:
                    got = [_worker_ref_valid(a) for a in b_args]
                for r in got:
                    if r["solved"]:
                        solved_actual += 1
                        if len(solved_m) < per_m:
                            solved_m.append(r)

            sr_pct = round(100.0 * solved_actual / max(1, attempted), 2)
            payload["solve_rates"][str(M)] = {"solved": solved_actual, "kept": len(solved_m), "attempted": attempted, "solve_rate_pct": sr_pct}
            print(f"[M={M}] Offline ref: {solved_actual}/{attempted} solved ({sr_pct}%, kept {len(solved_m)}) in {time.perf_counter() - tm0:.1f}s", flush=True)

            if pool is not None and solved_m:
                list(pool.map(_worker_v0_single, [(solved_m[0]["seed"], M, 0)] * 4))

            n_m = len(solved_m)
            rng_m = np.random.default_rng(50000 + M)
            n_cross_m = max(1, int(round(0.15 * n_m))) if n_m >= 4 else 0
            n_ood_m = max(1, int(round(0.10 * n_m))) if n_m >= 5 else 0
            cross_set = set(rng_m.choice(n_m, size=n_cross_m, replace=False).tolist()) if n_cross_m else set()
            ood_set = set(rng_m.choice(n_m, size=n_ood_m, replace=False).tolist()) if n_ood_m else set()

            mv0_s, mv0_p, mv1, mv2, mv3, mv23 = [], [], [], [], [], []
            m_ref_fuels = {r["seed"]: r["fuel"] for r in solved_m}
            all_ref_fuels.update(m_ref_fuels)

            for idx, ref in enumerate(solved_m):
                seed = ref["seed"]
                prob = generate_swarm_problem(seed, forced_M=M)
                Xr, Ur = ref["X"], ref["U"]
                b_ref, k_ref = ref["beacon_branch"], ref["koz_branch"]

                # --- V0 (seq) ---
                t0 = time.perf_counter()
                s_conv, s_it, s_fuel, s_ctf, s_mct = False, 0, None, False, None
                s_tl = s_tb = s_tq = 0.0
                for mode in range(4):
                    Xi, Ui = swarm_geom_init(prob, mode)
                    r0 = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=30, time_budget_s=8.0)
                    s_it += r0["iters"]
                    s_tl += r0["t_lin_ms"]; s_tb += r0["t_build_ms"]; s_tq += r0["t_qoco_ms"]
                    if r0["converged"] and r0["verify"] is not None:
                        s_conv, s_fuel = True, r0["verify"]["fuel"]
                        s_ctf, s_mct = r0["verify"]["ct_viol_flag"], r0["verify"]["max_ct_viol"]
                        if not s_ctf:
                            break
                mv0_s.append({
                    "seed": seed, "M": M, "converged": s_conv,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                    "t_lin_ms": s_tl, "t_build_ms": s_tb, "t_qoco_ms": s_tq, "t_fallback_ms": 0.0,
                    "iters": s_it, "fuel": s_fuel, "ct_viol_flag": s_ctf, "max_ct_viol": s_mct,
                })

                # --- V0 (par-4) ---
                if pool is not None:
                    tp0 = time.perf_counter()
                    futs = [pool.submit(_worker_v0_single, (seed, M, mode)) for mode in range(4)]
                    first_ok, first_t = None, None
                    for fut in cf.as_completed(futs):
                        rp = fut.result()
                        now_ms = (time.perf_counter() - tp0) * 1000.0
                        if rp["converged"] and not rp["ct_viol_flag"] and first_ok is None:
                            first_ok, first_t = rp, now_ms
                    all_ms = (time.perf_counter() - tp0) * 1000.0
                    if first_ok is not None:
                        mv0_p.append({
                            "seed": seed, "M": M, "converged": True, "elapsed_ms": first_t,
                            "t_lin_ms": first_ok["t_lin_ms"], "t_build_ms": first_ok["t_build_ms"],
                            "t_qoco_ms": first_ok["t_qoco_ms"], "t_fallback_ms": 0.0,
                            "iters": first_ok["iters"], "fuel": first_ok["fuel"],
                            "ct_viol_flag": False, "max_ct_viol": first_ok["max_ct_viol"],
                        })
                    else:
                        mv0_p.append({
                            "seed": seed, "M": M, "converged": False, "elapsed_ms": all_ms,
                            "t_lin_ms": 0.0, "t_build_ms": 0.0, "t_qoco_ms": 0.0, "t_fallback_ms": 0.0,
                            "iters": 30, "fuel": None, "ct_viol_flag": False, "max_ct_viol": None,
                        })
                else:
                    mv0_p.append(mv0_s[-1])

                # --- Shared 15% noisy warm-start (15% boundary crossing) ---
                is_cross = idx in cross_set
                is_ood = idx in ood_set
                rng_p = np.random.default_rng(seed * 47 + 150)
                Xp, Up = swarm_perturb_warmstart(Xr, Ur, prob, 0.15, is_cross, rng_p)

                # --- V1@15% (sharp R0, unpruned) ---
                r1 = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP["R0"], max_iters=30, time_budget_s=8.0)
                mv1.append({
                    "seed": seed, "M": M, "converged": r1["converged"], "elapsed_ms": r1["elapsed_ms"],
                    "t_lin_ms": r1["t_lin_ms"], "t_build_ms": r1["t_build_ms"], "t_qoco_ms": r1["t_qoco_ms"],
                    "t_fallback_ms": 0.0, "iters": r1["iters"],
                    "fuel": r1["verify"]["fuel"] if r1["verify"] is not None else None,
                    "ct_viol_flag": r1["verify"]["ct_viol_flag"] if r1["verify"] is not None else False,
                    "max_ct_viol": r1["verify"]["max_ct_viol"] if r1["verify"] is not None else None,
                })

                # --- V2@15% (oracle 4-class homotopy {R0..R3}, unpruned) ---
                best_r2, best_c2 = r1, "R0"
                # Fast oracle: test R0 first (reuse r1!), then R1/R2/R3 only to find fastest feasible class
                cand_r2 = [("R0", r1)]
                for cname in ("R1", "R2", "R3"):
                    rc = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP[cname], max_iters=30, time_budget_s=8.0)
                    cand_r2.append((cname, rc))
                feas_r2 = [(cn, rc) for cn, rc in cand_r2 if rc["converged"] and rc["verify"] is not None and not rc["verify"]["ct_viol_flag"]]
                if feas_r2:
                    best_c2, best_r2 = min(feas_r2, key=lambda pair: pair[1]["elapsed_ms"])
                else:
                    best_c2, best_r2 = min(cand_r2, key=lambda pair: pair[1]["elapsed_ms"])
                v2_cls_dist[best_c2] += 1
                mv2.append({
                    "seed": seed, "M": M, "cls": best_c2, "converged": best_r2["converged"],
                    "elapsed_ms": best_r2["elapsed_ms"],
                    "t_lin_ms": best_r2["t_lin_ms"], "t_build_ms": best_r2["t_build_ms"], "t_qoco_ms": best_r2["t_qoco_ms"],
                    "t_fallback_ms": 0.0, "iters": best_r2["iters"],
                    "fuel": best_r2["verify"]["fuel"] if best_r2["verify"] is not None else None,
                    "ct_viol_flag": best_r2["verify"]["ct_viol_flag"] if best_r2["verify"] is not None else False,
                    "max_ct_viol": best_r2["verify"]["max_ct_viol"] if best_r2["verify"] is not None else None,
                })

                # Branch pair for V3 and V23 (exact same 10% OOD set!)
                if is_ood:
                    b_use, k_use = make_wrong_branch(b_ref, k_ref, prob, X_ref=Xr)
                else:
                    b_use, k_use = b_ref, k_ref

                # --- Helper for pruned solve + calibrated early fallback ---
                def _run_with_fallback(cname: str):
                    t_s0 = time.perf_counter()
                    rp = swarm_run_ct_scvx(
                        prob, Xp, Up, _SCHED_MAP[cname],
                        beacon_branch=b_use, koz_branch=k_use,
                        max_iters=30, time_budget_s=8.0, ood_cfg=ood_cfg,
                    )
                    tl, tb, tq = rp["t_lin_ms"], rp["t_build_ms"], rp["t_qoco_ms"]
                    iters_tot = rp["iters"]
                    tfb = 0.0
                    aborted = bool(rp["aborted_ood"])
                    if aborted or (not rp["converged"]):
                        tf0 = time.perf_counter()
                        rfb = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP["R2"], max_iters=30, time_budget_s=8.0)
                        tfb = (time.perf_counter() - tf0) * 1000.0
                        tl += rfb["t_lin_ms"]; tb += rfb["t_build_ms"]; tq += rfb["t_qoco_ms"]
                        iters_tot += rfb["iters"]
                        rp_fin = rfb
                    else:
                        rp_fin = rp
                    tot_ms = (time.perf_counter() - t_s0) * 1000.0
                    return {
                        "converged": rp_fin["converged"], "aborted_ood": aborted,
                        "elapsed_ms": tot_ms, "t_lin_ms": tl, "t_build_ms": tb, "t_qoco_ms": tq,
                        "t_fallback_ms": tfb, "iters": iters_tot,
                        "fuel": rp_fin["verify"]["fuel"] if rp_fin["verify"] is not None else None,
                        "ct_viol_flag": rp_fin["verify"]["ct_viol_flag"] if rp_fin["verify"] is not None else False,
                        "max_ct_viol": rp_fin["verify"]["max_ct_viol"] if rp_fin["verify"] is not None else None,
                    }

                # --- V3@15% (active branch + R0 + calibrated early fallback) ---
                r3 = _run_with_fallback("R0")
                r3.update({"seed": seed, "M": M, "ood": is_ood})
                mv3.append(r3)
                if is_ood:
                    v3_ood_tot += 1
                    if r3["aborted_ood"]:
                        v3_ood_det += 1
                else:
                    v3_true_tot += 1
                    if r3["aborted_ood"]:
                        v3_fa += 1

                # --- V23@15% (active branch + oracle 4-class {R0..R3} + calibrated early fallback) ---
                cand_r23 = [("R0", r3)]
                for cname in ("R1", "R2", "R3"):
                    cand_r23.append((cname, _run_with_fallback(cname)))
                feas_r23 = [(cn, rc) for cn, rc in cand_r23 if rc["converged"] and not rc["ct_viol_flag"]]
                if feas_r23:
                    best_c23, best_r23 = min(feas_r23, key=lambda pair: pair[1]["elapsed_ms"])
                else:
                    best_c23, best_r23 = min(cand_r23, key=lambda pair: pair[1]["elapsed_ms"])
                v23_cls_dist[best_c23] += 1
                rec23 = dict(best_r23)
                rec23.update({"seed": seed, "M": M, "cls": best_c23, "ood": is_ood})
                mv23.append(rec23)
                if is_ood:
                    v23_ood_tot += 1
                    if rec23["aborted_ood"]:
                        v23_ood_det += 1
                else:
                    v23_true_tot += 1
                    if rec23["aborted_ood"]:
                        v23_fa += 1

                if (idx + 1) % 15 == 0 or idx == n_m - 1:
                    print(f"[M={M}] Evaluated {idx + 1}/{n_m} ({time.perf_counter() - tm0:.1f}s)", flush=True)

            # Checkpoint after each M block!
            all_v0_seq.extend(mv0_s); all_v0_par.extend(mv0_p)
            all_v1.extend(mv1); all_v2.extend(mv2); all_v3.extend(mv3); all_v23.extend(mv23)
            payload["by_M"][str(M)] = {
                "V0 (seq)": summarize(mv0_s, m_ref_fuels),
                "V0 (par-4)": summarize(mv0_p, m_ref_fuels),
                "V1@15%": summarize(mv1, m_ref_fuels),
                "V2@15%": summarize(mv2, m_ref_fuels),
                "V3@15%": summarize(mv3, m_ref_fuels),
                "V23@15%": summarize(mv23, m_ref_fuels),
            }
            _save_json(out_path, payload)
            print(f"[M={M}] Checkpoint saved -> {out_path}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # --- Overall summary, McNemar tests, OOD stats & Stage-1 Verdict ---
    overall = {
        "V0 (seq)": summarize(all_v0_seq, all_ref_fuels),
        "V0 (par-4)": summarize(all_v0_par, all_ref_fuels),
        "V1@15%": summarize(all_v1, all_ref_fuels),
        "V2@15%": summarize(all_v2, all_ref_fuels),
        "V3@15%": summarize(all_v3, all_ref_fuels),
        "V23@15%": summarize(all_v23, all_ref_fuels),
    }
    payload["overall"] = overall
    payload["class_dist"] = {"V2": v2_cls_dist, "V23": v23_cls_dist}

    c1 = [r["converged"] for r in all_v1]
    c2 = [r["converged"] for r in all_v2]
    c3 = [r["converged"] for r in all_v3]
    c23 = [r["converged"] for r in all_v23]
    mc = {
        "V2_vs_V1": exact_mcnemar(c2, c1),
        "V3_vs_V1": exact_mcnemar(c3, c1),
        "V23_vs_V1": exact_mcnemar(c23, c1),
    }
    payload["mcnemar"] = mc

    ood_summary = {
        "V3": {
            "early_detect": v3_ood_det, "ood_total": v3_ood_tot,
            "early_detect_pct": round(100.0 * v3_ood_det / max(1, v3_ood_tot), 2),
            "false_abort": v3_fa, "true_total": v3_true_tot,
            "false_abort_pct": round(100.0 * v3_fa / max(1, v3_true_tot), 2),
        },
        "V23": {
            "early_detect": v23_ood_det, "ood_total": v23_ood_tot,
            "early_detect_pct": round(100.0 * v23_ood_det / max(1, v23_ood_tot), 2),
            "false_abort": v23_fa, "true_total": v23_true_tot,
            "false_abort_pct": round(100.0 * v23_fa / max(1, v23_true_tot), 2),
        },
    }
    payload["ood_eval"] = ood_summary

    # Strict automatic STAGE-1 GO / HOLD-FIX verdict
    sr_ok = all(payload["solve_rates"][str(m)]["solve_rate_pct"] >= 75.0 for m in (4, 5, 6))
    v0s, v0p, v1s, v23s = overall["V0 (seq)"], overall["V0 (par-4)"], overall["V1@15%"], overall["V23@15%"]
    conv_ok = (v23s["conv_pct"] >= 95.0) and (mc["V23_vs_V1"]["p_value"] < 0.01) and ((v23s["conv_pct"] - v1s["conv_pct"]) >= 10.0)
    ct_ok = (v23s["ct_viol_pct"] == 0.0)
    spd_ok = (v0s["med_ms"] / max(v23s["med_ms"], 1e-6) >= 2.5) and (v23s["p95_ms"] < v0p["p95_ms"]) and (v23s["p99_ms"] <= v0p["p99_ms"])
    ood_ok = (ood_summary["V23"]["early_detect_pct"] >= 80.0) and (ood_summary["V23"]["false_abort_pct"] <= 5.0)
    failed = []
    if not sr_ok:
        failed.append("solve_rate>=75% per M")
    if not conv_ok:
        failed.append("Conv(V23)>=95% & McNemar p<0.01 & +10pp vs V1")
    if not ct_ok:
        failed.append("CTViol%(V23)==0.00%")
    if not spd_ok:
        failed.append("Med>=2.5x vs V0seq & p95<V0par4 & p99<=V0par4")
    if not ood_ok:
        failed.append("OOD early-detect>=80% & false-abort<=5%")
    verdict = {
        "status": "STAGE-1 GO" if not failed else "HOLD / FIX",
        "failed_conditions": failed,
        "checks": {
            "solve_rate_ok": sr_ok, "conv_mcnemar_ok": conv_ok,
            "ct_ok": ct_ok, "speed_tails_ok": spd_ok, "ood_ok": ood_ok,
        },
        "v23_vs_v0seq_med_speedup": round(v0s["med_ms"] / max(v23s["med_ms"], 1e-6), 3),
        "v23_vs_v1_conv_pp": round(v23s["conv_pct"] - v1s["conv_pct"], 2),
    }
    payload["verdict"] = verdict
    _save_json(out_path, payload)

    # Pretty console summary
    print(f"\n=== OVERALL TABLE (n = {len(all_v1)}, balanced 60/60/60) ===", flush=True)
    hdr = f"{'Variant':<13} {'Conv% (95% CI)':<21} {'Med':>7} {'p90':>7} {'p95':>7} {'p99':>7} {'It':>5} {'FGap%':>7} {'CTV%':>6} {'MaxCT':>9}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, s in overall.items():
        ci = f"{s['conv_pct']:.2f} [{s['ci95'][0]:.1f},{s['ci95'][1]:.1f}]"
        fg = f"{s['fuel_gap_pct']:+.2f}" if math.isfinite(s["fuel_gap_pct"]) else "n/a"
        print(f"{name:<13} {ci:<21} {s['med_ms']:>7.1f} {s['p90_ms']:>7.1f} {s['p95_ms']:>7.1f} {s['p99_ms']:>7.1f} {s['med_iters']:>5.1f} {fg:>7} {s['ct_viol_pct']:>6.2f} {s['max_ct_viol']:>9.2e}", flush=True)

    print("\n=== PROFILING (median ms; t_fallback = mean ms) ===", flush=True)
    print(f"{'Variant':<13} {'t_lin':>8} {'t_build':>8} {'t_qoco':>8} {'t_fb(avg)':>10}", flush=True)
    for name, s in overall.items():
        print(f"{name:<13} {s['t_lin_ms']:>8.1f} {s['t_build_ms']:>8.1f} {s['t_qoco_ms']:>8.1f} {s['t_fallback_ms']:>10.1f}", flush=True)

    print("\n=== PER-M BREAKDOWN (Conv% / Med ms) ===", flush=True)
    for M in ("4", "5", "6"):
        row = " | ".join(f"{k}: {v['conv_pct']:.1f}%/{v['med_ms']:.0f}ms" for k, v in payload["by_M"][M].items())
        print(f"M={M} (ref {payload['solve_rates'][M]['solve_rate_pct']}%): {row}", flush=True)

    print(f"\nClass dist V2:  {v2_cls_dist}", flush=True)
    print(f"Class dist V23: {v23_cls_dist}", flush=True)
    print(f"McNemar: {json.dumps(mc)}", flush=True)
    print(f"OOD eval: {json.dumps(ood_summary)}", flush=True)
    print(f"\n================ GATE-0B VERDICT ================", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)
    print("=================================================", flush=True)


if __name__ == "__main__":
    main()
