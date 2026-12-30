#!/usr/bin/env python3
"""
Gate-0 Kill-Test (0% Neural Network Training) for CT-STL-SCvx.

Tests whether oracle-predicted logical branches and homotopy schedules c_k
deliver genuine latency / convergence gains over:
  - V0: Strong classical multi-start CT-SCvx (4 geometric + SLERP starts, seq & par-4)
  - V1: Primal warm-start (noisy reference at 5%/15%/30%, 15% boundary-crossing) + fixed sharp c
  - V2: Primal warm-start + adaptive/oracle decreasing homotopy schedule c_k
  - V3: Primal warm-start + active branch pruning + 1-2 iter feasibility-detector fallback (10% OOD wrong branch)

Benchmarks:
  - Scenario A: 6-DoF Powered Descent Guidance (PDG) with 2 KOZs (cylinder + sphere)
                and 3 compound CT-STC constraints (200 random problems, N=25).
  - Scenario B: 6-DoF Spacecraft Swarm Reconfiguration (M in {4,5,6}, CW+J2 + attitude)
                with inter-spacecraft collision avoidance, sun keep-out cone, central KOZ,
                and disjunctive temporal STL (Beacon A OR Beacon B in [t1, t2]) (100 problems, N=21).

Anti-cheating guarantees:
  - Direct sparse conic solver (QOCO primary, Clarabel fallback) with ZERO dual warm-start.
  - Independent DOP853 verification (rtol=1e-9, atol=1e-11, >=2001 dense points) for every converged trajectory.
  - Incremental persistence to /kaggle/working/gate0_results.json after Scenario A and Scenario B.
  - Automatic verdict without threshold shifting.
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
# 0. Auto-install missing packages when running on Kaggle
# ---------------------------------------------------------------------------
def _ensure_packages() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    is_kaggle = os.path.exists("/kaggle/working")
    # Limit BLAS thread oversubscription inside ProcessPool workers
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

    if not _has("clarabel") or not _has("cvxpy"):
        if is_kaggle:
            print("[setup] Installing clarabel and cvxpy...", flush=True)
            _pip(["clarabel", "cvxpy"])

    if not _has("qoco") and is_kaggle:
        print("[setup] Attempting to install qoco...", flush=True)
        ok_q = _pip(["qoco"])
        info["qoco_pip_ok"] = ok_q
    else:
        info["qoco_pip_ok"] = _has("qoco")

    # Probe OpenSCvx availability (informational; core solver is self-contained CT-SCvx
    # for exact D-GMSR homotopy & branch-pruning control)
    if is_kaggle and not _has("openscvx"):
        print("[setup] Probing openscvx install (non-fatal)...", flush=True)
        ok_o = _pip(["openscvx"])
        info["openscvx_pip_ok"] = ok_o
    else:
        info["openscvx_pip_ok"] = _has("openscvx")

    for pkg in ("numpy", "scipy", "qoco", "clarabel", "cvxpy", "openscvx"):
        try:
            info[f"{pkg}_version"] = importlib.metadata.version(pkg)
        except Exception:
            info[f"{pkg}_version"] = None

    return info


_PKG_INFO = _ensure_packages()

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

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
    if ram_gb is None:
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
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
        "blas_threads": {
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "packages": _PKG_INFO,
        "is_kaggle": os.path.exists("/kaggle/working"),
    }


# ---------------------------------------------------------------------------
# 1. Direct Sparse Conic SOCP Solver (NO dual warm-start!)
#    min c^T z  s.t.  A_eq z = b_eq,  G_lin z <= h_lin,  ||E_j z + f_j|| <= d_j^T z + e_j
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
    """
    Solve a fresh SOCP with ZERO dual warm-start.
    SOC convention: G_soc @ z + s_soc = h_soc, s_soc in SOC(dim).
    (i.e. row 0 of block is t = h_0 - g_0^T z, rows 1..k are u = h_1 - g_1^T z, ||u||_2 <= t)
    Linear inequality convention: G_lin @ z <= h_lin  <=>  G_lin @ z + s_lin = h_lin, s_lin >= 0.
    """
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

    def _run_qoco() -> Tuple[bool, Optional[np.ndarray], float, int, str]:
        prob = _qoco_mod.QOCO()
        q_arr = np.array(soc_dims, dtype=np.int32) if soc_dims else np.zeros(0, dtype=np.int32)
        A_use = A_eq if p > 0 else None
        b_use = b_eq if p > 0 else None
        G_use = G_all if m > 0 else None
        h_use = h_all if m > 0 else None
        prob.setup(
            n, m, p,
            None,
            c.astype(np.float64, copy=False),
            A_use, b_use,
            G_use, h_use,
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

    def _run_clarabel() -> Tuple[bool, Optional[np.ndarray], float, int, str]:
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
    else:
        try:
            return _run_clarabel()
        except Exception as e:
            return False, None, float("inf"), 0, f"CB_EXC:{e}"


def cross_check_solver_with_cvxpy() -> Dict[str, Any]:
    """Sanity cross-check direct conic wrapper against CVXPY on a small SOCP."""
    c = np.array([1.2, 0.8, 0.5])
    A_eq = sp.csc_matrix(np.array([[1.0, 1.0, 0.0]]))
    b_eq = np.array([2.0])
    G_lin = sp.csc_matrix(np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))
    h_lin = np.array([0.0, 0.0])
    # ||[x0-0.5, x1-0.5]|| <= x2
    G_soc = sp.csc_matrix(np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))
    h_soc = np.array([0.0, -0.5, -0.5])
    ok, x, obj, it, st = _solve_conic_raw(3, c, A_eq, b_eq, G_lin, h_lin, G_soc, h_soc, [3], PRIMARY_SOLVER)
    out: Dict[str, Any] = {"direct_ok": ok, "direct_obj": obj, "direct_iters": it, "direct_status": st}
    if _HAS_CLARABEL and PRIMARY_SOLVER == "qoco":
        ok_cb, _, obj_cb, it_cb, st_cb = _solve_conic_raw(3, c, A_eq, b_eq, G_lin, h_lin, G_soc, h_soc, [3], "clarabel")
        out["clarabel_direct_ok"] = ok_cb
        out["clarabel_direct_obj"] = obj_cb
        out["qoco_vs_clarabel_diff"] = abs(obj - obj_cb) if ok_cb else None
    try:
        import cvxpy as cp

        xv = cp.Variable(3)
        prob = cp.Problem(
            cp.Minimize(c @ xv),
            [xv[0] + xv[1] == 2.0, xv[0] >= 0, xv[1] >= 0, cp.norm(xv[:2] - 0.5, 2) <= xv[2]],
        )
        cvx_solver = cp.CLARABEL
        try:
            if PRIMARY_SOLVER == "qoco" and "QOCO" in cp.installed_solvers():
                prob.solve(solver=cp.QOCO)
                cvx_solver = cp.QOCO
            else:
                prob.solve(solver=cp.CLARABEL)
        except Exception:
            prob.solve(solver=cp.CLARABEL)
            cvx_solver = cp.CLARABEL
        out["cvxpy_solver"] = str(cvx_solver)
        out["cvxpy_obj"] = float(prob.value)
        out["obj_diff"] = abs(obj - float(prob.value))
        out["cvxpy_match"] = bool(out["obj_diff"] < 1e-4)
    except Exception as e:
        out["cvxpy_match"] = None
        out["cvxpy_note"] = str(e)
    return out


# ---------------------------------------------------------------------------
# 2. Smooth D-GMSR / CHKS Logic Primitives (c > 0, smaller c = sharper)
# ---------------------------------------------------------------------------
def _smax(a: np.ndarray, b: np.ndarray, c: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth max (AND in violation form g<=0): returns (val, dval/da, dval/db)."""
    m = np.maximum(a, b)
    ea = np.exp(np.clip((a - m) / c, -60.0, 0.0))
    eb = np.exp(np.clip((b - m) / c, -60.0, 0.0))
    s = ea + eb
    return m + c * np.log(s), ea / s, eb / s


def _smin(a: np.ndarray, b: np.ndarray, c: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth min (OR in violation form g<=0): returns (val, dval/da, dval/db)."""
    m = np.minimum(a, b)
    ea = np.exp(np.clip(-(a - m) / c, -60.0, 0.0))
    eb = np.exp(np.clip(-(b - m) / c, -60.0, 0.0))
    s = ea + eb
    return m - c * np.log(s), ea / s, eb / s


def _simplic(p1: np.ndarray, p2: np.ndarray, q: np.ndarray, c: float):
    """
    Compound implication: (p1 > 0 AND p2 > 0) => (q <= 0).
    Logically: (p1 <= 0) OR (p2 <= 0) OR (q <= 0)  <=>  min(p1, p2, q) <= 0.
    Returns val, (dv/dp1, dv/dp2, dv/dq).
    """
    t, dt1, dt2 = _smin(p1, p2, c)
    v, dvt, dvq = _smin(t, q, c)
    return v, dvt * dt1, dvt * dt2, dvq


# ---------------------------------------------------------------------------
# 3. Quaternion Helpers (scalar-first [qw, qx, qy, qz])
# ---------------------------------------------------------------------------
def quat_norm_batch(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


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
    """Rotate body vector v into inertial frame using unit quaternion q (broadcastable)."""
    w = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: np.ndarray) -> np.ndarray:
    """SLERP from q0 to q1 at array of fractions s in [0, 1]."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = (1.0 - s[:, None]) * q0[None, :] + s[:, None] * q1[None, :]
        return quat_norm_batch(out)
    theta_0 = math.acos(dot)
    sin_t0 = math.sin(theta_0)
    w0 = np.sin((1.0 - s) * theta_0) / sin_t0
    w1 = np.sin(s * theta_0) / sin_t0
    return quat_norm_batch(w0[:, None] * q0[None, :] + w1[:, None] * q1[None, :])


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * theta
    scale = np.where(theta > 1e-8, np.sin(half) / np.maximum(theta, 1e-8), 0.5)
    return np.concatenate([np.cos(half), rv * scale], axis=-1)


def quat_angle_err(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    return np.array([math.cos(0.5 * angle), *(a * math.sin(0.5 * angle))], dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Sparse Matrix Helper (fast vectorized COO assembly)
# ---------------------------------------------------------------------------
class _SparseBuilder:
    __slots__ = ("rows", "cols", "vals")

    def __init__(self):
        self.rows: List[np.ndarray] = []
        self.cols: List[np.ndarray] = []
        self.vals: List[np.ndarray] = []

    def add_scalar(self, r: int, c: int, v: float):
        if abs(v) > 1e-14:
            self.rows.append(np.array([r], dtype=np.int32))
            self.cols.append(np.array([c], dtype=np.int32))
            self.vals.append(np.array([v], dtype=np.float64))

    def add_row_vec(self, r: int, col_start: int, vec: np.ndarray):
        nz = np.flatnonzero(np.abs(vec) > 1e-14)
        if nz.size:
            self.rows.append(np.full(nz.size, r, dtype=np.int32))
            self.cols.append((col_start + nz).astype(np.int32))
            self.vals.append(vec[nz].astype(np.float64))

    def add_block(self, r0: int, c0: int, mat: np.ndarray):
        rr, cc = np.nonzero(np.abs(mat) > 1e-14)
        if rr.size:
            self.rows.append((r0 + rr).astype(np.int32))
            self.cols.append((c0 + cc).astype(np.int32))
            self.vals.append(mat[rr, cc].astype(np.float64))

    def add_eye(self, r0: int, c0: int, k: int, scale: float = 1.0):
        idx = np.arange(k, dtype=np.int32)
        self.rows.append(r0 + idx)
        self.cols.append(c0 + idx)
        self.vals.append(np.full(k, scale, dtype=np.float64))

    def to_csc(self, nrows: int, ncols: int) -> sp.csc_matrix:
        if not self.rows:
            return sp.csc_matrix((nrows, ncols), dtype=np.float64)
        r = np.concatenate(self.rows)
        c = np.concatenate(self.cols)
        v = np.concatenate(self.vals)
        return sp.csc_matrix((v, (r, c)), shape=(nrows, ncols), dtype=np.float64)


# ===========================================================================
# 5. SCENARIO A: 6-DoF Powered Descent Guidance (PDG) with Compound Logic
# ===========================================================================
# State x (14): [m, rx, ry, rz, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz]
# Control u (6): [Tbx, Tby, Tbz, taux, tauy, tauz]
A_NX = 14
A_NU = 6
A_N = 25
A_CT_MARGIN = 0.008  # Uniform margin applied to ALL variants & ref for strict DOP853 CT <= 1e-4

A_GRAV = np.array([0.0, 0.0, -1.0])
A_INERTIA = np.array([0.22, 0.22, 0.14])
A_INV_INERTIA = 1.0 / A_INERTIA
A_R_T = np.array([0.0, 0.0, -0.20])
A_ALPHA_M = 0.045
A_M_DRY = 1.0
A_T_MIN = 0.70
A_T_MAX = 5.60
A_COS_GIMBAL = math.cos(math.radians(28.0))
A_TAU_MAX = 0.45
A_W_HARD = 2.6


@dataclass
class PDGProblem:
    seed: int
    T: float
    x0: np.ndarray
    xf: np.ndarray
    # Obstacle 1: vertical cylinder [x, y], radius R, height H, perpendicular normal n_hat
    cyl_xy: np.ndarray
    cyl_R: float
    cyl_H: float
    cyl_n: np.ndarray
    # Obstacle 2: hovering sphere [x, y, z], radius R, perpendicular normal n_hat
    sph_c: np.ndarray
    sph_R: float
    sph_n: np.ndarray
    # Compound CT-STC parameters
    h0: float
    v0: float
    cos_tilt_max: float
    cos_radar_max: float
    w_max: float
    h_st: float
    w_st: float
    sun_dir: np.ndarray
    cos_sun_ko: float  # star tracker keep-out: b_st . sun <= cos_sun_ko


def _a_f_batch(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Vectorized 6-DoF PDG dynamics for shape (..., 14), (..., 6)."""
    m = np.maximum(x[..., 0:1], 0.5)
    v = x[..., 4:7]
    q = x[..., 7:11]
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = x[..., 11:14]

    Tb = u[..., 0:3]
    tau_rcs = u[..., 3:6]
    T_mag = np.sqrt(np.sum(Tb * Tb, axis=-1, keepdims=True) + 1e-10)
    dm = -A_ALPHA_M * T_mag
    dr = v
    F_i = quat_rot_vec(qn, Tb)
    dv = F_i / m + A_GRAV

    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    dq = 0.5 * np.stack([
        -wx * qx - wy * qy - wz * qz,
        wx * qw + wz * qy - wy * qz,
        wy * qw - wz * qx + wx * qz,
        wz * qw + wy * qx - wx * qy,
    ], axis=-1)

    tau_tot = np.cross(A_R_T, Tb) + tau_rcs
    Jw = w * A_INERTIA
    dw = (tau_tot - np.cross(w, Jw)) * A_INV_INERTIA
    return np.concatenate([dm, dr, dv, dq, dw], axis=-1)


def _a_eval_constraints(
    x: np.ndarray,
    prob: PDGProblem,
    c: float,
    branches: Optional[Tuple[int, int]] = None,
    margin: float = A_CT_MARGIN,
    exact: bool = False,
) -> np.ndarray:
    """
    Evaluate 5 continuous-time constraints (<= 0 means satisfied) on batch x (..., 14):
      g0: Cylinder KOZ (disjunctive left +1 vs right -1 in cyl_n)
      g1: Sphere KOZ (disjunctive left +1 vs right -1 in sph_n)
      g2: STC1 (rz < h0 AND ||v|| > v0) => (tilt <= tilt_max AND radar LOS <= radar_max)
      g3: STC2 (rz < h0 AND ||v|| > v0) => (||w|| <= w_max)
      g4: STC3 (rz > h_st AND ||w|| < w_st) => (b_st . sun <= cos_sun_ko)
    """
    r = x[..., 1:4]
    rz = r[..., 2]
    v = x[..., 4:7]
    v_norm = np.sqrt(np.sum(v * v, axis=-1) + 1e-8)
    q = x[..., 7:11]
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = x[..., 11:14]
    w_norm = np.sqrt(np.sum(w * w, axis=-1) + 1e-8)

    # --- g0: Cylinder KOZ (gated by height rz < cyl_H AND longitudinal slab |t_along| < cyl_R) ---
    d_xy = r[..., 0:2] - prob.cyl_xy
    proj1 = np.sum(d_xy * prob.cyl_n, axis=-1)
    cyl_t = np.array([-prob.cyl_n[1], prob.cyl_n[0]])
    along1 = np.abs(np.sum(d_xy * cyl_t, axis=-1))
    p_h1 = (prob.cyl_H + margin - rz) / 0.8
    p_al1 = (prob.cyl_R + margin - along1) / prob.cyl_R
    if exact:
        rad1 = np.sqrt(np.sum(d_xy * d_xy, axis=-1) + 1e-12)
        g0 = np.where(rz < prob.cyl_H, (prob.cyl_R - rad1) / prob.cyl_R, -1.0)
    else:
        g1_p = (prob.cyl_R + margin - proj1) / prob.cyl_R
        g1_m = (prob.cyl_R + margin + proj1) / prob.cyl_R
        if branches is not None:
            g_side1 = g1_p if branches[0] > 0 else g1_m
        else:
            g_side1, _, _ = _smin(g1_p, g1_m, c)
        g0, _, _, _ = _simplic(p_h1, p_al1, g_side1, c)

    # --- g1: Sphere KOZ (gated by z-slab |z-zc| < R AND longitudinal slab |t_along| < R) ---
    d_s = r - prob.sph_c
    d_s_xy = d_s[..., 0:2]
    proj2 = np.sum(d_s_xy * prob.sph_n, axis=-1)
    sph_t = np.array([-prob.sph_n[1], prob.sph_n[0]])
    along2 = np.abs(np.sum(d_s_xy * sph_t, axis=-1))
    rad2 = np.sqrt(np.sum(d_s * d_s, axis=-1) + 1e-12)
    if exact:
        g1 = (prob.sph_R - rad2) / prob.sph_R
    else:
        g2_p = (prob.sph_R + margin - proj2) / prob.sph_R
        g2_m = (prob.sph_R + margin + proj2) / prob.sph_R
        if branches is not None:
            g_side2 = g2_p if branches[1] > 0 else g2_m
        else:
            g_side2, _, _ = _smin(g2_p, g2_m, c)
        p_z2 = (prob.sph_R + margin - np.abs(d_s[..., 2])) / prob.sph_R
        p_al2 = (prob.sph_R + margin - along2) / prob.sph_R
        g1, _, _, _ = _simplic(p_z2, p_al2, g_side2, c)

    # --- g2: STC1 (rz < h0 AND ||v|| > v0) => (tilt <= tilt_max AND radar LOS) ---
    p_alt_low = (prob.h0 - rz) / 1.0
    p_spd_hi = (v_norm - prob.v0) / 1.0
    # Body +z in inertial frame: [2(qx qz + qw qy), 2(qy qz - qw qx), 1 - 2(qx^2 + qy^2)]
    qw, qx, qy, qz = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    bz_i = np.stack([
        2.0 * (qx * qz + qw * qy),
        2.0 * (qy * qz - qw * qx),
        1.0 - 2.0 * (qx * qx + qy * qy),
    ], axis=-1)
    q_tilt = (prob.cos_tilt_max - bz_i[..., 2]) + (0.0 if exact else margin)
    # Radar boresight = -bz_i; LOS to pad (0,0,0) = -r / ||r||; dot = bz_i . r / ||r||
    r_norm = np.sqrt(np.sum(r * r, axis=-1) + 1e-6)
    los_dot = np.sum(bz_i * (r / r_norm[..., None]), axis=-1)
    q_radar = (prob.cos_radar_max - los_dot) + (0.0 if exact else margin)
    if exact:
        act1 = (rz < prob.h0) & (v_norm > prob.v0)
        g2 = np.where(act1, np.maximum(q_tilt, q_radar), -1.0)
    else:
        q_and, _, _ = _smax(q_tilt, q_radar, c)
        g2, _, _, _ = _simplic(p_alt_low, p_spd_hi, q_and, c)

    # --- g3: STC2 (rz < h0 AND ||v|| > v0) => (||w|| <= w_max) ---
    q_w = (w_norm - prob.w_max) / 1.0 + (0.0 if exact else margin)
    if exact:
        act2 = (rz < prob.h0) & (v_norm > prob.v0)
        g3 = np.where(act2, q_w, -1.0)
    else:
        g3, _, _, _ = _simplic(p_alt_low, p_spd_hi, q_w, c)

    # --- g4: STC3 (rz > h_st AND ||w|| < w_st) => (b_st . sun <= cos_sun_ko) ---
    p_alt_hi = (rz - prob.h_st) / 1.0
    p_w_low = (prob.w_st - w_norm) / 1.0
    # Star-tracker boresight = body +x axis rotated into inertial frame
    bx_i = np.stack([
        1.0 - 2.0 * (qy * qy + qz * qz),
        2.0 * (qx * qy + qw * qz),
        2.0 * (qx * qz - qw * qy),
    ], axis=-1)
    sun_dot = np.sum(bx_i * prob.sun_dir, axis=-1)
    q_sun = (sun_dot - prob.cos_sun_ko) + (0.0 if exact else margin)
    if exact:
        act3 = (rz > prob.h_st) & (w_norm < prob.w_st)
        g4 = np.where(act3, q_sun, -1.0)
    else:
        g4, _, _, _ = _simplic(p_alt_hi, p_w_low, q_sun, c)

    return np.stack([g0, g1, g2, g3, g4], axis=-1)


def _a_propagate_intervals(
    X: np.ndarray,
    U: np.ndarray,
    prob: PDGProblem,
    c: float,
    branches: Optional[Tuple[int, int]],
    n_sub: int = 8,
    margin: float = A_CT_MARGIN,
):
    """Vectorized FOH RK4 propagation over all K=N-1 intervals simultaneously."""
    K = X.shape[0] - 1
    dt = prob.T / K
    h = dt / n_sub
    xk = X[:-1].copy()
    u0 = U[:-1]
    u1 = U[1:]
    du = u1 - u0

    y = np.zeros(K, dtype=np.float64)
    g_peak = np.full((K, 5), -1e9, dtype=np.float64)
    x_mid = np.zeros((K, A_NX), dtype=np.float64)
    u_mid = 0.5 * (u0 + u1)
    s_peak = np.zeros((K, 5), dtype=np.float64)
    x_peak = np.zeros((K, 5, A_NX), dtype=np.float64)
    x_cur = xk

    for s in range(n_sub):
        tau0 = s / n_sub
        tau_m = (s + 0.5) / n_sub
        tau1 = (s + 1.0) / n_sub
        ua = u0 + tau0 * du
        um = u0 + tau_m * du
        ub = u0 + tau1 * du
        k1 = _a_f_batch(x_cur, ua)
        k2 = _a_f_batch(x_cur + 0.5 * h * k1, um)
        k3 = _a_f_batch(x_cur + 0.5 * h * k2, um)
        k4 = _a_f_batch(x_cur + h * k3, ub)
        x_next = x_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_next[:, 7:11] = quat_norm_batch(x_next[:, 7:11])
        if s == n_sub // 2 - 1:
            x_mid = x_next.copy()
        gs = _a_eval_constraints(x_next, prob, c, branches=branches, margin=margin, exact=False)
        y += h * np.sum(np.maximum(0.0, gs) ** 2, axis=-1)
        for j in range(5):
            better = gs[:, j] > g_peak[:, j]
            if np.any(better):
                g_peak[better, j] = gs[better, j]
                s_peak[better, j] = tau1
                x_peak[better, j] = x_next[better]
        x_cur = x_next

    return x_cur, y, g_peak, x_peak, s_peak, x_mid


def _a_linearize_all(
    X: np.ndarray,
    U: np.ndarray,
    prob: PDGProblem,
    c: float,
    branches: Optional[Tuple[int, int]],
    n_sub: int = 8,
):
    """
    Batched finite-difference linearization of:
      - dynamics: A_k (K,14,14), B_k (K,14,6), C_k (K,14,6), defect_k (K,14)
      - augmented CT violation integral y_k (K,): dy_dx, dy_du0, dy_du1
      - nodal constraints g_node (N,5): dg_dx (N,5,14)
      - peak inter-sample cuts (for intervals where g_peak > -0.02)
    """
    K = X.shape[0] - 1
    eps = 1e-5
    x_end, y0, g_peak, x_peak, s_peak, _ = _a_propagate_intervals(X, U, prob, c, branches, n_sub=n_sub)

    A_mat = np.zeros((K, A_NX, A_NX), dtype=np.float64)
    B_mat = np.zeros((K, A_NX, A_NU), dtype=np.float64)
    C_mat = np.zeros((K, A_NX, A_NU), dtype=np.float64)
    dy_dx = np.zeros((K, A_NX), dtype=np.float64)
    dy_du0 = np.zeros((K, A_NU), dtype=np.float64)
    dy_du1 = np.zeros((K, A_NU), dtype=np.float64)

    # Vectorize ALL 26 perturbations in ONE batched call over shape (26*K, ...)
    n_pert = A_NX + 2 * A_NU
    X_big = np.repeat(X[:-1][None, :, :], n_pert, axis=0)
    U0_big = np.repeat(U[:-1][None, :, :], n_pert, axis=0)
    U1_big = np.repeat(U[1:][None, :, :], n_pert, axis=0)

    for j in range(A_NX):
        X_big[j, :, j] += eps
    for j in range(A_NU):
        U0_big[A_NX + j, :, j] += eps
        U1_big[A_NX + A_NU + j, :, j] += eps

    # Flatten (n_pert, K, d) -> (n_pert*K, d)
    dt = prob.T / K
    h = dt / n_sub
    xc = X_big.reshape(n_pert * K, A_NX)
    u0 = U0_big.reshape(n_pert * K, A_NU)
    u1 = U1_big.reshape(n_pert * K, A_NU)
    du = u1 - u0
    yb = np.zeros(n_pert * K, dtype=np.float64)

    for s in range(n_sub):
        ua = u0 + (s / n_sub) * du
        um = u0 + ((s + 0.5) / n_sub) * du
        ub = u0 + ((s + 1.0) / n_sub) * du
        k1 = _a_f_batch(xc, ua)
        k2 = _a_f_batch(xc + 0.5 * h * k1, um)
        k3 = _a_f_batch(xc + 0.5 * h * k2, um)
        k4 = _a_f_batch(xc + h * k3, ub)
        xc = xc + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xc[:, 7:11] = quat_norm_batch(xc[:, 7:11])
        gs = _a_eval_constraints(xc, prob, c, branches=branches, margin=A_CT_MARGIN, exact=False)
        yb += h * np.sum(np.maximum(0.0, gs) ** 2, axis=-1)

    xc_p = xc.reshape(n_pert, K, A_NX)
    yb_p = yb.reshape(n_pert, K)

    for j in range(A_NX):
        A_mat[:, :, j] = (xc_p[j] - x_end) / eps
        dy_dx[:, j] = (yb_p[j] - y0) / eps
    for j in range(A_NU):
        B_mat[:, :, j] = (xc_p[A_NX + j] - x_end) / eps
        dy_du0[:, j] = (yb_p[A_NX + j] - y0) / eps
        C_mat[:, :, j] = (xc_p[A_NX + A_NU + j] - x_end) / eps
        dy_du1[:, j] = (yb_p[A_NX + A_NU + j] - y0) / eps

    # Nodal constraint values & Jacobians
    g_node = _a_eval_constraints(X, prob, c, branches=branches, margin=A_CT_MARGIN, exact=False)
    dg_dx = np.zeros((X.shape[0], 5, A_NX), dtype=np.float64)
    for j in range(1, A_NX):  # mass doesn't enter g
        Xp = X.copy()
        Xp[:, j] += eps
        gp = _a_eval_constraints(Xp, prob, c, branches=branches, margin=A_CT_MARGIN, exact=False)
        dg_dx[:, :, j] = (gp - g_node) / eps

    # Mid-interval peak-cut Jacobians (only wrt interpolated state x_peak)
    dg_peak = np.zeros((K, 5, A_NX), dtype=np.float64)
    need_peak = g_peak > -0.05
    if np.any(need_peak):
        kk, jj = np.nonzero(need_peak)
        xpk = x_peak[kk, jj]
        gp0 = g_peak[kk, jj]
        for d in range(1, A_NX):
            xp_d = xpk.copy()
            xp_d[:, d] += eps
            gpd = _a_eval_constraints(xp_d, prob, c, branches=branches, margin=A_CT_MARGIN, exact=False)
            dg_peak[kk, jj, d] = (gpd[np.arange(jj.size), jj] - gp0) / eps

    return x_end, y0, A_mat, B_mat, C_mat, dy_dx, dy_du0, dy_du1, g_node, dg_dx, g_peak, s_peak, dg_peak, need_peak


def generate_pdg_problem(seed: int) -> PDGProblem:
    rng = np.random.default_rng(seed)
    # Start position roughly on approach cone, near switching boundary between left/right!
    az = rng.uniform(0.0, 2.0 * math.pi)
    horiz = rng.uniform(2.6, 3.8)
    z0 = rng.uniform(4.4, 5.6)
    r0 = np.array([horiz * math.cos(az), horiz * math.sin(az), z0])
    # Line-of-descent horizontal unit vector and perpendicular normal
    u_xy = -r0[:2] / max(np.linalg.norm(r0[:2]), 1e-6)
    n_perp = np.array([-u_xy[1], u_xy[0]])

    # Initial velocity with mild lateral offset near centerline
    v_lat = rng.uniform(-0.35, 0.35)
    v0 = np.array([
        rng.uniform(0.25, 0.65) * u_xy[0] + v_lat * n_perp[0],
        rng.uniform(0.25, 0.65) * u_xy[1] + v_lat * n_perp[1],
        rng.uniform(-1.3, -0.5),
    ])
    # Initial tilt up to ~20 deg + small angular velocity
    tilt_ax = np.array([rng.normal(), rng.normal(), 0.0])
    if np.linalg.norm(tilt_ax) < 1e-6:
        tilt_ax = np.array([1.0, 0.0, 0.0])
    tilt_ang = rng.uniform(0.06, 0.34)
    q0 = quat_from_axis_angle(tilt_ax, tilt_ang)
    # Random tiny yaw around body z
    q0 = quat_mul(quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), rng.uniform(-0.25, 0.25)), q0)
    q0 = q0 / np.linalg.norm(q0)
    w0 = rng.uniform(-0.22, 0.22, size=3)
    m0 = float(rng.uniform(1.90, 2.15))

    x0 = np.concatenate([[m0], r0, v0, q0, w0])
    xf = np.array([A_M_DRY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Place Obstacle 1 (cylinder) close to the centerline (forces sharp left/right split!)
    f1 = rng.uniform(0.55, 0.68)
    off1 = rng.uniform(-0.14, 0.14)  # close to switching boundary!
    cyl_xy = (1.0 - f1) * r0[:2] + off1 * n_perp
    cyl_R = float(rng.uniform(0.45, 0.58))
    cyl_H = float(rng.uniform(2.0, 2.6))

    # Place Obstacle 2 (hovering sphere) earlier along path, slight offset
    f2 = rng.uniform(0.28, 0.38)
    off2 = rng.uniform(-0.18, 0.18)
    sph_xy = (1.0 - f2) * r0[:2] + off2 * n_perp
    sph_z = float(z0 * rng.uniform(0.52, 0.64))
    sph_c = np.array([sph_xy[0], sph_xy[1], sph_z])
    sph_R = float(rng.uniform(0.52, 0.66))

    # Sun direction (in upper hemisphere, varied so star-tracker STC activates non-trivially)
    s_az = az + rng.uniform(-0.9, 0.9) + math.pi * 0.45
    s_el = rng.uniform(0.15, 0.70)
    sun_dir = np.array([math.cos(s_el) * math.cos(s_az), math.cos(s_el) * math.sin(s_az), math.sin(s_el)])
    sun_dir = sun_dir / np.linalg.norm(sun_dir)

    T = float(rng.uniform(4.2, 4.9) + 0.15 * (z0 - 4.4))
    return PDGProblem(
        seed=seed,
        T=T,
        x0=x0,
        xf=xf,
        cyl_xy=cyl_xy,
        cyl_R=cyl_R,
        cyl_H=cyl_H,
        cyl_n=n_perp,
        sph_c=sph_c,
        sph_R=sph_R,
        sph_n=n_perp,
        h0=2.8,
        v0=0.85,
        cos_tilt_max=math.cos(math.radians(36.0)),
        cos_radar_max=math.cos(math.radians(52.0)),
        w_max=1.35,
        h_st=3.0,
        w_st=0.55,
        sun_dir=sun_dir,
        cos_sun_ko=math.cos(math.radians(32.0)),
    )


def pdg_geom_init(prob: PDGProblem, mode: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast (<1 ms) geometric + SLERP initializations for PDG.
    mode 0: straight line
    mode 1: left / left
    mode 2: right / right
    mode 3: left / right
    mode 4+: diverse combinations (right/left, high-arc, lateral sweeps)
    """
    s = np.linspace(0.0, 1.0, A_N)
    X = np.zeros((A_N, A_NX), dtype=np.float64)
    U = np.zeros((A_N, A_NU), dtype=np.float64)

    r0 = prob.x0[1:4]
    rf = prob.xf[1:4]
    r_lin = (1.0 - s[:, None]) * r0[None, :] + s[:, None] * rf[None, :]

    bump = np.sin(math.pi * s)
    b1 = np.sin(math.pi * np.clip((s - 0.30) / 0.65, 0.0, 1.0))
    b2 = np.sin(math.pi * np.clip((s - 0.05) / 0.65, 0.0, 1.0))

    lat = np.zeros(A_N)
    z_boost = np.zeros(A_N)
    n_p = prob.cyl_n
    if mode == 0:
        pass
    elif mode == 1:
        lat = 1.05 * bump
    elif mode == 2:
        lat = -1.05 * bump
    elif mode == 3:
        lat = 0.95 * b2 - 0.95 * b1
    elif mode == 4:
        lat = -0.95 * b2 + 0.95 * b1
    elif mode == 5:
        lat = 1.35 * bump
        z_boost = 0.45 * bump
    elif mode == 6:
        lat = -1.35 * bump
        z_boost = 0.45 * bump
    elif mode == 7:
        lat = 1.25 * b2 - 1.15 * b1
        z_boost = 0.35 * bump
    elif mode == 8:
        lat = -1.25 * b2 + 1.15 * b1
        z_boost = 0.35 * bump
    elif mode == 9:
        lat = 0.65 * bump
        z_boost = 0.70 * bump
    elif mode == 10:
        lat = -0.65 * bump
        z_boost = 0.70 * bump
    else:
        rng = np.random.default_rng(prob.seed * 100 + mode)
        lat = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.5) * b2 + rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.3) * b1
        z_boost = rng.uniform(0.0, 0.6) * bump

    r = r_lin.copy()
    r[:, 0:2] += lat[:, None] * n_p[None, :]
    r[:, 2] += z_boost
    r[0] = r0
    r[-1] = rf
    v = np.gradient(r, prob.T / (A_N - 1), axis=0)
    v[0] = prob.x0[4:7]
    v[-1] = prob.xf[4:7]
    q = quat_slerp(prob.x0[7:11], prob.xf[7:11], s)
    w = (1.0 - s[:, None]) * prob.x0[11:14][None, :] + s[:, None] * prob.xf[11:14][None, :]
    m = (1.0 - s) * prob.x0[0] + s * max(A_M_DRY + 0.3, prob.x0[0] - 0.38)

    X[:, 0] = m
    X[:, 1:4] = r
    X[:, 4:7] = v
    X[:, 7:11] = q
    X[:, 11:14] = w
    # Hover-like thrust along body +z
    U[:, 2] = np.clip(m * 1.05, A_T_MIN + 0.2, A_T_MAX - 0.2)
    return X, U


def pdg_detect_branches(X: np.ndarray, prob: PDGProblem) -> Tuple[int, int]:
    """Identify which side (+1 or -1) the reference trajectory passed each obstacle."""
    r = X[:, 1:4]
    d1 = np.sum((r[:, 0:2] - prob.cyl_xy) * prob.cyl_n, axis=1)
    idx1 = int(np.argmin(np.linalg.norm(r[:, 0:2] - prob.cyl_xy, axis=1)))
    b1 = 1 if d1[idx1] >= 0.0 else -1

    d2 = np.sum((r[:, 0:2] - prob.sph_c[0:2]) * prob.sph_n, axis=1)
    idx2 = int(np.argmin(np.linalg.norm(r - prob.sph_c, axis=1)))
    b2 = 1 if d2[idx2] >= 0.0 else -1
    return (b1, b2)


def pdg_verify_dop853(
    X: np.ndarray,
    U: np.ndarray,
    prob: PDGProblem,
    n_dense: int = 2001,
) -> Dict[str, Any]:
    """Independent DOP853 verification (rtol=1e-9, atol=1e-11, >=2001 dense points)."""
    t_grid = np.linspace(0.0, prob.T, A_N)
    t_eval = np.linspace(0.0, prob.T, max(2001, n_dense))
    dt = prob.T / (A_N - 1)

    def u_foh(t: float) -> np.ndarray:
        if t <= 0.0:
            return U[0]
        if t >= prob.T:
            return U[-1]
        idx = min(A_N - 2, int(t / dt))
        alpha = (t - idx * dt) / dt
        return (1.0 - alpha) * U[idx] + alpha * U[idx + 1]

    def ode(t: float, y: np.ndarray) -> np.ndarray:
        u = u_foh(t)
        return _a_f_batch(y, u)

    sol = solve_ivp(ode, (0.0, prob.T), prob.x0.copy(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success or sol.y.shape[1] != t_eval.size:
        return {"ok": False, "max_ct_viol": float("inf"), "ct_viol_flag": True, "term_err": float("inf")}

    Xt = sol.y.T  # (n_dense, 14)
    Xt[:, 7:11] = quat_norm_batch(Xt[:, 7:11])
    g_exact = _a_eval_constraints(Xt, prob, c=1e-4, branches=None, margin=0.0, exact=True)
    max_g = float(np.max(np.maximum(0.0, g_exact)))
    # Also verify control bounds on dense grid
    idx_f = np.clip((t_eval / dt).astype(int), 0, A_N - 2)
    alpha = ((t_eval - idx_f * dt) / dt)[:, None]
    Ut = (1.0 - alpha) * U[idx_f] + alpha * U[idx_f + 1]
    T_mag = np.linalg.norm(Ut[:, 0:3], axis=1)
    ctrl_viol = float(max(
        np.max(np.maximum(0.0, T_mag - A_T_MAX - 1e-4)),
        np.max(np.maximum(0.0, A_T_MIN - T_mag - 1e-4)),
        np.max(np.maximum(0.0, -Ut[:, 2] + T_mag * A_COS_GIMBAL - 1e-4)),
    ))
    pos_err = float(np.linalg.norm(Xt[-1, 1:4] - prob.xf[1:4]))
    vel_err = float(np.linalg.norm(Xt[-1, 4:7] - prob.xf[4:7]))
    att_err = quat_angle_err(Xt[-1, 7:11], prob.xf[7:11])
    w_err = float(np.linalg.norm(Xt[-1, 11:14] - prob.xf[11:14]))
    m_viol = float(max(0.0, A_M_DRY - np.min(Xt[:, 0])))
    term_err = max(pos_err, vel_err, att_err, w_err, m_viol)
    fuel = float(prob.x0[0] - Xt[-1, 0])
    max_ct_viol = max(max_g, ctrl_viol)
    return {
        "ok": True,
        "max_ct_viol": max_ct_viol,
        "max_g_only": max_g,
        "ctrl_viol": ctrl_viol,
        "ct_viol_flag": bool(max_ct_viol > 1e-4),
        "pos_err": pos_err,
        "vel_err": vel_err,
        "att_err": att_err,
        "w_err": w_err,
        "m_viol": m_viol,
        "term_err": term_err,
        "fuel": fuel,
    }


def pdg_solve_subproblem(
    X: np.ndarray,
    U: np.ndarray,
    prob: PDGProblem,
    lin_data,
    r_tr: float,
    w_dyn: float,
    w_ct: float,
    w_node: float,
    w_tmin: float,
):
    """Build and solve one fresh SOCP subproblem (NO dual warm-start)."""
    x_end, y0, A_mat, B_mat, C_mat, dy_dx, dy_du0, dy_du1, g_node, dg_dx, g_peak, s_peak, dg_peak, need_peak = lin_data
    N = A_N
    K = N - 1
    nx, nu = A_NX, A_NU

    # Variable layout:
    #   X: 0 .. N*nx
    #   U: off_U .. + N*nu
    #   V: off_V .. + K*nx  (virtual control, linearized via |V| <= t_v)
    #   t_v: off_tv .. + K*nx (L1 epigraph for V)
    #   s_ct: off_sct .. + K (slack for CT integral y_k <= s_ct_k)
    #   s_nod: off_snod .. + N*5 (slack for nodal constraints)
    #   s_tmin: off_stmin .. + N (slack for non-convex T_min)
    #   s_pk: off_spk .. + n_pk (slack for peak inter-sample cuts)
    #   sigma_T: off_sig .. + N (thrust magnitude epigraph for fuel objective)
    pk_k, pk_j = np.nonzero(need_peak)
    n_pk = int(pk_k.size)

    off_X = 0
    off_U = N * nx
    off_V = off_U + N * nu
    off_tv = off_V + K * nx
    off_sct = off_tv + K * nx
    off_snod = off_sct + K
    off_stmin = off_snod + N * 5
    off_spk = off_stmin + N
    off_sig = off_spk + n_pk
    n_var = off_sig + N

    # Objective: fuel proxy (sum sigma_T) + penalty on virtual control & slacks
    c_obj = np.zeros(n_var, dtype=np.float64)
    dt = prob.T / K
    for k in range(N):
        w_trap = 0.5 if (k == 0 or k == N - 1) else 1.0
        c_obj[off_sig + k] = A_ALPHA_M * dt * w_trap
    c_obj[off_tv:off_sct] = w_dyn
    c_obj[off_sct:off_snod] = w_ct
    c_obj[off_snod:off_stmin] = w_node
    c_obj[off_stmin:off_spk] = w_tmin
    c_obj[off_spk:off_sig] = w_node * 1.2

    # Equality constraints:
    #   1. Initial state X[0] == x0 (nx)
    #   2. Final state X[-1, 1:] == xf[1:] (nx - 1; mass free >= m_dry)
    #   3. Linearized multiple-shooting dynamics defects (K * nx)
    eq_b = _SparseBuilder()
    b_eq_list = []
    r_eq = 0

    eq_b.add_eye(r_eq, off_X, nx, 1.0)
    b_eq_list.append(prob.x0)
    r_eq += nx

    eq_b.add_eye(r_eq, off_X + (N - 1) * nx + 1, nx - 1, 1.0)
    b_eq_list.append(prob.xf[1:])
    r_eq += nx - 1

    for k in range(K):
        # X[k+1] - A_k X[k] - B_k U[k] - C_k U[k+1] - V[k] = x_end[k] - A_k Xbar[k] - B_k Ubar[k] - C_k Ubar[k+1]
        eq_b.add_eye(r_eq, off_X + (k + 1) * nx, nx, 1.0)
        eq_b.add_block(r_eq, off_X + k * nx, -A_mat[k])
        eq_b.add_block(r_eq, off_U + k * nu, -B_mat[k])
        eq_b.add_block(r_eq, off_U + (k + 1) * nu, -C_mat[k])
        eq_b.add_eye(r_eq, off_V + k * nx, nx, -1.0)
        rhs = x_end[k] - A_mat[k] @ X[k] - B_mat[k] @ U[k] - C_mat[k] @ U[k + 1]
        b_eq_list.append(rhs)
        r_eq += nx

    A_eq = eq_b.to_csc(r_eq, n_var)
    b_eq = np.concatenate(b_eq_list)

    # Linear inequalities G_lin z <= h_lin
    lin_b = _SparseBuilder()
    h_lin_list: List[float] = []
    r_lin = 0

    def _add_ineq(rhs_val: float):
        nonlocal r_lin
        h_lin_list.append(rhs_val)
        r_lin += 1

    # L1 epigraph for virtual control: V - t_v <= 0, -V - t_v <= 0
    lin_b.add_eye(r_lin, off_V, K * nx, 1.0)
    lin_b.add_eye(r_lin, off_tv, K * nx, -1.0)
    h_lin_list.extend([0.0] * (K * nx))
    r_lin += K * nx
    lin_b.add_eye(r_lin, off_V, K * nx, -1.0)
    lin_b.add_eye(r_lin, off_tv, K * nx, -1.0)
    h_lin_list.extend([0.0] * (K * nx))
    r_lin += K * nx

    # Nonnegativity of slacks
    n_slacks = K + N * 5 + N + n_pk
    lin_b.add_eye(r_lin, off_sct, n_slacks, -1.0)
    h_lin_list.extend([0.0] * n_slacks)
    r_lin += n_slacks

    # State box bounds + trust region
    x_scales = np.array([0.8, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])
    u_scales = np.array([2.0, 2.0, 2.0, 0.35, 0.35, 0.35])
    for k in range(N):
        # mass >= m_dry
        lin_b.add_scalar(r_lin, off_X + k * nx, -1.0)
        _add_ineq(-A_M_DRY)
        # rz >= 0
        lin_b.add_scalar(r_lin, off_X + k * nx + 3, -1.0)
        _add_ineq(0.0)
        # trust region on X (interior nodes) and U (all nodes)
        if 0 < k < N - 1:
            dx_b = r_tr * x_scales
            for j in range(nx):
                lin_b.add_scalar(r_lin, off_X + k * nx + j, 1.0)
                _add_ineq(X[k, j] + dx_b[j])
                lin_b.add_scalar(r_lin, off_X + k * nx + j, -1.0)
                _add_ineq(-X[k, j] + dx_b[j])
        du_b = r_tr * u_scales
        for j in range(nu):
            lin_b.add_scalar(r_lin, off_U + k * nu + j, 1.0)
            _add_ineq(U[k, j] + du_b[j])
            lin_b.add_scalar(r_lin, off_U + k * nu + j, -1.0)
            _add_ineq(-U[k, j] + du_b[j])

    # Linearized T_min with midpoint FOH chord safety margin (strictly >= A_T_MIN on continuous [0,T]!)
    for k in range(N):
        tb = U[k, 0:3]
        tn = np.linalg.norm(tb)
        t_hat = tb / tn if tn > 1e-4 else np.array([0.0, 0.0, 1.0])
        lin_b.add_row_vec(r_lin, off_U + k * nu, -t_hat)
        lin_b.add_scalar(r_lin, off_stmin + k, -1.0)
        _add_ineq(-(A_T_MIN + 0.012))
    # Midpoint FOH chord cut for T_min on each interval
    for k in range(K):
        tbm = 0.5 * (U[k, 0:3] + U[k + 1, 0:3])
        tnm = np.linalg.norm(tbm)
        if tnm < A_T_MIN + 0.04:
            th = tbm / tnm if tnm > 1e-4 else np.array([0.0, 0.0, 1.0])
            lin_b.add_row_vec(r_lin, off_U + k * nu, -0.5 * th)
            lin_b.add_row_vec(r_lin, off_U + (k + 1) * nu, -0.5 * th)
            lin_b.add_scalar(r_lin, off_stmin + k, -1.0)
            _add_ineq(-(A_T_MIN + 0.004))

    # Augmented CT integral constraints: y0[k] + dy_dx*(X[k]-Xb[k]) + dy_du0*(U[k]-Ub[k]) + dy_du1*(U[k+1]-Ub[k+1]) - s_ct[k] <= 0
    for k in range(K):
        # Only add if active or gradient meaningful (saves sparsity & keeps conditioning sharp)
        if y0[k] > 1e-10 or np.max(np.abs(dy_dx[k])) > 1e-10 or np.max(np.abs(dy_du0[k])) > 1e-10:
            lin_b.add_row_vec(r_lin, off_X + k * nx, dy_dx[k])
            lin_b.add_row_vec(r_lin, off_U + k * nu, dy_du0[k])
            lin_b.add_row_vec(r_lin, off_U + (k + 1) * nu, dy_du1[k])
            lin_b.add_scalar(r_lin, off_sct + k, -1.0)
            rhs = -y0[k] + float(dy_dx[k] @ X[k] + dy_du0[k] @ U[k] + dy_du1[k] @ U[k + 1])
            _add_ineq(rhs)

    # Nodal linearized CT/STC constraints
    for k in range(1, N - 1):
        for j in range(5):
            if g_node[k, j] > -0.6:
                lin_b.add_row_vec(r_lin, off_X + k * nx, dg_dx[k, j])
                lin_b.add_scalar(r_lin, off_snod + k * 5 + j, -1.0)
                rhs = -g_node[k, j] + float(dg_dx[k, j] @ X[k])
                _add_ineq(rhs)

    # Inter-sample peak cuts
    for idx in range(n_pk):
        k = int(pk_k[idx])
        j = int(pk_j[idx])
        alpha = float(s_peak[k, j])
        w0 = 1.0 - alpha
        w1 = alpha
        grad = dg_peak[k, j]
        # linearize against interpolated state w0*X[k] + w1*X[k+1]
        lin_b.add_row_vec(r_lin, off_X + k * nx, w0 * grad)
        lin_b.add_row_vec(r_lin, off_X + (k + 1) * nx, w1 * grad)
        lin_b.add_scalar(r_lin, off_spk + idx, -1.0)
        x_int = w0 * X[k] + w1 * X[k + 1]
        rhs = -g_peak[k, j] + float(grad @ x_int)
        _add_ineq(rhs)

    G_lin = lin_b.to_csc(r_lin, n_var)
    h_lin = np.array(h_lin_list, dtype=np.float64)

    # SOC constraints:
    #   For each node k:
    #     1. ||T_b[k]||_2 <= sigma_T[k]  (SOC(4))
    #     2. sigma_T[k] <= T_max (add via linear or just SOC(4) with constant T_max)
    #     3. Gimbal: ||[T_bx, T_by]||_2 <= tan(28 deg) * T_bz  (SOC(3))
    #     4. RCS torque: ||tau_rcs[k]||_2 <= A_TAU_MAX  (SOC(4))
    #     5. Hard omega cap: ||w[k]||_2 <= A_W_HARD  (SOC(4))
    tan_gim = math.tan(math.acos(A_COS_GIMBAL))
    soc_b = _SparseBuilder()
    h_soc_list: List[float] = []
    soc_dims: List[int] = []
    r_soc = 0

    for k in range(N):
        # sigma_T[k] <= T_max added to? Use constant SOC(4): ||T_b|| <= T_max as well
        # 1. ||T_b|| <= sigma_T
        soc_b.add_scalar(r_soc, off_sig + k, -1.0)
        soc_b.add_scalar(r_soc + 1, off_U + k * nu + 0, -1.0)
        soc_b.add_scalar(r_soc + 2, off_U + k * nu + 1, -1.0)
        soc_b.add_scalar(r_soc + 3, off_U + k * nu + 2, -1.0)
        h_soc_list.extend([0.0, 0.0, 0.0, 0.0])
        soc_dims.append(4)
        r_soc += 4
        # 2. ||T_b|| <= T_max
        soc_b.add_scalar(r_soc + 1, off_U + k * nu + 0, -1.0)
        soc_b.add_scalar(r_soc + 2, off_U + k * nu + 1, -1.0)
        soc_b.add_scalar(r_soc + 3, off_U + k * nu + 2, -1.0)
        h_soc_list.extend([A_T_MAX, 0.0, 0.0, 0.0])
        soc_dims.append(4)
        r_soc += 4
        # 3. ||[Tbx, Tby]|| <= tan_gim * Tbz
        soc_b.add_scalar(r_soc, off_U + k * nu + 2, -tan_gim)
        soc_b.add_scalar(r_soc + 1, off_U + k * nu + 0, -1.0)
        soc_b.add_scalar(r_soc + 2, off_U + k * nu + 1, -1.0)
        h_soc_list.extend([0.0, 0.0, 0.0])
        soc_dims.append(3)
        r_soc += 3
        # 4. ||tau_rcs|| <= A_TAU_MAX
        soc_b.add_scalar(r_soc + 1, off_U + k * nu + 3, -1.0)
        soc_b.add_scalar(r_soc + 2, off_U + k * nu + 4, -1.0)
        soc_b.add_scalar(r_soc + 3, off_U + k * nu + 5, -1.0)
        h_soc_list.extend([A_TAU_MAX, 0.0, 0.0, 0.0])
        soc_dims.append(4)
        r_soc += 4
        # 5. ||w|| <= A_W_HARD (interior)
        if 0 < k < N - 1:
            soc_b.add_scalar(r_soc + 1, off_X + k * nx + 11, -1.0)
            soc_b.add_scalar(r_soc + 2, off_X + k * nx + 12, -1.0)
            soc_b.add_scalar(r_soc + 3, off_X + k * nx + 13, -1.0)
            h_soc_list.extend([A_W_HARD, 0.0, 0.0, 0.0])
            soc_dims.append(4)
            r_soc += 4

    G_soc = soc_b.to_csc(r_soc, n_var)
    h_soc = np.array(h_soc_list, dtype=np.float64)

    ok, z, obj, iters_ipm, status = _solve_conic_raw(
        n_var, c_obj, A_eq, b_eq, G_lin, h_lin, G_soc, h_soc, soc_dims, PRIMARY_SOLVER
    )
    if not ok:
        return None
    X_new = z[off_X:off_U].reshape(N, nx)
    U_new = z[off_U:off_V].reshape(N, nu)
    X_new[:, 7:11] = quat_norm_batch(X_new[:, 7:11])
    V_new = z[off_V:off_tv].reshape(K, nx)
    s_ct_new = z[off_sct:off_snod]
    s_nod_new = z[off_snod:off_stmin]
    v_l1 = float(np.sum(np.abs(V_new)))
    s_l1 = float(np.sum(np.maximum(0.0, s_ct_new)) + np.sum(np.maximum(0.0, s_nod_new)))
    return X_new, U_new, v_l1, s_l1, iters_ipm, status


def pdg_run_ct_scvx(
    prob: PDGProblem,
    X_init: np.ndarray,
    U_init: np.ndarray,
    c_schedule: List[float],
    branches: Optional[Tuple[int, int]] = None,
    max_iters: int = 26,
    time_budget_s: float = 4.0,
    ood_abort_check: bool = False,
    eps_feas_abort: float = 0.25,
) -> Dict[str, Any]:
    """Run CT-SCvx on Scenario A problem."""
    t0 = time.perf_counter()
    X = X_init.copy()
    U = U_init.copy()
    X[:, 7:11] = quat_norm_batch(X[:, 7:11])
    X[0] = prob.x0.copy()
    X[-1, 1:] = prob.xf[1:].copy()

    r_tr = 1.25
    w_dyn = 45.0
    w_ct = 180.0
    w_node = 35.0
    w_tmin = 25.0
    c_final = float(c_schedule[-1])
    dt = prob.T / (A_N - 1)
    n_sub = 6

    def _merit(Xc: np.ndarray, Uc: np.ndarray, c_val: float):
        xe, yv, gp, _, _, _ = _a_propagate_intervals(Xc, Uc, prob, c_val, branches, n_sub=n_sub)
        dyn_def = float(np.sum(np.abs(xe - Xc[1:])))
        ct_sum = float(np.sum(yv))
        gn = _a_eval_constraints(Xc, prob, c_val, branches=branches, margin=A_CT_MARGIN, exact=False)
        node_sum = float(np.sum(np.maximum(0.0, gn[1:-1])))
        pk_sum = float(np.sum(np.maximum(0.0, gp)))
        T_mag = np.linalg.norm(Uc[:, 0:3], axis=1)
        fuel = float(A_ALPHA_M * dt * np.sum(0.5 * (T_mag[:-1] + T_mag[1:])))
        tmin_sum = float(np.sum(np.maximum(0.0, A_T_MIN - T_mag)))
        J = fuel + w_dyn * dyn_def + w_ct * ct_sum + w_node * (node_sum + 0.5 * pk_sum) + w_tmin * tmin_sum
        return J, dyn_def, ct_sum, node_sum, pk_sum, fuel

    converged = False
    aborted_ood = False
    iters_done = 0
    ipm_total = 0
    last_def = float("inf")
    last_g_max = float("inf")
    c_idx = 0

    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        c_cur = float(c_schedule[min(c_idx, len(c_schedule) - 1)])
        lin_data = _a_linearize_all(X, U, prob, c_cur, branches, n_sub=n_sub)
        res = pdg_solve_subproblem(X, U, prob, lin_data, r_tr, w_dyn, w_ct, w_node, w_tmin)
        iters_done = it
        if res is None:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break
            continue
        Xn, Un, v_l1, s_l1, ipm_it, _ = res
        ipm_total += ipm_it

        # OOD wrong-branch detector at iteration 1-2
        if ood_abort_check and ((it == 1 and (v_l1 > 1.2 or s_l1 > 1.5)) or (it == 2 and (v_l1 > eps_feas_abort or s_l1 > eps_feas_abort * 1.4))):
            aborted_ood = True
            break

        J_old, dyn_old, ct_old, nod_old, pk_old, _ = _merit(X, U, c_cur)
        J_new, dyn_new, ct_new, nod_new, pk_new, fuel_new = _merit(Xn, Un, c_cur)
        d_step = float(max(np.max(np.abs(Xn - X)), np.max(np.abs(Un - U))))

        accepted = (J_new <= J_old + 1e-5) or (dyn_new + ct_new + nod_new < 0.75 * (dyn_old + ct_old + nod_old))
        if accepted:
            X, U = Xn, Un
            last_def = dyn_new
            # Advance homotopy schedule
            if c_idx < len(c_schedule) - 1:
                if (dyn_new < 0.15 and ct_new < 0.08) or it >= c_idx + 2:
                    c_idx += 1
            if J_new < J_old - 1e-4:
                r_tr = min(2.4, r_tr * 1.45)
            # Check exact unsmoothed CT constraint satisfaction on final sharp c
            if c_cur <= c_final * 1.01 and dyn_new < 3.0e-3 and d_step < 0.12:
                # Quick exact substep check before stopping
                xe_c, _, _, _, _, _ = _a_propagate_intervals(X, U, prob, c_final, None, n_sub=12, margin=0.0)
                if float(np.sum(np.abs(xe_c - X[1:]))) < 3.5e-3 and nod_new < 2e-3 and pk_new < 2e-3:
                    converged = True
                    break
            elif c_cur <= c_final * 1.01 and dyn_new < 1.8e-3 and nod_new < 6e-4 and pk_new < 6e-4:
                converged = True
                break
        else:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break

        # Ramp penalties slowly if still infeasible near end
        if it in (8, 14, 20) and (last_def > 5e-3 or ct_old > 2e-3):
            w_dyn = min(250.0, w_dyn * 1.4)
            w_ct = min(900.0, w_ct * 1.5)
            w_node = min(160.0, w_node * 1.4)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ver = None
    if converged:
        ver = pdg_verify_dop853(X, U, prob)
        if not ver["ok"] or ver["term_err"] > 2.5e-2:
            converged = False
    return {
        "converged": converged,
        "aborted_ood": aborted_ood,
        "elapsed_ms": elapsed_ms,
        "iters": iters_done,
        "ipm_iters": ipm_total,
        "last_def": last_def,
        "X": X,
        "U": U,
        "verify": ver,
    }


# ---------------------------------------------------------------------------
# Scenario A Noise / Boundary Crossing / Branch Perturbation
# ---------------------------------------------------------------------------
def pdg_perturb_warmstart(
    X_ref: np.ndarray,
    U_ref: np.ndarray,
    prob: PDGProblem,
    sigma: float,
    cross_boundary: bool,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    X = X_ref.copy()
    U = U_ref.copy()
    # Per-channel scale based on trajectory std with sensible floor
    x_floor = np.array([0.2, 0.8, 0.8, 1.0, 0.6, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3])
    s_x = np.maximum(np.std(X_ref, axis=0), x_floor)
    s_u = np.maximum(np.std(U_ref, axis=0), np.array([0.8, 0.8, 1.0, 0.15, 0.15, 0.15]))

    # Perturb interior states
    noise_x = rng.normal(0.0, sigma, size=(A_N - 2, A_NX)) * s_x[None, :]
    noise_x[:, 7:11] = 0.0
    X[1:-1] += noise_x
    X[1:-1, 0] = np.maximum(X[1:-1, 0], A_M_DRY + 0.05)
    X[1:-1, 3] = np.maximum(X[1:-1, 3], 0.05)

    # Quaternion tangent-space noise
    rv = rng.normal(0.0, sigma * 0.65, size=(A_N - 2, 3))
    dq = quat_from_rotvec(rv)
    X[1:-1, 7:11] = quat_norm_batch(quat_mul(X[1:-1, 7:11], dq))

    # Control noise
    U += rng.normal(0.0, sigma, size=U.shape) * s_u[None, :]
    U[:, 2] = np.clip(U[:, 2], A_T_MIN * 0.7, A_T_MAX)

    # 15% logic-boundary crossing shift: push mid-descent segment across obstacle centerline
    if cross_boundary:
        s = np.linspace(0.0, 1.0, A_N)
        idx1 = int(np.argmin(np.linalg.norm(X_ref[:, 1:4][:, 0:2] - prob.cyl_xy, axis=1)))
        d1 = float(np.sum((X_ref[idx1, 1:3] - prob.cyl_xy) * prob.cyl_n))
        shift_dir = -1.0 if d1 >= 0.0 else 1.0
        bump = np.exp(-((s - s[idx1]) / 0.18) ** 2)
        bump[0] = 0.0
        bump[-1] = 0.0
        mag = max(1.15 * prob.cyl_R + abs(d1) * 0.9, 0.95)
        X[:, 1:3] += (shift_dir * mag * bump)[:, None] * prob.cyl_n[None, :]

    X[0] = prob.x0.copy()
    X[-1, 1:] = prob.xf[1:].copy()
    return X, U


# ---------------------------------------------------------------------------
# Scenario A Worker Functions (picklable top-level for ProcessPoolExecutor)
# ---------------------------------------------------------------------------
_A_HOMO_STD = [0.55, 0.25, 0.10, 0.035, 0.012, 0.004]
_A_HOMO_ADAPT_LIGHT = [0.20, 0.06, 0.018, 0.004]
_A_HOMO_ADAPT_HEAVY = [0.50, 0.20, 0.07, 0.020, 0.004]
_A_C_FINAL = [0.004]


def _worker_a_ref(args: Tuple[int, float]) -> Dict[str, Any]:
    seed, budget_s = args
    prob = generate_pdg_problem(seed)
    t0 = time.perf_counter()
    best = None
    best_fuel = float("inf")
    for mode in range(12):
        rem = budget_s - (time.perf_counter() - t0)
        if rem <= 0.3:
            break
        Xi, Ui = pdg_geom_init(prob, mode)
        res = pdg_run_ct_scvx(prob, Xi, Ui, _A_HOMO_STD, branches=None, max_iters=45, time_budget_s=min(7.0, rem))
        if res["converged"] and res["verify"] is not None and not res["verify"]["ct_viol_flag"]:
            f = res["verify"]["fuel"]
            if f < best_fuel:
                best_fuel = f
                best = res
            if best is not None and (mode >= 3 or (mode >= 1 and (time.perf_counter() - t0) > 4.5)):
                break
    return {
        "seed": seed,
        "solved": best is not None,
        "fuel": best_fuel if best is not None else None,
        "X": best["X"] if best is not None else None,
        "U": best["U"] if best is not None else None,
        "branches": pdg_detect_branches(best["X"], prob) if best is not None else None,
        "max_ct_viol": best["verify"]["max_ct_viol"] if best is not None else None,
        "ref_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _worker_a_v0_single(args: Tuple[int, int]) -> Dict[str, Any]:
    seed, mode = args
    prob = generate_pdg_problem(seed)
    t_gen0 = time.perf_counter()
    Xi, Ui = pdg_geom_init(prob, mode)
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    res = pdg_run_ct_scvx(prob, Xi, Ui, _A_HOMO_STD, branches=None, max_iters=42, time_budget_s=7.0)
    return {
        "mode": mode,
        "converged": res["converged"],
        "elapsed_ms": gen_ms + res["elapsed_ms"],
        "iters": res["iters"],
        "fuel": res["verify"]["fuel"] if res["verify"] is not None else None,
        "ct_viol_flag": res["verify"]["ct_viol_flag"] if res["verify"] is not None else False,
        "max_ct_viol": res["verify"]["max_ct_viol"] if res["verify"] is not None else None,
    }


# ===========================================================================
# 6. SCENARIO B: 6-DoF Spacecraft Swarm Reconfiguration (M in {4,5,6}, CW+J2)
# ===========================================================================
# Per-spacecraft state (13): [rx, ry, rz, vx, vy, vz, qw, qx, qy, qz, wx, wy, wz]
# Per-spacecraft control (6): [ax, ay, az, taux, tauy, tauz]
B_NS = 13
B_NU_I = 6
B_N = 21
B_CT_MARGIN = 0.008

B_N_ORB = 0.14        # Normalized mean motion (Coriolis + gravity gradient significant)
B_S_J2 = 0.065        # Scaled J2 differential factor (Schweickart CW+J2)
B_C_J2 = math.sqrt(1.0 + B_S_J2)
B_J_SC = np.array([0.45, 0.50, 0.35])
B_INV_J_SC = 1.0 / B_J_SC
B_A_MAX = 0.55
B_TAU_MAX = 0.25
B_W_MAX = 1.20
B_STL_K0 = 7          # Window [t1, t2] = nodes 7..13 out of 0..20
B_STL_K1 = 13


@dataclass
class SwarmProblem:
    seed: int
    M: int
    T: float
    x0: np.ndarray        # (M, 13)
    xf: np.ndarray        # (M, 13)
    d_min: float          # inter-spacecraft separation
    koz_c: np.ndarray     # central obstacle sphere center (3,)
    koz_R: float          # central obstacle sphere radius
    sun_dir: np.ndarray   # unit sun vector (3,)
    cos_sun_ko: float     # sensor (+x body) dot sun <= cos_sun_ko
    beacon_A: np.ndarray  # (3,)
    beacon_B: np.ndarray  # (3,)
    cos_beacon: float     # camera (+z body) dot LOS_beacon >= cos_beacon


def _b_f_batch(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Decoupled CW+J2 + 6-DoF rigid-body attitude dynamics. Shape (..., 13), (..., 6)."""
    r = x[..., 0:3]
    v = x[..., 3:6]
    q = x[..., 6:10]
    w = x[..., 10:13]
    a_cmd = u[..., 0:3]
    tau = u[..., 3:6]

    dr = v
    n = B_N_ORB
    c = B_C_J2
    s = B_S_J2
    ax_cw = 3.0 * n * n * c * c * r[..., 0] + 2.0 * n * c * v[..., 1] + a_cmd[..., 0]
    ay_cw = -2.0 * n * c * v[..., 0] + a_cmd[..., 1]
    az_cw = -n * n * (1.0 + s) * r[..., 2] + a_cmd[..., 2]
    dv = np.stack([ax_cw, ay_cw, az_cw], axis=-1)

    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    dq = 0.5 * np.stack([
        -wx * qx - wy * qy - wz * qz,
        wx * qw + wz * qy - wy * qz,
        wy * qw - wz * qx + wx * qz,
        wz * qw + wy * qx - wx * qy,
    ], axis=-1)
    Jw = w * B_J_SC
    dw = (tau - np.cross(w, Jw)) * B_INV_J_SC
    return np.concatenate([dr, dv, dq, dw], axis=-1)


def _b_rk4_step_all(x: np.ndarray, u0: np.ndarray, u1: np.ndarray, dt: float, n_sub: int = 6):
    """Propagate (..., 13) over one interval with FOH controls."""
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
    xm: np.ndarray,  # (..., M, 13)
    prob: SwarmProblem,
    in_stl_window: bool,
    c: float,
    beacon_branch: Optional[np.ndarray] = None,  # (M,) values +1 (A) or -1 (B)
    koz_branch: Optional[np.ndarray] = None,     # (M,) values +1 (+n) or -1 (-n) or 0 (unpruned)
    margin: float = B_CT_MARGIN,
    exact: bool = False,
):
    """
    Returns dict of constraint arrays (<= 0 satisfied):
      - col: (..., n_pairs) inter-spacecraft collision avoidance
      - sun: (..., M) sun keep-out cone
      - koz: (..., M) central obstacle sphere keep-out
      - stl: (..., M) disjunctive Beacon A OR Beacon B LOS (zeros/-1 outside window)
    """
    M = prob.M
    r = xm[..., 0:3]
    q = quat_norm_batch(xm[..., 6:10])
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # body +x (sun sensor) and body +z (camera)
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

    # 1. Pairwise collision avoidance
    pairs = []
    for i in range(M):
        for j in range(i + 1, M):
            diff = r[..., i, :] - r[..., j, :]
            dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
            pairs.append((prob.d_min + (0.0 if exact else margin) - dist) / prob.d_min)
    g_col = np.stack(pairs, axis=-1)

    # 2. Sun keep-out cone
    sun_dot = np.sum(bx * prob.sun_dir, axis=-1)
    g_sun = (sun_dot - prob.cos_sun_ko) + (0.0 if exact else margin)

    # 3. Central KOZ sphere
    dr_k = r - prob.koz_c
    dist_k = np.sqrt(np.sum(dr_k * dr_k, axis=-1) + 1e-12)
    g_koz_sph = (prob.koz_R + (0.0 if exact else margin) - dist_k) / prob.koz_R
    if koz_branch is not None and not exact:
        # Optional lateral corridor pruning around KOZ sphere in xy plane
        g_koz = g_koz_sph.copy()
        for i in range(M):
            if koz_branch[i] != 0:
                u0 = prob.xf[i, 0:2] - prob.x0[i, 0:2]
                nu = np.linalg.norm(u0)
                n_p = np.array([-u0[1], u0[0]]) / nu if nu > 1e-6 else np.array([0.0, 1.0])
                proj = np.sum((r[..., i, 0:2] - prob.koz_c[0:2]) * n_p, axis=-1)
                side = (prob.koz_R + margin - koz_branch[i] * proj) / prob.koz_R
                # Keep whichever is tighter? No: replacing sphere with halfspace strictly implies sphere!
                g_koz[..., i] = side
    else:
        g_koz = g_koz_sph

    # 4. Disjunctive Beacon A OR Beacon B LOS in [t1, t2]
    if in_stl_window:
        la = prob.beacon_A - r
        lb = prob.beacon_B - r
        la = la / np.sqrt(np.sum(la * la, axis=-1, keepdims=True) + 1e-10)
        lb = lb / np.sqrt(np.sum(lb * lb, axis=-1, keepdims=True) + 1e-10)
        da = np.sum(bz * la, axis=-1)
        db = np.sum(bz * lb, axis=-1)
        ga = (prob.cos_beacon - da) + (0.0 if exact else margin)
        gb = (prob.cos_beacon - db) + (0.0 if exact else margin)
        if exact:
            g_stl = np.minimum(ga, gb)
        elif beacon_branch is not None:
            g_stl = np.where(beacon_branch >= 0, ga, gb)
        else:
            g_stl, _, _ = _smin(ga, gb, c)
    else:
        g_stl = np.full(r.shape[:-1], -1.0, dtype=np.float64)

    return g_col, g_sun, g_koz, g_stl


def _b_stack_g(g_col, g_sun, g_koz, g_stl):
    return np.concatenate([g_col, g_sun, g_koz, g_stl], axis=-1)


def generate_swarm_problem(seed: int) -> SwarmProblem:
    rng = np.random.default_rng(seed)
    M = int(rng.choice([4, 5, 6]))
    ang0 = rng.uniform(0.0, 2.0 * math.pi)
    rad = rng.uniform(2.6, 3.2)
    z_amp = rng.uniform(0.45, 0.85)
    angles = ang0 + np.linspace(0.0, 2.0 * math.pi, M, endpoint=False) + rng.uniform(-0.18, 0.18, size=M)
    r0 = np.stack([rad * np.cos(angles), rad * np.sin(angles), z_amp * np.sin(2.0 * angles)], axis=1)

    # Antipodal / near-antipodal swap so ALL spacecraft cross near center & KOZ!
    shift = int(rng.integers(1, M))
    if M % 2 == 0 and rng.random() < 0.7:
        shift = M // 2
    perm = (np.arange(M) + shift) % M
    rf = r0[perm].copy()
    rf[:, 0:2] += rng.uniform(-0.25, 0.25, size=(M, 2))
    rf[:, 2] = -rf[:, 2] * 0.8 + rng.uniform(-0.25, 0.25, size=M)

    # Ensure initial/final attitudes are Sun-safe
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
            # Check body +x dot sun_dir < cos_sun_ko - 0.18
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
        xf[i, 6:10] = _safe_quat()

    # Central KOZ sphere near origin (sized so M=5 chords also intersect!)
    koz_c = np.array([rng.uniform(-0.28, 0.28), rng.uniform(-0.28, 0.28), rng.uniform(-0.20, 0.20)])
    koz_R = float(rng.uniform(0.92, 1.08) if M == 5 else rng.uniform(0.72, 0.90))
    d_min = float(rng.uniform(0.78, 0.94))

    # Beacon A and Beacon B placed on opposite sides of the LVLH +z / lateral sky
    b_az = s_az + math.pi * 0.5 + rng.uniform(-0.4, 0.4)
    beacon_A = np.array([5.5 * math.cos(b_az), 5.5 * math.sin(b_az), 7.5])
    beacon_B = np.array([-5.5 * math.cos(b_az), -5.5 * math.sin(b_az), 7.5])
    cos_beacon = math.cos(math.radians(34.0))

    T = float(rng.uniform(11.0, 12.6))
    return SwarmProblem(
        seed=seed,
        M=M,
        T=T,
        x0=x0,
        xf=xf,
        d_min=d_min,
        koz_c=koz_c,
        koz_R=koz_R,
        sun_dir=sun_dir,
        cos_sun_ko=cos_sun_ko,
        beacon_A=beacon_A,
        beacon_B=beacon_B,
        cos_beacon=cos_beacon,
    )


def _quat_align_z(target_dir: np.ndarray, sun_dir: np.ndarray) -> np.ndarray:
    """Build unit quaternion whose body +z aligns with target_dir (trying to keep +x away from sun)."""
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


def swarm_geom_init(prob: SwarmProblem, mode: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fast (<2 ms) geometric + SLERP initializations for 6-DoF swarm."""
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
        dxy = rf[0:2] - r0[0:2]
        dn = max(np.linalg.norm(dxy), 1e-6)
        n_perp = np.array([-dxy[1] / dn, dxy[0] / dn])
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
            # All go CCW arc around origin in xy
            th0 = math.atan2(r0[1], r0[0])
            thf = math.atan2(rf[1], rf[0])
            dth = (thf - th0) % (2.0 * math.pi)
            th = th0 + s * dth
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.35 * bump
            r[:, 0] = rad * np.cos(th)
            r[:, 1] = rad * np.sin(th)
            r[:, 2] += 0.5 * z_sgn * bump
            beacon_choice = 1 if i % 2 == 0 else -1
        elif mode == 6:
            th0 = math.atan2(r0[1], r0[0])
            thf = math.atan2(rf[1], rf[0])
            dth = -((th0 - thf) % (2.0 * math.pi))
            th = th0 + s * dth
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.35 * bump
            r[:, 0] = rad * np.cos(th)
            r[:, 1] = rad * np.sin(th)
            r[:, 2] -= 0.5 * z_sgn * bump
            beacon_choice = -1 if i % 2 == 0 else 1
        else:
            rng = np.random.default_rng(prob.seed * 100 + mode * 17 + i)
            r[:, 0:2] += (rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.8) * bump)[:, None] * n_perp[None, :]
            r[:, 2] += rng.uniform(-1.3, 1.3) * bump
            beacon_choice = int(rng.choice([-1, 1]))

        r[0] = r0
        r[-1] = rf
        v = np.gradient(r, dt, axis=0)
        v[0] = prob.x0[i, 3:6]
        v[-1] = prob.xf[i, 3:6]

        # Midpoint attitude aimed at chosen beacon during STL window
        r_mid = r[B_N // 2]
        b_tgt = prob.beacon_A if beacon_choice > 0 else prob.beacon_B
        q_mid = _quat_align_z(b_tgt - r_mid, prob.sun_dir)
        s1 = np.linspace(0.0, 1.0, B_N // 2 + 1)
        q1 = quat_slerp(prob.x0[i, 6:10], q_mid, s1)
        q2 = quat_slerp(q_mid, prob.xf[i, 6:10], s1)
        q = np.concatenate([q1, q2[1:]], axis=0)

        X[:, i, 0:3] = r
        X[:, i, 3:6] = v
        X[:, i, 6:10] = q
    return X, U


def swarm_detect_branches(X: np.ndarray, prob: SwarmProblem) -> Tuple[np.ndarray, np.ndarray]:
    """Detect active beacon choice (+1 A / -1 B) and KOZ bypass side (+1/-1) per spacecraft."""
    M = prob.M
    b_branch = np.ones(M, dtype=np.int32)
    k_branch = np.zeros(M, dtype=np.int32)
    for i in range(M):
        # Average margin across STL window nodes
        r_w = X[B_STL_K0 : B_STL_K1 + 1, i, 0:3]
        q_w = quat_norm_batch(X[B_STL_K0 : B_STL_K1 + 1, i, 6:10])
        bz = quat_rot_vec(q_w, np.array([0.0, 0.0, 1.0]))
        la = prob.beacon_A - r_w
        lb = prob.beacon_B - r_w
        la /= np.maximum(np.linalg.norm(la, axis=-1, keepdims=True), 1e-10)
        lb /= np.maximum(np.linalg.norm(lb, axis=-1, keepdims=True), 1e-10)
        sa = float(np.mean(np.sum(bz * la, axis=-1)))
        sb = float(np.mean(np.sum(bz * lb, axis=-1)))
        b_branch[i] = 1 if sa >= sb else -1

        # KOZ bypass side at closest approach
        ri = X[:, i, 0:3]
        idx = int(np.argmin(np.linalg.norm(ri - prob.koz_c, axis=1)))
        u0 = prob.xf[i, 0:2] - prob.x0[i, 0:2]
        nu = np.linalg.norm(u0)
        n_p = np.array([-u0[1], u0[0]]) / nu if nu > 1e-6 else np.array([0.0, 1.0])
        proj = float(np.dot(ri[idx, 0:2] - prob.koz_c[0:2], n_p))
        if abs(proj) > 0.05:
            k_branch[i] = 1 if proj >= 0.0 else -1
    return b_branch, k_branch


def _b_linearize_all(
    X: np.ndarray,  # (N, M, 13)
    U: np.ndarray,  # (N, M, 6)
    prob: SwarmProblem,
    c: float,
    beacon_branch: Optional[np.ndarray],
    koz_branch: Optional[np.ndarray],
    n_sub: int = 6,
):
    """
    Fast vectorized linearization for Scenario B:
      - Per-spacecraft dynamics are decoupled -> only 19 perturbations batched over (M, K)!
      - Constraints evaluated at nodes + peak inter-sample substep cuts!
      - Analytical/fast-FD Jacobians of constraints wrt only involved spacecraft(s).
    """
    M = prob.M
    K = B_N - 1
    dt = prob.T / K
    eps = 1e-5
    n_pairs = M * (M - 1) // 2
    n_g = n_pairs + 3 * M

    # Nominal propagation + substeps for peak inter-sample cuts
    h = dt / n_sub
    x_cur = X[:-1].copy()  # (K, M, 13)
    u0 = U[:-1]
    u1 = U[1:]
    du = u1 - u0
    g_peak = np.full((K, n_g), -1e9, dtype=np.float64)
    s_peak = np.zeros((K, n_g), dtype=np.float64)
    x_peak = np.zeros((K, n_g, M, B_NS), dtype=np.float64)
    y_ct = np.zeros(K, dtype=np.float64)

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
        # Evaluate constraints per interval k (STL active on k in [B_STL_K0, B_STL_K1-1])
        for k in range(K):
            in_win = (B_STL_K0 <= k < B_STL_K1)
            gc, gs, gk, gst = _b_eval_constraints_frame(
                x_cur[k], prob, in_win, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
            )
            gk_all = _b_stack_g(gc, gs, gk, gst)
            y_ct[k] += h * float(np.sum(np.maximum(0.0, gk_all) ** 2))
            better = gk_all > g_peak[k]
            if np.any(better):
                g_peak[k, better] = gk_all[better]
                s_peak[k, better] = tau1
                x_peak[k, better] = x_cur[k]

    x_end = x_cur  # (K, M, 13)

    # Batched decoupled dynamics Jacobians: 25 perturbations = 13 + 6 + 6
    n_pert = B_NS + 2 * B_NU_I
    Xp = np.repeat(X[:-1][None, :, :, :], n_pert, axis=0)
    U0p = np.repeat(U[:-1][None, :, :, :], n_pert, axis=0)
    U1p = np.repeat(U[1:][None, :, :, :], n_pert, axis=0)
    for j in range(B_NS):
        Xp[j, ..., j] += eps
    for j in range(B_NU_I):
        U0p[B_NS + j, ..., j] += eps
        U1p[B_NS + B_NU_I + j, ..., j] += eps

    xc = Xp.reshape(n_pert * K * M, B_NS)
    u0f = U0p.reshape(n_pert * K * M, B_NU_I)
    u1f = U1p.reshape(n_pert * K * M, B_NU_I)
    xc = _b_rk4_step_all(xc, u0f, u1f, dt, n_sub=n_sub)
    xcp = xc.reshape(n_pert, K, M, B_NS)

    A_mat = np.zeros((K, M, B_NS, B_NS), dtype=np.float64)
    B_mat = np.zeros((K, M, B_NS, B_NU_I), dtype=np.float64)
    C_mat = np.zeros((K, M, B_NS, B_NU_I), dtype=np.float64)
    for j in range(B_NS):
        A_mat[..., j] = (xcp[j] - x_end) / eps
    for j in range(B_NU_I):
        B_mat[..., j] = (xcp[B_NS + j] - x_end) / eps
        C_mat[..., j] = (xcp[B_NS + B_NU_I + j] - x_end) / eps

    # Nodal constraint values
    g_node = np.zeros((B_N, n_g), dtype=np.float64)
    for k in range(B_N):
        in_win = (B_STL_K0 <= k <= B_STL_K1)
        gc, gs, gk, gst = _b_eval_constraints_frame(
            X[k], prob, in_win, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        g_node[k] = _b_stack_g(gc, gs, gk, gst)

    return x_end, y_ct, A_mat, B_mat, C_mat, g_node, g_peak, s_peak, x_peak


def _b_single_g_grad(
    xm: np.ndarray,  # (M, 13)
    prob: SwarmProblem,
    g_idx: int,
    in_win: bool,
    c: float,
    beacon_branch: Optional[np.ndarray],
    koz_branch: Optional[np.ndarray],
    pair_list: List[Tuple[int, int]],
) -> List[Tuple[int, np.ndarray]]:
    """Return sparse list of (sc_idx, grad_13) for constraint g_idx at state xm."""
    M = prob.M
    n_pairs = len(pair_list)
    eps = 1e-5
    if g_idx < n_pairs:
        i, j = pair_list[g_idx]
        diff = xm[i, 0:3] - xm[j, 0:3]
        dist = math.sqrt(float(np.dot(diff, diff)) + 1e-12)
        g_r = -diff / (dist * prob.d_min)
        gi = np.zeros(B_NS, dtype=np.float64)
        gj = np.zeros(B_NS, dtype=np.float64)
        gi[0:3] = g_r
        gj[0:3] = -g_r
        return [(i, gi), (j, gj)]
    rem = g_idx - n_pairs
    grp = rem // M
    i = rem % M
    # Single-spacecraft constraint (sun=0, koz=1, stl=2) -> tiny 13-dim FD (or 3/4 dim!)
    if grp == 0:  # sun: depends only on q (6..9)
        dims = (6, 7, 8, 9)
    elif grp == 1:  # koz: depends only on r (0..2)
        dims = (0, 1, 2)
    else:  # stl: depends on r (0..2) and q (6..9)
        dims = (0, 1, 2, 6, 7, 8, 9)

    def _eval_one(xi: np.ndarray) -> float:
        x_tmp = xm.copy()
        x_tmp[i] = xi
        gc, gs, gk, gst = _b_eval_constraints_frame(
            x_tmp, prob, in_win, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        if grp == 0:
            return float(gs[i])
        elif grp == 1:
            return float(gk[i])
        else:
            return float(gst[i])

    g0 = _eval_one(xm[i])
    grad = np.zeros(B_NS, dtype=np.float64)
    for d in dims:
        xp = xm[i].copy()
        xp[d] += eps
        grad[d] = (_eval_one(xp) - g0) / eps
    return [(i, grad)]


def swarm_verify_dop853(
    X: np.ndarray,
    U: np.ndarray,
    prob: SwarmProblem,
    n_dense: int = 2001,
) -> Dict[str, Any]:
    """Independent DOP853 verification (rtol=1e-9, atol=1e-11, >=2001 dense points)."""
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

    # Spacecraft are dynamically decoupled -> integrate all M in one state vector
    def ode(t: float, y: np.ndarray) -> np.ndarray:
        xm = y.reshape(M, B_NS)
        um = u_foh(t)
        return _b_f_batch(xm, um).reshape(-1)

    sol = solve_ivp(ode, (0.0, prob.T), prob.x0.reshape(-1).copy(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success or sol.y.shape[1] != t_eval.size:
        return {"ok": False, "max_ct_viol": float("inf"), "ct_viol_flag": True, "term_err": float("inf")}

    Xt = sol.y.T.reshape(t_eval.size, M, B_NS)
    Xt[..., 6:10] = quat_norm_batch(Xt[..., 6:10])
    gc, gs, gk, _ = _b_eval_constraints_frame(Xt, prob, in_stl_window=False, c=1e-4, margin=0.0, exact=True)
    max_col = float(np.max(np.maximum(0.0, gc)))
    max_sun = float(np.max(np.maximum(0.0, gs)))
    max_koz = float(np.max(np.maximum(0.0, gk)))
    win_mask = (t_eval >= t1 - 1e-9) & (t_eval <= t2 + 1e-9)
    _, _, _, gst_w = _b_eval_constraints_frame(Xt[win_mask], prob, in_stl_window=True, c=1e-4, margin=0.0, exact=True)
    max_stl = float(np.max(np.maximum(0.0, gst_w)))
    max_ct = max(max_col, max_sun, max_koz, max_stl)

    pos_err = float(np.max(np.linalg.norm(Xt[-1, :, 0:3] - prob.xf[:, 0:3], axis=1)))
    vel_err = float(np.max(np.linalg.norm(Xt[-1, :, 3:6] - prob.xf[:, 3:6], axis=1)))
    att_err = float(max(quat_angle_err(Xt[-1, i, 6:10], prob.xf[i, 6:10]) for i in range(M)))
    w_err = float(np.max(np.linalg.norm(Xt[-1, :, 10:13] - prob.xf[:, 10:13], axis=1)))
    term_err = max(pos_err, vel_err, att_err, w_err)

    # Fuel = total integrated delta-v across fleet
    a_mag = np.linalg.norm(U[:, :, 0:3], axis=-1)
    fuel = float(dt * np.sum(0.5 * (a_mag[:-1] + a_mag[1:])))
    return {
        "ok": True,
        "max_ct_viol": max_ct,
        "max_col": max_col,
        "max_sun": max_sun,
        "max_koz": max_koz,
        "max_stl": max_stl,
        "ct_viol_flag": bool(max_ct > 1e-4),
        "pos_err": pos_err,
        "vel_err": vel_err,
        "att_err": att_err,
        "w_err": w_err,
        "term_err": term_err,
        "fuel": fuel,
    }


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
):
    x_end, y_ct, A_mat, B_mat, C_mat, g_node, g_peak, s_peak, x_peak = lin_data
    M = prob.M
    N = B_N
    K = N - 1
    dt = prob.T / K
    pair_list = [(i, j) for i in range(M) for j in range(i + 1, M)]
    n_pairs = len(pair_list)
    n_g = n_pairs + 3 * M

    # Collect active nodal and inter-sample peak constraints (sparse!)
    active_node = []
    for k in range(1, N - 1):
        in_win = (B_STL_K0 <= k <= B_STL_K1)
        for gi in range(n_g):
            # Include if within margin buffer (all active + near-active constraints)
            if gi >= n_pairs + 2 * M and not in_win:
                continue
            if g_node[k, gi] > -0.35:
                active_node.append((k, gi, in_win))

    active_peak = []
    for k in range(K):
        in_win = (B_STL_K0 <= k < B_STL_K1)
        for gi in range(n_g):
            if gi >= n_pairs + 2 * M and not in_win:
                continue
            if g_peak[k, gi] > -0.04:
                active_peak.append((k, gi, in_win))

    n_an = len(active_node)
    n_ap = len(active_peak)

    # Variable layout:
    #   X: N * M * 13
    #   U: N * M * 6
    #   V: K * M * 13
    #   tv: K * M * 13
    #   s_n: n_an
    #   s_p: n_ap
    #   sig_a: N * M  (acceleration norm epigraph)
    #   sig_t: N * M  (tiny torque norm epigraph)
    nx_tot = M * B_NS
    nu_tot = M * B_NU_I
    off_X = 0
    off_U = N * nx_tot
    off_V = off_U + N * nu_tot
    off_tv = off_V + K * nx_tot
    off_sn = off_tv + K * nx_tot
    off_sp = off_sn + n_an
    off_sa = off_sp + n_ap
    off_st = off_sa + N * M
    n_var = off_st + N * M

    def idx_x(k: int, i: int) -> int:
        return off_X + (k * M + i) * B_NS

    def idx_u(k: int, i: int) -> int:
        return off_U + (k * M + i) * B_NU_I

    c_obj = np.zeros(n_var, dtype=np.float64)
    for k in range(N):
        wt = 0.5 if (k == 0 or k == N - 1) else 1.0
        for i in range(M):
            c_obj[off_sa + k * M + i] = dt * wt
            c_obj[off_st + k * M + i] = 0.12 * dt * wt
    c_obj[off_tv:off_sn] = w_dyn
    c_obj[off_sn:off_sp] = w_ct
    c_obj[off_sp:off_sa] = w_ct * 1.25

    # Equalities: initial state, final state, decoupled dynamics defects
    eq_b = _SparseBuilder()
    b_eq_list = []
    r_eq = 0

    eq_b.add_eye(r_eq, off_X, nx_tot, 1.0)
    b_eq_list.append(prob.x0.reshape(-1))
    r_eq += nx_tot

    eq_b.add_eye(r_eq, off_X + (N - 1) * nx_tot, nx_tot, 1.0)
    b_eq_list.append(prob.xf.reshape(-1))
    r_eq += nx_tot

    for k in range(K):
        for i in range(M):
            eq_b.add_eye(r_eq, idx_x(k + 1, i), B_NS, 1.0)
            eq_b.add_block(r_eq, idx_x(k, i), -A_mat[k, i])
            eq_b.add_block(r_eq, idx_u(k, i), -B_mat[k, i])
            eq_b.add_block(r_eq, idx_u(k + 1, i), -C_mat[k, i])
            eq_b.add_eye(r_eq, off_V + (k * M + i) * B_NS, B_NS, -1.0)
            rhs = x_end[k, i] - A_mat[k, i] @ X[k, i] - B_mat[k, i] @ U[k, i] - C_mat[k, i] @ U[k + 1, i]
            b_eq_list.append(rhs)
            r_eq += B_NS

    A_eq = eq_b.to_csc(r_eq, n_var)
    b_eq = np.concatenate(b_eq_list)

    # Linear inequalities
    lin_b = _SparseBuilder()
    h_lin_list: List[float] = []
    r_lin = 0

    # |V| <= tv
    n_vk = K * nx_tot
    lin_b.add_eye(r_lin, off_V, n_vk, 1.0)
    lin_b.add_eye(r_lin, off_tv, n_vk, -1.0)
    h_lin_list.extend([0.0] * n_vk)
    r_lin += n_vk
    lin_b.add_eye(r_lin, off_V, n_vk, -1.0)
    lin_b.add_eye(r_lin, off_tv, n_vk, -1.0)
    h_lin_list.extend([0.0] * n_vk)
    r_lin += n_vk

    # Slacks >= 0
    if n_an + n_ap > 0:
        lin_b.add_eye(r_lin, off_sn, n_an + n_ap, -1.0)
        h_lin_list.extend([0.0] * (n_an + n_ap))
        r_lin += n_an + n_ap

    # Trust region box
    x_sc = np.array([1.2, 1.2, 1.2, 0.8, 0.8, 0.8, 0.45, 0.45, 0.45, 0.45, 0.8, 0.8, 0.8])
    u_sc = np.array([0.45, 0.45, 0.45, 0.25, 0.25, 0.25])
    dx_b = r_tr * x_sc
    du_b = r_tr * u_sc
    for k in range(N):
        if 0 < k < N - 1:
            for i in range(M):
                base = idx_x(k, i)
                for j in range(B_NS):
                    lin_b.add_scalar(r_lin, base + j, 1.0)
                    h_lin_list.append(X[k, i, j] + dx_b[j])
                    r_lin += 1
                    lin_b.add_scalar(r_lin, base + j, -1.0)
                    h_lin_list.append(-X[k, i, j] + dx_b[j])
                    r_lin += 1
        for i in range(M):
            base = idx_u(k, i)
            for j in range(B_NU_I):
                lin_b.add_scalar(r_lin, base + j, 1.0)
                h_lin_list.append(U[k, i, j] + du_b[j])
                r_lin += 1
                lin_b.add_scalar(r_lin, base + j, -1.0)
                h_lin_list.append(-U[k, i, j] + du_b[j])
                r_lin += 1

    # Active nodal constraints
    for a_i, (k, gi, in_win) in enumerate(active_node):
        grads = _b_single_g_grad(X[k], prob, gi, in_win, c, beacon_branch, koz_branch, pair_list)
        rhs = -float(g_node[k, gi])
        for sc_i, gvec in grads:
            lin_b.add_row_vec(r_lin, idx_x(k, sc_i), gvec)
            rhs += float(gvec @ X[k, sc_i])
        lin_b.add_scalar(r_lin, off_sn + a_i, -1.0)
        h_lin_list.append(rhs)
        r_lin += 1

    # Active peak inter-sample cuts
    for a_i, (k, gi, in_win) in enumerate(active_peak):
        alpha = float(s_peak[k, gi])
        w0, w1 = 1.0 - alpha, alpha
        xpk = x_peak[k, gi]
        grads = _b_single_g_grad(xpk, prob, gi, in_win, c, beacon_branch, koz_branch, pair_list)
        rhs = -float(g_peak[k, gi])
        for sc_i, gvec in grads:
            lin_b.add_row_vec(r_lin, idx_x(k, sc_i), w0 * gvec)
            lin_b.add_row_vec(r_lin, idx_x(k + 1, sc_i), w1 * gvec)
            x_int = w0 * X[k, sc_i] + w1 * X[k + 1, sc_i]
            rhs += float(gvec @ x_int)
        lin_b.add_scalar(r_lin, off_sp + a_i, -1.0)
        h_lin_list.append(rhs)
        r_lin += 1

    G_lin = lin_b.to_csc(r_lin, n_var)
    h_lin = np.array(h_lin_list, dtype=np.float64)

    # SOCs: ||a|| <= sig_a <= a_max, ||tau|| <= sig_t <= tau_max, ||w|| <= w_max
    soc_b = _SparseBuilder()
    h_soc_list: List[float] = []
    soc_dims: List[int] = []
    r_soc = 0
    for k in range(N):
        for i in range(M):
            ub = idx_u(k, i)
            # ||a|| <= sig_a
            soc_b.add_scalar(r_soc, off_sa + k * M + i, -1.0)
            for j in range(3):
                soc_b.add_scalar(r_soc + 1 + j, ub + j, -1.0)
            h_soc_list.extend([0.0, 0.0, 0.0, 0.0])
            soc_dims.append(4)
            r_soc += 4
            # ||a|| <= B_A_MAX
            for j in range(3):
                soc_b.add_scalar(r_soc + 1 + j, ub + j, -1.0)
            h_soc_list.extend([B_A_MAX, 0.0, 0.0, 0.0])
            soc_dims.append(4)
            r_soc += 4
            # ||tau|| <= sig_t
            soc_b.add_scalar(r_soc, off_st + k * M + i, -1.0)
            for j in range(3):
                soc_b.add_scalar(r_soc + 1 + j, ub + 3 + j, -1.0)
            h_soc_list.extend([0.0, 0.0, 0.0, 0.0])
            soc_dims.append(4)
            r_soc += 4
            # ||tau|| <= B_TAU_MAX
            for j in range(3):
                soc_b.add_scalar(r_soc + 1 + j, ub + 3 + j, -1.0)
            h_soc_list.extend([B_TAU_MAX, 0.0, 0.0, 0.0])
            soc_dims.append(4)
            r_soc += 4
            if 0 < k < N - 1:
                xb = idx_x(k, i)
                for j in range(3):
                    soc_b.add_scalar(r_soc + 1 + j, xb + 10 + j, -1.0)
                h_soc_list.extend([B_W_MAX, 0.0, 0.0, 0.0])
                soc_dims.append(4)
                r_soc += 4

    G_soc = soc_b.to_csc(r_soc, n_var)
    h_soc = np.array(h_soc_list, dtype=np.float64)

    ok, z, _, ipm_it, status = _solve_conic_raw(
        n_var, c_obj, A_eq, b_eq, G_lin, h_lin, G_soc, h_soc, soc_dims, PRIMARY_SOLVER
    )
    if not ok:
        return None
    Xn = z[off_X:off_U].reshape(N, M, B_NS)
    Un = z[off_U:off_V].reshape(N, M, B_NU_I)
    Xn[..., 6:10] = quat_norm_batch(Xn[..., 6:10])
    V_new = z[off_V:off_tv]
    sn_new = z[off_sn:off_sp] if n_an > 0 else np.zeros(0)
    sp_new = z[off_sp:off_sa] if n_ap > 0 else np.zeros(0)
    v_l1 = float(np.sum(np.abs(V_new)))
    s_l1 = float(np.sum(np.maximum(0.0, sn_new)) + np.sum(np.maximum(0.0, sp_new)))
    return Xn, Un, v_l1, s_l1, ipm_it, status


def swarm_run_ct_scvx(
    prob: SwarmProblem,
    X_init: np.ndarray,
    U_init: np.ndarray,
    c_schedule: List[float],
    beacon_branch: Optional[np.ndarray] = None,
    koz_branch: Optional[np.ndarray] = None,
    max_iters: int = 24,
    time_budget_s: float = 5.0,
    ood_abort_check: bool = False,
    eps_feas_abort: float = 0.25,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X = X_init.copy()
    U = U_init.copy()
    X[..., 6:10] = quat_norm_batch(X[..., 6:10])
    X[0] = prob.x0.copy()
    X[-1] = prob.xf.copy()

    r_tr = 1.2
    w_dyn = 35.0
    w_ct = 95.0
    c_final = float(c_schedule[-1])
    dt = prob.T / (B_N - 1)
    n_sub = 6

    def _merit(Xc: np.ndarray, Uc: np.ndarray, c_val: float):
        xe = _b_rk4_step_all(Xc[:-1], Uc[:-1], Uc[1:], dt, n_sub=n_sub)
        dyn_def = float(np.sum(np.abs(xe - Xc[1:])))
        # Node + mid-interval CT check
        nod_viol = 0.0
        for k in range(1, B_N - 1):
            in_win = (B_STL_K0 <= k <= B_STL_K1)
            gc, gs, gk, gst = _b_eval_constraints_frame(
                Xc[k], prob, in_win, c_val, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
            )
            nod_viol += float(np.sum(np.maximum(0.0, _b_stack_g(gc, gs, gk, gst))))
        a_mag = np.linalg.norm(Uc[..., 0:3], axis=-1)
        fuel = float(dt * np.sum(0.5 * (a_mag[:-1] + a_mag[1:])))
        J = fuel + w_dyn * dyn_def + w_ct * nod_viol
        return J, dyn_def, nod_viol, fuel

    converged = False
    aborted_ood = False
    iters_done = 0
    ipm_total = 0
    last_def = float("inf")
    c_idx = 0

    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        c_cur = float(c_schedule[min(c_idx, len(c_schedule) - 1)])
        lin_data = _b_linearize_all(X, U, prob, c_cur, beacon_branch, koz_branch, n_sub=n_sub)
        res = swarm_solve_subproblem(X, U, prob, lin_data, c_cur, beacon_branch, koz_branch, r_tr, w_dyn, w_ct)
        iters_done = it
        if res is None:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break
            continue
        Xn, Un, v_l1, s_l1, ipm_it, _ = res
        ipm_total += ipm_it

        if ood_abort_check and ((it == 1 and (v_l1 > 1.5 or s_l1 > 2.0)) or (it == 2 and (v_l1 > eps_feas_abort or s_l1 > eps_feas_abort * 1.5))):
            aborted_ood = True
            break

        J_old, dyn_old, nv_old, _ = _merit(X, U, c_cur)
        J_new, dyn_new, nv_new, _ = _merit(Xn, Un, c_cur)
        d_step = float(max(np.max(np.abs(Xn - X)), np.max(np.abs(Un - U))))
        pk_new = float(np.sum(np.maximum(0.0, lin_data[6])))

        accepted = (J_new <= J_old + 1e-4) or (dyn_new + nv_new < 0.78 * (dyn_old + nv_old))
        if accepted:
            X, U = Xn, Un
            last_def = dyn_new
            if c_idx < len(c_schedule) - 1:
                if (dyn_new < 0.35 and nv_new < 0.25) or it >= c_idx + 2:
                    c_idx += 1
            if J_new < J_old - 1e-4:
                r_tr = min(2.0, r_tr * 1.3)
            if c_cur <= c_final * 1.01 and dyn_new < 6e-3 and nv_new < 2e-3 and d_step < 0.12:
                # Re-check peak unsmoothed CT on dense substeps before exiting
                lin_chk = _b_linearize_all(X, U, prob, c_final, None, None, n_sub=10)
                if float(np.max(lin_chk[6])) < 2e-3:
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
        "iters": iters_done,
        "ipm_iters": ipm_total,
        "last_def": last_def,
        "X": X,
        "U": U,
        "verify": ver,
    }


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
    dq = quat_from_rotvec(rv)
    X[1:-1, :, 6:10] = quat_norm_batch(quat_mul(X[1:-1, :, 6:10], dq))
    U += rng.normal(0.0, sigma, size=U.shape) * s_u[None, None, :]

    if cross_boundary:
        # Deliberately flip 1 spacecraft's STL beacon pointing in window + nudge midpoint across KOZ
        i = int(rng.integers(0, M))
        b_ref, _ = swarm_detect_branches(X_ref, prob)
        other_b = prob.beacon_B if b_ref[i] > 0 else prob.beacon_A
        s = np.linspace(0.0, 1.0, B_N)
        bump = np.exp(-((s - 0.5) / 0.16) ** 2)
        bump[0] = 0.0
        bump[-1] = 0.0
        r_mid = X_ref[B_N // 2, i, 0:3]
        to_koz = prob.koz_c - r_mid
        X[:, i, 0:3] += (1.35 * bump)[:, None] * to_koz[None, :]
        q_other = _quat_align_z(other_b - r_mid, prob.sun_dir)
        for k in range(B_STL_K0, B_STL_K1 + 1):
            X[k, i, 6:10] = q_other

    X[0] = prob.x0.copy()
    X[-1] = prob.xf.copy()
    return X, U


_B_HOMO_STD = [0.55, 0.25, 0.10, 0.035, 0.012, 0.004]
_B_HOMO_ADAPT_LIGHT = [0.22, 0.07, 0.020, 0.004]
_B_HOMO_ADAPT_HEAVY = [0.55, 0.22, 0.08, 0.022, 0.004]
_B_C_FINAL = [0.004]


def _worker_b_ref(args: Tuple[int, float]) -> Dict[str, Any]:
    seed, budget_s = args
    prob = generate_swarm_problem(seed)
    t0 = time.perf_counter()
    best = None
    best_fuel = float("inf")
    for mode in range(10):
        rem = budget_s - (time.perf_counter() - t0)
        if rem <= 0.4:
            break
        Xi, Ui = swarm_geom_init(prob, mode)
        res = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=32, time_budget_s=min(6.5, rem))
        if res["converged"] and res["verify"] is not None and not res["verify"]["ct_viol_flag"]:
            f = res["verify"]["fuel"]
            if f < best_fuel:
                best_fuel = f
                best = res
            if best is not None and (mode >= 2 or (mode >= 1 and (time.perf_counter() - t0) > 4.5)):
                break
    b_br, k_br = swarm_detect_branches(best["X"], prob) if best is not None else (None, None)
    return {
        "seed": seed,
        "M": prob.M,
        "solved": best is not None,
        "fuel": best_fuel if best is not None else None,
        "X": best["X"] if best is not None else None,
        "U": best["U"] if best is not None else None,
        "beacon_branch": b_br,
        "koz_branch": k_br,
        "max_ct_viol": best["verify"]["max_ct_viol"] if best is not None else None,
        "ref_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _worker_b_v0_single(args: Tuple[int, int]) -> Dict[str, Any]:
    seed, mode = args
    prob = generate_swarm_problem(seed)
    t_gen0 = time.perf_counter()
    Xi, Ui = swarm_geom_init(prob, mode)
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    res = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=30, time_budget_s=8.0)
    return {
        "mode": mode,
        "converged": res["converged"],
        "elapsed_ms": gen_ms + res["elapsed_ms"],
        "iters": res["iters"],
        "fuel": res["verify"]["fuel"] if res["verify"] is not None else None,
        "ct_viol_flag": res["verify"]["ct_viol_flag"] if res["verify"] is not None else False,
        "max_ct_viol": res["verify"]["max_ct_viol"] if res["verify"] is not None else None,
    }


# ---------------------------------------------------------------------------
# 7. Statistics, Reporting & Automatic Verdict Logic
# ---------------------------------------------------------------------------
def summarize_records(recs: List[Dict[str, Any]], ref_fuels: Dict[int, float]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0, "conv_pct": 0.0, "med_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0,
                "med_iters": 0.0, "fuel_gap_pct": 0.0, "ct_viol_pct": 0.0, "max_ct_viol": 0.0}
    conv = [r for r in recs if r["converged"]]
    times_all = [r["elapsed_ms"] for r in recs]
    iters_all = [r["iters"] for r in recs]
    fuel_gaps = []
    ct_viols = []
    ct_flags = 0
    for r in conv:
        rf = ref_fuels.get(r["seed"])
        if rf is not None and rf > 1e-6 and r.get("fuel") is not None:
            fuel_gaps.append(100.0 * (r["fuel"] - rf) / rf)
        mv = r.get("max_ct_viol")
        if mv is not None:
            ct_viols.append(mv)
        if r.get("ct_viol_flag"):
            ct_flags += 1
    return {
        "n": n,
        "n_conv": len(conv),
        "conv_pct": round(100.0 * len(conv) / n, 2),
        "med_ms": round(float(np.median(times_all)), 2),
        "p95_ms": round(float(np.percentile(times_all, 95)), 2),
        "p99_ms": round(float(np.percentile(times_all, 99)), 2),
        "med_iters": round(float(np.median(iters_all)), 2),
        "fuel_gap_pct": round(float(np.median(fuel_gaps)) if fuel_gaps else float("nan"), 2),
        "ct_viol_pct": round(100.0 * ct_flags / len(conv), 2) if conv else 0.0,
        "max_ct_viol": float(f"{(max(ct_viols) if ct_viols else 0.0):.3e}"),
    }


def print_table(title: str, rows: List[Tuple[str, Dict[str, Any]]]):
    print(f"\n=== {title} ===", flush=True)
    hdr = f"{'Variant':<20} {'Conv %':>7} {'Med ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'Med It':>7} {'FuelGap%':>9} {'CTViol%':>8} {'MaxCTViol':>11}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name, s in rows:
        fg = f"{s['fuel_gap_pct']:+.2f}" if math.isfinite(s["fuel_gap_pct"]) else "n/a"
        print(
            f"{name:<20} {s['conv_pct']:>7.2f} {s['med_ms']:>8.1f} {s['p95_ms']:>8.1f} "
            f"{s['p99_ms']:>8.1f} {s['med_iters']:>7.1f} {fg:>9} {s['ct_viol_pct']:>8.2f} {s['max_ct_viol']:>11.2e}",
            flush=True,
        )


def compute_verdict(res_a: Optional[Dict[str, Any]], res_b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def _eval_one(sc: Optional[Dict[str, Any]], v0_key: str) -> Dict[str, Any]:
        if sc is None or "summary" not in sc:
            return {"available": False}
        sm = sc["summary"]
        v0 = sm[v0_key]
        v1 = sm["V1@15%"]
        v2 = sm["V2@15%"]
        v3 = sm["V3@15%"]

        v0_struggles = (v0["conv_pct"] < 75.0) or (v0["med_ms"] > 200.0)
        # Check V3 or V2 beating V1 at 15% noise
        v3_spd = v1["med_ms"] / max(v3["med_ms"], 1e-6)
        v2_spd = v1["med_ms"] / max(v2["med_ms"], 1e-6)
        v3_conv_gain = v3["conv_pct"] - v1["conv_pct"]
        v2_conv_gain = v2["conv_pct"] - v1["conv_pct"]
        beats_v1 = (v3_spd >= 1.5) or (v3_conv_gain >= 10.0) or (v2_spd >= 1.5) or (v2_conv_gain >= 10.0)
        ct_ok = (v3["ct_viol_pct"] == 0.0) and (v2["ct_viol_pct"] == 0.0)
        p99_ok = v3["p99_ms"] <= v0["p99_ms"]
        full_go = v0_struggles and beats_v1 and ct_ok and p99_ok

        # Pivot check
        v1_vs_v0_spd = v0["med_ms"] / max(v1["med_ms"], 1e-6)
        v23_best_spd = max(v2_spd, v3_spd)
        v23_best_conv = max(v2_conv_gain, v3_conv_gain)
        pivot = (
            v0_struggles
            and (v1["conv_pct"] >= 95.0)
            and (v1_vs_v0_spd >= 3.0)
            and (v23_best_spd < 1.15)
            and (v23_best_conv < 1.5)
        )
        return {
            "v0_key": v0_key,
            "v0_struggles": v0_struggles,
            "v3_vs_v1_speedup": round(v3_spd, 3),
            "v2_vs_v1_speedup": round(v2_spd, 3),
            "v3_vs_v1_conv_pp": round(v3_conv_gain, 2),
            "v2_vs_v1_conv_pp": round(v2_conv_gain, 2),
            "v1_vs_v0_speedup": round(v1_vs_v0_spd, 3),
            "beats_v1": beats_v1,
            "ct_ok": ct_ok,
            "p99_ok": p99_ok,
            "full_go": full_go,
            "pivot": pivot,
        }

    # Evaluate against strongest classical rival V0 (par-4), and also log V0 (seq)
    if res_a is not None:
        v0a_par = res_a["summary"]["V0 (par-4)"]
        v0a_seq = res_a["summary"]["V0 (seq)"]
        if v0a_par["conv_pct"] >= 92.0 and v0a_par["med_ms"] < 60.0:
            out["scenario_a_flag"] = "SCENARIO A: TOO EASY (NO-GO FOR PDG, FOCUS ON SWARM B)"
        else:
            out["scenario_a_flag"] = "SCENARIO A: NON-TRIVIAL"
        out["scenario_a_check_par4"] = _eval_one(res_a, "V0 (par-4)")
        out["scenario_a_check_seq"] = _eval_one(res_a, "V0 (seq)")

    if res_b is not None:
        out["scenario_b_check_par4"] = _eval_one(res_b, "V0 (par-4)")
        out["scenario_b_check_seq"] = _eval_one(res_b, "V0 (seq)")

    def _final_label(suffix: str) -> str:
        ca = out.get(f"scenario_a_check_{suffix}", {})
        cb = out.get(f"scenario_b_check_{suffix}", {})
        if ca.get("full_go") or cb.get("full_go"):
            return "VERDICT: FULL GO"
        if ca.get("pivot") or cb.get("pivot"):
            return "VERDICT: PIVOT (DROP HOMOTOPY/BRANCH HEADS; DO VARIABLE-SIZE GRAPH WARM-START FOR SWARM CT-STL-SCVX)"
        return "VERDICT: NO-GO"

    out["final_verdict_vs_par4"] = _final_label("par4")
    out["final_verdict_vs_seq"] = _final_label("seq")
    return out


# ---------------------------------------------------------------------------
# 8. Scenario Runners
# ---------------------------------------------------------------------------
def run_scenario_a(n_problems: int, workers: int, seed_base: int = 1000) -> Dict[str, Any]:
    print(f"\n[Scenario A] Generating offline references for {n_problems} 6-DoF PDG problems (workers={workers})...", flush=True)
    t_all = time.perf_counter()
    seeds = [seed_base + i for i in range(n_problems)]
    ref_args = [(s, 18.0) for s in seeds]

    if workers > 1 and n_problems > 2:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            refs = list(ex.map(_worker_a_ref, ref_args))
    else:
        refs = [_worker_a_ref(a) for a in ref_args]

    solved_refs = [r for r in refs if r["solved"]]
    ref_rate = 100.0 * len(solved_refs) / max(1, n_problems)
    ref_fuels = {r["seed"]: r["fuel"] for r in solved_refs}
    print(f"[Scenario A] Offline ref solved {len(solved_refs)}/{n_problems} ({ref_rate:.2f}%) in {time.perf_counter() - t_all:.1f}s", flush=True)

    # Deterministic boundary-crossing (15%) & OOD wrong-branch (10%) sets
    n_sol = len(solved_refs)
    rng_sel = np.random.default_rng(42001)
    n_cross = int(round(0.15 * n_sol))
    n_ood = max(1, int(round(0.10 * n_sol))) if n_sol >= 5 else 0
    cross_idx = set(rng_sel.choice(n_sol, size=min(n_cross, n_sol), replace=False).tolist()) if n_sol else set()
    ood_idx = set(rng_sel.choice(n_sol, size=min(n_ood, n_sol), replace=False).tolist()) if n_ood else set()

    v0_seq_recs, v0_par_recs, v0_par_all_recs = [], [], []
    v1_5, v1_15, v1_30, v2_15, v3_15 = [], [], [], [], []
    ood_detected = 0
    ood_recovered = 0

    pool = cf.ProcessPoolExecutor(max_workers=4) if (workers >= 2 and n_sol >= 2) else None
    try:
        # Warm up parallel pool so fork/import overhead doesn't distort V0 parallel timing
        if pool is not None:
            list(pool.map(_worker_a_v0_single, [(solved_refs[0]["seed"], 0)] * 4))

        for idx, ref in enumerate(solved_refs):
            seed = ref["seed"]
            prob = generate_pdg_problem(seed)
            Xr, Ur = ref["X"], ref["U"]
            ref_br = ref["branches"]

            # --- V0 (sequential, 1 thread, 4 starts, early-stop on first feasible) ---
            seq_t0 = time.perf_counter()
            seq_conv, seq_it, seq_fuel, seq_ct_flag, seq_max_ct = False, 0, None, False, None
            for mode in range(4):
                Xi, Ui = pdg_geom_init(prob, mode)
                r0 = pdg_run_ct_scvx(prob, Xi, Ui, _A_HOMO_STD, max_iters=42, time_budget_s=7.0)
                seq_it += r0["iters"]
                if r0["converged"] and r0["verify"] is not None:
                    seq_conv = True
                    seq_fuel = r0["verify"]["fuel"]
                    seq_ct_flag = r0["verify"]["ct_viol_flag"]
                    seq_max_ct = r0["verify"]["max_ct_viol"]
                    if not seq_ct_flag:
                        break
            v0_seq_recs.append({
                "seed": seed, "converged": seq_conv, "elapsed_ms": (time.perf_counter() - seq_t0) * 1000.0,
                "iters": seq_it, "fuel": seq_fuel, "ct_viol_flag": seq_ct_flag, "max_ct_viol": seq_max_ct,
            })

            # --- V0 (parallel 4 starts via ProcessPoolExecutor(max_workers=4)) ---
            if pool is not None:
                par_t0 = time.perf_counter()
                futs = [pool.submit(_worker_a_v0_single, (seed, mode)) for mode in range(4)]
                first_feas = None
                first_t = None
                best_par = None
                for fut in cf.as_completed(futs):
                    r_p = fut.result()
                    now_ms = (time.perf_counter() - par_t0) * 1000.0
                    if r_p["converged"] and not r_p["ct_viol_flag"]:
                        if first_feas is None:
                            first_feas = r_p
                            first_t = now_ms
                        if best_par is None or (r_p["fuel"] is not None and r_p["fuel"] < best_par["fuel"]):
                            best_par = r_p
                all_ms = (time.perf_counter() - par_t0) * 1000.0
                if first_feas is not None:
                    v0_par_recs.append({
                        "seed": seed, "converged": True, "elapsed_ms": first_t,
                        "iters": first_feas["iters"], "fuel": first_feas["fuel"],
                        "ct_viol_flag": False, "max_ct_viol": first_feas["max_ct_viol"],
                    })
                    v0_par_all_recs.append({
                        "seed": seed, "converged": True, "elapsed_ms": all_ms,
                        "iters": best_par["iters"], "fuel": best_par["fuel"],
                        "ct_viol_flag": False, "max_ct_viol": best_par["max_ct_viol"],
                    })
                else:
                    v0_par_recs.append({
                        "seed": seed, "converged": False, "elapsed_ms": all_ms,
                        "iters": 24, "fuel": None, "ct_viol_flag": False, "max_ct_viol": None,
                    })
                    v0_par_all_recs.append(v0_par_recs[-1])
            else:
                v0_par_recs.append(v0_seq_recs[-1])
                v0_par_all_recs.append(v0_seq_recs[-1])

            # --- Warm-start perturbations (identical seed per sigma for V1/V2/V3 fairness!) ---
            is_cross = idx in cross_idx
            for sigma, bucket in ((0.05, v1_5), (0.15, v1_15), (0.30, v1_30)):
                rng_p = np.random.default_rng(seed * 31 + int(sigma * 1000))
                Xp, Up = pdg_perturb_warmstart(Xr, Ur, prob, sigma, is_cross, rng_p)
                r1 = pdg_run_ct_scvx(prob, Xp, Up, _A_C_FINAL, branches=None, max_iters=42, time_budget_s=7.0)
                bucket.append({
                    "seed": seed, "converged": r1["converged"], "elapsed_ms": r1["elapsed_ms"],
                    "iters": r1["iters"],
                    "fuel": r1["verify"]["fuel"] if r1["verify"] is not None else None,
                    "ct_viol_flag": r1["verify"]["ct_viol_flag"] if r1["verify"] is not None else False,
                    "max_ct_viol": r1["verify"]["max_ct_viol"] if r1["verify"] is not None else None,
                })
                if sigma == 0.15:
                    # V2@15%: exact same perturbed start + adaptive homotopy c_k
                    sched = _A_HOMO_ADAPT_HEAVY if is_cross else _A_HOMO_ADAPT_LIGHT
                    r2 = pdg_run_ct_scvx(prob, Xp, Up, sched, branches=None, max_iters=42, time_budget_s=7.0)
                    v2_15.append({
                        "seed": seed, "converged": r2["converged"], "elapsed_ms": r2["elapsed_ms"],
                        "iters": r2["iters"],
                        "fuel": r2["verify"]["fuel"] if r2["verify"] is not None else None,
                        "ct_viol_flag": r2["verify"]["ct_viol_flag"] if r2["verify"] is not None else False,
                        "max_ct_viol": r2["verify"]["max_ct_viol"] if r2["verify"] is not None else None,
                    })

                    # V3@15%: exact same perturbed start + active branch pruning + 10% OOD wrong branch + fallback
                    is_ood = idx in ood_idx
                    br_use = (-ref_br[0], ref_br[1]) if is_ood else ref_br
                    t3_0 = time.perf_counter()
                    r3 = pdg_run_ct_scvx(
                        prob, Xp, Up, _A_C_FINAL, branches=br_use,
                        max_iters=42, time_budget_s=7.0, ood_abort_check=True, eps_feas_abort=0.22,
                    )
                    iters3 = r3["iters"]
                    if r3["aborted_ood"] or (not r3["converged"]):
                        if is_ood and r3["aborted_ood"]:
                            ood_detected += 1
                        # Fallback to unpruned CT-SCvx with homotopy (time included!)
                        r3_fb = pdg_run_ct_scvx(prob, Xp, Up, _A_HOMO_STD, branches=None, max_iters=42, time_budget_s=7.0)
                        iters3 += r3_fb["iters"]
                        r3 = r3_fb
                        if is_ood and r3["converged"]:
                            ood_recovered += 1
                    elif is_ood and r3["converged"]:
                        ood_recovered += 1
                    tot3_ms = (time.perf_counter() - t3_0) * 1000.0
                    v3_15.append({
                        "seed": seed, "converged": r3["converged"], "elapsed_ms": tot3_ms,
                        "iters": iters3,
                        "fuel": r3["verify"]["fuel"] if r3["verify"] is not None else None,
                        "ct_viol_flag": r3["verify"]["ct_viol_flag"] if r3["verify"] is not None else False,
                        "max_ct_viol": r3["verify"]["max_ct_viol"] if r3["verify"] is not None else None,
                        "ood": is_ood,
                    })

            if (idx + 1) % 25 == 0 or idx == n_sol - 1:
                print(f"[Scenario A] Evaluated {idx + 1}/{n_sol} problems ({time.perf_counter() - t_all:.1f}s elapsed)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    summary = {
        "V0 (seq)": summarize_records(v0_seq_recs, ref_fuels),
        "V0 (par-4)": summarize_records(v0_par_recs, ref_fuels),
        "V0 (par-4 all)": summarize_records(v0_par_all_recs, ref_fuels),
        "V1@5%": summarize_records(v1_5, ref_fuels),
        "V1@15%": summarize_records(v1_15, ref_fuels),
        "V1@30%": summarize_records(v1_30, ref_fuels),
        "V2@15%": summarize_records(v2_15, ref_fuels),
        "V3@15%": summarize_records(v3_15, ref_fuels),
    }
    return {
        "n_problems": n_problems,
        "n_ref_solved": n_sol,
        "ref_solved_pct": round(ref_rate, 2),
        "n_boundary_cross": len(cross_idx),
        "n_ood": len(ood_idx),
        "ood_detected": ood_detected,
        "ood_recovered": ood_recovered,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "summary": summary,
    }


def run_scenario_b(n_problems: int, workers: int, seed_base: int = 5000) -> Dict[str, Any]:
    print(f"\n[Scenario B] Generating offline references for {n_problems} 6-DoF Swarm problems (workers={workers})...", flush=True)
    t_all = time.perf_counter()
    seeds = [seed_base + i for i in range(n_problems)]
    ref_args = [(s, 18.0) for s in seeds]

    if workers > 1 and n_problems > 2:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            refs = list(ex.map(_worker_b_ref, ref_args))
    else:
        refs = [_worker_b_ref(a) for a in ref_args]

    solved_refs = [r for r in refs if r["solved"]]
    ref_rate = 100.0 * len(solved_refs) / max(1, n_problems)
    ref_fuels = {r["seed"]: r["fuel"] for r in solved_refs}
    m_counts = {m: sum(1 for r in refs if r["M"] == m) for m in (4, 5, 6)}
    print(f"[Scenario B] Offline ref solved {len(solved_refs)}/{n_problems} ({ref_rate:.2f}%) M={m_counts} in {time.perf_counter() - t_all:.1f}s", flush=True)

    n_sol = len(solved_refs)
    rng_sel = np.random.default_rng(77001)
    n_cross = int(round(0.15 * n_sol))
    n_ood = max(1, int(round(0.10 * n_sol))) if n_sol >= 5 else 0
    cross_idx = set(rng_sel.choice(n_sol, size=min(n_cross, n_sol), replace=False).tolist()) if n_sol else set()
    ood_idx = set(rng_sel.choice(n_sol, size=min(n_ood, n_sol), replace=False).tolist()) if n_ood else set()

    v0_seq_recs, v0_par_recs, v0_par_all_recs = [], [], []
    v1_5, v1_15, v1_30, v2_15, v3_15 = [], [], [], [], []
    ood_detected = 0
    ood_recovered = 0

    pool = cf.ProcessPoolExecutor(max_workers=4) if (workers >= 2 and n_sol >= 2) else None
    try:
        if pool is not None:
            list(pool.map(_worker_b_v0_single, [(solved_refs[0]["seed"], 0)] * 4))

        for idx, ref in enumerate(solved_refs):
            seed = ref["seed"]
            prob = generate_swarm_problem(seed)
            Xr, Ur = ref["X"], ref["U"]
            ref_b_br = ref["beacon_branch"]
            ref_k_br = ref["koz_branch"]

            # --- V0 (seq) ---
            seq_t0 = time.perf_counter()
            seq_conv, seq_it, seq_fuel, seq_ct_flag, seq_max_ct = False, 0, None, False, None
            for mode in range(4):
                Xi, Ui = swarm_geom_init(prob, mode)
                r0 = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=30, time_budget_s=8.0)
                seq_it += r0["iters"]
                if r0["converged"] and r0["verify"] is not None:
                    seq_conv = True
                    seq_fuel = r0["verify"]["fuel"]
                    seq_ct_flag = r0["verify"]["ct_viol_flag"]
                    seq_max_ct = r0["verify"]["max_ct_viol"]
                    if not seq_ct_flag:
                        break
            v0_seq_recs.append({
                "seed": seed, "converged": seq_conv, "elapsed_ms": (time.perf_counter() - seq_t0) * 1000.0,
                "iters": seq_it, "fuel": seq_fuel, "ct_viol_flag": seq_ct_flag, "max_ct_viol": seq_max_ct,
            })

            # --- V0 (par-4) ---
            if pool is not None:
                par_t0 = time.perf_counter()
                futs = [pool.submit(_worker_b_v0_single, (seed, mode)) for mode in range(4)]
                first_feas = None
                first_t = None
                best_par = None
                for fut in cf.as_completed(futs):
                    r_p = fut.result()
                    now_ms = (time.perf_counter() - par_t0) * 1000.0
                    if r_p["converged"] and not r_p["ct_viol_flag"]:
                        if first_feas is None:
                            first_feas = r_p
                            first_t = now_ms
                        if best_par is None or (r_p["fuel"] is not None and r_p["fuel"] < best_par["fuel"]):
                            best_par = r_p
                all_ms = (time.perf_counter() - par_t0) * 1000.0
                if first_feas is not None:
                    v0_par_recs.append({
                        "seed": seed, "converged": True, "elapsed_ms": first_t,
                        "iters": first_feas["iters"], "fuel": first_feas["fuel"],
                        "ct_viol_flag": False, "max_ct_viol": first_feas["max_ct_viol"],
                    })
                    v0_par_all_recs.append({
                        "seed": seed, "converged": True, "elapsed_ms": all_ms,
                        "iters": best_par["iters"], "fuel": best_par["fuel"],
                        "ct_viol_flag": False, "max_ct_viol": best_par["max_ct_viol"],
                    })
                else:
                    v0_par_recs.append({
                        "seed": seed, "converged": False, "elapsed_ms": all_ms,
                        "iters": 22, "fuel": None, "ct_viol_flag": False, "max_ct_viol": None,
                    })
                    v0_par_all_recs.append(v0_par_recs[-1])
            else:
                v0_par_recs.append(v0_seq_recs[-1])
                v0_par_all_recs.append(v0_seq_recs[-1])

            is_cross = idx in cross_idx
            for sigma, bucket in ((0.05, v1_5), (0.15, v1_15), (0.30, v1_30)):
                rng_p = np.random.default_rng(seed * 47 + int(sigma * 1000))
                Xp, Up = swarm_perturb_warmstart(Xr, Ur, prob, sigma, is_cross, rng_p)
                r1 = swarm_run_ct_scvx(prob, Xp, Up, _B_C_FINAL, max_iters=30, time_budget_s=8.0)
                bucket.append({
                    "seed": seed, "converged": r1["converged"], "elapsed_ms": r1["elapsed_ms"],
                    "iters": r1["iters"],
                    "fuel": r1["verify"]["fuel"] if r1["verify"] is not None else None,
                    "ct_viol_flag": r1["verify"]["ct_viol_flag"] if r1["verify"] is not None else False,
                    "max_ct_viol": r1["verify"]["max_ct_viol"] if r1["verify"] is not None else None,
                })
                if sigma == 0.15:
                    sched = _B_HOMO_ADAPT_HEAVY if is_cross else _B_HOMO_ADAPT_LIGHT
                    r2 = swarm_run_ct_scvx(prob, Xp, Up, sched, max_iters=30, time_budget_s=8.0)
                    v2_15.append({
                        "seed": seed, "converged": r2["converged"], "elapsed_ms": r2["elapsed_ms"],
                        "iters": r2["iters"],
                        "fuel": r2["verify"]["fuel"] if r2["verify"] is not None else None,
                        "ct_viol_flag": r2["verify"]["ct_viol_flag"] if r2["verify"] is not None else False,
                        "max_ct_viol": r2["verify"]["max_ct_viol"] if r2["verify"] is not None else None,
                    })

                    is_ood = idx in ood_idx
                    b_use = ref_b_br.copy()
                    k_use = ref_k_br.copy()
                    if is_ood:
                        # Intentionally flip beacon assignment on 2 spacecraft (or 1st & 2nd)
                        b_use[0] = -b_use[0]
                        if prob.M >= 2:
                            b_use[1] = -b_use[1]
                    t3_0 = time.perf_counter()
                    r3 = swarm_run_ct_scvx(
                        prob, Xp, Up, _B_C_FINAL, beacon_branch=b_use, koz_branch=None,
                        max_iters=30, time_budget_s=8.0, ood_abort_check=True, eps_feas_abort=0.25,
                    )
                    iters3 = r3["iters"]
                    if r3["aborted_ood"] or (not r3["converged"]):
                        if is_ood and r3["aborted_ood"]:
                            ood_detected += 1
                        r3_fb = swarm_run_ct_scvx(prob, Xp, Up, _B_HOMO_STD, max_iters=30, time_budget_s=8.0)
                        iters3 += r3_fb["iters"]
                        r3 = r3_fb
                        if is_ood and r3["converged"]:
                            ood_recovered += 1
                    elif is_ood and r3["converged"]:
                        ood_recovered += 1
                    tot3_ms = (time.perf_counter() - t3_0) * 1000.0
                    v3_15.append({
                        "seed": seed, "converged": r3["converged"], "elapsed_ms": tot3_ms,
                        "iters": iters3,
                        "fuel": r3["verify"]["fuel"] if r3["verify"] is not None else None,
                        "ct_viol_flag": r3["verify"]["ct_viol_flag"] if r3["verify"] is not None else False,
                        "max_ct_viol": r3["verify"]["max_ct_viol"] if r3["verify"] is not None else None,
                        "ood": is_ood,
                    })

            if (idx + 1) % 15 == 0 or idx == n_sol - 1:
                print(f"[Scenario B] Evaluated {idx + 1}/{n_sol} problems ({time.perf_counter() - t_all:.1f}s elapsed)", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    summary = {
        "V0 (seq)": summarize_records(v0_seq_recs, ref_fuels),
        "V0 (par-4)": summarize_records(v0_par_recs, ref_fuels),
        "V0 (par-4 all)": summarize_records(v0_par_all_recs, ref_fuels),
        "V1@5%": summarize_records(v1_5, ref_fuels),
        "V1@15%": summarize_records(v1_15, ref_fuels),
        "V1@30%": summarize_records(v1_30, ref_fuels),
        "V2@15%": summarize_records(v2_15, ref_fuels),
        "V3@15%": summarize_records(v3_15, ref_fuels),
    }
    return {
        "n_problems": n_problems,
        "n_ref_solved": n_sol,
        "ref_solved_pct": round(ref_rate, 2),
        "fleet_sizes": m_counts,
        "n_boundary_cross": len(cross_idx),
        "n_ood": len(ood_idx),
        "ood_detected": ood_detected,
        "ood_recovered": ood_recovered,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "summary": summary,
    }


def _save_json(path: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="Gate-0 CT-STL-SCvx Kill-Test")
    parser.add_argument("--smoke", action="store_true", help="Run tiny 2-problem local smoke test")
    parser.add_argument("--n-a", type=int, default=200, help="Number of Scenario A problems")
    parser.add_argument("--n-b", type=int, default=100, help="Number of Scenario B problems")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count")
    parser.add_argument("--out", type=str, default="", help="Output JSON path")
    args = parser.parse_args()

    if args.smoke:
        n_a, n_b, workers = 2, 2, 1
        out_path = args.out or "gate0_smoke_results.json"
    else:
        n_a, n_b, workers = args.n_a, args.n_b, min(args.workers, max(1, os.cpu_count() or 1))
        out_path = args.out or ("/kaggle/working/gate0_results.json" if os.path.exists("/kaggle/working") else "gate0_results.json")

    sys_info = get_system_info()
    cvx_check = cross_check_solver_with_cvxpy()
    print("=== Gate-0 CT-STL-SCvx Kill-Test (0% NN Training) ===", flush=True)
    print(f"OS: {sys_info['os']} | Python: {sys_info['python']}", flush=True)
    print(f"CPU: {sys_info['cpu_model']} ({sys_info['cpu_count']} cores) | RAM: {sys_info['ram_gb']} GB", flush=True)
    print(f"Primary solver: {sys_info['primary_solver']} (fallback: {sys_info['fallback_solver']}) | Dual warm-start: False", flush=True)
    print(f"Packages: {json.dumps(sys_info['packages'])}", flush=True)
    print(f"CVXPY cross-check: {json.dumps(cvx_check)}", flush=True)

    payload: Dict[str, Any] = {
        "system": sys_info,
        "cvxpy_crosscheck": cvx_check,
        "config": {
            "smoke": args.smoke,
            "n_a": n_a,
            "n_b": n_b,
            "workers": workers,
            "A_N": A_N,
            "B_N": B_N,
            "A_CT_MARGIN": A_CT_MARGIN,
            "B_CT_MARGIN": B_CT_MARGIN,
            "dop853_rtol": 1e-9,
            "dop853_atol": 1e-11,
            "dop853_min_points": 2001,
        },
        "scenario_a": None,
        "scenario_b": None,
        "verdict": None,
    }

    # --- Scenario A ---
    res_a = run_scenario_a(n_a, workers=workers)
    payload["scenario_a"] = res_a
    _save_json(out_path, payload)
    print_table(
        f"Scenario A: 6-DoF PDG (ref {res_a['n_ref_solved']}/{res_a['n_problems']} = {res_a['ref_solved_pct']}%)",
        [(k, v) for k, v in res_a["summary"].items()],
    )
    print(f"[Scenario A] OOD detected: {res_a['ood_detected']}/{res_a['n_ood']} | OOD recovered: {res_a['ood_recovered']}/{res_a['n_ood']} | Saved -> {out_path}", flush=True)

    # --- Scenario B ---
    res_b = run_scenario_b(n_b, workers=workers)
    payload["scenario_b"] = res_b
    verdict = compute_verdict(res_a, res_b)
    payload["verdict"] = verdict
    _save_json(out_path, payload)
    print_table(
        f"Scenario B: 6-DoF Swarm M in {{4,5,6}} (ref {res_b['n_ref_solved']}/{res_b['n_problems']} = {res_b['ref_solved_pct']}%)",
        [(k, v) for k, v in res_b["summary"].items()],
    )
    print(f"[Scenario B] OOD detected: {res_b['ood_detected']}/{res_b['n_ood']} | OOD recovered: {res_b['ood_recovered']}/{res_b['n_ood']} | Saved -> {out_path}", flush=True)

    print("\n================ AUTOMATIC VERDICT ================", flush=True)
    print(verdict.get("scenario_a_flag", ""), flush=True)
    print(f"Against V0 (par-4, strongest classical): {verdict['final_verdict_vs_par4']}", flush=True)
    print(f"Against V0 (seq, 1 thread):              {verdict['final_verdict_vs_seq']}", flush=True)
    print("Diagnostics:", json.dumps(verdict, indent=2), flush=True)
    print("===================================================", flush=True)


if __name__ == "__main__":
    main()
