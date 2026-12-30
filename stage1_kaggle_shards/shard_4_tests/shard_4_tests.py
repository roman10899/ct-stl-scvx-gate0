#!/usr/bin/env python3
"""
Stage-1 Q1 Dataset Generator Core for Multi-Agent 6-DoF CT-STL-SCvx.

Features (per Stage-1 specification):
  - B_CT_MARGIN = 0.020 (strict 0.00% continuous-time violation under DOP853)
  - Quaternion double-cover (q <-> -q) hemisphere alignment throughout
  - Precomputed vectorized sparse conic templates + exact analytical constraint gradients
  - QOCO 0.3.2 primary / Clarabel 0.11.1 fallback, ZERO dual warm-start, BLAS=1 thread
  - Independent DOP853 verification (rtol=1e-9, atol=1e-11, >=2001 points) for X_star AND {R0..R3}
  - Disjoint seed ranges across train/val/test_id/test_ood_m8/test_ood_shift (zero leakage)
  - Full 4-class homotopy labeling {R0, R1, R2, R3} from identical 15% noisy primal warm-start
  - Incremental auto-checkpoint every 50 solved tasks to /kaggle/working/shard_<name>.npz
  - Zero neural network training.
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
# 0. Packages & Thread Pinning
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

    if is_kaggle and not _has("clarabel"):
        _pip(["clarabel"])
    if is_kaggle and not _has("qoco"):
        info["qoco_pip_ok"] = _pip(["qoco"])
    else:
        info["qoco_pip_ok"] = _has("qoco")

    for pkg in ("numpy", "scipy", "qoco", "clarabel"):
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
# 1. Physics, Homotopy & Disjoint Split Seed Configuration
# ---------------------------------------------------------------------------
B_NS = 13
B_NU_I = 6
B_N = 21
B_CT_MARGIN = 0.020        # Raised from 0.015 -> strict 0.00% DOP853 CT violation
B_CT_TOL = 1e-4

B_N_ORB = 0.14
B_S_J2 = 0.065
B_C_J2 = math.sqrt(1.0 + B_S_J2)
B_J_BASE = np.array([0.45, 0.50, 0.35], dtype=np.float64)
B_A_MAX = 0.55
B_TAU_MAX = 0.25
B_W_MAX = 1.20
B_STL_K0 = 7
B_STL_K1 = 13

B_C_FINAL = 0.004
HOMOTOPY_CLASSES: Dict[str, Tuple[float, float]] = {
    "R0": (B_C_FINAL, 1.00),
    "R1": (0.060, 0.42),
    "R2": (0.220, 0.48),
    "R3": (0.550, 0.54),
}
HOMOTOPY_NAMES = ("R0", "R1", "R2", "R3")

_X_SC = np.array([1.2, 1.2, 1.2, 0.8, 0.8, 0.8, 0.45, 0.45, 0.45, 0.45, 0.8, 0.8, 0.8])
_U_SC = np.array([0.45, 0.45, 0.45, 0.25, 0.25, 0.25])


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

# Strictly non-overlapping seed ranges across ALL splits AND M sub-shards!
SEED_RANGES: Dict[Tuple[str, int], Tuple[int, int]] = {
    ("train", 4): (100_000, 133_332),
    ("train", 5): (133_333, 166_665),
    ("train", 6): (166_666, 199_999),
    ("val", 4): (200_000, 233_332),
    ("val", 5): (233_333, 266_665),
    ("val", 6): (266_666, 299_999),
    ("test_id", 4): (300_000, 333_332),
    ("test_id", 5): (333_333, 366_665),
    ("test_id", 6): (366_666, 399_999),
    ("test_ood_m8", 8): (400_000, 449_999),
    ("test_ood_shift", 0): (450_000, 499_999),  # M in {4,5,6}
}

PHYSICS_MANIFEST = {
    "state_dim": B_NS,
    "ctrl_dim": B_NU_I,
    "N": B_N,
    "B_CT_MARGIN": B_CT_MARGIN,
    "B_CT_TOL": B_CT_TOL,
    "B_N_ORB": B_N_ORB,
    "B_S_J2": B_S_J2,
    "B_J_BASE": B_J_BASE.tolist(),
    "B_A_MAX": B_A_MAX,
    "B_TAU_MAX": B_TAU_MAX,
    "B_W_MAX": B_W_MAX,
    "B_STL_K0": B_STL_K0,
    "B_STL_K1": B_STL_K1,
    "c_final": B_C_FINAL,
    "homotopy_classes": {k: {"c0": v[0], "gamma": v[1], "schedule": _SCHED_MAP[k]} for k, v in HOMOTOPY_CLASSES.items()},
    "dop853_rtol": 1e-9,
    "dop853_atol": 1e-11,
    "dop853_min_points": 2001,
    "warmstart_noise_sigma": 0.15,
    "warmstart_boundary_cross_prob": 0.15,
    "dual_warm_start": False,
}


# ---------------------------------------------------------------------------
# 2. Direct Conic SOCP Solver (NO dual warm-start!)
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
    blocks_G, blocks_h = [], []
    if l > 0:
        blocks_G.append(G_lin); blocks_h.append(h_lin)
    if G_soc is not None and G_soc.shape[0] > 0:
        blocks_G.append(G_soc); blocks_h.append(h_soc)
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
            n, m, p, None, c.astype(np.float64, copy=False),
            A_eq if p > 0 else None, b_eq if p > 0 else None,
            G_all if m > 0 else None, h_all if m > 0 else None,
            l, len(soc_dims), q_arr,
            verbose=False, abstol=1e-6, reltol=1e-6,
            abstol_inacc=1e-4, reltol_inacc=1e-4, max_iters=140,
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
        settings.max_iter = 140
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
# 3. Quaternion & Smooth D-GMSR Helpers
# ---------------------------------------------------------------------------
def _smin(a: np.ndarray, b: np.ndarray, c: float) -> np.ndarray:
    m = np.minimum(a, b)
    ea = np.exp(np.clip(-(a - m) / c, -60.0, 0.0))
    eb = np.exp(np.clip(-(b - m) / c, -60.0, 0.0))
    return m - c * np.log(ea + eb)


def _simplic(p1: np.ndarray, p2: np.ndarray, q: np.ndarray, c: float) -> np.ndarray:
    return _smin(_smin(p1, p2, c), q, c)


def quat_norm_batch(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


def quat_align_hemisphere(q_ref: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    dots = np.sum(q_ref * q_tgt, axis=-1, keepdims=True)
    return np.where(dots < 0.0, -q_tgt, q_tgt)


def quat_align_traj(q_seq: np.ndarray) -> np.ndarray:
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
# 4. Problem Definition & Disjoint Split Generators (incl. M=8 & OOD Shift)
# ---------------------------------------------------------------------------
@dataclass
class SwarmProblem:
    seed: int
    split: str
    M: int
    T: float
    x0: np.ndarray        # (M, 13)
    xf: np.ndarray        # (M, 13)
    d_min: float
    koz_c: np.ndarray     # (3,)
    koz_R: float
    sun_dir: np.ndarray   # (3,)
    sun_cone_deg: float
    cos_sun_ko: float
    beacon_A: np.ndarray  # (3,)
    beacon_B: np.ndarray  # (3,)
    beacon_cone_deg: float
    cos_beacon: float
    inertia: np.ndarray   # (3,)
    inv_inertia: np.ndarray
    a_max: float
    tau_max: float
    w_max: float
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


def _raw_generate_swarm(seed: int, attempt: int, split: str, forced_M: int) -> SwarmProblem:
    # SeedSequence guarantees strictly zero RNG correlation across different seeds/splits/attempts!
    ss = np.random.SeedSequence([seed, attempt, 20261230])
    rng = np.random.default_rng(ss)
    is_shift = (split == "test_ood_shift")
    M = int(rng.choice([4, 5, 6])) if forced_M == 0 else int(forced_M)

    ang0 = rng.uniform(0.0, 2.0 * math.pi)
    if M == 8:
        rad = rng.uniform(3.2, 3.8)
        z_amp = rng.uniform(0.55, 0.95)
    else:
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

    if is_shift:
        # Harder OOD physics/constraint shift: tighter sun keep-out, tighter d_min, shifted T & inertia!
        sun_cone_deg = float(rng.uniform(42.0, 47.0))
        beacon_cone_deg = float(rng.uniform(28.0, 32.0))
        d_min = float(rng.uniform(0.92, 1.08))
        inertia = B_J_BASE * float(rng.uniform(1.12, 1.32))
        T = float(rng.uniform(10.2, 10.9) if rng.random() < 0.5 else rng.uniform(12.9, 13.8))
    else:
        sun_cone_deg = 38.0
        beacon_cone_deg = 34.0
        d_min = float(rng.uniform(0.78, 0.94))
        inertia = B_J_BASE.copy()
        T = float(rng.uniform(12.2, 13.8) if M == 8 else rng.uniform(11.0, 12.6))

    cos_sun_ko = math.cos(math.radians(sun_cone_deg))
    cos_beacon = math.cos(math.radians(beacon_cone_deg))

    def _safe_quat():
        for _ in range(60):
            ax = rng.normal(size=3)
            ax /= max(np.linalg.norm(ax), 1e-8)
            q = quat_from_axis_angle(ax, rng.uniform(0.0, 1.4))
            bx = quat_rot_vec(q, np.array([1.0, 0.0, 0.0]))
            if float(np.dot(bx, sun_dir)) < cos_sun_ko - 0.16:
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
        xf[i, 6:10] = quat_align_hemisphere(x0[i, 6:10], _safe_quat())

    koz_c = np.array([rng.uniform(-0.28, 0.28), rng.uniform(-0.28, 0.28), rng.uniform(-0.20, 0.20)])
    koz_R = float(rng.uniform(0.92, 1.08) if M == 5 else rng.uniform(0.72, 0.90))
    if M == 8:
        koz_R = float(rng.uniform(0.82, 0.98))

    b_az = s_az + math.pi * 0.5 + rng.uniform(-0.4, 0.4)
    beacon_A = np.array([5.5 * math.cos(b_az), 5.5 * math.sin(b_az), 7.5])
    beacon_B = np.array([-5.5 * math.cos(b_az), -5.5 * math.sin(b_az), 7.5])

    kt, kn = _compute_koz_frames(x0, xf)
    return SwarmProblem(
        seed=seed, split=split, M=M, T=T, x0=x0, xf=xf, d_min=d_min,
        koz_c=koz_c, koz_R=koz_R, sun_dir=sun_dir, sun_cone_deg=sun_cone_deg,
        cos_sun_ko=cos_sun_ko, beacon_A=beacon_A, beacon_B=beacon_B,
        beacon_cone_deg=beacon_cone_deg, cos_beacon=cos_beacon,
        inertia=inertia, inv_inertia=1.0 / inertia,
        a_max=B_A_MAX, tau_max=B_TAU_MAX, w_max=B_W_MAX,
        koz_t=kt, koz_n=kn,
    )


def check_bc_feasibility(prob: SwarmProblem) -> bool:
    gc0, gs0, gk0, _ = _b_eval_constraints_frame(prob.x0, prob, False, B_C_FINAL, exact=True)
    gcf, gsf, gkf, _ = _b_eval_constraints_frame(prob.xf, prob, False, B_C_FINAL, exact=True)
    if float(np.max(gc0)) > -0.025 or float(np.max(gcf)) > -0.025:
        return False
    if float(np.max(gk0)) > -0.025 or float(np.max(gkf)) > -0.025:
        return False
    if float(np.max(gs0)) > -0.025 or float(np.max(gsf)) > -0.025:
        return False
    dist = np.linalg.norm(prob.xf[:, 0:3] - prob.x0[:, 0:3], axis=1)
    if float(np.max(4.0 * dist / (prob.T ** 2))) > 0.72 * prob.a_max:
        return False
    return True


def generate_swarm_problem(seed: int, split: str, forced_M: int) -> SwarmProblem:
    for attempt in range(60):
        prob = _raw_generate_swarm(seed, attempt, split, forced_M)
        if check_bc_feasibility(prob):
            return prob
    return _raw_generate_swarm(seed, 99, split, forced_M)


# ---------------------------------------------------------------------------
# 5. Dynamics, Constraints & Vectorized Precomputed Sparse Template
# ---------------------------------------------------------------------------
def _b_f_batch(x: np.ndarray, u: np.ndarray, inertia: np.ndarray, inv_inertia: np.ndarray) -> np.ndarray:
    r = x[..., 0:3]
    v = x[..., 3:6]
    q = x[..., 6:10]
    w = x[..., 10:13]
    a_cmd = u[..., 0:3]
    tau = u[..., 3:6]

    n, c, s = B_N_ORB, B_C_J2, B_S_J2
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
    dw = (tau - np.cross(w, w * inertia)) * inv_inertia
    return np.concatenate([v, dv, dq, dw], axis=-1)


def _b_rk4_step_all(x, u0, u1, dt: float, inertia, inv_inertia, n_sub: int = 6) -> np.ndarray:
    h = dt / n_sub
    du = u1 - u0
    xc = x.copy()
    for s in range(n_sub):
        ua = u0 + (s / n_sub) * du
        um = u0 + ((s + 0.5) / n_sub) * du
        ub = u0 + ((s + 1.0) / n_sub) * du
        k1 = _b_f_batch(xc, ua, inertia, inv_inertia)
        k2 = _b_f_batch(xc + 0.5 * h * k1, um, inertia, inv_inertia)
        k3 = _b_f_batch(xc + 0.5 * h * k2, um, inertia, inv_inertia)
        k4 = _b_f_batch(xc + h * k3, ub, inertia, inv_inertia)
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
    pairs = []
    for i in range(M):
        for j in range(i + 1, M):
            diff = r[..., i, :] - r[..., j, :]
            dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
            pairs.append((prob.d_min + m_use - dist) / prob.d_min)
    g_col = np.stack(pairs, axis=-1)

    g_sun = (np.sum(bx * prob.sun_dir, axis=-1) - prob.cos_sun_ko) + m_use

    dr_k = r - prob.koz_c
    dist_k = np.sqrt(np.sum(dr_k * dr_k, axis=-1) + 1e-12)
    g_koz = (prob.koz_R + m_use - dist_k) / prob.koz_R
    if koz_branch is not None and not exact:
        dxy = dr_k[..., 0:2]
        proj = np.sum(dxy * prob.koz_n, axis=-1)
        along = np.abs(np.sum(dxy * prob.koz_t, axis=-1))
        pz = (prob.koz_R + m_use - np.abs(dr_k[..., 2])) / prob.koz_R
        pal = (prob.koz_R + m_use - along) / prob.koz_R
        side = (prob.koz_R + m_use - koz_branch * proj) / prob.koz_R
        g_koz = np.where(koz_branch != 0, _simplic(pz, pal, side, max(c, 0.02)), g_koz)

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


def _b_forward_peak_check(X: np.ndarray, U: np.ndarray, prob: SwarmProblem, c: float, n_sub: int = 12) -> float:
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
        k1 = _b_f_batch(xc, ua, prob.inertia, prob.inv_inertia)
        k2 = _b_f_batch(xc + 0.5 * h * k1, um, prob.inertia, prob.inv_inertia)
        k3 = _b_f_batch(xc + 0.5 * h * k2, um, prob.inertia, prob.inv_inertia)
        k4 = _b_f_batch(xc + h * k3, ub, prob.inertia, prob.inv_inertia)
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


def _b_linearize_all(X, U, prob: SwarmProblem, c: float, beacon_branch, koz_branch, n_sub: int = 6):
    M = prob.M
    K = B_N - 1
    dt = prob.T / K
    eps = 1e-5
    n_pairs = M * (M - 1) // 2
    n_g = n_pairs + 3 * M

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
        k1 = _b_f_batch(x_cur, ua, prob.inertia, prob.inv_inertia)
        k2 = _b_f_batch(x_cur + 0.5 * h * k1, um, prob.inertia, prob.inv_inertia)
        k3 = _b_f_batch(x_cur + 0.5 * h * k2, um, prob.inertia, prob.inv_inertia)
        k4 = _b_f_batch(x_cur + h * k3, ub, prob.inertia, prob.inv_inertia)
        x_cur = x_cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_cur[..., 6:10] = quat_norm_batch(x_cur[..., 6:10])
        tau1 = (s + 1.0) / n_sub
        gc_all, gs_all, gk_all, _ = _b_eval_constraints_frame(
            x_cur, prob, False, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        gst_all = np.full((K, M), -1.0, dtype=np.float64)
        _, _, _, gst_w = _b_eval_constraints_frame(
            x_cur[B_STL_K0:B_STL_K1], prob, True, c, beacon_branch=beacon_branch, koz_branch=koz_branch, margin=B_CT_MARGIN
        )
        gst_all[B_STL_K0:B_STL_K1] = gst_w
        g_all = np.concatenate([gc_all, gs_all, gk_all, gst_all], axis=-1)
        better = g_all > g_peak
        if np.any(better):
            kk, jj = np.nonzero(better)
            g_peak[kk, jj] = g_all[kk, jj]
            s_peak[kk, jj] = tau1
            x_peak[kk, jj] = x_cur[kk]

    x_end = x_cur.copy()
    x_end[..., 6:10] = quat_align_hemisphere(X[1:, :, 6:10], x_end[..., 6:10])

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
        dt, prob.inertia, prob.inv_inertia, n_sub=n_sub,
    ).reshape(n_pert, K, M, B_NS)
    xc[..., 6:10] = quat_align_hemisphere(x_end[None, ..., 6:10], xc[..., 6:10])

    A_mat = np.moveaxis((xc[:B_NS] - x_end[None]) / eps, 0, -1)
    B_mat = np.moveaxis((xc[B_NS : B_NS + B_NU_I] - x_end[None]) / eps, 0, -1)
    C_mat = np.moveaxis((xc[B_NS + B_NU_I :] - x_end[None]) / eps, 0, -1)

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


def _b_single_g_grad(xm, prob: SwarmProblem, g_idx: int, in_win: bool, c: float, beacon_branch, koz_branch, pair_list):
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
        dot = float(dq_unit[0]*w + dq_unit[1]*x + dq_unit[2]*y + dq_unit[3]*z)
        grad[6] = (dq_unit[0] - dot * w) / qn
        grad[7] = (dq_unit[1] - dot * x) / qn
        grad[8] = (dq_unit[2] - dot * y) / qn
        grad[9] = (dq_unit[3] - dot * z) / qn

    if grp == 0:
        sx, sy, sz = float(prob.sun_dir[0]), float(prob.sun_dir[1]), float(prob.sun_dir[2])
        _proj_q_grad(np.array([
            2.0 * sy * z - 2.0 * sz * y,
            2.0 * sy * y + 2.0 * sz * z,
            -4.0 * sx * y + 2.0 * sy * x - 2.0 * sz * w,
            -4.0 * sx * z + 2.0 * sy * w + 2.0 * sz * x,
        ], dtype=np.float64))
        return [(i, grad)]

    if grp == 1:
        dr = ri - prob.koz_c
        R = prob.koz_R
        if koz_branch is not None and koz_branch[i] != 0:
            kb = float(koz_branch[i])
            nx, ny = float(prob.koz_n[i, 0]), float(prob.koz_n[i, 1])
            tx, ty = float(prob.koz_t[i, 0]), float(prob.koz_t[i, 1])
            abs_z = abs(float(dr[2]))
            sgz = 1.0 if dr[2] >= 0.0 else -1.0
            dot_t = float(dr[0] * tx + dr[1] * ty)
            sgt = 1.0 if dot_t >= 0.0 else -1.0
            pz = (R + B_CT_MARGIN - abs_z) / R
            pal = (R + B_CT_MARGIN - abs(dot_t)) / R
            side = (R + B_CT_MARGIN - kb * float(dr[0] * nx + dr[1] * ny)) / R
            cc = max(c, 0.02)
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

    if not in_win:
        return [(i, grad)]
    bz = np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], dtype=np.float64)

    def _beacon_g_and_grad(b_pos: np.ndarray):
        dv = b_pos - ri
        d = math.sqrt(float(dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2]) + 1e-10)
        l = dv / d
        dot_bl = float(bz[0]*l[0] + bz[1]*l[1] + bz[2]*l[2])
        gval = (prob.cos_beacon - dot_bl) + B_CT_MARGIN
        gr = (bz - dot_bl * l) / d
        lx, ly, lz = float(l[0]), float(l[1]), float(l[2])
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
    eq_r_static: np.ndarray
    eq_c_static: np.ndarray
    eq_v_static: np.ndarray
    eq_nrows: int
    dyn_r0: np.ndarray
    dyn_x0: np.ndarray
    dyn_u0: np.ndarray
    dyn_u1: np.ndarray
    lin_r_static: np.ndarray
    lin_c_static: np.ndarray
    lin_v_static: np.ndarray
    lin_n_static: int
    tr_dx_scale: np.ndarray
    tr_du_scale: np.ndarray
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
    N, K = B_N, B_N - 1
    nx_tot, nu_tot = M * B_NS, M * B_NU_I
    n_vk = K * nx_tot
    off_X, off_U, off_V, off_tv, off_sn = 0, N * nx_tot, N * nx_tot + N * nu_tot, N * nx_tot + N * nu_tot + n_vk, N * nx_tot + N * nu_tot + 2 * n_vk

    i0 = np.arange(nx_tot, dtype=np.int32)
    km = np.arange(K * M, dtype=np.int32)
    dyn_r0 = 2 * nx_tot + km * B_NS
    k_arr, i_arr = km // M, km % M
    dyn_x0 = off_X + (k_arr * M + i_arr) * B_NS
    dyn_x1 = off_X + ((k_arr + 1) * M + i_arr) * B_NS
    dyn_u0 = off_U + (k_arr * M + i_arr) * B_NU_I
    dyn_u1 = off_U + ((k_arr + 1) * M + i_arr) * B_NU_I
    d_idx = np.arange(B_NS, dtype=np.int32)
    rr_id = (dyn_r0[:, None] + d_idx[None, :]).ravel()
    eq_r_static = np.concatenate([i0, nx_tot + i0, rr_id, rr_id])
    eq_c_static = np.concatenate([off_X + i0, off_X + (N - 1) * nx_tot + i0, (dyn_x1[:, None] + d_idx[None, :]).ravel(), (off_V + km[:, None] * B_NS + d_idx[None, :]).ravel()])
    eq_v_static = np.concatenate([np.ones(nx_tot), np.ones(nx_tot), np.ones(rr_id.size), -np.ones(rr_id.size)])

    iv = np.arange(n_vk, dtype=np.int32)
    lin_r = [iv, iv, n_vk + iv, n_vk + iv]
    lin_c = [off_V + iv, off_tv + iv, off_V + iv, off_tv + iv]
    lin_v = [np.ones(n_vk), -np.ones(n_vk), -np.ones(n_vk), -np.ones(n_vk)]
    r_cur = 2 * n_vk
    tr_x_cols = np.arange(off_X + nx_tot, off_X + (N - 1) * nx_tot, dtype=np.int32)
    ntx = tr_x_cols.size
    rx = r_cur + np.arange(ntx, dtype=np.int32)
    lin_r.extend([rx, ntx + rx]); lin_c.extend([tr_x_cols, tr_x_cols]); lin_v.extend([np.ones(ntx), -np.ones(ntx)])
    r_cur += 2 * ntx
    tr_u_cols = np.arange(off_U, off_U + N * nu_tot, dtype=np.int32)
    ntu = tr_u_cols.size
    ru = r_cur + np.arange(ntu, dtype=np.int32)
    lin_r.extend([ru, ntu + ru]); lin_c.extend([tr_u_cols, tr_u_cols]); lin_v.extend([np.ones(ntu), -np.ones(ntu)])
    r_cur += 2 * ntu

    sr, sc, sv, sh, soc_dims, rs = [], [], [], [], [], 0
    for k in range(N):
        for i in range(M):
            ub = off_U + (k * M + i) * B_NU_I
            sa_tag, st_tag = -(1 + k * M + i), -(1 + N * M + k * M + i)
            sr.extend([rs, rs + 1, rs + 2, rs + 3]); sc.extend([sa_tag, ub, ub + 1, ub + 2]); sv.extend([-1.0] * 4); sh.extend([0.0] * 4); soc_dims.append(4); rs += 4
            sr.extend([rs + 1, rs + 2, rs + 3]); sc.extend([ub, ub + 1, ub + 2]); sv.extend([-1.0] * 3); sh.extend([B_A_MAX, 0.0, 0.0, 0.0]); soc_dims.append(4); rs += 4
            sr.extend([rs, rs + 1, rs + 2, rs + 3]); sc.extend([st_tag, ub + 3, ub + 4, ub + 5]); sv.extend([-1.0] * 4); sh.extend([0.0] * 4); soc_dims.append(4); rs += 4
            sr.extend([rs + 1, rs + 2, rs + 3]); sc.extend([ub + 3, ub + 4, ub + 5]); sv.extend([-1.0] * 3); sh.extend([B_TAU_MAX, 0.0, 0.0, 0.0]); soc_dims.append(4); rs += 4
            if 0 < k < N - 1:
                xb = off_X + (k * M + i) * B_NS
                sr.extend([rs + 1, rs + 2, rs + 3]); sc.extend([xb + 10, xb + 11, xb + 12]); sv.extend([-1.0] * 3); sh.extend([B_W_MAX, 0.0, 0.0, 0.0]); soc_dims.append(4); rs += 4

    tmpl = _SwarmTemplate(
        M=M, nx_tot=nx_tot, nu_tot=nu_tot, n_vk=n_vk,
        off_X=off_X, off_U=off_U, off_V=off_V, off_tv=off_tv, off_sn=off_sn,
        eq_r_static=eq_r_static, eq_c_static=eq_c_static, eq_v_static=eq_v_static, eq_nrows=2 * nx_tot + n_vk,
        dyn_r0=dyn_r0, dyn_x0=dyn_x0, dyn_u0=dyn_u0, dyn_u1=dyn_u1,
        lin_r_static=np.concatenate(lin_r), lin_c_static=np.concatenate(lin_c), lin_v_static=np.concatenate(lin_v), lin_n_static=r_cur,
        tr_dx_scale=np.tile(_X_SC, (N - 2) * M), tr_du_scale=np.tile(_U_SC, N * M),
        soc_base_r=np.array(sr, dtype=np.int32), soc_base_c=np.array(sc, dtype=np.int32),
        soc_base_v=np.array(sv, dtype=np.float64), soc_base_h=np.array(sh, dtype=np.float64),
        soc_dims=soc_dims, soc_nrows=rs,
        pair_list=[(i, j) for i in range(M) for j in range(i + 1, M)],
    )
    _TMPL_CACHE[M] = tmpl
    return tmpl


def swarm_solve_subproblem(X, U, prob: SwarmProblem, lin_data, c: float, beacon_branch, koz_branch, r_tr: float, w_dyn: float, w_ct: float):
    x_end, A_mat, B_mat, C_mat, g_node, g_peak, s_peak, x_peak = lin_data
    M, N, K = prob.M, B_N, B_N - 1
    tmpl = _get_template(M)
    dt = prob.T / K
    n_pairs = len(tmpl.pair_list)

    node_mask = g_node[1:-1] > -0.35
    if B_STL_K0 > 1:
        node_mask[: B_STL_K0 - 1, n_pairs + 2 * M :] = False
    if B_STL_K1 < N - 2:
        node_mask[B_STL_K1:, n_pairs + 2 * M :] = False
    ak_n, ag_n = np.nonzero(node_mask)
    ak_n = ak_n + 1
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

    c_obj = np.zeros(n_var, dtype=np.float64)
    w_trap = np.ones(N, dtype=np.float64); w_trap[0] = w_trap[-1] = 0.5
    c_obj[off_sa:off_st] = np.repeat(dt * w_trap, M)
    c_obj[off_st:n_var] = np.repeat(0.12 * dt * w_trap, M)
    c_obj[tmpl.off_tv : tmpl.off_sn] = w_dyn
    c_obj[tmpl.off_sn : off_sp] = w_ct
    c_obj[off_sp:off_sa] = w_ct * 1.25

    KM = K * M
    rx_i = np.arange(B_NS, dtype=np.int32)
    cx_j = np.arange(B_NS, dtype=np.int32)
    cu_j = np.arange(B_NU_I, dtype=np.int32)
    r_A = (tmpl.dyn_r0[:, None, None] + rx_i[None, :, None] + np.zeros((1, 1, B_NS), dtype=np.int32)).ravel()
    c_A = (tmpl.dyn_x0[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cx_j[None, None, :]).ravel()
    r_B = (tmpl.dyn_r0[:, None, None] + rx_i[None, :, None] + np.zeros((1, 1, B_NU_I), dtype=np.int32)).ravel()
    c_B = (tmpl.dyn_u0[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cu_j[None, None, :]).ravel()
    c_C = (tmpl.dyn_u1[:, None, None] + np.zeros((1, B_NS, 1), dtype=np.int32) + cu_j[None, None, :]).ravel()

    A_eq = sp.csc_matrix((
        np.concatenate([tmpl.eq_v_static, (-A_mat).ravel(), (-B_mat).ravel(), (-C_mat).ravel()]),
        (np.concatenate([tmpl.eq_r_static, r_A, r_B, r_B]), np.concatenate([tmpl.eq_c_static, c_A, c_B, c_C])),
    ), shape=(tmpl.eq_nrows, n_var), dtype=np.float64)

    rhs_dyn = (
        x_end.reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", A_mat, X[:-1]).reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", B_mat, U[:-1]).reshape(KM, B_NS)
        - np.einsum("kmij,kmj->kmi", C_mat, U[1:]).reshape(KM, B_NS)
    ).ravel()
    xf_signed = prob.xf.copy()
    xf_signed[:, 6:10] = quat_align_hemisphere(X[-2, :, 6:10], xf_signed[:, 6:10])
    b_eq = np.concatenate([prob.x0.ravel(), xf_signed.ravel(), rhs_dyn])

    lin_r_parts, lin_c_parts, lin_v_parts = [tmpl.lin_r_static], [tmpl.lin_c_static], [tmpl.lin_v_static]
    x_int_flat, u_all_flat = X[1:-1].ravel(), U.ravel()
    dx_b, du_b = r_tr * tmpl.tr_dx_scale, r_tr * tmpl.tr_du_scale
    h_parts = [np.zeros(2 * tmpl.n_vk), x_int_flat + dx_b, -x_int_flat + dx_b, u_all_flat + du_b, -u_all_flat + du_b]
    r_lin = tmpl.lin_n_static

    n_slacks = n_an + n_ap
    if n_slacks > 0:
        is_s = np.arange(n_slacks, dtype=np.int32)
        lin_r_parts.append(r_lin + is_s); lin_c_parts.append(tmpl.off_sn + is_s); lin_v_parts.append(-np.ones(n_slacks))
        h_parts.append(np.zeros(n_slacks)); r_lin += n_slacks

    act_r, act_c, act_v, act_h = [], [], [], []
    for a_i in range(n_an):
        k, gi = int(ak_n[a_i]), int(ag_n[a_i])
        grads = _b_single_g_grad(X[k], prob, gi, B_STL_K0 <= k <= B_STL_K1, c, beacon_branch, koz_branch, tmpl.pair_list)
        rhs = -float(g_node[k, gi])
        for sc_i, gvec in grads:
            nz = np.flatnonzero(np.abs(gvec) > 1e-13)
            if nz.size:
                base = tmpl.off_X + (k * M + sc_i) * B_NS
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32))
                act_c.append(base + nz.astype(np.int32))
                act_v.append(gvec[nz])
                rhs += float(gvec @ X[k, sc_i])
        act_r.append(np.array([r_lin], dtype=np.int32)); act_c.append(np.array([tmpl.off_sn + a_i], dtype=np.int32)); act_v.append(np.array([-1.0]))
        act_h.append(rhs); r_lin += 1

    for a_i in range(n_ap):
        k, gi = int(ak_p[a_i]), int(ag_p[a_i])
        alpha = float(s_peak[k, gi])
        w0, w1 = 1.0 - alpha, alpha
        grads = _b_single_g_grad(x_peak[k, gi], prob, gi, B_STL_K0 <= k < B_STL_K1, c, beacon_branch, koz_branch, tmpl.pair_list)
        rhs = -float(g_peak[k, gi])
        for sc_i, gvec in grads:
            nz = np.flatnonzero(np.abs(gvec) > 1e-13)
            if nz.size:
                b0 = tmpl.off_X + (k * M + sc_i) * B_NS
                b1 = tmpl.off_X + ((k + 1) * M + sc_i) * B_NS
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32)); act_c.append(b0 + nz.astype(np.int32)); act_v.append(w0 * gvec[nz])
                act_r.append(np.full(nz.size, r_lin, dtype=np.int32)); act_c.append(b1 + nz.astype(np.int32)); act_v.append(w1 * gvec[nz])
                rhs += float(gvec @ (w0 * X[k, sc_i] + w1 * X[k + 1, sc_i]))
        act_r.append(np.array([r_lin], dtype=np.int32)); act_c.append(np.array([off_sp + a_i], dtype=np.int32)); act_v.append(np.array([-1.0]))
        act_h.append(rhs); r_lin += 1

    if act_r:
        lin_r_parts.extend(act_r); lin_c_parts.extend(act_c); lin_v_parts.extend(act_v); h_parts.append(np.array(act_h))

    G_lin = sp.csc_matrix((np.concatenate(lin_v_parts), (np.concatenate(lin_r_parts), np.concatenate(lin_c_parts))), shape=(r_lin, n_var), dtype=np.float64)
    h_lin = np.concatenate(h_parts)
    soc_c = np.where(tmpl.soc_base_c < 0, off_sa + (-tmpl.soc_base_c - 1), tmpl.soc_base_c)
    G_soc = sp.csc_matrix((tmpl.soc_base_v, (tmpl.soc_base_r, soc_c)), shape=(tmpl.soc_nrows, n_var), dtype=np.float64)

    ok, z, _, ipm_it, status = _solve_conic_raw(n_var, c_obj, A_eq, b_eq, G_lin, h_lin, G_soc, tmpl.soc_base_h, tmpl.soc_dims, PRIMARY_SOLVER)
    if not ok:
        return None
    Xn = z[tmpl.off_X : tmpl.off_U].reshape(N, M, B_NS)
    Un = z[tmpl.off_U : tmpl.off_V].reshape(N, M, B_NU_I)
    Xn[..., 6:10] = quat_align_hemisphere(X[..., 6:10], quat_norm_batch(Xn[..., 6:10]))
    return Xn, Un, ipm_it, status


# ---------------------------------------------------------------------------
# 6. DOP853 Verification, Geom Inits, Branch Detection & Warm-Start Noise
# ---------------------------------------------------------------------------
def swarm_verify_dop853(X: np.ndarray, U: np.ndarray, prob: SwarmProblem, n_dense: int = 2001) -> Dict[str, Any]:
    M = prob.M
    dt = prob.T / (B_N - 1)
    t_eval = np.linspace(0.0, prob.T, max(2001, n_dense))
    t1, t2 = B_STL_K0 * dt, B_STL_K1 * dt

    def u_foh(t: float) -> np.ndarray:
        if t <= 0.0:
            return U[0]
        if t >= prob.T:
            return U[-1]
        idx = min(B_N - 2, int(t / dt))
        a = (t - idx * dt) / dt
        return (1.0 - a) * U[idx] + a * U[idx + 1]

    def ode(t: float, y: np.ndarray) -> np.ndarray:
        return _b_f_batch(y.reshape(M, B_NS), u_foh(t), prob.inertia, prob.inv_inertia).reshape(-1)

    sol = solve_ivp(ode, (0.0, prob.T), prob.x0.reshape(-1).copy(), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    if not sol.success or sol.y.shape[1] != t_eval.size:
        return {"ok": False, "max_ct_viol": float("inf"), "ct_viol_flag": True, "term_err": float("inf"), "fuel": float("inf")}

    Xt = sol.y.T.reshape(t_eval.size, M, B_NS)
    Xt[..., 6:10] = quat_norm_batch(Xt[..., 6:10])
    gc, gs, gk, _ = _b_eval_constraints_frame(Xt, prob, False, 1e-4, margin=0.0, exact=True)
    win_mask = (t_eval >= t1 - 1e-9) & (t_eval <= t2 + 1e-9)
    _, _, _, gst_w = _b_eval_constraints_frame(Xt[win_mask], prob, True, 1e-4, margin=0.0, exact=True)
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
    return {"ok": True, "max_ct_viol": max_ct, "ct_viol_flag": bool(max_ct > B_CT_TOL), "term_err": term_err, "fuel": fuel}


def swarm_geom_init(prob: SwarmProblem, mode: int) -> Tuple[np.ndarray, np.ndarray]:
    M = prob.M
    s = np.linspace(0.0, 1.0, B_N)
    bump = np.sin(math.pi * s)
    X = np.zeros((B_N, M, B_NS), dtype=np.float64)
    U = np.zeros((B_N, M, B_NU_I), dtype=np.float64)
    dt = prob.T / (B_N - 1)
    for i in range(M):
        r0, rf = prob.x0[i, 0:3], prob.xf[i, 0:3]
        r = (1.0 - s[:, None]) * r0[None, :] + s[:, None] * rf[None, :]
        np_v = prob.koz_n[i]
        sgn = 1.0 if (i % 2 == 0) else -1.0
        b_ch = 1 if (i % 2 == 0) else -1
        if mode == 0:
            pass
        elif mode == 1:
            r[:, 0:2] += (1.35 * bump)[:, None] * np_v[None, :]; b_ch = 1
        elif mode == 2:
            r[:, 0:2] -= (1.35 * bump)[:, None] * np_v[None, :]; b_ch = -1
        elif mode == 3:
            r[:, 0:2] += (1.15 * sgn * bump)[:, None] * np_v[None, :]; r[:, 2] += 0.95 * sgn * bump; b_ch = 1 if i < M // 2 else -1
        elif mode == 4:
            r[:, 0:2] -= (1.25 * sgn * bump)[:, None] * np_v[None, :]; r[:, 2] -= 0.95 * sgn * bump; b_ch = -1 if i < M // 2 else 1
        elif mode == 5:
            th0, thf = math.atan2(r0[1], r0[0]), math.atan2(rf[1], rf[0])
            th = th0 + s * ((thf - th0) % (2.0 * math.pi))
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.4 * bump
            r[:, 0], r[:, 1] = rad * np.cos(th), rad * np.sin(th); r[:, 2] += 0.55 * sgn * bump
        elif mode == 6:
            th0, thf = math.atan2(r0[1], r0[0]), math.atan2(rf[1], rf[0])
            th = th0 - s * ((th0 - thf) % (2.0 * math.pi))
            rad = (1.0 - s) * np.linalg.norm(r0[0:2]) + s * np.linalg.norm(rf[0:2]) + 0.4 * bump
            r[:, 0], r[:, 1] = rad * np.cos(th), rad * np.sin(th); r[:, 2] -= 0.55 * sgn * bump; b_ch = -1 if i % 2 == 0 else 1
        else:
            rng = np.random.default_rng(np.random.SeedSequence([prob.seed, mode, i]))
            r[:, 0:2] += (rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 1.9) * bump)[:, None] * np_v[None, :]
            r[:, 2] += rng.uniform(-1.3, 1.3) * bump
            b_ch = int(rng.choice([-1, 1]))
        r[0], r[-1] = r0, rf
        v = np.gradient(r, dt, axis=0); v[0], v[-1] = prob.x0[i, 3:6], prob.xf[i, 3:6]
        q_mid = _quat_align_z((prob.beacon_A if b_ch > 0 else prob.beacon_B) - r[B_N // 2], prob.sun_dir)
        s1 = np.linspace(0.0, 1.0, B_N // 2 + 1)
        q = quat_align_traj(np.concatenate([quat_slerp(prob.x0[i, 6:10], q_mid, s1), quat_slerp(q_mid, prob.xf[i, 6:10], s1)[1:]], axis=0))
        q[-1] = quat_align_hemisphere(q[-2], prob.xf[i, 6:10])
        X[:, i, 0:3], X[:, i, 3:6], X[:, i, 6:10] = r, v, q
    return X, U


def swarm_detect_branches(X: np.ndarray, prob: SwarmProblem) -> Tuple[np.ndarray, np.ndarray]:
    M = prob.M
    b_br = np.ones(M, dtype=np.int8)
    k_br = np.zeros(M, dtype=np.int8)
    for i in range(M):
        r_w = X[B_STL_K0 : B_STL_K1 + 1, i, 0:3]
        bz = quat_rot_vec(quat_norm_batch(X[B_STL_K0 : B_STL_K1 + 1, i, 6:10]), np.array([0.0, 0.0, 1.0]))
        la = prob.beacon_A - r_w; lb = prob.beacon_B - r_w
        la /= np.maximum(np.linalg.norm(la, axis=-1, keepdims=True), 1e-10)
        lb /= np.maximum(np.linalg.norm(lb, axis=-1, keepdims=True), 1e-10)
        b_br[i] = 1 if float(np.mean(np.sum(bz * la, axis=-1))) >= float(np.mean(np.sum(bz * lb, axis=-1))) else -1
        ri = X[:, i, 0:3]
        idx = int(np.argmin(np.linalg.norm(ri - prob.koz_c, axis=1)))
        dxy = ri[idx, 0:2] - prob.koz_c[0:2]
        if float(np.linalg.norm(dxy)) < prob.koz_R * 2.2:
            k_br[i] = 1 if float(np.dot(dxy, prob.koz_n[i])) >= 0.0 else -1
    return b_br, k_br


def swarm_perturb_warmstart(X_ref, U_ref, prob: SwarmProblem, sigma: float, cross_boundary: bool, rng):
    M = prob.M
    X, U = X_ref.copy(), U_ref.copy()
    x_floor = np.array([0.8, 0.8, 0.8, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.2])
    u_floor = np.array([0.12, 0.12, 0.12, 0.06, 0.06, 0.06])
    s_x = np.maximum(np.std(X_ref, axis=(0, 1)), x_floor)
    s_u = np.maximum(np.std(U_ref, axis=(0, 1)), u_floor)
    nx_n = rng.normal(0.0, sigma, size=(B_N - 2, M, B_NS)) * s_x[None, None, :]
    nx_n[..., 6:10] = 0.0
    X[1:-1] += nx_n
    X[1:-1, :, 6:10] = quat_norm_batch(quat_mul(X[1:-1, :, 6:10], quat_from_rotvec(rng.normal(0.0, sigma * 0.70, size=(B_N - 2, M, 3)))))
    U += rng.normal(0.0, sigma, size=U.shape) * s_u[None, None, :]
    if cross_boundary:
        i = int(rng.integers(0, M))
        b_ref, _ = swarm_detect_branches(X_ref, prob)
        other_b = prob.beacon_B if b_ref[i] > 0 else prob.beacon_A
        s = np.linspace(0.0, 1.0, B_N)
        bump = np.exp(-((s - 0.5) / 0.16) ** 2); bump[0] = bump[-1] = 0.0
        r_mid = X_ref[B_N // 2, i, 0:3]
        X[:, i, 0:3] += (1.35 * bump)[:, None] * (prob.koz_c - r_mid)[None, :]
        q_other = _quat_align_z(other_b - r_mid, prob.sun_dir)
        for k in range(B_STL_K0, B_STL_K1 + 1):
            X[k, i, 6:10] = quat_align_hemisphere(X[k - 1, i, 6:10], q_other)
    X[0] = prob.x0.copy(); X[-1] = prob.xf.copy()
    X[..., 6:10] = quat_align_traj(X[..., 6:10])
    return X, U


def swarm_run_ct_scvx(prob: SwarmProblem, X_init, U_init, c_schedule: List[float], max_iters: int = 32, time_budget_s: float = 10.0):
    t0 = time.perf_counter()
    X, U = X_init.copy(), U_init.copy()
    X[..., 6:10] = quat_norm_batch(X[..., 6:10])
    X[0] = prob.x0.copy()
    X[:-1, :, 6:10] = quat_align_traj(X[:-1, :, 6:10])
    xf_s = prob.xf.copy(); xf_s[:, 6:10] = quat_align_hemisphere(X[-2, :, 6:10], xf_s[:, 6:10])
    X[-1] = xf_s

    r_tr, w_dyn, w_ct = 1.2, 35.0, 95.0
    c_final = float(c_schedule[-1])
    dt = prob.T / (B_N - 1)
    n_sub = 6

    def _merit(Xc, Uc, c_val):
        xe = _b_rk4_step_all(Xc[:-1], Uc[:-1], Uc[1:], dt, prob.inertia, prob.inv_inertia, n_sub=n_sub)
        xe[..., 6:10] = quat_align_hemisphere(Xc[1:, :, 6:10], xe[..., 6:10])
        dd = float(np.sum(np.abs(xe - Xc[1:])))
        gc, gs, gk, _ = _b_eval_constraints_frame(Xc[1:-1], prob, False, c_val, margin=B_CT_MARGIN)
        _, _, _, gst = _b_eval_constraints_frame(Xc[B_STL_K0 : B_STL_K1 + 1], prob, True, c_val, margin=B_CT_MARGIN)
        nv = float(np.sum(np.maximum(0.0, gc)) + np.sum(np.maximum(0.0, gs)) + np.sum(np.maximum(0.0, gk)) + np.sum(np.maximum(0.0, gst)))
        a_mag = np.linalg.norm(Uc[..., 0:3], axis=-1)
        fuel = float(dt * np.sum(0.5 * (a_mag[:-1] + a_mag[1:])))
        return fuel + w_dyn * dd + w_ct * nv, dd, nv, fuel

    converged = False
    iters_done = 0
    c_idx = 0
    last_def = float("inf")
    for it in range(1, max_iters + 1):
        if time.perf_counter() - t0 > time_budget_s:
            break
        c_cur = float(c_schedule[min(c_idx, len(c_schedule) - 1)])
        lin_data = _b_linearize_all(X, U, prob, c_cur, None, None, n_sub=n_sub)
        res = swarm_solve_subproblem(X, U, prob, lin_data, c_cur, None, None, r_tr, w_dyn, w_ct)
        iters_done = it
        if res is None:
            r_tr *= 0.5
            if r_tr < 1e-4:
                break
            continue
        Xn, Un, _, _ = res
        J_old, d_old, nv_old, _ = _merit(X, U, c_cur)
        J_new, d_new, nv_new, _ = _merit(Xn, Un, c_cur)
        d_step = float(max(np.max(np.abs(Xn - X)), np.max(np.abs(Un - U))))
        if (J_new <= J_old + 1e-4) or (d_new + nv_new < 0.78 * (d_old + nv_old)):
            X, U = Xn, Un
            last_def = d_new
            if c_idx < len(c_schedule) - 1 and ((d_new < 0.35 and nv_new < 0.25) or it >= c_idx + 2):
                c_idx += 1
            if J_new < J_old - 1e-4:
                r_tr = min(2.0, r_tr * 1.3)
            if c_cur <= c_final * 1.01 and d_new < 6e-3 and nv_new < 2e-3 and d_step < 0.14:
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
    return {"converged": converged, "elapsed_ms": elapsed_ms, "iters": iters_done, "X": X, "U": U, "verify": ver}


# ---------------------------------------------------------------------------
# 7. Per-Problem Worker (Ref + All 4 Homotopy Classes + Optional V0 seq)
# ---------------------------------------------------------------------------
def _worker_generate_record(args: Tuple[int, str, int, bool]) -> Optional[Dict[str, Any]]:
    seed, split, forced_M, is_test = args
    prob = generate_swarm_problem(seed, split, forced_M)
    is_m8 = (prob.M == 8)
    ref_max_it = 42 if is_m8 else 34
    ref_start_s = 16.0 if is_m8 else 7.5
    ref_total_s = 40.0 if is_m8 else 20.0
    ref_modes = 10 if is_m8 else 8

    # Step 1: Offline reference (stop at FIRST verified DOP853<=1e-4 solution for clean speed!)
    t_ref0 = time.perf_counter()
    best_ref = None
    for mode in range(ref_modes):
        rem = ref_total_s - (time.perf_counter() - t_ref0)
        if rem <= 0.5:
            break
        Xi, Ui = swarm_geom_init(prob, mode)
        r = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=ref_max_it, time_budget_s=min(ref_start_s, rem))
        if r["converged"] and r["verify"] is not None and not r["verify"]["ct_viol_flag"]:
            best_ref = r
            break
    if best_ref is None:
        return None

    ref_ms = (time.perf_counter() - t_ref0) * 1000.0
    X_star = best_ref["X"].copy()
    X_star[..., 6:10] = quat_align_traj(quat_norm_batch(X_star[..., 6:10]))
    U_star = best_ref["U"].copy()
    ver_star = best_ref["verify"]

    # Sanity double-check (never store invalid reference!)
    if (not np.all(np.isfinite(X_star))) or (not np.all(np.isfinite(U_star))) or ver_star["max_ct_viol"] > B_CT_TOL:
        return None

    # Step 2: Realistic 15% noisy warm-start (15% boundary-crossing shift)
    rng_n = np.random.default_rng(np.random.SeedSequence([seed, 999111]))
    cross = bool(rng_n.random() < 0.15)
    Xp, Up = swarm_perturb_warmstart(X_star, U_star, prob, 0.15, cross, rng_n)

    # Step 3: Evaluate ALL 4 homotopy classes {R0, R1, R2, R3} on the EXACT SAME noisy start!
    h_max_it = 38 if is_m8 else 30
    h_time_s = 15.0 if is_m8 else 8.0
    hom_conv = np.zeros(4, dtype=bool)
    hom_ms = np.zeros(4, dtype=np.float32)
    hom_iters = np.zeros(4, dtype=np.int16)
    hom_ct_viol = np.full(4, np.float32("inf"), dtype=np.float32)
    for idx, cname in enumerate(HOMOTOPY_NAMES):
        rc = swarm_run_ct_scvx(prob, Xp, Up, _SCHED_MAP[cname], max_iters=h_max_it, time_budget_s=h_time_s)
        v = rc["verify"]
        ok_safe = bool(rc["converged"] and v is not None and (not v["ct_viol_flag"]) and v["max_ct_viol"] <= B_CT_TOL)
        hom_conv[idx] = ok_safe
        hom_ms[idx] = np.float32(rc["elapsed_ms"])
        hom_iters[idx] = np.int16(rc["iters"])
        hom_ct_viol[idx] = np.float32(v["max_ct_viol"] if (v is not None and math.isfinite(v["max_ct_viol"])) else 999.0)

    safe_idx = np.flatnonzero(hom_conv)
    y_hom = np.int8(safe_idx[int(np.argmin(hom_ms[safe_idx]))]) if safe_idx.size > 0 else np.int8(-1)

    dt = prob.T / (B_N - 1)
    b_br, k_br = swarm_detect_branches(X_star, prob)
    rec: Dict[str, Any] = {
        "seed": np.int64(seed),
        "split": split,
        "M": np.int16(prob.M),
        "N": np.int16(B_N),
        "T": np.float32(prob.T),
        "d_min": np.float32(prob.d_min),
        "sun_cone_deg": np.float32(prob.sun_cone_deg),
        "beacon_cone_deg": np.float32(prob.beacon_cone_deg),
        "a_max": np.float32(prob.a_max),
        "tau_max": np.float32(prob.tau_max),
        "w_max": np.float32(prob.w_max),
        "inertia": prob.inertia.astype(np.float32),
        "koz_pos": prob.koz_c.astype(np.float32),
        "koz_rad": np.float32(prob.koz_R),
        "sun_dir": prob.sun_dir.astype(np.float32),
        "beacon_A": prob.beacon_A.astype(np.float32),
        "beacon_B": prob.beacon_B.astype(np.float32),
        "stl_window_t": np.array([B_STL_K0 * dt, B_STL_K1 * dt], dtype=np.float32),
        "stl_window_k": np.array([B_STL_K0, B_STL_K1], dtype=np.int16),
        "x0": prob.x0.astype(np.float32),
        "xf": prob.xf.astype(np.float32),
        "X_star": X_star.astype(np.float32),
        "U_star": U_star.astype(np.float32),
        "fuel_star": np.float32(ver_star["fuel"]),
        "max_ct_viol_star": np.float32(ver_star["max_ct_viol"]),
        "ref_solve_ms": np.float32(ref_ms),
        "ref_iters": np.int16(best_ref["iters"]),
        "warmstart_cross": np.bool_(cross),
        "hom_conv": hom_conv,
        "hom_ms": hom_ms,
        "hom_iters": hom_iters,
        "hom_ct_viol": hom_ct_viol,
        "y_hom": y_hom,
        "beacon_branch": b_br,
        "koz_branch": k_br,
    }

    # For test splits also record baseline V0 (seq) metrics!
    if is_test:
        tv0 = time.perf_counter()
        v0_ok, v0_it, v0_ct, v0_fuel = False, 0, 999.0, float("nan")
        for mode in range(4):
            Xi, Ui = swarm_geom_init(prob, mode)
            r0 = swarm_run_ct_scvx(prob, Xi, Ui, _B_HOMO_STD, max_iters=ref_max_it, time_budget_s=ref_start_s)
            v0_it += r0["iters"]
            v0 = r0["verify"]
            if r0["converged"] and v0 is not None and (not v0["ct_viol_flag"]):
                v0_ok, v0_ct, v0_fuel = True, float(v0["max_ct_viol"]), float(v0["fuel"])
                break
        rec["v0_seq_conv"] = np.bool_(v0_ok)
        rec["v0_seq_ms"] = np.float32((time.perf_counter() - tv0) * 1000.0)
        rec["v0_seq_iters"] = np.int16(v0_it)
        rec["v0_seq_ct_viol"] = np.float32(v0_ct)
        rec["v0_seq_fuel"] = np.float32(v0_fuel)
    return rec


def pack_records_to_npz(records: List[Dict[str, Any]], m_max: int, path: str, include_v0: bool):
    n = len(records)
    if n == 0:
        return
    arrs: Dict[str, np.ndarray] = {
        "seed": np.array([r["seed"] for r in records], dtype=np.int64),
        "split": np.array([r["split"] for r in records], dtype="U16"),
        "M": np.array([r["M"] for r in records], dtype=np.int16),
        "N": np.array([r["N"] for r in records], dtype=np.int16),
        "T": np.array([r["T"] for r in records], dtype=np.float32),
        "d_min": np.array([r["d_min"] for r in records], dtype=np.float32),
        "sun_cone_deg": np.array([r["sun_cone_deg"] for r in records], dtype=np.float32),
        "beacon_cone_deg": np.array([r["beacon_cone_deg"] for r in records], dtype=np.float32),
        "a_max": np.array([r["a_max"] for r in records], dtype=np.float32),
        "tau_max": np.array([r["tau_max"] for r in records], dtype=np.float32),
        "w_max": np.array([r["w_max"] for r in records], dtype=np.float32),
        "inertia": np.stack([r["inertia"] for r in records], axis=0),
        "koz_pos": np.stack([r["koz_pos"] for r in records], axis=0),
        "koz_rad": np.array([r["koz_rad"] for r in records], dtype=np.float32),
        "sun_dir": np.stack([r["sun_dir"] for r in records], axis=0),
        "beacon_A": np.stack([r["beacon_A"] for r in records], axis=0),
        "beacon_B": np.stack([r["beacon_B"] for r in records], axis=0),
        "stl_window_t": np.stack([r["stl_window_t"] for r in records], axis=0),
        "stl_window_k": np.stack([r["stl_window_k"] for r in records], axis=0),
        "fuel_star": np.array([r["fuel_star"] for r in records], dtype=np.float32),
        "max_ct_viol_star": np.array([r["max_ct_viol_star"] for r in records], dtype=np.float32),
        "ref_solve_ms": np.array([r["ref_solve_ms"] for r in records], dtype=np.float32),
        "ref_iters": np.array([r["ref_iters"] for r in records], dtype=np.int16),
        "warmstart_cross": np.array([r["warmstart_cross"] for r in records], dtype=bool),
        "hom_conv": np.stack([r["hom_conv"] for r in records], axis=0),
        "hom_ms": np.stack([r["hom_ms"] for r in records], axis=0),
        "hom_iters": np.stack([r["hom_iters"] for r in records], axis=0),
        "hom_ct_viol": np.stack([r["hom_ct_viol"] for r in records], axis=0),
        "y_hom": np.array([r["y_hom"] for r in records], dtype=np.int8),
    }
    x0 = np.zeros((n, m_max, B_NS), dtype=np.float32)
    xf = np.zeros((n, m_max, B_NS), dtype=np.float32)
    Xs = np.zeros((n, B_N, m_max, B_NS), dtype=np.float32)
    Us = np.zeros((n, B_N, m_max, B_NU_I), dtype=np.float32)
    mask = np.zeros((n, m_max), dtype=bool)
    bbr = np.zeros((n, m_max), dtype=np.int8)
    kbr = np.zeros((n, m_max), dtype=np.int8)
    for i, r in enumerate(records):
        mi = int(r["M"])
        mask[i, :mi] = True
        x0[i, :mi] = r["x0"]
        xf[i, :mi] = r["xf"]
        Xs[i, :, :mi] = r["X_star"]
        Us[i, :, :mi] = r["U_star"]
        bbr[i, :mi] = r["beacon_branch"]
        kbr[i, :mi] = r["koz_branch"]
    arrs.update({"sc_mask": mask, "x0": x0, "xf": xf, "X_star": Xs, "U_star": Us, "beacon_branch": bbr, "koz_branch": kbr})

    if include_v0:
        arrs["v0_seq_conv"] = np.array([r.get("v0_seq_conv", False) for r in records], dtype=bool)
        arrs["v0_seq_ms"] = np.array([r.get("v0_seq_ms", np.nan) for r in records], dtype=np.float32)
        arrs["v0_seq_iters"] = np.array([r.get("v0_seq_iters", -1) for r in records], dtype=np.int16)
        arrs["v0_seq_ct_viol"] = np.array([r.get("v0_seq_ct_viol", np.nan) for r in records], dtype=np.float32)
        arrs["v0_seq_fuel"] = np.array([r.get("v0_seq_fuel", np.nan) for r in records], dtype=np.float32)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 8. Shard Runner Definitions
# ---------------------------------------------------------------------------
def get_shard_tasks(shard_name: str, smoke: bool = False) -> Tuple[List[Tuple[str, int, int, bool]], int]:
    """Returns list of (split, forced_M, target_count, is_test) and m_max."""
    if smoke:
        return [
            ("train", 4, 2, False),
            ("val", 5, 1, False),
            ("test_id", 6, 1, True),
            ("test_ood_shift", 0, 1, True),
            ("test_ood_m8", 8, 1, True),
        ], 8
    specs = {
        "shard_1_m4": ([("train", 4, 1000, False), ("val", 4, 200, False)], 6),
        "shard_2_m5": ([("train", 5, 1000, False), ("val", 5, 200, False)], 6),
        "shard_3_m6": ([("train", 6, 1000, False), ("val", 6, 200, False)], 6),
        "shard_4_tests": ([
            ("test_id", 4, 100, True),
            ("test_id", 5, 100, True),
            ("test_id", 6, 100, True),
            ("test_ood_shift", 0, 100, True),
        ], 6),
        "shard_5_m8": ([("test_ood_m8", 8, 100, True)], 8),
    }
    if shard_name not in specs:
        raise ValueError(f"Unknown shard: {shard_name}")
    return specs[shard_name]


def run_shard(shard_name: str, workers: int = 4, smoke: bool = False, out_dir: str = ""):
    if not out_dir:
        out_dir = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{shard_name}.npz")
    meta_path = os.path.join(out_dir, f"{shard_name}_meta.json")

    sys_info = get_system_info()
    tasks, m_max = get_shard_tasks(shard_name, smoke=smoke)
    include_v0 = any(t[3] for t in tasks)
    workers = min(workers, max(1, os.cpu_count() or 1))

    print(f"=== Stage-1 Dataset Shard: {shard_name} (workers={workers}, smoke={smoke}) ===", flush=True)
    print(f"OS: {sys_info['os']} | CPU: {sys_info['cpu_model']} ({sys_info['cpu_count']}c) | RAM: {sys_info['ram_gb']} GB | Solver: {PRIMARY_SOLVER}", flush=True)
    print(f"Tasks: {tasks} | B_CT_MARGIN={B_CT_MARGIN} | dual_warm_start=False", flush=True)

    t_shard0 = time.perf_counter()
    all_records: List[Dict[str, Any]] = []
    stats_by_task: List[Dict[str, Any]] = []

    for split, forced_M, target_n, is_test in tasks:
        seed_lo, seed_hi = SEED_RANGES[(split, forced_M)]
        seed_cur = seed_lo
        got_recs: List[Dict[str, Any]] = []
        attempted = 0
        solved_actual = 0
        t_task0 = time.perf_counter()
        last_ckpt_n = 0

        print(f"\n[{split} M={forced_M}] target={target_n}, seeds={seed_lo}..{seed_hi}, is_test={is_test}", flush=True)
        pool = cf.ProcessPoolExecutor(max_workers=workers) if (workers > 1 and target_n > 1) else None
        try:
            while len(got_recs) < target_n and seed_cur <= seed_hi:
                need = target_n - len(got_recs)
                est_sr = max(0.35, (solved_actual / attempted)) if attempted >= 12 else (0.50 if forced_M == 8 else 0.65)
                chunk = min(max(workers, int(math.ceil(need / est_sr))), seed_hi - seed_cur + 1, 24 if not is_test else 16)
                args_list = [(seed_cur + j, split, forced_M, is_test) for j in range(chunk)]
                seed_cur += chunk
                attempted += chunk

                if pool is not None:
                    results = list(pool.map(_worker_generate_record, args_list))
                else:
                    results = [_worker_generate_record(a) for a in args_list]

                for r in results:
                    if r is not None:
                        solved_actual += 1
                        if len(got_recs) < target_n:
                            got_recs.append(r)
                            all_records.append(r)

                elapsed_t = time.perf_counter() - t_task0
                sr = solved_actual / max(1, attempted)
                rate = len(got_recs) / max(elapsed_t, 1e-3)
                eta_s = (target_n - len(got_recs)) / max(rate, 1e-6)
                y_arr = [int(x["y_hom"]) for x in got_recs]
                y_dist = {str(k): y_arr.count(k) for k in (-1, 0, 1, 2, 3)}
                max_ct = max((float(x["max_ct_viol_star"]) for x in got_recs), default=0.0)
                print(
                    f"  [{split} M={forced_M}] {len(got_recs)}/{target_n} (att={attempted}, sr={100*sr:.1f}%) "
                    f"elapsed={elapsed_t:.1f}s ETA={eta_s:.0f}s y_hom={y_dist} maxCT={max_ct:.2e}",
                    flush=True,
                )

                # Auto-checkpoint every 50 newly solved tasks
                if len(all_records) - last_ckpt_n >= 50:
                    pack_records_to_npz(all_records, m_max, npz_path, include_v0=include_v0)
                    last_ckpt_n = len(all_records)
                    print(f"  -> Checkpoint saved ({len(all_records)} total) -> {npz_path}", flush=True)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        task_s = round(time.perf_counter() - t_task0, 2)
        y_arr = [int(x["y_hom"]) for x in got_recs]
        stats_by_task.append({
            "split": split, "forced_M": forced_M, "target": target_n,
            "kept": len(got_recs), "solved_actual": solved_actual, "attempted": attempted,
            "solve_rate_pct": round(100.0 * solved_actual / max(1, attempted), 2),
            "wall_s": task_s,
            "y_hom_dist": {str(k): y_arr.count(k) for k in (-1, 0, 1, 2, 3)},
            "max_ct_viol_star": float(f"{max((float(x['max_ct_viol_star']) for x in got_recs), default=0.0):.3e}"),
        })
        pack_records_to_npz(all_records, m_max, npz_path, include_v0=include_v0)

    total_wall_s = round(time.perf_counter() - t_shard0, 2)
    meta = {
        "shard_name": shard_name,
        "smoke": smoke,
        "system": sys_info,
        "physics": PHYSICS_MANIFEST,
        "m_max": m_max,
        "total_records": len(all_records),
        "total_wall_s": total_wall_s,
        "tasks": stats_by_task,
        "npz_file": os.path.basename(npz_path),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\n=== DONE {shard_name}: {len(all_records)} records in {total_wall_s:.1f}s -> {npz_path} ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=str, default="shard_4_tests")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()
    run_shard(args.shard, workers=args.workers, smoke=args.smoke, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
