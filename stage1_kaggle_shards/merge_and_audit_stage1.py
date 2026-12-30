#!/usr/bin/env python3
"""
Merge & Audit script for Stage-1 Q1 CT-STL-SCvx Dataset.

Validates:
  1. Disjointness & global uniqueness of all `seed` values across all 5 splits (zero leakage).
  2. Absence of NaN / Inf in all trajectory, boundary, parameter, and homotopy arrays.
  3. Quaternion unit-norm (||q|| - 1 < 1e-4) and continuous hemisphere (q_k . q_{k+1} >= -1e-5).
  4. Strict continuous-time feasibility: max_ct_viol_star <= 1e-4 on 100% of problems.
  5. Share of problems with valid homotopy label y_hom != -1 (target >= 95%).
  6. Pairwise hom_conv overlap matrix (R0 vs R1..R3) and class distributions per split and M.
  7. Builds clean merged files:
       train.npz (3000), val.npz (600), test_id.npz (300),
       test_ood_m8.npz (100), test_ood_shift.npz (100), manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np

SHARD_FILES = [
    ("shard_1_m4", "shard_1_m4.npz", "shard_1_m4_meta.json"),
    ("shard_2_m5", "shard_2_m5.npz", "shard_2_m5_meta.json"),
    ("shard_3_m6", "shard_3_m6.npz", "shard_3_m6_meta.json"),
    ("shard_4_tests", "shard_4_tests.npz", "shard_4_tests_meta.json"),
    ("shard_5_m8", "shard_5_m8.npz", "shard_5_m8_meta.json"),
]

SPLIT_NAMES = ("train", "val", "test_id", "test_ood_m8", "test_ood_shift")
HOM_NAMES = ("R0", "R1", "R2", "R3")


def _concat_split(chunks: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = sorted(set(chunks[0].keys()))
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    return out


def _slice_dict(d: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def audit_split(name: str, data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    n = int(data["seed"].shape[0])
    # 1. NaN / Inf checks on core floating arrays
    nan_inf_keys = []
    for k, arr in data.items():
        if k.startswith("v0_seq_"):
            continue  # v0_seq_fuel can be NaN if v0 failed to converge
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)):
                nan_inf_keys.append(k)

    # 2. Quaternion unit-norm & hemisphere checks on valid spacecraft only
    sc_mask = data["sc_mask"]  # (n, M_max)
    Xs = data["X_star"]        # (n, N, M_max, 13)
    q = Xs[:, :, :, 6:10]      # (n, N, M_max, 4)
    q_norm = np.linalg.norm(q, axis=-1)  # (n, N, M_max)
    mask_t = np.broadcast_to(sc_mask[:, None, :], q_norm.shape)
    max_q_norm_err = float(np.max(np.abs(q_norm[mask_t] - 1.0)))
    q_dots = np.sum(q[:, :-1] * q[:, 1:], axis=-1)  # (n, N-1, M_max)
    mask_dt = np.broadcast_to(sc_mask[:, None, :], q_dots.shape)
    min_q_dot = float(np.min(q_dots[mask_dt]))
    n_q_flip = int(np.sum(q_dots[mask_dt] < -1e-4))

    # 3. Strict CT feasibility of X_star
    max_ct_star = float(np.max(data["max_ct_viol_star"]))
    n_ct_bad = int(np.sum(data["max_ct_viol_star"] > 1e-4))

    # 4. Homotopy label stats & pairwise overlap matrix
    y_hom = data["y_hom"]
    hom_conv = data["hom_conv"].astype(bool)  # (n, 4)
    y_dist = {str(k): int(np.sum(y_hom == k)) for k in (-1, 0, 1, 2, 3)}
    valid_y_pct = round(100.0 * float(np.sum(y_hom != -1)) / max(1, n), 2)

    # By M distribution
    by_m = {}
    for m in sorted(int(x) for x in np.unique(data["M"])):
        mm = data["M"] == m
        ym = y_hom[mm]
        by_m[str(m)] = {
            "n": int(np.sum(mm)),
            "y_hom_dist": {str(k): int(np.sum(ym == k)) for k in (-1, 0, 1, 2, 3)},
            "r0_conv_pct": round(100.0 * float(np.mean(hom_conv[mm, 0])), 2),
            "any_conv_pct": round(100.0 * float(np.mean(np.any(hom_conv[mm], axis=1))), 2),
        }

    # Pairwise matrix: overlap[i][j] = count where class i conv AND class j conv
    # And rescue[i][j] = count where class j conv AND class i FAILED
    conv_counts = [int(np.sum(hom_conv[:, i])) for i in range(4)]
    overlap_both = [[int(np.sum(hom_conv[:, i] & hom_conv[:, j])) for j in range(4)] for i in range(4)]
    rescue_j_over_i = [[int(np.sum((~hom_conv[:, i]) & hom_conv[:, j])) for j in range(4)] for i in range(4)]

    # Test V0 summary if available
    v0_info = None
    if "v0_seq_conv" in data:
        vc = data["v0_seq_conv"]
        v0_info = {
            "conv_pct": round(100.0 * float(np.mean(vc)), 2),
            "med_ms": round(float(np.median(data["v0_seq_ms"])), 1),
            "p95_ms": round(float(np.percentile(data["v0_seq_ms"], 95)), 1),
        }

    return {
        "n": n,
        "M_values": sorted(int(x) for x in np.unique(data["M"])),
        "nan_inf_keys": nan_inf_keys,
        "max_q_norm_err": float(f"{max_q_norm_err:.3e}"),
        "min_q_dot": float(f"{min_q_dot:.4f}"),
        "n_q_flip": n_q_flip,
        "max_ct_viol_star": float(f"{max_ct_star:.3e}"),
        "n_ct_bad": n_ct_bad,
        "valid_y_hom_pct": valid_y_pct,
        "y_hom_dist": y_dist,
        "hom_conv_counts": conv_counts,
        "hom_conv_pct": [round(100.0 * c / max(1, n), 2) for c in conv_counts],
        "overlap_both": overlap_both,
        "rescue_j_over_i": rescue_j_over_i,
        "by_M": by_m,
        "v0_seq": v0_info,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=str, required=True, help="Directory containing downloaded shard .npz & _meta.json")
    parser.add_argument("--out-dir", type=str, required=True, help="Directory for merged dataset & manifest.json")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    split_chunks: Dict[str, List[Dict[str, np.ndarray]]] = {s: [] for s in SPLIT_NAMES}
    shard_metas: Dict[str, Any] = {}

    for sname, npz_name, meta_name in SHARD_FILES:
        npz_p = os.path.join(args.in_dir, npz_name)
        meta_p = os.path.join(args.in_dir, meta_name)
        if not os.path.exists(npz_p):
            raise FileNotFoundError(f"Missing shard file: {npz_p}")
        with np.load(npz_p, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        if os.path.exists(meta_p):
            with open(meta_p, "r", encoding="utf-8") as f:
                shard_metas[sname] = json.load(f)
        for sp_name in SPLIT_NAMES:
            mask = data["split"] == sp_name
            if np.any(mask):
                split_chunks[sp_name].append(_slice_dict(data, mask))

    # Global seed uniqueness check across ALL splits
    seen_seeds: Dict[int, str] = {}
    dup_seeds = []
    merged_stats: Dict[str, Any] = {}
    file_sizes_mb: Dict[str, float] = {}
    total_n = 0

    for sp_name in SPLIT_NAMES:
        if not split_chunks[sp_name]:
            print(f"[WARN] No records for split '{sp_name}'")
            continue
        merged = _concat_split(split_chunks[sp_name])
        for sd in merged["seed"].tolist():
            sdi = int(sd)
            if sdi in seen_seeds:
                dup_seeds.append((sdi, seen_seeds[sdi], sp_name))
            else:
                seen_seeds[sdi] = sp_name

        # Save split .npz
        out_p = os.path.join(args.out_dir, f"{sp_name}.npz")
        np.savez_compressed(out_p, **merged)
        sz_mb = round(os.path.getsize(out_p) / (1024 * 1024), 2)
        file_sizes_mb[f"{sp_name}.npz"] = sz_mb
        merged_stats[sp_name] = audit_split(sp_name, merged)
        merged_stats[sp_name]["file_size_mb"] = sz_mb
        total_n += merged_stats[sp_name]["n"]

    # Pick reference system/physics manifest from shard_1_m4 (or first available)
    ref_meta = next(iter(shard_metas.values()), {})
    manifest = {
        "total_records": total_n,
        "duplicate_seed_count": len(dup_seeds),
        "duplicate_seeds_sample": dup_seeds[:10],
        "system": ref_meta.get("system"),
        "physics": ref_meta.get("physics"),
        "shard_metas": {k: {mk: mv for mk, mv in v.items() if mk in ("total_records", "total_wall_s", "tasks", "system")} for k, v in shard_metas.items()},
        "splits": merged_stats,
        "file_sizes_mb": file_sizes_mb,
        "total_size_mb": round(sum(file_sizes_mb.values()), 2),
    }
    manifest_p = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Print clean audit report
    print(f"\n=== STAGE-1 DATASET AUDIT (total = {total_n}, size = {manifest['total_size_mb']} MB) ===")
    print(f"Global duplicate seeds across all splits: {len(dup_seeds)}")
    print(f"\n{'Split':<16} {'n':>5} {'valid_y%':>9} {'MaxCT*':>10} {'q_err':>10} {'q_flip':>7} {'MB':>7}  y_hom [-1,R0,R1,R2,R3]")
    print("-" * 100)
    for sp_name, st in merged_stats.items():
        yd = st["y_hom_dist"]
        ys = f"[{yd['-1']}, {yd['0']}, {yd['1']}, {yd['2']}, {yd['3']}]"
        print(f"{sp_name:<16} {st['n']:>5} {st['valid_y_hom_pct']:>8.2f}% {st['max_ct_viol_star']:>10.2e} {st['max_q_norm_err']:>10.2e} {st['n_q_flip']:>7} {st['file_size_mb']:>7.2f}  {ys}")
        if st["nan_inf_keys"]:
            print(f"  [ERROR] NaN/Inf keys: {st['nan_inf_keys']}")
        if st["n_ct_bad"] > 0:
            print(f"  [ERROR] {st['n_ct_bad']} records exceeded 1e-4 CT viol!")

    print("\n=== PAIRWISE RESCUE MATRIX (row i FAILED, col j CONVERGED) on train ===")
    if "train" in merged_stats:
        rm = merged_stats["train"]["rescue_j_over_i"]
        print(f"hom_conv % [R0,R1,R2,R3]: {merged_stats['train']['hom_conv_pct']}")
        for i in range(4):
            print(f"  {HOM_NAMES[i]} failed -> rescued by [R0,R1,R2,R3]: {rm[i]}")
    print(f"\nSaved manifest -> {manifest_p}")


if __name__ == "__main__":
    main()
