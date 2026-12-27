#!/usr/bin/env python3
"""
The OCD RCWA & ML Simulator
========================================================================

Author: Wei-Ni (Amber) Lin, Optical Metrology Scientist
All data simulated from public optical principles.
No employer confidential information, no real wafer/tool/product data.

WHAT THIS SCRIPT DOES
---------------------
Running it regenerates ALL figures/tables/raw data of the GitHub project
(https://github.com/WeiNiLin-Amber/ocd-metrology-rcwa-vs-ml):

  figures/common/  rcwa_3d_model.png, nk_layer1_layer2.png,
                   doe_spectra.png (3 DOE only), mueller_m34.png (3 DOE only),
                   mueller_matrix_16.png (m11-m44, 16 plots)
  figures/rcwa/    wafer_map_3doe.png, radius_rcwa_tem.png,
                   correlation_tem_ocd.png, rcwa_doe_chisquare_by_site.png,
                   blind_wafer_maps.png, blind_radius.png,
                   blind_chisquare_by_site.png, blind_layer2_by_wafer.png
  figures/ml/      ml_alpha_selection.png, ml_doe_wafer_maps.png,
                   ml_radius_tem.png, ml_correlation_tem.png,
                   ml_doe_chisquare_by_site.png, ml_blind_wafer_maps.png,
                   ml_blind_radius.png, ml_chisquare_by_site.png,
                   ml_blind_layer2_by_wafer.png
  bias-table.md, ml-bias-table.md, reflectance_raw.csv, mueller_raw.csv
  (raw CSVs contain the 3 DOE wafers only), plus printed metrics in Angstrom.

HOW TO CONFIGURE (edit CONFIG below, or use CLI flags)
------------------------------------------------------
1. Film stack — edit CONFIG.stack (materials, nominal/fixed thicknesses,
   which layer is measured/variable). Example, photoresist/BARC/Si:
       stack=[
           Layer("Layer2 Photoresist", "PR",   120.0, variable=True),
           Layer("Layer1 BARC",        "BARC",  40.0),
       ]
   and add "PR"/"BARC" entries to CONFIG.materials.

2. Wavelength usage — CONFIG.wavelength_min_nm / _max_nm / _points.
   Example: 300-700 nm, 161 points.  CLI: --wl-min 300 --wl-max 700 --wl-points 161

3. n,k dispersion — CONFIG.materials:  n(wl) = n_const + n_coeff/wl^2
                                        k(wl) = k_amp*exp(-(wl-k_ref_nm)/k_decay_nm)
   Example, make SiN slightly absorbing:  MaterialNK(2.02, 8000, k_amp=0.01)
   For a fully custom dispersion, pass your own function in
   CONFIG.custom_nk = {"SiO2": lambda wl: 1.46 + 4000/wl**2}  (complex array).

4. ML alpha — user-determined:  CONFIG.ml_alpha = 0.01  (default), or
   CLI: --alpha 0.1
   Or let cross-validation choose Ridge vs Lasso and alpha:
   CONFIG.ml_alpha_mode = "cv"   /   CLI: --alpha-mode cv
   ("fixed" = use ml_alpha with CONFIG.ml_model, default Ridge;
    the alpha-selection chart is generated either way.)

5. DOE / TEM / blind test — CONFIG.doe_wafers, sites_per_wafer, tem_site_indices,
   blind_wafer_count, noise levels, seeds, output_dir.
   CLI: --output-dir my_run --seed 42

Requirements: numpy, matplotlib only.   Run:  python3 generate_all_figures.py
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ======================================================================
# CONFIG — edit this section to change stack / wavelength / n,k / alpha
# ======================================================================
@dataclass
class MaterialNK:
    """n(wl) = n_const + n_coeff/wl^2 ;  k(wl) = k_amp*exp(-(wl-k_ref)/k_decay)."""
    n_const: float
    n_coeff: float = 0.0
    k_amp: float = 0.0
    k_ref_nm: float = 250.0
    k_decay_nm: float = 180.0

    def nk(self, wl: np.ndarray) -> np.ndarray:
        n = self.n_const + self.n_coeff / wl**2
        k = self.k_amp * np.exp(-(wl - self.k_ref_nm) / self.k_decay_nm)
        return n + 1j * k


@dataclass
class Layer:
    name: str                 # label shown in figures, e.g. "Layer2 SiO2" (Layer1 = lowest film)
    material: str             # key into Config.materials
    thickness_nm: float       # nominal (variable layer) or fixed thickness
    variable: bool = False    # True = measured layer (exactly one)
    color: str = "#4a90d9"    # 3D-model colour


@dataclass
class Config:
    # --- film stack: ambient / layers... / substrate (semi-infinite) ---
    ambient_material: str = "Air"
    substrate_material: str = "Si"
    stack: list = field(default_factory=lambda: [
        Layer("Layer2 SiO2", "SiO2", 100.0, variable=True, color="#4a90d9"),
        Layer("Layer1 SiN", "SiN", 50.0, color="#f2994a"),
    ])
    # --- n,k dispersion per material (editable coefficients) ---
    materials: dict = field(default_factory=lambda: {
        "Air":  MaterialNK(1.0),
        "SiO2": MaterialNK(1.46, 4000.0),
        "SiN":  MaterialNK(2.02, 8000.0),
        "Si":   MaterialNK(3.8, 120000.0, k_amp=0.8),
    })
    custom_nk: dict = field(default_factory=dict)  # material -> callable(wl)->complex array

    # --- wavelength usage ---
    wavelength_min_nm: float = 250.0
    wavelength_max_nm: float = 800.0
    wavelength_points: int = 220

    # --- DOE wafers / sites / TEM ---
    doe_wafers: dict = field(default_factory=lambda: {"THK-": 85.0, "BSL": 100.0, "THK+": 115.0})
    sites_per_wafer: int = 30
    max_radius_mm: float = 147.0
    wafer_radius_mm: float = 150.0
    radial_profile_amp: float = 0.02        # +2% centre to -2% edge (centre thick)
    point_variation_nm: float = 0.15
    tem_site_indices: tuple = (0, 15, 29)   # centre / middle / edge -> 9 TEM

    # --- optics ---
    mueller_incident_angle_deg: float = 70.0
    mueller_channels: tuple = ((0, 1), (2, 2), (2, 3))  # m12, m33, m34
    rcwa_library_min_nm: float = 75.0       # wider than DOE: avoid edge clipping
    rcwa_library_max_nm: float = 125.0
    rcwa_library_step_nm: float = 0.1
    # Simulated RCWA model bias so ax+b TEM calibration is meaningful:
    rcwa_bias_scale: float = 0.985
    rcwa_bias_offset_nm: float = 1.2
    doe_noise_sigma: float = 0.003

    # --- ML: user-determined alpha, or CV selection ---
    ml_model: str = "ridge"                 # "ridge" | "lasso" (fixed mode)
    ml_alpha: float = 0.01                  # <-- determine alpha here
    ml_alpha_mode: str = "fixed"            # "fixed" | "cv"
    ml_pca_components: int = 12
    ml_train_points: int = 61               # training library across DOE range
    ml_alpha_grid: tuple = tuple(np.logspace(-4, 2, 25))
    ml_chisquare_scale_nm: float = 0.15     # normalisation for ML chi-square proxy

    # --- blind test: wafers around BSL (manufacturing level) ---
    blind_wafer_count: int = 10
    blind_nominal_sigma_nm: float = 1.5
    blind_noise_min: float = 0.001
    blind_noise_max: float = 0.008

    # --- reproducibility / output ---
    doe_seed: int = 11
    blind_seed: int = 99
    output_dir: str = "output"
    figure_dpi: int = 200


CONFIG = Config()   # <-- edit defaults above, or override via CLI flags


# ======================================================================
# Physics: transfer-matrix reflectance + Mueller (planar RCWA limit)
# ======================================================================
class Simulator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.wl = np.linspace(cfg.wavelength_min_nm, cfg.wavelength_max_nm,
                              cfg.wavelength_points)
        var = [l for l in cfg.stack if l.variable]
        if len(var) != 1:
            raise ValueError("Exactly one stack layer must have variable=True")
        self.variable_layer = var[0]

    def nk(self, material: str) -> np.ndarray:
        if material in self.cfg.custom_nk:
            return np.asarray(self.cfg.custom_nk[material](self.wl), dtype=complex)
        return self.cfg.materials[material].nk(self.wl)

    def _stack_ns_ds(self, measured_thickness_nm: float):
        ns = [self.nk(self.cfg.ambient_material)]
        ds = [0.0]
        for layer in self.cfg.stack:
            ns.append(self.nk(layer.material))
            ds.append(measured_thickness_nm if layer.variable else layer.thickness_nm)
        ns.append(self.nk(self.cfg.substrate_material))
        ds.append(0.0)
        return ns, ds

    def fresnel(self, t_nm: float, theta_deg: float):
        """Complex amplitude reflection coefficients (rp, rs) for the stack."""
        theta = np.deg2rad(theta_deg)
        ns, ds = self._stack_ns_ds(t_nm)
        thetas = [np.full_like(self.wl, theta, dtype=complex)]
        for n in ns[1:]:
            thetas.append(np.arcsin(ns[0] * np.sin(theta) / n))
        out = {}
        for pol in ("s", "p"):
            M = np.tile(np.eye(2, dtype=complex), (len(self.wl), 1, 1))
            for i in range(len(ns) - 1):
                n1, n2 = ns[i], ns[i + 1]
                th1, th2 = thetas[i], thetas[i + 1]
                if pol == "s":
                    r = (n1*np.cos(th1) - n2*np.cos(th2)) / (n1*np.cos(th1) + n2*np.cos(th2))
                    tt = 2*n1*np.cos(th1) / (n1*np.cos(th1) + n2*np.cos(th2))
                else:
                    r = (n2*np.cos(th1) - n1*np.cos(th2)) / (n2*np.cos(th1) + n1*np.cos(th2))
                    tt = 2*n1*np.cos(th1) / (n2*np.cos(th1) + n1*np.cos(th2))
                I = np.empty((len(self.wl), 2, 2), dtype=complex)
                I[:, 0, 0] = 1/tt; I[:, 0, 1] = r/tt; I[:, 1, 0] = r/tt; I[:, 1, 1] = 1/tt
                M = np.einsum("wij,wjk->wik", M, I)
                d = ds[i + 1]
                if d:
                    delta = 2*np.pi*n2*d*np.cos(th2)/self.wl
                    P = np.zeros((len(self.wl), 2, 2), dtype=complex)
                    P[:, 0, 0] = np.exp(1j*delta); P[:, 1, 1] = np.exp(-1j*delta)
                    M = np.einsum("wij,wjk->wik", M, P)
            out[pol] = M[:, 1, 0] / M[:, 0, 0]
        return out["p"], out["s"]

    def reflectance(self, t_nm: float) -> np.ndarray:
        rp, rs = self.fresnel(t_nm, 0.0)          # normal incidence
        return (np.abs(rp)**2 + np.abs(rs)**2) / 2

    def mueller(self, t_nm: float) -> np.ndarray:
        rp, rs = self.fresnel(t_nm, self.cfg.mueller_incident_angle_deg)
        Rp, Rs = np.abs(rp)**2, np.abs(rs)**2
        cross = rp * np.conj(rs)
        M = np.zeros((len(self.wl), 4, 4))
        M[:, 0, 0] = (Rp+Rs)/2; M[:, 0, 1] = (Rp-Rs)/2
        M[:, 1, 0] = (Rp-Rs)/2; M[:, 1, 1] = (Rp+Rs)/2
        M[:, 2, 2] = np.real(cross);  M[:, 2, 3] = np.imag(cross)
        M[:, 3, 2] = -np.imag(cross); M[:, 3, 3] = np.real(cross)
        return M / M[:, 0, 0][:, None, None]      # normalised, m11 = 1

    def mueller_features(self, t_nm: float) -> np.ndarray:
        M = self.mueller(t_nm)
        return np.concatenate([M[:, i, j] for i, j in self.cfg.mueller_channels])


# ======================================================================
# ML: Ridge / Lasso with PCA, fixed alpha or CV alpha selection
# ======================================================================
def ridge_fit(X, y, alpha):
    Xm, ym = X.mean(0), y.mean()
    w = np.linalg.solve((X-Xm).T @ (X-Xm) + alpha*np.eye(X.shape[1]),
                        (X-Xm).T @ (y-ym))
    return w, Xm, ym


def lasso_fit(X, y, alpha, iters=200):
    Xm, ym = X.mean(0), y.mean()
    Xc, yc = X - Xm, y - ym
    G = Xc.T @ Xc; c = Xc.T @ yc; w = np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(len(w)):
            rho = c[j] - G[j] @ w + G[j, j]*w[j]
            w[j] = np.sign(rho) * max(abs(rho) - alpha, 0) / G[j, j] if G[j, j] else 0.0
    return w, Xm, ym


def predict(model, X):
    w, Xm, ym = model
    return (X - Xm) @ w + ym


FITTERS = {"ridge": ridge_fit, "lasso": lasso_fit}


def loo_cv_rmse_angstrom(fitter, X, y, alpha):
    errs = []
    idx = np.arange(len(y))
    for i in idx:
        m = fitter(X[idx != i], y[idx != i], alpha)
        errs.append((predict(m, X[i:i+1])[0] - y[i])**2)
    return float(np.sqrt(np.mean(errs)) * 10)     # nm -> Angstrom


# ======================================================================
# Data generation: DOE + blind, RCWA + ML, ax+b TEM calibration
# ======================================================================
def radial_true(cfg, nominal, radius, rng):
    profile = 1 + cfg.radial_profile_amp * (1 - 2*(radius/cfg.wafer_radius_mm)**2)
    return nominal * profile + rng.normal(0, cfg.point_variation_nm)


def calibrate(raw, tem):
    A = np.c_[raw, np.ones(len(raw))]
    a, b = np.linalg.lstsq(A, tem, rcond=None)[0]
    return float(a), float(b)


def run(cfg: Config) -> dict:
    sim = Simulator(cfg)
    out = Path(cfg.output_dir)
    for sub in ("figures/common", "figures/rcwa", "figures/ml"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    radii = np.linspace(0, cfg.max_radius_mm, cfg.sites_per_wafer)

    # ---- RCWA library (wider than DOE) ----
    grid = np.arange(cfg.rcwa_library_min_nm,
                     cfg.rcwa_library_max_nm + 1e-9, cfg.rcwa_library_step_nm)
    library = np.array([sim.reflectance(t) for t in grid])
    lib_norm = np.sum(library**2, axis=1)

    def rcwa_match(spectra: np.ndarray) -> np.ndarray:
        # argmin MSE via ||lib||^2 - 2 lib.spec (+ const), vectorised
        scores = lib_norm[None, :] - 2 * spectra @ library.T
        return grid[np.argmin(scores, axis=1)]

    # ---- DOE rows ----
    rng = np.random.default_rng(cfg.doe_seed)
    doe = []
    for name, nom in cfg.doe_wafers.items():
        for i, r in enumerate(radii):
            true = radial_true(cfg, nom, r, rng)
            doe.append(dict(wafer=name, nominal=nom, site=i+1, r=r, true=true,
                            tem=true if i in cfg.tem_site_indices else None,
                            noise=cfg.doe_noise_sigma))
    # ---- blind rows (around BSL) ----
    bsl_nominal = cfg.doe_wafers.get("BSL", list(cfg.doe_wafers.values())[len(cfg.doe_wafers)//2])
    rng_b = np.random.default_rng(cfg.blind_seed)
    blind = []
    for wi in range(1, cfg.blind_wafer_count + 1):
        nom = rng_b.normal(bsl_nominal, cfg.blind_nominal_sigma_nm)
        noise = rng_b.uniform(cfg.blind_noise_min, cfg.blind_noise_max)
        for i, r in enumerate(radii):
            blind.append(dict(wafer=wi, nominal=nom, site=i+1, r=r,
                              true=radial_true(cfg, nom, r, rng_b),
                              tem=None, noise=noise))

    # ---- spectra + RCWA raw for every site ----
    for rows, rng_noise in ((doe, rng), (blind, rng_b)):
        specs = np.array([sim.reflectance(row["true"]) for row in rows])
        noisy = specs + np.array([rng_noise.normal(0, row["noise"], len(sim.wl))
                                  for row in rows])
        matched = rcwa_match(noisy)
        for row, spec, m in zip(rows, noisy, matched):
            row["spectrum"] = spec
            row["rcwa_raw"] = m * cfg.rcwa_bias_scale + cfg.rcwa_bias_offset_nm

    tem_rows = [r for r in doe if r["tem"] is not None]
    a_rcwa, b_rcwa = calibrate([r["rcwa_raw"] for r in tem_rows],
                               [r["tem"] for r in tem_rows])
    for row in doe + blind:
        row["rcwa_cal"] = a_rcwa * row["rcwa_raw"] + b_rcwa
        model_spec = sim.reflectance(row["rcwa_cal"])
        row["rcwa_chi2"] = float(np.mean((row["spectrum"] - model_spec)**2)
                                 / max(row["noise"]**2, 1e-12))

    # ---- ML training library + alpha selection ----
    doe_vals = list(cfg.doe_wafers.values())
    train_t = np.linspace(min(doe_vals), max(doe_vals), cfg.ml_train_points)
    Xtr = np.array([sim.mueller_features(t) for t in train_t])
    mu = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    n_pca = min(cfg.ml_pca_components, Vt.shape[0])
    pca = lambda X: (X - mu) @ Vt[:n_pca].T
    Xp = pca(Xtr)

    cv = {name: [loo_cv_rmse_angstrom(f, Xp, train_t, alpha)
                 for alpha in cfg.ml_alpha_grid]
          for name, f in FITTERS.items()}
    if cfg.ml_alpha_mode == "cv":
        best = min(((name, cfg.ml_alpha_grid[i], rmse)
                    for name, rmses in cv.items() for i, rmse in enumerate(rmses)),
                   key=lambda x: x[2])
        ml_name, ml_alpha = best[0], float(best[1])
    elif cfg.ml_alpha_mode == "fixed":
        ml_name, ml_alpha = cfg.ml_model.lower(), float(cfg.ml_alpha)
    else:
        raise ValueError('ml_alpha_mode must be "fixed" or "cv"')
    ml_model = FITTERS[ml_name](Xp, train_t, ml_alpha)

    for rows, rng_noise in ((doe, rng), (blind, rng_b)):
        feats = np.array([sim.mueller_features(row["true"]) for row in rows])
        feats = feats + np.array([rng_noise.normal(0, row["noise"], feats.shape[1])
                                  for row in rows])
        for row, raw in zip(rows, predict(ml_model, pca(feats))):
            row["ml_raw"] = float(raw)
    a_ml, b_ml = calibrate([r["ml_raw"] for r in tem_rows],
                           [r["tem"] for r in tem_rows])
    for row in doe + blind:
        row["ml_cal"] = a_ml * row["ml_raw"] + b_ml
        row["ml_chi2"] = float(((row["ml_cal"] - row["true"])
                                / cfg.ml_chisquare_scale_nm)**2)

    # ---- metrics (Angstrom) ----
    def rmse_a(rows, key, ref="true"):
        return float(np.sqrt(np.mean([(r[key] - r[ref])**2 for r in rows])) * 10)
    def bias_a(rows, key, ref="true"):
        return float(np.mean([r[key] - r[ref] for r in rows]) * 10)
    def r2(rows, raw_key):
        x = np.array([r[raw_key] for r in rows]); y = np.array([r["tem"] for r in rows])
        a, b = calibrate(x, y)
        return float(1 - np.sum((y - (a*x + b))**2) / np.sum((y - y.mean())**2))

    metrics = {
        "stack": " / ".join([cfg.ambient_material]
                            + [f"{l.name} {l.thickness_nm:g} nm" for l in cfg.stack]
                            + [cfg.substrate_material]),
        "wavelength_nm": [cfg.wavelength_min_nm, cfg.wavelength_max_nm,
                          cfg.wavelength_points],
        "rcwa_ax_b": {"a": a_rcwa, "b_nm": b_rcwa},
        "rcwa_tem_rmse_angstrom": rmse_a(tem_rows, "rcwa_cal", "tem"),
        "rcwa_max_tem_bias_angstrom": float(max(abs(r["rcwa_cal"]-r["tem"])
                                                for r in tem_rows) * 10),
        "rcwa_blind_rmse_angstrom": rmse_a(blind, "rcwa_cal"),
        "rcwa_blind_bias_angstrom": bias_a(blind, "rcwa_cal"),
        "rcwa_blind_mean_chi2": float(np.mean([r["rcwa_chi2"] for r in blind])),
        "rcwa_r2": r2(tem_rows, "rcwa_raw"),
        "ml_model": ml_name, "ml_alpha": ml_alpha,
        "ml_alpha_mode": cfg.ml_alpha_mode,
        "ml_ax_b": {"a": a_ml, "b_nm": b_ml},
        "ml_tem_rmse_angstrom": rmse_a(tem_rows, "ml_cal", "tem"),
        "ml_max_tem_bias_angstrom": float(max(abs(r["ml_cal"]-r["tem"])
                                              for r in tem_rows) * 10),
        "ml_blind_rmse_angstrom": rmse_a(blind, "ml_cal"),
        "ml_blind_bias_angstrom": bias_a(blind, "ml_cal"),
        "ml_r2": r2(tem_rows, "ml_raw"),
        "cv_best": {name: {"alpha": float(cfg.ml_alpha_grid[int(np.argmin(rmses))]),
                           "loo_rmse_angstrom": float(min(rmses))}
                    for name, rmses in cv.items()},
    }

    make_figures(cfg, sim, doe, blind, tem_rows, cv, metrics, out)
    write_tables(cfg, sim, doe, tem_rows, metrics, out)
    (out / "summary.json").write_text(json.dumps(metrics, indent=2))
    return metrics


# ======================================================================
# Figures (same filenames/structure as the GitHub project)
# ======================================================================
def save(fig, path, cfg):
    fig.savefig(path, dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)


def wafer_map_axes(fig, axes, cfg, nominals, titles, suptitle):
    r = np.linspace(0, cfg.wafer_radius_mm, 200)
    th = np.linspace(0, 2*np.pi, 240)
    R, T = np.meshgrid(r, th)
    for ax, nom, title in zip(np.ravel(axes), nominals, titles):
        thick = nom * (1 + cfg.radial_profile_amp*(1 - 2*(R/cfg.wafer_radius_mm)**2))
        pcm = ax.pcolormesh(R*np.cos(T), R*np.sin(T), thick,
                            cmap="viridis", shading="auto")  # own scale per wafer
        ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(pcm, ax=ax, shrink=0.8)
    fig.suptitle(suptitle)


def make_figures(cfg, sim, doe, blind, tem_rows, cv, m, out: Path):
    common, rcwa_dir, ml_dir = out/"figures/common", out/"figures/rcwa", out/"figures/ml"
    wl = sim.wl
    doe_items = list(cfg.doe_wafers.items())
    layer1 = sim.variable_layer
    fixed = [l for l in cfg.stack if not l.variable]
    layer2 = fixed[0] if fixed else layer1

    # ---- common: 3D model ----
    fig = plt.figure(figsize=(11, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0.0, 0.0, 0.68, 1.0])
    slabs = [(cfg.ambient_material, 15, "#bfe8ef")] + \
            [(l.name, max(l.thickness_nm, 12), l.color) for l in cfg.stack] + \
            [(f"{cfg.substrate_material} substrate", 25, "#7fbf7f")]
    z = 0.0; labels = []
    for name, h, color in reversed(slabs):
        x = np.array([0, 10, 10, 0]); y = np.array([0, 0, 10, 10])
        for zz in (z, z + h):
            ax.add_collection3d(Poly3DCollection(
                [list(zip(x, y, [zz]*4))], facecolor=color, edgecolor="k", alpha=0.9))
        for i in range(4):
            j = (i + 1) % 4
            ax.add_collection3d(Poly3DCollection(
                [[(x[i], y[i], z), (x[j], y[j], z), (x[j], y[j], z+h), (x[i], y[i], z+h)]],
                facecolor=color, edgecolor="k", alpha=0.75))
        labels.append((name, z + h/2, color)); z += h
    # Material labels on the right, close together, always visible
    for i, (name, zz, color) in enumerate(reversed(labels)):
        fig.text(0.70, 0.68 - i*0.09, f"■ {name}",
                 fontsize=12, color=color, fontweight="bold", zorder=10)
    ax.view_init(elev=18, azim=-55)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_zlim(0, z)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title("RCWA Model Structure")
    save(fig, common/"rcwa_3d_model.png", cfg)

    # ---- common: n,k plots per layer ----
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for col, layer in enumerate((layer1, layer2)):
        nk = sim.nk(layer.material)
        axes[0, col].plot(wl, nk.real, color=layer.color)
        axes[0, col].set_title(f"{layer.name} n"); axes[0, col].set_ylabel("n")
        axes[1, col].plot(wl, nk.imag, color=layer.color)
        axes[1, col].set_title(f"{layer.name} k")
        axes[1, col].set_ylabel("k"); axes[1, col].set_xlabel("Wavelength (nm)")
    fig.suptitle("Optical Constants n,k vs Wavelength")
    fig.tight_layout(); save(fig, common/"nk_layer1_layer2.png", cfg)

    # ---- common: DOE spectra + Mueller m34 (3 DOE wafers only) ----
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, nom in doe_items:
        ax.plot(wl, sim.reflectance(nom), label=f"{name} {nom:g} nm", lw=2)
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Reflectance")
    ax.set_title("DOE Spectra — 3 Wafers " + " / ".join(n for n, _ in doe_items))
    ax.legend(); fig.tight_layout(); save(fig, common/"doe_spectra.png", cfg)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, nom in doe_items:
        ax.plot(wl, sim.mueller(nom)[:, 2, 3], label=f"{name} {nom:g} nm", lw=2)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("m34 (normalized)")
    ax.set_title(f"Mueller m34 Channel — 3 DOE Wafers "
                 f"({cfg.mueller_incident_angle_deg:g}°)")
    ax.legend(); fig.tight_layout(); save(fig, common/"mueller_m34.png", cfg)

    # Mueller matrix m11-m44, 16 separate plots in one image, 3 DOE wafers each
    fig, axes = plt.subplots(4, 4, figsize=(16, 13), sharex=True, sharey=False)
    mueller_by_doe = [(name, nom, sim.mueller(nom)) for name, nom in doe_items]
    for i in range(4):
        for j in range(4):
            ax = axes[i, j]
            for name, nom, M in mueller_by_doe:
                ax.plot(wl, M[:, i, j], label=f"{name} {nom:g} nm", lw=1.6)
            ax.axhline(0, color="gray", lw=0.6)
            ax.set_title(f"m{i+1}{j+1}")
            ax.set_ylabel(f"m{i+1}{j+1}")
            if i == 3:
                ax.set_xlabel("Wavelength (nm)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Mueller Matrix m11-m44 — 3 DOE Wafers ({cfg.mueller_incident_angle_deg:g}°, normalized)")
    fig.tight_layout(); save(fig, common/"mueller_matrix_16.png", cfg)

    # ---- shared figure helpers ----
    def doe_maps(path, prefix, cal_key):
        fig, axes = plt.subplots(1, len(doe_items),
                                 figsize=(5*len(doe_items), 5), sharey=False)
        titles=[]
        for name, nom in doe_items:
            vals=[r[cal_key] for r in doe if r["wafer"]==name]
            titles.append(f"{prefix} DOE {name} {nom:g} nm\nmean {np.mean(vals):.2f} nm, range {max(vals)-min(vals):.2f} nm")
        wafer_map_axes(fig, axes, cfg, [nom for _, nom in doe_items], titles,
                       f"{prefix} DOE Wafer Maps — Center Thick, Edge Thin")
        for ax in np.ravel(axes):
            ax.set_xlabel("X (mm)")
        np.ravel(axes)[0].set_ylabel("Y (mm)")
        save(fig, path, cfg)

    def radius_plot(path, cal_key, label, title):
        fig, ax = plt.subplots(figsize=(10, 6))
        for name, _ in doe_items:
            pts = [r for r in doe if r["wafer"] == name]
            ax.plot([r["r"] for r in pts], [r[cal_key] for r in pts],
                    "o-", label=f"{name} {label}")
            tem_pts = [r for r in pts if r["tem"] is not None]
            ax.plot([r["r"] for r in tem_pts], [r["tem"] for r in tem_pts],
                    "s", ms=11, mfc="none", mew=2, label=f"{name} TEM")
        ax.set_xlabel("Radius (mm)"); ax.set_ylabel("Thickness (nm)")
        ax.set_title(title); ax.legend(fontsize=8, ncol=2)
        fig.tight_layout(); save(fig, path, cfg)

    def correlation(path, raw_key, a, b, r2, xlabel, title):
        x = np.array([r[raw_key] for r in tem_rows])
        y = np.array([r["tem"] for r in tem_rows])
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(x, y, s=110)
        for r in tem_rows:
            ax.annotate(f"{r['wafer']} r={r['r']:.0f}", (r[raw_key], r["tem"]),
                        fontsize=8, xytext=(5, 5), textcoords="offset points")
        xs = np.linspace(x.min()-2, x.max()+2, 10)
        ax.plot(xs, a*xs+b, "r-", label=f"y={a:.4f}x{b:+.3f}, R²={r2:.5f}")
        ax.plot(xs, xs, "--", color="gray", label="y=x")
        ax.set_xlabel(xlabel); ax.set_ylabel("TEM reference (nm)")
        ax.set_title(title); ax.legend(); fig.tight_layout(); save(fig, path, cfg)

    def blind_maps(path, prefix, cal_key):
        n = cfg.blind_wafer_count
        cols = 5; rows_n = math.ceil(n/cols)
        fig, axes = plt.subplots(rows_n, cols, figsize=(16, 3.6*rows_n))
        nominals = [next(r["nominal"] for r in blind if r["wafer"] == wi)
                    for wi in range(1, n+1)]
        titles=[]
        for wi in range(1, n+1):
            vals=[r[cal_key] for r in blind if r["wafer"]==wi]
            titles.append(f"W{wi} {prefix}\nmean {np.mean(vals):.2f} nm, range {max(vals)-min(vals):.2f} nm")
        wafer_map_axes(fig, axes, cfg, nominals, titles,
                       f"{prefix} Blind Wafer Maps")
        save(fig, path, cfg)

    def blind_radius_plot(path, cal_key, ylabel, title):
        fig, ax = plt.subplots(figsize=(10, 6))
        for wi in range(1, cfg.blind_wafer_count+1):
            pts = [r for r in blind if r["wafer"] == wi]
            ax.plot([r["r"] for r in pts], [r[cal_key] for r in pts], "o-", ms=3, label=f"W{wi}")
        ax.set_xlabel("Radius (mm)"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend(ncol=5, fontsize=8)
        fig.tight_layout(); save(fig, path, cfg)

    def blind_by_site(path, value_fn, ylabel, title, color):
        # Chi-square plots: no red line at 1, no upper boundary (autoscale).
        n = cfg.blind_wafer_count
        cols = 5; rows_n = math.ceil(n/cols)
        fig, axes = plt.subplots(rows_n, cols, figsize=(17, 4*rows_n), sharex=True)
        for ax, wi in zip(np.ravel(axes), range(1, n+1)):
            pts = [r for r in blind if r["wafer"] == wi]
            vals = [value_fn(r) for r in pts]
            ax.plot(range(1, len(pts)+1), vals, "o-", color=color)
            ax.set_title(f"W{wi} mean {np.mean(vals):.2f}" if "Chi" in title
                         else f"W{wi}", fontsize=9)
            ax.set_xlabel("Site"); ax.set_ylabel(ylabel)   # y numbers on all plots
        fig.suptitle(title); fig.tight_layout(); save(fig, path, cfg)

    def doe_chisquare_by_site(path, chi_key, prefix, color, title):
        # One plot per DOE wafer; no red line at 1, no upper boundary.
        fig, axes = plt.subplots(1, len(doe_items),
                                 figsize=(5.3*len(doe_items), 5),
                                 sharex=True, sharey=False)
        for ax, (name, _) in zip(np.ravel(axes), doe_items):
            pts = [r for r in doe if r["wafer"] == name]
            chi = [r[chi_key] for r in pts]
            ax.plot(range(1, len(pts)+1), chi, "o-", color=color)
            ax.set_title(f"{prefix} DOE {name} mean {np.mean(chi):.3f}")
            ax.set_xlabel("Site"); ax.set_ylabel("Chi-square")
        fig.suptitle(title); fig.tight_layout(); save(fig, path, cfg)

    # ---- RCWA figures ----
    doe_maps(rcwa_dir/"wafer_map_3doe.png", "RCWA", "rcwa_cal")
    radius_plot(rcwa_dir/"radius_rcwa_tem.png", "rcwa_cal", "RCWA ax+b",
                "Radius Plot: RCWA Calibrated vs TEM Reference")
    correlation(rcwa_dir/"correlation_tem_ocd.png", "rcwa_raw",
                m["rcwa_ax_b"]["a"], m["rcwa_ax_b"]["b_nm"], m["rcwa_r2"],
                "OCD RCWA raw before ax+b (nm)",
                f"Correlation: {len(tem_rows)} TEM vs OCD Raw (R²={m['rcwa_r2']:.5f})")
    doe_chisquare_by_site(rcwa_dir/"rcwa_doe_chisquare_by_site.png",
                          "rcwa_chi2", "RCWA", "#1565c0",
                          "RCWA DOE Chi-square by Site")
    blind_maps(rcwa_dir/"blind_wafer_maps.png", "RCWA", "rcwa_cal")
    blind_radius_plot(rcwa_dir/"blind_radius.png", "rcwa_cal", "RCWA calibrated thickness (nm)", "RCWA Blind Test Wafers — Radius Plot")
    blind_by_site(rcwa_dir/"blind_chisquare_by_site.png",
                  lambda r: r["rcwa_chi2"], "Chi-square",
                  "RCWA Blind Chi-square by Site", "#1565c0")
    blind_by_site(rcwa_dir/"blind_layer2_by_wafer.png",
                  lambda r: r["rcwa_cal"], "Thickness (nm)",
                  "RCWA Blind Layer2 Thickness by Site", "#1565c0")

    # ---- ML figures ----
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, rmses in cv.items():
        ax.semilogx(cfg.ml_alpha_grid, rmses, "o-", label=name.capitalize())
    ax.axvline(m["ml_alpha"], color="r", ls="--",
               label=f"selected {m['ml_model']} alpha={m['ml_alpha']:g}")
    ax.set_xlabel("Alpha"); ax.set_ylabel("LOO CV RMSE (Å)")
    ax.set_title("Ridge vs Lasso Alpha Selection"); ax.legend()
    fig.tight_layout(); save(fig, ml_dir/"ml_alpha_selection.png", cfg)

    doe_maps(ml_dir/"ml_doe_wafer_maps.png", "ML", "ml_cal")
    radius_plot(ml_dir/"ml_radius_tem.png", "ml_cal", "ML ax+b",
                f"ML Radius Plot vs TEM, {m['ml_model'].capitalize()} alpha={m['ml_alpha']:g}")
    correlation(ml_dir/"ml_correlation_tem.png", "ml_raw",
                m["ml_ax_b"]["a"], m["ml_ax_b"]["b_nm"], m["ml_r2"],
                "ML raw before ax+b (nm)",
                f"ML Correlation: {len(tem_rows)} TEM vs ML Raw (R²={m['ml_r2']:.5f})")
    # ML DOE chi-square by site (same format as RCWA DOE chi-square)
    doe_chisquare_by_site(ml_dir/"ml_doe_chisquare_by_site.png",
                          "ml_chi2", "ML", "#7b1fa2",
                          f"ML DOE Chi-square by Site, "
                          f"{m['ml_model'].capitalize()} alpha={m['ml_alpha']:g}")

    blind_maps(ml_dir/"ml_blind_wafer_maps.png", "ML", "ml_cal")
    blind_radius_plot(ml_dir/"ml_blind_radius.png", "ml_cal", "ML calibrated thickness (nm)", "ML Blind Test Wafers — Radius Plot")
    blind_by_site(ml_dir/"ml_chisquare_by_site.png",
                  lambda r: r["ml_chi2"], "Chi-square",
                  f"ML Chi-square by Site, {m['ml_model'].capitalize()} "
                  f"alpha={m['ml_alpha']:g}", "#7b1fa2")
    blind_by_site(ml_dir/"ml_blind_layer2_by_wafer.png",
                  lambda r: r["ml_cal"], "Thickness (nm)",
                  "ML Blind Layer2 Thickness by Site", "#7b1fa2")


# ======================================================================
# Tables + raw CSVs (3 DOE wafers only)
# ======================================================================
def write_tables(cfg, sim, doe, tem_rows, m, out: Path):
    pos = {cfg.tem_site_indices[0]: "Center",
           cfg.tem_site_indices[len(cfg.tem_site_indices)//2]: "Middle",
           cfg.tem_site_indices[-1]: "Edge"}
    a, b = m["rcwa_ax_b"]["a"], m["rcwa_ax_b"]["b_nm"]
    lines = ["# Bias Table — TEM Reference Points", "",
             f"RCWA calibration: reported = {a:.4f} × raw {b:+.3f} nm",
             "Bias = calibrated - TEM, in Å", "",
             "| Wafer | Position | Radius mm | OCD raw nm | TEM nm | Bias Å |",
             "|---|---|---:|---:|---:|---:|"]
    for r in tem_rows:
        lines.append(f"| {r['wafer']} | {pos.get(r['site']-1,'')} | {r['r']:.0f} | "
                     f"{r['rcwa_raw']:.2f} | {r['tem']:.2f} | "
                     f"{(r['rcwa_cal']-r['tem'])*10:+.2f} |")
    lines += ["", f"Summary: RMSE {m['rcwa_tem_rmse_angstrom']:.2f} Å, "
                  f"max abs bias {m['rcwa_max_tem_bias_angstrom']:.2f} Å."]
    (out/"bias-table.md").write_text("\n".join(lines) + "\n")

    a, b = m["ml_ax_b"]["a"], m["ml_ax_b"]["b_nm"]
    lines = [f"# ML Bias Table, {m['ml_model'].capitalize()} alpha={m['ml_alpha']:g}",
             "", f"ML calibration: reported = {a:.4f} × raw {b:+.3f} nm", "",
             "| Wafer | Radius (mm) | TEM (nm) | ML raw (nm) | ML ax+b (nm) | Bias (Å) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in tem_rows:
        lines.append(f"| {r['wafer']} | {r['r']:.0f} | {r['tem']:.2f} | "
                     f"{r['ml_raw']:.2f} | {r['ml_cal']:.2f} | "
                     f"{(r['ml_cal']-r['tem'])*10:+.2f} |")
    lines += ["", f"Summary: RMSE {m['ml_tem_rmse_angstrom']:.2f} Å, "
                  f"max abs bias {m['ml_max_tem_bias_angstrom']:.2f} Å."]
    (out/"ml-bias-table.md").write_text("\n".join(lines) + "\n")

    with open(out/"reflectance_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wavelength_nm", "thickness_nm", "wafer", "reflectance"])
        for name, nom in cfg.doe_wafers.items():
            R = sim.reflectance(nom)
            for k in range(len(sim.wl)):
                w.writerow([round(float(sim.wl[k]), 2), nom, name,
                            round(float(R[k]), 6)])
    with open(out/"mueller_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wavelength_nm", "thickness_nm"]
                   + [f"m{i}{j}" for i in range(1, 5) for j in range(1, 5)])
        for name, nom in cfg.doe_wafers.items():
            M = sim.mueller(nom)
            for k in range(len(sim.wl)):
                w.writerow([round(float(sim.wl[k]), 2), nom]
                           + [round(float(x), 6) for x in M[k].ravel()])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    p.add_argument("--output-dir", default=None)
    p.add_argument("--wl-min", type=float, default=None, help="wavelength min (nm)")
    p.add_argument("--wl-max", type=float, default=None, help="wavelength max (nm)")
    p.add_argument("--wl-points", type=int, default=None)
    p.add_argument("--alpha", type=float, default=None,
                   help="user-determined ML alpha (fixed mode)")
    p.add_argument("--alpha-mode", choices=["fixed", "cv"], default=None)
    p.add_argument("--ml-model", choices=["ridge", "lasso"], default=None)
    p.add_argument("--layer1-nominal", type=float, default=None,
                   help="measured-layer nominal thickness (nm); DOE scales ±15%%")
    p.add_argument("--layer2-thickness", type=float, default=None,
                   help="fixed Layer1 thickness (nm)")
    p.add_argument("--seed", type=int, default=None, help="DOE seed (blind = seed+88)")
    args = p.parse_args()

    cfg = replace(CONFIG, stack=[replace(l) for l in CONFIG.stack],
                  materials=dict(CONFIG.materials),
                  doe_wafers=dict(CONFIG.doe_wafers))
    if args.output_dir: cfg.output_dir = args.output_dir
    if args.wl_min is not None: cfg.wavelength_min_nm = args.wl_min
    if args.wl_max is not None: cfg.wavelength_max_nm = args.wl_max
    if args.wl_points is not None: cfg.wavelength_points = args.wl_points
    if args.alpha is not None:
        cfg.ml_alpha = args.alpha; cfg.ml_alpha_mode = "fixed"
    if args.alpha_mode: cfg.ml_alpha_mode = args.alpha_mode
    if args.ml_model: cfg.ml_model = args.ml_model
    if args.layer2_thickness is not None:
        for layer in cfg.stack:
            if not layer.variable:
                layer.thickness_nm = args.layer2_thickness
                break
    if args.layer1_nominal is not None:
        nom = args.layer1_nominal
        for layer in cfg.stack:
            if layer.variable:
                layer.thickness_nm = nom
        cfg.doe_wafers = {"THK-": nom*0.85, "BSL": nom, "THK+": nom*1.15}
        cfg.rcwa_library_min_nm = nom - 25
        cfg.rcwa_library_max_nm = nom + 25
    if args.seed is not None:
        cfg.doe_seed = args.seed; cfg.blind_seed = args.seed + 88

    m = run(cfg)
    print(f"Stack: {m['stack']}")
    print(f"Wavelength: {m['wavelength_nm'][0]:g}-{m['wavelength_nm'][1]:g} nm, "
          f"{m['wavelength_nm'][2]} points")
    print(f"RCWA ax+b a={m['rcwa_ax_b']['a']:.4f} b={m['rcwa_ax_b']['b_nm']:+.3f} nm | "
          f"TEM RMSE {m['rcwa_tem_rmse_angstrom']:.2f} Å | "
          f"blind RMSE {m['rcwa_blind_rmse_angstrom']:.2f} Å, "
          f"bias {m['rcwa_blind_bias_angstrom']:+.2f} Å | "
          f"mean chi2 {m['rcwa_blind_mean_chi2']:.2f} | R²={m['rcwa_r2']:.5f}")
    print(f"ML {m['ml_model']} alpha={m['ml_alpha']:g} ({m['ml_alpha_mode']}) "
          f"ax+b a={m['ml_ax_b']['a']:.4f} b={m['ml_ax_b']['b_nm']:+.3f} nm | "
          f"TEM RMSE {m['ml_tem_rmse_angstrom']:.2f} Å | "
          f"blind RMSE {m['ml_blind_rmse_angstrom']:.2f} Å, "
          f"bias {m['ml_blind_bias_angstrom']:+.2f} Å | R²={m['ml_r2']:.5f}")
    print(f"CV best: " + ", ".join(
        f"{k} alpha={v['alpha']:g} LOO {v['loo_rmse_angstrom']:.3f} Å"
        for k, v in m["cv_best"].items()))
    print(f"Outputs written to {Path(cfg.output_dir).resolve()}")


if __name__ == "__main__":
    main()
