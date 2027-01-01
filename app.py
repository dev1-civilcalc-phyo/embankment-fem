import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import streamlit as st
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 8.2 - 1D Consolidation + FEM Mesh", layout="wide")


def parse_float_list(text: str, expected_len: int, label: str) -> np.ndarray:
    vals = [float(x) for x in text.replace(",", " ").split()]
    if len(vals) != expected_len:
        raise ValueError(f"{label}: expected {expected_len} values, got {len(vals)}.")
    return np.array(vals, dtype=float)


def parse_int_list(text: str, expected_len: int, label: str) -> np.ndarray:
    vals = [int(x) for x in text.replace(",", " ").split()]
    if len(vals) != expected_len:
        raise ValueError(f"{label}: expected {expected_len} values, got {len(vals)}.")
    return np.array(vals, dtype=int)


def rod_km(length: float) -> np.ndarray:
    return (1.0 / max(1e-12, length)) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float)


def rod_mm(length: float) -> np.ndarray:
    return (length / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]], dtype=float)


def terzaghi_u_tv(tv: np.ndarray, n_terms: int = 200) -> np.ndarray:
    """Terzaghi 1D consolidation average degree U(Tv) for uniform initial excess pore pressure."""
    tv_arr = np.asarray(tv, dtype=float)
    u = np.ones_like(tv_arr, dtype=float)
    m = np.arange(n_terms, dtype=float)
    coeff = 8.0 / (((2.0 * m + 1.0) ** 2) * (np.pi ** 2))
    exp_arg = -(((2.0 * m + 1.0) ** 2) * (np.pi ** 2) / 4.0)
    for i, t_val in enumerate(tv_arr):
        if t_val <= 0.0:
            u[i] = 0.0
        else:
            u[i] = 1.0 - float(np.sum(coeff * np.exp(exp_arg * t_val)))
    return np.clip(u, 0.0, 1.0)


def build_mesh_from_layers(layers_df: pd.DataFrame):
    if layers_df.empty:
        raise ValueError("At least one soil layer is required.")

    ell_list = []
    etypes_list = []
    k_vals = []
    mv_vals = []
    layer_names = []
    boundary_nodes = [1]

    for idx, row in layers_df.reset_index(drop=True).iterrows():
        name = str(row.get("layer", f"Layer {idx + 1}")).strip() or f"Layer {idx + 1}"
        thickness = float(row["thickness_m"])
        n_el = int(row["nels"])
        k_val = float(row["k_m_s"])
        mv_val = float(row["mv_1_kpa"])

        if thickness <= 0.0:
            raise ValueError(f"Layer {idx + 1}: thickness_m must be > 0.")
        if n_el < 1:
            raise ValueError(f"Layer {idx + 1}: nels must be >= 1.")
        if k_val <= 0.0 or mv_val <= 0.0:
            raise ValueError(f"Layer {idx + 1}: k and mv must be > 0.")

        etype_id = idx + 1
        layer_names.append(name)
        k_vals.append(k_val)
        mv_vals.append(mv_val)

        seg_len = thickness / n_el
        ell_list.extend([seg_len] * n_el)
        etypes_list.extend([etype_id] * n_el)
        boundary_nodes.append(boundary_nodes[-1] + n_el)

    return {
        "nels": len(ell_list),
        "ell": np.array(ell_list, dtype=float),
        "etypes": np.array(etypes_list, dtype=int),
        "k_vals": np.array(k_vals, dtype=float),
        "mv_vals": np.array(mv_vals, dtype=float),
        "layer_names": layer_names,
        "boundary_nodes": boundary_nodes,
    }


def compute_hydrostatic_u(depths: np.ndarray, gwt_depth: float, gamw: float) -> np.ndarray:
    return np.maximum(0.0, (depths - float(gwt_depth)) * float(gamw))


def compute_equivalent_cv(layers_df: pd.DataFrame, gamw: float, mode: str = "Thickness-weighted") -> float:
    total_h = float(layers_df["thickness_m"].sum())
    if total_h <= 0.0:
        return 1e-8
    h_arr = layers_df["thickness_m"].to_numpy(dtype=float)
    k_arr = layers_df["k_m_s"].to_numpy(dtype=float)
    mv_arr = layers_df["mv_1_kpa"].to_numpy(dtype=float)
    cv_arr = k_arr / np.maximum(1e-18, gamw * mv_arr)

    if mode == "Harmonic cv":
        return float(total_h / np.sum(h_arr / np.maximum(1e-18, cv_arr)))
    if mode == "Equivalent k_harm / mv_avg":
        k_harm = float(total_h / np.sum(h_arr / np.maximum(1e-18, k_arr)))
        mv_avg = float(np.sum(h_arr * mv_arr) / total_h)
        return float(k_harm / max(1e-18, gamw * mv_avg))
    return float(np.sum(h_arr * cv_arr) / total_h)


def plot_fem_mesh_diagram(
    depths: np.ndarray,
    etypes: np.ndarray,
    boundary_nodes: list,
    fixed_nodes: np.ndarray,
    fixed_values: np.ndarray,
    gwt_depth: float,
):
    nels = len(depths) - 1
    neq = len(depths)
    total_h = float(depths[-1])
    palette = ["#f4e7d3", "#e6efe0", "#e3ebf2", "#efe6df", "#ebe4f5", "#e0f0f0"]

    fig, ax = plt.subplots(figsize=(9.5, max(4.8, min(8.5, 0.25 * len(boundary_nodes) + 4.5))))

    boundary_set = set(boundary_nodes)
    b_depths = [depths[n - 1] for n in boundary_nodes]
    for i in range(len(b_depths) - 1):
        z0, z1 = b_depths[i], b_depths[i + 1]
        rect = Rectangle((0.0, z0), 1.0, z1 - z0, facecolor=palette[i % len(palette)], edgecolor="none", alpha=0.85)
        ax.add_patch(rect)
        ax.axhline(z1, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)

    x_spine = 0.42
    ax.plot(np.full(neq, x_spine), depths, color="#222222", linewidth=2.2, zorder=3)

    label_every = max(1, nels // 24)
    for iel in range(nels):
        z_mid = 0.5 * (depths[iel] + depths[iel + 1])
        et = int(etypes[iel])
        ax.plot([x_spine - 0.03, x_spine + 0.03], [depths[iel], depths[iel]], color="#222222", linewidth=1.1, zorder=4)
        if iel % label_every == 0 or nels <= 40:
            ax.text(
                x_spine - 0.05,
                z_mid,
                f"e{iel+1} (t{et})",
                ha="right",
                va="center",
                fontsize=7.2,
                color="#333333",
            )

    node_step = max(1, neq // 30)
    fixed_map = {int(nd): float(val) for nd, val in zip(fixed_nodes, fixed_values)}
    for idx in range(neq):
        nd = idx + 1
        z = depths[idx]
        is_bound = nd in boundary_set
        is_fixed = nd in fixed_map
        if is_fixed:
            ax.scatter([x_spine], [z], s=75, color="#d62728", edgecolor="#111111", zorder=6)
            ax.text(
                x_spine + 0.06,
                z,
                f"Node {nd} (z={z:.2f}m) — FIXED u={fixed_map[nd]:.1f}",
                ha="left",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#b22222",
            )
        elif is_bound or (idx % node_step == 0):
            ax.scatter([x_spine], [z], s=42 if is_bound else 22, color="#1f77b4" if is_bound else "#222222", zorder=5)
            ax.text(
                x_spine + 0.06,
                z,
                f"Node {nd} (z={z:.2f}m)" + (" [Layer Interface]" if is_bound else ""),
                ha="left",
                va="center",
                fontsize=7.6 if is_bound else 7.0,
                fontweight="bold" if is_bound else "normal",
                color="#0b4f8a" if is_bound else "#333333",
            )

    if 0.0 <= gwt_depth <= total_h:
        ax.axhline(gwt_depth, color="#0066cc", linestyle=":", linewidth=1.6)
        ax.text(0.98, gwt_depth, f"GWT={gwt_depth:.2f}m", ha="right", va="bottom", fontsize=7.8, color="#0066cc")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(total_h + 0.04 * total_h, -0.04 * total_h)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)")
    ax.set_title(f"FEM 1D Discretization Model ({nels} elements, {neq} nodes, red = Dirichlet BC)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    plt.tight_layout()
    return fig


def plot_dashboard(
    layers_df: pd.DataFrame,
    gwt_depth: float,
    surcharge_q: float,
    drainage_mode: str,
    depths: np.ndarray,
    u_hydro: np.ndarray,
    u_excess_init: np.ndarray,
    u_excess_profile: np.ndarray,
    history_df: pd.DataFrame,
    time_final: float,
    settlement_final_m: float,
    sc_m: float,
    monitor_node: int,
    excess_col: str,
    total_col: str,
):
    total_h = float(depths[-1])
    palette = ["#d9b382", "#c8d5b9", "#b8c4d0", "#d6c3b3", "#c5b4e3", "#b7d7d8"]

    fig, (ax_sec, ax_u, ax_s, ax_m) = plt.subplots(
        1, 4, figsize=(19.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0, 1.15, 1.05]}
    )

    z_top = 0.0
    for idx, row in layers_df.reset_index(drop=True).iterrows():
        h = float(row["thickness_m"])
        color = palette[idx % len(palette)]
        rect = Rectangle((0.0, z_top), 1.0, h, facecolor=color, edgecolor="#333333", linewidth=1.0)
        ax_sec.add_patch(rect)
        mid_z = z_top + 0.5 * h
        label = (
            f"{row.get('layer', f'Layer {idx+1}')}\n"
            f"H={h:.2f} m | k={float(row['k_m_s']):.2e}\n"
            f"mv={float(row['mv_1_kpa']):.2e}"
        )
        ax_sec.text(0.5, mid_z, label, ha="center", va="center", fontsize=7.6, color="#111111")
        z_top += h

    for x_pos in np.linspace(0.1, 0.9, 9):
        ax_sec.annotate(
            "",
            xy=(x_pos, 0.0),
            xytext=(x_pos, -0.06 * total_h),
            arrowprops=dict(arrowstyle="->", color="#b22222", lw=1.4),
            annotation_clip=False,
        )
    ax_sec.text(
        0.5,
        -0.095 * total_h,
        f"Surcharge q = {surcharge_q:.1f} kPa",
        ha="center",
        va="bottom",
        color="#b22222",
        fontweight="bold",
        fontsize=8.5,
    )

    if 0.0 <= gwt_depth <= total_h:
        ax_sec.axhline(gwt_depth, color="#0066cc", linestyle="--", linewidth=2.0)
        ax_sec.plot(0.08, gwt_depth, marker="v", markersize=9, color="#0066cc")
        ax_sec.text(
            0.98,
            gwt_depth - 0.015 * total_h,
            f"GWT ({gwt_depth:.2f} m)",
            ha="right",
            va="bottom",
            color="#004c99",
            fontsize=8.0,
            fontweight="bold",
        )

    if "Top" in drainage_mode and "Drained" in drainage_mode.split("/")[0]:
        ax_sec.text(0.02, 0.015 * total_h, "Top: Drained", ha="left", va="top", fontsize=7.8, color="#005500", fontweight="bold")
    if "Bottom Drained" in drainage_mode:
        ax_sec.axhline(total_h, color="#008000", linewidth=3.0)
        ax_sec.text(0.02, total_h - 0.015 * total_h, "Bottom: Drained", ha="left", va="bottom", fontsize=7.8, color="#005500", fontweight="bold")
    elif "Bottom Impermeable" in drainage_mode:
        ax_sec.axhline(total_h, color="#222222", linewidth=4.0)
        ax_sec.text(0.02, total_h - 0.015 * total_h, "Bottom: Impermeable", ha="left", va="bottom", fontsize=7.8, color="#222222", fontweight="bold")

    ax_sec.set_xlim(0.0, 1.0)
    ax_sec.set_xticks([])
    ax_sec.set_ylim(total_h, -0.13 * total_h)
    ax_sec.set_ylabel("Depth (m)")
    ax_sec.set_title("Soil Profile Cross Section")
    ax_sec.grid(True, axis="y", linestyle=":", alpha=0.4)

    ax_u.plot(u_hydro, depths, linestyle="-.", color="#0066cc", linewidth=1.6, label="Hydrostatic u_hydro")
    ax_u.plot(u_excess_init, depths, linestyle="--", color="#b22222", linewidth=1.4, label="Initial Excess Δu_0")
    ax_u.plot(u_excess_profile, depths, marker="o", markersize=3.0, color="#1f77b4", label="Profile Excess Δu")
    ax_u.plot(u_hydro + u_excess_profile, depths, color="#2ca02c", linewidth=1.8, label="Profile Total u")
    ax_u.set_ylim(total_h, -0.13 * total_h)
    ax_u.set_xlabel("Pore Pressure (kPa)")
    ax_u.set_title("Pore Pressure vs Depth")
    ax_u.grid(True, linestyle="--", alpha=0.4)
    ax_u.legend(loc="best", fontsize=7.5)

    if not history_df.empty:
        t_days = history_df["time_days"].to_numpy(dtype=float)
        s_mm = history_df["settlement_m"].to_numpy(dtype=float) * 1000.0
        u_pct = history_df["U_av_s"].to_numpy(dtype=float) * 100.0

        ax_s.plot(t_days, s_mm, color="#8b4513", linewidth=2.2, marker="o", markersize=3.2, label="Settlement (mm)")
        ax_s.axhline(sc_m * 1000.0, color="#8b4513", linestyle=":", linewidth=1.3, label=f"Ultimate S_c ({sc_m*1000:.1f} mm)")
        ax_s.scatter([time_final / 86400.0], [settlement_final_m * 1000.0], color="#d62728", zorder=5, s=42, label="Final Settlement")
        ax_s.set_xlabel("Time (days)")
        ax_s.set_ylabel("Settlement (mm)", color="#8b4513")
        ax_s.tick_params(axis="y", labelcolor="#8b4513")
        ax_s.grid(True, linestyle="--", alpha=0.4)

        ax_u_twin = ax_s.twinx()
        ax_u_twin.plot(t_days, u_pct, color="#1f77b4", linestyle="--", linewidth=1.6, label="U_av_s (%)")
        ax_u_twin.set_ylabel("Consolidation U_av_s (%)", color="#1f77b4")
        ax_u_twin.tick_params(axis="y", labelcolor="#1f77b4")
        ax_u_twin.set_ylim(0, 105)

        lines_1, labels_1 = ax_s.get_legend_handles_labels()
        lines_2, labels_2 = ax_u_twin.get_legend_handles_labels()
        ax_s.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower right", fontsize=7.2)

        # 4th subplot: Monitor node excess_u vs time
        if excess_col in history_df.columns:
            ex_vals = history_df[excess_col].to_numpy(dtype=float)
            ax_m.plot(t_days, ex_vals, color="#d62728", linewidth=2.1, marker="o", markersize=3.2, label=f"Excess Δu (Node {monitor_node})")
        if total_col in history_df.columns:
            tot_vals = history_df[total_col].to_numpy(dtype=float)
            ax_m.plot(t_days, tot_vals, color="#2ca02c", linewidth=1.5, linestyle="--", label=f"Total u (Node {monitor_node})")
        z_mon = depths[min(max(0, monitor_node - 1), len(depths) - 1)]
        ax_m.set_xlabel("Time (days)")
        ax_m.set_ylabel("Pore Pressure (kPa)")
        ax_m.set_title(f"Monitor Node {monitor_node} (z={z_mon:.2f} m) vs Time")
        ax_m.grid(True, linestyle="--", alpha=0.4)
        ax_m.legend(loc="best", fontsize=7.5)

    ax_s.set_title("Settlement & Degree of Consolidation")
    plt.tight_layout()
    return fig


def plot_terzaghi_comparison(history_df: pd.DataFrame, total_h: float, drainage_mode: str, cv_eq: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))

    if drainage_mode == "Top & Bottom Drained":
        hd = 0.5 * total_h
    elif drainage_mode in ("Top Drained / Bottom Impermeable", "Top Impermeable / Bottom Drained"):
        hd = total_h
    else:
        hd = 0.5 * total_h

    t_sec = history_df["time_s"].to_numpy(dtype=float)
    tv_vals = cv_eq * t_sec / max(1e-12, hd ** 2)
    u_fem = history_df["U_av_s"].to_numpy(dtype=float)
    u_terz = terzaghi_u_tv(tv_vals)

    tv_grid = np.logspace(-3, 0.4, 200)
    ax1.plot(tv_grid, terzaghi_u_tv(tv_grid), color="#111111", linewidth=2.0, label="Terzaghi Analytical U(Tv)")
    ax1.scatter(tv_vals, u_fem, color="#d62728", s=38, zorder=5, label="FEM (Program 8.2) U_av_s")
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Time Factor Tv (log scale)")
    ax1.set_ylabel("Average Degree of Consolidation U")
    ax1.set_title(f"FEM vs Terzaghi Analytical (Hd={hd:.2f} m, cv_eq={cv_eq:.2e} m²/s)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    t_days = history_df["time_days"].to_numpy(dtype=float)
    ax2.plot(t_days, u_terz * 100.0, color="#111111", linestyle="--", linewidth=1.8, label="Terzaghi Exact U(Tv) (%)")
    ax2.plot(t_days, u_fem * 100.0, color="#1f77b4", marker="o", markersize=4, linewidth=2.0, label="FEM U_av_s (%)")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("Consolidation U (%)")
    ax2.set_title("Consolidation vs Time Comparison")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()

    comp_df = pd.DataFrame({
        "step": history_df["step"],
        "time_days": t_days,
        "Tv": np.round(tv_vals, 4),
        "U_FEM": np.round(u_fem, 4),
        "U_Terzaghi": np.round(u_terz, 4),
        "abs_diff": np.round(np.abs(u_fem - u_terz), 4),
    })
    rmse = float(np.sqrt(np.mean((u_fem - u_terz) ** 2)))
    max_err = float(np.max(np.abs(u_fem - u_terz)))
    return fig, comp_df, rmse, max_err


def run_p82_consolidation(params: dict) -> dict:
    nels = int(params["nels"])
    neq = nels + 1
    gamw = float(params["gamw"])
    dtim = float(params["dtim"])
    nstep = int(params["nstep"])
    theta = float(params["theta"])
    npri = max(1, int(params["npri"]))
    nres = int(params["nres"])
    ntime = int(params["ntime"])
    mass_mode = params.get("mass_mode", "Consistent (P8.2)")

    k_vals = params["k_vals"]
    mv_vals = params["mv_vals"]
    etypes = params["etypes"]
    ell = params["ell"]
    init_excess = params["init_excess"].copy()
    u_hydro = params["u_hydro"].copy()
    fixed_nodes = params["fixed_nodes"]
    fixed_values = params["fixed_values"]

    kc = lil_matrix((neq, neq), dtype=float)
    mm = lil_matrix((neq, neq), dtype=float)

    for iel in range(nels):
        et = int(etypes[iel]) - 1
        L = float(ell[iel])
        k_el = float(k_vals[et]) / max(1e-12, gamw)
        m_el = float(mv_vals[et])
        km = rod_km(L) * k_el
        if mass_mode == "Lumped":
            rm = 0.5 * L * m_el * np.eye(2, dtype=float)
        else:
            rm = rod_mm(L) * m_el
        nodes = [iel, iel + 1]
        for r_i, gr in enumerate(nodes):
            for c_i, gc in enumerate(nodes):
                kc[gr, gc] += km[r_i, c_i]
                mm[gr, gc] += rm[r_i, c_i]

    kc_csr = kc.tocsr()
    mm_csr = mm.tocsr()

    A = (mm_csr + theta * dtim * kc_csr).tocsr()
    B = (mm_csr - (1.0 - theta) * dtim * kc_csr).tocsr()

    fixed_map = {}
    for nd, val in zip(fixed_nodes, fixed_values):
        idx = int(nd) - 1
        if 0 <= idx < neq:
            fixed_map[idx] = float(val)

    free_idx = np.array([i for i in range(neq) if i not in fixed_map], dtype=int)
    fixed_idx = np.array(sorted(fixed_map.keys()), dtype=int)

    A_ff = A[free_idx, :][:, free_idx].tocsr()
    A_fb = A[free_idx, :][:, fixed_idx].tocsr() if fixed_idx.size > 0 else None

    def calc_u_and_set(p_vec: np.ndarray):
        area = 0.0
        vol_comp = 0.0
        for iel in range(nels):
            et = int(etypes[iel]) - 1
            L = float(ell[iel])
            mv = float(mv_vals[et])
            p_avg = 0.5 * (p_vec[iel] + p_vec[iel + 1])
            area += L * p_avg
            vol_comp += L * mv * p_avg
        return area, vol_comp

    a0, sc = calc_u_and_set(init_excess)

    u_ex = init_excess.copy()
    for idx, val in fixed_map.items():
        u_ex[idx] = val

    rows = []
    u_ex_profile = u_ex.copy()
    time_profile = 0.0
    nres_idx = min(max(0, nres - 1), neq - 1)
    excess_col = f"excess_u_node_{nres_idx + 1}"
    total_col = f"total_u_node_{nres_idx + 1}"

    for j in range(1, nstep + 1):
        time = j * dtim
        rhs_full = B @ u_ex
        rhs_f = rhs_full[free_idx]
        if fixed_idx.size > 0:
            p_b = np.array([fixed_map[i] for i in fixed_idx], dtype=float)
            rhs_f = rhs_f - (A_fb @ p_b)

        p_f = spsolve(A_ff, rhs_f)
        u_ex = np.zeros(neq, dtype=float)
        u_ex[free_idx] = p_f
        for idx, val in fixed_map.items():
            u_ex[idx] = val

        at, sl = calc_u_and_set(u_ex)
        uav = (a0 - at) / a0 if abs(a0) > 1e-12 else 0.0
        uavs = (sc - sl) / sc if abs(sc) > 1e-12 else 0.0
        set_now = sc - sl

        if j == ntime:
            u_ex_profile = u_ex.copy()
            time_profile = time

        if j % npri == 0 or j == nstep:
            rows.append({
                "step": j,
                "time_s": float(f"{time:.4e}"),
                "time_days": round(time / 86400.0, 2),
                "U_av": round(float(uav), 4),
                "U_av_s": round(float(uavs), 4),
                "settlement_m": round(float(set_now), 6),
                "settlement_mm": round(float(set_now * 1000.0), 2),
                excess_col: round(float(u_ex[nres_idx]), 4),
                total_col: round(float(u_hydro[nres_idx] + u_ex[nres_idx]), 4),
            })

    depths = np.concatenate([[0.0], np.cumsum(ell)])
    return {
        "history": rows,
        "depths": depths,
        "u_hydro": u_hydro,
        "u_excess_init": init_excess,
        "u_excess_final": u_ex,
        "u_excess_profile": u_ex_profile,
        "time_final": nstep * dtim,
        "time_profile": time_profile,
        "settlement_final_m": float(sc - calc_u_and_set(u_ex)[1]),
        "a0": a0,
        "sc": sc,
        "monitor_node": nres_idx + 1,
        "excess_col": excess_col,
        "total_col": total_col,
    }


st.title("Program 8.2 — 1D Consolidation + FEM Mesh + Terzaghi")

default_layers = pd.DataFrame([
    {"layer": "Layer 1 (Top Clay)", "thickness_m": 3.05, "nels": 10, "k_m_s": 2.78e-11, "mv_1_kpa": 6.41e-5},
    {"layer": "Layer 2 (Silty Clay)", "thickness_m": 6.10, "nels": 10, "k_m_s": 8.25e-11, "mv_1_kpa": 4.08e-5},
    {"layer": "Layer 3 (Stiff Clay)", "thickness_m": 9.14, "nels": 10, "k_m_s": 1.17e-11, "mv_1_kpa": 2.04e-5},
    {"layer": "Layer 4 (Lower Clay)", "thickness_m": 6.10, "nels": 10, "k_m_s": 2.94e-11, "mv_1_kpa": 4.08e-5},
])

st.subheader("1. Soil Layers & Properties")
layers_df = st.data_editor(
    default_layers,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "layer": st.column_config.TextColumn("Layer Name"),
        "thickness_m": st.column_config.NumberColumn("Thickness (m)", min_value=0.01, format="%.3f"),
        "nels": st.column_config.NumberColumn("Elements (nels)", min_value=1, step=1),
        "k_m_s": st.column_config.NumberColumn("k (m/s)", format="%.3e"),
        "mv_1_kpa": st.column_config.NumberColumn("mv (1/kPa)", format="%.3e"),
    },
)

with st.form("p82_fem_form"):
    st.subheader("2. Ground Water Table, Surcharge Loading & Drainage")
    g1, g2, g3, g4 = st.columns(4)
    gwt_depth = g1.number_input("Ground Water Table depth (m)", min_value=0.0, value=0.0, format="%.2f")
    surcharge_q = g2.number_input("Surface Surcharge Load q (kPa)", min_value=0.0, value=100.0, format="%.2f")
    gamw = g3.number_input("Water unit weight gamma_w (kN/m3)", min_value=0.1, value=9.81, format="%.2f")
    drainage_mode = g4.selectbox(
        "Drainage boundary",
        [
            "Top & Bottom Drained",
            "Top Drained / Bottom Impermeable",
            "Top Impermeable / Bottom Drained",
            "Custom fixed nodes",
        ],
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    dtim = c1.number_input("dt (s)", min_value=1.0, value=86400.0, format="%.1f")
    nstep = c2.number_input("nstep", min_value=1, value=7200, step=1)
    theta = c3.number_input("theta", min_value=0.0, max_value=1.0, value=0.50, format="%.2f")
    npri = c4.number_input("Print every N steps", min_value=1, value=400, step=1)
    ntime = c5.number_input("Profile step (ntime)", min_value=1, value=740, step=1)
    nres_input = c6.number_input("Monitor node (1-based)", min_value=1, value=21, step=1)

    m1, m2 = st.columns(2)
    mass_mode = m1.selectbox("Mass matrix formulation", ["Consistent (P8.2)", "Lumped"])
    cv_mode = m2.selectbox(
        "Equivalent cv for Terzaghi comparison",
        ["Thickness-weighted", "Harmonic cv", "Equivalent k_harm / mv_avg"],
    )

    custom_nodes_txt = st.text_input("Custom fixed excess-u nodes (1-based)", value="1 41")
    custom_vals_txt = st.text_input("Custom fixed excess-u values (kPa)", value="0.0 0.0")

    submitted = st.form_submit_button("Run Consolidation & Compare with Terzaghi", type="primary")

if submitted:
    try:
        mesh = build_mesh_from_layers(layers_df)
        neq = mesh["nels"] + 1
        depths = np.concatenate([[0.0], np.cumsum(mesh["ell"])])
        u_hydro = compute_hydrostatic_u(depths, float(gwt_depth), float(gamw))
        init_excess = np.full(neq, float(surcharge_q), dtype=float)

        if drainage_mode == "Top & Bottom Drained":
            fixed_nodes = np.array([1, neq], dtype=int)
            fixed_values = np.array([0.0, 0.0], dtype=float)
        elif drainage_mode == "Top Drained / Bottom Impermeable":
            fixed_nodes = np.array([1], dtype=int)
            fixed_values = np.array([0.0], dtype=float)
        elif drainage_mode == "Top Impermeable / Bottom Drained":
            fixed_nodes = np.array([neq], dtype=int)
            fixed_values = np.array([0.0], dtype=float)
        else:
            fixed_nodes = (
                parse_int_list(custom_nodes_txt, len(custom_nodes_txt.split()), "Custom fixed nodes")
                if custom_nodes_txt.strip()
                else np.array([], dtype=int)
            )
            fixed_values = (
                parse_float_list(custom_vals_txt, len(custom_vals_txt.split()), "Custom fixed values")
                if custom_vals_txt.strip()
                else np.array([], dtype=float)
            )

        params = {
            "nels": mesh["nels"],
            "gamw": float(gamw),
            "dtim": float(dtim),
            "nstep": int(nstep),
            "theta": float(theta),
            "npri": int(npri),
            "nres": int(nres_input),
            "ntime": min(int(ntime), int(nstep)),
            "mass_mode": mass_mode,
            "k_vals": mesh["k_vals"],
            "mv_vals": mesh["mv_vals"],
            "ell": mesh["ell"],
            "etypes": mesh["etypes"],
            "init_excess": init_excess,
            "u_hydro": u_hydro,
            "fixed_nodes": fixed_nodes,
            "fixed_values": fixed_values,
        }

        res = run_p82_consolidation(params)
        history_df = pd.DataFrame(res["history"])

        st.subheader("FEM 1D Discretization Model")
        fig_mesh = plot_fem_mesh_diagram(
            depths=res["depths"],
            etypes=mesh["etypes"],
            boundary_nodes=mesh["boundary_nodes"],
            fixed_nodes=fixed_nodes,
            fixed_values=fixed_values,
            gwt_depth=float(gwt_depth),
        )
        st.pyplot(fig_mesh)

        st.subheader("Soil Profile, Pore Pressure, Settlement & Monitor Node Dashboard")
        fig_dash = plot_dashboard(
            layers_df=layers_df,
            gwt_depth=float(gwt_depth),
            surcharge_q=float(surcharge_q),
            drainage_mode=drainage_mode,
            depths=res["depths"],
            u_hydro=res["u_hydro"],
            u_excess_init=res["u_excess_init"],
            u_excess_profile=res["u_excess_profile"],
            history_df=history_df,
            time_final=res["time_final"],
            settlement_final_m=res["settlement_final_m"],
            sc_m=res["sc"],
            monitor_node=res["monitor_node"],
            excess_col=res["excess_col"],
            total_col=res["total_col"],
        )
        st.pyplot(fig_dash)

        st.subheader("Terzaghi Analytical Comparison")
        total_h = float(np.sum(mesh["ell"]))
        cv_eq = compute_equivalent_cv(layers_df, float(gamw), mode=cv_mode)
        fig_terz, comp_df, rmse, max_err = plot_terzaghi_comparison(
            history_df=history_df,
            total_h=total_h,
            drainage_mode=drainage_mode,
            cv_eq=cv_eq,
        )
        st.pyplot(fig_terz)
        st.caption(
            f"cv_mode={cv_mode} (cv_eq={cv_eq:.3e} m²/s) | mass_mode={mass_mode} | "
            f"RMSE={rmse:.4f}, Max |ΔU|={max_err:.4f}"
        )

        last_row = res["history"][-1] if res["history"] else {}
        total_days = float(nstep) * float(dtim) / 86400.0
        boundary_str = ", ".join(map(str, mesh["boundary_nodes"]))
        summary_lines = [
            f"Total depth: {total_h:.3f} m | GWT: {float(gwt_depth):.2f} m | Surcharge q: {float(surcharge_q):.2f} kPa | Boundary nodes: [{boundary_str}]",
            f"Total time: {total_days:.1f} days ({float(nstep) * float(dtim):.4e} s) | dt={float(dtim):.1f} s | theta={float(theta):.2f}",
            f"Ultimate settlement (sc): {res['sc']*1000.0:.2f} mm | Final U_av_s={last_row.get('U_av_s', 0.0)} | Final settlement={last_row.get('settlement_mm', 0.0)} mm",
            f"Terzaghi comparison (cv_eq={cv_eq:.3e} m²/s): RMSE={rmse:.4f}, Max |ΔU|={max_err:.4f}",
        ]
        st.text("\n".join(summary_lines))

        st.subheader("Time-Stepping & Terzaghi Comparison Table")
        merged_df = history_df.merge(comp_df[["step", "Tv", "U_Terzaghi", "abs_diff"]], on="step", how="left")
        st.dataframe(merged_df, use_container_width=True)

        buf = io.StringIO()
        buf.write("\n".join(summary_lines) + "\n")
        buf.write(merged_df.to_csv(index=False))
        st.download_button("Download Results (.csv)", data=buf.getvalue(), file_name="p82_fem_mesh_results.csv", mime="text/csv")

    except Exception as exc:
        st.error(str(exc))
