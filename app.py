import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 8.2 - Multi-Layer 1D Consolidation", layout="wide")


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


def build_mesh_from_layers(layers_df: pd.DataFrame):
    if layers_df.empty:
        raise ValueError("At least one soil layer is required.")

    ell_list = []
    etypes_list = []
    k_vals = []
    mv_vals = []
    boundary_nodes = [1]

    for idx, row in layers_df.reset_index(drop=True).iterrows():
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
        "boundary_nodes": boundary_nodes,
    }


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

    k_vals = params["k_vals"]
    mv_vals = params["mv_vals"]
    etypes = params["etypes"]
    ell = params["ell"]
    init_press = params["init_press"].copy()
    fixed_nodes = params["fixed_nodes"]
    fixed_values = params["fixed_values"]

    kc = lil_matrix((neq, neq), dtype=float)
    mm = lil_matrix((neq, neq), dtype=float)

    for iel in range(nels):
        et = int(etypes[iel]) - 1
        L = float(ell[iel])
        k_el = float(k_vals[et]) / max(1e-12, gamw * L)
        m_el = float(mv_vals[et])
        km = rod_km(L) * k_el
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

    # Compute reference a0 and sc before applying fixed boundary conditions
    a0, sc = calc_u_and_set(init_press)

    loads = init_press.copy()
    for idx, val in fixed_map.items():
        loads[idx] = val

    rows = []
    press_final = loads.copy()
    time_final = 0.0
    nres_idx = min(max(0, nres - 1), neq - 1)

    for j in range(1, nstep + 1):
        time = j * dtim
        rhs_full = B @ loads
        rhs_f = rhs_full[free_idx]
        if fixed_idx.size > 0:
            p_b = np.array([fixed_map[i] for i in fixed_idx], dtype=float)
            rhs_f = rhs_f - (A_fb @ p_b)

        p_f = spsolve(A_ff, rhs_f)
        loads = np.zeros(neq, dtype=float)
        loads[free_idx] = p_f
        for idx, val in fixed_map.items():
            loads[idx] = val

        at, sl = calc_u_and_set(loads)
        uav = (a0 - at) / a0 if abs(a0) > 1e-12 else 0.0
        uavs = (sc - sl) / sc if abs(sc) > 1e-12 else 0.0

        if j == ntime:
            press_final = loads.copy()
            time_final = time

        if j % npri == 0 or j == nstep:
            rows.append({
                "step": j,
                "time_s": float(f"{time:.4e}"),
                "time_days": round(time / 86400.0, 2),
                "U_av": round(float(uav), 4),
                "U_av_s": round(float(uavs), 4),
                "settlement_m": round(float(sc - sl), 6),
                f"press_node_{nres_idx + 1}": round(float(loads[nres_idx]), 4),
            })

    depths = np.concatenate([[0.0], np.cumsum(ell)])
    return {
        "history": rows,
        "depths": depths,
        "press_final": press_final,
        "time_final": time_final,
        "a0": a0,
        "sc": sc,
        "nres_node": nres_idx + 1,
    }


st.title("Program 8.2 — Multi-Layer 1D Consolidation")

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

with st.form("p82_layer_form"):
    st.subheader("2. Time-Stepping & Water Properties")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    dtim = c1.number_input("dt (s)", min_value=1.0, value=86400.0, format="%.1f")
    nstep = c2.number_input("nstep", min_value=1, value=7200, step=1)
    theta = c3.number_input("theta", min_value=0.0, max_value=1.0, value=0.50, format="%.2f")
    gamw = c4.number_input("gamma_w (kN/m3)", min_value=0.1, value=9.81, format="%.2f")
    npri = c5.number_input("Print every N steps", min_value=1, value=400, step=1)
    ntime = c6.number_input("Profile step (ntime)", min_value=1, value=740, step=1)

    st.subheader("3. Initial Pore Pressure & Drainage")
    b1, b2, b3, b4 = st.columns(4)
    u0 = b1.number_input("Uniform u0 (kPa)", value=100.0, format="%.2f")
    drainage_mode = b2.selectbox(
        "Drainage boundary",
        [
            "Top & Bottom Drained",
            "Top Drained / Bottom Impermeable",
            "Top Impermeable / Bottom Drained",
            "Custom fixed nodes",
        ],
    )
    custom_nodes_txt = b3.text_input("Custom fixed nodes (1-based)", value="1 41")
    custom_vals_txt = b4.text_input("Custom fixed values (kPa)", value="0.0 0.0")

    nres_input = st.number_input("Monitor node index (1-based)", min_value=1, value=21, step=1)
    submitted = st.form_submit_button("Run Multi-Layer Consolidation", type="primary")

if submitted:
    try:
        mesh = build_mesh_from_layers(layers_df)
        neq = mesh["nels"] + 1
        init_press = np.full(neq, float(u0), dtype=float)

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
            "k_vals": mesh["k_vals"],
            "mv_vals": mesh["mv_vals"],
            "ell": mesh["ell"],
            "etypes": mesh["etypes"],
            "init_press": init_press,
            "fixed_nodes": fixed_nodes,
            "fixed_values": fixed_values,
        }

        res = run_p82_consolidation(params)

        st.subheader("Results Summary")
        last_row = res["history"][-1] if res["history"] else {}
        total_h = float(np.sum(mesh["ell"]))
        total_days = float(nstep) * float(dtim) / 86400.0
        boundary_str = ", ".join(map(str, mesh["boundary_nodes"]))
        summary_lines = [
            f"Total depth: {total_h:.3f} m | Elements: {mesh['nels']} | Nodes (neq): {neq} | Layer boundary nodes: [{boundary_str}]",
            f"Total time: {total_days:.1f} days ({float(nstep) * float(dtim):.4e} s) | dt={float(dtim):.1f} s | theta={float(theta):.2f}",
            f"Initial area (a0): {res['a0']:.4f} | Initial settlement ref (sc): {res['sc']:.6f} m",
            f"Final step: {last_row.get('step', 0)} | U_av={last_row.get('U_av', 0.0)} | U_av_s={last_row.get('U_av_s', 0.0)} | settlement={last_row.get('settlement_m', 0.0)} m",
        ]
        st.text("\n".join(summary_lines))

        st.dataframe(res["history"], use_container_width=True)

        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.plot(res["press_final"], res["depths"], marker="o", color="#4c78a8")
        for b_node in mesh["boundary_nodes"][1:-1]:
            ax.axhline(res["depths"][b_node - 1], color="#888888", linestyle=":", linewidth=0.9)
        ax.invert_yaxis()
        ax.set_xlabel("Excess Pore Pressure (kPa)")
        ax.set_ylabel("Depth (m)")
        ax.set_title(f"Depth vs Pore Pressure (step={min(int(ntime), int(nstep))}, time={res['time_final']:.4e} s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)

        buf = io.StringIO()
        buf.write("\n".join(summary_lines) + "\n")
        buf.write(pd.DataFrame(res["history"]).to_csv(index=False))
        st.download_button("Download Results (.csv)", data=buf.getvalue(), file_name="p82_multilayer_results.csv", mime="text/csv")

    except Exception as exc:
        st.error(str(exc))
