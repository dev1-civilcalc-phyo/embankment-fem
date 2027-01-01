import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 8.2 - 1D Consolidation", layout="wide")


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

    # Fixed boundary overwrite မလုပ်ခင် initial pore pressure အပေါ်မှာ a0, sc တွက်သည်
    a0, sc = calc_u_and_set(init_press)

    loads = init_press.copy()
    for idx, val in fixed_map.items():
        loads[idx] = val

    rows = []
    press_final = loads.copy()
    time_final = 0.0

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
            nres_idx = min(max(0, nres - 1), neq - 1)
            rows.append({
                "step": j,
                "time": float(f"{time:.4e}"),
                "U_av": round(float(uav), 4),
                "U_av_s": round(float(uavs), 4),
                "settlement": round(float(sc - sl), 6),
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
    }


st.title("Program 8.2 — 1D Consolidation (Theta Method)")

preset = st.radio(
    "Preset",
    ["Quick Demo (10 elements)", "Figure 8.4 Example (40 elements, 4 layers)"],
    horizontal=True,
)

if preset.startswith("Figure 8.4"):
    d_nels, d_types, d_dtim, d_nstep, d_theta, d_gamw = 40, 4, 86400.0, 7200, 0.5, 9.81
    d_npri, d_nres, d_ntime = 400, 21, 740
    d_k = "2.78e-11 8.25e-11 1.17e-11 2.94e-11"
    d_mv = "6.41e-5 4.08e-5 2.04e-5 4.08e-5"
    d_ell = " ".join(["0.305"] * 10 + ["0.61"] * 10 + ["0.914"] * 10 + ["0.61"] * 10)
    d_etype = " ".join(["1"] * 10 + ["2"] * 10 + ["3"] * 10 + ["4"] * 10)
    d_init_p = " ".join(["100.0"] * 41)
    d_fixed_nodes = "1 41"
    d_fixed_vals = "0.0 0.0"
else:
    d_nels, d_types, d_dtim, d_nstep, d_theta, d_gamw = 10, 1, 1e4, 20, 1.0, 9.81
    d_npri, d_nres, d_ntime = 2, 6, 20
    d_k = "1e-11"
    d_mv = "1e-5"
    d_ell = " ".join(["1.0"] * 10)
    d_etype = " ".join(["1"] * 10)
    d_init_p = " ".join(["100.0"] * 11)
    d_fixed_nodes = "1"
    d_fixed_vals = "0.0"

with st.form("p82_form"):
    st.subheader("1. Mesh & Time Controls")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    nels = c1.number_input("nels", min_value=1, value=d_nels, step=1)
    np_types = c2.number_input("np_types", min_value=1, value=d_types, step=1)
    dtim = c3.number_input("dtim", min_value=1e-6, value=float(d_dtim), format="%.2f")
    nstep = c4.number_input("nstep", min_value=1, value=d_nstep, step=1)
    theta = c5.number_input("theta", min_value=0.0, max_value=1.0, value=float(d_theta), format="%.2f")
    gamw = c6.number_input("gamw", min_value=0.1, value=float(d_gamw), format="%.2f")

    c7, c8, c9 = st.columns(3)
    npri = c7.number_input("npri (print interval)", min_value=1, value=d_npri, step=1)
    nres = c8.number_input("nres (node index, 1-based)", min_value=1, value=d_nres, step=1)
    ntime = c9.number_input("ntime (profile step)", min_value=1, value=d_ntime, step=1)

    st.subheader("2. Material & Geometry")
    k_txt = st.text_input("k (per material type)", value=d_k)
    mv_txt = st.text_input("mv (per material type)", value=d_mv)
    ell_txt = st.text_input("ell (element lengths, nels values)", value=d_ell)
    etypes_txt = st.text_input("etype (1-based, nels values)", value=d_etype)

    st.subheader("3. Initial & Boundary Conditions")
    init_p_txt = st.text_input("Initial pore pressure (nels + 1 values)", value=d_init_p)
    fixed_nodes_txt = st.text_input("Fixed node IDs (1-based)", value=d_fixed_nodes)
    fixed_vals_txt = st.text_input("Fixed boundary values", value=d_fixed_vals)

    submitted = st.form_submit_button("Run Consolidation", type="primary")

if submitted:
    try:
        n_els = int(nels)
        n_types = int(np_types)
        params = {
            "nels": n_els,
            "gamw": float(gamw),
            "dtim": float(dtim),
            "nstep": int(nstep),
            "theta": float(theta),
            "npri": int(npri),
            "nres": int(nres),
            "ntime": int(ntime),
            "k_vals": parse_float_list(k_txt, n_types, "k"),
            "mv_vals": parse_float_list(mv_txt, n_types, "mv"),
            "ell": parse_float_list(ell_txt, n_els, "ell"),
            "etypes": parse_int_list(etypes_txt, n_els, "etype"),
            "init_press": parse_float_list(init_p_txt, n_els + 1, "initial pore pressure"),
            "fixed_nodes": parse_int_list(fixed_nodes_txt, len(fixed_nodes_txt.split()), "fixed_nodes") if fixed_nodes_txt.strip() else np.array([], dtype=int),
            "fixed_values": parse_float_list(fixed_vals_txt, len(fixed_vals_txt.split()), "fixed_values") if fixed_vals_txt.strip() else np.array([], dtype=float),
        }

        res = run_p82_consolidation(params)

        st.subheader("Time-Stepping Summary")
        st.dataframe(res["history"], use_container_width=True)

        last_row = res["history"][-1] if res["history"] else {}
        summary_lines = [
            f"Elements: {n_els} | Equations (neq): {n_els + 1} | theta={float(theta):.2f} | dt={float(dtim):.4e}",
            f"Initial area (a0): {res['a0']:.4f} | Initial settlement ref (sc): {res['sc']:.6f}",
            f"Final step: {last_row.get('step', 0)} | Final time: {last_row.get('time', 0.0):.4e} | U_av={last_row.get('U_av', 0.0)} | U_av_s={last_row.get('U_av_s', 0.0)}",
        ]
        st.text("\n".join(summary_lines))

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(res["press_final"], res["depths"], marker="o", color="#4c78a8")
        ax.invert_yaxis()
        ax.set_xlabel("Pore Pressure")
        ax.set_ylabel("Depth (m)")
        ax.set_title(f"Depth vs Pore Pressure (step={int(ntime)}, time={res['time_final']:.4e})")
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)

        buf = io.StringIO()
        buf.write("\n".join(summary_lines) + "\n")
        buf.write(pd.DataFrame(res["history"]).to_csv(index=False))
        st.download_button("Download Results (.csv)", data=buf.getvalue(), file_name="p82_results.csv", mime="text/csv")

    except Exception as exc:
        st.error(str(exc))
