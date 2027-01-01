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
    init_press = params["init_press"]
    fixed_nodes = params["fixed_nodes"]
    fixed_values = params["fixed_values"]

    kc = lil_matrix((neq, neq), dtype=float)
    mm = lil_matrix((neq, neq), dtype=float)

    for iel in range(nels):
        et = int(etypes[iel]) - 1
        k_el = float(k_vals[et]) / max(1e-12, gamw * float(ell[iel]))
        m_el = float(mv_vals[et])
        km = rod_km(float(ell[iel])) * k_el
        rm = rod_mm(float(ell[iel])) * m_el
        nodes = [iel, iel + 1]
        for r_i, gr in enumerate(nodes):
            for c_i, gc in enumerate(nodes):
                kc[gr, gc] += km[r_i, c_i]
                mm[gr, gc] += rm[r_i, c_i]

    kc_csr = kc.tocsr()
    mm_csr = mm.tocsr()

    kv = kc_csr * (theta * dtim)
    bp = mm_csr + kv
    kv_rhs = bp - (kc_csr * dtim)

    loads = np.zeros(neq, dtype=float)
    loads[:] = init_press

    a0 = 0.0
    sc = 0.0
    for iel in range(nels):
        et = int(etypes[iel]) - 1
        L = float(ell[iel])
        mv = float(mv_vals[et])
        p_avg = 0.5 * (loads[iel] + loads[iel + 1])
        a0 += L * p_avg
        sc += L * mv * p_avg

    penalty = 1.0e20
    bp_lil = bp.tolil()
    storbp = {}
    for nd, val in zip(fixed_nodes, fixed_values):
        idx = int(nd) - 1
        if 0 <= idx < neq:
            bp_lil[idx, idx] += penalty
            storbp[idx] = float(bp_lil[idx, idx])
    bp_csr = bp_lil.tocsr()

    rows = []
    press_final = loads.copy()

    for j in range(1, nstep + 1):
        time = j * dtim
        newlo = kv_rhs @ loads
        for nd, val in zip(fixed_nodes, fixed_values):
            idx = int(nd) - 1
            if 0 <= idx < neq:
                newlo[idx] = storbp[idx] * float(val)

        loads = spsolve(bp_csr, newlo)

        at = 0.0
        sl = 0.0
        for iel in range(nels):
            et = int(etypes[iel]) - 1
            L = float(ell[iel])
            mv = float(mv_vals[et])
            p_avg = 0.5 * (loads[iel] + loads[iel + 1])
            at += L * p_avg
            sl += L * mv * p_avg

        uav = (a0 - at) / a0 if abs(a0) > 1e-12 else 0.0
        uavs = (sc - sl) / sc if abs(sc) > 1e-12 else 0.0

        if j == ntime:
            press_final = loads.copy()

        if j % npri == 0 or j == nstep:
            nres_idx = min(max(0, nres - 1), neq - 1)
            rows.append({
                "step": j,
                "time": round(time, 4),
                "U_av": round(float(uav), 4),
                "U_av_s": round(float(uavs), 4),
                "settlement_sc_minus_sl": round(float(sc - sl), 4),
                f"press_node_{nres_idx + 1}": round(float(loads[nres_idx]), 4),
            })

    depths = np.concatenate([[0.0], np.cumsum(ell)])
    return {
        "history": rows,
        "depths": depths,
        "press_final": press_final,
        "a0": a0,
        "sc": sc,
        "final_loads": loads,
    }


st.title("Program 8.2 — 1D Consolidation (Theta Method)")

with st.form("p82_form"):
    st.subheader("1. Mesh & Time Controls")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    nels = c1.number_input("nels", min_value=1, value=10, step=1)
    np_types = c2.number_input("np_types", min_value=1, value=1, step=1)
    dtim = c3.number_input("dtim", min_value=1e-6, value=0.5, format="%.4f")
    nstep = c4.number_input("nstep", min_value=1, value=20, step=1)
    theta = c5.number_input("theta", min_value=0.0, max_value=1.0, value=0.5, format="%.2f")
    gamw = c6.number_input("gamw", min_value=0.1, value=9.81, format="%.2f")

    c7, c8, c9 = st.columns(3)
    npri = c7.number_input("npri (print interval)", min_value=1, value=2, step=1)
    nres = c8.number_input("nres (node index, 1-based)", min_value=1, value=1, step=1)
    ntime = c9.number_input("ntime (profile step)", min_value=1, value=20, step=1)

    st.subheader("2. Material & Geometry")
    k_txt = st.text_input("k (per material type)", value="1.0")
    mv_txt = st.text_input("mv (per material type)", value="0.001")
    ell_txt = st.text_input("ell (element lengths, nels values)", value=" ".join(["1.0"] * 10))
    etypes_txt = st.text_input("etype (1-based, nels values)", value=" ".join(["1"] * 10))

    st.subheader("3. Initial & Boundary Conditions")
    init_p_txt = st.text_input("Initial pore pressure (nels + 1 values)", value=" ".join(["100.0"] * 11))
    fixed_nodes_txt = st.text_input("Fixed node IDs (1-based, drained top)", value="1")
    fixed_vals_txt = st.text_input("Fixed boundary values", value="0.0")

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
            f"Elements: {n_els} | Equations (neq): {n_els + 1} | theta={float(theta):.2f} | dt={float(dtim):.4f}",
            f"Initial area (a0): {res['a0']:.4f} | Initial settlement ref (sc): {res['sc']:.4f}",
            f"Final step: {last_row.get('step', 0)} | Final time: {last_row.get('time', 0.0)} | U_av={last_row.get('U_av', 0.0)} | U_av_s={last_row.get('U_av_s', 0.0)}",
        ]
        st.text("\n".join(summary_lines))

        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(res["press_final"], res["depths"], marker="o", color="#4c78a8")
        ax.invert_yaxis()
        ax.set_xlabel("Pore Pressure")
        ax.set_ylabel("Depth (m)")
        ax.set_title(f"Depth vs Pore Pressure (step={int(ntime)})")
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)

        buf = io.StringIO()
        buf.write("\n".join(summary_lines) + "\n")
        buf.write(pd.DataFrame(res["history"]).to_csv(index=False))
        st.download_button("Download Results (.csv)", data=buf.getvalue(), file_name="p82_results.csv", mime="text/csv")

    except Exception as exc:
        st.error(str(exc))
