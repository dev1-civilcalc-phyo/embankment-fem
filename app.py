import io
import math
import numpy as np
import streamlit as st
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 6.9 - Embankment FEM", layout="wide")


def deemat(e: float, v: float) -> np.ndarray:
    c = e / ((1.0 + v) * (1.0 - 2.0 * v))
    dee = np.zeros((4, 4), dtype=float)
    dee[0, 0] = c * (1.0 - v)
    dee[0, 1] = c * v
    dee[1, 0] = c * v
    dee[1, 1] = c * (1.0 - v)
    dee[0, 3] = c * v
    dee[3, 0] = c * v
    dee[1, 3] = c * v
    dee[3, 1] = c * v
    dee[3, 3] = c * (1.0 - v)
    dee[2, 2] = 0.5 * e / (1.0 + v)
    return dee


def gauss_quad_2x2():
    g = 1.0 / math.sqrt(3.0)
    pts = np.array([[-g, -g], [g, -g], [g, g], [-g, g]], dtype=float)
    wts = np.ones(4, dtype=float)
    return pts, wts


def shape_fun_q8(xi: float, eta: float) -> np.ndarray:
    n = np.zeros(8, dtype=float)
    n[0] = -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta)
    n[1] = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
    n[2] = -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta)
    n[3] = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
    n[4] = -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta)
    n[5] = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
    n[6] = -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta)
    n[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
    return n


def shape_der_q8(xi: float, eta: float) -> np.ndarray:
    d = np.zeros((2, 8), dtype=float)
    d[0, 0] = -0.25 * (1.0 - eta) * (2.0 * xi + eta)
    d[0, 1] = -xi * (1.0 - eta)
    d[0, 2] = -0.25 * (1.0 - eta) * (2.0 * xi - eta)
    d[0, 3] = 0.5 * (1.0 - eta * eta)
    d[0, 4] = -0.25 * (1.0 + eta) * (2.0 * xi + eta)
    d[0, 5] = -xi * (1.0 + eta)
    d[0, 6] = -0.25 * (1.0 + eta) * (2.0 * xi - eta)
    d[0, 7] = -0.5 * (1.0 - eta * eta)

    d[1, 0] = -0.25 * (1.0 - xi) * (xi + 2.0 * eta)
    d[1, 1] = -0.5 * (1.0 - xi * xi)
    d[1, 2] = -0.25 * (1.0 + xi) * (-xi + 2.0 * eta)
    d[1, 3] = -eta * (1.0 + xi)
    d[1, 4] = -0.25 * (1.0 + xi) * (xi + 2.0 * eta)
    d[1, 5] = 0.5 * (1.0 - xi * xi)
    d[1, 6] = -0.25 * (1.0 - xi) * (-xi + 2.0 * eta)
    d[1, 7] = -eta * (1.0 - xi)
    return d


def beemat_q8(deriv: np.ndarray) -> np.ndarray:
    bee = np.zeros((4, 16), dtype=float)
    for i in range(8):
        col = 2 * i
        dx, dy = deriv[0, i], deriv[1, i]
        bee[0, col] = dx
        bee[1, col + 1] = dy
        bee[2, col] = dy
        bee[2, col + 1] = dx
    return bee


def invar(stress: np.ndarray):
    sxx, syy, txy, szz = stress
    sigm = (sxx + syy + szz) / 3.0
    sx = sxx - sigm
    sy = syy - sigm
    sz = szz - sigm
    s2 = 0.5 * (sx * sx + sy * sy + sz * sz) + txy * txy
    dsbar = math.sqrt(max(0.0, 3.0 * s2))
    if dsbar <= 1e-12:
        return sigm, 0.0, 0.0
    s3 = sx * sy * sz - txy * txy * sz
    val = max(-1.0, min(1.0, -13.5 * s3 / (dsbar ** 3)))
    lode_theta = math.asin(val) / 3.0
    return sigm, dsbar, lode_theta


def mocouf(phi_deg: float, c: float, sigm: float, dsbar: float, lode_theta: float) -> float:
    ph = math.radians(phi_deg)
    snph = math.sin(ph)
    csth = math.cos(lode_theta)
    snth = math.sin(lode_theta)
    return sigm * snph + dsbar * (csth / math.sqrt(3.0) - snth * snph / 3.0) - c * math.cos(ph)


def mocouq(psi_deg: float, dsbar: float, lode_theta: float):
    ps = math.radians(psi_deg)
    snps = math.sin(ps)
    csth = math.cos(lode_theta)
    snth = math.sin(lode_theta)
    dq1 = snps / 3.0
    denom = max(1e-6, dsbar)
    cos_t = max(1e-6, csth)
    dq2 = (math.sqrt(3.0) * 0.5 * snth / cos_t + 0.5 * snps * csth / cos_t) / denom
    dq3 = (2.0 * snps * math.sin(3.0 * lode_theta) / (3.0 * (cos_t ** 2))) / (denom * denom)
    return dq1, dq2, dq3


def formm(stress: np.ndarray):
    sxx, syy, txy, szz = stress
    sigm = (sxx + syy + szz) / 3.0
    s = np.array([sxx - sigm, syy - sigm, txy, szz - sigm], dtype=float)
    m1 = np.array([[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 0, 1]], dtype=float) / 3.0
    m2 = np.outer(s, s)
    m3 = np.eye(4, dtype=float)
    m3[2, 2] = 0.5
    return m1, m2, m3


def parse_float_list(text: str, expected_len: int, label: str) -> np.ndarray:
    vals = [float(x) for x in text.replace(",", " ").split()]
    if len(vals) != expected_len:
        raise ValueError(f"{label}: expected {expected_len} values, got {len(vals)}.")
    return np.array(vals, dtype=float)


def parse_restraints(text: str) -> list[tuple[int, int, int]]:
    tokens = [int(x) for x in text.replace(",", " ").split()]
    if len(tokens) % 3 != 0:
        raise ValueError("Boundary restraints must contain groups of 3 integers: node fx fy.")
    return [(tokens[i], tokens[i + 1], tokens[i + 2]) for i in range(0, len(tokens), 3)]


def build_grid(params: dict):
    fwidth = params["fwidth"]
    fdepth = params["fdepth"]
    ewidth = params["ewidth"]
    edepth = params["edepth"]
    enye = params["enye"]
    lifts = params["lifts"]

    x_coords = list(fwidth)
    x_max_f = fwidth[-1]
    for w in ewidth[1:]:
        if w > x_max_f:
            x_coords.append(float(w))
    x_coords = np.array(sorted(set(x_coords)), dtype=float)

    y_coords = np.concatenate([fdepth, fdepth[-1] + edepth[1:]])
    nx_cell = len(x_coords) - 1
    ny_cell = len(y_coords) - 1

    nx_pt = 2 * nx_cell + 1
    ny_pt = 2 * ny_cell + 1
    x_grid = np.zeros(nx_pt, dtype=float)
    y_grid = np.zeros(ny_pt, dtype=float)
    for i in range(nx_cell):
        x_grid[2 * i] = x_coords[i]
        x_grid[2 * i + 1] = 0.5 * (x_coords[i] + x_coords[i + 1])
    x_grid[-1] = x_coords[-1]
    for j in range(ny_cell):
        y_grid[2 * j] = y_coords[j]
        y_grid[2 * j + 1] = 0.5 * (y_coords[j] + y_coords[j + 1])
    y_grid[-1] = y_coords[-1]

    node_id = np.zeros((nx_pt, ny_pt), dtype=int)
    coords = []
    nid = 1
    for j in range(ny_pt):
        for i in range(nx_pt):
            node_id[i, j] = nid
            coords.append([x_grid[i], y_grid[j]])
            nid += 1
    g_coord = np.array(coords, dtype=float).T

    f_top_y = fdepth[-1]
    f_right_x = fwidth[-1]
    slope_dx = ewidth[-1] - ewidth[0]
    slope_dy = edepth[-1]
    active_lifts = min(lifts, enye)

    elements, etypes, el_lifts = [], [], []
    for j in range(ny_cell):
        y_mid = 0.5 * (y_coords[j] + y_coords[j + 1])
        for i in range(nx_cell):
            x_mid = 0.5 * (x_coords[i] + x_coords[i + 1])
            ci, cj = 2 * i, 2 * j
            nodes = [
                node_id[ci, cj],
                node_id[ci + 1, cj],
                node_id[ci + 2, cj],
                node_id[ci + 2, cj + 1],
                node_id[ci + 2, cj + 2],
                node_id[ci + 1, cj + 2],
                node_id[ci, cj + 2],
                node_id[ci, cj + 1],
            ]
            if y_mid <= f_top_y + 1e-9:
                if x_mid <= f_right_x + 1e-9:
                    elements.append(nodes)
                    etypes.append(1)
                    el_lifts.append(1)
            else:
                rel_y = y_mid - f_top_y
                lift_idx = int(math.ceil(rel_y / max(1e-9, edepth[-1] / max(1, enye))))
                lift_idx = max(1, min(enye, lift_idx))
                if lift_idx <= active_lifts:
                    frac_y = min(1.0, rel_y / max(1e-9, slope_dy))
                    max_x_at_y = ewidth[0] + slope_dx * (1.0 - 0.5 * frac_y)
                    if x_mid <= max(f_right_x, max_x_at_y) + 1e-9:
                        elements.append(nodes)
                        etypes.append(2)
                        el_lifts.append(lift_idx + 1)

    g_num = np.array(elements, dtype=int).T if elements else np.zeros((8, 0), dtype=int)
    return g_coord, g_num, np.array(etypes, dtype=int), np.array(el_lifts, dtype=int), f_top_y


def run_simulation(params: dict):
    g_coord, g_num, etypes, el_lifts, f_top_y = build_grid(params)
    nn_total = g_coord.shape[1]
    nels = g_num.shape[1]
    if nels == 0:
        raise ValueError("No elements generated from input geometry.")

    nf = np.ones((2, nn_total), dtype=int)
    for node, fx, fy in params["restraints"]:
        if 1 <= node <= nn_total:
            nf[0, node - 1] = fx
            nf[1, node - 1] = fy
    if params["fix_bottom"]:
        y_min = np.min(g_coord[1, :])
        bottom_nodes = np.where(np.isclose(g_coord[1, :], y_min))[0]
        nf[:, bottom_nodes] = 0

    neq = 0
    for j in range(nn_total):
        for i in range(2):
            if nf[i, j] != 0:
                neq += 1
                nf[i, j] = neq

    pts, wts = gauss_quad_2x2()
    tensor = np.zeros((4, 4, nels), dtype=float)
    evpt = np.zeros((4, 4, nels), dtype=float)
    totd = np.zeros(neq + 1, dtype=float)
    history = []

    lifts = params["lifts"]
    incs = max(1, params["incs"])
    limit = max(1, params["limit"])
    tol = max(1e-12, params["tol"])

    for ii in range(1, lifts + 1):
        active_mask = el_lifts <= ii
        new_mask = el_lifts == ii
        active_els = np.where(active_mask)[0]
        oldele = int(np.sum(active_mask))
        newele = int(np.sum(new_mask))

        gravlo = np.zeros(neq + 1, dtype=float)
        k_mat = lil_matrix((neq, neq), dtype=float)

        for iel in active_els:
            if etypes[iel] == 1:
                gamma, e, v = params["gama_f"], params["e_f"], params["v_f"]
            else:
                gamma, e, v = params["gama_e"], params["e_e"], params["v_e"]
            if el_lifts[iel] < ii:
                gamma = 0.0

            nodes = g_num[:, iel] - 1
            coord = g_coord[:, nodes].T
            g = np.array([nf[0, nodes[k // 2]] if k % 2 == 0 else nf[1, nodes[k // 2]] for k in range(16)], dtype=int)

            dee = deemat(e, v)
            km = np.zeros((16, 16), dtype=float)
            eld = np.zeros(16, dtype=float)

            for gp in range(4):
                xi, eta = pts[gp]
                fun = shape_fun_q8(xi, eta)
                gc = fun @ coord
                if ii == 1 and etypes[iel] == 1:
                    syy0 = -1.0 * max(0.0, f_top_y - gc[1]) * params["gama_f"]
                    sxx0 = params["k0"] * syy0
                    tensor[:, gp, iel] = [sxx0, syy0, 0.0, sxx0]

                der = shape_der_q8(xi, eta)
                jac = der @ coord
                det = abs(float(np.linalg.det(jac))) + 1e-6
                deriv = np.linalg.inv(jac) @ der
                bee = beemat_q8(deriv)

                km += (bee.T @ dee @ bee) * det * wts[gp]
                for k in range(1, 16, 2):
                    eld[k] += fun[k // 2] * det * wts[gp]

            for r in range(16):
                gr = g[r]
                if gr == 0:
                    continue
                gravlo[gr] -= eld[r] * gamma
                for c_idx in range(16):
                    gc_idx = g[c_idx]
                    if gc_idx != 0:
                        k_mat[gr - 1, gc_idx - 1] += km[r, c_idx]

        k_csr = k_mat.tocsr()
        gravlo_inc = gravlo / incs
        lift_iters_total = 0
        last_disp = np.zeros(neq + 1, dtype=float)
        converged_all = True

        for _ in range(incs):
            iters = 0
            oldis = np.zeros(neq + 1, dtype=float)
            bdylds = np.zeros(neq + 1, dtype=float)
            evpt[:, :, active_els] = 0.0

            while True:
                iters += 1
                loads = np.zeros(neq + 1, dtype=float)
                loads[1:] = spsolve(k_csr, (gravlo_inc + bdylds)[1:])

                diff = np.max(np.abs(loads[1:] - oldis[1:]))
                denom = max(1e-12, np.max(np.abs(loads[1:])))
                converged = (iters > 1) and (diff / denom <= tol)
                if not params["use_plastic"]:
                    converged = True
                if converged or iters >= limit:
                    bdylds[:] = 0.0

                oldis = loads.copy()
                bdylds[:] = 0.0

                if params["use_plastic"]:
                    for iel in active_els:
                        if etypes[iel] == 1:
                            phi, c, e, v, psi = (
                                params["phi_f"], params["c_f"], params["e_f"], params["v_f"], params["psi_f"]
                            )
                        else:
                            phi, c, e, v, psi = (
                                params["phi_e"], params["c_e"], params["e_e"], params["v_e"], params["psi_e"]
                            )
                        snph = math.sin(math.radians(phi))
                        dt = 4.0 * (1.0 + v) * (1.0 - 2.0 * v) / max(1e-9, e * (1.0 - 2.0 * v + snph * snph))
                        dee = deemat(e, v)

                        nodes = g_num[:, iel] - 1
                        coord = g_coord[:, nodes].T
                        g = np.array([nf[0, nodes[k // 2]] if k % 2 == 0 else nf[1, nodes[k // 2]] for k in range(16)], dtype=int)
                        eld = loads[g]
                        bload = np.zeros(16, dtype=float)

                        for gp in range(4):
                            xi, eta = pts[gp]
                            der = shape_der_q8(xi, eta)
                            jac = der @ coord
                            det = abs(float(np.linalg.det(jac))) + 1e-6
                            deriv = np.linalg.inv(jac) @ der
                            bee = beemat_q8(deriv)

                            eps = bee @ eld - evpt[:, gp, iel]
                            sigma = dee @ eps
                            stress = tensor[:, gp, iel] if ii == 1 else tensor[:, gp, iel] + sigma
                            sigm, dsbar, lode_theta = invar(stress)
                            f = mocouf(phi, c, sigm, dsbar, lode_theta)

                            if f >= 0.0 and not converged and iters < limit:
                                dq1, dq2, dq3 = mocouq(psi, dsbar, lode_theta)
                                m1, m2, m3 = formm(stress)
                                flow = f * (m1 * dq1 + m2 * dq2 + m3 * dq3)
                                evp = (flow @ stress) * dt
                                evpt[:, gp, iel] += evp
                                bload += ((dee @ evp) @ bee) * det * wts[gp]

                            if (converged or iters >= limit) and ii != 1:
                                tensor[:, gp, iel] = stress

                        for r in range(16):
                            gr = g[r]
                            if gr != 0:
                                bdylds[gr] += bload[r]

                if converged or iters >= limit:
                    if not converged and iters >= limit:
                        converged_all = False
                    break

            lift_iters_total += iters
            last_disp = loads.copy()
            if ii != 1:
                totd += loads

        history.append({
            "lift": ii,
            "elements": oldele,
            "added": newele,
            "neq": neq,
            "iters_total": lift_iters_total,
            "max_inc_disp": float(np.max(np.abs(last_disp[1:]))) if neq > 0 else 0.0,
            "converged": converged_all,
        })

    return {
        "g_coord": g_coord,
        "g_num": g_num,
        "etypes": etypes,
        "tensor": tensor,
        "totd": totd,
        "history": history,
    }


st.title("Program 6.9 — Embankment FEM (Pure Python / Streamlit)")
st.write("UI form inputs ဖြင့်သာ တိုက်ရိုက် run သော Mohr-Coulomb layered embankment solver (no .dat file, no Fortran).")

with st.form("p69_form"):
    st.subheader("1. Mesh & Solver Controls")
    c1, c2, c3, c4 = st.columns(4)
    fnxe = c1.number_input("fnxe", min_value=1, value=12, step=1)
    fnye = c2.number_input("fnye", min_value=1, value=4, step=1)
    enxe = c3.number_input("enxe", min_value=1, value=8, step=1)
    enye = c4.number_input("enye", min_value=1, value=4, step=1)

    c5, c6, c7, c8, c9 = st.columns(5)
    lifts = c5.number_input("lifts", min_value=1, max_value=10, value=3, step=1)
    incs = c6.number_input("incs", min_value=1, value=3, step=1)
    limit = c7.number_input("limit (max iters)", min_value=1, value=500, step=10)
    tol = c8.number_input("tol", min_value=1e-7, max_value=1e-1, value=1e-4, format="%.6f")
    k0 = c9.number_input("k0", value=1.0, format="%.4f")

    st.subheader("2. Foundation Material (Mohr-Coulomb)")
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    e_f = f1.number_input("E_f", value=1.0e5, format="%.1f")
    v_f = f2.number_input("v_f", min_value=0.0, max_value=0.499, value=0.49, format="%.3f")
    c_f = f3.number_input("c_f", min_value=0.0, value=14.0, format="%.2f")
    phi_f = f4.number_input("phi_f (deg)", min_value=0.0, value=0.0, format="%.2f")
    psi_f = f5.number_input("psi_f (deg)", min_value=0.0, value=0.0, format="%.2f")
    gama_f = f6.number_input("gamma_f", min_value=0.0, value=20.0, format="%.2f")

    st.subheader("3. Embankment Material (Mohr-Coulomb)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    e_e = m1.number_input("E_e", value=1.0e5, format="%.1f")
    v_e = m2.number_input("v_e", min_value=0.0, max_value=0.499, value=0.49, format="%.3f")
    c_e = m3.number_input("c_e", min_value=0.0, value=14.0, format="%.2f")
    phi_e = m4.number_input("phi_e (deg)", min_value=0.0, value=0.0, format="%.2f")
    psi_e = m5.number_input("psi_e (deg)", min_value=0.0, value=0.0, format="%.2f")
    gama_e = m6.number_input("gamma_e", min_value=0.0, value=20.0, format="%.2f")

    st.subheader("4. Geometry Coordinates")
    fwidth_txt = st.text_input(
        "fwidth (fnxe + 1 values)",
        value="0.0 10.0 15.0 18.0 20.0 22.0 24.0 26.0 28.0 30.0 32.0 35.0 38.0",
    )
    fdepth_txt = st.text_input("fdepth (fnye + 1 values)", value="0.0 5.0 7.5 9.0 10.0")
    ewidth_txt = st.text_input(
        "ewidth (enxe + 1 values)",
        value="20.0 22.0 24.0 26.0 28.0 30.0 32.0 35.0 38.0",
    )
    edepth_txt = st.text_input("edepth (enye + 1 values)", value="10.0 11.0 12.0 13.0 14.0")

    st.subheader("5. Boundary Conditions")
    fix_bottom = st.checkbox("Auto-fix bottom foundation edge (recommended)", value=True)
    restraints_txt = st.text_area(
        "Optional node restraints (triplets: node fx fy, 0=fixed, 1=free)",
        value=(
            "1 0 0 2 0 0 3 0 0 4 0 0 5 0 0 6 0 0 7 0 0 8 0 0 "
            "9 0 0 10 0 0 11 0 0 12 0 0 13 0 0 14 0 0 15 0 0 16 0 0 "
            "17 0 0 18 0 0 19 0 0 20 0 0 21 0 0 22 0 0 23 0 0 24 0 0 "
            "25 0 0 26 0 1 38 0 1 39 0 1 63 0 1 64 0 1 76 0 1 77 0 1 "
            "101 0 1 102 0 1 114 0 1 115 0 1 139 0 1 140 0 1 152 0 1 153 0 1 "
            "177 0 1 186 0 1 203 0 1 211 0 1 226 0 1 233 0 1 246 0 1 252 0 1 263 0 1"
        ),
        height=90,
    )
    use_plastic = st.checkbox("Enable viscoplastic iteration loop", value=True)
    submitted = st.form_submit_button("Run Simulation", type="primary")

if submitted:
    try:
        params = {
            "fnxe": int(fnxe),
            "fnye": int(fnye),
            "enxe": int(enxe),
            "enye": int(enye),
            "lifts": int(lifts),
            "incs": int(incs),
            "limit": int(limit),
            "tol": float(tol),
            "k0": float(k0),
            "e_f": float(e_f),
            "v_f": float(v_f),
            "c_f": float(c_f),
            "phi_f": float(phi_f),
            "psi_f": float(psi_f),
            "gama_f": float(gama_f),
            "e_e": float(e_e),
            "v_e": float(v_e),
            "c_e": float(c_e),
            "phi_e": float(phi_e),
            "psi_e": float(psi_e),
            "gama_e": float(gama_e),
            "fwidth": parse_float_list(fwidth_txt, int(fnxe) + 1, "fwidth"),
            "fdepth": parse_float_list(fdepth_txt, int(fnye) + 1, "fdepth"),
            "ewidth": parse_float_list(ewidth_txt, int(enxe) + 1, "ewidth"),
            "edepth": parse_float_list(edepth_txt, int(enye) + 1, "edepth"),
            "restraints": parse_restraints(restraints_txt),
            "fix_bottom": bool(fix_bottom),
            "use_plastic": bool(use_plastic),
        }

        with st.spinner("Running FEM lifts..."):
            res = run_simulation(params)

        st.subheader("Lift Convergence & Displacement Summary")
        st.dataframe(res["history"], use_container_width=True)

        summary_text = "\n".join([
            f"Total active elements: {res['g_num'].shape[1]}",
            f"Total generated nodes: {res['g_coord'].shape[1]}",
            f"Max cumulative displacement norm (|totd|): {np.max(np.abs(res['totd'])):.6e}",
            f"Min vertical stress syy (Gauss max): {np.min(res['tensor'][1, :, :]):.4f}",
        ])
        st.text(summary_text)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.5))
        g_coord = res["g_coord"]
        g_num = res["g_num"]
        etypes = res["etypes"]
        for iel in range(g_num.shape[1]):
            corner_ids = g_num[[0, 2, 4, 6], iel] - 1
            poly = g_coord[:, corner_ids].T
            poly = np.vstack([poly, poly[0]])
            color = "#4c78a8" if etypes[iel] == 1 else "#f58518"
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=0.7)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Generated Q8 Element Mesh (Blue: Foundation, Orange: Embankment)")
        ax.set_aspect("equal", adjustable="box")
        st.pyplot(fig)

        buf = io.StringIO()
        for row in res["history"]:
            buf.write(
                f"Lift {row['lift']}: elements={row['elements']}, added={row['added']}, "
                f"neq={row['neq']}, iters={row['iters_total']}, max_inc_disp={row['max_inc_disp']:.4e}, "
                f"converged={row['converged']}\n"
            )
        st.download_button("Download Results (.res)", data=buf.getvalue(), file_name="embankment.res", mime="text/plain")

    except Exception as exc:
        st.error(str(exc))
