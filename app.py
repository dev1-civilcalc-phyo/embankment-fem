import io
import math
import numpy as np
import streamlit as st
from scipy.sparse import csr_matrix, eye, lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 6.9 - Embankment FEM", layout="wide")


def deemat(e: float, v: float) -> np.ndarray:
    v_eff = min(float(v), 0.49)
    denom = max(1e-6, (1.0 + v_eff) * (1.0 - 2.0 * v_eff))
    c = e / denom
    dee = np.zeros((4, 4), dtype=float)
    dee[0, 0] = c * (1.0 - v_eff)
    dee[0, 1] = c * v_eff
    dee[1, 0] = c * v_eff
    dee[1, 1] = c * (1.0 - v_eff)
    dee[0, 3] = c * v_eff
    dee[3, 0] = c * v_eff
    dee[1, 3] = c * v_eff
    dee[3, 1] = c * v_eff
    dee[3, 3] = c * (1.0 - v_eff)
    dee[2, 2] = 0.5 * e / (1.0 + v_eff)
    return dee


def gauss_quad_2x2():
    g = 1.0 / math.sqrt(3.0)
    pts = np.array([[-g, -g], [g, -g], [g, g], [-g, g]], dtype=float)
    wts = np.ones(4, dtype=float)
    return pts, wts


Q8_XI = np.array([-1.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0], dtype=float)
Q8_ETA = np.array([-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=float)


def shape_fun_q8(xi: float, eta: float) -> np.ndarray:
    n = np.zeros(8, dtype=float)
    for i in (0, 2, 4, 6):
        xii, etai = Q8_XI[i], Q8_ETA[i]
        n[i] = 0.25 * (1.0 + xii * xi) * (1.0 + etai * eta) * (xii * xi + etai * eta - 1.0)
    n[1] = 0.5 * (1.0 - xi * xi) * (1.0 - eta)
    n[3] = 0.5 * (1.0 + xi) * (1.0 - eta * eta)
    n[5] = 0.5 * (1.0 - xi * xi) * (1.0 + eta)
    n[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta)
    return n


def shape_der_q8(xi: float, eta: float) -> np.ndarray:
    d = np.zeros((2, 8), dtype=float)
    d[0, 0] = 0.25 * (1.0 - eta) * (2.0 * xi + eta)
    d[1, 0] = 0.25 * (1.0 - xi) * (xi + 2.0 * eta)
    d[0, 1] = -xi * (1.0 - eta)
    d[1, 1] = -0.5 * (1.0 - xi * xi)
    d[0, 2] = 0.25 * (1.0 - eta) * (2.0 * xi - eta)
    d[1, 2] = 0.25 * (1.0 + xi) * (-xi + 2.0 * eta)
    d[0, 3] = 0.5 * (1.0 - eta * eta)
    d[1, 3] = -eta * (1.0 + xi)
    d[0, 4] = 0.25 * (1.0 + eta) * (2.0 * xi + eta)
    d[1, 4] = 0.25 * (1.0 + xi) * (xi + 2.0 * eta)
    d[0, 5] = -xi * (1.0 + eta)
    d[1, 5] = 0.5 * (1.0 - xi * xi)
    d[0, 6] = 0.25 * (1.0 + eta) * (2.0 * xi - eta)
    d[1, 6] = 0.25 * (1.0 - xi) * (-xi + 2.0 * eta)
    d[0, 7] = -0.5 * (1.0 - eta * eta)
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
    if dsbar <= 1e-9:
        return sigm, 0.0, 0.0
    s3 = sx * sy * sz - txy * txy * sz
    val = max(-0.999, min(0.999, -13.5 * s3 / (dsbar ** 3)))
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
    theta_c = max(-math.pi / 6.0 + 1e-3, min(math.pi / 6.0 - 1e-3, lode_theta))
    csth = max(0.2, math.cos(theta_c))
    snth = math.sin(theta_c)
    dq1 = snps / 3.0
    denom = max(1.0, dsbar)
    dq2 = (math.sqrt(3.0) * 0.5 * snth / csth + 0.5 * snps) / denom
    dq3 = (2.0 * snps * math.sin(3.0 * theta_c) / (3.0 * (csth ** 2))) / (denom * denom)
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


def solve_sparse_safe(k_csr: csr_matrix, rhs: np.ndarray) -> np.ndarray:
    try:
        sol = spsolve(k_csr, rhs)
        if np.all(np.isfinite(sol)):
            return sol
    except Exception:
        pass
    scale = max(1.0, float(np.max(np.abs(k_csr.diagonal()))) if k_csr.shape[0] > 0 else 1.0)
    k_reg = k_csr + (1e-8 * scale) * eye(k_csr.shape[0], format="csr")
    sol = spsolve(k_reg, rhs)
    return np.nan_to_num(sol, nan=0.0, posinf=0.0, neginf=0.0)


def polygon_signed_area(pts_xy: np.ndarray) -> float:
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def mid_node_id(g_coord: np.ndarray, n_a: int, n_b: int, next_nid: int):
    pa = g_coord[:, n_a - 1]
    pb = g_coord[:, n_b - 1]
    pm = 0.5 * (pa + pb)
    for idx_n in range(g_coord.shape[1]):
        if abs(g_coord[0, idx_n] - pm[0]) < 1e-9 and abs(g_coord[1, idx_n] - pm[1]) < 1e-9:
            return idx_n + 1, g_coord, next_nid
    next_nid += 1
    g_coord = np.column_stack([g_coord, pm])
    return next_nid, g_coord, next_nid


def make_q8_from_corners(corners_ccw: list, g_coord: np.ndarray, next_nid: int):
    c0, c1, c2, c3 = corners_ccw
    m01, g_coord, next_nid = mid_node_id(g_coord, c0, c1, next_nid)
    m12, g_coord, next_nid = mid_node_id(g_coord, c1, c2, next_nid)
    m23, g_coord, next_nid = mid_node_id(g_coord, c2, c3, next_nid)
    m30, g_coord, next_nid = mid_node_id(g_coord, c3, c0, next_nid)
    return [c0, m01, c1, m12, c2, m23, c3, m30], g_coord, next_nid


def get_or_create_node(g_coord: np.ndarray, x_val: float, y_val: float, next_nid: int):
    for idx_n in range(g_coord.shape[1]):
        if abs(g_coord[0, idx_n] - x_val) < 1e-9 and abs(g_coord[1, idx_n] - y_val) < 1e-9:
            return idx_n + 1, g_coord, next_nid
    next_nid += 1
    g_coord = np.column_stack([g_coord, [x_val, y_val]])
    return next_nid, g_coord, next_nid


def build_grid_p69_collapsed_q8(params: dict):
    fwidth = params["fwidth"]
    fdepth = params["fdepth"]
    ewidth = params["ewidth"]
    edepth = params["edepth"]
    enye = params["enye"]
    lifts = params["lifts"]
    slope_run = float(params.get("slope_run", 8.0))

    e_thick = np.diff(edepth)
    e_thick = np.where(e_thick <= 0, 1.0, e_thick)
    f_top_y = float(fdepth[-1])
    e_y_levels = f_top_y + np.concatenate([[0.0], np.cumsum(e_thick)])
    e_total_h = max(1e-6, float(e_y_levels[-1] - f_top_y))

    x_coords = np.array(sorted(set(list(fwidth) + [float(w) for w in ewidth if w > fwidth[-1]])), dtype=float)
    y_coords = np.concatenate([fdepth, e_y_levels[1:]])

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
    nid = 0
    for j in range(ny_pt):
        for i in range(nx_pt):
            nid += 1
            node_id[i, j] = nid
            coords.append([x_grid[i], y_grid[j]])
    g_coord = np.array(coords, dtype=float).T

    toe_x = float(ewidth[0])
    active_lifts = min(lifts, enye)

    def slope_x_at_y(y_val: float) -> float:
        if y_val <= f_top_y:
            return toe_x
        frac = min(1.0, max(0.0, (y_val - f_top_y) / e_total_h))
        return toe_x + slope_run * frac

    elements, etypes, el_lifts, plot_polys, slope_tris = [], [], [], [], []

    f_ny_cell = len(fdepth) - 1
    for j in range(f_ny_cell):
        for i in range(nx_cell):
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
            elements.append(nodes)
            etypes.append(1)
            el_lifts.append(1)
            c_ids = [nodes[0] - 1, nodes[2] - 1, nodes[4] - 1, nodes[6] - 1]
            plot_polys.append(g_coord[:, c_ids].T)

    for k in range(1, active_lifts + 1):
        y0 = float(e_y_levels[k - 1])
        y1 = float(e_y_levels[k])
        x0 = slope_x_at_y(y0)
        x1 = slope_x_at_y(y1)
        cj = 2 * (f_ny_cell + (k - 1))

        n_bl, g_coord, nid = get_or_create_node(g_coord, x0, y0, nid)
        n_br, g_coord, nid = get_or_create_node(g_coord, x1, y0, nid)
        n_tr, g_coord, nid = get_or_create_node(g_coord, x1, y1, nid)

        tri_corners = [n_bl, n_br, n_tr]
        tri_poly = g_coord[:, [c - 1 for c in tri_corners]].T
        if polygon_signed_area(tri_poly) < 0.0:
            tri_corners = [n_bl, n_tr, n_br]
            tri_poly = g_coord[:, [c - 1 for c in tri_corners]].T

        q8_corners = [tri_corners[0], tri_corners[1], tri_corners[2], tri_corners[2]]
        slope_q8, g_coord, nid = make_q8_from_corners(q8_corners, g_coord, nid)
        elements.append(slope_q8)
        etypes.append(2)
        el_lifts.append(k + 1)
        plot_polys.append(tri_poly)
        slope_tris.append((tri_poly, k + 1))

        for i in range(nx_cell):
            if x_coords[i] < x1 - 1e-9:
                continue
            if i + 1 >= len(x_coords):
                break
            ci_r = 2 * i
            nodes_r = [
                node_id[ci_r, cj],
                node_id[ci_r + 1, cj],
                node_id[ci_r + 2, cj],
                node_id[ci_r + 2, cj + 1],
                node_id[ci_r + 2, cj + 2],
                node_id[ci_r + 1, cj + 2],
                node_id[ci_r, cj + 2],
                node_id[ci_r, cj + 1],
            ]
            elements.append(nodes_r)
            etypes.append(2)
            el_lifts.append(k + 1)
            c_ids = [nodes_r[0] - 1, nodes_r[2] - 1, nodes_r[4] - 1, nodes_r[6] - 1]
            plot_polys.append(g_coord[:, c_ids].T)

    g_num = np.array(elements, dtype=int).T if elements else np.zeros((8, 0), dtype=int)
    return g_coord, g_num, np.array(etypes, dtype=int), np.array(el_lifts, dtype=int), f_top_y, plot_polys, slope_tris


def apply_srf(params: dict, srf: float) -> dict:
    p = dict(params)
    srf_eff = max(0.05, float(srf))
    p["srf"] = srf_eff
    p["c_f"] = float(params["c_f"]) / srf_eff
    p["c_e"] = float(params["c_e"]) / srf_eff
    p["phi_f"] = math.degrees(math.atan(math.tan(math.radians(float(params["phi_f"]))) / srf_eff))
    p["phi_e"] = math.degrees(math.atan(math.tan(math.radians(float(params["phi_e"]))) / srf_eff))
    return p


def build_gp_diagnostics(params: dict, tensor: np.ndarray, etypes: np.ndarray, el_lifts: np.ndarray):
    rows = []
    f_mc_all, f_eff_all, tau_eq_all, tau_2d_all = [], [], [], []
    for iel in range(tensor.shape[2]):
        if etypes[iel] == 1:
            phi, c = params["phi_f"], params["c_f"]
        else:
            phi, c = params["phi_e"], params["c_e"]
        c_floor = max(0.25, float(c))
        for gp in range(4):
            st_gp = tensor[:, gp, iel]
            sigm, dsbar, lode_theta = invar(st_gp)
            f_mc = mocouf(phi, c, sigm, dsbar, lode_theta)
            tau_eq = dsbar / math.sqrt(3.0)
            tau_2d = 0.5 * abs(float(st_gp[0]) - float(st_gp[1]))
            f_eff = max(f_mc, tau_eq - c_floor, tau_2d - c_floor)
            f_mc_all.append(f_mc)
            f_eff_all.append(f_eff)
            tau_eq_all.append(tau_eq)
            tau_2d_all.append(tau_2d)
            rows.append({
                "el": iel + 1,
                "lift": int(el_lifts[iel]),
                "gp": gp + 1,
                "sxx": round(float(st_gp[0]), 2),
                "syy": round(float(st_gp[1]), 2),
                "txy": round(float(st_gp[2]), 2),
                "tau_eq": round(float(tau_eq), 2),
                "tau_2d": round(float(tau_2d), 2),
                "f_mc": round(float(f_mc), 3),
                "f_eff": round(float(f_eff), 3),
            })
    rows.sort(key=lambda r: (r["f_eff"], r["tau_eq"], r["tau_2d"], -r["el"], -r["gp"]), reverse=True)
    summary = {
        "gp_count": len(rows),
        "gp_f_eff_pos": sum(1 for v in f_eff_all if v > 0.0),
        "min_f_mc": float(min(f_mc_all)) if f_mc_all else 0.0,
        "max_f_mc": float(max(f_mc_all)) if f_mc_all else 0.0,
        "min_f_eff": float(min(f_eff_all)) if f_eff_all else 0.0,
        "max_f_eff": float(max(f_eff_all)) if f_eff_all else 0.0,
        "max_tau_eq": float(max(tau_eq_all)) if tau_eq_all else 0.0,
        "max_tau_2d": float(max(tau_2d_all)) if tau_2d_all else 0.0,
    }
    return summary, rows[:15]


def run_small_sanity_sweep(base_c: float = 14.0, gamma: float = 20.0, k0: float = 0.5):
    nx, ny = 4, 2
    xs = np.linspace(0.0, 8.0, 2 * nx + 1)
    ys = np.linspace(0.0, 4.0, 2 * ny + 1)
    nid = np.arange(1, len(xs) * len(ys) + 1).reshape(len(ys), len(xs))
    coords = np.array([[x, y] for y in ys for x in xs], dtype=float).T

    els = []
    for j in range(ny):
        for i in range(nx):
            r, c = 2 * j, 2 * i
            els.append([
                nid[r, c], nid[r, c + 1], nid[r, c + 2], nid[r + 1, c + 2],
                nid[r + 2, c + 2], nid[r + 2, c + 1], nid[r + 2, c], nid[r + 1, c],
            ])
    g_num = np.array(els, dtype=int).T

    nn = coords.shape[1]
    nf = np.ones((2, nn), dtype=int)
    for j_idx in range(nn):
        x, y = coords[0, j_idx], coords[1, j_idx]
        if math.isclose(y, 0.0):
            nf[:, j_idx] = 0
        elif math.isclose(x, 0.0) or math.isclose(x, 8.0):
            nf[0, j_idx] = 0

    neq = 0
    for j_idx in range(nn):
        for i_idx in range(2):
            if nf[i_idx, j_idx] != 0:
                neq += 1
                nf[i_idx, j_idx] = neq

    dee = deemat(1.0e5, 0.30)
    pts, wts = gauss_quad_2x2()
    k_mat = lil_matrix((neq, neq), dtype=float)
    loads = np.zeros(neq + 1, dtype=float)

    el_cache = []
    for iel in range(g_num.shape[1]):
        nodes = g_num[:, iel] - 1
        coord = coords[:, nodes].T
        g = np.array([nf[0, nodes[k // 2]] if k % 2 == 0 else nf[1, nodes[k // 2]] for k in range(16)])
        km = np.zeros((16, 16))
        eld = np.zeros(16)
        gps = []
        for gp in range(4):
            xi, eta = pts[gp]
            fun = shape_fun_q8(xi, eta)
            gc = fun @ coord
            der = shape_der_q8(xi, eta)
            jac = der @ coord
            det = max(1e-7, abs(float(np.linalg.det(jac))))
            bee = beemat_q8(np.linalg.solve(jac, der))
            km += (bee.T @ dee @ bee) * det * wts[gp]
            for k in range(1, 16, 2):
                eld[k] += fun[k // 2] * det * wts[gp]
            gps.append((gc, det, bee))
        for r in range(16):
            if g[r] == 0:
                continue
            x_node = coords[0, nodes[r // 2]]
            factor = 2.5 if (r % 2 == 1 and x_node >= 4.0) else 1.0
            loads[g[r]] -= eld[r] * gamma * factor
            for c_i in range(16):
                if g[c_i] != 0:
                    k_mat[g[r] - 1, g[c_i] - 1] += km[r, c_i]
        el_cache.append((nodes, g, gps))

    disp = np.zeros(neq + 1)
    disp[1:] = solve_sparse_safe(k_mat.tocsr(), loads[1:])

    out_rows = []
    for srf in (0.6, 1.0, 1.4, 1.8, 2.2, 3.0, 5.0):
        c_eff = base_c / srf
        f_vals, tau_vals = [], []
        for _, g, gps in el_cache:
            eld = disp[g]
            for gp, (gc, _, bee) in enumerate(gps):
                syy0 = -1.0 * max(0.0, 4.0 - gc[1]) * gamma
                stress = np.array([k0 * syy0, syy0, 0.0, k0 * syy0]) + dee @ (bee @ eld)
                _, dsbar, _ = invar(stress)
                tau_eq = dsbar / math.sqrt(3.0)
                tau_vals.append(tau_eq)
                f_vals.append(tau_eq - c_eff)
        out_rows.append({
            "SRF": srf,
            "c_eff": round(c_eff, 2),
            "max_u": round(float(np.max(np.abs(disp[1:]))), 6),
            "max_tau_eq": round(float(max(tau_vals)), 2),
            "max_f": round(float(max(f_vals)), 3),
            "plastic_gp": sum(1 for f in f_vals if f > 0.0),
        })
    return out_rows


def run_simulation(params: dict):
    g_coord, g_num, etypes, el_lifts, f_top_y, plot_polys, slope_tris = build_grid_p69_collapsed_q8(params)
    nn_total = g_coord.shape[1]
    nels = g_num.shape[1]
    if nels == 0:
        raise ValueError("No elements generated from input geometry.")

    active_node_mask = np.zeros(nn_total, dtype=bool)
    active_node_mask[g_num.ravel() - 1] = True

    nf = np.ones((2, nn_total), dtype=int)
    if params["fix_bottom"]:
        y_min = np.min(g_coord[1, :])
        bottom_nodes = np.where(np.isclose(g_coord[1, :], y_min))[0]
        nf[:, bottom_nodes] = 0
    if params["fix_sides"]:
        x_min, x_max = np.min(g_coord[0, :]), np.max(g_coord[0, :])
        side_nodes = np.where(np.isclose(g_coord[0, :], x_min) | np.isclose(g_coord[0, :], x_max))[0]
        nf[0, side_nodes] = 0

    neq = 0
    for j in range(nn_total):
        for i in range(2):
            if nf[i, j] != 0:
                neq += 1
                nf[i, j] = neq

    pts, wts = gauss_quad_2x2()
    tensor = np.zeros((4, 4, nels), dtype=float)
    totd = np.zeros(neq + 1, dtype=float)
    last_lift_disp = np.zeros(neq + 1, dtype=float)
    history = []
    lift1_uy_range = (0.0, 0.0)
    last_loads = np.zeros(neq + 1, dtype=float)
    plastic_gp_total = 0
    max_f_seen = None
    runaway_aborted = False

    lifts = params["lifts"]
    incs = max(1, params["incs"])
    limit = max(1, params["limit"])
    tol = max(1e-12, params["tol"])
    dt_scale = float(params["dt_scale"])
    include_lift1_disp = bool(params.get("include_lift1_disp", False))
    use_plastic = bool(params["use_plastic"])

    el_data = []
    neg_det_indices = []
    for iel in range(nels):
        nodes = g_num[:, iel] - 1
        coord = g_coord[:, nodes].T
        g = np.array([nf[0, nodes[k // 2]] if k % 2 == 0 else nf[1, nodes[k // 2]] for k in range(16)], dtype=int)
        gps = []
        el_neg = False
        for gp in range(4):
            xi, eta = pts[gp]
            fun = shape_fun_q8(xi, eta)
            gc = fun @ coord
            der = shape_der_q8(xi, eta)
            jac = der @ coord
            det_raw = float(np.linalg.det(jac))
            if det_raw < -1e-9:
                el_neg = True
            det = max(1e-7, abs(det_raw))
            try:
                deriv = np.linalg.solve(jac, der)
            except np.linalg.LinAlgError:
                deriv, _, _, _ = np.linalg.lstsq(jac + 1e-9 * np.eye(2), der, rcond=None)
            bee = beemat_q8(deriv)
            gps.append((fun, gc, det, det_raw, bee))
        if el_neg:
            neg_det_indices.append(iel + 1)
        el_data.append((nodes, coord, g, gps))

    min_det_raw = min(gp[3] for _, _, _, gps in el_data for gp in gps)

    for ii in range(1, lifts + 1):
        active_mask = el_lifts <= ii
        new_mask = el_lifts == ii
        active_els = np.where(active_mask)[0]
        oldele = int(np.sum(active_mask))
        newele = int(np.sum(new_mask))
        if oldele == 0:
            continue

        gravlo = np.zeros(neq + 1, dtype=float)
        k_mat = lil_matrix((neq, neq), dtype=float)

        for iel in active_els:
            if etypes[iel] == 1:
                gamma, e, v = params["gama_f"], params["e_f"], params["v_f"]
            else:
                gamma, e, v = params["gama_e"], params["e_e"], params["v_e"]
            if el_lifts[iel] < ii:
                gamma = 0.0

            _, _, g, gps = el_data[iel]
            dee = deemat(e, v)
            km = np.zeros((16, 16), dtype=float)
            eld = np.zeros(16, dtype=float)

            for gp, (fun, gc, det, _, bee) in enumerate(gps):
                if ii == 1 and etypes[iel] == 1:
                    syy0 = -1.0 * max(0.0, f_top_y - gc[1]) * params["gama_f"]
                    sxx0 = params["k0"] * syy0
                    tensor[:, gp, iel] = [sxx0, syy0, 0.0, sxx0]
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
        diag_abs = np.abs(k_csr.diagonal())
        zero_diag_count = int(np.sum(diag_abs <= 1e-12))
        if zero_diag_count > 0:
            k_lil = k_csr.tolil()
            for idx in np.where(diag_abs <= 1e-12)[0]:
                k_lil[idx, :] = 0.0
                k_lil[:, idx] = 0.0
                k_lil[idx, idx] = 1.0
                gravlo[idx + 1] = 0.0
            k_csr = k_lil.tocsr()

        sym_err = float(np.max(np.abs((k_csr - k_csr.T).data))) if k_csr.nnz > 0 else 0.0
        gravlo_inc = gravlo / incs
        lift_iters_total = 0
        converged_all = True
        max_res_rel = 0.0
        lift_disp_delta = 0.0
        lift_acc = np.zeros(neq + 1, dtype=float)

        for _ in range(incs):
            iters = 0
            oldis = np.zeros(neq + 1, dtype=float)
            bdylds = np.zeros(neq + 1, dtype=float)
            evpt = np.zeros((4, 4, nels), dtype=float)
            stress_inc_base = tensor.copy()
            trial_stress = stress_inc_base.copy()
            prev_diff = None
            stagnant_iters = 0
            runaway_streak = 0

            while True:
                iters += 1
                rhs = (gravlo_inc + bdylds)[1:]
                loads = np.zeros(neq + 1, dtype=float)
                loads[1:] = solve_sparse_safe(k_csr, rhs)

                res = k_csr @ loads[1:] - rhs
                rhs_norm = max(1e-12, float(np.linalg.norm(rhs)))
                max_res_rel = max(max_res_rel, float(np.linalg.norm(res)) / rhs_norm)

                diff = float(np.max(np.abs(loads[1:] - oldis[1:])))
                denom = max(1e-9, float(np.max(np.abs(loads[1:]))))
                converged = (iters >= 3) and (diff / denom <= tol)
                if not use_plastic:
                    converged = True

                if prev_diff is not None and abs(diff - prev_diff) <= 1e-6 * max(1.0, prev_diff):
                    stagnant_iters += 1
                else:
                    stagnant_iters = 0
                prev_diff = diff

                oldis = loads.copy()
                bdylds[:] = 0.0
                inc_plastic_gp = 0
                iter_max_f = -1e9

                if use_plastic:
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
                        dt = 4.0 * (1.0 + v) * (1.0 - 2.0 * v) / max(1.0, e * (1.0 - 2.0 * v + snph * snph))
                        dt = min(dt, 0.001) * dt_scale
                        dee = deemat(e, v)

                        _, _, g, gps = el_data[iel]
                        eld = loads[g]
                        bload = np.zeros(16, dtype=float)

                        for gp, (_, _, det, _, bee) in enumerate(gps):
                            eps_el = bee @ eld - evpt[:, gp, iel]
                            stress = stress_inc_base[:, gp, iel] + (dee @ eps_el)
                            stress = np.nan_to_num(stress, nan=0.0, posinf=0.0, neginf=0.0)
                            sigm, dsbar, lode_theta = invar(stress)
                            f = mocouf(phi, c, sigm, dsbar, lode_theta)

                            tau_eq = dsbar / math.sqrt(3.0)
                            tau_2d = 0.5 * abs(float(stress[0]) - float(stress[1]))
                            c_floor = max(0.25, c)
                            f_eff = max(f, tau_eq - c_floor, tau_2d - c_floor)
                            iter_max_f = max(iter_max_f, f_eff)
                            max_f_seen = f_eff if max_f_seen is None else max(max_f_seen, f_eff)

                            if f_eff > 0.0 and not converged and iters < limit:
                                inc_plastic_gp += 1
                                dq1, dq2, dq3 = mocouq(psi, dsbar, lode_theta)
                                m1, m2, m3 = formm(stress)
                                # Deviatoric excess only (avoid multiplying full geostatic stress)
                                s_dev = stress - np.array([sigm, sigm, 0.0, sigm])
                                flow = min(f_eff, 10.0) * (m1 * dq1 + m2 * dq2 + m3 * dq3)
                                evp = np.clip((flow @ s_dev) * dt, -5e-4, 5e-4)
                                evpt[:, gp, iel] += evp
                                devp = dee @ evp
                                bload += (bee.T @ devp) * det * wts[gp]
                                stress = stress - devp

                            trial_stress[:, gp, iel] = stress

                        for r in range(16):
                            gr = g[r]
                            if gr != 0:
                                bdylds[gr] += bload[r]

                    plastic_gp_total += inc_plastic_gp
                    if inc_plastic_gp > 0 and iters < min(limit, 25) and stagnant_iters < 8:
                        converged = False

                active_trial = trial_stress[:, :, active_els]
                if not np.all(np.isfinite(active_trial)) or (use_plastic and iter_max_f >= 1e5):
                    runaway_streak += 1
                else:
                    runaway_streak = 0

                if not np.all(np.isfinite(active_trial)) or runaway_streak >= 3:
                    runaway_aborted = True
                    converged_all = False
                    break

                if converged or iters >= limit or stagnant_iters >= 12:
                    if not converged and use_plastic:
                        converged_all = False
                    if not use_plastic:
                        for iel in active_els:
                            e_val, v_val = (
                                (params["e_f"], params["v_f"]) if etypes[iel] == 1 else (params["e_e"], params["v_e"])
                            )
                            dee = deemat(e_val, v_val)
                            _, _, g, gps = el_data[iel]
                            eld = loads[g]
                            for gp, (_, _, _, _, bee) in enumerate(gps):
                                tensor[:, gp, iel] += dee @ (bee @ eld)
                    else:
                        tensor[:, :, active_els] = trial_stress[:, :, active_els]
                    break

            lift_iters_total += iters
            last_loads = loads.copy()
            lift_acc += loads
            if ii == 1:
                uy_vals = [loads[nf[1, j]] for j in range(nn_total) if active_node_mask[j] and nf[1, j] != 0]
                if uy_vals:
                    lift1_uy_range = (float(min(uy_vals)), float(max(uy_vals)))
            if ii != 1 or include_lift1_disp:
                totd += loads
                lift_disp_delta += float(np.max(np.abs(loads[1:]))) if neq > 0 else 0.0
            if runaway_aborted:
                break

        last_lift_disp = lift_acc.copy()
        history.append({
            "lift": ii,
            "elements": oldele,
            "added": newele,
            "neq": neq,
            "pinned_zero_dof": zero_diag_count,
            "iters_total": lift_iters_total,
            "sym_err": sym_err,
            "rel_res": max_res_rel,
            "lift_disp_delta": lift_disp_delta,
            "max_inc_disp": float(np.max(np.abs(last_loads[1:]))) if neq > 0 else 0.0,
            "converged": bool(converged_all),
        })
        if runaway_aborted:
            break

    def map_dof_vec(vec: np.ndarray) -> np.ndarray:
        out = np.zeros((2, nn_total), dtype=float)
        for j in range(nn_total):
            gx, gy = nf[0, j], nf[1, j]
            if gx != 0:
                out[0, j] = vec[gx]
            if gy != 0:
                out[1, j] = vec[gy]
        return out

    disp_xy = map_dof_vec(totd)
    inc_disp_xy = map_dof_vec(last_lift_disp)
    active_uy = disp_xy[1, active_node_mask]
    first_failed_lift = next((row["lift"] for row in history if not row["converged"]), None)

    return {
        "g_coord": g_coord,
        "g_num": g_num,
        "etypes": etypes,
        "el_lifts": el_lifts,
        "plot_polys": plot_polys,
        "slope_tris": slope_tris,
        "tensor": tensor,
        "totd": totd,
        "disp_xy": disp_xy,
        "inc_disp_xy": inc_disp_xy,
        "active_node_mask": active_node_mask,
        "history": history,
        "all_converged": all(row["converged"] for row in history),
        "first_failed_lift": first_failed_lift,
        "plastic_gp_total": plastic_gp_total,
        "max_f_seen": max_f_seen,
        "runaway_aborted": runaway_aborted,
        "neg_det_indices": neg_det_indices,
        "lift1_uy_range": lift1_uy_range,
        "min_det_raw": min_det_raw,
        "max_totd": float(np.max(np.abs(totd))),
        "min_uy": float(np.min(active_uy)),
        "max_uy": float(np.max(active_uy)),
        "min_syy": float(np.min(tensor[1, :, :])),
        "max_syy": float(np.max(tensor[1, :, :])),
    }


def run_fos_sweep(base_params: dict, srf_values: list):
    raw_rows = []
    sweep_params = dict(base_params)
    sweep_params["limit"] = min(int(base_params.get("limit", 500)), 60)

    progress = st.progress(0.0)
    total = max(1, len(srf_values))

    for idx, srf in enumerate(srf_values):
        p = apply_srf(sweep_params, srf)
        res = run_simulation(p)
        raw_rows.append((float(srf), p, res))
        progress.progress((idx + 1) / total)

    baseline_row = next((r for s, _, r in raw_rows if abs(s - 1.0) < 1e-9), raw_rows[0][2])
    baseline_disp = max(1e-12, float(baseline_row["max_totd"]))

    rows = []
    for srf, p, res in raw_rows:
        max_totd = float(res["max_totd"])
        ratio = max_totd / baseline_disp
        rows.append({
            "SRF": round(srf, 3),
            "c_f_eff": round(p["c_f"], 2),
            "phi_f_eff": round(p["phi_f"], 2),
            "plastic_gp": res["plastic_gp_total"],
            "all_converged": res["all_converged"],
            "aborted": res["runaway_aborted"],
            "first_failed_lift": res["first_failed_lift"] if res["first_failed_lift"] is not None else "-",
            "max_totd": round(max_totd, 6),
            "disp_ratio_vs_SRF1": round(ratio, 4),
            "min_uy": round(float(res["min_uy"]), 6),
        })
    return rows


st.title("Program 6.9 — Embankment FEM")
st.caption(f"Active script: {__file__}")

with st.form("p69_form"):
    st.subheader("1. Mesh & Solver Controls")
    c1, c2, c3, c4, c5 = st.columns(5)
    fnxe = c1.number_input("fnxe", min_value=1, value=12, step=1)
    fnye = c2.number_input("fnye", min_value=1, value=4, step=1)
    enxe = c3.number_input("enxe", min_value=1, value=8, step=1)
    enye = c4.number_input("enye", min_value=1, value=4, step=1)
    slope_run = c5.number_input("Slope horizontal run (m)", min_value=0.0, value=8.0, step=0.5)

    c6, c7, c8, c9, c10, c11 = st.columns(6)
    lifts = c6.number_input("lifts", min_value=1, max_value=10, value=5, step=1)
    incs = c7.number_input("incs", min_value=1, value=3, step=1)
    limit = c8.number_input("limit (max iters)", min_value=1, value=500, step=50)
    tol = c9.number_input("tol", min_value=1e-7, max_value=1e-1, value=5e-3, format="%.6f")
    k0 = c10.number_input("k0", value=1.0, format="%.4f")
    dt_scale = c11.number_input("dt_scale", min_value=0.05, max_value=2.0, value=1.0, format="%.2f")

    st.subheader("2. Foundation Material (Mohr-Coulomb)")
    f1, f2, f3, f4, f5, f6 = st.columns(6)
    e_f = f1.number_input("E_f", value=1.0e5, format="%.1f")
    v_f = f2.number_input("v_f", min_value=0.0, max_value=0.49, value=0.30, format="%.3f")
    c_f = f3.number_input("c_f", min_value=0.0, value=14.0, format="%.2f")
    phi_f = f4.number_input("phi_f (deg)", min_value=0.0, value=0.0, format="%.2f")
    psi_f = f5.number_input("psi_f (deg)", min_value=0.0, value=0.0, format="%.2f")
    gama_f = f6.number_input("gamma_f", min_value=0.0, value=20.0, format="%.2f")

    st.subheader("3. Embankment Material (Mohr-Coulomb)")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    e_e = m1.number_input("E_e", value=1.0e5, format="%.1f")
    v_e = m2.number_input("v_e", min_value=0.0, max_value=0.49, value=0.30, format="%.3f")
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

    st.subheader("5. Boundary Conditions, FoS Sweep & Plot")
    b1, b2, b3, b4, b5 = st.columns(5)
    fix_bottom = b1.checkbox("Fix bottom edge (ux=uy=0)", value=True)
    fix_sides = b2.checkbox("Fix left/right edges (ux=0)", value=True)
    use_plastic = b3.checkbox("Enable viscoplastic loop", value=True)
    include_lift1_disp = b4.checkbox("Include Lift 1 in totd", value=False)
    srf = b5.number_input("SRF (FoS divisor)", min_value=0.2, max_value=5.0, value=1.0, step=0.1, format="%.2f")

    p1, p2, p3, p4 = st.columns(4)
    vec_mode = p1.selectbox("Vector display", ["Last Lift Incremental (Failure)", "Cumulative (totd)"])
    vec_scale = p2.number_input("Vector arrow scale", min_value=0.1, max_value=5.0, value=1.0, format="%.2f")
    run_sweep = p3.checkbox("Run SRF sweep (0.6 to 2.2)", value=True)
    show_debug = p4.checkbox("Show Stress & Yield Debug", value=True)
    submitted = st.form_submit_button("Run Simulation", type="primary")

if submitted:
    try:
        base_params = {
            "fnxe": int(fnxe),
            "fnye": int(fnye),
            "enxe": int(enxe),
            "enye": int(enye),
            "slope_run": float(slope_run),
            "lifts": int(lifts),
            "incs": int(incs),
            "limit": int(limit),
            "tol": float(tol),
            "k0": float(k0),
            "dt_scale": float(dt_scale),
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
            "fix_bottom": bool(fix_bottom),
            "fix_sides": bool(fix_sides),
            "use_plastic": bool(use_plastic),
            "include_lift1_disp": bool(include_lift1_disp),
        }

        eff_params = apply_srf(base_params, float(srf))
        with st.spinner("Running FEM simulation..."):
            res = run_simulation(eff_params)

        st.subheader("Lift Convergence & Residual Summary")
        st.dataframe(res["history"], use_container_width=True)

        neg_info = ", ".join(map(str, res["neg_det_indices"])) if res["neg_det_indices"] else "none"
        if res["runaway_aborted"]:
            fail_msg = f"Aborted due to stress runaway at Lift {res['first_failed_lift']}"
        elif res["all_converged"]:
            fail_msg = "All lifts converged"
        else:
            fail_msg = f"Non-converged starting at Lift {res['first_failed_lift']}"

        max_f_str = "N/A (elastic)" if res["max_f_seen"] is None else f"{res['max_f_seen']:.4f}"
        summary_text = "\n".join([
            f"Mode: {'Viscoplastic' if use_plastic else 'Elastic Stage Check'} | SRF={float(srf):.2f} | Status: {fail_msg}",
            f"Effective c_f / phi_f: {eff_params['c_f']:.2f} kPa / {eff_params['phi_f']:.2f} deg | plastic_gp={res['plastic_gp_total']} | max_f={max_f_str}",
            f"Total active elements: {res['g_num'].shape[1]} (negative det(J) elements: {len(res['neg_det_indices'])} [{neg_info}])",
            f"Min raw Jacobian det(J): {res['min_det_raw']:.6e}",
            f"Lift 1 uy range (min / max): {res['lift1_uy_range'][0]:.6e} / {res['lift1_uy_range'][1]:.6e}",
            f"Max cumulative displacement norm (|totd|): {res['max_totd']:.6e}",
            f"Active uy range (min / max): {res['min_uy']:.6e} / {res['max_uy']:.6e}",
            f"syy range (min / max, Gauss): {res['min_syy']:.4f} / {res['max_syy']:.4f}",
        ])
        st.text(summary_text)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        g_coord = res["g_coord"]
        etypes = res["etypes"]
        el_lifts = res["el_lifts"]
        plot_polys = res["plot_polys"]
        palette = ["#4c78a8", "#f58518", "#e45756", "#54a24b", "#b279a2"]
        for iel, poly in enumerate(plot_polys):
            closed = np.vstack([poly, poly[0]])
            color = "#4c78a8" if etypes[iel] == 1 else palette[(int(el_lifts[iel]) - 1) % len(palette)]
            ax.plot(closed[:, 0], closed[:, 1], color=color, linewidth=0.9)

        for tri_poly, lift_id in res["slope_tris"]:
            closed_t = np.vstack([tri_poly, tri_poly[0]])
            c_t = palette[(int(lift_id) - 1) % len(palette)]
            ax.fill(tri_poly[:, 0], tri_poly[:, 1], color=c_t, alpha=0.14)
            ax.plot(closed_t[:, 0], closed_t[:, 1], color=c_t, linewidth=1.6)

        vec_xy = res["inc_disp_xy"] if vec_mode.startswith("Last Lift") else res["disp_xy"]
        mask = res["active_node_mask"]
        mag = np.hypot(vec_xy[0, mask], vec_xy[1, mask])
        max_mag = float(np.max(mag)) if mag.size > 0 else 0.0
        if max_mag > 0:
            norm_u = np.zeros_like(vec_xy[0])
            norm_v = np.zeros_like(vec_xy[1])
            norm_u[mask] = (vec_xy[0, mask] / max_mag) * 1.4 * float(vec_scale)
            norm_v[mask] = (vec_xy[1, mask] / max_mag) * 1.4 * float(vec_scale)
            ax.quiver(
                g_coord[0, mask],
                g_coord[1, mask],
                norm_u[mask],
                norm_v[mask],
                color="#222222",
                angles="xy",
                scale_units="xy",
                scale=1.0,
                width=0.0022,
            )

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"{vec_mode} Vectors (SRF={float(srf):.2f})")
        ax.set_aspect("equal", adjustable="box")
        st.pyplot(fig)

        if run_sweep and use_plastic:
            st.subheader("SRF / FoS Failure Sweep")
            srf_grid = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
            with st.spinner("Running SRF sweep..."):
                sweep_rows = run_fos_sweep(base_params, srf_grid)
            st.dataframe(sweep_rows, use_container_width=True)

            fig_s, ax_s = plt.subplots(figsize=(8.0, 3.6))
            xs = [r["SRF"] for r in sweep_rows]
            ys = [r["max_totd"] for r in sweep_rows]
            ax_s.plot(xs, ys, marker="o", color="#b279a2")
            ax_s.set_xlabel("SRF (c / c_eff, tan(phi) / tan(phi_eff))")
            ax_s.set_ylabel("Max |totd| (m)")
            ax_s.set_title("Displacement vs SRF (Failure Onset Check)")
            ax_s.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_s)

        if show_debug:
            st.divider()
            st.subheader("Debug: Gauss Point Stress, Yield & 4x2 Sanity Sweep")
            diag_summary, top_gps = build_gp_diagnostics(eff_params, res["tensor"], res["etypes"], res["el_lifts"])
            st.text(
                f"GP count={diag_summary['gp_count']} | f_eff>0={diag_summary['gp_f_eff_pos']} | "
                f"f_mc=[{diag_summary['min_f_mc']:.3f}, {diag_summary['max_f_mc']:.3f}] | "
                f"f_eff=[{diag_summary['min_f_eff']:.3f}, {diag_summary['max_f_eff']:.3f}] | "
                f"max_tau_eq={diag_summary['max_tau_eq']:.2f} | max_tau_2d={diag_summary['max_tau_2d']:.2f}"
            )
            st.dataframe(top_gps, use_container_width=True)

            st.caption("Standalone 4x2 Q8 sanity check (c_eff = c_f / SRF, gamma = gamma_f, k0 = 0.5)")
            small_rows = run_small_sanity_sweep(base_c=float(c_f), gamma=float(gama_f), k0=0.5)
            st.dataframe(small_rows, use_container_width=True)

        buf = io.StringIO()
        buf.write(summary_text + "\n")
        for row in res["history"]:
            buf.write(
                f"Lift {row['lift']}: elements={row['elements']}, added={row['added']}, "
                f"neq={row['neq']}, pinned={row['pinned_zero_dof']}, iters={row['iters_total']}, "
                f"sym_err={row['sym_err']:.2e}, rel_res={row['rel_res']:.2e}, "
                f"lift_disp_delta={row['lift_disp_delta']:.4e}, converged={row['converged']}\n"
            )
        st.download_button("Download Results (.res)", data=buf.getvalue(), file_name="p69_results.res", mime="text/plain")

    except Exception as exc:
        st.error(str(exc))
