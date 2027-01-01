import io
import math
import numpy as np
import streamlit as st
from scipy.sparse import csr_matrix, eye, lil_matrix
from scipy.sparse.linalg import spsolve

st.set_page_config(page_title="Program 6.9 - Embankment FEM (With Slope)", layout="wide")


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


def orient_q8_ccw(nodes: list, g_coord: np.ndarray) -> list:
    pts, _ = gauss_quad_2x2()
    coord = g_coord[:, np.array(nodes, dtype=int) - 1].T
    dets = [float(np.linalg.det(shape_der_q8(xi, eta) @ coord)) for xi, eta in pts]
    if min(dets) >= -1e-9:
        return nodes
    # Try reversing edge traversal while keeping Q8 corner/midside roles:
    # (0,1,2,3,4,5,6,7) -> (0,7,6,5,4,3,2,1) or corner-rotations
    candidates = [
        [nodes[0], nodes[7], nodes[6], nodes[5], nodes[4], nodes[3], nodes[2], nodes[1]],
        [nodes[2], nodes[1], nodes[0], nodes[7], nodes[6], nodes[5], nodes[4], nodes[3]],
        [nodes[6], nodes[5], nodes[4], nodes[3], nodes[2], nodes[1], nodes[0], nodes[7]],
    ]
    best = nodes
    best_min = min(dets)
    for cand in candidates:
        c_coord = g_coord[:, np.array(cand, dtype=int) - 1].T
        c_dets = [float(np.linalg.det(shape_der_q8(xi, eta) @ c_coord)) for xi, eta in pts]
        if min(c_dets) > best_min:
            best_min = min(c_dets)
            best = cand
    return best


def build_grid_p69_sloped(params: dict):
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
    nid = 1
    for j in range(ny_pt):
        for i in range(nx_pt):
            node_id[i, j] = nid
            coords.append([x_grid[i], y_grid[j]])
            nid += 1
    g_coord = np.array(coords, dtype=float).T

    f_right_x = float(fwidth[-1])
    toe_x = float(ewidth[0])
    active_lifts = min(lifts, enye)

    def slope_x_at_y(y_val: float) -> float:
        if y_val <= f_top_y:
            return toe_x
        frac = min(1.0, max(0.0, (y_val - f_top_y) / e_total_h))
        return toe_x + slope_run * frac

    slope_nodes = {}
    for k in range(1, active_lifts + 1):
        y0 = float(e_y_levels[k - 1])
        y1 = float(e_y_levels[k])
        ym = 0.5 * (y0 + y1)
        x0 = slope_x_at_y(y0)
        xm = slope_x_at_y(ym)
        x1 = slope_x_at_y(y1)
        for x_val, y_val, key in [
            (x0, y0, (k, "bot")),
            (xm, ym, (k, "mid")),
            (x1, y1, (k, "top")),
        ]:
            matched = None
            for idx_n in range(g_coord.shape[1]):
                if abs(g_coord[0, idx_n] - x_val) < 1e-9 and abs(g_coord[1, idx_n] - y_val) < 1e-9:
                    matched = idx_n + 1
                    break
            if matched is None:
                nid += 1
                g_coord = np.column_stack([g_coord, [x_val, y_val]])
                slope_nodes[key] = nid
            else:
                slope_nodes[key] = matched

    def nearest_x_idx(x_val: float) -> int:
        return int(np.argmin(np.abs(x_coords - x_val)))

    elements, etypes, el_lifts, plot_polys = [], [], [], []

    # 1. Foundation elements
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
            nodes = orient_q8_ccw(nodes, g_coord)
            elements.append(nodes)
            etypes.append(1)
            el_lifts.append(1)
            c_ids = [nodes[0] - 1, nodes[2] - 1, nodes[4] - 1, nodes[6] - 1]
            plot_polys.append(g_coord[:, c_ids].T)

    # 2. Embankment lifts with 2:1 slope
    for k in range(1, active_lifts + 1):
        y0 = float(e_y_levels[k - 1])
        y1 = float(e_y_levels[k])
        x0 = slope_x_at_y(y0)
        x1 = slope_x_at_y(y1)
        cj = 2 * (f_ny_cell + (k - 1))

        i_start = min(nearest_x_idx(x1), nx_cell - 1)
        ci = 2 * i_start

        n_bot_l = slope_nodes[(k, "bot")]
        n_mid_l = slope_nodes[(k, "mid")]
        n_top_l = slope_nodes[(k, "top")]
        n_bot_r = node_id[ci + 2, cj]
        n_mid_r = node_id[ci + 2, cj + 1]
        n_top_r = node_id[ci + 2, cj + 2]
        n_bot_m = node_id[ci + 1, cj] if abs(x_coords[i_start] - x0) < 1e-9 else n_bot_l
        n_top_m = node_id[ci + 1, cj + 2]

        # Ensure bottom-left x <= bottom-right x and top-left x <= top-right x
        slope_q8 = [n_bot_l, n_bot_m, n_bot_r, n_mid_r, n_top_r, n_top_m, n_top_l, n_mid_l]
        slope_q8 = orient_q8_ccw(slope_q8, g_coord)
        elements.append(slope_q8)
        etypes.append(2)
        el_lifts.append(k + 1)
        plot_polys.append(np.array([
            g_coord[:, n_bot_l - 1],
            g_coord[:, n_bot_r - 1],
            g_coord[:, n_top_r - 1],
            g_coord[:, n_top_l - 1],
        ]))

        for i in range(i_start + 1, nx_cell):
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
            nodes_r = orient_q8_ccw(nodes_r, g_coord)
            elements.append(nodes_r)
            etypes.append(2)
            el_lifts.append(k + 1)
            c_ids = [nodes_r[0] - 1, nodes_r[2] - 1, nodes_r[4] - 1, nodes_r[6] - 1]
            plot_polys.append(g_coord[:, c_ids].T)

    g_num = np.array(elements, dtype=int).T if elements else np.zeros((8, 0), dtype=int)
    return g_coord, g_num, np.array(etypes, dtype=int), np.array(el_lifts, dtype=int), f_top_y, plot_polys


def run_simulation(params: dict):
    g_coord, g_num, etypes, el_lifts, f_top_y, plot_polys = build_grid_p69_sloped(params)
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
    history = []
    lift1_uy_range = (0.0, 0.0)
    last_loads = np.zeros(neq + 1, dtype=float)

    lifts = params["lifts"]
    incs = max(1, params["incs"])
    limit = max(1, params["limit"])
    tol = max(1e-12, params["tol"])
    dt_scale = float(params["dt_scale"])
    include_lift1_disp = bool(params.get("include_lift1_disp", False))
    use_plastic = bool(params["use_plastic"])

    el_data = []
    neg_det_els = 0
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
            neg_det_els += 1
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

        for _ in range(incs):
            iters = 0
            oldis = np.zeros(neq + 1, dtype=float)
            bdylds = np.zeros(neq + 1, dtype=float)
            evpt = np.zeros((4, 4, nels), dtype=float)
            inc_stress = tensor.copy()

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
                converged = (iters > 1) and (diff / denom <= tol)
                if not use_plastic:
                    converged = True

                oldis = loads.copy()
                bdylds[:] = 0.0
                inc_stress = tensor.copy()

                if use_plastic and not converged and iters < limit:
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
                        dt = min(dt, 0.002) * dt_scale
                        dee = deemat(e, v)

                        _, _, g, gps = el_data[iel]
                        eld = loads[g]
                        bload = np.zeros(16, dtype=float)

                        for gp, (_, _, det, _, bee) in enumerate(gps):
                            eps_el = bee @ eld - evpt[:, gp, iel]
                            sigma_inc = dee @ eps_el
                            stress = tensor[:, gp, iel] if ii == 1 else (tensor[:, gp, iel] + sigma_inc)
                            sigm, dsbar, lode_theta = invar(stress)
                            f = mocouf(phi, c, sigm, dsbar, lode_theta)

                            if f > 0.0:
                                dq1, dq2, dq3 = mocouq(psi, dsbar, lode_theta)
                                m1, m2, m3 = formm(stress)
                                flow = f * (m1 * dq1 + m2 * dq2 + m3 * dq3)
                                evp = np.clip((flow @ stress) * dt, -2e-4, 2e-4)
                                evpt[:, gp, iel] += evp
                                devp = dee @ evp
                                bload += (devp @ bee) * det * wts[gp]
                                stress = stress - devp

                            inc_stress[:, gp, iel] = stress

                        for r in range(16):
                            gr = g[r]
                            if gr != 0:
                                bdylds[gr] += bload[r]

                if converged or iters >= limit:
                    if not converged:
                        converged_all = False
                    if not use_plastic and ii != 1:
                        for iel in active_els:
                            e_val, v_val = (
                                (params["e_f"], params["v_f"]) if etypes[iel] == 1 else (params["e_e"], params["v_e"])
                            )
                            dee = deemat(e_val, v_val)
                            _, _, g, gps = el_data[iel]
                            eld = loads[g]
                            for gp, (_, _, _, _, bee) in enumerate(gps):
                                tensor[:, gp, iel] += dee @ (bee @ eld)
                    elif use_plastic and ii != 1:
                        tensor[:, :, active_els] = inc_stress[:, :, active_els]
                    break

            lift_iters_total += iters
            last_loads = loads.copy()
            if ii == 1:
                uy_vals = [loads[nf[1, j]] for j in range(nn_total) if active_node_mask[j] and nf[1, j] != 0]
                if uy_vals:
                    lift1_uy_range = (float(min(uy_vals)), float(max(uy_vals)))
            if ii != 1 or include_lift1_disp:
                totd += loads
                lift_disp_delta += float(np.max(np.abs(loads[1:]))) if neq > 0 else 0.0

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

    disp_xy = np.zeros((2, nn_total), dtype=float)
    for j in range(nn_total):
        gx, gy = nf[0, j], nf[1, j]
        if gx != 0:
            disp_xy[0, j] = totd[gx]
        if gy != 0:
            disp_xy[1, j] = totd[gy]

    active_uy = disp_xy[1, active_node_mask]
    return {
        "g_coord": g_coord,
        "g_num": g_num,
        "etypes": etypes,
        "el_lifts": el_lifts,
        "plot_polys": plot_polys,
        "tensor": tensor,
        "totd": totd,
        "disp_xy": disp_xy,
        "active_node_mask": active_node_mask,
        "history": history,
        "neg_det_els": neg_det_els,
        "lift1_uy_range": lift1_uy_range,
        "min_det_raw": min_det_raw,
        "max_totd": float(np.max(np.abs(totd))),
        "min_uy": float(np.min(active_uy)),
        "max_uy": float(np.max(active_uy)),
        "min_syy": float(np.min(tensor[1, :, :])),
        "max_syy": float(np.max(tensor[1, :, :])),
    }


st.title("Program 6.9 — Embankment FEM (Fixed)")
st.write("2:1 slope orientation, Lift 5 viscoplastic convergence limit, နှင့် incremental displacement check ပြင်ဆင်ပြီး။")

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
    incs = c7.number_input("incs", min_value=1, value=1, step=1)
    limit = c8.number_input("limit (max iters)", min_value=1, value=1500, step=50)
    tol = c9.number_input("tol", min_value=1e-7, max_value=1e-1, value=1e-3, format="%.6f")
    k0 = c10.number_input("k0", value=1.0, format="%.4f")
    dt_scale = c11.number_input("dt_scale", min_value=0.05, max_value=2.0, value=0.5, format="%.2f")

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

    st.subheader("5. Boundary Conditions & Checks")
    b1, b2, b3, b4, b5 = st.columns(5)
    fix_bottom = b1.checkbox("Fix bottom edge (ux=uy=0)", value=True)
    fix_sides = b2.checkbox("Fix left/right edges (ux=0)", value=True)
    use_plastic = b3.checkbox("Enable viscoplastic loop", value=True)
    include_lift1_disp = b4.checkbox("Include Lift 1 in totd", value=False)
    vec_scale = b5.number_input("Vector arrow scale", min_value=0.1, max_value=5.0, value=1.0, format="%.2f")
    submitted = st.form_submit_button("Run Simulation", type="primary")

if submitted:
    try:
        params = {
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

        with st.spinner("Running FEM simulation..."):
            res = run_simulation(params)

        st.subheader("Lift Convergence & Residual Summary")
        st.dataframe(res["history"], use_container_width=True)

        summary_text = "\n".join([
            f"Mode: {'Viscoplastic' if use_plastic else 'Elastic Stage Check'}",
            f"Total active elements: {res['g_num'].shape[1]} (negative det(J) elements: {res['neg_det_els']})",
            f"Total generated nodes: {res['g_coord'].shape[1]}",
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

        disp_xy = res["disp_xy"]
        mask = res["active_node_mask"]
        mag = np.hypot(disp_xy[0, mask], disp_xy[1, mask])
        max_mag = float(np.max(mag)) if mag.size > 0 else 0.0
        if max_mag > 0:
            norm_u = np.zeros_like(disp_xy[0])
            norm_v = np.zeros_like(disp_xy[1])
            norm_u[mask] = (disp_xy[0, mask] / max_mag) * 1.4 * float(vec_scale)
            norm_v[mask] = (disp_xy[1, mask] / max_mag) * 1.4 * float(vec_scale)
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
        ax.set_title("Generated Q8 Mesh with 2:1 Slope & Normalized Displacement Vectors")
        ax.set_aspect("equal", adjustable="box")
        st.pyplot(fig)

        buf = io.StringIO()
        for row in res["history"]:
            buf.write(
                f"Lift {row['lift']}: elements={row['elements']}, added={row['added']}, "
                f"neq={row['neq']}, pinned={row['pinned_zero_dof']}, iters={row['iters_total']}, "
                f"sym_err={row['sym_err']:.2e}, rel_res={row['rel_res']:.2e}, "
                f"lift_disp_delta={row['lift_disp_delta']:.4e}, converged={row['converged']}\n"
            )
        st.download_button("Download Results (.res)", data=buf.getvalue(), file_name="slope_fixed.res", mime="text/plain")

    except Exception as exc:
        st.error(str(exc))
