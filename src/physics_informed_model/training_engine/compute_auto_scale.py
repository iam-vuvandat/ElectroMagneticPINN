import math
import numpy as np
import torch
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def _extract_domain_vertices(domain):
    coords_list = []
    outline = getattr(domain.geometry_config, "outline", None)
    if outline is not None and len(outline) >= 3:
        coords_list.append(np.asarray(outline, dtype=np.float64))

    holes = getattr(domain.geometry_config, "holes", None)
    if holes:
        for hole in holes:
            if hole is not None and len(hole) >= 3:
                coords_list.append(np.asarray(hole, dtype=np.float64))

    if not coords_list:
        return None
    return np.vstack(coords_list)


def _compute_outline_perimeter(domain):
    outline = getattr(domain.geometry_config, "outline", None)
    if outline is None or len(outline) < 3:
        return 0.0
    pts = np.asarray(outline, dtype=np.float64)
    next_pts = np.roll(pts, shift=-1, axis=0)
    edge_lens = np.linalg.norm(next_pts - pts, axis=1)
    return float(np.sum(edge_lens))


def _compute_domain_total_perimeter(domain):
    total_p = _compute_outline_perimeter(domain)
    holes = getattr(domain.geometry_config, "holes", None)
    if holes:
        for hole in holes:
            if hole is not None and len(hole) >= 3:
                pts = np.asarray(hole, dtype=np.float64)
                next_pts = np.roll(pts, shift=-1, axis=0)
                total_p += float(np.sum(np.linalg.norm(next_pts - pts, axis=1)))
    return total_p


def _extract_coercive_magnitude(domain):
    coercive_cfg = getattr(domain.physics_config, "coercive", [0.0, 0.0])
    if callable(coercive_cfg):
        outline = getattr(domain.geometry_config, "outline", None)
        if outline is not None and len(outline) >= 3:
            sample_pts = torch.tensor(outline, dtype=torch.float32)
            vals = coercive_cfg(sample_pts)
            mags = torch.sqrt(vals[:, 0] ** 2 + vals[:, 1] ** 2)
            return float(torch.max(mags).item())
        return float(getattr(domain, "coercive_magnitude", 0.0))

    if isinstance(coercive_cfg, torch.Tensor):
        c_flat = coercive_cfg.detach().cpu().numpy()
        if c_flat.ndim == 1 and c_flat.size >= 2:
            return float(math.hypot(float(c_flat[0]), float(c_flat[1])))
        if c_flat.ndim == 2 and c_flat.shape[1] >= 2:
            return float(np.max(np.hypot(c_flat[:, 0], c_flat[:, 1])))
        return float(getattr(domain, "coercive_magnitude", 0.0))

    if isinstance(coercive_cfg, (list, tuple)) and len(coercive_cfg) >= 2:
        return float(math.hypot(float(coercive_cfg[0]), float(coercive_cfg[1])))

    return float(getattr(domain, "coercive_magnitude", 0.0))


def _extract_signed_current(domain):
    current_cfg = getattr(domain.physics_config, "current", 0.0)
    if callable(current_cfg):
        outline = getattr(domain.geometry_config, "outline", None)
        if outline is not None and len(outline) >= 3:
            sample_pts = torch.tensor(outline, dtype=torch.float32)
            j_vals = current_cfg(sample_pts).view(-1)
            mean_j = float(torch.mean(j_vals).item())
            area = float(getattr(domain, "section_area", 0.0))
            return mean_j * area
        return 0.0
    return float(current_cfg)


def _extract_current_magnitude(domain):
    current_cfg = getattr(domain.physics_config, "current", 0.0)
    if callable(current_cfg):
        outline = getattr(domain.geometry_config, "outline", None)
        if outline is not None and len(outline) >= 3:
            sample_pts = torch.tensor(outline, dtype=torch.float32)
            j_vals = current_cfg(sample_pts).view(-1)
            max_j = float(torch.max(torch.abs(j_vals)).item())
            area = float(getattr(domain, "section_area", 0.0))
            return max_j * area
        return 0.0
    return abs(float(current_cfg))


def compute_auto_scale(simulation_domain_instance):
    p_cfg = simulation_domain_instance.physics_config
    box_factor = float(getattr(p_cfg, "auto_scale_box_factor", 1.5))
    field_factor = float(getattr(p_cfg, "auto_scale_field_factor", 1.5))
    corner_factor = float(getattr(p_cfg, "auto_scale_corner_factor", 1.25))
    per_domain = bool(getattr(p_cfg, "auto_scale_per_domain", False))

    material_domains = [
        d for d in simulation_domain_instance.domains_list
        if getattr(d, "domain_name", "") != "background"
    ]

    all_verts_list = []
    for dom in material_domains:
        verts = _extract_domain_vertices(dom)
        if verts is not None and verts.shape[0] > 0:
            all_verts_list.append(verts)

    if all_verts_list:
        all_verts = np.vstack(all_verts_list)
        x_min = float(np.min(all_verts[:, 0]))
        x_max = float(np.max(all_verts[:, 0]))
        y_min = float(np.min(all_verts[:, 1]))
        y_max = float(np.max(all_verts[:, 1]))

        x_mid = 0.5 * (x_min + x_max)
        y_mid = 0.5 * (y_min + y_max)
        w_max = max(x_max - x_min, y_max - y_min)

        if w_max > 1e-12:
            half_box = 0.5 * box_factor * w_max
            new_x_bounds = (x_mid - half_box, x_mid + half_box)
            new_y_bounds = (y_mid - half_box, y_mid + half_box)

            simulation_domain_instance.boundary.geometry_config.x_boundaries_tuple = new_x_bounds
            simulation_domain_instance.boundary.geometry_config.y_boundaries_tuple = new_y_bounds
            simulation_domain_instance.boundary.build_boundary()

            p_cfg.scale_L0 = float(half_box)

    max_hc = 0.0
    max_h_coil = 0.0
    pos_curr_sum = 0.0
    neg_curr_sum = 0.0
    max_single_curr = 0.0
    max_magnet_fc = 0.0

    for dom in material_domains:
        hc_mag = _extract_coercive_magnitude(dom)
        if hc_mag > max_hc:
            max_hc = hc_mag
        if hc_mag > 0.0:
            verts_d = _extract_domain_vertices(dom)
            if verts_d is not None and verts_d.shape[0] > 0:
                span_d = max(
                    float(np.max(verts_d[:, 0]) - np.min(verts_d[:, 0])),
                    float(np.max(verts_d[:, 1]) - np.min(verts_d[:, 1]))
                )
                max_magnet_fc = max(max_magnet_fc, hc_mag * span_d)

        signed_curr = _extract_signed_current(dom)
        if signed_curr > 0.0:
            pos_curr_sum += signed_curr
        elif signed_curr < 0.0:
            neg_curr_sum += abs(signed_curr)

        curr_mag = _extract_current_magnitude(dom)
        if curr_mag > max_single_curr:
            max_single_curr = curr_mag
        if curr_mag > 0.0:
            perimeter = _compute_outline_perimeter(dom)
            if perimeter > 1e-12:
                h_coil = corner_factor * (curr_mag / perimeter)
                if h_coil > max_h_coil:
                    max_h_coil = h_coil

    h0_magnet = field_factor * max_hc
    h0_current = field_factor * max_h_coil
    h0_est = max(h0_magnet, h0_current)

    if h0_est > 0.0:
        p_cfg.scale_H0 = float(h0_est)

    simulation_domain_instance.clear_scale_cache()

    system_mmf = max(pos_curr_sum, neg_curr_sum, max_single_curr)
    mmf_drive = max(system_mmf, max_magnet_fc)

    for dom in simulation_domain_instance.domains_list:
        if not per_domain:
            dom.physics_config.scale_L0 = None
            dom.physics_config.scale_H0 = None
            dom.physics_config.scale_nu0 = None
            dom.clear_scale_cache()
            continue

        d_name = getattr(dom, "domain_name", "")
        if d_name == "background":
            dom.physics_config.scale_L0 = float(simulation_domain_instance.L0)
            dom.physics_config.scale_H0 = float(simulation_domain_instance.H0)
            dom.physics_config.scale_nu0 = float(simulation_domain_instance.nu0)
            dom.clear_scale_cache()
            continue

        verts = _extract_domain_vertices(dom)
        if verts is not None and verts.shape[0] > 0:
            sx = 0.5 * max(float(np.max(verts[:, 0]) - np.min(verts[:, 0])), 1e-12)
            sy = 0.5 * max(float(np.max(verts[:, 1]) - np.min(verts[:, 1])), 1e-12)
            l_geom = math.sqrt(sx * sy)
        else:
            l_geom = float(simulation_domain_instance.L0)

        holes = getattr(dom.geometry_config, "holes", None)
        area = float(getattr(dom, "section_area", 0.0))
        tot_perim = _compute_domain_total_perimeter(dom)
        if holes and area > 1e-12 and tot_perim > 1e-12:
            wall_thickness = (2.0 * area) / tot_perim
            l_dom = min(l_geom, wall_thickness)
        else:
            l_dom = l_geom
        l_dom = max(l_dom, 1e-9)

        nu_init_phys = float(dom.evaluate_reluctivity(torch.zeros((1, 2)), is_nonlinear=False).item())
        nu_dom = max(nu_init_phys, 1e-6)
        mu_r_init = VACUUM_RELUCTIVITY / nu_dom

        curr_mag = _extract_current_magnitude(dom)
        hc_mag = _extract_coercive_magnitude(dom)

        if curr_mag > 0.0:
            j_mag = curr_mag / max(area, 1e-18)
            outer_p = max(_compute_outline_perimeter(dom), 1e-12)
            h_dom = max(j_mag * l_dom, corner_factor * (curr_mag / outer_p))
        elif hc_mag > 0.0:
            h_dom = field_factor * hc_mag
        elif mu_r_init > 1.5:
            outer_p = max(_compute_outline_perimeter(dom), l_dom)
            mean_p = max(0.5 * tot_perim, l_dom) if (holes and tot_perim > outer_p) else outer_p
            h_est = (mmf_drive / mean_p) if mmf_drive > 0.0 else float(simulation_domain_instance.H0)
            b_est = h_est / nu_dom
            bh_data = getattr(dom.physics_config, "bh_curve_data", None)
            if (
                getattr(dom.physics_config, "is_nonlinear", False)
                and isinstance(bh_data, (list, tuple))
                and len(bh_data) == 2
                and len(bh_data[0]) >= 2
            ):
                b_sat = float(bh_data[0][-1])
                if b_est > b_sat:
                    b_est = b_sat
                    h_est = b_est * nu_dom
            h_dom = max(h_est, 1e-6)
        else:
            h_dom = float(simulation_domain_instance.H0)

        dom.physics_config.scale_L0 = float(l_dom)
        dom.physics_config.scale_H0 = float(h_dom)
        dom.physics_config.scale_nu0 = float(nu_dom)
        dom.clear_scale_cache()

    xb = simulation_domain_instance.x_boundaries_tuple
    yb = simulation_domain_instance.y_boundaries_tuple
    print(
        f"Auto-scaling applied: "
        f"x_bounds = ({xb[0]:.6g}, {xb[1]:.6g}), y_bounds = ({yb[0]:.6g}, {yb[1]:.6g}), "
        f"L0 = {simulation_domain_instance.L0:.6g} m, "
        f"H0_magnet = {h0_magnet:.6g} A/m, H0_current = {h0_current:.6g} A/m, "
        f"H0 = {simulation_domain_instance.H0:.6g} A/m, "
        f"A0 = {simulation_domain_instance.A0:.6g} Wb/m."
    )
    if per_domain and simulation_domain_instance.domains_list:
        for dom in simulation_domain_instance.domains_list:
            d_label = getattr(dom, "domain_name", f"domain_{dom.domain_id}")
            print(
                f"  Subdomain scale '{d_label}': "
                f"L0 = {dom.L0:.6g} m, H0 = {dom.H0:.6g} A/m, "
                f"B0 = {dom.B0:.6g} T, A0 = {dom.A0:.6g} Wb/m, nu0 = {dom.nu0:.6g} m/H."
            )
    return simulation_domain_instance
