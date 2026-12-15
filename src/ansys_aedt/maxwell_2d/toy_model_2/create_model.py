from ansys.aedt.core import Maxwell2d
from .reset_ansys_environment import reset_ansys_environment


def _outline_to_rect_params(outline):
    xs = [pt[0] for pt in outline]
    ys = [pt[1] for pt in outline]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    x_start_str = f"{x_min * 1000.0:.6f}mm"
    y_start_str = f"{y_min * 1000.0:.6f}mm"
    width_str = f"{(x_max - x_min) * 1000.0:.6f}mm"
    height_str = f"{(y_max - y_min) * 1000.0:.6f}mm"
    return x_start_str, y_start_str, width_str, height_str


def _polygon_area(outline):
    if outline is None or len(outline) < 3:
        return 0.0
    xs = [pt[0] for pt in outline]
    ys = [pt[1] for pt in outline]
    return 0.5 * abs(sum(xs[i] * ys[i + 1] - xs[i + 1] * ys[i] for i in range(-1, len(xs) - 1)))


def _resolve_coil_current(coil_cfg):
    if getattr(coil_cfg, "current", None) is not None:
        return float(coil_cfg.current)
    jz_val = getattr(coil_cfg, "current_density", None)
    if jz_val is not None:
        area = _polygon_area(coil_cfg.outline)
        if area <= 0.0:
            raise ValueError("Coil outline has zero area.")
        return float(jz_val) * area
    return 0.0


def _register_core_material(m2d, mat_cfg):
    mat_name = mat_cfg.core_material
    o_def = m2d.odefinition_manager

    if getattr(mat_cfg, "nonlinear_bh", True) and getattr(mat_cfg, "bh_curve_data", None) is not None:
        b_vals, h_vals = mat_cfg.bh_curve_data
        bh_coords = ["NAME:BHCoordinates"]
        for b_pt, h_pt in zip(b_vals, h_vals):
            bh_coords.append([
                "NAME:Coordinate",
                "DimUnits:=", ["", ""],
                "X:=", float(h_pt),
                "Y:=", float(b_pt)
            ])

        permeability_block = [
            "NAME:permeability",
            "property_type:=", "nonlinear",
            "BTypeForSingleCurve:=", "normal",
            "HUnit:=", "A_per_meter",
            "BUnit:=", "tesla",
            "IsTemperatureDependent:=", False,
            bh_coords,
            [
                "NAME:Temperatures"
            ]
        ]
    else:
        mu_r = float(getattr(mat_cfg, "linear_relative_permeability", 1000.0))
        permeability_block = None

    mat_props = [
        f"NAME:{mat_name}",
        "CoordinateSystemType:=", "Cartesian",
        "BulkOrSurfaceType:=", 1,
        ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
        "permittivity:=", "1",
    ]
    if permeability_block is not None:
        mat_props.append(permeability_block)
    else:
        mat_props.extend(["permeability:=", str(mu_r)])

    mat_props.extend([
        "conductivity:=", "0",
        "dielectric_loss_tangent:=", "0",
        "magnetic_loss_tangent:=", "0"
    ])
    o_def.AddMaterial(mat_props)


def create_model(toy_model_obj):
    print("In function create_model.")
    print("{")

    reset_ansys_environment()

    config = toy_model_obj.configuration
    version = str(config.version)

    m2d = Maxwell2d(
        design=config.name,
        solution_type=config.solution_type,
        version=version,
        new_desktop=True,
        non_graphical=False
    )
    print(f"In function create_model: Initialized Maxwell 2D design '{config.name}'.")

    _register_core_material(m2d, config.materials)

    core_x, core_y, core_w, core_h = _outline_to_rect_params(config.geometry.iron_core.outline)
    iron_core = m2d.modeler.create_rectangle(
        origin=[core_x, core_y, "0mm"],
        sizes=[core_w, core_h],
        name="iron_core",
        material=config.materials.core_material
    )

    hole_x, hole_y, hole_w, hole_h = _outline_to_rect_params(config.geometry.iron_core.hole_outline)
    iron_core_hole = m2d.modeler.create_rectangle(
        origin=[hole_x, hole_y, "0mm"],
        sizes=[hole_w, hole_h],
        name="iron_core_hole",
        material=config.materials.region_material
    )
    m2d.modeler.subtract(blank_list=[iron_core], tool_list=[iron_core_hole], keep_originals=False)

    cil_x, cil_y, cil_w, cil_h = _outline_to_rect_params(config.geometry.coil_inner_left.outline)
    coil_inner_left = m2d.modeler.create_rectangle(
        origin=[cil_x, cil_y, "0mm"],
        sizes=[cil_w, cil_h],
        name="coil_inner_left",
        material=config.materials.coil_material
    )

    col_x, col_y, col_w, col_h = _outline_to_rect_params(config.geometry.coil_outer_left.outline)
    coil_outer_left = m2d.modeler.create_rectangle(
        origin=[col_x, col_y, "0mm"],
        sizes=[col_w, col_h],
        name="coil_outer_left",
        material=config.materials.coil_material
    )

    reg_x, reg_y, reg_w, reg_h = _outline_to_rect_params(config.geometry.region.outline)
    region = m2d.modeler.create_rectangle(
        origin=[reg_x, reg_y, "0mm"],
        sizes=[reg_w, reg_h],
        name="region",
        material=config.materials.region_material
    )

    boundary_type = str(getattr(config.analysis, "boundary_type", "dirichlet")).lower()
    if boundary_type == "balloon":
        m2d.assign_balloon(region.edges, boundary="Balloon1")
    else:
        pot_val = float(getattr(config.analysis, "boundary_potential", 0.0))
        m2d.assign_vector_potential(
            assignment=region.edges,
            vector_value=pot_val,
            boundary="VectorPotential1"
        )

    m2d.modeler.subtract(
        blank_list=[region],
        tool_list=[iron_core, coil_inner_left, coil_outer_left],
        keep_originals=True
    )

    i_inner = _resolve_coil_current(config.geometry.coil_inner_left)
    i_outer = _resolve_coil_current(config.geometry.coil_outer_left)

    o_boundary = m2d.odesign.GetModule("BoundarySetup")
    o_boundary.AssignCurrent(
        [
            "NAME:Current_InnerLeft",
            "Objects:=", [coil_inner_left.name],
            "Current:=", f"{abs(i_inner)}A",
            "IsPositive:=", bool(i_inner >= 0.0)
        ]
    )
    o_boundary.AssignCurrent(
        [
            "NAME:Current_OuterLeft",
            "Objects:=", [coil_outer_left.name],
            "Current:=", f"{abs(i_outer)}A",
            "IsPositive:=", bool(i_outer >= 0.0)
        ]
    )

    m2d.mesh.assign_length_mesh(
        assignment=[iron_core.name],
        maximum_length=config.analysis.core_max_element_length,
        name="Mesh_Core"
    )
    m2d.mesh.assign_length_mesh(
        assignment=[coil_inner_left.name, coil_outer_left.name],
        maximum_length=config.analysis.coil_max_element_length,
        name="Mesh_Coils"
    )
    m2d.mesh.assign_length_mesh(
        assignment=[region.name],
        maximum_length=config.analysis.region_max_element_length,
        name="Mesh_Region"
    )

    setup = m2d.create_setup(name=config.analysis.setup_name)
    setup.props["MaximumPasses"] = config.analysis.max_passes
    setup.props["MinimumPasses"] = config.analysis.min_passes
    setup.props["PercentError"] = config.analysis.percent_error
    setup.props["NonLinearResidual"] = getattr(config.analysis, "nonlinear_residual", 0.0001)

    print(
        f"In function create_model: Successfully created hollow square core, "
        f"rectangular coils (I_in = {i_inner:+.2f} A, I_out = {i_outer:+.2f} A), "
        f"boundary ({boundary_type}), and Setup '{config.analysis.setup_name}'."
    )
    print("}\n")

    toy_model_obj.m2d = m2d
    return toy_model_obj
