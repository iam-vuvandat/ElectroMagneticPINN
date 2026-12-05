import io
import pickle
from pathlib import Path
import torch


class _DeviceUnpickler(pickle.Unpickler):
    def __init__(self, file, map_location="cpu"):
        super().__init__(file)
        self.map_location = map_location

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location=self.map_location)
        return super().find_class(module, name)


def get_project_root():
    current_file = Path(__file__).resolve()
    return current_file.parents[3]


def resolve_checkpoint_filepath(filepath=None):
    root_dir = get_project_root()
    default_dir = root_dir / "checkpoints"

    if filepath is None:
        return default_dir / "pinn_model_checkpoint.pkl"

    path_obj = Path(filepath)

    if path_obj.is_absolute():
        return path_obj

    if path_obj.parent != Path("."):
        return (root_dir / path_obj).resolve()

    return default_dir / path_obj.name


def load_checkpoint(pinn_instance, filepath=None):
    path = resolve_checkpoint_filepath(filepath)

    if not path.exists():
        pkl_candidate = Path(f"{path}.pkl")
        if pkl_candidate.exists():
            path = pkl_candidate
        elif path.suffix == ".pkl" and path.with_suffix("").exists():
            path = path.with_suffix("")

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(path, "rb") as f:
        checkpoint_data = _DeviceUnpickler(f, map_location=target_device).load()

    if "sampler_config" in checkpoint_data:
        pinn_instance.sampler_config = checkpoint_data["sampler_config"]
    if "training_config" in checkpoint_data:
        pinn_instance.training_config = checkpoint_data["training_config"]
    if "visualization_config" in checkpoint_data:
        pinn_instance.visualization_config = checkpoint_data[
            "visualization_config"
        ]

    sim = pinn_instance.simulation_domain_engine_instance
    if sim:
        if "physics_config" in checkpoint_data:
            sim.physics_config = checkpoint_data["physics_config"]
        if "x_boundaries_tuple" in checkpoint_data:
            sim.x_boundaries_tuple = checkpoint_data["x_boundaries_tuple"]
        if "y_boundaries_tuple" in checkpoint_data:
            sim.y_boundaries_tuple = checkpoint_data["y_boundaries_tuple"]
        boundary_obj = getattr(sim, "boundary", None)
        if boundary_obj:
            if checkpoint_data.get("boundary_geometry_config") is not None:
                boundary_obj.geometry_config = checkpoint_data["boundary_geometry_config"]
                boundary_obj.build_boundary()
            if checkpoint_data.get("boundary_physics_config") is not None:
                boundary_obj.physics_config = checkpoint_data["boundary_physics_config"]
            if checkpoint_data.get("boundary_training_config") is not None:
                boundary_obj.training_config = checkpoint_data["boundary_training_config"]

    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()
    else:
        pinn_instance.computation_device = target_device
        pinn_instance.pinn_architecture_instance.to(target_device)

    if (
        checkpoint_data.get("model_state_dict")
        and pinn_instance.pinn_architecture_instance
    ):
        pinn_instance.pinn_architecture_instance.load_state_dict(
            checkpoint_data["model_state_dict"]
        )

    tm = pinn_instance.training_manager_instance
    if tm:
        desired_per_net = bool(getattr(pinn_instance.training_config, "enable_per_network_loss", True))
        if getattr(tm, "enable_per_network_loss", True) != desired_per_net:
            from training_engine.training_manager import TrainingManager
            pinn_instance.training_manager_instance = TrainingManager(electro_magnetic_pinn=pinn_instance)
            tm = pinn_instance.training_manager_instance

        opts_sd = checkpoint_data.get("optimizers_adam_state_dict")
        if opts_sd and getattr(tm, "optimizers_adam", None):
            for k, opt_sd in opts_sd.items():
                if k in tm.optimizers_adam and opt_sd is not None:
                    tm.optimizers_adam[k].load_state_dict(opt_sd)
        elif checkpoint_data.get("optimizer_adam_state_dict") and tm.optimizer_adam:
            try:
                tm.optimizer_adam.load_state_dict(
                    checkpoint_data["optimizer_adam_state_dict"]
                )
            except Exception:
                pass

        if (
            checkpoint_data.get("interface_balancer_state_dict")
            and getattr(tm, "interface_balancer", None)
        ):
            tm.interface_balancer.load_state_dict(
                checkpoint_data["interface_balancer_state_dict"]
            )
        if (
            checkpoint_data.get("optimizer_lbfgs_state_dict")
            and tm.optimizer_lbfgs
        ):
            tm.optimizer_lbfgs.load_state_dict(
                checkpoint_data["optimizer_lbfgs_state_dict"]
            )
        if (
            checkpoint_data.get("curriculum_state_dict")
            and getattr(tm, "curriculum_scheduler", None)
        ):
            tm.curriculum_scheduler.load_state_dict(
                checkpoint_data["curriculum_state_dict"]
            )

        bals_sd = checkpoint_data.get("relobralo_balancers_state_dict")
        if bals_sd and getattr(tm, "relobralo_balancers", None):
            for k, bal_sd in bals_sd.items():
                if k in tm.relobralo_balancers and bal_sd is not None:
                    tm.relobralo_balancers[k].load_state_dict(bal_sd)
        elif (
            checkpoint_data.get("relobralo_state_dict")
            and getattr(tm, "relobralo_balancers", None)
        ):
            for bal in tm.relobralo_balancers.values():
                bal.load_state_dict(checkpoint_data["relobralo_state_dict"])

        if (
            checkpoint_data.get("moo_solver_state_dict")
            and getattr(tm, "moo_solver", None)
        ):
            tm.moo_solver.load_state_dict(
                checkpoint_data["moo_solver_state_dict"]
            )

        if (
            checkpoint_data.get("fpi_tracker_state_dict")
            and getattr(tm, "fpi_tracker", None)
        ):
            tm.fpi_tracker.load_state_dict(
                checkpoint_data["fpi_tracker_state_dict"]
            )
        tm.completed_adam_epochs = checkpoint_data.get(
            "completed_adam_epochs", 0
        )
        tm.global_step = checkpoint_data.get("global_step", 0)
        tm.current_fpi_step = checkpoint_data.get("current_fpi_step", 0)

    vis = pinn_instance.visualizer_instance
    if vis:
        vis.loss_history = checkpoint_data.get("loss_history", [])
        vis.epoch_history = checkpoint_data.get("epoch_history", [])
        vis.pde_loss_history = checkpoint_data.get("pde_loss_history", [])
        vis.az_loss_history = checkpoint_data.get("az_loss_history", [])
        vis.bn_loss_history = checkpoint_data.get("bn_loss_history", [])
        vis.ht_loss_history = checkpoint_data.get("ht_loss_history", [])
        vis.bc_loss_history = checkpoint_data.get("bc_loss_history", [])
        vis.w_pde_history = checkpoint_data.get("w_pde_history", [])
        vis.w_az_history = checkpoint_data.get("w_az_history", [])
        vis.w_bn_history = checkpoint_data.get("w_bn_history", [])
        vis.w_ht_history = checkpoint_data.get("w_ht_history", [])
        vis.w_bc_history = checkpoint_data.get("w_bc_history", [])
        vis.per_net_loss_history = checkpoint_data.get("per_net_loss_history", {})
        vis.per_net_component_history = checkpoint_data.get("per_net_component_history", {})

    print(
        f"[*] Successfully loaded single-file pickle checkpoint from: {path}"
    )
    return pinn_instance