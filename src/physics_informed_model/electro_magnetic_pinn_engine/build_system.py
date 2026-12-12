import torch
from architectures.xpinn_architecture import XPINNArchitecture
from training_engine.training_manager import TrainingManager
from physics_domain.physical_equations.maxwell_pde_loss import MaxwellPDELoss
from physics_domain.physical_equations.interface_loss import InterfaceLoss
from physics_domain.collocation_sampler import CollocationSampler
from training_visualizer.training_visualizer import TrainingVisualizer


def _build_system(pinn_instance):
    sim_domain = pinn_instance.simulation_domain_engine_instance
    if getattr(sim_domain.physics_config, "auto_scale", False):
        if sim_domain.background_domain is not None:
            old_bounds = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)
            sim_domain.apply_auto_scale()
            new_bounds = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)
            if old_bounds != new_bounds:
                bg_dom = sim_domain.background_domain
                sim_domain.build_background_domain(
                    domain_name=getattr(bg_dom, "domain_name", "background"),
                    training_config=bg_dom.training_config,
                    network_config=bg_dom.network_config
                )
        else:
            sim_domain.apply_auto_scale()

    sim_domain.validate_non_overlapping_domains()
    pinn_instance.computation_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Hệ thống vật lý được khởi tạo trên: {pinn_instance.computation_device}")
    
    pinn_instance.collocation_sampler_instance = CollocationSampler(
        electro_magnetic_pinn=pinn_instance,
        device=pinn_instance.computation_device
    )
    
    pinn_instance.pinn_architecture_instance = XPINNArchitecture(
        electro_magnetic_pinn=pinn_instance
    ).to(pinn_instance.computation_device)
    
    pinn_instance.maxwell_pde_loss_instance = MaxwellPDELoss(electro_magnetic_pinn=pinn_instance)
    pinn_instance.interface_loss_instance = InterfaceLoss(electro_magnetic_pinn=pinn_instance)
    
    pinn_instance.visualizer_instance = None
    if pinn_instance.visualization_config.active:
        pinn_instance.visualizer_instance = TrainingVisualizer(electro_magnetic_pinn=pinn_instance)
        
    pinn_instance.training_manager_instance = TrainingManager(electro_magnetic_pinn=pinn_instance)