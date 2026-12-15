def run_simulation(toy_model_obj):
    print("In function run_simulation.")
    print("{")

    m2d = toy_model_obj.m2d
    if m2d is None:
        raise RuntimeError("Model has not been initialized. Call create_model() before run_simulation().")

    config = toy_model_obj.configuration
    setup_name = config.analysis.setup_name

    print(f"In function run_simulation: Analyzing setup '{setup_name}'...")
    m2d.analyze_setup(setup_name)

    print(f"In function run_simulation: Successfully completed simulation for '{config.name}'.")
    print("}\n")
    return toy_model_obj
