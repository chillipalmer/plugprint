"""Acceptance thresholds from the approved proposal. Changing a number here is a
change to the definition of done and must be recorded."""

CLONE = {
    "esr": {"linear": 1e-4, "nonlinear": 1e-2},
    "magnitude_db": 0.1,
    "phase_deg": 2.0,
    "harmonic_floor_dbc": -80.0,
    "harmonic_db": 1.0,
    "harmonic_deg": 10.0,
    "harmonic_max_order": 5,
    "thd_db": 1.0,
    "imd_floor_dbc": -80.0,
    "imd_db": 2.0,
    "transfer_fs": 0.01,
    "dc_fs": 0.0005,
    "aliasing_db": {"linear": 0.0, "nonlinear": 3.0},
    "aliasing_floor_dbc": -120.0,
    "dynamics_tau_rel": 0.10,
    "dynamics_gain_db": 0.5,
    "stability_dc_fs": 1e-4,
    "reproducibility_db": 0.1,
    "max_frequency_hz": 20_000.0,
}

VERDICT = {
    "stochastic_null_db": -60.0,
    "max_memory_s": 2.0,
    "stall_improvement": 0.10,
    "stall_rounds": 3,
}
