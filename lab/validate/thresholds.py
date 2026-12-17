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
    "harmonic_gap_cap_db": 60.0,    # a larger gap is reported as this (a harmonic one side lacks)
    "added_harmonic_db": 6.0,       # clone harmonic this far above the floor where the target's is below it
    "thd_db": 1.0,
    "imd_floor_dbc": -80.0,
    "imd_db": 2.0,
    "transfer_fs": 0.01,
    "dc_fs": 0.0005,
    "aliasing_db": {"linear": 0.0, "nonlinear": 3.0},
    "aliasing_floor_dbc": -100.0,
    # Authentic clones copy the target's aliasing: products within this of
    # the target's wherever either is above the floor.
    "aliasing_match_db": 3.0,
    "dynamics_tau_rel": 0.10,
    "dynamics_gain_db": 0.5,
    "stability_dc_fs": 1e-4,
    # Ringing left in the last second of silence after each stability test
    # (RMS with DC removed): catches oscillation and limit cycles that keep a
    # zero mean and so pass the DC check.
    "stability_tail_rms_fs": 1e-4,
    # Largest output peak allowed for inputs up to +6 dBFS (+24 dBFS, the
    # same bound the measurement uses to accept +6 dBFS headroom).
    "stability_max_peak_fs": 16.0,
    "reproducibility_db": 0.1,
    "max_frequency_hz": 20_000.0,
}

VERDICT = {
    "stochastic_null_db": -60.0,
    "max_memory_s": 2.0,            # fixed-filter models (linear, static, short memory)
    "max_dynamic_memory_s": 30.0,   # level-dependent targets: their models carry the state
    "stall_improvement": 0.10,
    "stall_rounds": 3,
}
