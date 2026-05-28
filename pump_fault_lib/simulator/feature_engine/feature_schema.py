"""Column registry for the simulator output DataFrame."""

VIBRATION_COLUMNS = [
    "vib_de_rms",          # Drive-end RMS acceleration (g)
    "vib_nde_rms",         # Non-drive-end RMS (g)
    "vib_de_kurtosis",     # Drive-end kurtosis
    "vib_nde_kurtosis",    # Non-drive-end kurtosis
    "vib_de_crest_factor", # Peak/RMS drive-end
    "vib_de_skewness",     # Skewness
    "vib_de_peak",         # Peak acceleration (g)
    "vib_radial_x_rms",    # Radial X velocity RMS (mm/s)
    "vib_radial_y_rms",    # Radial Y velocity RMS (mm/s)
    "vib_axial_rms",       # Axial velocity RMS (mm/s)
]

ENVELOPE_COLUMNS = [
    "env_bpfi_amplitude",  # Envelope amplitude at BPFI
    "env_bpfo_amplitude",  # Envelope amplitude at BPFO
    "env_bsf_amplitude",   # Envelope amplitude at BSF
    "env_ftf_amplitude",   # Envelope amplitude at FTF
    "env_bpfi_snr",        # SNR at BPFI (dB)
    "env_bpfo_snr",        # SNR at BPFO (dB)
    "env_energy_ratio",    # Envelope energy / total signal energy
]

CURRENT_COLUMNS = [
    "current_rms_a",          # Phase A RMS (A)
    "current_rms_b",          # Phase B RMS (A)
    "current_rms_c",          # Phase C RMS (A)
    "current_thd",            # THD (%)
    "current_imbalance",      # (Imax-Imin)/Iavg (%)
    "current_sideband_left",  # MCSA lower sideband dB above baseline
    "current_sideband_right", # MCSA upper sideband dB above baseline
    "current_rotor_sideband_1", # Rotor bar fault sideband
    "voltage_thd",            # Supply voltage THD (%)
    "power_factor",           # cos(phi)
]

PROCESS_COLUMNS = [
    "flow_rate",              # m³/h
    "discharge_pressure",     # bar
    "suction_pressure",       # bar
    "differential_pressure",  # m (pump head)
    "shaft_speed",            # RPM
    "shaft_power",            # kW
    "hydraulic_efficiency",   # %
    "pump_efficiency_ratio",  # dimensionless
    "npsh_available",         # m
    "npsh_margin",            # m (NPSHa - NPSHr)
]

THERMAL_COLUMNS = [
    "motor_winding_temp",  # °C
    "bearing_de_temp",     # °C
    "bearing_nde_temp",    # °C
    "fluid_temperature",   # °C
    "motor_frame_temp",    # °C
]

FEATURE_COLUMNS = (
    VIBRATION_COLUMNS
    + ENVELOPE_COLUMNS
    + CURRENT_COLUMNS
    + PROCESS_COLUMNS
    + THERMAL_COLUMNS
)

LABEL_COLUMNS = [
    "fault_type",
    "fault_severity",
    "health_stage",
    "operating_regime",
    "time_since_fault_onset_hours",
]
