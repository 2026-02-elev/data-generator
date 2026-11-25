"""Episode labels. These helpers never read telemetry fields."""
from __future__ import annotations

SINGLE = ("NONE", "ESR", "LEAK", "HEAT")
FAULTS = ("ESR", "HEAT", "LEAK")
EIGHT = (
    "NONE", "ESR", "HEAT", "LEAK",
    "ESR+HEAT", "ESR+LEAK", "HEAT+LEAK", "ESR+HEAT+LEAK",
)
FORBIDDEN_FEATURE_KEYS = {
    "fault_requested", "esr_command_mask", "leak_command_mask", "heater_pwm_command",
    "charge_commanded", "discharge_commanded", "pack_relay_commanded", "armed_commanded",
    "controller_state", "esr_mask", "esr_cells", "episode_class", "episode_shape",
    "episode_fault_cells", "active_faults", "sample_class", "non_fault_actuation",
    "pack_current_a", "episode_id", "episode_index",
}


def bits_from_class(name: str) -> tuple[int, int, int]:
    parts = set() if name == "NONE" else set(name.split("+"))
    unknown = parts - set(FAULTS)
    if unknown or "+".join(sorted(parts)) not in {""} | set(EIGHT):
        # EIGHT names are already alphabetical, matching the dataset rule.
        if name not in EIGHT:
            raise ValueError(f"unknown episode class: {name}")
    return tuple(int(fault in parts) for fault in FAULTS)


def class_from_bits(bits) -> str:
    active = [fault for fault, bit in zip(FAULTS, bits) if int(bit)]
    return "NONE" if not active else "+".join(active)


def is_single(name: str) -> bool:
    return name in SINGLE
