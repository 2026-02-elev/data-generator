# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Ground-truth simulator state containers.

``TruthState`` is the latent physical state known only to the simulator. It is
written to ``truth.jsonl`` and must never be copied into observation records or
read by the virtual controller.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Layout of the integrated state vector y (used by electrical.Plant)
IV, IT, ITN = 0, 4, 8                 # cap voltages, cell temperatures, NTC node temperatures
IQIN = 12                             # integral of series current (C)
IQB, IQX, IQI = 13, 17, 21            # per-cell integrals of bleed / extra leak / internal leak current
IE_SUP, IE_RC, IE_RD, IE_RS, IE_BL, IE_LK, IE_INT, IE_HEAT = range(25, 33)
NSTATE = 33


@dataclass
class AppliedState:
    """Virtual hardware state actually applied by the model (after delays/failures)."""
    charge_mos: bool = False
    discharge_mos: bool = False
    pack_relay: bool = False
    esr_inserted: list = field(default_factory=lambda: [False] * 4)
    leak_conducting: list = field(default_factory=lambda: [False] * 4)
    heater_pwm: list = field(default_factory=lambda: [0] * 4)

    def esr_mask(self) -> int:
        return sum(1 << i for i in range(4) if self.esr_inserted[i])

    def leak_mask(self) -> int:
        return sum(1 << i for i in range(4) if self.leak_conducting[i])

    def heat_mask(self) -> int:
        return sum(1 << i for i in range(4) if self.heater_pwm[i] > 0)

    def as_dict(self) -> dict:
        return {"charge_mos": self.charge_mos, "discharge_mos": self.discharge_mos,
                "pack_relay_closed": self.pack_relay, "esr_inserted_mask": self.esr_mask(),
                "leak_conducting_mask": self.leak_mask(),
                "heater_duty": [round(p / 255.0, 6) for p in self.heater_pwm]}


@dataclass
class SensorFaultState:
    """Injected sensor faults (truth side; the sensor model applies them)."""
    ntc: list = field(default_factory=lambda: ["OK"] * 4)          # OK | OPEN | SHORT
    adc_stuck: dict = field(default_factory=dict)                  # channel index -> raw value
    adc_noise_mult: dict = field(default_factory=dict)             # channel index -> sigma multiplier
    aref_fault: bool = False
    sample_drop: bool = False
    tap_open: set = field(default_factory=set)                     # tap channels reading 0 V (harness off)

    def active_cells(self) -> int:
        """Logical mask of cells with any NTC / ADC / tap-harness fault on their channels."""
        m = 0
        for i in range(4):
            if self.ntc[i] != "OK" or i in self.adc_stuck or (i + 4) in self.adc_stuck or i in self.tap_open \
                    or i in self.adc_noise_mult or (i + 4) in self.adc_noise_mult:
                m |= 1 << i
        return m

    def any_active(self) -> bool:
        return bool(self.active_cells()) or self.aref_fault or self.sample_drop


@dataclass
class LinkFaults:
    """Faults of one UART direction (probabilities are per frame)."""
    crc_corrupt: float = 0.0
    drop: float = 0.0
    duplicate: float = 0.0
    down: bool = False                # disconnected

    def any_active(self) -> bool:
        return bool(self.crc_corrupt or self.drop or self.duplicate or self.down)


@dataclass
class I2cFaultState:
    offline: bool = False
    error_prob: float = 0.0
    delay_s: float = 0.0
    gain_error_extra: float = 0.0

    def any_active(self) -> bool:
        return bool(self.offline or self.error_prob or self.delay_s or self.gain_error_extra)
