# Author: Yongho Ahn <nanhosoft@gmail.com>
"""Pack topology: logical cell id <-> connectors, ADC channels, PWM pins, HC595 bits.

The cell mapping is an ASSUMPTION (harness not verified, spec 1.4 / fw spec 7.2).
``PHYSICAL_HARNESS_VERIFIED`` is hard-wired to False and is copied into every
record; nothing in the generator can set it to True.

Logical masks (normalized records, UART CGT esrMask/leakMask) use bit0 = cell1.
The HC595 physical bits are REVERSED (cell1 -> ESR bit3 / LEAK bit7 ...).
"""
from __future__ import annotations

from dataclasses import dataclass

CELL_COUNT = 4
PHYSICAL_HARNESS_VERIFIED = False


@dataclass(frozen=True)
class CellMap:
    cell_id: int
    two_pin: str          # PCB2 series connector (pack GND upward)
    eight_pin: str        # PCB2 control/measurement connector
    tap_adc: str          # cumulative tap ADC channel
    ntc_adc: str          # NTC ADC channel
    heater_pin: str       # heater PWM pin
    esr_595_bit: int
    leak_595_bit: int


CELL_MAP: tuple[CellMap, ...] = (
    CellMap(1, "H5_1", "H_1", "A0", "A4", "D5", 3, 7),
    CellMap(2, "H6_1", "H8_1", "A1", "A5", "D11", 2, 6),
    CellMap(3, "H3_1", "H7_1", "A2", "A6", "D6", 1, 5),
    CellMap(4, "H2_1", "H1_1", "A3", "A7", "D3", 0, 4),
)

# Netlist-guaranteed orders (fw spec 7.1); their pairing is the unverified assumption.
SERIES_ORDER = ("H5_1", "H6_1", "H3_1", "H2_1")
TAP_PORT_ORDER = ("H_1", "H8_1", "H7_1", "H1_1")

# Electrical path facts (spec 1.3) used by the documentation / manifest
CHARGE_PATH = ("+5V_Cell", "Q3_1 (P-MOS, D9 LOW=ON)", "R17_1", "H4_1.2", "INA219 shunt", "H4_1.1",
               "RLY2", "FH1_1", "pack+")
DISCHARGE_PATH = ("pack+", "FH1_1", "RLY2", "H4_1.1", "INA219 shunt", "H4_1.2", "R21_1 10R",
                  "Q4_1 (N-MOS, D10 HIGH=ON)", "GND")


def cell(cell_id: int) -> CellMap:
    if not 1 <= cell_id <= CELL_COUNT:
        raise ValueError(f"cell_id must be 1..4, got {cell_id}")
    return CELL_MAP[cell_id - 1]


def logical_bit(cell_id: int) -> int:
    cell(cell_id)
    return 1 << (cell_id - 1)


def mask_to_cells(mask: int) -> list[int]:
    if not 0 <= mask <= 15:
        raise ValueError(f"logical mask must be 0..15, got {mask}")
    return [c for c in range(1, 5) if mask & (1 << (c - 1))]


def logical_to_hc595(esr_mask: int, leak_mask: int) -> int:
    """Convert logical ESR/LEAK masks (bit0=cell1) to the HC595 output byte."""
    byte = 0
    for c in mask_to_cells(esr_mask):
        byte |= 1 << cell(c).esr_595_bit
    for c in mask_to_cells(leak_mask):
        byte |= 1 << cell(c).leak_595_bit
    return byte


def hc595_to_logical(byte: int) -> tuple[int, int]:
    """Inverse of :func:`logical_to_hc595`; returns (esr_mask, leak_mask)."""
    if not 0 <= byte <= 255:
        raise ValueError("HC595 byte must be 0..255")
    esr = leak = 0
    for m in CELL_MAP:
        if byte & (1 << m.esr_595_bit):
            esr |= 1 << (m.cell_id - 1)
        if byte & (1 << m.leak_595_bit):
            leak |= 1 << (m.cell_id - 1)
    return esr, leak


def adc_channel_index(name: str) -> int:
    if len(name) != 2 or name[0] != "A" or not name[1].isdigit() or int(name[1]) > 7:
        raise ValueError(f"unknown ADC channel {name!r}")
    return int(name[1])


def mapping_table() -> list[dict]:
    return [m.__dict__.copy() for m in CELL_MAP]
