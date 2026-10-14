# Author: Yongho Ahn <nanhosoft@gmail.com>
"""CellGuard 4-cell supercapacitor synthetic data generator (cg_sim).

Everything produced by this package is SYNTHETIC. It is a physics-based model
of an unverified PCB design, not a measurement, and it does not authorise any
unattended hardware operation.
"""

__version__ = "0.1.0"
GENERATOR_VERSION = __version__
PROTOCOL_VERSION = "1.0"          # Nano <-> Pi UART protocol CG-UART-1.0
FIRMWARE_EMULATED = "0.1.0"       # firmware version whose behaviour is emulated

__all__ = ["__version__", "GENERATOR_VERSION", "PROTOCOL_VERSION", "FIRMWARE_EMULATED"]
