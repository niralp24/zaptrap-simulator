"""ZapTrap: simulates an electret-coated IDE sensor's response to captured microplastic."""

__version__ = "0.6.0"

from .config import Config, load_config

try:
    from .simulator import Simulator, SimulationResult
    from . import csv_export
    __all__ = ["Config", "load_config", "Simulator", "SimulationResult",
               "csv_export", "__version__"]
except ImportError:
    __all__ = ["Config", "load_config", "__version__"]
