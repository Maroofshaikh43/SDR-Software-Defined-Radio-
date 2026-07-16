"""
doa — modular Direction-of-Arrival engine for the USRP B210 drone tracker.

Quick start
-----------
    from doa import DOAEngine
    from doa.config import DOAEngineConfig, ArrayConfig

    cfg = DOAEngineConfig(array=ArrayConfig(frequency=2.4e9, spacing=0.065))
    engine = DOAEngine(cfg)
    result = engine.process(x1_iq, x2_iq)   # complex64/128 arrays
    print(result.to_dict())
"""
from .engine import DOAEngine
from .config import DOAEngineConfig, ArrayConfig
from .utils import DOAResult, SignalQuality
from .calibration import CalibrationManager
from .visualization import DOAVisualizer

__all__ = [
    "DOAEngine",
    "DOAEngineConfig",
    "ArrayConfig",
    "DOAResult",
    "SignalQuality",
    "CalibrationManager",
    "DOAVisualizer",
]
