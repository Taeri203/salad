"""Public API for SALAD Kit."""

from .detector import ModelDetector, ModelSpec
from .gates import ConvergenceGate, ConvergenceGateConfig, GateDecision
from .injector import SALADInjector, SALADRuntimeConfig
from .quantization import detect_quantization_type, is_quantized
from .recursive import RecursiveConfig, RecursiveWrapper
from .hallucination import DetectionResult, HallucinationDetector, TokenRisk
from .self_play import SelfPlayConfig, SelfPlayTrainer, run_self_play

__all__ = [
    "ConvergenceGate",
    "ConvergenceGateConfig",
    "DetectionResult",
    "GateDecision",
    "HallucinationDetector",
    "ModelDetector",
    "ModelSpec",
    "RecursiveConfig",
    "RecursiveWrapper",
    "SALADInjector",
    "SALADRuntimeConfig",
    "SelfPlayConfig",
    "SelfPlayTrainer",
    "TokenRisk",
    "detect_quantization_type",
    "is_quantized",
    "run_self_play",
]
