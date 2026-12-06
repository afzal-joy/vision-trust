"""Plug-and-play computer vision trust and robustness layer."""

from vision_trust.api import SUITE_PRESETS, evaluate
from vision_trust.config import EvaluationConfig
from vision_trust.core.errors import (
    ConfigError,
    ProtocolError,
    UnsupportedForTask,
    VisionTrustError,
)
from vision_trust.core.protocol import EvaluationProtocol
from vision_trust.reporting.gates import GateOutcome, GateResult
from vision_trust.reporting.report import TrustReport
from vision_trust.runner.evaluator import TrustEvaluator

__version__ = "1.0.0"

__all__ = [
    "ConfigError",
    "EvaluationConfig",
    "EvaluationProtocol",
    "GateOutcome",
    "GateResult",
    "ProtocolError",
    "SUITE_PRESETS",
    "TrustEvaluator",
    "TrustReport",
    "UnsupportedForTask",
    "VisionTrustError",
    "__version__",
    "evaluate",
]
