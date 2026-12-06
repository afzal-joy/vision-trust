"""Core types, protocol, capabilities, and errors for vision-trust."""

from vision_trust.core.capabilities import require_support, supports
from vision_trust.core.errors import (
    ConfigError,
    ProtocolError,
    UnsupportedForTask,
    VisionTrustError,
)
from vision_trust.core.protocol import (
    DatasetSplitProtocol,
    EvaluationProtocol,
    dataset_fingerprint,
    file_fingerprint,
)
from vision_trust.core.schema_version import SCHEMA_VERSION
from vision_trust.core.types import (
    ClassificationInput,
    ClassificationPrediction,
    TaskType,
)

__all__ = [
    "SCHEMA_VERSION",
    "ClassificationInput",
    "ClassificationPrediction",
    "ConfigError",
    "DatasetSplitProtocol",
    "EvaluationProtocol",
    "ProtocolError",
    "TaskType",
    "UnsupportedForTask",
    "VisionTrustError",
    "dataset_fingerprint",
    "file_fingerprint",
    "require_support",
    "supports",
]
