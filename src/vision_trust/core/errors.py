"""Exceptions for vision-trust."""

from __future__ import annotations

from vision_trust.core.types import TaskType


class VisionTrustError(Exception):
    """Base class for all vision-trust errors."""


class ConfigError(VisionTrustError):
    """Raised when a configuration is invalid or incomplete."""


class UnsupportedForTask(VisionTrustError):
    """Raised when a capability is requested for a task it cannot support."""

    def __init__(self, capability: str, task: TaskType, detail: str = "") -> None:
        message = f"'{capability}' is not supported for task '{task}'"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)
        self.capability = capability
        self.task = task


class ProtocolError(VisionTrustError):
    """Raised when a run has no valid evaluation protocol."""
