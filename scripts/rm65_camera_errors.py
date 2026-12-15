"""Shared exceptions for the recorder and isolated camera workers."""


class CameraStreamError(RuntimeError):
    """A camera stopped delivering fresh frames; the episode is invalid."""


class CaptureBudgetExceeded(RuntimeError):
    """Memory exhaustion is not a recoverable transport error."""
