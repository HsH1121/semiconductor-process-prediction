"""Local, single-dataset process prediction. No dependency on the web server."""

from .pipeline import predict, train, validate

__all__ = ["predict", "train", "validate"]
