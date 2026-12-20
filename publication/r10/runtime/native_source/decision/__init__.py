"""Standalone full-spiking decision circuits; importing does not start Brian2."""

from .config import WangConfig
from .model import WangNetwork, build_network

__all__ = ["WangConfig", "WangNetwork", "build_network"]
