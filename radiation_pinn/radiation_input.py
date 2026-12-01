"""Compatibility import; implementation lives in PINN.radiation_input."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module("PINN.radiation_input")
