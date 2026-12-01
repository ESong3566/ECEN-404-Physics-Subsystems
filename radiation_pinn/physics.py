"""Compatibility import; implementation lives in PINN.physics."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module("PINN.physics")
