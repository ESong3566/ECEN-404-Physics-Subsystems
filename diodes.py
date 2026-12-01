"""Compatibility import; implementation lives in experimental_setup.diodes."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module("experimental_setup.diodes")
