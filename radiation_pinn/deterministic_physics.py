"""Compatibility alias; implementation lives in validation.physics.deterministic_physics."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module('validation.physics.deterministic_physics')
