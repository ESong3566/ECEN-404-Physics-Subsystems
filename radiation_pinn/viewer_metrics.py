"""Compatibility import; implementation lives in GUI/viewer_metrics.py."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("GUI.viewer_metrics")
