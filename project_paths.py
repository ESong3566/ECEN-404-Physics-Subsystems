"""Repository locations and source identity; no model or numerical settings."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent


def circuit_library(root=ROOT):
    """Use the reorganized library, retaining regular legacy fixture layouts."""
    root = Path(root)
    current = root/'experimental_setup/netlists/3Diodes.lib'
    return current if current.is_file() else root/'netlists/3Diodes.lib'


def source_files(root=ROOT):
    """Actual implementations and editable setup inputs for a new study."""
    root = Path(root)
    paths = set(root.glob('*.py'))
    for package in ('PINN', 'radiation_pinn', 'experimental_setup', 'GUI', 'validation', 'barephysics'):
        paths.update((root/package).rglob('*.py'))
    for name in ('experimental_setup/experiments.csv', 'experimental_setup/provenance.json'):
        if (root/name).is_file():
            paths.add(root/name)
    return sorted(paths)


def source_matches(name, expected, root=ROOT):
    """Verify historical receipts against exact archived bytes, never for resume.

    New training/resume uses current sources only. This allows reading an old
    operation receipt after a file move without rewriting its original identity.
    """
    root = Path(root).resolve()
    name = Path(name)
    if name.is_absolute() or '..' in name.parts:
        return False
    candidates = [root/name, root/'results/_archive/reorganization_20261031/source_before'/name]
    for path in candidates:
        if path.is_file() and path.resolve().is_relative_to(root):
            if hashlib.sha256(path.read_bytes()).hexdigest() == expected:
                return True
    return False
