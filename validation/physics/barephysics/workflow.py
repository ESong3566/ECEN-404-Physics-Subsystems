"""Path and provenance helpers for the deterministic physics workflow."""
import hashlib
import json
from pathlib import Path
import re
from radiation_pinn.data import PROJECT_ROOT as ROOT

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')



def study_path(name, root=ROOT):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}', name):
        raise ValueError('Use a simple study name with letters, digits, underscores or hyphens')
    base = Path(root).resolve()/'results'
    directory = base/(name if name.startswith('bare_physics_') else 'bare_physics_'+name)
    if base.is_symlink() or directory.is_symlink() or not directory.resolve().is_relative_to(base):
        raise ValueError('Study outputs must remain inside the repository results folder')
    return directory



def known(shot):
    return {key: getattr(shot, key) for key in ('shot_id', 'diode', 'dose_rate_rad_s',
        'exposure_s', 'load_ohm', 'bias_v', 'polarity', 'trigger_s', 'trigger_verified')}



def verify_files(directory, hashes):
    for name, expected in hashes.items():
        path = directory/name
        if not path.resolve().is_relative_to(directory.resolve()) or digest(path) != expected:
            raise ValueError(f'Saved artifact changed: {name}')

