"""Repository-confined output paths."""
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = frozenset({'BruteForceResults','OLDdata','data','oldPINN','unused','venv','references','.git','.codex','.agents'})

def confined_path(path, repository_root=PROJECT_ROOT, *, must_exist=False) -> Path:
    """Resolve symlinks and reject escapes and protected read-only paths."""
    root = Path(repository_root).resolve()
    value = Path(path)
    candidate = value if value.is_absolute() else root / value
    for checked in (candidate.absolute(), candidate.resolve()):
        try:
            relative = checked.relative_to(root)
        except ValueError as exc:
            raise ValueError(f'Path must stay inside repository {root}: {path}') from exc
        if relative.parts and relative.parts[0] in PROTECTED:
            raise ValueError(f'Protected read-only path cannot be a circuit artifact: {path}')
    resolved = candidate.resolve()
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f'Required project-local file does not exist: {resolved}')
    return resolved

