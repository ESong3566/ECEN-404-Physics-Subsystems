"""Stage 1: fresh whole-shot folds, optionally trained in separate processes.

Only training responses and held-out input/time data are read here. PWL export
and held-out scoring remain separate later stages. Each fold has its own log.
"""
from contextlib import redirect_stderr, redirect_stdout
import multiprocessing
import os
import signal
import traceback

from radiation_pinn.pipeline import PROJECT_ROOT, safe_output, train_fold


def _worker_initialize():
    # The parent handles Ctrl+C and terminates/joins the complete pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _train_one(job):
    """A picklable spawn entry point; train_fold always builds a fresh model."""
    index, shots, shot_id, config, folder, root, resume = job
    folder = safe_output(folder, root)
    folder.mkdir(parents=True, exist_ok=True)
    log_path = safe_output(folder / 'training.log', root)
    # Append even for fresh attempts so a rejected rerun cannot erase old logs.
    with log_path.open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            print(f'Training {shot_id}: pid={os.getpid()}, resume={resume}', flush=True)
            try:
                fold = train_fold(shots, shot_id, config, folder,
                    root=root, resume=resume, export_source=False)
            except BaseException:
                traceback.print_exc()
                raise
            print(f'Completed {shot_id}', flush=True)
    return index, fold


def train_study(study_dir, shots, config, *, fold_ids=None, resume=False,
                root=PROJECT_ROOT, workers=1):
    """Train independent folds; return paths in requested order.

    workers=1 runs sequentially. Higher values use fresh spawn processes, one
    fold per process, with the same seed/config and no shared model state.
    Progress is printed here; detailed output is in each fold's training.log.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    study_dir = safe_output(study_dir, root)
    shots = list(shots)
    ids = [shot.shot_id for shot in shots] if fold_ids is None else list(fold_ids)
    if not ids or len(set(ids)) != len(ids) or set(ids) - {shot.shot_id for shot in shots}:
        raise ValueError('Requested training folds must be unique members of the study cohort')
    print(f'Training target: {config.target_mode}; circuit: {config.circuit_mode}', flush=True)
    if config.target_mode == 'voltage':
        mapping = ('Reported electrode mapping; ideal bias supply, no cable.'
                   if config.circuit_mode == 'report-node' else
                   'Measurement mapping is provisional; circuit parameters are fixed.')
        print(mapping, flush=True)
    jobs = [(index, shots, shot_id, config, study_dir/'folds'/shot_id, root, resume)
            for index, shot_id in enumerate(ids)]
    folds = [None] * len(ids)
    if workers == 1:
        for completed, job in enumerate(jobs, 1):
            print(f'Training fold {completed}/{len(ids)}: {job[2]} '
                  f'({len(shots)-1} training experiments)', flush=True)
            index, fold = _train_one(job)
            folds[index] = fold
            print(f'Completed fold {completed}/{len(ids)}: {ids[index]}', flush=True)
        return folds

    count = min(workers, len(ids))
    print(f'Training {len(ids)} folds with {count} workers; '
          'details: folds/<shot>/training.log', flush=True)
    pool = multiprocessing.get_context('spawn').Pool(
        processes=count, initializer=_worker_initialize, maxtasksperchild=1)
    try:
        for completed, (index, fold) in enumerate(
                pool.imap_unordered(_train_one, jobs, chunksize=1), 1):
            folds[index] = fold
            print(f'Completed fold {completed}/{len(ids)}: {ids[index]}', flush=True)
        pool.close()
        pool.join()
    except BaseException:
        # A failed/cancelled fold must not leave other training jobs running.
        pool.terminate()
        pool.join()
        raise
    return folds
