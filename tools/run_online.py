"""Run the recorded online RL protocol, with a fresh seal, in a new directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'experiments/learning_identifiability/online_rl'
ARMS = ('untouched', 'task_only', 'structured')
WEIGHT_DIGEST = '58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af'


def commands(replay):
    if not replay:
        yield ['trainer.py', 'seal']
    for arm in ARMS:
        yield ['trainer.py', arm]
        yield ['observer.py', arm]
    yield ['observer.py', 'freeze']
    for arm in ARMS:
        for ep in range(3):
            yield ['predict.py', arm, str(ep)]
            yield ['score.py', arm, str(ep)]
    yield ['analyse.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, help='Local pinned Ouro snapshot')
    p.add_argument('--work', type=Path, help='New output directory')
    p.add_argument('--replay', action='store_true', help='Reuse the revealed training law in an explicitly labelled replay')
    p.add_argument('--plan', action='store_true', help='Check source hashes and print the sequence without allocating a GPU')
    args = p.parse_args()
    seal = json.loads((ORIGINAL/'data/commit.json').read_text())
    sources = []
    for name, expected in seal['sources'].items():
        src = ORIGINAL/name
        if not src.is_file():
            src = ORIGINAL.parent/name
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Source digest mismatch: {name}')
        sources.append(src)
    if args.plan:
        for cmd in commands(args.replay):
            print(' '.join(cmd))
        return
    if args.work is None or args.model is None:
        p.error('supply --model and --work, or use --plan')
    model = args.model.resolve()
    with (model/'model.safetensors').open('rb') as weights:
        digest = hashlib.sha256()
        for chunk in iter(lambda: weights.read(8*1024*1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHT_DIGEST:
        p.error('model.safetensors differs from the published checkpoint')
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    run = work/'online_rl'
    run.mkdir()
    for src in sources:
        shutil.copy2(src, (run if src.parent == ORIGINAL else work)/src.name)
    shutil.copy2(ORIGINAL/'analyse.py', run/'analyse.py')
    # Each run has its own scratch. This one path change is included in the new seal.
    src = run/'trajectory.py'
    text = src.read_text()
    old = "Path('/dev/shm/ouro_online_rl_20261211')"
    if text.count(old) != 1:
        raise RuntimeError('Unexpected scratch path in trajectory.py')
    src.write_text(text.replace(old, "Path(__file__).resolve().parent / 'scratch'"))
    env = dict(os.environ, OURO_BASE=str(model), HF_HUB_OFFLINE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONPATH=os.pathsep.join([str(run),str(work),os.environ.get('PYTHONPATH','')]))
    if args.replay:
        # Reuse the scientific ground truth and recompute support, fits and every test trajectory.
        key = ORIGINAL / 'data/private/key.json'
        if hashlib.sha256(key.read_bytes()).hexdigest() != seal['key_sha256']:
            raise RuntimeError('Revealed training law differs from the published commitment')
        private = run/'data/private'
        private.mkdir(parents=True)
        shutil.copy2(key, private/'key.json')
        replay_seal = dict(key_sha256=seal['key_sha256'], sources={})
        for original in sources:
            path = (run if original.parent == ORIGINAL else work) / original.name
            replay_seal['sources'][original.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (run/'data/commit.json').write_text(json.dumps(replay_seal, indent=2))
        (run/'data/replay.json').write_text(json.dumps({'mode':'replay of revealed law',
            'original_commit_sha256':hashlib.sha256((ORIGINAL/'data/commit.json').read_bytes()).hexdigest()}, indent=2))
    for cmd in commands(args.replay):
        print('Running', *cmd, flush=True)
        subprocess.run([sys.executable, '-u', *cmd], env=env, cwd=run, check=True)


if __name__ == '__main__':
    main()
