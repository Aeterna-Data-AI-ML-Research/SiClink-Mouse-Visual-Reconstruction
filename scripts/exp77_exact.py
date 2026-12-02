"""Run batches of the official OCF metric in workers that only import its dependencies."""
import io
import subprocess
import sys
from multiprocessing import get_context

import numpy as np

from siclink.metrics import eval_ocf_uint8


def batch_score(predicted, targets):
    if len(targets) < 32:
        return eval_ocf_uint8(predicted, targets)
    # PyTorch and the active training model stay outside the scorer's process tree.
    payload = io.BytesIO()
    np.save(payload, predicted, allow_pickle=False)
    np.save(payload, targets, allow_pickle=False)
    reply = subprocess.run([sys.executable, '-m', 'scripts.exp77_exact'],
                           input=payload.getvalue(), stdout=subprocess.PIPE, check=True)
    return np.load(io.BytesIO(reply.stdout), allow_pickle=False)


def score_choices(choices, truth, pictures, memo, rendered=None):
    """Score distinct uncached gallery pairs plus every direct image in a single batch."""
    missing = {}
    pairs = [list(zip(choice.tolist(), truth.tolist())) for choice in choices]
    for arm in pairs:
        for predicted_id, target_id in arm:
            key = (predicted_id, target_id)
            if predicted_id != target_id and memo.get(*key) is None:
                missing[key] = None
    if missing:
        predicted_ids, target_ids = np.array(list(missing)).T
        predictions, references = pictures[predicted_ids], pictures[target_ids]
    else:
        predictions = references = np.empty((0,64,64), np.uint8)
    if rendered is not None:
        predictions = np.concatenate([predictions, rendered])
        references = np.concatenate([references, pictures[truth]])
    if len(predictions):
        values = batch_score(predictions, references)
        assert len(values) == len(predictions) and np.isfinite(values).all()
        for key, value in zip(missing, values):
            memo.set(*key, float(np.float32(value)))
        if missing:
            memo.save()
    gallery = [np.array([100. if p == t else memo.get(p,t) for p,t in arm],
                        dtype=np.float32) for arm in pairs]
    direct = values[len(missing):] if rendered is not None else None
    return gallery, direct


if __name__ == '__main__':
    payload = io.BytesIO(sys.stdin.buffer.read())
    predicted = np.load(payload, allow_pickle=False)
    targets = np.load(payload, allow_pickle=False)
    assert predicted.shape == targets.shape and predicted.dtype == targets.dtype == np.uint8
    chunks = np.array_split(np.arange(len(predicted)), min(96, len(predicted)))
    with get_context('spawn').Pool(7) as workers:
        result = np.concatenate(workers.starmap(eval_ocf_uint8,
                                [(predicted[i], targets[i]) for i in chunks], chunksize=1))
    output = io.BytesIO()
    np.save(output, result, allow_pickle=False)
    sys.stdout.buffer.write(output.getvalue())
