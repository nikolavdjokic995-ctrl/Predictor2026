"""Re-iterable, uncached access to confirmed RF folds (experimental R10B7B).

Consumers must release a fold before advancing. No manual mmap close: arrays
may still have live views, and joblib/NumPy own their mappings. Importance only
needs the held-out indices and fitted encoder, never the encoded matrices.
"""
from dataclasses import dataclass
from .training import Encoder


@dataclass(frozen=True,eq=False)
class ImportanceFold:
    test: object
    encoder: Encoder


class SequentialFolds:
    def __init__(self,tasks,loader,importance_folds):
        self.tasks=tuple(tasks)
        self.loader=loader
        self.importance_folds=tuple(importance_folds)
        if len(self.tasks)!=len(self.importance_folds):
            raise ValueError('Fold and importance axis mismatch')

    def __len__(self):
        return len(self.tasks)

    def __iter__(self):
        for task in self.tasks:
            yield self.loader(task)
