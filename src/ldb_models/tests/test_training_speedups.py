"""The training speed-ups must not change results: same training order, same q-errors."""

import csv
from pathlib import Path

import attrs
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from ldb_models.classes import DataLoaderOptions
from ldb_models.classes.model_config_helper import get_model_config
from ldb_models.classes.workload_runs import WorkloadRuns
from ldb_models.training.dataset.dataset_creation import create_zeroshot_dataloader
from ldb_models.training.dataset.query_batch_sampler import SeededEpochSampler
from ldb_models.training.training.checkpoint import save_csv
from ldb_models.training.training.metrics import QError
from ldb_models.training.training.validate import to_rows

N, BATCH, EPOCHS, SEED = 103, 8, 4, 9


def _order(loader):
    return torch.cat(list(loader)).tolist()


def _old_orders(eval_passes):
    """One generator shared by the train loader and the evaluation loaders."""
    gen = torch.Generator()
    gen.manual_seed(SEED)
    train = DataLoader(range(N), batch_size=BATCH, shuffle=True, generator=gen)
    evaluation = DataLoader(range(5), batch_size=BATCH, generator=gen)
    orders = []
    for _ in range(EPOCHS):
        orders.append(_order(train))
        for _ in range(eval_passes):
            list(evaluation)
    return orders


def _new_orders(**loader_args):
    train = DataLoader(
        range(N), batch_size=BATCH, sampler=SeededEpochSampler(range(N), SEED), **loader_args
    )
    return [_order(train) for _ in range(EPOCHS)]


@pytest.mark.parametrize(
    "loader_args",
    [{}, dict(num_workers=2), dict(num_workers=2, persistent_workers=True)],
)
def test_order_equals_standard_runs(loader_args):
    # validation + 8 test sets, whatever the worker settings are
    assert _new_orders(**loader_args) == _old_orders(eval_passes=9)


def test_old_order_depended_on_evaluation():
    old, fewer = _old_orders(eval_passes=9), _old_orders(eval_passes=1)
    assert old[0] == fewer[0] and old[1] != fewer[1]


def test_to_rows_matches_per_row_metric():
    rng = np.random.default_rng(0)
    label = [float(x) for x in rng.lognormal(size=500)] + [0.0, 1.0, float("nan"), 1.0]
    pred = [float(x) for x in rng.lognormal(size=500)] + [1.0, -3.0, 1.0, float("inf")]
    for row in to_rows(dict(label=label, prediction=pred)):
        expected = QError().evaluate_metric(row["label"], row["prediction"])
        assert str(row["qerror"]) == str(expected)
    assert to_rows(dict(label=[], prediction=[])) == []


def test_save_csv_keeps_old_file_when_interrupted(tmp_path):
    path = tmp_path / "x_test_pred.csv"
    save_csv([dict(a=1)], str(path))

    class Boom:
        def __str__(self):
            raise RuntimeError("killed while writing")

    with pytest.raises(RuntimeError):
        save_csv([dict(a=2), dict(a=Boom())], str(path))
    assert list(csv.DictReader(open(path))) == [{"a": "1"}]
    assert list(tmp_path.glob("*_test_pred.csv")) == [path]


P3 = Path("/mnt/labstore/SIGs/ML/learned_db/runs/parsed_plans3/imdb_scaled1")
STATS = Path(
    "/mnt/labstore/SIGs/ML/learned_db/feature_statistics/parsed_plans3_feature_statistics_v20260309.json"
)


def _bytes(batch):
    _, features, labels, _ = batch
    return [(k, features[k].numpy().tobytes()) for k in sorted(features)] + [
        np.asarray(labels).tobytes()
    ]


@pytest.mark.skipif(not P3.exists() or not STATS.exists(), reason="labstore not mounted")
@pytest.mark.parametrize(
    "flag", [None, "prohibit_aggregation_node_at_root", "enforce_aggregation_node_at_root"]
)
def test_persistent_workers_see_unchanged_plans(flag):
    """The collator changes plans in place in the aggregation modes; every epoch must still
    get the same batches."""
    config = get_model_config(
        "pm-zeroshot-reproducible_message_passing",
        dict(device="cpu", seed=SEED, version=0, num_workers=2, cap_training_samples=None),
    )
    if flag is not None:
        config = attrs.evolve(config, **{flag: True})
    _, _, train, val, tests, _ = create_zeroshot_dataloader(
        WorkloadRuns(
            train_workload_runs=[P3 / "physical_operator.json"],
            test_workload_runs=[P3 / "access_path_selection.json"],
        ),
        STATS,
        config,
        DataLoaderOptions(shuffle=True),
    )
    assert train.persistent_workers and val.persistent_workers and tests[0].num_workers == 1
    for loader in (val, tests[0]):
        first = [_bytes(b) for b in loader]
        assert first and [_bytes(b) for b in loader] == first
    n = [sum(len(b[2]) for b in train) for _ in range(3)]
    assert n == [len(train.dataset)] * 3
