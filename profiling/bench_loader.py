"""CPU-only DataLoader benchmark on one training file: cost per batch seen by the main process
(worker start-up, transfer of the collated DGL batch), for the tensor sharing strategies; and a
check that the batches are bitwise identical.
usage: bench_loader.py <file_descriptor|file_system> <n_batches> <workload.json>"""
import hashlib
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp

strategy, nb, wl = sys.argv[1], int(sys.argv[2]), sys.argv[3]
mp.set_sharing_strategy(strategy)
sys.path.insert(0, "/mnt/labstore/vweidinger/profile_zs/code/src/ldb_models")
from pathlib import Path  # noqa: E402

from ldb_models.classes.workload_runs import WorkloadRuns  # noqa: E402
from ldb_models.training.dataset.dataset_creation import create_zeroshot_dataloader  # noqa: E402
from ldb_models.classes import DataLoaderOptions  # noqa: E402
from ldb_models.classes.model_config_helper import get_model_config  # noqa: E402

cfg = get_model_config(model_type="pm-zeroshot-include_pg_opt_workloads-reproducible_message_passing-epochs1",
                       m_args=dict(device="cpu", seed=9, version=5, num_workers=20, cap_training_samples=None))
torch.manual_seed(9)
import random  # noqa: E402
random.seed(9)
np.random.seed(9)
_, _, train_loader, val_loader, _, _ = create_zeroshot_dataloader(
    workload_runs=WorkloadRuns(train_workload_runs=[Path(wl)], test_workload_runs=[]),
    statistics_file=Path("/mnt/labstore/SIGs/ML/learned_db/feature_statistics/parsed_plans3_feature_statistics_v20260309.json"),
    model_config=cfg, data_loader_options=DataLoaderOptions(shuffle=False))


def n_tensors(obj, acc):
    import dgl
    if isinstance(obj, torch.Tensor):
        acc.append(obj)
    elif isinstance(obj, dgl.DGLGraph):
        for nt in obj.ntypes:
            acc.extend(obj.nodes[nt].data.values())
        for et in obj.canonical_etypes:
            acc.extend(obj.edges(etype=et))
    elif isinstance(obj, dict):
        for v in obj.values():
            n_tensors(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            n_tensors(v, acc)
    return acc


for persistent, nw in ((None, 0), (False, 20), (True, 20)):
    loader = torch.utils.data.DataLoader(train_loader.dataset, batch_size=train_loader.batch_size, shuffle=False,
                                         num_workers=nw, collate_fn=train_loader.collate_fn,
                                         persistent_workers=bool(persistent))
    for rep in range(2):  # two "epochs"
        t0 = time.perf_counter()
        it = iter(loader)
        t_iter = time.perf_counter() - t0
        waits, h = [], hashlib.sha256()
        for i in range(nb):
            t = time.perf_counter()
            b = next(it)
            waits.append(time.perf_counter() - t)
            graph, features, label, qs = b
            for k in sorted(features):
                h.update(k.encode()); h.update(features[k].numpy().tobytes())
            h.update(np.asarray(label).tobytes())
            for et in graph.canonical_etypes:
                for x in graph.edges(etype=et):
                    h.update(x.numpy().tobytes())
        del it
        nt = len(n_tensors(b, []))
        print(f"strategy={strategy} persistent={persistent} epoch={rep}: iter()={t_iter:.2f}s first={waits[0]:.2f}s "
              f"steady mean={sum(waits[5:]) / max(1, len(waits) - 5) * 1000:.1f} ms/batch (no GPU work, so this is the "
              f"worker throughput bound) tensors/batch~{nt} sha={h.hexdigest()[:12]}", flush=True)
