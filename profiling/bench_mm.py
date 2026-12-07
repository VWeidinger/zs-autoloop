"""Host-side cost per small CUDA matmul (what the Zero-Shot MLPs issue thousands of times per step).
usage: bench_mm.py <det|nondet>"""
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

det = sys.argv[1] == "det"
torch.backends.cudnn.deterministic = det
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(det)
dev = "cuda:0"
res = {}
for rows in (50, 500, 5000):
    lin = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.LeakyReLU(), torch.nn.Linear(128, 128)).to(dev)
    x = torch.randn(rows, 128, device=dev, requires_grad=True)
    for _ in range(50):
        lin(x).sum().backward()
    torch.cuda.synchronize()
    n = 500
    t = time.perf_counter()
    for _ in range(n):
        lin(x).sum().backward()
    t_cpu = time.perf_counter() - t
    torch.cuda.synchronize()
    t_all = time.perf_counter() - t
    res[rows] = (t_cpu / n * 1e6, t_all / n * 1e6)
    print(f"{sys.argv[1]} rows={rows}: host {t_cpu / n * 1e6:.0f} us/iter (2 linear fwd+bwd), incl. GPU drain {t_all / n * 1e6:.0f} us/iter, threads={torch.get_num_threads()}", flush=True)
