import os, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
torch.use_deterministic_algorithms(sys.argv[1] == "det")
d = "cuda:0"
x = torch.randn(500, 128, device=d); w = torch.randn(128, 128, device=d); b = torch.randn(128, device=d)
lin = torch.nn.Linear(128, 128).to(d)
def bench(name, f, n=3000):
    for _ in range(100): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); print(f"{sys.argv[1]:6s} {name:34s} {(time.perf_counter()-t)/n*1e6:8.1f} us", flush=True)
with torch.no_grad():
    bench("torch.mm", lambda: torch.mm(x, w))
    bench("torch.addmm (bias)", lambda: torch.addmm(b, x, w))
    bench("F.linear no_grad", lambda: lin(x))
    bench("torch.add", lambda: x + x)
xg = x.clone().requires_grad_()
bench("F.linear fwd (grad enabled)", lambda: lin(xg))
bench("F.linear fwd+bwd", lambda: lin(xg).sum().backward())
