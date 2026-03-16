import torch
import time

from torcho3 import vecadd


def bench(size: int, n_iters: int = 1000):
    a = torch.randn(size, dtype=torch.float32)
    b = torch.randn(size, dtype=torch.float32)

    vecadd(a, b)

    start = time.perf_counter()
    for _ in range(n_iters):
        vecadd(a, b)
    elapsed = time.perf_counter() - start

    print(f"size={size:>6d}  iters={n_iters}  total={elapsed:.4f}s  per_iter={elapsed/n_iters*1e6:.1f}us")


if __name__ == "__main__":
    for size in [64, 256, 1024, 4096, 16384]:
        bench(size)
