import torch
from torch import Tensor

from torcho3._torcho3 import vecadd_raw


@torch.library.custom_op("torcho3::vecadd", mutates_args=())
def vecadd(a: Tensor, b: Tensor) -> Tensor:
    return torch.tensor(
        vecadd_raw(a.tolist(), b.tolist()),
        dtype=a.dtype,
        device=a.device,
    )


@vecadd.register_fake
def vecadd_fake(a: Tensor, b: Tensor) -> Tensor:
    return torch.empty_like(a)
