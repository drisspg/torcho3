import pytest
import torch

from torcho3 import vecadd


@pytest.mark.parametrize("size", [4, 64, 512, 4096])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_vecadd(size: int, dtype: torch.dtype):
    a = torch.randn(size, dtype=dtype)
    b = torch.randn(size, dtype=dtype)
    result = vecadd(a, b)
    expected = a + b
    torch.testing.assert_close(result, expected)
