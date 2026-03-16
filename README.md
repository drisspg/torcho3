# torcho3

Rust-based GPU kernel library with PyTorch bindings.

torcho3 authors GPU kernels in Rust using [cutile-rs](https://github.com/NVlabs/cutile-rs) (a tile-based CUDA kernel DSL), exposes them to Python via [PyO3](https://pyo3.rs/), and registers them as PyTorch custom ops via `torch.library`.

## Architecture

```
Rust (cutile-rs kernels) → PyO3 bindings → torch.library.custom_op
```

The project is structured as a Cargo workspace with two crates:

- **torcho3-kernels** — Pure Rust crate containing kernel implementations
- **torcho3-py** — PyO3 cdylib crate that bridges Rust to Python

On the Python side, functions are wrapped as `torch.library.custom_op` so they integrate with `torch.compile`, FakeTensor tracing, and the rest of the PyTorch ecosystem.

## Requirements

- Nightly Rust (pinned in `rust-toolchain.toml`)
- Python >= 3.10
- PyTorch >= 2.5
- [maturin](https://www.maturin.rs/) >= 1.7
- For GPU kernels: CUDA 13.0+, LLVM 21 with MLIR, SM80+ GPU

## Install

```bash
# Create a venv and install nightly PyTorch
uv venv -p 3.13 ~/.venvs/torcho3
VIRTUAL_ENV=~/.venvs/torcho3 uv pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu130
VIRTUAL_ENV=~/.venvs/torcho3 uv pip install "maturin>=1.7,<2" pytest

# Build and install in editable mode
VIRTUAL_ENV=~/.venvs/torcho3 uv pip install -e . --no-build-isolation
```

## Usage

```python
import torch
from torcho3 import vecadd

a = torch.ones(4)
b = torch.ones(4)
print(vecadd(a, b))  # tensor([2., 2., 2., 2.])
```

## Testing

```bash
# Rust tests
cargo test --workspace

# Python tests
~/.venvs/torcho3/bin/pytest test/ -xvs
```

## Project Structure

```
torcho3/
├── Cargo.toml                  # Workspace root
├── pyproject.toml              # maturin build config
├── rust-toolchain.toml         # Nightly Rust pin
├── crates/
│   ├── torcho3-kernels/        # Pure Rust kernel crate
│   └── torcho3-py/             # PyO3 cdylib crate
├── torcho3/                    # Python package
│   ├── __init__.py
│   └── _ops.py                 # torch.library.custom_op registrations
├── test/                       # pytest suite
└── benchmarks/                 # Performance benchmarks
```

## License

BSD 3-Clause — see [LICENSE](LICENSE).
