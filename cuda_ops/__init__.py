"""cuda_ops: CUDA kernels exposed to PyTorch."""

import torch  # noqa: F401  (load torch 的共享库，_C 依赖 libc10.so)
from ._C import attention

__all__ = ["attention"]