import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = os.path.dirname(os.path.abspath(__file__))

setup(
    name="cuda_ops",
    version="0.1.0",
    packages=["cuda_ops"],
    ext_modules=[
        CUDAExtension(
            name="cuda_ops._C",
            sources=[
                os.path.join(ROOT, "bindings", "attention_ext.cpp"),
                os.path.join(ROOT, "src", "attention.cu"),
            ],
            include_dirs=[os.path.join(ROOT, "include")],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)