from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

sources = Path("groundingdino/models/GroundingDINO/csrc")
setup(
    name="aqpo-deform-attention",
    packages=[],
    ext_modules=[
        CUDAExtension(
            name="MultiScaleDeformableAttention",
            sources=[
                str(sources / filename)
                for filename in (
                    "vision.cpp",
                    "cuda_version.cu",
                    "MsDeformAttn/ms_deform_attn_cuda.cu",
                )
            ],
            define_macros=[("WITH_CUDA", None)],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
