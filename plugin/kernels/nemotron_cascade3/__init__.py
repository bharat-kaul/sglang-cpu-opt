"""JIT/AOT loader for consolidated Nemotron-Cascade-3 native CPU C++ kernels."""

import hashlib
import os
from pathlib import Path
from torch.utils.cpp_extension import load

_MOD = None


def get_nem3_kernels():
    global _MOD
    if _MOD is not None:
        return _MOD
    src = Path(__file__).parent / "nem3_cpu_kernels.cpp"
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    build_root = Path(os.environ.get("NEM3_EXT_DIR", f"/tmp/nem3_cpu_ext_{os.getuid()}_{src_sha}"))
    build_root.mkdir(parents=True, exist_ok=True)
    _MOD = load(
        name=f"nem3_cpu_kernels_{src_sha}",
        sources=[str(src)],
        build_directory=str(build_root),
        extra_cflags=[
            "-O3",
            "-march=native",
            "-fopenmp",
            "-mprefer-vector-width=512",
            "-DCPU_CAPABILITY_AVX512",
        ],
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )
    return _MOD
