"""Private donor build: native packed GEMMs with the DSv4 activation epilogue."""
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import shutil


FLAG = "INTEL_CPU_DSV4_MXFP4_CLAMP"


def enabled(layer_id):
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1", "last"):
        raise ValueError(f"{FLAG} must be 0, 1, or last")
    return value == "1" or (value == "last" and layer_id == 42)


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("unsupported SGLang CPU donor source: epilogue anchor changed")
    return text.replace(old, new, 1)


@functools.lru_cache(maxsize=1)
def load():
    import sgl_kernel
    import sglang
    import torch
    from torch.utils.file_baton import FileBaton

    donor = Path(sglang.__file__).parent / "kernels/aot/csrc/cpu"
    library = Path(sgl_kernel.common_ops.__file__).resolve()
    kernel = Path(__file__).parents[1] / "kernels/dsv4_moe_clamp.h"
    sr_kernel = Path(__file__).parents[1] / "kernels/dsv4_moe_single_region.h"
    files = sorted(donor.rglob("*.h")) + [donor / "moe.cpp", donor / "moe_fp8.cpp"]
    hashes = {str(path.relative_to(donor)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in files}
    identity = {
        "donor": hashes, "library": str(library),
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "epilogue_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
        "single_region_sha256": hashlib.sha256(sr_kernel.read_bytes()).hexdigest(),
        "loader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    directory = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions"))
    directory = directory / f"dsv4_moe_clamp_{key}"
    directory.mkdir(parents=True, exist_ok=True)
    so_path = directory / f"dsv4_moe_clamp_{key}.so"
    if so_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location(f"dsv4_moe_clamp_{key}", str(so_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    baton = FileBaton(str(directory / "prepare.lock"))
    while not baton.try_acquire():
        baton.wait()
    try:
        if so_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location(f"dsv4_moe_clamp_{key}", str(so_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        return _build(donor, library, kernel, files, identity, key, directory)
    finally:
        baton.release()


def _build(donor, library, kernel, files, identity, key, directory):
    from torch.utils.cpp_extension import load as build

    # Private copies leave the installed library and checkout unchanged.
    for path in files:
        destination = directory / path.relative_to(donor)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    shutil.copyfile(kernel, directory / kernel.name)
    sr_kernel = Path(__file__).parents[1] / "kernels/dsv4_moe_single_region.h"
    shutil.copyfile(sr_kernel, directory / sr_kernel.name)
    fp = directory / "moe_fp8.cpp"
    text = _replace_once(fp.read_text(), '#include "moe.h"',
                         '#include "moe.h"\n#include "dsv4_moe_clamp.h"\n#include "dsv4_moe_single_region.h"')
    sr_anchor = "  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);"
    text = _replace_once(text, sr_anchor, """  if (dsv4_moe_single_region_enabled()) {
    dsv4_fused_experts_fp_single_region_impl<scalar_t, packed_t, param_t, is_mxfp4>(
        output, ic0, ic1, ic2, A_tmp, B_tmp, C_tmp, input, packed_w1, packed_w2,
        w1_bias, w2_bias, w1s, w2s, block_size_N, block_size_K, topk_weights,
        sorted_ids, expert_ids, offsets, M, N, K, E, topk, num_tokens_post_pad,
        alpha, limit, act_func, with_bias);
    return;
  }
""" + sr_anchor)
    old = "        silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);"
    text = _replace_once(text, old, """        if constexpr (is_mxfp4) {
          dsv4_silu_clamp_mul(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N, limit);
        } else {
""" + old + """
        }""")
    fp.write_text(text)
    main = directory / "moe.cpp"
    text = _replace_once(main.read_text(), "at::Tensor fused_experts_cpu(",
                         "at::Tensor dsv4_fused_experts_cpu(")
    # EP support: skip out-of-range (<0 or >=num_experts) topk_ids in moe_align_block_size
    # so each EP rank runs ONLY its local experts [0, local_E) with zero wasted FLOPs.
    text = _replace_once(
        text,
        "      local_cnts[topk_ids[i]]++;",
        "      int32_t _eid = topk_ids[i];\n"
        "      if ((uint32_t)_eid < (uint32_t)num_experts) local_cnts[_eid]++;",
    )
    text = _replace_once(
        text,
        "      int32_t expert_id = topk_ids[i];\n"
        "      int32_t b_offset = cumsums[expert_id];",
        "      int32_t expert_id = topk_ids[i];\n"
        "      if ((uint32_t)expert_id >= (uint32_t)num_experts) continue;\n"
        "      int32_t b_offset = cumsums[expert_id];",
    )
    text = _replace_once(
        text,
        "  TORCH_CHECK(offsets[num_token_blocks] == numel);",
        "  TORCH_CHECK(offsets[num_token_blocks] <= numel);",
    )
    text = _replace_once(
        text,
        "  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(\n"
        "      sorted_ids, expert_ids, topk_ids_.data_ptr<int32_t>(), total_cnts, cumsums, offsets, E, numel, num_threads);",
        "  int64_t num_tokens_post_pad = moe_align_block_size<BLOCK_M>(\n"
        "      sorted_ids, expert_ids, topk_ids_.data_ptr<int32_t>(), total_cnts, cumsums, offsets, E, numel, num_threads);\n"
        "  if (num_tokens_post_pad == 0) { return at::zeros_like(hidden_states); }",
    )
    dispatch = "  const CPUActMethod act_func = act_method_from_string(activation, alpha.has_value() && limit.has_value());"
    text = _replace_once(text, dispatch, """
  TORCH_CHECK(moe_comp_method == CPUQuantMethod::MXFP4 && is_vnni &&
              !alpha.has_value() && limit.has_value() && std::isfinite(limit.value()) &&
              limit.value() > 0 && activation.value_or("silu") == "silu",
              "DSv4 clamp requires packed MXFP4, plain SiLU and a positive limit");
""" + dispatch)
    text += """
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_experts", &dsv4_fused_experts_cpu);
  m.def("set_single_region", [](bool on) { dsv4_moe_single_region_ref() = on; });
  m.def("activation", [](at::Tensor x, double limit) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kBFloat16 &&
                x.dim() == 2 && x.is_contiguous() && x.size(1) % 64 == 0,
                "expected contiguous CPU BF16 [M, 2N], N divisible by 32");
    TORCH_CHECK(std::isfinite(limit) && limit > 0, "invalid clamp limit");
    auto out = at::empty({x.size(0), x.size(1) / 2}, x.options());
    int64_t n = out.size(1);
    for (int64_t row = 0; row < x.size(0); ++row) {
      dsv4_silu_clamp_mul(out.data_ptr<at::BFloat16>() + row * n,
          x.data_ptr<at::BFloat16>() + row * 2 * n,
          x.data_ptr<at::BFloat16>() + row * 2 * n + n, n, float(limit));
    }
    return out;
  });
}
"""
    text = '#include "dsv4_moe_clamp.h"\n#include "dsv4_moe_single_region.h"\n' + text
    main.write_text(text)
    (directory / "identity.json").write_text(json.dumps(identity, indent=2))
    print(f"DSV4_MXFP4_CLAMP_BUILD {directory}", flush=True)
    return build(
        name=f"dsv4_moe_clamp_{key}", sources=[str(main), str(fp)],
        build_directory=str(directory), extra_include_paths=[str(directory)],
        extra_cflags=["-O3", "-fopenmp", "-mavx512f", "-mavx512bw", "-mavx512dq",
                      "-mavx512vl", "-mavx512bf16", "-mamx-tile", "-mamx-bf16",
                      "-mamx-int8", "-DCPU_CAPABILITY_AVX512",
                      "-Dfused_experts_fp_kernel_impl=dsv4_fused_experts_fp_kernel_impl"],
        extra_ldflags=[str(library), "-fopenmp", "-Wl,-Bsymbolic"],
        verbose=True,
    )


def fused_experts(x, layer, weights, ids):
    rc = layer.moe_runner_config
    limit = rc.swiglu_limit
    if (rc.activation != "silu" or rc.gemm1_alpha is not None
            or rc.gemm1_clamp_limit is not None or limit is None
            or not math.isfinite(float(limit)) or float(limit) <= 0):
        raise ValueError("DSv4 packed clamp requires plain SiLU and a positive swiglu_limit")
    if not getattr(layer, "_dsv4_clamp_logged", False):
        print(f"DSV4_MXFP4_CLAMP layer={getattr(layer, 'layer_id', 'test')} limit={limit}", flush=True)
        layer._dsv4_clamp_logged = True
    return load().fused_experts(
        x, layer.w13_weight, layer.w2_weight, weights, ids, False, 4,
        layer.w13_weight_scale, layer.w2_weight_scale, None, None, None,
        getattr(layer, "w13_weight_bias", None), getattr(layer, "w2_weight_bias", None),
        None, float(limit), True, "silu")
