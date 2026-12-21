# uArch Performance Probe report — pcl-sprh01.sc.intel.com

- probe_version: 0.1  ·  torch: 2.12.0+cpu  ·  NUMA nodes: 2  ·  cores: 256
- ISA: avx512f, avx512_bf16, amx_bf16, amx_int8, amx_tile, avx512_vnni, avx_vnni
- freq hygiene: governor=performance turbo_disabled=False clean=False
  - ⚠ turbo enabled: throughput may be optimistic and non-reproducible; pin frequency for repeatable characterization

## Results table (one metric per microbenchmark)

| probe            | metric                 | value               | cross-check                        |
| ---------------- | ---------------------- | ------------------- | ---------------------------------- |
| compute_peak     | GEMM bfloat16          | 21921.0 GF/s        | AMX bf16 achievable peak           |
| compute_peak     | GEMM float32           | 7727.2 GF/s         | ~1/4-1/8 of bf16 (no AMX for fp32) |
| compute_peak     | GEMM int8              | 41970.6 GOPS        | ~2x bf16 if AMX-int8 dispatched    |
| memory           | DRAM triad BW          | 1157.0 GB/s         | vs #channels x DDR rate            |
| memory           | peak cache BW          | 2094.8 GB/s @ 128MB | L2/LLC-resident                    |
| numa             | domains                | 2                   | SNC/sub-NUMA count                 |
| numa             | local / remote BW      | n/a / n/a GB/s      | remote < local                     |
| roofline_ridge   | ridge bfloat16         | 18.9 flops/byte     | = peak / DRAM BW                   |
| roofline_ridge   | ridge float32          | 6.7 flops/byte      | = peak / DRAM BW                   |
| roofline_ridge   | ridge int8             | 36.3 flops/byte     | = peak / DRAM BW                   |
| gather_crossover | stage-then-BRGEMM M>=  | 1                   | small on cache-hot                 |
| threading        | cores to saturate BW   | 64                  | < total cores                      |
| threading        | peak compute (all thr) | 13477.6 GF/s        | vs compute_peak                    |
| threading        | peak BW (all thr)      | 759.3 GB/s          | vs DRAM triad                      |


## Compute peak (achieved GEMM)
- bfloat16: 21921.0 GF/s
- float32: 7727.2 GF/s
- int8: 41970.6 GF/s

## Memory
- DRAM triad BW: 1157.0 GB/s
  -   0.016 MB: 12.4 GB/s
  -   0.128 MB: 2.9 GB/s
  -     0.5 MB: 11.3 GB/s
  -       2 MB: 43.3 GB/s
  -       8 MB: 169.0 GB/s
  -      32 MB: 624.7 GB/s
  -     128 MB: 2094.8 GB/s
  -     512 MB: 897.2 GB/s

## NUMA / SNC
- domains: 2  ·  local BW: n/a GB/s  ·  remote BW: n/a GB/s

## Derived kernel knobs
```json
{
  "one_tp_rank_per_domain": true,
  "n_tp_ranks_hint": 2,
  "prefer_amx_stage_M_ge": 1,
  "cores_to_saturate_bw": 64,
  "ridge_flops_per_byte": {
    "bfloat16": 18.95,
    "float32": 6.68,
    "int8": 36.28
  }
}
```
