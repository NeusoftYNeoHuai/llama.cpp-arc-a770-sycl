# llama.cpp SYCL Optimizations for Intel Arc A770 16GB

[中文文档 (Chinese README)](README_CN.md)

High-performance `ggml-sycl` backend patches tailored specifically for **Intel Arc A770 16GB (Alchemist / Xe-HPG)**, unlocking **1,080+ t/s prefill**, **44.5 t/s decode**, and **42.9 t/s MTP speculative decoding** on full-GPU 35B MoE models (`Qwen4-35B-A3B-UD-IQ2_XS`, 16 GB VRAM, 32K context).

> **Base upstream commit**: `ggml-org/llama.cpp` `c0bdc415b` (`b13046+`)  
> **Scope**: 10 files under `ggml/src/ggml-sycl/` (`+1192 / -260` lines), zero changes outside the SYCL backend.

---

## Highlights (Arc A770 16GB Hardware-Tuned)

Intel Arc A770 16GB features **32 Xe-cores (512 EUs)**, **XMX 8×16 systolic arrays**, **16 MB L2 cache**, and **~395 GB/s measured real VRAM bandwidth** (STREAM Triad). Upstream `ggml-sycl` previously left major performance on the table for low-bit I-quants (`IQ2_XS` / `IQ2_S`), MoE routing, Qwen4 hyper-connections, and SYCL Graph speculative decoding (`draft-mtp`).

This patch set introduces **6 targeted optimizations**:

1. **`IQ2_XS` & `IQ2_S` ESIMD XMX Grouped GEMM (`fused-gemm-esimd.hpp/cpp`)**
   - Brings MoE prefill for `IQ2_XS` / `IQ2_S` onto Intel XMX hardware via ESIMD, pushing `pp512 / pp2048` from ~350–480 t/s up to **1,049–1,081 t/s** (**5.05× faster than Vulkan**).
2. **SLM-Resident Codebook for `IQ2_XS` (4 KB) & `IQ2_S` (8 KB) + Branchless Sign Mask (`mmvq.cpp`, `vecdotq.hpp`)**
   - Stages the lookup grid into on-chip Shared Local Memory (SLM) once per work-group instead of scattered global VRAM gathers, boosting `IQ2_XS` decode to **44.3–44.5 t/s** (near Arc A770's physical bandwidth ceiling).
   - Includes **multi-column dense MMVQ (`ncols_dst = 1..8`)** for `IQ2_XS` / `IQ2_S`, eliminating redundant per-column weight reads during multi-token verify.
3. **MoE `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU/GeGLU` 3-in-1 SLM Fusion (`mmvq.hpp/cpp`, `fusion.cpp`, `ggml-sycl.cpp`)**
   - Computes both `gate` and `up` dot products plus `SwiGLU`/`GeGLU` inside a single SLM-staged kernel (`GGML_SYCL_MOE_GLU_FUSE=1` by default).
4. **`[SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST` 3/4-Op Fusion (`dsv4-hc.hpp/cpp`, `fusion.cpp`, `ggml-sycl.cpp`)**
   - Ported from CUDA `#33707` for Qwen4 / DeepSeek-v4 hyper-connection layers (~160 fewer launches/token).
   - Guarded to `n_tokens <= 16` (decode / verify only) so large prefill batches (`pp512/pp2048`) avoid redundant per-`n_embd` `sycl::exp()` recomputation.
5. **SYCL Multi-Graph LRU Cache + Small-Batch `oneDNN` Bypass (`common.hpp`, `ggml-sycl.cpp`)**
   - Replaces the single `cgraph->nodes[0]` cache key with a structural key `{first_node, n_nodes, shape_sig}` + bounded LRU cache (`GGML_SYCL_GRAPH_MAX_CACHED`, default `16`).
   - Automatically routes small decode/verify batches (`src1_ncols <= 16` when `GGML_SYCL_ENABLE_GRAPH=1`) to SYCL-Graph-compatible `oneMKL` instead of `oneDNN`, while preserving full `oneDNN` XMX speed on prefill.
   - Fixes 0% graph replay under `--spec-type draft-mtp`, jumping MTP code generation from ~14–30 t/s to **42.9 t/s**.
6. **Arc A770-Tuned MoE Verify Threshold & Empty-Slot Early Exit (`mmvq.cpp`, `ggml-sycl.cpp`)**
   - Sets `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` default to `8` (for 256-expert MoE, `n_tokens <= 8` has average `M_eff <= 2.2` tokens/expert, far below the 8-row XMX DPAS tile crossover).
   - Ports CUDA `#33618` early exit for `expert_id < 0` before SLM staging, plus optional `GGML_SYCL_IQ2_GROUPED_VERIFY=1` for smaller-L2 Intel iGPUs/dGPUs (default `0` on A770's 16 MB L2).

---

## Benchmarks on Intel Arc A770 16GB

**Test Setup**
- **GPU**: Intel Arc A770 16GB (32 Xe-cores, driver `1.17.39894+6`, measured VRAM bandwidth `395 GB/s`)
- **Toolchain**: Intel oneAPI `2026.0` (`icx` + MSVC, `-DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON`, JIT + `SYCL_CACHE_PERSISTENT=1`)
- **Model**: `Qwen4-35B-A3B-UD-IQ2_XS` (22.78 GiB total, full-GPU with `-ngl 99 -fa on -ub 512 -ot "per_layer_token_embd=CPU" -t 6`)

### 1. `llama-bench` (`-p 512,2048 -n 128 -r 2`)

| Backend / Version | KV Cache | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) |
| --- | :---: | ---: | ---: | ---: |
| Upstream `llama.cpp` SYCL (unoptimized `IQ2_XS`) | `f16` | ~350–450 | ~380–480 | ~24–28 |
| Upstream `llama.cpp` Vulkan (`b13046`) | `f16` | 207.54 | 215.75 | 43.97 |
| Upstream `llama.cpp` Vulkan (`b13046`) | `q8_0` | 207.99 | 216.24 | 44.20 |
| **This Patch — SYCL Optimized** | **`f16`** | **1048.94** (**5.05× Vulkan**) | **1080.59** (**5.01× Vulkan**) | **44.32–44.52** |
| **This Patch — SYCL Optimized** | **`q8_0`** | **836.54** (**4.02× Vulkan**) | **968.48** (**4.48× Vulkan**) | **42.06** |

### 2. Real-World 256-Token Generation + MTP Speculative Decoding (`-c 8192 -ctk q8_0 -ctv q8_0 --temp 0`)

| Workload & Mode | Pre-A5 SYCL | Vulkan `b13046` | **This Patch (SYCL)** |
| --- | ---: | ---: | ---: |
| Python LRU Cache (Code Gen) — `--spec-type none` | 40.6 t/s | 38.9 t/s | **41.7 t/s** |
| Python LRU Cache (Code Gen) — `draft-mtp max=1` | ~28 t/s | 48.9 t/s | **41.7 t/s** |
| Python LRU Cache (Code Gen) — `draft-mtp max=2` | 30.0 t/s | 39.2 t/s | **42.9 t/s** (**+43% vs pre-A5**) |
| Structured JSON Refactor — `draft-mtp max=2` | ~28 t/s | 50.7 t/s | **41.3 t/s** |

### 3. Correctness Verification
- `test-backend-ops test -o MUL_MAT_ID -b SYCL0`: **1490 / 1490 PASSED**
- `test-backend-ops test -o DSV4_HC_POST -b SYCL0`: **18 / 19 PASSED** (1 `q4_0` mixed test `0.000514` vs `0.000500` FP16 FMA rounding margin; all pure `DSV4_HC_POST` cases pass)
- `llama-cli --temp 0` greedy output verified coherent and consistent.

---

## How to Apply & Build (Windows + Intel oneAPI)

### Option A: Apply the Unified Patch
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout c0bdc415b
git apply /path/to/patches/arc-a770-sycl-all.patch
```

### Option B: Copy Source Files Directly
Copy all 10 files from `src/ggml-sycl/` into `<llama.cpp>/ggml/src/ggml-sycl/`.

### Build on Windows (oneAPI 2026.0 / 2026.2+)
Use the included `scripts/build_arc_a770_sycl.bat`:
```bat
scripts\build_arc_a770_sycl.bat C:\path\to\llama.cpp
```

> **Important**: Keep **JIT compilation + `SYCL_CACHE_PERSISTENT=1`** (do **not** enable AOT for ESIMD `grf_size<256>` kernels on Alchemist).

### Recommended Runtime Environment Variables (Arc A770)
```powershell
$env:ONEAPI_DEVICE_SELECTOR = "level_zero:0"
$env:SYCL_CACHE_PERSISTENT  = "1"
$env:GGML_SYCL_ENABLE_GRAPH = "1"
```

### Tunable Environment Variables Added by This Patch
| Variable | Default | Description |
| --- | :---: | --- |
| `GGML_SYCL_IQ2_SLM` | `1` | Enable SLM-resident codebook for `IQ2_XS` / `IQ2_S` MoE kernels |
| `GGML_SYCL_MOE_GLU_FUSE` | `1` | Enable 3-in-1 MoE `gate + up + SwiGLU/GeGLU` SLM fusion |
| `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` | `8` | Max token count routed to MoE MMVQ before ESIMD XMX Grouped GEMM |
| `GGML_SYCL_GRAPH_MAX_CACHED` | `16` | Bounded LRU slot count for SYCL multi-graph cache (`1..64`) |
| `GGML_SYCL_IQ2_GROUPED_VERIFY` | `0` | In-kernel expert deduplication for `n_tokens = 2..4` (try `1` on smaller-L2 iGPUs/A380) |

---

## License
MIT License — same as upstream [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
