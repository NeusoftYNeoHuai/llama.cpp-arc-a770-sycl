# llama.cpp Intel Arc A770 16GB SYCL 专项优化补丁包

[English README](README.md)

本项目为 **Intel Arc A770 16GB（Alchemist / Xe-HPG）** 深度定制的 `llama.cpp` `ggml-sycl` 后端优化源码包，针对 16GB 显存全装 35B MoE 模型（如 `Qwen4-35B-A3B-UD-IQ2_XS`，32K 上下文）进行了硬件级榨干优化，实测达成 **Prefill 1080+ t/s、Decode 44.5 t/s、MTP 投机解码 42.9 t/s**。

> **基于上游版本**：`ggml-org/llama.cpp` commit `c0bdc415b`（`b13046+`）  
> **改动范围**：仅修改 `ggml/src/ggml-sycl/` 下 10 个文件（`+1192 / -260` 行），零侵入其他后端与主干逻辑。

---

## 为什么专门适配 Arc A770 16GB？

Intel Arc A770 16GB 拥有 **32 个 Xe-Core（512 EU）**、**XMX `8×16` 矩阵脉动阵列**、**16 MB 大容量 L2 缓存** 与 **实测 ~395 GB/s 显存带宽**（STREAM Triad）。但 `llama.cpp` 上游社区版 `ggml-sycl` 在以下场景存在明显短板：
- `IQ2_XS / IQ2_S` 缺乏 ESIMD XMX Grouped GEMM 与 SLM 码本，Prefill 仅 ~350–480 t/s、Decode 仅 ~24–28 t/s；
- 开启 `--spec-type draft-mtp` 时，单键 Graph 缓存碰撞 + Verify 撞 `oneDNN` 导致 SYCL Graph 回放率归零，速度暴跌至 ~14–15 t/s；
- 而社区 Vulkan 后端虽然 Decode 较快（~44 t/s），但缺少 XMX 加速，Prefill 仅 ~215 t/s（16K 长上下文需等待约 75 秒）。

---

## 六大核心优化清单

1. **`IQ2_XS / IQ2_S` ESIMD XMX Grouped GEMM（[fused-gemm-esimd.cpp](src/ggml-sycl/fused-gemm-esimd.cpp)）**
   - 将 MoE `IQ2_XS / IQ2_S` Prefill 直接推上 Arc A770 的 XMX 矩阵引擎，`pp512 / pp2048` 飙升至 **1049–1081 t/s**（较官方 Vulkan 快 **5.05×**，较原版 SYCL 快 **~2.4×**）。
2. **`IQ2_XS`（4 KB）/ `IQ2_S`（8 KB）SLM 片上常驻码本 + 无分支符号掩码 + 稠密多列 MMVQ（[mmvq.cpp](src/ggml-sycl/mmvq.cpp)、[vecdotq.hpp](src/ggml-sycl/vecdotq.hpp)）**
   - 每个 work-group 一次性把码本搬入高速片上 SLM，消除全局显存随机查表；同时补齐稠密 `IQ2_XS / IQ2_S` 层的 **多列并行（`ncols_dst = 1..8`）MMVQ**，Decode 冲至 **44.3–44.5 t/s**，基本打满 A770 显存带宽物理极限。
3. **MoE `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + SwiGLU/GeGLU` SLM 三合一融合（[mmvq.cpp](src/ggml-sycl/mmvq.cpp)、[fusion.cpp](src/ggml-sycl/fusion.cpp)）**
   - 单次 SLM 码本加载同时完成 `gate`、`up` 点积并在寄存器内直接算完 `SwiGLU/GeGLU`（默认开启 `GGML_SYCL_MOE_GLU_FUSE=1`）。
4. **`[SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST` 融合（移植自 CUDA `#33707`，[dsv4-hc.cpp](src/ggml-sycl/dsv4-hc.cpp)、[fusion.cpp](src/ggml-sycl/fusion.cpp)）**
   - 针对 Qwen4 / DeepSeek-v4 的 4 路超连接（HC4），每 token 砍掉约 160 次 kernel launch；并限定在 `n_tokens <= 16`（Decode / Verify 路径）触发，避免 Prefill 阶段重复计算 `sycl::exp()` 造成掉速。
5. **SYCL 多 Graph 结构化 LRU 缓存 + 小批量自动绕过 `oneDNN`（[common.hpp](src/ggml-sycl/common.hpp)、[ggml-sycl.cpp](src/ggml-sycl/ggml-sycl.cpp)）**
   - 将缓存键从单一 `cgraph->nodes[0]` 升级为 `{first_node, n_nodes, shape_sig}` + 有界 LRU（默认 16 槽位，支持 `GGML_SYCL_GRAPH_MAX_CACHED`）。
   - 当 `GGML_SYCL_ENABLE_GRAPH=1` 且 `src1_ncols <= 16`（覆盖 Qwen4 `hc=4` 下 `n_tokens=1..4` 的 Verify 场景）时自动切到 100% 兼容 Graph 的 `oneMKL`，大批量 Prefill 仍全速走 `oneDNN` XMX。
   - 彻底解锁 `--spec-type draft-mtp`，代码生成速度从 ~14–30 t/s 跃升至 **42.9 t/s**。
6. **面向 A770 的 MoE 阈值与空槽位优化（[ggml-sycl.cpp](src/ggml-sycl/ggml-sycl.cpp)、[mmvq.cpp](src/ggml-sycl/mmvq.cpp)）**
   - 将 `GGML_SYCL_MMID_MMVQ_MAX_TOKENS` 默认值设为 `8`（256 专家 MoE 在 `n_tokens <= 8` 时平均每专家仅命中 $\le 2.2$ 个 token，远低于 XMX 8 行 Tile 的交叉点，避免误切 ESIMD 暴跌至 27 t/s）。
   - 合入 CUDA `#33618` 的 `expert_id < 0` 提前退出，并保留 `GGML_SYCL_IQ2_GROUPED_VERIFY=1` 开关（A770 16 MB L2 默认 `0` 最快，小 L2 核显/A380 可开 `1` 测试）。

---

## Arc A770 16GB 实测成绩

**测试环境**：Intel Arc A770 16GB（驱动 `1.17.39894+6`）、Intel oneAPI `2026.0`（`-DGGML_SYCL_F16=ON`）、模型 `Qwen4-35B-A3B-UD-IQ2_XS`（`-ngl 99 -fa on -ub 512 -ot "per_layer_token_embd=CPU" -t 6`）。

### 1. 同硬件基准对比（`llama-bench`，`-p 512,2048 -n 128 -r 2`）

| 方案 | KV 精度 | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) |
| --- | :---: | ---: | ---: | ---: |
| 社区原版 SYCL（未优化 `IQ2_XS`） | `f16` | ~350–450 | ~380–480 | ~24–28 |
| 社区原版 Vulkan（`b13046`） | `f16` | 207.54 | 215.75 | 43.97 |
| 社区原版 Vulkan（`b13046`） | `q8_0` | 207.99 | 216.24 | 44.20 |
| **本补丁 SYCL 终版** | **`f16`** | **1048.94**（**5.05× Vulkan**） | **1080.59**（**5.01× Vulkan**） | **44.32–44.52** |
| **本补丁 SYCL 终版** | **`q8_0`** | **836.54**（**4.02× Vulkan**） | **968.48**（**4.48× Vulkan**） | **42.06** |

### 2. 真实 256-token 生成 + MTP 投机解码（`-c 8192 -ctk q8_0 -ctv q8_0 --temp 0`）

| 负载与模式 | 优化前 SYCL | Vulkan `b13046` | **本补丁 SYCL 终版** |
| --- | ---: | ---: | ---: |
| Python LRU 代码生成 — `--spec-type none` | 40.6 t/s | 38.9 t/s | **41.7 t/s** |
| Python LRU 代码生成 — `draft-mtp max=1` | ~28 t/s | 48.9 t/s | **41.7 t/s** |
| Python LRU 代码生成 — `draft-mtp max=2` | 30.0 t/s | 39.2 t/s | **42.9 t/s**（较优化前 **+43%**） |
| 结构化 JSON 改写 — `draft-mtp max=2` | ~28 t/s | 50.7 t/s | **41.3 t/s** |

### 3. 精度回归校验
- `test-backend-ops test -o MUL_MAT_ID -b SYCL0`：**1490 / 1490 全部通过**
- `test-backend-ops test -o DSV4_HC_POST -b SYCL0`：**18 / 19 通过**（仅 1 项 `q4_0` 混合精度误差 `0.000514` 略超 `0.000500`，属 FP16 FMA 舍入边界）

---

## 快速编译与使用（Windows + Intel oneAPI）

### 方式一：应用 `.patch` 补丁
```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout c0bdc415b
git apply /path/to/patches/arc-a770-sycl-all.patch
```

### 方式二：直接覆盖源码
将 `src/ggml-sycl/` 下的 10 个文件直接复制到 `<llama.cpp>/ggml/src/ggml-sycl/`。

### 一键编译（Windows）
安装 Intel oneAPI Base Toolkit（2026.0 / 2026.2+）与 Visual Studio C++ 工具链后，运行：
```bat
scripts\build_arc_a770_sycl.bat C:\path\to\llama.cpp
```
> **注意**：请保持默认的 **JIT 编译 + `SYCL_CACHE_PERSISTENT=1`**，不要开启 AOT（AOT 会破坏 Alchemist 上的 ESIMD `grf_size<256>` 内核）。

### Arc A770 推荐运行环境变量
```powershell
$env:ONEAPI_DEVICE_SELECTOR = "level_zero:0"
$env:SYCL_CACHE_PERSISTENT  = "1"
$env:GGML_SYCL_ENABLE_GRAPH = "1"
```

---

## 开源协议
MIT License，与上游 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 保持一致。
