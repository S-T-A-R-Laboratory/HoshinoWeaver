# C++ Custom Ops

`csrc/` 负责 `hoshicore._custom_op._C` 的原生实现与本地构建。

设计边界：

- 只覆盖 custom-op 原生层
- Python 公共入口保持为 `hoshicore._custom_op`
- 运行时通过 backend registry 选择 Metal/CUDA/OpenMP/NumPy；只有明确的 runtime
  unavailable 或类型化 resource exhausted 才按各 wrapper 契约 fallback
- 构建统一走 `CMake + Ninja`

## 目录

```text
csrc/
  build_ops.py            # 构建主入口
  CMakePresets.json
  CMakeLists.txt
  cmake/                  # CMake 模块
  common/                 # 跨算子共享的头文件与运行时
  modules/                # pybind11 扩展入口，文件名 = 产物名
    _C.cpp
    _metal.mm
  ops/                    # 算子实现，按 后端/算法族 两级划分
    cpu/
      fgp/
      max/
      median/
      noise/
      sigma_clip/
    cuda/
    metal/
  tools/                  # 构建与 CI 检查脚本（非编译源码）
    check_format.py
    check_objc_syntax.py
    verify_metal_runtime.py
    verify_no_metal_fallback.py
    verify_packaged_custom_ops.py
    objc_stubs/           # 假 Apple 框架头，仅供 check_objc_syntax.py 离机解析
```

职责：

- `modules/_C.cpp`
  pybind11 模块入口，注册 `_C` 内的算子
- `modules/_metal.mm`
  pybind11 模块入口，注册独立 `_metal` extension 内的算子
- `ops/<backend>/<family>/`
  第二级是**算法族，不是单个算子**。一个族常注册多个 logical op，因为它们共用
  kernel、参数结构或内部头；例如 `cpu/fgp/` 同时提供累加与滚动均值，三个后端的 `star_shrink/`
  各有 3 个。拆散会把共享头往上提一层，反而藏起耦合关系。
- `ops/cpu/<family>/`
  compiled CPU 实现与绑定；OpenMP 是可选并行能力
- `ops/cuda/<family>/`
  CUDA 实现与绑定
- `ops/metal/<family>/`
  Metal shader 与 Objective-C++ host binding；编译到独立 `_metal`
  extension，不与 CUDA `_C` 混合
- `build_ops.py`
  统一本地构建入口
- `tools/`
  构建与 CI 检查脚本，以及它们的数据；不参与 `_C` / `_metal` 的编译
- `CMakeLists.txt` / `CMakePresets.json`
  custom-op 的 CMake/Ninja 构建骨架

## 构建环境

不要求必须使用 conda。只要当前解释器环境里具备以下组件即可：

- Python 3.10+
- `pybind11`
- Python development headers
- `cmake`
- `ninja`
- 可用的 C/C++ 编译器

如果当前环境缺少 CMake/Ninja，可额外安装：

```bash
pip install -r csrc/requirements.txt
```

这个文件只补 native 构建工具，不重复根目录 `requirements.txt` 里的项目依赖；
编译器和 OpenMP runtime 仍然是系统工具链要求。

## 调用方式

已激活目标环境时，直接运行：

```bash
python csrc/build_ops.py
```

`build_ops.py` 会把当前 `sys.executable` 传给 CMake 的 `Python3_EXECUTABLE`。
需要显式指定解释器时，直接用解释器路径调用脚本即可。

## 常用命令

默认构建：

```bash
python csrc/build_ops.py
```

显式系统 GCC：

```bash
python csrc/build_ops.py --cc /usr/bin/gcc --cxx /usr/bin/g++
```

CUDA 构建：

```bash
python csrc/build_ops.py --cuda --cc /usr/bin/gcc --cxx /usr/bin/g++
```

macOS 默认构建 OpenMP `_C`、Metal `_metal` 和项目 shader library；无需单独开关：

```bash
python csrc/build_ops.py --compiler clang
```

显式解释器：

```bash
/path/to/python csrc/build_ops.py --cc /usr/bin/gcc --cxx /usr/bin/g++
```

只看配置：

```bash
python csrc/build_ops.py --dry-run
```

## C++ / CUDA / Metal 格式检查

仓库固定使用 `clang-format 20.1.8`，规则位于根目录 `.clang-format`：

```bash
# 只检查
python csrc/tools/check_format.py

# 应用格式化
python csrc/tools/check_format.py --fix
```

检查覆盖 `csrc/` 下的 C++/CUDA/Objective-C++/Metal 源码并排除生成的 build tree；
CI 使用同一入口。

## 常用参数

- `--preset`
  指定 CMake preset；日常路径通常不需要手动传
- `--cc / --cxx`
  显式指定编译器
- `--cuda`
  打开 CUDA 构建，自动根据平台选择对应 CUDA preset
- `--compiler gcc|clang|msvc|auto`
  选择编译器家族
- `--no-openmp`
  关闭 OpenMP
- `--no-metal`
  在 macOS 上显式关闭独立 Metal extension；其他平台始终关闭
- `--march-native`
  启用本机 CPU 指令集优化；只建议本机 benchmark 使用
- `--lto`
  启用 LTO
- `--omp-simd`
  为支持的 kernel 启用显式 OpenMP SIMD pragma
- `--clean`
  清理旧产物后全量重编
- `--verbose-build`
  打印完整 backend 输出

## 输出与中间产物

- 主扩展输出到 `hoshicore/_custom_op/_C*.so|.pyd`
- macOS Metal 构建额外输出 `_metal*.so` 与 `_metal_kernels.metallib`
- `cmake` 中间产物默认在 `csrc/build/<preset>/`
- CUDA custom-op 包含 fused `camera_model_remap`，支持 perspective/fisheye
  的四种源目标投影组合，并与 OpenMP backend 共用双精度投影数学
- CUDA custom-op 还包含 alignment descriptor cosine 双向最近邻、standalone
  wavelet、star-shrink、sigma-clip/Huber chunk 与 Norma fused pixel/component
  detection；生产候选均声明并消费显存模型
- OpenMP custom-op 为 Norma median-background star-mask、fused pixel/component
  detection 与 star-shrink DoG
  mask 提供无 GPU 的原生路径；detection 仍在 host 侧复用同一套 OpenCV contour
  几何和候选过滤语义

## 打包约定

发布支持 PyInstaller single-folder 和 Nuitka standalone 两种工具。打包中，CUDA runtime 静态链接到 `_C`；
OpenMP 在 Linux/Windows 为动态链接（自动收集），macOS 为静态链接。
Metal、Foundation 与 CoreGraphics 使用 macOS 系统 framework，不需要随应用捆绑第三方 GPU runtime；
项目自己的 `_metal_kernels.metallib` 必须随 `_metal` 一起收集。

### 链接策略

| 依赖 | 链接方式 | 说明 |
|------|----------|------|
| OpenMP (Linux + GCC) | 动态（`libgomp.so`） | 系统自带，PyInstaller 自动收集到产物目录 |
| OpenMP (Windows + MSVC) | 动态（`vcomp140.dll`） | VC++ Redistributable 组件，PyInstaller 自动收集 |
| OpenMP (macOS) | 静态（Homebrew `libomp.a`） | 需先 `brew install libomp`，编译时自动检测并静态链接 |
| CUDA runtime | 静态（`cudart_static`） | 消除 `libcudart.so` / `cudart64_*.dll` 依赖 |
| Metal / Foundation / CoreGraphics | macOS 系统 framework | 不额外打包 runtime；随系统提供 |
| Metal shader library | PyInstaller data | 收集项目生成的 `_metal_kernels.metallib` |

### 验证依赖

```bash
# Linux — 确认 cudart 已静态链接，libgomp 为动态（PyInstaller 会收集）
ldd hoshicore/_custom_op/_C*.so | grep -E "cudart|gomp"
# 预期：只看到 libgomp.so，不应出现 libcudart.so

# Windows (Developer Command Prompt)
dumpbin /dependents hoshicore/_custom_op/_C*.pyd
# 预期：出现 VCOMP140.DLL（正常），不应出现 cudart64_*.dll

# 跨平台最小 frozen-package smoke；会清理 Python/编译器/CUDA 环境路径后启动
python csrc/tools/verify_packaged_custom_ops.py
# macOS Metal 发布 gate：必须收集 shader 并真实执行 Metal kernel
python csrc/tools/verify_packaged_custom_ops.py --require-metal
```

### PyInstaller 收集

OpenMP 动态库由 PyInstaller 自动收集。spec file 确保 `_C` 模块被包含即可：

```python
# PyInstaller spec — macOS 同时收集独立 extension 与 shader
hiddenimports=[
    'hoshicore._custom_op._C',
    'hoshicore._custom_op._metal',
]
datas=[
    ('hoshicore/_custom_op/_metal_kernels.metallib', 'hoshicore/_custom_op'),
]
```

若后续使用了 cuBLAS/cuFFT 等额外 CUDA 库且无法静态链接，再按需添加到
`binaries=[]` 中。

## GPU 构建说明

### CUDA

构建 CUDA 算子需要安装 CUDA Toolkit，版本选择支持本机 GPU 的即可。
最终发布建议 12.8+，覆盖本项目支持的 NVIDIA GPU 架构。

发布构建与运行时支持的最低 compute capability 为 6.0（Pascal）。消费级产品可
近似理解为 GTX 10 系及更新型号；Maxwell（GTX 900 系）及更早设备会在 runtime
probe 阶段被明确排除并使用 CPU fallback，不会启动不兼容的 CUDA kernel。发布
架构列表显式包含 `sm_60` 与消费级 GTX 10 系使用的 `sm_61`；使用 CUDA Toolkit
12.8+ 的 Windows 发布构建还会生成 `sm_100`、`sm_101`、`sm_120`，覆盖数据中心
与 GeForce RTX 50 系 Blackwell。较旧 toolkit 不会尝试编译这些目标。

构建路径：

- Linux: `python csrc/build_ops.py --cuda`
- Windows: 使用 `windows-msvc-cuda` preset

Preset 参考：

| Preset | 平台 |
|--------|------|
| `linux-gcc-cuda` | Linux |
| `windows-msvc-cuda` | Windows |

### Metal

Metal v0 面向 Apple unified-memory 设备。`star_shrink_process` 的生产选择链为
Metal → OpenMP → NumPy；独立 `_metal` 模块通过 `metal_device_info()` 探测设备，
wrapper 在执行前消费同一 logical op 的 working-set estimator，并使用进程内
reservation、固定/比例 headroom 与 typed resource/runtime error。普通 kernel
错误不会被误吞。

v0 的 workspace 按 worker thread 复用 buffer；多个长寿命并发 worker 可能各自
保留一套大图工作集，admission 只能清理当前线程 cache。这是已知的
v0 限制；在真实 Mac 的生产分辨率与并发度 benchmark 完成前，不声明
Metal 路径已具备稳定性或性能收益。

标准 macOS 构建不需要额外第三方 SDK，但必须选中提供
`xcrun metal` / `metallib` 的完整 Xcode/Metal toolchain，并链接系统 framework。
CI 的 `macos-15` job 会执行真实
device probe、kernel 对拍、workspace high-water 校验与 frozen-package smoke。

### 其他 GPU 后端（规划中）

| 方向 | 状态 |
|------|------|
| AMD (ROCm/HIP) | 待评估 |
| macOS (Metal) | 已实现 `star_shrink_process`、`star_mask_dog`、`star_shrink_dog_process` |
| macOS uint16 median | `13×13` Metal 背景中位数 + 原 OpenMP 阈值/形态学；其它输入走 CPU |
| macOS (MPS) | 后续按热点评估 |
| Vulkan (compute shader) | 待评估 |

所有 GPU 后端保持 CPU fallback 语义不变。

### CPU 指令集分发

Python 先选择 CPU、GPU 或参考实现。各内核通过函数内的局部静态变量保存
[`hnw::cpu::Dispatch`](common/cpu_dispatch.h)，提供同签名的通用函数和按优先级
排列的候选。首次调用内核或查询自动 ISA 时初始化分发表，缓存第一个可用实现，
空列表或无匹配时保留通用函数。[`avx2()`](common/cpu_dispatch.cpp) 在基线编译
单元中探测并缓存结果，供各内核共享。
每次调用在并行循环外用 `select(force_generic)` 取出函数和 ISA 名称。
输入限制、分块和尾部处理由算子决定。Generic 允许编译器使用基线 ISA 自动向量化。

新增算子可参考 [median5_dispatch](ops/cpu/median/median_ops.cpp)。
用 `hnw_add_cpu_simd_source(target source)` 加入独立的 AVX2/NEON 实现文件，
保持探测与通用代码按基线编译。绑定时导出 `<kernel>_auto_isa()` 查询函数，
导入扩展时无需调用它。Python 的 `build_info()` 按当前策略生成 `<kernel>_isa`
字段，也兼容旧扩展的同名字符串属性。

### 校准减法、滑窗均值、中位数和 Sigma Clip 的数值约定

校准减法先由 Python 对齐输入位深。同形状的 uint8、uint16、uint32 在 CPU
上逐元素计算 `max(frame - reference, 0)`，保持对齐后的类型。只在被减数
更大时做无符号减法，避免下溢。编译器可以用基线 SIMD 指令实现饱和减法。

Norma 窗口调用 `masked_median(stack, masks)`，输入分别为 `(N,H,W[,C])`
和 `(N,H,W)`。非零掩码表示整个像素有效，包含纯黑像素。有效帧数为偶数时，
整数均值向零截断。无有效帧时保留原窗口填充值（整数最大值或正无穷）。
函数不修改输入。布局不匹配、缺少新内核或强制 NumPy 时，全有效窗口可以复用
`median_reduce_chunk`，部分有效窗口逐行归约。

五帧连续 uint16 RGB 和连续 uint8 掩码可使用专用 CPU 内核。Windows/Linux
x64 仅对 `median5_simd.cpp` 启用 AVX2，运行时检查 CPU 和操作系统支持。
Apple Silicon 使用 NEON。Generic C++ 与 SIMD 共用五数排序网络，编译器可
在基线指令集范围内自动向量化。每个完整 SIMD 块处理 16 个像素，余量走 Generic。
`build_info()["median5_isa"]` 表示当前策略下完整 CPU 块的指令集，旧扩展无此字段。
启用调试日志可查看每次调用实际执行的路径或回退原因。

无需重映射的地景窗口调用 `masked_median_frames(frames, mask)`，所有帧共享一张
可选的空间掩码。五张同尺寸、连续且对齐的 uint16 RGB 帧可以直接从窗口缓存读取，
按上述 ISA 策略归约。掩码外仍填 65535。天空窗口使用每帧各自的重映射覆盖掩码。

五帧专用内核优先。其余带部分无效像素的 2–9 帧连续、对齐的 uint8 或 uint16 RGB
窗口可使用 `masked_median_rgb_window`，包括三帧滑窗在序列首尾的双帧窗口。
CPU 每次处理 128 个像素。使用逐帧掩码时，内核将无效样本替换为类型最大值，
再按有效帧数选取中间值。共享掩码只影响输出，地景无需堆叠。
比较交换循环可由编译器自动向量化。全有效时，4–7 帧也可用此内核，
2–3 帧保留原有分块计算，8 帧及以上保留原有 CUDA、Metal 和 CPU 分发。

融合 Sigma Clip 对 uint8 和 uint16 逐通道裁剪。CPU 对完整三通道输入分块计算。
显式掩码按样本判定有效性，只有启用 `skip_zero_rgb` 才额外排除全零 RGB 像素。

- 以双精度计算均值和样本标准差（分母为 `n - 1`）。上下界分别为
  `floor(mu + std * rej_high)` 和 `ceil(mu - std * rej_low)`，等于边界的样本保留。
  CPU、CUDA 与 NumPy 都先将乘积舍入到双精度，再做加减。融合乘加可能改变整数边界。
- 每轮用当前统计量更新阈值，再扫描原始有效样本。统计量不变或只剩一个样本时停止。
  若某轮全部拒绝，恢复原始有效样本的统计量并停止。仅输出均值时取最近整数，
  正好居中时取偶数，无有效样本时输出零。
- [阈值回归测试](../tests/custom_ops/test_sigma_clip.py) 同时核对和、平方和与计数。
  例如 `[1, 8, 20, 22, 24]` 在 `rej_low=1.4`、`rej_high=3` 时下界为 1，
  全部保留，均值为 15。

滑窗调用 `sigma_clip_window(frames, masks, ...)`，返回与单帧同形状、同类型的均值图像。
掩码可省略，可为所有帧共享的 `(H,W)`，也可为逐帧的 `(N,H,W)`。连续且对齐的
uint8/uint16 RGB 可直接按帧读取。CPU 分块检查空间掩码，CUDA 逐帧上传到设备端堆叠，
两者都直接写出整数均值。需要裁剪时，`auto` 优先使用 CUDA 直读，其次使用 CPU
直读。即使旧扩展提供 CUDA 分块内核，也优先使用可用的 CPU 直读入口。两种直读入口
都不可用、布局不符或指定 NumPy 时沿用分块接口。

CUDA 窗口单独估算显存。N 帧输入需要 N 帧设备存储、一帧同类型输出和可选的
空间掩码（共享时每像素 1 字节，逐帧时 N 字节）。准入失败或发生已识别的资源或
运行时不可用错误时，优先重试 CPU 直接读帧。其他异常向上传播。普通分块的
统计输出和显存模型保持不变。

对于无权重整数滑窗，若帧数不超过 10 且两侧阈值均 ≥ 3σ，直接使用初始统计量求均值。
有效样本数为 `k ≥ 2` 且样本标准差为正时，任一标准化残差的绝对值至多为
`(k - 1) / sqrt(k)`。掩码只会减少有效数，10 帧时上界约为 2.846，11 帧时已超过 3。
因此仅在上述保守范围内将内核迭代数设为零。偶数样本仍按最近偶数舍入。
这类短窗在 `auto` 下优先使用 CPU RGB 直读内核。布局不符或旧扩展缺少该入口时沿用
原后端选择。显式 CPU、NumPy 偏好和普通分块的策略不变。

CPU 零轮裁剪和地景滚动均值共用整数商余数舍入，余数恰为除数的一半时取偶数。
`rolling_mean_update` 只更新进出窗口的帧，累加器保留所有像素的和，掩码仅作用于
新输出。原生入口在原地更新之前校验数组，调用失败时不重复累加。灰度、非连续帧、
缺少原生入口或指定 NumPy 时使用原有数组运算。

设置 `HNW_CUSTOM_OPS_DEBUG=1` 可查看每个 Sigma Clip 窗口实际完成计算的路径，
包括加速器回退后的 CPU 直接读帧、分块或 NumPy 路径。预检阶段无法确定运行时布局和回退，
资源估算仍为可能用到的完整堆叠和统计数组预留空间。

天空均值窗口在有效源帧数不超过 9、输入为 uint8/uint16 RGB 且 CPU 直读内核可用时，
先把重映射结果和空间掩码写入有界堆叠，再调用零轮整数均值。9 帧上限用于控制临时内存，
与 Sigma Clip 的 10 帧数学上界无关。其余情况继续使用流式 `MeanMerger`。

当 `camera_model_remap` 选择 CPU 时，天空均值、中位数和 Sigma Clip 可共用
`camera_model_remap_window_cpu`。它适用于同一透视或鱼眼相机、2–9 张同尺寸、
连续且对齐的 uint8 或 uint16 RGB 图像。每个目标像素只反投影一次，各源帧分别
旋转、投影和采样，直接生成图像堆叠和逐帧有效掩码。中心帧原样复制，其他帧的
无效位置填零。覆盖值按原位深插值并舍入后达到满值才算有效，黑色像素也能参与归约。

CUDA、NumPy、旧扩展、不支持的输入和流式最大值均保留逐帧重映射。该路径只缩放
一次源掩码，通过 OpenCV 合并和拆出覆盖通道。无掩码时补满值通道，重映射后仍需
检查边缘覆盖。地景直接使用缓存帧。

### CPU 检测灰度

CPU 检测灰度的 `detection_gray` candidate 只并行化 OpenCV 前后的类型转换、
归一化和 uint16 最近偶数取整；颜色计算仍由 Python wrapper 调用当前 OpenCV，
因此无需链接 C++ OpenCV 或假设特定 IPP/SIMD 实现。该路径面向 uint8/uint16
图像；其他 dtype 沿用 NumPy 参考实现。转换循环按现有线程设置取最多 8 线程，
小数组串行执行。

### 运行时控制

| 环境变量 | 值与用途 |
|----------|----------|
| `HNW_CUSTOM_OPS_FALLBACK` | `auto` 自动选择；`cpu` 禁用 GPU、保留 OpenMP；`numpy` 强制参考路径 |
| `HNW_CUSTOM_OPS_ISA` | `auto` 按内核优先级选择，`generic` 限制已接入分发器的 CPU 内核使用通用实现，不改变 GPU 选择。其它值会记录警告并回退到 `auto` |
| `HNW_CUSTOM_OPS_THREADS` | `auto` 或正整数，控制 native CPU 线程数 |
| `HNW_CUSTOM_OPS_DEBUG` | `0` / `1`，关闭或开启分发调试信息 |

多数 wrapper 的参考路径为 NumPy；fused 星点检测的最终回退位于 Norma 组件层。
灰度输入兼容性和该回退的细节见 [对齐加速记录](../docs/custom_op_alignment_acceleration.md)。

运行时可通过 `HNW_CUSTOM_OPS_FALLBACK=cpu` 禁用 Metal/CUDA 并保留 OpenMP，或在
pipeline 启动前调用 `hoshicore._custom_op.set_backend_preference("cpu")`。传入
`"auto"` 恢复自动选择，传入 `None` 则恢复由环境变量控制。该接口为进程级设置，
暂不包含 GUI wiring。

### CUDA host-I/O workspace 与显存治理

生产 CUDA host-I/O kernel 统一通过 `common/cuda_host_io_workspace.cuh` 获取
current-device stream 与可复用 device/pinned buffer。workspace 的 high-water 是
一次 logical operation 内仍然存活的 lease 总量，不等同于 thread-local cache 的
retained bytes；`cuda_host_io_cache_info()` 分别报告两者。

Python compiled 边界在调用 kernel 前消费 `cuda_memory.py` 中同一 logical op 的
estimator，并通过 admission 检查当前 free VRAM、headroom 和进程内 reservation。
admission 拒绝与实际 `cudaMalloc` OOM 都使用类型化
`CudaResourceExhaustedError`；无设备/驱动不可用使用独立的
`CudaRuntimeUnavailableError`。普通 OOM 字符串、invalid pointer、launch failure
等非类型化错误不会被静默 fallback。

原生显存分配失败后，工作区在异常清理时检查当前线程的 CUDA 错误状态。
若仍为 `cudaErrorMemoryAllocation`，则清除这条已由异常报告的错误，避免下次
内核启动时重复触发回退。原始异常照常向上传播。

新增 `cuda_host_io` candidate 时必须提供由 wrapper/planner 实际消费的
`memory_model`。registry 会把声明的类别解析到 `cuda_memory.py` 的 logical-op
model；non-chunk wrapper 统一经 `cuda_memory_estimate()` 获取 estimator，chunk
wrapper/planner 统一经 `cuda_chunk_memory_model()` 获取模型。第三方扩展可显式写
deferral reason 保持兼容，但仓库内建候选的 registry 校验不接受长期豁免。

---

普通用户只需安装 NVIDIA 驱动（>= 570.65，对应发布构建的 CUDA 12.8），不需要 CUDA Toolkit。
驱动版本要求与 GPU 型号无关，只要驱动足够新且设备 compute capability >= 6.0
即可；驱动过旧、无 NVIDIA GPU 或设备架构过旧时自动回退 CPU。受支持设备上的
`NoKernelImageForDevice` / PTX JIT 错误仍作为构建或运行时错误传播，避免掩盖损坏的
发布包。

## 新增算子

最小流程：

1. 在 `csrc/ops/cpu/<family>/` 新增 CPU `.h/.cpp`（复用已有算法族目录，只有确实是新族才建新目录）
2. 在 `CMakeLists.txt` 新增 static library target 并链接到 `_C`
3. 在 `modules/_C.cpp` 中注册 `bind_*_ops(m)`（Metal 算子则在 `modules/_metal.mm`）
4. 在 `hoshicore/_custom_op/ops/` 增加 Python 包装与 numpy fallback
5. 在 `hoshicore/_custom_op/backend_registry.py` 注册 `BackendCandidate`
6. 在 `hoshicore/_custom_op/api.py` + `__init__.py` 导出
7. 补 focused tests（`tests/custom_ops/test_<logical_op>.py`）
8. 补 microbenchmark（`bench/cpu/kernels.py`）

`BackendCandidate` 用于运行时判断当前包是否实际包含 native kernel。若 CMake /
打包未包含某个 kernel，Python wrapper 必须回到 numpy/CPU fallback；缺失 native
backend 只能影响性能，不能影响 public API 可用性。

CUDA 算子沿用同样流程，但额外需要：

1. 在 `csrc/ops/cuda/<family>/` 新增 CUDA `.h/.cpp/.cu`，并在 `CMakeLists.txt` 的 `HNW_ENABLE_CUDA` 分支接入
2. 保持 CPU fallback 语义不变
3. `.cpp` 绑定文件需 `#include "common/compat.h"`（MSVC `ssize_t` 兼容）
4. 在 `BackendCandidate` 中标注对应 backend（如 `cuda_host_io`）和 build flag（如 `cuda`）
5. 为生产 CUDA candidate 增加 estimator/admission、workspace high-water 测试和类型化资源回退测试

## 参考

- 构建架构与 preset 设计详见 [CMAKE_MIGRATION.md](./CMAKE_MIGRATION.md)
