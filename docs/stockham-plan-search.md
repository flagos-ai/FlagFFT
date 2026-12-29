# Stockham 整计划离线搜索

`tools/tune_stockham_plan.py` 调用当前构建的 FlagFFT 原生 C API，对单个连续、非原地 FP32 变换选取轴配置。支持一至三维 C2C 以及带有可识别复数叶节点的 R2C 和 C2R。工具要求当前编译器写出带 AMDGPU 元数据的 HSACO、同名 Triton JSON 和可反汇编的指令。代码生成规则只读取 HardwareCapabilities、变换描述和预算。其他目标可以继续使用解析选择。

## 运行

在具备原生库、Triton、PyTorch、NumPy 和 PyYAML 的工作环境中执行。按所在机器的设备预约规则先取得使用权、完成空卡检查并设置可见设备。使用与当前 DTK 配套的 llvm-readelf 和 llvm-objdump。下例中的 BUILD、LLVM_BIN 和 OUT 应分别指向构建目录、工具目录和一个新的输出目录。

```bash
export PYTHONPATH="$PWD/python:${PYTHONPATH:-}"
export FLAGFFT_PYTHON="$(command -v python3)"
python3 tools/tune_stockham_plan.py \
  --library "$BUILD/libflagfft.so" --llvm-bin "$LLVM_BIN" --out "$OUT" \
  --shape 512 512 --api c2c --direction forward --batch 1 \
  --budget 9 --warmup 10 --pilot 21 --iters 80
```

搜索进程使用独立的编译缓存和生成目录，并启用 slice4，关闭逐核在线调优。请在没有其他 `FLAGFFT_V2_OPT_*` 覆盖的进程中运行。预算限制尝试的完整计划数，范围为 1 至 32。候选计划在同一进程中保留到复测结束，显存不足时可降低预算。

## 选择过程

1. 基准候选使用默认解析配置。对二维复数变换，额外尝试关闭新引入的直接列路由。按轴轮流变换基数、打包跨度、寄存器或共享交换以及线程块波数。在多个轴都有合格替代项时组合各轴的局部优胜者。每次均构建并执行完整计划。
2. 从计划描述中取对应方向的内核名和波数。在本次编译缓存中核对同名、同启动宽度的唯一代码对象。记录 SHA-256、VGPR、SGPR、溢出、私有段、静态与启动时动态 LDS、静态屏障和向量访存指令数。遇到缺失或歧义、溢出、私有段分配、超限工作组或超限 LDS 时淘汰该候选。
3. 对每个通过资源检查的计划使用 `tools/run_tests.py` 的确定性全批次输入、NumPy 双精度参考和原有误差门限。仅对通过精度校验者计时。每次在同一流上先恢复输入，再用设备事件包围原生执行。搜索时间含该调用路径在两次事件之间产生的提交间隙，不能直接代替独立库间对比。
4. 保留合格对照、预跑中位数最快的三个计划，以及距预跑最优时间 10% 内资源代价最低的计划。资源代价依次比较各核的每线程 VGPR 字节数相对预算向上取整后的合计、峰值 LDS、SGPR 总数和静态屏障总数。该分档仅描述预算压力，实测驻留率还需要硬件计数器。复测逐轮轮换顺序。评分 score_us 取单计划预跑中位数与交错复测中位数中的较大值，避免只在交错执行中较快的候选掩盖单独运行时的回退。优先选择评分最低的计划，同分时依次比较复测中位数和资源代价。
5. 若预选结果偏离默认计划，父进程在销毁所有计划后，依次启动两个新的 Python 进程。在独立缓存中分别重建默认计划和预选结果，再次读取 ELF、校验精度和计时。只有后者的独立评分 fresh_us 严格更低时才发布替代配置。若新进程执行失败、计划描述发生变化或无法重现候选，终止搜索，不发布重放参数。该复核不计入候选预算。部署时仍应在应用的真实流和缓冲区分配条件下检查性能。

## 审计与重放

`axes-*.json` 保存轴身份、候选和选择。`trials.jsonl` 逐项保存资源、精度与预跑结果。`shortlist.json` 保存复核前的数据。`report.json` 包含决赛逐轮样本、最终胜者编号和可直接传递给子进程的 `replay` 环境变量。若触发新进程复核，provisional_winner 保留原优胜者编号，fresh-*/ 子目录中的报告保存各次重测细节。可在原生验收程序启动前读取并传入。

```python
import json
import os
import subprocess
from pathlib import Path

report = json.loads((Path(os.environ["OUT"]) / "report.json").read_text())
subprocess.run(command, env={**os.environ, **report["replay"]}, check=True)
```

其中 `command` 为使用相同库与变换请求的验收命令参数列表。部署时仅对该请求应用环境映射。轴键绑定设备能力指纹、编译器版本、生成器摘要、模式和完整轴描述。新请求未命中时使用解析配置。命中但不在当前合法候选中的配置会报错。可设置 `FLAGFFT_V2_AXIS_LOG` 指向新文件，在新进程中对照轴键和 selected 字段检查实际命中。全局布局开关会作用于该进程中所有适用的二维变换。

默认解析配置可能胜出，此时 `FLAGFFT_V2_OPT_AXIS_CONFIGS` 为 `{}`。没有有效候选时工具退出失败，不会写出优胜方案。
