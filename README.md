# TritonX

TritonX 是一个 Triton 插件，用于把真实应用中的算子调用转化为可独立运行的测试用例。先在模型服务等真实场景中采集有代表性的输入，再把待测算子和采集文件带入独立脚本，就能在原应用之外搭建算子测试环境。

在这个环境里，开发者可以用同一批 case 离线回放和调试算子，修改实现后再用 benchmark 和 profiling 比较优化前后的性能。每次修改都能在相同的输入条件下验证，便于围绕单个算子反复迭代。

- `dump_inputs` 在函数执行前采集参数，支持按输入签名去重和按调用序号采样。
- `replay_inputs` 从 `.pt` 文件恢复参数，在指定设备上回放单个或全部 case，也可以保存算子原地写入的输出。
- 同一批采集文件可以用于 GPU benchmark、CSV 报告和 profiling。benchmark 可以通过回调加入算力和带宽指标。

## 快速安装

```bash
git clone https://github.com/alexshuang/tritonx.git
cd tritonx
python -m pip install .
```

## 用 `dump_inputs` 采集输入

将下列 CPU 示例按顺序放进项目根目录的 `demo.py`，运行 `python demo.py`。示例使用 `TRITON_DUMP_DIR` 指定采集目录。省略这个变量时，TritonX 使用 Triton 的默认 dump 目录。

```python
import os
from pathlib import Path

import torch

from tritonx import dump_inputs, get_dump_output_dir, replay_inputs

dump_dir = Path("tritonx-dumps").resolve()
os.environ["TRITON_DUMP_DIR"] = str(dump_dir)


@dump_inputs
def add_bias(x, bias=2):
    return x + bias


add_bias(torch.arange(4, dtype=torch.int32))
add_bias(torch.arange(4, dtype=torch.int32) + 10, bias=2)
add_bias(torch.arange(6, dtype=torch.int32), bias=3)

print(dump_dir / "inputs")
```

在空目录中运行后会得到两个 `inputs/add_bias-<hash>.pt` 文件。默认签名包含绑定后的实参和默认值，张量按 shape 和 dtype 计算签名。前两次调用的签名相同，文件保留第一次采集的输入。第三次调用生成新的 case。

在实际项目中，把装饰器加在发起 Triton kernel 的 Python 函数上。回放会按参数名传入保存的值，因此请使用可按关键字传递的参数。

| 选项 | 用途 |
| --- | --- |
| `do_not_hash=("request_index",)` | 将指定的函数参数排除在签名之外，同时把它的值保存在文件中。 |
| `overwrite=True` | 允许采集时覆盖同一签名对应的文件。 |
| `move_tensor_to_cpu=True` | 默认值。以张量形式写入文件的数据会先移到 CPU。 |
| `compress_all=True` | 默认值。压缩元素全相同的非浮点张量，以及一维布尔掩码。 |
| 调用时传 `dump=False` | 直接执行函数，跳过采集和计数。 |

浮点张量记录 shape、dtype 和随机种子，回放时用种子生成新值。`compress_all=False` 时也沿用这条规则。需要逐元素复现原始浮点输入时，应另外保存原始张量。

### 按调用序号采样

如果只需要采集一部分输入，可以用 `sampling="power_of_2"`。以每个输出 token 调用一次的 decode attention 为例，生成 `num_output_tokens` 个 token 就会调用算子 `num_output_tokens` 次。如果各步只有 KV 长度变化，逐步 dump 会反复保存其他形状相同的输入，增加采集耗时。采集第 1、2、4、8、16 等次调用，就能保留一组从短到长的代表性 KV 长度。

每个被装饰的函数在当前进程内从 1 计数。每次允许采集的调用都推进计数，包括签名缓存命中。

```python
@dump_inputs(sampling="power_of_2")
def decode_length(kv):
    return kv.shape[0]


for step in range(1, 1025):
    decode_length(torch.empty(step, dtype=torch.float32))

sampled_runner = replay_inputs(decode_length, device="cpu")
sampled_lengths = sorted(case["result"] for case in sampled_runner.replay_all())
print(sampled_lengths)
# [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
```

从空目录开始时，1024 次调用都会执行，采集目录中会留下 11 个 case。

## 用 `replay_inputs` 回放

接着在同一个脚本中运行下面的代码。批量回放返回每个 case 的文件路径和函数返回值。单个回放使用文件名中连字符之后的完整哈希。

```python
runner = replay_inputs(add_bias, device="cpu")
cases = sorted(runner.replay_all(), key=lambda case: case["result"].numel())

for case in cases:
    print(case["result"].tolist())
# [2, 3, 4, 5]
# [3, 4, 5, 6, 7, 8]

case_hash = Path(cases[0]["file"]).stem.rsplit("-", 1)[1]
print(runner.replay(case_hash).tolist())  # [2, 3, 4, 5]
```

采集和回放也可以分进程执行。回放脚本使用同一个 `TRITON_DUMP_DIR`，导入同名且能接受已保存参数的函数，然后用 `replay_inputs` 包装它。CPU 示例显式使用 `device="cpu"`，默认回放设备为 `cuda`。

### 保存原地写入的输出

当算子把结果写进参数 `out` 时，`cache_results("out")` 会回放所有 case，并把执行后的 `out` 保存成 CPU 张量。输出文件位于 `outputs/`，与对应的输入文件同名。

```python
@dump_inputs
def add_into(x, out, bias=2):
    out.copy_(x + bias)


add_into(torch.arange(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))

output_runner = replay_inputs(add_into, device="cpu")
(output_case,) = output_runner.cache_results("out")
output_path = Path(get_dump_output_dir()) / Path(output_case["file"]).name
print(output_path)
```

### 从采集文件运行 GPU benchmark 和 profiling

在装有适配目标 GPU 的 PyTorch 和 Triton 的环境中，使用相同的采集目录。运行 benchmark 前还需安装 `pandas`。

```python
gpu_runner = replay_inputs(add_bias, device="cuda")
gpu_runner.benchmark(save_path="bench-results", pt_manifest=case_hash)
gpu_runner.profile(hash_prefix=case_hash, backend="torch")
```

benchmark 将所选 case 的延迟写入 `bench-results/add_bias.csv`。省略 `pt_manifest` 时使用当前函数的全部 case，也可以直接传入完整哈希，或用逗号分隔多个哈希。Torch profiling 将 JSON trace 写入采集目录下的 `trace/`。

#### 用清单文件选择多个 case

在运行 benchmark 的目录创建 `cases.txt`，每行写一个要回放的 `.pt` 文件路径。用实际采集生成的文件名替换示例中的文件名。相对路径以 `TRITON_DUMP_DIR/inputs` 为基准，也可以直接写绝对路径。

```text
add_bias-dbf05a94de23.pt
add_bias-104e3924768c.pt
```

将 `cases.txt` 传给 `pt_manifest`，benchmark 就会使用清单中的两个 case。

```python
gpu_runner.benchmark(save_path="bench-results", pt_manifest="cases.txt")
```

## 运行单元测试

```bash
python -m unittest discover -s tests -v
```
