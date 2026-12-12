<div align="center">

# AI Infra Study Notes

### 我的 AI Infra 学习笔记与代码实践

从张量和自动微分开始，记录 GPU 编程、模型训练、性能分析与推理引擎源码学习。

`PyTorch`　·　`CUDA`　·　`LLM Inference`

</div>

---

## 🧭 笔记路线

<div align="center">

**Tensor 与设备**　→　**Autograd 与模型**　→　**训练与性能分析**　→　**CUDA**　→　**推理引擎**

</div>

这里主要整理我在学习 AI Infra 时留下的笔记和小实验。每个脚本尽量对应一个具体概念，方便边读边运行、逐步验证。

## 📚 笔记索引

### PyTorch 基础

| 主题 | 相关文件 |
| --- | --- |
| Tensor、形状与数据类型 | [`basic-tensor.py`](./basic-tensor.py) · [`shaped-tensor.py`](./shaped-tensor.py) · [`dtype-setting.py`](./dtype-setting.py) |
| 自动微分与梯度 | [`basic-autograd.py`](./basic-autograd.py) · [`add-autograd.py`](./add-autograd.py) |
| Module、常用层与参数 | [`basic-nnmodel.py`](./basic-nnmodel.py) · [`commonly-used-layer.py`](./commonly-used-layer.py) · [`param-management.py`](./param-management.py) · [`two-mlp.py`](./two-mlp.py) |
| 设备与 GPU 计算 | [`device-management.py`](./device-management.py) · [`pytorchforgpu.py`](./pytorchforgpu.py) |

### 训练与性能分析

| 主题 | 相关文件 |
| --- | --- |
| MNIST MLP 训练 | [`minist-train.py`](./minist-train.py) |
| PyTorch Profiler | [`profiler-onestep.py`](./profiler-onestep.py) · [`profiler-test.py`](./profiler-test.py) |

### CUDA 与推理

| 主题 | 相关内容 |
| --- | --- |
| CUDA Kernel | [`cuda/vec_add.cu`](./cuda/vec_add.cu) |
| LLM 推理引擎源码阅读 | [`nano-vllm/`](./nano-vllm/) · [项目说明](./nano-vllm/README.md) |

## 🚀 运行示例

安装与你的 CPU 或 CUDA 环境匹配的 PyTorch 后，可以从基础脚本开始：

```bash
python basic-tensor.py
python basic-autograd.py
```

运行 MNIST 训练示例需要 `torchvision`。脚本首次运行会下载数据，训练完成后会在项目根目录保存模型检查点：

```bash
python minist-train.py
```

GPU 和 CUDA 示例需要可用的 NVIDIA GPU 及匹配的 PyTorch/CUDA 环境。`nano-vllm` 的依赖和运行方式见其目录中的项目说明。

## 🗂️ 目录一览

```text
.
├── cuda/           # CUDA 示例
├── data/           # MNIST 数据
├── nano-vllm/      # 推理引擎源码
└── *.py            # PyTorch 学习与实验脚本
```

想阅读系统化的章节内容，可以继续查看 [AIInfraGuide](./AIinfraguide/README.md)。
