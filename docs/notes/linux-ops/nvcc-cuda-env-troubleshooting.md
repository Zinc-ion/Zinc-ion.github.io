---
title: "CUDA Toolkit / nvcc 缺失排查与 conda + uv 环境配置实践"
date: 2025-09-25
summary: "记录实验室服务器 nvcc 命令缺失、虚拟环境编译 flash-attn 报错排查，以及在同一项目中结合 conda 与 uv 加速依赖管理的实践。"
tags:
  - "CUDA"
  - "nvcc"
  - "conda"
  - "uv"
  - "环境配置"
featured: false
order: 7
---
# CUDA Toolkit / nvcc 缺失排查与 conda + uv 环境配置实践

起因是pytorch直接自动安装成无gpu版本，pip安装flash-attn失败

服务器nvidia-smi查看驱动信息正常显示

## `nvcc --version` 检查 CUDA 编译器失败

```Bash
$ nvcc --version
Command 'nvcc' not found, but can be installed with:
sudo apt install nvidia-cuda-toolkit
```

### 对比检查 `/usr/local/cuda-*` 目录内容

- **目标服务器 `/usr/local/cuda-12.8`**（缺失 `bin/` 与 `nvcc` 编译器，仅残存部分库与头文件）：

```Plain Text
/usr/local/cuda-12.8/
├── DOCS
├── EULA.txt
├── include/
├── lib64/
└── targets/        # 缺少 bin/nvcc
```

- **正常机器（云主机 4090 环境）`/usr/local/cuda-12.8` 目录参考**：

![正常 CUDA 12.8 目录结构参考](/images/nvcc-cuda-env-troubleshooting/img-3.png)

- **对比另一台正常环境 `/usr/local/cuda-12.6`**（完整包含 `bin/nvcc`、`include/`、`lib64/`、`nvvm/` 等开发组件）：

```Plain Text
/usr/local/cuda-12.6/
├── bin/            # 包含 nvcc 编译器
├── include/
├── lib64/
├── nvvm/
└── targets/
```

由此确认是系统级 CUDA Toolkit 安装不完整导致缺少 `bin/nvcc`。


## base环境能运行，创建新虚拟环境不能运行

base环境创建检测脚本，运行显示：

```YAML
pytorch-version: 2.6.0+cu126
cuda-available: True
cuda-version: 12.6
cudnn-version: 90501
gpu-name: NVIDIA A100-PCIE-40GB
gpu-count: 2
current-gpu: 0
gpu-tensor: tensor([[0.3783, 0.4125, 0.6398],
        [0.8753, 0.1559, 0.1952],
        [0.1629, 0.1074, 0.5465],
        [0.4348, 0.0126, 0.1225],
        [0.3626, 0.5532, 0.2445]], device='cuda:0')
```


`base` 环境中的 PyTorch 属于**自带 CUDA 运行库（Runtime）的预编译包**，不依赖系统路径下的 CUDA 安装；而新建环境时，部分安装方式因找不到系统级 CUDA **开发工具包（Toolkit / `nvcc`）** 而回退或报错。下面拆解背后的原因与排查闭环。

---

#### 为什么 PyTorch 显示 CUDA 12.6，而系统路径是 CUDA 12.8？

核心原因在于：**PyTorch 使用的是 Conda 环境内部自带的 CUDA 运行库，而不是系统 `/usr/local/` 目录下的版本。**

- **版本号标识 `2.6.0+cu126`**：`+cu126` 表示该 PyTorch 包面向 CUDA 12.6 编译，并将运行所需的 CUDA 12.6 核心库一并打包；
- **现代打包机制**：无论是 `conda` 还是 `pip` 官方 wheel，都会将运行时依赖的 `libcudart.so` 等库随包安装至独立虚拟环境；
- **运行时隔离**：在 `base` 环境中执行 Python 脚本时，PyTorch 直接加载自带的 CUDA 12.6 运行库，只要求宿主机具备足够新的 **NVIDIA 驱动**即可，与 `/usr/local/cuda-12.8` 无关。

因此需严格区分三个“CUDA 版本”概念：

1. **NVIDIA 驱动版本**：由 `nvidia-smi` 查看，最底层，负责与 GPU 硬件通信；
2. **PyTorch 自带 CUDA 运行库版本（12.6）**：PyTorch 实际运行所依赖的版本，由安装包决定；
3. **系统级 CUDA Toolkit 版本（12.8）**：位于 `/usr/local/cuda-12.8`，若缺失 `bin/nvcc` 则无法承担源码编译任务。

---

#### 为什么 Base 环境能用 GPU，而新环境默认不行？

这源于“运行时（Runtime）”与“开发工具包（Toolkit）”的区别：

- **Base 环境（可用）**：已预装自带 CUDA 运行库的 `torch-2.6.0+cu126`，执行推理/训练脚本仅依赖 NVIDIA 驱动 + 自带运行库；
- **新建环境（回退 CPU 版）**：若在全新 Conda 环境中直接执行不带 CUDA 源声明的安装命令，自动检测逻辑会探测系统级 CUDA 工具链；在缺少 `bin/nvcc` 时容易误判为无 GPU 环境，进而安装了 CPU 版 PyTorch，导致 `torch.cuda.is_available()` 返回 `False`。

---

#### 解决方案：在新环境中显式指定 GPU 版 PyTorch

绕过自动探测，通过官方渠道**显式声明 CUDA 版本**：

1. **创建并激活虚拟环境**：

```Bash
conda create -n my_llm_env python=3.10
conda activate my_llm_env
```

2. **使用 Conda 显式安装（以 CUDA 12.1 为例）**：

```Bash
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

其中 `pytorch-cuda=12.1` 会强制拉取对应版本的 PyTorch 及其配套 CUDA 运行库。

3. **或使用 Pip 指定官方 CUDA Wheel 仓库**：

```Bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

`--index-url https://download.pytorch.org/whl/cu121` 直接指向 PyTorch 官方预编译的 `+cu121` wheel 仓库，同样自带运行时动态库。

---

## 使用自带 CUDA 的 PyTorch 后，能否直接 `pip install flash-attn`？

结论是：**大概率仍然不能。** 原因在于 `flash-attn` 等扩展依赖的不是运行时，而是完整的编译工具链：

1. **CUDA 运行时（Runtime）**：仅用于执行**已编译完成**的 CUDA 程序，由 `torch+cu121` 自带；
2. **CUDA 开发工具包（Toolkit）**：用于**编译**新的 `.cu` 源码，核心包含 `nvcc` 编译器与 `.h` 头文件，必须由系统级（或 Conda `cuda-toolkit`）完整安装提供。

执行 `pip install flash-attn`（在无匹配预编译 wheel 时）会拉取源码、启动本机 C++/CUDA 编译流程并调用 `nvcc` 编译内核；若系统缺失 `nvcc`，依然会编译失败。

类比来说：自带 CUDA 的 PyTorch 相当于**游戏机（运行时）**，而源码编译 `flash-attn` 还需要系统里的**开发套件（`nvcc` Toolkit）**。

#### 彻底解决方案

1. **安装完整 CUDA Toolkit**（系统级联系管理员安装，或无 root 权限时在 Conda 环境中通过 `conda install nvidia/label/cuda-12.x.x::cuda-toolkit` 安装完整 `nvcc` 与头文件；若 `nvidia-smi` 已正常，无需重装驱动）；
2. **配置环境变量**（写入 `~/.bashrc` 并 `source ~/.bashrc`）：

```Bash
export PATH=/usr/local/cuda-12.1/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH
```

3. **验证**：新开终端运行 `nvcc --version`，正常输出版本号后再执行 `pip install flash-attn`。

## 最终解决方案：

### **conda安装使用带有cu126的pytorch（默认环境装的就是cu126）**

### **涉及到编译算子的包就conda安装一个cuda toolkit**


如果不需要自己编译算子，也不用 mmcv、deepspeed 这类需要源码编译扩展的包，直接安装带 `cu126` 运行时的 PyTorch 即可，它会自动加载自带的 CUDA 运行库而不依赖系统目录。若涉及算子编译，则在 Conda 环境中单独安装对应版本的 `cuda-toolkit` 即可。

安装 PyTorch 时若不显式指定 `--index-url`，`pip` 会默认从 PyPI 拉取纯 CPU 版本，导致 `torch.cuda.is_available()` 始终返回 `False`。

#### 重装 GPU 版 PyTorch 的标准步骤

1. **卸载误装的 CPU 版本**：

```bash
pip uninstall torch torchvision torchaudio -y
```

2. **显式指定 CUDA 12.6 官方 wheel 仓库重新安装**：

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

::: tip `pip uninstall` 常用参数速查
- `-y`：跳过 `Proceed (y/n)?` 交互确认，适合脚本自动化清理。
- `-r <文件名>`：从依赖列表文件批量卸载（如 `pip uninstall -r packages_to_remove.txt -y`）。
:::


查看conda中可用的cuda版本：

```Bash
conda search cudatoolkit --info
# 查看所有列出来的cudatoolkit的详细信息，包括版本号version，文件网址url，依赖项dependencies。
# 直接conda install cudatoolkit，通常下载安装包的速度很慢，当换源都不好使的时候，因而可以用上面给出的文件网址url来用下载工具去下载这个包，再去本地安装
# 依赖项dependencies：想要使用cudatoolkit，还需要安装什么才可以使用。
```

显示不全可以去掉 --info


## 虚拟环境内隔离安装完整 CUDA Toolkit（解决 `nvcc` 识别问题）

旧版 `cudatoolkit`（如 11.8）仅包含运行库子集、不含 `nvcc`，导致安装 `flash-attn` 时仍去搜索宿主机路径。改用 NVIDIA 官方 channel 提供的 `cuda-toolkit` 元包即可在虚拟环境内安装完整工具链：

- NVIDIA Conda 包页面：https://anaconda.org/nvidia/cuda-toolkit
- NVIDIA 官方 Conda 安装文档：https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#conda-installation
- 参考教程（多虚拟环境隔离不同 CUDA 版本与 `nvcc -V`）：https://jishuzhan.net/article/1827546412095639553


### 在虚拟环境安装 CUDA 12.6（含 `nvcc`）

```bash
conda install nvidia/label/cuda-12.6.0::cuda-toolkit
```


## 显卡 --> driver --> cuda（`nvcc -V`） --> cudnn & pytorch对应版本关系

1.显卡型号 --决定--> driver版本

> [nvidia显卡驱动下载网址](https://www.nvidia.cn/geforce/drivers/) （不太全，但能找到常用的显卡驱动）  
> 在这里搜索显卡的型号，可以看到能用的显卡驱动版本并可以下载驱动  
> [nvidia显卡驱动下载网址Ⅱ](https://www.nvidia.com/Download/index.aspx?lang=en-us)（更全）

2.driver版本 --决定--> cuda(nvcc -V)版本

> [cuda和driver版本对应表](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) （不提供下载）  
> [历代版本cuda下载地址](https://developer.nvidia.com/cuda-toolkit-archive)

3.cuda版本决定 --> cudnn版本

> [cuda和cudnn版本对应表](https://developer.nvidia.com/rdp/cudnn-archive)  
> （点击即可下载对应版本的cudnn）

4.linux版本 & cuda（`nvcc -V`）版本 --决定--> pytorch型号和版本

> [pytorch 和 linux与cuda（](https://pytorch.org/get-started/locally/)[`nvcc -V`](https://pytorch.org/get-started/locally/)[）对应表](https://pytorch.org/get-started/locally/)（提供下载）

5.pytorch型号和版本 --决定--> python的版本

> [pytorch和python版本对应表](https://github.com/pytorch/vision#installation)


### 什么是cuDNN：

NVIDIA® CUDA® Deep Neural Network library (cuDNN) is a GPU-accelerated library of primitives for deep neural networks. cuDNN provides highly tuned implementations for standard routines, such as forward and backward convolution, attention, matmul, pooling, and normalization.

NVIDIA® CUDA® 深度神经网络库（cuDNN）是一个 GPU 加速的深度神经网络基元库。cuDNN 为标准程序提供了高度优化的实现，例如前向和反向卷积、注意力机制、矩阵乘法、池化和归一化。


cuda和cudnn对照：


![图 5](/images/nvcc-cuda-env-troubleshooting/img-5.png)

CUDA Toolkit不包含cuDNN。

CUDA Toolkit 是一个更底层的工具包，其中的库针对更基础的运算，例如线性代数（cuBLAS：加速矩阵和向量运算）、信号分析（**cuFFT**：用于执行快速傅里叶变换）。参考扩展阅读：

- [CUDA 相关 | CUDA Toolkit 都包含什么？ - 知乎](https://zhuanlan.zhihu.com/p/665550877)

cuDNN 是专门为深度学习运算设计的库，构建于 CUDA Toolkit 之上。

通常只有在以下两种情况下才需要直接使用底层 CUDA 编程：

1. 实现自定义层（custom layer）：深度学习模型需要标准库未覆盖的自定义算子；
2. 算子融合优化：将多个标准层合并为单个 kernel 以减少显存读写、提高执行效率。

对于普通深度学习应用开发，通常由框架自动调用 cuDNN 即可。


## ARM（aarch64）服务器编译 `flash-attn` 排坑记录

在 ARM64（aarch64-sbsa）服务器上装配环境时，需确认两件事：

1. **PyTorch 版本匹配**：安装适配 ARM + CUDA 12.6 的官方 wheel：

```bash
pip install -U torch==2.6.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

2. **验证 Conda 安装的 `cuda-toolkit` 确实为 ARM 原生版本**

执行 `conda install nvidia/label/cuda-12.6.0::cuda-toolkit` 后，可从三方面确认安装完整且架构匹配：

- **命令与包类型**：通过 `nvidia/label/cuda-12.6.0` 安装的 `cuda-toolkit` 是完整的开发元包（包含 `nvcc` 编译器、头文件及 `cudart`/`cublas` 等库），不同于仅含运行时的旧 `cudatoolkit`。
- **ARM64 架构确认**：NVIDIA 官方 Conda channel 原生支持 `linux-aarch64`（SBSA 服务器）。安装完成后可执行 `file $(which nvcc)`，输出 `ELF 64-bit LSB executable, ARM aarch64` 即确认无误。
- **环境隔离生效**：虚拟环境内的 `nvcc -V` 独立生效，不会干扰宿主机 `/usr/local/cuda-12.8` 的残缺安装。

### `pip install flash-attn` 卡死排查与 `--no-build-isolation`

源码编译 `flash-attn` 时若未添加 `--no-build-isolation`，`pip` 会先创建临时隔离构建环境并重复拉取 `torch`、`ninja` 等依赖；在高核数或内存吃紧的 ARM 服务器上，默认不限制并行编译任务数极易耗尽 RAM 引发系统假死。

正确的源码编译命令如下：

```bash
# 限制并行编译作业数防止 OOM，并复用当前环境已安装的 torch / ninja / nvcc
export MAX_JOBS=4
pip install flash-attn --no-build-isolation
```

编译期间建议用 `htop` / `free -h` 监控内存占用；如单机内存仍然偏紧，可先调小 `MAX_JOBS` 或在高配同架构机器上编译出 `.whl` 后迁移安装。

---

## **引言**

在学术科研和工程领域，Python 的环境和依赖管理对项目的成功和可重复性至关重要。Anaconda 和 uv 是两种广受欢迎的工具，它们在功能和适用场景上各有千秋。Anaconda 以其强大的环境管理和对复杂依赖的支持而闻名，而 uv 则以惊人的安装速度和简洁的工作流受到关注。本文将详细对比这两者，探讨它们在学术科研和工程领域的适用性，并展示如何在同一项目中结合使用，以优化工作效率。

### **Anaconda 简介**

Anaconda 是一个综合性的 Python 和 R 发行版，内置了大量科学计算和数据科学相关的包，如 NumPy、SciPy 和 Pandas。它配备了 conda，一个功能强大的包和环境管理工具，能够处理复杂的系统级依赖（如 CUDA、MKL、HDF5）。Anaconda 还提供图形界面 Anaconda Navigator，使其对初学者非常友好。

#### **Anaconda 的核心优势**

- **环境管理**：支持创建隔离的环境，确保不同项目之间的依赖互不干扰。
- **包管理**：从 Anaconda 云、conda-forge 或 PyPI 安装包，支持跨平台预编译包。
- **系统依赖支持**：轻松安装和管理非 Python 依赖，如 GPU 加速库或数值计算库。
- **用户友好**：图形界面和命令行结合，适合各种用户。

Anaconda 在学术研究中尤其受欢迎，例如在机器学习、数据分析和科学计算领域，因为它能确保环境的可重复性和跨平台兼容性。

### **uv 简介**

uv 是一个新兴的 Python 包管理器，由 Astral 开发，用 Rust 编写，旨在替代传统的 pip 和 virtualenv。uv 的最大亮点是其速度，安装 Python 包的速度比 pip 快 10 到 100 倍。它主要从 PyPI 获取包，支持项目特定的虚拟环境管理，适合快速开发和迭代。

#### **uv 的核心优势**

- **极致速度**：依赖解析和安装速度远超传统工具，显著提升开发效率。
- **虚拟环境管理**：自动创建和管理项目特定的虚拟环境，简化工作流。
- **兼容性**：通过 **`uv pip`** 接口与现有 pip 工作流无缝衔接。
- **项目管理**：支持类似 Poetry 的项目依赖管理，适合现代 Python 开发。

uv 在工程项目中表现出色，尤其是在需要频繁调整依赖或快速搭建环境的场景中。

### **详细对比**

以下是 Anaconda 和 uv 在关键特性上的详细对比：

| 特性 | Anaconda (`conda`) | `uv` |
| --- | --- | --- |
| 类型 | 发行版 + 包/环境管理器 | Python 包管理器 |
| 包来源 | Anaconda 云、`conda-forge`、PyPI | 主要 PyPI |
| 环境管理 | 支持全局和项目环境，适合复杂依赖 | 项目特定虚拟环境，位于项目目录 |
| 速度 | 安装复杂包较慢，尤其涉及编译 | 安装 Python 包快 10–100 倍 |
| 系统依赖 | 支持（如 CUDA、MKL、HDF5），提供预编译包 | 不直接支持，需依赖其他工具 |
| 易用性 | 提供图形界面，适合新手 | 命令行工具，适合有经验用户 |
| 适用场景 | 科学计算、机器学习，需复杂依赖的项目 | 纯 Python 项目，追求安装速度 |

#### **学术科研中的适用性**

在学术科研领域，可重复性和跨平台兼容性是关键。Anaconda 的 conda 管理器因其对非 Python 依赖的支持而广受青睐。例如，安装 TensorFlow 时，conda 能自动处理 CUDA 和 cuDNN 等 GPU 相关依赖，避免手动编译的麻烦。此外，conda-forge 社区提供了丰富的科学计算包，确保研究人员能快速搭建环境。

uv 则在纯 Python 项目中表现出色。例如，在数据分析项目中，快速安装 Pandas 或 Scikit-learn 可以显著缩短开发时间。然而，uv 目前不直接支持系统级依赖，这在需要 GPU 加速的机器学习项目中可能是一个限制。

#### **工程领域中的适用性**

在工程领域，开发速度和效率至关重要。uv 的快速安装和项目管理功能使其在持续集成和快速原型开发中占优。例如，在 Web 开发或 API 开发中，uv 可以快速安装 FastAPI 或 Requests 等包，加速迭代。

Anaconda 则更适合需要复杂依赖的工程项目。例如，在嵌入式系统或高性能计算中，conda 能确保所有依赖（包括 C 库）正确安装和配置。

### **是否可以在同一项目中同时使用**

Anaconda 和 uv 可以在同一项目中结合使用，以发挥各自优势。一种常见的工作流程是：

- **用 conda 管理环境和系统依赖**：创建隔离环境并安装如 CUDA 或 OpenCV 的系统级包。
- **用 uv 安装 Python 包**：在 conda 环境中使用 uv 快速安装纯 Python 包。

这种混合工作流特别适合数据科学家和机器学习工程师，他们需要在复杂依赖和快速开发之间找到平衡。

### **如何搭配：具体步骤与代码示例**

以下是在同一项目中结合 Anaconda 和 uv 的详细步骤：

1. **安装 Miniconda**：从 [Anaconda 官网](https://www.anaconda.com/products/distribution) 下载并安装 Miniconda，占用空间较小，适合轻量使用。
2. **创建 conda 环境**（创建一个名为 `myenv`、Python 3.11 的环境）：

```bash
conda create -n myenv python=3.11
```

3. **激活环境**：

```bash
conda activate myenv
```

4. **安装 uv**：

```bash
pip install uv
```

5. **使用 uv 安装 Python 包**（通过 `uv pip` 接口快速安装数据科学常用包）：

```bash
uv pip install numpy pandas matplotlib
```

6. **处理 `requirements.txt` 文件**（使用 `uv` 编译并同步依赖列表）：

```bash
uv pip compile requirements.in -o requirements.txt
uv pip sync requirements.txt
```

#### **最佳实践**

- **明确分工**：conda 负责环境创建和系统依赖（如 CUDA、FFMPEG），uv 负责纯 Python 包（如 Pandas、Requests）。
- **检查版本冲突**：运行 **`conda list`** 和 **`pip list`** 检查包版本一致性。如有冲突，可用 **`uv pip install package==version`** 指定版本。
- **记录依赖**：用以下命令保存环境状态：

```Bash
conda env export > environment.yml
uv pip freeze > requirements.txt
```

- 重建环境时，可用 **`conda env create -f environment.yml`** 和 **`uv pip sync requirements.txt`**。
- **定期更新 uv**：运行 `pip install --upgrade uv` 确保使用最新版本，以获得性能改进与问题修复。

#### **注意事项**

- **版本冲突**：由于 conda 和 uv 从不同来源（conda-forge vs. PyPI）获取包，可能存在版本差异。建议优先用 conda 安装系统依赖，用 uv 安装纯 Python 包。
- **uv 的局限性**：uv 当前不支持直接管理 conda 环境或 conda-forge 包，需依赖 conda 处理非 PyPI 包。
- **测试稳定性**：uv 是较新的工具，生产环境使用前建议在测试环境中验证。

### **学术科研与工程领域的实际应用**

#### **学术科研场景**

假设一位研究人员正在开发一个机器学习项目，需要 TensorFlow（带 GPU 支持）和 Pandas。可以用 conda 安装 TensorFlow 和 CUDA：

```Bash
conda create -n ml_project python=3.11 tensorflow-gpu
conda activate ml_project
```

然后用 uv 快速安装其他 Python 包：

```Bash
pip install uv
uv pip install pandas scikit-learn
```

这种方式确保 GPU 依赖正确配置，同时加速 Python 包安装。

#### **工程场景**

在 Web 开发项目中，工程师可能需要快速搭建 FastAPI 环境：

```Bash
conda create -n web_project python=3.11
conda activate web_project
pip install uv
uv pip install fastapi uvicorn
```

uv 的快速安装能显著缩短 CI/CD 管道的构建时间。

### **结论**

Anaconda 和 uv 各有优势：Anaconda 适合需要复杂系统依赖和二进制科学计算包的项目，uv 则凭借极速的 Python 包解析与安装显著提升开发效率。 在学术科研和工程领域，通过结合两者的优势——conda 的环境管理和 uv 的快速包安装——用户可以优化工作流，提高效率和可重复性。无论是需要 GPU 加速的机器学习项目，还是快速迭代的 Web 开发，混合使用 Anaconda 和 uv 都能提供灵活高效的解决方案。

建议读者尝试在 conda 环境中使用 uv，体验其速度提升，并参考 [uv 文档](https://docs.astral.sh/uv/) 和 [Anaconda 文档](https://docs.anaconda.com/) 深入学习。

### **关键引文**

- [uv 官方文档](https://docs.astral.sh/uv/)
- [Anaconda 官方文档](https://docs.anaconda.com/)
- [Using UV and Conda Together Effectively](https://medium.com/%40datagumshoe/using-uv-and-conda-together-effectively-a-fast-flexible-workflow-d046aff622f0)
- [Python UV: The Ultimate Guide to the Fastest Python Package Manager](https://www.datacamp.com/tutorial/python-uv)
- [Managing Python Projects With uv: An All-in-One Solution](https://realpython.com/python-uv/)
