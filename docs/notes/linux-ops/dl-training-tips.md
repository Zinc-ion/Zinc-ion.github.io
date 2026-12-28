---
title: "深度学习远程训练实用技巧：后台托管、显存残留清理与环境速查"
date: 2025-11-26
summary: "总结远程跑实验时的 pip 换源、nohup/screen 后台托管、终止进程后 GPU 显存仍被占用的清理方法以及常见显存排查命令。"
tags:
  - "深度学习"
  - "Linux"
  - "GPU显存"
  - "训练技巧"
featured: false
order: 8
---
# 深度学习远程训练实用技巧：后台托管、显存残留清理与环境速查

## 0. pip 换源

参考：[Python 修改 pip 源为国内源 - 博客园](https://www.cnblogs.com/137point5/p/15000954.html)

### 1. 临时换源

```bash
# 清华源
pip install markdown -i https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里源
pip install markdown -i https://mirrors.aliyun.com/pypi/simple/

# 腾讯源
pip install markdown -i http://mirrors.cloud.tencent.com/pypi/simple

# 豆瓣源
pip install markdown -i http://pypi.douban.com/simple/
```

### 2. 永久换源

```bash
# 阿里源
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

# 清华源
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 腾讯源
pip config set global.index-url http://mirrors.cloud.tencent.com/pypi/simple

# 换回默认源
pip config unset global.index-url
```

## 1. 后台运行

### 使用 `nohup`

`nohup` 全称为 no hang up（不挂起），配合输出重定向即可将训练任务托管到后台运行：

```bash
nohup python pretrain.py > train.log 2>&1 &
```

这样任务会在后台持续运行，并将标准输出与标准错误写入日志文件。

注意：后台非交互运行无法手动输入 Weights & Biases API Key，建议提前通过环境变量注入（切勿硬编码进代码或提交至仓库）：

```bash
export WANDB_API_KEY="<YOUR_WANDB_API_KEY>"
```

代码中无需额外修改，`wandb` 会自动读取该环境变量。

### 更推荐使用 `screen` / `tmux`

长时间训练任务更推荐用终端复用器托管（如 `screen` 或 `tmux`，后者详细用法见 [远程训练必备：tmux 会话管理与 Linux 系统盘清理扩容](/notes/linux-ops/tmux-and-disk-cleanup)），断开 SSH 后仍可随时重连查看实时输出。

## 2. 有时终止进程后，显存仍然占用，应对方法

### 0. 若报错 `bash: fuser: command not found`

在 Ubuntu 上先安装 `psmisc`：

```bash
apt-get install psmisc
```

### 1. 查看当前 CUDA 所有进程

- **方法 1**：使用 `nvidia-smi`，查看当前可见的工作进程 PID。
- **方法 2**：使用 `fuser -v /dev/nvidia*`，查看所有占用设备句柄的进程 PID（包括 `nvidia-smi` 中已看不到但仍占着显存的僵尸/孤儿进程）。

### 2. 杀死进程

- **逐个关闭**：`kill -9 <PID>`，将占用 CUDA 的进程逐一终止。
- **批量释放**：`fuser -k /dev/nvidia*`，一行命令清理所有占用 GPU 设备的进程（多用户共享机器上慎用，避免误杀他人任务）。

## 3. 配置 `argparse`

![图 2](/images/dl-training-tips/img-2.png)

参考：[argparse 命令行选项、参数和子命令解析器 - 知乎](https://zhuanlan.zhihu.com/p/133285373)

`argparse` 是 Python 标准库推荐的命令行参数解析器。在可复现的训练脚本中，超参数应优先通过命令行或配置文件传入，而不是直接硬编码在源码中。

运行时直接通过 `--<参数名> <值>` 覆盖默认配置：

```bash
nohup python pretrain.py --epochs 2 --batch_size 84 --accumulation_steps 2 --learning_rate 5e-4 > train.log 2>&1 &
```

## 4. Linux 压缩与解压缩

常用 `zip` / `unzip` 命令示例：

```bash
# 递归压缩目录或文件
zip -r test.zip file

# 解压文件
unzip test.zip
```

其中 `-r` 表示递归处理子目录。

## 5. 显存占用相关

训练模型所需的显存不仅与模型参数规模有关，还与 `batch_size` 密切相关，主要来自三部分：

1. **前向传播中的中间激活值**
   - 每个 batch 中的样本都需要存储其在网络中各层的中间激活值；
   - 这些激活值用于反向传播计算梯度；
   - 激活值的内存占用与 `batch_size` 成正比。
2. **梯度存储**
   - 反向传播时需要计算并缓存参数梯度；
   - 中间计算过程中的梯度临时开销随批大小与模型结构增长。
3. **优化器状态**
   - 这部分内存与模型参数量有关，与 `batch_size` 无关；
   - 例如 Adam / AdamW 需要为每个可训练参数额外维护一阶矩与二阶矩状态。

总显存占用可以粗略估算为：

$$\text{总显存} \approx \text{模型参数} + \text{优化器状态} + \text{梯度} + \text{batch\_size} \times \text{单样本激活值}$$

常见显存优化手段：

1. 减小 `batch_size`；
2. 使用梯度累积（Gradient Accumulation）；
3. 使用混合精度训练（FP16 / BF16）；
4. 使用梯度检查点（Gradient Checkpointing），以重算时间换取显存空间。

### 训练过程中每个 batch 的显存生命周期

训练过程中显存使用是动态复用的，单个迭代步主要遵循以下流程：

- **前向传播时**：
  - 加载当前 batch 的输入数据；
  - 计算并临时保留当前计算图所需的各层中间激活值。
- **反向传播时**：
  - 基于保留的激活值计算并累积当前 batch 的参数梯度；
  - 随反向传播推进，不再需要的激活张量逐步释放。
- **参数更新后**：
  - 执行 `optimizer.step()` 完成参数更新；
  - 执行 `optimizer.zero_grad()` 清空当前梯度，释放对应显存，为下一个 batch 腾出空间。

> **补充说明**：
> - 使用**梯度累积**时，梯度会在多个 micro-batch 之间持续累加，直到达到累积步数并执行 `optimizer.step()` 与 `optimizer.zero_grad()` 后才清空；
> - 使用**梯度检查点**时，部分中间激活在前向阶段不常驻显存，而是在反向阶段按需重新前向计算；
> - 因此在 `nvidia-smi` 中观察到的显存周期性波动，本质上就是这套动态分配与缓存池复用机制的体现。

## 6. 实时查看服务器 GPU 情况

可以新开一个终端，使用 `watch` 持续刷新显卡状态：

```bash
watch -n 1 nvidia-smi
```

## 7. 在 `train_epoch` 循环训练部分显式切换训练模式

在进入训练循环前，务必调用 `model.train()`，确保 Dropout、BatchNorm 等层处于训练行为：

```python
model.train()  # 确保模型处于训练模式
```

![图 3](/images/dl-training-tips/img-3.png)

## 8. 模型下载

参考：[如何快速下载 Hugging Face 模型——全方法总结 - 知乎](https://zhuanlan.zhihu.com/p/663712983)

### 1. 更改为国内镜像

设置 `HF_ENDPOINT` 环境变量后，`huggingface-cli`、`snapshot_download`、`from_pretrained`、`hf_hub_download`、`timm.create_model` 等官方生态接口都会自动替换默认域名为镜像站，无需修改源码。

![图 4](/images/dl-training-tips/img-4.png)

- **Linux（写入 `~/.bashrc`）**：

```bash
export HF_ENDPOINT="https://hf-mirror.com"
echo 'export HF_ENDPOINT="https://hf-mirror.com"' >> ~/.bashrc
```

- **macOS（写入 `~/.zshrc`）**：

```bash
echo 'export HF_ENDPOINT="https://hf-mirror.com"' >> ~/.zshrc
```

- **Windows PowerShell**：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
# 写入 PowerShell Profile 实现永久生效
Add-Content -Path $PROFILE -Value '$env:HF_ENDPOINT = "https://hf-mirror.com"'
```

- **Python 脚本内设置**（须在 `import` Hugging Face 相关库之前执行）：

```python
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
```

#### 1.1 安装 `huggingface-cli` 依赖

```bash
pip install -U huggingface_hub
```

### 2. 使用官方 CLI 工具下载

![图 5](/images/dl-training-tips/img-5.png)

### 3. 常用下载命令

```bash
huggingface-cli download --resume-download <org>/<model-name> --local-dir <local-dir>
```

常用参数说明：

- `huggingface-cli`：Hugging Face 官方命令行工具；
- `download`：下载子命令；
- `--resume-download`：支持断点续传（`huggingface_hub >= v0.23.0` 已弃用该参数，现默认开启断点续传）；
- `--local-dir`：指定本地保存目录路径。

新版可直接简写为：

```bash
huggingface-cli download <org>/<model-name> --local-dir <local-dir>
```

### 4. Windows 与 Linux 设置环境变量的区别

`export` 是 Linux / macOS 的 shell 命令，在 Windows CMD 中需改用 `set`，在 PowerShell 中改用 `$env:VAR = "value"`。

另可参考：[AutoDL 服务器使用 Xshell 和 Xftp 进行文件和数据上传 - CSDN](https://blog.csdn.net/weixin_46524818/article/details/135982966)

## 9. 使用 FileZilla 传输文件

FileZilla 初始化界面窗口布局：

1. 工具栏
2. 快速连接栏
3. 消息日志：显示传输和连接相关的消息。
4. 本地窗格：显示本地文件和目录，即本地 PC 上的内容。
5. 服务器窗格：显示远程服务器上的文件和目录。
6. 传输队列：列出待传输和已传输的文件。

![图 6](/images/dl-training-tips/img-6.png)

### FileZilla 客户端连接到服务器

#### 1. 添加站点连接到服务器

(1) 点击「文件 -> 站点管理器」或使用快捷键打开站点管理器：

![图 7](/images/dl-training-tips/img-7.png)

(2) 添加新站点：

![图 8](/images/dl-training-tips/img-8.png)

(3) 连接成功：

![图 9](/images/dl-training-tips/img-9.png)

#### 2. 使用快速连接栏连接到服务器

在快速连接栏依次填写：

- **主机**：服务器地址
- **用户名**：服务器用户名
- **密码**：服务器密码
- **端口**：服务器监听端口（FTP 默认 `21`，SFTP 默认 `22`）

![图 10](/images/dl-training-tips/img-10.png)

服务器连接成功界面：

![图 11](/images/dl-training-tips/img-11.png)

### FileZilla 客户端的书签管理

书签管理可以实现本地目录和主机目录之间的同步浏览。

1. **添加书签**：点击「书签 -> 添加书签」

![图 12](/images/dl-training-tips/img-12.png)

2. **新建书签**：
   - 类型：选择「特定站点书签」
   - 名字：可用项目名命名便于识别
   - 本地目录：本地项目路径
   - 远程目录：服务器项目路径
   - 勾选「使用同步浏览」与「目录对比」

![图 13](/images/dl-training-tips/img-13.png)

![图 14](/images/dl-training-tips/img-14.png)

3. **添加成功**

![图 15](/images/dl-training-tips/img-15.png)

4. **书签的使用**：连接到远程主机后，可直接切换书签实现本地与远程目录同步浏览，避免繁琐的目录跳转。

![图 16](/images/dl-training-tips/img-16.png)

![图 17](/images/dl-training-tips/img-17.png)

### AutoDL 连接实践

安装后启动界面：

![图 18](/images/dl-training-tips/img-18.png)

复制云实例提供的 SSH 连接指令，例如：`ssh -p <PORT> root@<AUTODL_HOST>`，其中：

> - 用户名：`root`
> - HOST：`<AUTODL_HOST>`
> - 端口号：`<PORT>`

从「File -> Site Manager」打开配置弹窗，协议选择 **SFTP**：

![图 19](/images/dl-training-tips/img-19.png)

![图 20](/images/dl-training-tips/img-20.png)

连接成功后即可直接拖拉拽传输文件或文件夹。

## 10. 指定程序在第二张 A100 上运行

在 Linux 环境下指定单卡或多卡最标准的方式是在运行命令前设置 `CUDA_VISIBLE_DEVICES` 环境变量，控制进程可见的物理 GPU 列表。

**操作步骤：**

1. **清理 GPU**：运行前先用 `nvidia-smi` 和 `kill -9 <PID>` 确认目标卡上无残留进程。
2. **指定设备编号**：GPU 编号从 `0` 开始，第二张物理卡的编号为 `1`。

```bash
# 在第二张 GPU (ID=1) 上运行，加 -u 关闭 Python stdout 缓冲便于实时看日志
CUDA_VISIBLE_DEVICES=1 python -u main.py --node_id 1 > node_1_log.txt

# 同一张卡上启动第二个进程（视显存余量而定）
CUDA_VISIBLE_DEVICES=1 python main.py --node_id 2 > node_2_log.txt
```

**工作原理**：设置 `CUDA_VISIBLE_DEVICES=1` 后，该进程视角内只存在一块可见 GPU，且其逻辑编号被重新映射为 `0`。因此代码中 `torch.device("cuda:0")` 会自动落在第二张物理卡（物理 index 1）上，无需修改源码。
