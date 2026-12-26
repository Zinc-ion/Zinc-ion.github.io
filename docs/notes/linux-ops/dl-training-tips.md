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

无法复制加载中的内容

## 0.pip 换源

    [Python 修改 pip 源为国内源 - 点点米饭 - 博客园](https://www.cnblogs.com/137point5/p/15000954.html)

    1.临时换源：

        #清华源pip install markdown -i https://pypi.tuna.tsinghua.edu.cn/simple#

        阿里源pip install markdown -i https://mirrors.aliyun.com/pypi/simple/

        \# 腾讯源pip install markdown -i http://mirrors.cloud.tencent.com/pypi/simple

        \# 豆瓣源pip install markdown -i http://pypi.douban.com/simple/

    2.永久换源：

        \# 阿里源pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

        \# 清华源pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

        \# 腾讯源pip config set global.index-url http://mirrors.cloud.tencent.com/pypi/simple

    \# 换回默认源

        pip config unset global.index-url


## 1.后台运行

###     使用nohup：

        nohup全称为no hang up(不挂起）

        使用命令前缀 ：`nohup`

        `nohup python pretrain.py > train.log 2>&1 &`

        这样任务就会在后台运行，并将标准输出与报错持续写入日志文件。

注意：后台非交互运行无法手动输入 Weights & Biases API Key，建议提前通过环境变量注入（切勿硬编码进代码或提交至仓库）：

```Bash
export WANDB_API_KEY="<YOUR_WANDB_API_KEY>"
```

代码中无需额外修改，`wandb` 会自动读取该环境变量。

### 更推荐使用screen

《Linux Screen使用方法》


## 2.有时终止进程后，显存仍然占用，应对方法

    【cuda】释放cuda显存及进程_cuda释放显存-CSDN博客

    0.若报错bash: fuser: command not found

        apt-get install psmisc

        先用Ubuntu的aptget安装


    1. 查看当前cuda所有进程

        方法1：使用nvidia-smi，查看当前在工作的所有进程PID

        方法2：使用fuser -v /dev/nvidia\*，查看当前在工作的所有进程，及占用显存的进程PID

        使用方法2，能够查看nvidia-smi中占据显存，但是不工作，并且看不到的进程PID


    2. 杀死进程

        方法1：逐个关闭方法，即使用kill -9 PID，将占用cuda的进程逐一杀死；

        方法2：关闭所有占据cuda显存的进程，fuser -k /dev/nvidia\*

        使用方法2，能够一行命令，释放所有占据显存的进程，比较方便。


## 3.配置argparse

![图 2](/images/dl-training-tips/img-2.png)

    [argparse 命令行选项、参数和子命令解析器 - 知乎](https://zhuanlan.zhihu.com/p/133285373)

    argparse是Python标准库中推荐的命令行解释器，在一个鲁棒的程序中，对程序中参数的修改肯定不会去代码中修改，会通过argparse的方法或者log文件的方法

    运行时更改数值：

        nohup python pretrain.py --epochs 2 --batch_size 84 --accumulation_steps 2 --learning_rate 5e-4

        直接 --xxx 12 即可对xxx更改值为12


## 4.linux压缩解压缩

《Linux 命令》

    zip 命令

    示例：

    \# 压缩文件zip -r test.zip file# 解压文件unzip test.zip

    释义：

    -r : 递归处理


## 5.显存占用相关

    训练模型所需的显存不仅与模型参数规模有关，还与batch size密切相关。主要有以下几个原因：

        1. 前向传播中的中间激活值

               \- 每个batch中的样本都需要存储其在网络中各层的中间激活值

               \- 这些激活值用于反向传播计算梯度

               \- 激活值的内存占用与batch size成正比

        2. 梯度存储

               \- 反向传播时需要为每个batch中的样本计算梯度

               \- 梯度信息的存储空间也与batch size成正比

        3. 优化器状态

               \- 这部分内存与模型参数量有关，与batch size无关

               \- 如Adam等优化器需要为每个参数存储额外的状态（如动量和方差）


    以您的SpongeBob模型为例，主要的显存占用来自：

    因此，总显存占用可以粗略表示为：

        **总显存 ≈ 模型参数存储 + batch_size \* (激活值存储 + 梯度存储)**

    为了优化显存使用，您可以：

        1. 减小batch size

        2. 使用梯度累积

        3. 使用混合精度训练（如FP16）

        4. 使用梯度检查点（gradient checkpointing）以空间换时间


    就是说，模型训练时，只会存当前一个batch的激活值和梯度用于更新，进入下一个batch时就会清除掉上一个batch的激活值和梯度吗？是的，你理解得对。在训练过程中，显存的使用是动态的，主要遵循以下流程：

        前向传播时 ：

            \- 加载当前batch的数据

            \- 计算并临时存储该batch的激活值（如你代码中的各层输出）

        反向传播时 ：

            \- 累积当前batch的梯度

            \- 使用存储的激活值计算梯度

        参数更新后 ：

            \- 清除当前batch的激活值

            \- 清除当前batch的梯度

            \- 释放相关显存


        **这个过程是自动的，PyTorch会在每次 optimizer.step() 和 optimizer.zero_grad() 后自动处理内存的释放。**


        特别说明：

            1. 如果使用梯度累积（gradient accumulation），梯度会在多个batch之间保留，直到执行 optimizer.step()

            2. 如果使用梯度检查点（gradient checkpointing），部分激活值会被主动释放，需要时重新计算，这样可以节省显存但会增加计算时间

            所以当你看到显存占用波动时，这正是由于这种动态的内存管理机制造成的。每个batch处理完后，相关的临时数据都会被释放，为下一个batch腾出空间。


## 6.实时查看服务器gpu情况

    可以新开一个终端，使用命令来持续查看显卡情况

   ` watch nvidia-smi`


## 7.在train_epoch循环训练部分，最开始一定要将模型调整为训练模式

       model.train()  # 确保模型处于训练模式

![图 3](/images/dl-training-tips/img-3.png)

## 8.模型下载：

    [如何快速下载huggingface模型——全方法总结 - 知乎](https://zhuanlan.zhihu.com/p/663712983?s_r=0)

###     1.更改为国内镜像

        设置 HF_ENDPOINT 环境变量

            HF_ENDPOINT 该变量是 HF 相关库官方支持的一个环境变量，设置后，相关库会尊重该变量指定的主机名，替换 huggingface.co 域名进行模型、数据集的下载和上传，从而做到无需修改python的transformers代码，即可利用上镜像站来加载模型。具体支持以下库：

            huggingface-cli

            snapshot_download

            from_pretrained

            hf_hub_download

            timm.create_model


        以下介绍各种环境下如何设置环境变量，以及如何将环境变量的配置命令写入到终端的配置文件中，使得终端自动加载该环境变量，免去每次手动执行命令的麻烦。

![图 4](/images/dl-training-tips/img-4.png)

                Linux 写入到\~/.bashrc中：

```Bash
export HF_ENDPOINT="https://hf-mirror.com"
echo 'export HF_ENDPOINT="https://hf-mirror.com"' >> ~/.bashrc
```

                Mac OS 写入到 \~/.zshrc 中：

                   ` echo 'export HF_ENDPOINT="``https://hf-mirror.com``"' >> ~/.zshrc`


                Windows Powershell

                    `$env:HF_ENDPOINT = "``https://hf-mirror.com``"`  
                    用以下命令写入到 \~\Documents\WindowsPowerShellMicrosoft.PowerShell_profile.ps1 中：  
                    `Add-Content -Path $PROFILE -Value '$env:HF_ENDPOINT = "``https://hf-mirror.com``"'`


                Python

                    `import os`

                    `os.environ['HF_ENDPOINT'] = '``https://hf-mirror.com``'`

                    注意os.environ得在import huggingface库相关语句之前执行。


####     1.1下载huggingface-cli依赖

        安装依赖

        `pip install -U huggingface_hub`


###     2.使用官方cli工具下载

        使用huggingface官方cli下载

![图 5](/images/dl-training-tips/img-5.png)


###     3.一般下载命令

        `huggingface-cli download --resume-download aaaa/model-name --local-dir aaaa/model-name`

            \- huggingface-cli ：Hugging Face官方命令行工具

            \- download ：子命令，表示下载操作

            \- --resume-download ：支持断点续传（如果下载中断，可以自动继续）

            \- BAAI/bge-reranker-v2-m3 ：北京智源研究院（BAAI）发布的第三代多语言重排序模型

            \- --local-dir ：指定本地保存目录路径

            可选参数 --resume-download （已废弃）

                【更新：huggingface_hub v0.23.0 已弃用 --resume-download参数，现在默认断点续传】

                通过添加该参数，huggingface-cli的下载可断点续传，可以恢复上次因主动取消或网络波动异常退出的未完成的下载。


            `huggingface-cli download  aaaa/model-name --local-dir aaaa/model-name`


###     4.从镜像源下载

        export命令是Linux系统命令用来设置或显示环境变量

        windows系统中没有这个命令

        我们可以使用set命令来替代


autodl 无卡开机以及使用xshell连接

    [配置分享 | AutoDL服务器使用Xshell和Xftp进行文件和数据上传_xshell传文件到autodl-CSDN博客](https://blog.csdn.net/weixin_46524818/article/details/135982966)


## 9.使用fileZilla传输文件

 FileZilla初始化界面窗口布局

(1) 工具栏


(2) 快速连接栏


(3) 消息日志：显示传输和连接相关的消息。


(4) 本地窗格：显示本地文件和目录，即您正在使用 FileZilla 的 PC 上的内容。


(5) 服务器窗格：显示您连接到的服务器上的文件和目录。


(6) 传输队列：列出待传输和已传输的文件。

![图 6](/images/dl-training-tips/img-6.png)

###### **FileZilla客户端连接到服务器**

###### 1. **添加站点连接到服务器**

(1) **点击文件->站点管理器或者直接点击站点管理器快捷键**

![图 7](/images/dl-training-tips/img-7.png)

(2) **添加新站点**

![图 8](/images/dl-training-tips/img-8.png)

(3) **连接成功**

![图 9](/images/dl-training-tips/img-9.png)

###### 2. **使用快速连接栏连接到服务器**

在快速连接栏的

主机：输入服务器地址

用户名：输入用户名，服务器用户名

密码：输入密码，服务器密码

端口：输入服务器的舰艇端口，FTP的默认值为21，[SFTP](https://so.csdn.net/so/search?q=SFTP&spm=1001.2101.3001.7020)的默认值为22

![图 10](/images/dl-training-tips/img-10.png)

###### **服务器连接成功**

![图 11](/images/dl-training-tips/img-11.png)

### **FileZilla客户端的书签管理**

书签管理可以实现本地目录和主机目录之间的同步功能。

###### 1. **添加书签，点击“书签”=》“添加书签”**

![图 12](/images/dl-training-tips/img-12.png)

###### 2. **新建书签**

类型：选择“特定站点书签”

名字：可以用项目的名字命名，用于标识

本地目录：是本地项目地址

远程目录：是服务器上项目地址

使用同步浏览：勾选上

目录对比：勾选上

![图 13](/images/dl-training-tips/img-13.png)

![图 14](/images/dl-training-tips/img-14.png)

###### 3. **添加成功**

![图 15](/images/dl-training-tips/img-15.png)

###### 4. **书签的使用**

当连接到远程主机后，可使用书签实现目录同步浏览，避免繁琐的目录选择

![图 16](/images/dl-training-tips/img-16.png)

![图 17](/images/dl-training-tips/img-17.png)


### AutoDL连接实践

安装后启动界面为：

![图 18](/images/dl-training-tips/img-18.png)

复制自己实例的SSH指令，比如：`ssh -p 50762 ``root@region-2.autodl.com`

> 在`ssh -p 50762 root@region-2.autodl.com`命令中， 各个参数的含义为：
> 
> 用户名：root
> 
> HOST： region-2.autodl.com
> 
> 端口号：50762

从[File] - [Site Manager]打开下面的弹窗。

注意：要选择SFTP协议。

![图 19](/images/dl-training-tips/img-19.png)


![图 20](/images/dl-training-tips/img-20.png)

接下来就可以拖拉拽传输文件/文件夹了


## 指定程序在第二张A100上运行

这是在Linux环境下指定GPU最常用、最标准的方法。它通过在运行命令前设置一个名为 `CUDA_VISIBLE_DEVICES` 的环境变量，来告诉您的程序哪些GPU是“可见”的。

**操作步骤：**

1. **清理GPU**：在运行前，请先用 `nvidia-smi` 和 `kill -9 <PID>` 确保没有残留进程。
2. **修改运行命令**：在您正常的 `python` 命令前，加上 `CUDA_VISIBLE_DEVICES=1`。GPU的编号通常从0开始，所以第二张卡的编号是 `1`。
3. Bash

```Plain Text
# 运行节点1在第二张GPU (ID为1)上  加上-u 无缓冲输出
CUDA_VISIBLE_DEVICES=1 python -u main.py --node_id 1 > node_1_log.txt

# 运行节点2在第二张GPU (ID为1)上
CUDA_VISIBLE_DEVICES=1 python main.py --node_id 2 > node_2_log.txt

# ...以此类推
```

**工作原理**：当您设置了 `CUDA_VISIBLE_DEVICES=1` 后，对于即将运行的Python程序来说，它会认为整个系统里**只有一块GPU**，并且这块GPU的编号是 `0`。因此，您代码中 `torch.device("cuda:0")` 的部分会自然而然地指向您指定的第二张物理GPU（A100 at index 1）。这是一种非常巧妙且灵活的方式，完全不需要改动代码。
