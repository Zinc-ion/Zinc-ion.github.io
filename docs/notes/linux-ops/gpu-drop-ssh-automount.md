---
title: "GPU 服务器故障排查：丢卡诊断（lspci）、SSH 重启自启与数据盘自动挂载"
date: 2026-04-20
summary: "记录多卡 GPU 服务器遭遇丢卡（nvidia-smi 缺卡）的 lspci / 内核日志定位流程，以及重启后 SSH 服务与数据盘自动挂载配置。"
tags:
  - "Linux"
  - "GPU运维"
  - "lspci"
  - "SSH"
  - "排障"
featured: false
order: 1
---
# GPU 服务器故障排查：丢卡诊断（lspci）、SSH 重启自启与数据盘自动挂载

## 一、问题背景

这台服务器是 **5 张魔改 48G RTX 4090** 的多卡机器。  
最初现象有三个：

1. `nvitop` / `nvidia-smi` 只能看到 **4 张卡**
2. 重启后有时担心 **SSH 无法远程连接**
3. 重启后 `/Data1` 等数据路径“失效”，需要重新挂载数据盘

后续排查发现，这三个问题分别对应：

- **GPU 第 5 张卡驱动初始化失败**
- **SSH 实际是公钥登录，且服务已设置开机自启**
- **数据盘没有配置开机自动挂载**

---

## 二、GPU 丢卡问题排查过程

### 初始现象

一开始 `nvidia-smi -L` 只能看到 4 张 4090，但 `lspci` 能看到 5 张 NVIDIA 设备：

- `21:00.0`
- `41:00.0`
- `61:00.0`
- `81:00.0`
- `e1:00.0`

这说明：

> **系统 PCIe 总线已经枚举到了第 5 张卡，但 NVIDIA 驱动没有成功把它初始化到 `nvidia-smi` 可见状态。**

也就是说，不是“卡完全消失”，而是：

- **硬件层面：卡还在**
- **驱动层面：初始化失败**

---

### 核心日志报错

排查日志后，发现内核不断重复报错：

```Plain Text
NVRM: GPU 0000:61:00.0: RmInitAdapter failed! (0x62:0x65:2522)
NVRM: GPU 0000:61:00.0: rm_init_adapter failed, device minor number 2
```

这说明：

> **`61:00.0` 这张卡被系统识别到了，也绑定到了 `nvidia` 驱动，但驱动初始化阶段失败。**

---

### 3. `lspci -k` / `lspci -vv` 检查结果

对异常卡 `61:00.0` 检查后发现：

- `Kernel driver in use: nvidia`
- `Kernel modules: nvidiafb, nouveau, nvidia_drm, nvidia`

说明驱动已经尝试接管这张卡。

同时对 5 张卡都做了 PCIe 链路状态对比，结果是：

- 5 张卡都显示：

  - `LnkCap: Speed 16GT/s, Width x16`
  - `LnkSta: Speed 2.5GT/s (downgraded), Width x16`

因此可以得出：

> **不能仅凭 `61:00.0` 的 2.5GT/s 就断定它的 PCIe 链路单独异常**，因为其他正常卡也是同样状态。  
> 这更像是当前空闲状态/平台设置下的共同表现，而不是坏卡特征。

---

### 对“是不是别人设置导致看不见这张卡”的判断

这个问题后来也考虑过。

结论是：

> **单纯的环境变量或别人设置，一般只能影响 CUDA 程序能看到哪些卡，不会导致内核层面持续出现 `RmInitAdapter failed`。**

例如：

- `CUDA_VISIBLE_DEVICES`
- `NVIDIA_VISIBLE_DEVICES`
- Docker / 调度器限制

这些通常只影响应用层视角，**不会让宿主机内核日志反复报 `RmInitAdapter failed`**。

因此更合理的解释是：

- 这张卡之前被高负载使用后进入异常状态
- 驱动 reset 后没恢复
- 或者这张魔改卡本身稳定性一般

---

### 重启后的结果

重启后再次执行 `nvidia-smi`，结果已经能看到 **完整的 5 张卡**：

- GPU 0 → `21:00.0`
- GPU 1 → `41:00.0`
- GPU 2 → `61:00.0`
- GPU 3 → `81:00.0`
- GPU 4 → `E1:00.0`

这说明：

> **重启这次确实起作用了，之前异常的 `61:00.0` 已经恢复被驱动正常识别。**

因此当前更合理的判断是：

> **这是一次可恢复的 GPU/驱动异常状态，不是立刻可以判定为彻底硬件损坏。**

但仍需注意：

- 这次恢复 **不代表根因彻底消失**
- 后续仍建议观察是否再次掉卡
- 若反复出现，再重点怀疑：

  - 卡本体
  - 魔改显存 / vBIOS
  - 供电
  - riser / 插槽 / 转接板

---

## 三、关于“重启有没有作用”的总结

### 结论

重启 **有必要试**，而且这次确实生效了。  
但要区分两种重启：

#### 普通重启

```Bash
sudo reboot
```

#### 冷关机断电再开机

```Bash
sudo shutdown -h now
```

如果条件允许，**冷关机断电**通常比普通重启更彻底，因为它能清掉：

- GPU 残留状态
- 主板 PCIe 状态
- 电源侧残留状态

### 对本案例的结论

本次情况说明：

> **重启值得试，且成功恢复了第 5 张卡。**

但如果未来再次出现：

- `lspci` 看得到卡
- `nvidia-smi` 看不到
- 内核反复 `RmInitAdapter failed`

那就不能再只依赖重启了，而要进一步做：

- 卡位互换
- 重插供电
- 检查 riser / 插槽 / 转接板
- 排查卡本体

---

## 四、SSH 登录问题总结

### 用户担心的问题

用户担心：

> 服务器关闭了 SSH 密码登录，重启后是否必须去机房物理登录一个本地用户，之后才能 SSH？

---

### 服务器 SSH 配置检查结果

检查结果如下：

- `PermitRootLogin yes`
- `PubkeyAuthentication yes`
- `PasswordAuthentication no`

同时：

- `ssh.service` 为 `enabled`
- 当前 `ssh.service` 为 `active (running)`

这说明：

> **SSH 服务已经设置开机自启动**
> 
> **并且允许公钥登录，只是不允许密码登录。**

---

### 本地 `ssh -v` 验证结果

从本地 Windows 执行：

```Bash
ssh -v <USER>@<GPU_SERVER_IP>
```

日志显示：

- `Authentications that can continue: publickey`
- `Offering public key: ~/.ssh/id_rsa`
- `Server accepts key`
- `Authenticated ... using "publickey"`

这说明：

> **当前远程登录成功依赖的是 SSH 公钥，不是密码。**
> 
> 因此即使关闭密码登录，只要公钥还在、SSH 服务正常启动，重启后仍然可以直接远程连接。

---

### 为什么以前感觉“必须先去机房登录一个用户”？

这个现象更可能是以下原因之一：

- 机器刚重启完时你连得太早，系统还没完全起来
- 网络服务启动稍慢
- 某次重启时网络链路/交换机/跳板还没恢复
- 某些服务依赖启动顺序导致短时间无法连入

**Linux 服务器正常情况下，不会因为“没人本地登录”就拒绝 SSH。**

---

### SSH 部分最终结论

> **重启后不需要先线下登录一个用户再 SSH。**
> 
> 只要：
> 
> - `ssh.service` 开机自启
> - `PubkeyAuthentication yes`
> - 你的本地私钥与服务器公钥匹配
> 
> 就可以直接远程连接。

---

## 五、数据盘与软链接“失效”问题总结

### 表面现象

用户发现：

- 重启后软链接“失效”
- 数据盘也“失效”
- 需要重新手动挂载

---

### 实际原因

问题本质不是“软链接坏了”，而是：

> **数据盘没有设置开机自动挂载。**

因此重启后：

- 挂载点目录（比如 `/Data1`）变回一个普通空目录
- 原来依赖该挂载点的软链接目标路径不存在
- 就会误以为“软链接失效”

**软链接本身通常不会因为重启消失。**

---

### 盘信息检查结果

执行 `lsblk -f` / `blkid` 后得到：

#### 系统盘

- `/dev/sda` 系统盘
- `/` 挂在 LVM 上

#### 两块数据盘

- `/dev/nvme0n1`

  - `UUID="<UUID-DATA1-EXAMPLE>"`
  - `TYPE="ext4"`
- `/dev/nvme1n1`

  - `UUID="<UUID-DATA2-EXAMPLE>"`
  - `TYPE="ext4"`

同时：

- 这两块盘当时都**没有 MOUNTPOINT**
- `/Data1` 内容为 `total 0`

说明：

> **盘本身在，但没有自动挂载；`/Data1` 只是一个空目录。**

---

### 手动挂载验证结果

手动执行：

```Bash
sudo mount /dev/nvme0n1 /Data1
```

挂载成功，并确认：

> **`/dev/nvme0n1` 就是原来应该挂到 `/Data1` 的那块数据盘。**

---

## 六、最终自动挂载方案

### 1. `/etc/fstab` 配置建议

为避免重启后再次丢挂载，应将两块盘都写入 `/etc/fstab`。

先备份：

```Bash
sudo cp /etc/fstab /etc/fstab.bak
```

然后编辑：

```Bash
sudo nano /etc/fstab
```

在文件最后加入：

```Plain Text
UUID=<UUID-DATA1-EXAMPLE>  /Data1  ext4  defaults,nofail  0  2
UUID=<UUID-DATA2-EXAMPLE>  /Data2  ext4  defaults,nofail  0  2
```

说明：

- `UUID=...`：使用 UUID 更稳定，避免设备名变化
- `/Data1`、`/Data2`：挂载点
- `ext4`：文件系统类型
- `defaults,nofail`：常用安全选项
- `0 2`：常规检查顺序

---

### 创建挂载点

如果目录不存在，先创建：

```Bash
sudo mkdir -p /Data1 /Data2
```

---

### 测试配置是否正确

由于 `/Data1` 可能已手动挂载，建议先卸载后统一测试：

```Bash
sudo umount /Data1
sudo umount /Data2 2>/dev/null
sudo mount -a
```

然后检查：

```Bash
df -h | grep -E 'Data1|Data2'
mount | grep -E '/Data1|/Data2'
ls -lah /Data1 | head
ls -lah /Data2 | head
```

如果 `mount -a` **没有报错**，说明配置正确。  
以后重启后就会自动挂载，不需要再手动执行 `mount`。

---

## 七、最终结论总结

### GPU 问题

- 第 5 张卡最初是 **驱动初始化失败**
- 核心报错为：

  - `RmInitAdapter failed`
- 重启后 5 张卡已经全部恢复可见
- 当前判断为：

  - 更像一次可恢复的异常状态
  - 暂不能认定为彻底硬件损坏
  - 但后续仍需观察是否反复掉卡

### SSH 问题

- 服务器 **SSH 服务已设置开机自启**
- 远程登录依赖 **SSH 公钥**
- `PasswordAuthentication no` 不影响公钥登录
- 因此：

  - **重启后可以直接远程 SSH**
  - **不需要先去机房线下登录一个用户**

### 数据盘问题

- 数据盘本身没有坏
- 问题在于 **没有设置开机自动挂载**
- `/Data1` “失效”本质上是：

  - 重启后盘未挂载
  - 目录退化为普通空目录

### 最终解决方案

- 将两块 NVMe 盘写入 `/etc/fstab`
- 推荐配置如下：

```Plain Text
UUID=<UUID-DATA1-EXAMPLE>  /Data1  ext4  defaults,nofail  0  2
UUID=<UUID-DATA2-EXAMPLE>  /Data2  ext4  defaults,nofail  0  2
```

---

## 八、建议的后续操作

### GPU 方面

后续建议继续观察：

```Bash
nvidia-smi
dmesg -T | grep -E 'NVRM|RmInitAdapter|Xid'
```

如果 `61:00.0` 再次出问题，再继续做：

- 单卡压力测试
- 卡位互换
- 检查供电 / riser / 插槽 / 转接板
- 考虑魔改卡本体稳定性

### 挂载方面

完成 `/etc/fstab` 后，建议先执行：

```Bash
sudo mount -a
```

确认无误后，再重启验证。
