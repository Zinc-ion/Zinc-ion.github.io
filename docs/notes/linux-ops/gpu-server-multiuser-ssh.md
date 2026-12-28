---
title: "GPU 服务器多用户隔离与 SSH 公钥认证配置指南"
date: 2026-04-10
summary: "面向实验室多人共用 GPU 服务器的账号隔离、SSH 目录 700/600 权限规范与禁用密码登录最佳实践（已移除所有真实公钥与内部信息）。"
tags:
  - "Linux"
  - "多用户管理"
  - "SSH公钥"
  - "权限管理"
featured: false
order: 5
---
# GPU 服务器多用户隔离与 SSH 公钥认证配置指南

> 面向多人共用 Linux GPU 服务器的账号隔离、SSH 公钥认证（禁用密码登录）与共享数据盘权限管理速查笔记。文中账号名与数据盘路径均已替换为通用占位符。

## 场景一：多人共用现有账户（例如共用 `root` 或 `ubuntu`）

*适用情况：临时授权，不需要隔离运行环境和文件。*

1. **登录服务器**：使用现有终端和私钥登录进目标账户。
2. **编辑授权文件**：

```bash
nano ~/.ssh/authorized_keys
```

3. **添加公钥**：将光标移至文件**最末尾**（另起一行），将新人员提供的公钥（`ssh-rsa` 或 `ssh-ed25519` 开头）粘贴进去，保存并退出（`Ctrl+O`、`Enter`、`Ctrl+X`）。
4. **确保权限正确（关键）**：

```bash
chmod 700 ~/.ssh
chmod 600 ~/.ssh/authorized_keys
```

---

## 场景二：创建独立专属账户（强烈推荐）

*适用情况：解决多人共用同一账号导致 VS Code Server 争抢卡死的问题，实现代码、数据和进程的物理隔离。*

### 1. 创建新用户

在具有管理员权限的账号（如 `ubuntu`）终端中执行：

```bash
sudo adduser <USER>
```

*提示：按提示设置密码（即使禁用了密码 SSH 登录，系统层面仍需密码供 `sudo` 使用）。接下来的全名、房间号等信息一路回车跳过，最后输入 `Y` 确认。*

### 2. 赋予管理员权限（按需）

如果新用户需要用 `apt` 安装包或管理系统：

```bash
sudo usermod -aG sudo <USER>
```

### 3. 配置 SSH 公钥登录（易错点，需严格按顺序执行）

在服务器当前管理员终端中依次执行：

```bash
# ① 创建新用户的 SSH 目录
sudo mkdir -p /home/<USER>/.ssh

# ② 将公钥写入 authorized_keys（替换引号内的公钥内容）
echo "ssh-ed25519 AAAA...<YOUR_PUBLIC_KEY> <USER>@host" | sudo tee /home/<USER>/.ssh/authorized_keys

# ③ 修正目录权限（极为重要：目录必须是 700）
sudo chmod 700 /home/<USER>/.ssh

# ④ 修正文件权限（极为重要：文件必须是 600）
sudo chmod 600 /home/<USER>/.ssh/authorized_keys

# ⑤ 移交所有权（将由 root 创建的文件过户给新用户本人）
sudo chown -R <USER>:<USER> /home/<USER>/.ssh
```

### 4. 本地 VS Code 直连配置

在个人电脑上修改 VS Code 的 SSH 配置文件（`~/.ssh/config`）：

```text
Host LabServer
    HostName <LAB_SERVER_IP>     # 服务器 IP
    User <USER>                  # 新建的专属账号
    Port 22
    IdentityFile ~/.ssh/id_rsa   # 本地私钥路径（可选）
```

---

## 场景三：共享数据盘权限分配（解决 Permission denied）

切换到新账户后，访问原先由 `ubuntu` 账号创建的公共数据盘（如 `<DATA_DIR>/shared_data`）会报错无权限。

- **方案 A：数据“过户”（适合个人独占项目数据）**

将整个文件夹的所有权转移到目标账号名下：

```bash
sudo chown -R <USER>:<USER> <DATA_DIR>/shared_data
```

- **方案 B：开放读写权限（仅作对照，生产与多人环境不推荐 `777`）**

```bash
sudo chmod -R 777 <DATA_DIR>/shared_data
```

> 安全提醒：`chmod -R 777` 会让系统内任意账号都能删改数据；多人协作场景应优先使用后文的 **用户组（Group）+ 770 + SetGID** 方案。

---

## 场景四：常用系统与用户管理操作

### 1. 切换用户与退出

```bash
# 完整切换到新用户（同时切换环境变量和主目录，最常用）
su - <USER>

# 切换为系统最高权限超级管理员 root
sudo -i

# 退出当前身份，返回上一个账户（或按快捷键 Ctrl + D）
exit
```

### 2. 删除多余账户

```bash
# 彻底删除（推荐）：同时删除用户及其 /home 下的所有文件
sudo userdel -r <USER_TO_DELETE>

# 仅撤销登录权限：保留该用户以前产生的文件备查
sudo userdel <USER_TO_DELETE>
```

---

## 附录：Linux 权限数字代码（4-2-1 规则）

在使用 `chmod` 命令时看到的 `700`、`600`、`755`、`777` 等数字，是 Linux 用来控制文件和文件夹访问权限的八进制简写表示法。系统把用户分为三类，并为每类规定了三种基础权限。

### 1. 权限的基础数值分配

Linux 将权限分为三种，并分别赋予了一个数字：

| 权限类型 | 英文简写 | 数字代号 | 对文件的作用 | 对文件夹的作用（易错点） |
| --- | --- | --- | --- | --- |
| 读 (Read) | `r` | `4` | 可以查看文件内容（如 `cat`、`nano`） | 可以列出文件夹内的文件列表（如 `ls`） |
| 写 (Write) | `w` | `2` | 可以修改、删除文件内容 | 可以在文件夹内新建、删除、重命名文件 |
| 执行 (Execute) | `x` | `1` | 可以把文件当成程序/脚本运行 | 可以进入该文件夹（如 `cd` 进去） |
| 无权限 | `-` | `0` | 什么都不能做 | 什么都不能做 |

### 2. 三位数字代表“三类人”

一个完整的三位权限数字（如 `755`），从左到右分别代表三类人的权限总和：

1. **第一位数字**：文件的主人（**Owner**）
2. **第二位数字**：同组的其他用户（**Group**）
3. **第三位数字**：系统里的所有其他用户（**Others**）

### 3. 常见权限组合解析（做加法）

将所需权限的数字相加即可得到八进制权限值：

- **`7` = 4 (读) + 2 (写) + 1 (执行)**：拥有全部权限。
- **`6` = 4 (读) + 2 (写) + 0**：只能读和写，不能执行。
- **`5` = 4 (读) + 0 + 1 (执行)**：只能读和进入，不能修改。
- **`0` = 0 + 0 + 0**：没有任何权限。

**实战案例分析：**

- **`chmod 600 authorized_keys`**
  - **6 (主人)**：4+2（可读可写），仅本人可查看和修改公钥。
  - **0 (同组)**：无权限。
  - **0 (其他人)**：无权限。
  - *意义：SSH 的安全底线。若同组或其他用户对该文件有写权限，SSHD 会认为环境不安全并直接拒绝公钥登录。*
- **`chmod 700 .ssh/`**
  - **7 (主人)**：4+2+1（可读、可写、**可进入目录**）。
  - **00 (同组与其他人)**：无权限。
  - *意义：只有账户本人可以进入 `.ssh` 目录。*
- **`chmod 777 <DATA_DIR>/shared_data`**
  - **7 (主人) / 7 (同组) / 7 (其他人)**：全权限开放。
  - *意义：大门完全敞开，系统里的**任何人**都可以查看、修改甚至**删光**里面的所有数据。多人协作环境下极易发生误删，公网服务器上更极其危险。*

---

## 文件夹权限排查与管理速查

### 查看目录权限（`ls`）

```bash
ls -l <DATA_DIR>
```

*(提示：在许多 Linux 发行版中，`ll <DATA_DIR>` 是 `ls -alF` 的快捷别名。)*

典型输出示例如下：

```text
drwxr-xr-x 5 user_a user_a 4096 Mar 19 18:00 user_a
drwxr-xr-x 3 user_b user_b 4096 Mar 19 18:05 user_b
-rw-r--r-- 1 root   root   1024 Mar 19 18:10 test.txt
```

最前面的 10 位字符（如 `drwxr-xr-x`）分为 4 段解读：

- **第 1 位（文件类型）**：`d` 表示目录（Directory），`-` 表示普通文件。
- **第 2–4 位（所有者权限 Owner）**：`r` 读取、`w` 修改/新建/删除、`x` 进入目录（`cd`）。
- **第 5–7 位（所属组权限 Group）**：同用户组成员权限。
- **第 8–10 位（其他人权限 Others）**：其余所有系统用户权限。

以 `drwxr-xr-x` 为例：目录类型，所有者拥有 `rwx` 全权限，同组与其他用户仅有 `r-x`（可浏览和进入，不能修改）。若误执行过 `chmod -R 777`，此处会显示为 `drwxrwxrwx`。

常用查询命令：

```bash
# 查看目录下所有文件和子目录的详细权限
ls -l <DATA_DIR>/user_a

# 仅查看目录本身的权限（注意加 -d 参数）
ls -ld <DATA_DIR>/user_a
```

### 修改权限（`chmod`）

**方式一：数字法（最常用、最高效）**

- `chmod 755 <DATA_DIR>/user_a`：**目录最常用的安全权限**——所有者（7）可读可写可进；同组和其他人（5）只读可进，不可修改或删除。
- `chmod 644 config.yaml`：**普通文件最常用的安全权限**——所有者（6）可读可写；同组与其他人（4）只读。
- `chmod -R 755 <DATA_DIR>/user_a`：`-R` 表示**递归**修改该目录及其内部所有子目录与文件。

**方式二：字母法（适合微调）**

- `chmod u+x script.sh`：仅给所有者（`u`）增加执行（`x`）权限。
- `chmod g-w dataset/`：取消同组成员（`g`）的写（`w`）权限。
- `chmod o=--- secret.txt`：剥夺其他人（`o`）的所有权限。

### 修改所有者与所属组（`chown` / `chgrp`）

```bash
# 将文件所有者改为 root
sudo chown root <DATA_DIR>/user_a/test.py

# 将目录所属组改为 ai_group
sudo chgrp ai_group <DATA_DIR>/user_a

# 递归同时修改所有者与所属组
sudo chown -R user_a:ai_group <DATA_DIR>/user_a
```

### 进阶：细粒度权限控制（ACL）

当标准的 `ugo` 权限不够用（例如只想单独给某位成员开放写权限，而不改变目录所有者或开放给全组），可使用 ACL（Access Control List）：

```bash
# 查看目录当前的 ACL 规则
getfacl <DATA_DIR>/user_a

# 针对特定用户赋予递归读写执行权限
sudo setfacl -R -m u:newuser:rwx <DATA_DIR>/user_a

# 收回针对该用户的特殊权限
sudo setfacl -x u:newuser <DATA_DIR>/user_a
```

### 高危操作警告

1. **严禁滥用 `777`**：在共享数据盘上执行 `chmod -R 777` 会让任意登录账号都能删改数据，极易导致代码或模型权重被误删。
2. **谨慎使用 `-R`（递归）参数**：执行递归 `chmod` / `chown` 前务必反复核对目标路径，避免误改 `/` 或共享盘顶层目录。

---

## 查看与监控系统用户

1. **查看当前在线活跃用户**：
   - `w`：查看当前在线用户、来源 IP、登录时长、**正在运行的命令**及系统负载。
   - `who`：精简版，仅列出用户名、终端号与登录时间。

```bash
w
who
```

2. **查看系统内所有普通用户账号**（过滤掉 UID < 1000 与 `nobody` 等系统内置伪用户）：

```bash
awk -F'[/:]' '{if ($3 >= 1000 && $3 != 65534) print $1}' /etc/passwd
```

如需查看完整原始记录可执行 `cat /etc/passwd`（以 `/bin/bash` 或 `/bin/sh` 结尾的通常为可登录账号）。

3. **查看特定用户的登录历史**：

```bash
last
last <USER>  # 只看特定用户的登录记录
```

---

## 用户组进阶管理与 SetGID（安全共享最佳实践）

在多人共享服务器上，使用 **“用户组 (Group) + 770 + SetGID”** 管理公共数据集和模型权重，远比 `777` 安全可靠。

### 1. 查看与配置用户组

```bash
# 查看指定用户所属的组
groups <USER>

# 新建实验室共享组
sudo groupadd ai_group

# 将成员追加至共享组（务必带 -a 参数，否则会覆盖原有组并可能丢失 sudo 权限）
sudo usermod -aG ai_group user_a
sudo usermod -aG ai_group user_b
```

### 2. SetGID 与 `umask`（解决“新建文件同组无权限”痛点）

协作目录即使设置了 `770` 权限，A 用户新建的文件默认仍归属 A 的个人主组，导致 B 用户无法修改。通过 **SetGID** 可强制目录内新建的文件与子目录自动继承父目录的所属组：

```bash
# 1. 将共享目录的所属组改为共享组
sudo chgrp -R ai_group <DATA_DIR>/shared_data

# 2. 赋予同组读写执行权限（770），屏蔽组外访问
sudo chmod -R 770 <DATA_DIR>/shared_data

# 3. 施加 SetGID 标志位（同组执行位显示为 s）
sudo chmod g+s <DATA_DIR>/shared_data
```

执行 `ls -ld <DATA_DIR>/shared_data` 后，权限位会显示为 `drwxrws---`（同组位由 `x` 变为 `s`）。

同时可结合 **`umask`** 控制新建文件的默认权限：Linux 默认 `umask` 多为 `0022`（新建文件 `644`，同组只读）；协作环境可将 `umask` 设为 `0002`，使新建文件默认具备 `664`（同组可读写）权限。
