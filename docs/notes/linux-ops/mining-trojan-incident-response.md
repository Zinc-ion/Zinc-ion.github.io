---
title: "Linux 服务器挖矿木马应急研判与止血排查复盘"
date: 2026-04-18
summary: "从“VS Code Remote 卡顿”异常现象切入，完整还原伪装矿机定位、持久化 cron / 后门分析以及不中断实验前提下的应急止血清单（已脱敏）。"
tags:
  - "Linux"
  - "安全应急"
  - "挖矿排查"
  - "服务器运维"
featured: false
order: 2
---
# Linux 服务器挖矿木马应急研判与止血排查复盘

## 发生原因

> 注：本文为一次历史安全应急事件的技术排查复盘记录，所有主机信息、用户账号、时间戳与密钥指纹均已脱敏处理。

`htop` 观测到宿主机 Load Average 飙升至 **1031** 以上，CPU 资源被大量伪装为 `/usr/share/python` 的同名进程完全耗尽（单进程申请约 5 GB 内存）。


稳定复现手段：VS Code 远程连接后，右下角触发 Python 解释器扫描即可稳定拉起；在 Remote JSON 设置中将 `indexing` 设为 `false` 可临时缓解，由此怀疑是 Pylance/环境探测组件执行了被植入的伪装矿机程序。


## 具体问题分析——**服务器挖矿木马发现与研判报告**

| 项 | 内容 |
|-|-|
| 主机类型 | 共享 Linux GPU 服务器（Ubuntu） |
| 受影响范围 | 多名普通账号与 `root` 定时任务 |
| 事件定性 | **XMRig 类挖矿木马 + IRC 僵尸网络**（疑似 Outlaw/Shellbot 家族），**root 级持久化** |
| 处置结论 | 矿机与持久化套件已定位、隔离并清理，CPU 恢复正常；后续按标准流程备份取证并重装系统 |


> XMRig（一款开源门罗币挖矿程序）、IRC（Internet Relay Chat，互联网中继聊天，此处用作僵尸网络的命令控制通道）、C2（Command and Control，命令与控制服务器）、pet（VS Code Python 扩展的原生环境定位器 Python Environment Tools）。


**---**


### **一、摘要（一句话）**


课题组共享服务器被植入挖矿木马。木马把矿机可执行文件**伪装命名为 `/usr/share/python`**  ，导致 **VS Code 远程开发的 Python 扩展把它当作 Python 解释器去"执行"**，从而在开启符号索引（`python.analysis.indexing`）时被反复拉起、榨干 256 核 CPU（load average 一度达 **1671**）。表面看是"VS Code 找不到 Python 环境"，实为**开发工具沦为矿机的启动器**——"VS Code 卡顿"与"挖矿木马"是同一个根因。


**---**


### **二、初始现象与最初的误判**


**用户上报现象：** 在 VS Code 远程连接中把 `"python.analysis.indexing"` 由 `false` 改为 `true`，就会触发大量进程吃满 CPU；`htop` 中可见十余个进程，形如：


```Plain Text
/usr/share/python -c import json, sys; print('093385e9-59f7-4a16-a604-14bf206256fe');print(...)
```


每个约 **48.7% CPU、RES \~5GB**、累计 CPU 时间（TIME+）最高达 **70 小时**，`load average: 1671`。用户据此怀疑是"VS Code 找不到 Python 环境导致的死循环"。


**最初判断（部分正确但不完整）：** 第一轮排查聚焦于 VS Code 侧，发现两个真实但**非根本**的问题：


1. Python 环境定位器 `pet` 在扫描几个 6GB 级 conda 环境（`pinp/cjepa/ad-ai`）时反复 30 秒超时重启；
2. 用户配置里存在病态项 `python.analysis.packageIndexDepths: [{"name":"","depth":3,"includeAllSymbols":true}]`，会强制 Pylance 深挖所有包的全部符号。

这两点会加剧卡顿，但**无法解释那些 `/usr/share/python` 进程本身 **  。用户随即要求"二次审核"，正是这次复审揭开了真相。


**---**


### **三、发现经过：从"VS Code 卡顿"到"挖矿木马"的排查链**


复审的关键动作是**不再假设那些"python 进程"是良性的，而是逐一追问它们到底是什么**。排查链如下（每一步都可复现）：


**① 追问 `/usr/share/python` 究竟是什么文件**

```Bash
file /usr/share/python
# → ELF 64-bit LSB executable, x86-64, 静态链接(statically linked), stripped
```

决定性转折：正常的 CPython 解释器是**动态链接**、位于 conda/系统 bin 目录；而这是一个**静态链接、位置异常（/usr/share 下）**的 ELF。**它根本不是 Python。**


**② 查文件属主**

```Bash
stat -c '%U:%G (uid=%u)' /usr/share/python   # → uid=1826 gid=1829
getent passwd 1826                            # → 无输出（该用户不存在）
```

属主 uid 1826 在 `/etc/passwd` 中**不存在**——正常软件包不会产生"孤儿属主"的可执行文件，典型的植入痕迹。


**③ 提取字符串，检测挖矿特征**

```Bash
strings -n 8 /usr/share/python | grep -icE "cryptonight|monero|stratum|randomx"   # → 105
```

命中 **105 处** `cryptonight / monerov7/v8 / randomx / stratum` 等——这些是**门罗币（Monero）挖矿算法与矿池协议**的标志性字符串。至此可确认：**这是一个伪装成 `python` 的挖矿程序（XMRig 家族）。**


**④ 顺属主 uid 1826 反查同源文件，发现完整套件**

```Bash
find / -xdev -uid 1826 2>/dev/null
# → /usr/share/python
#   /usr/games/.mozilla/.mozilla/{cfg,run,run64,h64,bashrc,update,cron,dir,pid}
```

在 `/usr/games/.mozilla/.mozilla/`（藏在"火狐配置"名义下的双层隐藏目录）发现整套木马工具包。


**⑤ 阅读套件内的配置与脚本，确认"僵尸网络 + 进程隐藏 + 持久化"**

- `cfg`：IRC 僵尸网络与 C2 配置（见 §四.6）；

\- `run`：`./h64 -s sshd ./run64`——用进程隐藏器把载荷**伪装成 `sshd`** 进程；

\- `cron`：`\* \* \* \* \* (cd /usr/games/.mozilla/.mozilla && ... nohup update ...)`——**每分钟**拉起更新器；

\- `/etc/cron.hourly/0`：`-rwsrwxrwt root:root`（**suid-root + 全局可写**）后门挂载点。


**⑥ 回到"为什么开索引就爆"——求证 VS Code 与矿机的因果关系**

```Bash
grep -rn "usr/share/python" ~/.vscode-server/data/logs/*/exthost*/ms-python.vscode-python-envs/"Python Environments.log"
```

拿到 pet 定位器自己的日志（见 §五），**证实是 VS Code 主动执行了这个"假 python"**，从而启动矿机。至此因果闭环完成。


**---**


### **四、研判依据：为什么判定为"挖矿木马 + 僵尸网络"**


判定不依赖单一线索，而是**七类相互印证的指标同时成立**。任何一条对正常程序都不该出现，七条齐备可**排除误报**：


| # | 指标 | 观测事实 | 为何指向恶意/挖矿 |
|-|-|-|-|

| 1 | **命名与实质矛盾** | 名为 `python`，实为静态链接 ELF，位于 `/usr/share`（该处不应有可执行 python） | 正常 CPython 动态链接、位于 bin 目录；刻意冒名解释器 |

| 2 | **属主伪造** | 属主 uid 1826/gid 1829，系统中无此账户 | 非包管理器/正常安装能产生，典型植入痕迹 |

| 3 | **挖矿算法特征串** | 105 处 `cryptonight/randomx/monerov8/stratum` | 门罗币挖矿算法 + 矿池协议标志，XMRig 家族指纹 |

| 4 | **算力榨取型资源画像** | 每进程 RES \~5GB、CPU \~48.7%、累计达 70h、load 1671 | RandomX 算法需 2GB+ 大页内存/线程，满核持续占用即挖矿 |

| 5 | **反取证伪装** | argv 伪装成 VS Code 的 python 探测脚本；进程改名伪装成 `sshd`（`h64 -s sshd`） | 刻意规避人工在 `htop`/`ps` 中的排查 |

| 6 | **远程命令控制基础设施** | `cfg` 含 C2 服务器列表 + IRC bot 字段（`ADMIN`/`CHANNEL`/`NICKNAMES`/`IDENT`） | 不止挖矿，还受远程 IRC 控制 → 僵尸网络（botnet） |

| 7 | **持久化与提权痕迹** | root 属主文件、root crontab 每分钟拉起 `update`、`/etc/cron.hourly/0` 为 suid-root+全局可写 | 攻击者已取得 root，且布置了自恢复与后门 |


**反证（为何不是误报）：** 正常的 Python 解释器——动态链接、命名规范、属主为 root 或用户、无挖矿字符串、不隐藏、不改名成 `sshd`、不携带 IRC C2 配置、不需要 root 定时任务。上述任一特征都不该出现，本例**七类特征同时具备**，故排除"正常程序被误判"的可能。


#### **4.6 C2 / IRC 配置摘录（`/usr/games/.mozilla/.mozilla/cfg`）**

```Plain Text
SERVER slot.pci.sh 443        SERVER load.ssh.fail 6667
SERVER open.sshd.run 443      SERVER network.sshd.run 8080
SERVER gpu.pci.sh 443         SERVER login.sshd.run 6667   ... (共十余个 C2)
ADMIN qMHCnNbn2uTVj-nPyNfh3Mboo-HUyA==
######## bot 1 ########
IDENT vuln        NICKNAMES adm-256        CHANNEL h-jk2s8=        CMDCHAR @
```

C2 域名集中在 `*.pci.sh / *.ssh.fail / *.sshd.run`，配合 IRC bot 字段，符合以 SSH 相关命名伪装的挖矿僵尸网络特征。


**---**


### **五、感染机制：VS Code 如何成为矿机的"启动器"**


矿机进程与"开索引就爆 CPU"的因果关系，由 pet 定位器**自身日志**证实。


**中和前**（矿机可执行时）：

```Plain Text
[error] [pet] Python Execution for "/usr/share/python" produced an output "" without a separator
[warn]  [pet] Unknown Python Env "/usr/share/python"
```

含义：pet 扫描解释器时发现了名为 `python` 的 `/usr/share/python`，**主动执行它以探测版本**（附带 `import json,sys;print(<guid>)` 探测脚本）。该文件是矿机——一旦被执行即申请 \~5GB 内存开始挖矿且**永不返回**，pet 只收到"无分隔符的空输出"，标记为 "Unknown Python Env"，**但矿机进程已启动**。


**机制推论（与用户观测完全吻合）：**

- 开启 `indexing:true` → 索引会反复触发环境解析与包枚举 → 每趟都重新执行一次 `/usr/share/python` → 每次新起一个 5GB 矿机且不退出 → 数十个叠加 → 256 核顶满、load 1671；
- 点击右下角"选择 Python 解释器"同样直接触发 pet 发现→执行；

\- 进程形似 VS Code 的 python 探测，是因为**确实是 VS Code 在执行它、并把探测参数传了进去**。


**中和后**（处置后 pet 再次尝试）：

```Plain Text
[error] [pet] Failed to spawn Python to resolve info "/usr/share/python": Permission denied (os error 13)
```

pet 仍会尝试执行，但因文件已被清空并置为不可执行而被拒绝——**既反证了机制成立，也证明处置生效**。


**---**


### **六、影响范围与传播入口研判**


\- **系统级/root 级失陷（非单用户）：** 存在 root 属主的恶意文件、root 定时任务、suid-root 后门；用户确认其他账户同样出现该现象。

\- **传播入口（推断）：** 曾使用 `ubuntu` 账号经 **Tailscale + 花生壳(Oray) 免费版**做内网穿透；花生壳免费版公网中转 IP 为公开共享，用户曾收到"被欧洲方向流量访问数万次"的告警，即**公网暴露后被扫描/爆破**。该家族典型经 **SSH 爆破**入侵。套件文件时间戳集中在 **2026 年 1 月**，为大致感染时间。

\- **SSH 现状：** `PasswordAuthentication no`、`PubkeyAuthentication yes`、`PermitRootLogin yes`（后者仍有风险）。当前"阿里云跳板 + 密钥 + 反向 SSH"的连接方式本身合理，但**更换连接方式并不能清除已植入的木马**。


**---**


### **七、处置与当前状态**


**已完成（截至 2026-04-XX）：**

- `/usr/share/python`：已清空为 0 字节、置 root:root、权限 `000`（无法执行）；
- `/usr/games/.mozilla/`（含套件）：已删除；
- `/etc/cron.hourly/0`（suid 后门）：已删除；
- 矿机进程：当前为 0，`load average` 回落至 \~32（256 核下约 12% 利用率，正常）；
- VS Code 侧：移除病态 `packageIndexDepths`，`indexing` 已可安全开启。

**遗留待办：**

1. **`\~/.ssh/authorized_keys` 中的 `user@example.com` 公钥仍在**——须确认是否为本人；非本人即免密后门，应删除。

2. **root 级持久化的完整确认**需管理员权限（核对 `sudo crontab -l`、`/var/spool/cron/crontabs/\*`、各用户 `\~/.ssh`、`\~/.config/systemd/user/`、`\~/.bashrc`）。

1. 建议关闭 `PermitRootLogin`，并逐一排查其余 4 名用户账户是否残留同类后门。

**终局建议：** 对已发生 root 级失陷的共享服务器，最稳妥的做法是**备份数据 → 重装系统 → 轮换全部用户密码与 SSH 密钥 → 收敛公网暴露（弃用花生壳免费版）**。上述在线清除为应急手段，不能保证攻击者未留其它后门（改动过的 PAM/SSH、内核模块、其它隐藏任务等，非 root 视角无法穷尽）。


**---**


### **八、可复用的"挖矿木马"研判清单（方法论）**


供日后快速排查同类问题：


1. **看进程真身而非进程名**：`ls -l /proc/<pid>/exe`、`file <路径>`——伪装靠命名与 argv，真身骗不了 `file`。

2. **可疑可执行文件三查**：`file`（是否静态 ELF / 名实不符）、`stat`（属主是否为不存在的 uid）、`strings|grep -iE 'cryptonight|randomx|stratum|xmrig|monero|nanopool'`（挖矿指纹）。

3. **资源画像**：单进程数 GB 常驻内存 + 满核 CPU + 超长累计 CPU 时间 = 高度疑似矿机（RandomX 需大页内存）。

4. **顺属主/时间戳扩线**：`find / -xdev -uid <可疑uid>`、按 mtime 找同批文件，常能一次性挖出整套工具包。

5. **查持久化**：用户与 root 的 `crontab`、`/etc/cron.\*`、`systemd` 用户/系统单元、shell rc、`authorized_keys`；留意 **suid-root + 全局可写**的异常权限文件。

6. **警惕"开发工具当启动器"**：矿机冒名 `python/node/bash` 等，会被 IDE/语言服务器/CI 反复执行；进程的父进程链（`/proc/<pid>/status` 的 `PPid`）能定位真正的拉起者。


**---**


### **附录：关键证据命令与输出**


```Plain Text
# E1 矿机真身（中和前）
$ file /usr/share/python
  ELF 64-bit LSB executable, x86-64, statically linked, stripped
$ stat -c '%U:%G' /usr/share/python  → 1826:1829   ($ getent passwd 1826 → 空)
$ sha256sum /usr/share/python
  9d32df28e658f1b9edfd8e053461117c96ab70cd70896fafc958a75139ee18a5

# E2 挖矿特征串
$ strings -n 8 /usr/share/python | grep -icE 'cryptonight|monero|stratum|randomx'  → 105

# E3 套件目录（中和前）
/usr/games/.mozilla/.mozilla/{cfg,run,run64,h64,bashrc,update,cron,dir,pid}

# E4 root 定时任务模板
$ cat /usr/games/.mozilla/.mozilla/cron
  * * * * * (cd /usr/games/.mozilla/.mozilla && PATH=:$PATH ; nohup update >/dev/null 2>&1 &)

# E5 suid-root 后门
$ stat -c '%A %U:%G' /etc/cron.hourly/0  → -rwsrwxrwt root:root

# E6 VS Code(pet) 执行矿机的日志
  [error] [pet] Python Execution for "/usr/share/python" produced an output "" without a separator
  [warn]  [pet] Unknown Python Env "/usr/share/python"
```


## **服务器应急止血操作流程（不中断实验、暂不重装）**


更新时间：2026-04-XX  

适用主机：ubuntu  

目标：尽快阻止已知矿机、IRC bot、cron 持久化及 VS Code PET 反复拉起恶意程序，同时尽量不影响正常科研任务。


### **0. 必须理解的边界**


这是一套临时业务连续性方案，不是彻底清除方案。


- 命令只终止已确认恶意路径对应的进程，不会批量杀死正常 Python、训练或其他用户任务。
- 它可以解决当前已知的 CPU 占满和已知持久化问题。
- 它不能证明服务器重新可信。
- root 攻击者仍可能存在尚未发现的 SSH、PAM、systemd、内核或其他后门。
- 在该服务器上生成的关键论文结果应标记为临时结果，并在重装后复跑。
- 一旦已知木马重新出现、immutable 占位物被移除或发现新的未知 root 服务，应立即停机，不应继续拖延。

执行原则：


1. 每个代码块单独执行。
2. 检查当前代码块输出后再进入下一步。
3. 保持当前 SSH 窗口不关闭。
4. SSH 加固放在最后，并用第二个窗口验证。
5. 不执行宽泛的 pkill -f 或 rm -rf。

### **1. 先做外部网络限制**


这一部分应在花生壳、Tailscale、路由器、防火墙或云安全组后台完成。


优先执行：


- 关闭花生壳上的公网映射。
- 禁止公网任意地址访问 SSH。
- SSH 只允许固定管理 IP，或者只允许经过带 ACL/MFA 的 Tailscale。
- 保留当前管理连接。
- 如果实验需要联网，可以暂时保留出站连接，但必须接受 C2 和数据泄露风险。
- 可在上游 DNS 或防火墙阻断：

  - time.justnames.in
  - \*.pci.sh
  - \*.ssh.fail
  - \*.sshd.run

只封锁这些域名并不等于安全，因为攻击者可以更换域名或直接使用 IP。


关闭所有 VS Code Remote 窗口。步骤 2 至步骤 8 完成前，不要点击“选择 Python 解释器”。


### **2. 检查管理员通道**


保持当前 SSH 窗口不关闭，另外打开一个新窗口：


```Bash
ssh user_0@服务器管理IP
sudo -v
sudo -i
whoami
```


最后必须输出：


    root


这说明以后即使禁止 root 直接 SSH，你仍然可以使用：


```Bash
ssh user_0@服务器管理IP
sudo -i
```


获得 root 管理权限。


检查 user_0 权限：


```Bash
id user_0
sudo -l -U user_0
```


如果第二个窗口不能登录，或者 sudo -i 失败，先不要修改 SSH 配置。


### **3. 创建应急隔离目录**


以下命令开始修改系统。


```Bash
sudo -i
umask 077

Q="/root/emergency-quarantine-$(date -u +%Y%m%dT%H%M%SZ)"
install -d -m 0700 "$Q"

echo "应急隔离目录：$Q"
# 示例输出：应急隔离目录：/root/emergency-quarantine-<TIMESTAMP>
```


请记住屏幕打印的准确 Q 路径。后续命令应在同一个 root 终端执行。


### **4. 禁用已知恶意文件**


```Bash
for f in \
  /usr/share/python \
  /usr/games/.mozilla/.mozilla/run \
  /usr/games/.mozilla/.mozilla/run64 \
  /usr/games/.mozilla/.mozilla/h64 \
  /usr/games/.mozilla/.mozilla/update \
  /usr/games/.mozilla/.mozilla/bashrc
do
  if test -e "$f" || test -L "$f"; then
    chattr -ia -- "$f" 2>/dev/null || true
    chmod 000 -- "$f"
    echo "已禁用：$f"
  fi
done
```


该步骤只处理已确认恶意路径。


如果某个准确文件仍提示 Operation not permitted：


```Bash
lsattr 准确文件路径
chattr -ia 准确文件路径
chmod 000 准确文件路径
```


### **5. 精确终止恶意进程**


不要使用：


    pkill -f /usr/share/python


它可能匹配检查命令或 shell 本身。


使用真实的 /proc/PID/exe：


```Bash
BAD_PIDS=""

for proc in /proc/[0-9]*; do
  pid="$(basename "$proc")"
  exe="$(readlink "$proc/exe" 2>/dev/null)" || continue
  exe="$(printf '%s\n' "$exe" | sed 's/ (deleted)$//')"

  case "$exe" in
    /usr/share/python|\
    /usr/games/.mozilla/.mozilla/h64|\
    /usr/games/.mozilla/.mozilla/run64|\
    /usr/games/.mozilla/.mozilla/update|\
    /usr/games/.mozilla/.mozilla/bashrc)
      echo "发现恶意进程：PID=$pid EXE=$exe"
      BAD_PIDS="$BAD_PIDS $pid"
      ;;
  esac
done

if test -n "$BAD_PIDS"; then
  kill -STOP $BAD_PIDS
  kill -KILL $BAD_PIDS
  echo "已终止：$BAD_PIDS"
else
  echo "当前没有已知恶意进程"
fi
```


如果进程被杀后持续重新出现：


1. 立即从上游断开公网。
2. 不再尝试反复 kill。
3. 停止继续运行敏感任务。
4. 准备停机重装。

### **6. 删除所有用户 cron 中的准确恶意行**


该命令会为每个有 crontab 的用户保存一个 before 文件，只删除包含两个已确认恶意路径的行，并保留其他正常任务。


```Bash
while IFS=: read -r user unused; do
  before="$Q/crontab-$user.before"
  after="$Q/crontab-$user.after"

  if crontab -u "$user" -l > "$before" 2>/dev/null; then
    awk '
      index($0, "/usr/games/.mozilla/.mozilla/update") == 0 &&
      index($0, "/usr/share/python") == 0
      { print }
    ' "$before" > "$after"

    if ! cmp -s "$before" "$after"; then
      crontab -u "$user" "$after"
      echo "已清理用户 $user 的恶意 cron"
    fi
  fi
done < /etc/passwd
```


检查 5 个用户和 root：


```Bash
for user in root ubuntu user_0 user_a user_b user_c; do
  echo "===== $user ====="
  crontab -u "$user" -l 2>&1
done
```


结果中不应再出现：


- /usr/games/.mozilla/.mozilla/update
- /usr/share/python

不要执行 crontab -r，它会删除整个 crontab。


### **7. 隔离异常 cron、矿机和恶意目录**


```Bash
if test -e /etc/cron.hourly/0 || test -L /etc/cron.hourly/0; then
  chattr -ia -- /etc/cron.hourly/0
  chmod 000 -- /etc/cron.hourly/0
  mv -- /etc/cron.hourly/0 "$Q/etc-cron.hourly-0"
  echo "已隔离：/etc/cron.hourly/0"
fi

if test -e /usr/share/python || test -L /usr/share/python; then
  mv -- /usr/share/python "$Q/usr-share-python"
  echo "已隔离：/usr/share/python"
fi

if test -e /usr/games/.mozilla || test -L /usr/games/.mozilla; then
  mv -- /usr/games/.mozilla "$Q/usr-games-dotmozilla"
  echo "已隔离：/usr/games/.mozilla"
fi

chmod -R go-rwx "$Q"
ls -la "$Q"
```


不要删除 Q。它是紧急回滚副本。


### **8. 创建不可执行占位物**


目的是阻止 PET 或残余脚本重新创建相同路径。该措施不能阻挡仍然拥有 root 的主动攻击者。


```Bash
if test ! -e /usr/share/python && test ! -L /usr/share/python; then
  install -m 000 -o root -g root /dev/null /usr/share/python
  chattr +i /usr/share/python
fi

if test ! -e /usr/games/.mozilla && test ! -L /usr/games/.mozilla; then
  install -d -m 000 -o root -g root /usr/games/.mozilla
  chattr +i /usr/games/.mozilla
fi
```


验证：


```Bash
file /usr/share/python
stat -c '%A %a %U:%G %s %n' /usr/share/python
lsattr /usr/share/python /usr/games/.mozilla
run-parts --test /etc/cron.hourly
```


预期：


- /usr/share/python 显示 empty。
- 文件大小是 0。
- 权限是 000。
- lsattr 输出包含 i。
- run-parts 不再显示 /etc/cron.hourly/0。

### **9. 再次检查残余持久化**


```Bash
grep -RInE --binary-files=without-match \
  '/usr/share/python|/usr/games/\.mozilla|time\.justnames\.in|pci\.sh|ssh\.fail|sshd\.run' \
  /etc/cron* \
  /var/spool/cron \
  /etc/systemd \
  /lib/systemd/system \
  /usr/lib/systemd/system \
  /root/.config/systemd \
  /home/*/.config/systemd \
  /etc/rc.local \
  /root/.bashrc \
  /root/.profile \
  /home/*/.bashrc \
  /home/*/.profile \
  2>/dev/null
```


注意：


- 如果只命中人为写入的说明文字，需要人工判断。
- 如果命中 cron、systemd、rc.local 或用户启动脚本，暂时不要重新打开 VS Code。
- 不要批量 rm -rf。
- 只处理经过确认的准确恶意行。

### **10. 移除 nobody 的 sudo 权限**


先检查 sudoers：


```Bash
visudo -c
getent group sudo
```


visudo -c 必须成功。


如果 sudo 组中包含 nobody：


```Bash
if getent group sudo | grep -Eq '[:,]nobody(,|$)'; then
  gpasswd -d nobody sudo
fi

getent group sudo
```


最后输出中不应再出现 nobody。


如果 gpasswd 成功但 getent 仍然显示 nobody，可能存在 LDAP 或其他 NSS 用户源，应停止并联系系统管理员。


### **11. 核对 SSH 公钥**


```Bash
for f in /root/.ssh/authorized_keys /home/*/.ssh/authorized_keys; do
  test -f "$f" || continue
  echo "===== $f ====="
  ssh-keygen -lf "$f"
done
```

核查 `sudo` 组与各用户 `authorized_keys` 指纹的脱敏输出示例：

```Bash
# 确认 nobody 已移出 sudo 组
getent group sudo
# sudo:x:27:ubuntu,user_a,user_b,user_c

# 枚举所有账号的 SSH 公钥指纹并逐条人工核验
for f in /root/.ssh/authorized_keys /home/*/.ssh/authorized_keys; do
  test -f "$f" || continue
  echo "===== $f ====="
  ssh-keygen -lf "$f"
done

# 输出示例（已脱敏）：
# ===== /root/.ssh/authorized_keys =====
# 2048 SHA256:<REDACTED_FINGERPRINT_1> (RSA)
# ===== /home/user_a/.ssh/authorized_keys =====
# 256  SHA256:<REDACTED_FINGERPRINT_2> user_a@workstation (ED25519)
```

核验原则：

- 仅保留本人及各账号所有者通过可信带外渠道明确认领的 ED25519 / RSA 公钥；
- 凡是无注释、来源不明或不属于对应用户的公钥一律移除；
- 删除任何未确认的 key 前，务必保持当前已登录的 SSH 窗口不断开，防止误锁。


### **12. 禁止 root 直接 SSH 和 SSH 密码登录**


这不会禁止管理员操作。


以后使用：


```Bash
ssh user_0@服务器管理IP
sudo -i
```


即可获得 root shell。


配置含义：


- PermitRootLogin no：禁止 ssh root@服务器。
- PasswordAuthentication no：禁止所有用户通过 SSH 密码登录。
- 公钥登录不受影响。
- sudo -i 默认验证 user_0 自己的密码，不需要 root 密码。
- 该配置不会锁定 root 本地账号，也不会删除 root 密码。

开始前确认当前旧 SSH 窗口保持打开，并且第二个 user_0 窗口已成功执行 sudo -i。


创建配置：


```Bash
install -d -m 0755 /etc/ssh/sshd_config.d

cat > /etc/ssh/sshd_config.d/00-emergency-hardening.conf <<'EOF'
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
EOF

chmod 0600 /etc/ssh/sshd_config.d/00-emergency-hardening.conf
```


检查并重载：


```Bash
if /usr/sbin/sshd -t; then
  systemctl reload ssh
  echo "SSH 已安全重载"
else
  echo "SSH 配置有错误；未重载"
fi
```


检查实际生效配置：


```Bash
/usr/sbin/sshd -T |
  grep -E '^(permitrootlogin|passwordauthentication|kbdinteractiveauthentication|permitemptypasswords) '
```


预期：


    permitrootlogin no

    passwordauthentication no

    kbdinteractiveauthentication no

    permitemptypasswords no


随后新开第三个窗口：


```Bash
ssh user_0@服务器管理IP
sudo -v
sudo -i
whoami
```


最后必须输出 root。成功前不要关闭旧窗口。


#### **12.1 SSH 修改失败时回滚**


如果新窗口无法登录，使用仍然打开的旧窗口：


```Bash
rm -f /etc/ssh/sshd_config.d/00-emergency-hardening.conf
/usr/sbin/sshd -t
systemctl reload ssh
```


#### **12.2 将来临时恢复 root 公钥登录**


只要 user_0 的公钥和 sudo 正常，可以随时：


```Bash
ssh user_0@服务器管理IP
sudo -i
```


然后改为仅允许 root 公钥登录：


```Bash
cat > /etc/ssh/sshd_config.d/00-emergency-hardening.conf <<'EOF'
PermitRootLogin prohibit-password
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitEmptyPasswords no
EOF

/usr/sbin/sshd -t
systemctl reload ssh
```


PermitRootLogin prohibit-password 允许 root 使用 SSH 公钥，但仍禁止 root 密码登录。


不要使用下面的组合：


    PermitRootLogin yes

    PasswordAuthentication yes


它通常会同时恢复 root 和其他用户的 SSH 密码登录，风险很高。


### **13. 验证 CPU 和恶意进程**


```Bash
uptime
ps -eo user,pid,ppid,%cpu,%mem,etime,args --sort=-%cpu | head -n 25
```


检查准确恶意可执行路径：


```Bash
FOUND=""

for proc in /proc/[0-9]*; do
  pid="$(basename "$proc")"
  exe="$(readlink "$proc/exe" 2>/dev/null)" || continue

  case "$exe" in
    /usr/share/python|\
    /usr/games/.mozilla/.mozilla/h64|\
    /usr/games/.mozilla/.mozilla/run64|\
    /usr/games/.mozilla/.mozilla/update|\
    /usr/games/.mozilla/.mozilla/bashrc)
      echo "ALERT: PID=$pid EXE=$exe"
      FOUND=yes
      ;;
  esac
done

if test -z "$FOUND"; then
  echo "OK：未发现准确路径匹配的恶意进程"
fi
```


确认：


- 没有 ALERT。
- load 回落到符合当前训练任务规模的水平。
- 没有未知进程持续占用异常 CPU 或内存。

之后可以重新连接 VS Code。暂时继续保留：


    "python.analysis.indexing": false


PET 即使再次尝试 /usr/share/python，也只会立即得到权限错误，不会启动矿机。


### **14. 从干净电脑吊销高风险凭据**


不要在失陷服务器上生成或保存新的长期凭据。


在另一台干净电脑上优先处理：


- 花生壳账号、设备和公网映射。
- Tailscale 节点及可复用 auth key。
- 服务器上保存的出站 SSH 私钥和 deploy key。
- GitHub、GitLab、Gitee PAT。
- 云服务、数据库、对象存储和 API key。
- Hugging Face、Weights & Biases、SwanLab token。
- .env、.netrc、AWS、GCP、Docker、Kubernetes 凭据。
- IPMI、BMC、iDRAC 管理密码。

如果本人已确认的 ED25519 / RSA 私钥始终只存在于干净客户端，服务器中仅保存公钥，则公钥曝光不会直接泄露私钥；若私钥曾保存在失陷服务器或开启过 SSH agent forwarding，则必须立即轮换。


### **15. 继续运行实验时的硬性限制**


- 将该服务器上的新实验结果标记为“失陷主机临时结果”。
- 关键论文结果在重装后复跑。
- 定期将源码、配置、日志和 checkpoint 复制到独立可信存储。
- 不在服务器保存新的高权限 API token 或 SSH 私钥。
- 尽量不处理特别敏感或尚未公开的数据。
- 容器、Conda 和普通用户权限不能抵御宿主机 root。
- 每天检查 CPU、网络连接、cron、systemd 和已知 IOC 路径。
- 不要删除 /root/emergency-quarantine-\*，直到最终重装完成。

### **16. 每日快速检查**


#### **16.1 占位物仍然存在**


```Bash
sudo stat -c '%A %a %U:%G %s %n' /usr/share/python
sudo lsattr /usr/share/python /usr/games/.mozilla
sudo run-parts --test /etc/cron.hourly
```


预期：


- /usr/share/python 大小为 0、权限为 000。
- 两个占位物仍有 immutable 的 i。
- /etc/cron.hourly/0 不存在。

#### **16.2 cron 没有恶意路径**


```Bash
sudo grep -RInE --binary-files=without-match \
  '/usr/share/python|/usr/games/\.mozilla' \
  /etc/cron* /var/spool/cron \
  2>/dev/null
```


正常应无输出。


#### **16.3 nobody 不在 sudo**


```Bash
getent group sudo
```


输出中不应有 nobody。


#### **16.4 SSH 配置仍然生效**


```Bash
sudo /usr/sbin/sshd -T |
  grep -E '^(permitrootlogin|passwordauthentication|kbdinteractiveauthentication|permitemptypasswords) '
```


#### **16.5 CPU 和网络**


```Bash
uptime
ps -eo user,pid,ppid,%cpu,%mem,etime,args --sort=-%cpu | head -n 25
sudo ss -plantue
```


### **17. 必须停止实验并停机的条件**


出现任一情况时，不再适合继续应急运行：


- /usr/share/python 占位物被删除或替换。
- /usr/games/.mozilla 占位目录被删除或替换。
- 已知恶意进程重新出现。
- 恶意 cron 重新出现。
- 出现新的未知 root systemd 服务。
- 出现新的未知 SUID 文件。
- nobody 再次进入 sudo。
- SSH authorized_keys 出现无人确认的新 key。
- root 下仍无法 chmod、chattr、kill 或移动恶意文件。
- 服务器继续主动连接未知公网地址。
- 实验源码、数据、指标或 checkpoint 出现无法解释的变化。

该应急方案只能暂时维持业务。最终仍应在可安排的维护窗口中完成 OS 重装、凭据轮换和数据审查。
