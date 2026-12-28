---
title: "内网 GPU 服务器通过跳板机搭建反向 SSH 隧道（autossh + systemd）"
date: 2026-04-12
summary: "完整梳理无公网 IP 的实验室 GPU 服务器如何通过跳板机配置双向密钥、autossh 保活、systemd 开机自启以及 Remote-SSH / Jupyter 转发（已脱敏）。"
tags:
  - "Linux"
  - "SSH隧道"
  - "autossh"
  - "systemd"
  - "内网穿透"
featured: false
order: 4
---
# 内网 GPU 服务器通过跳板机搭建反向 SSH 隧道（autossh + systemd）

## 学校 GPU 服务器通过阿里云反向 SSH 访问：新版完整笔记


### 适用场景


这份笔记适用于下面这种情况：


- 学校 GPU 服务器在内网，校外不能直接访问。
- 你有一台阿里云 ECS，带公网 IP。
- 学校 GPU 服务器可以主动访问公网。
- 你希望在校外通过阿里云跳板访问学校 GPU 服务器。
- 不想把学校服务器的 SSH 端口直接暴露到公网。
- 希望学校服务器重启后，反向 SSH 隧道能自动恢复，不再依赖 tmux 手工维持进程。

---


### 0. 最终目标


最终实现的链路如下：


```Plain Text
你的 Windows 电脑
        |
        | ssh -J / ProxyJump
        v
阿里云 ECS：<YOUR_VPS_IP>
        |
        | 127.0.0.1:<TUNNEL_PORT> 反向端口
        v
学校 GPU 服务器：127.0.0.1:22
```


也就是说：


1. 学校 GPU 服务器主动连接阿里云。
2. 在阿里云本机创建一个只监听 `127.0.0.1:<TUNNEL_PORT>` 的反向端口。
3. 你从 Windows 电脑先跳到阿里云，再通过阿里云本机的 `127.0.0.1:<TUNNEL_PORT>` 进入学校 GPU 服务器。

---


### 1. 三台机器的角色


#### 1.1 Windows 电脑


作用：


- 你平时真正使用的电脑。
- 用 VS Code、Termius、PowerShell、CMD 等客户端连接远程服务器。

本机私钥路径：


```PowerShell
C:\Users\<USER>\.ssh\id_rsa
```


这把私钥用于：


```Plain Text
Windows 电脑 -> 学校 GPU 服务器
```


---


#### 1.2 阿里云 ECS


作用：


- 公网跳板机。
- 公网 IP：

```Plain Text
<YOUR_VPS_IP>
```


建议只开放 SSH 端口，不要开放 `<TUNNEL_PORT>`。


---


#### 1.3 学校 GPU 服务器


作用：


- 真正要访问和使用的目标机器。
- 主动连接阿里云，建立反向 SSH 隧道。
- 当前用户名占位符：

```Plain Text
<GPU_USER>
```

下文命令与配置中的 `/home/<GPU_USER>` 与 `User=<GPU_USER>` 均需替换为实际登录用户名。


---


### 2. 两套 SSH 身份不要搞混


这一步非常重要。


#### 2.1 Windows 电脑登录学校 GPU 服务器


这套身份用于你日常登录学校服务器。


私钥在 Windows 电脑上：


```PowerShell
C:\Users\<USER>\.ssh\id_rsa
```


学校 GPU 服务器的 `~/.ssh/authorized_keys` 里应该有这把私钥对应的公钥。


---


#### 2.2 学校 GPU 服务器连接阿里云 tunnel 用户


这套身份只用于建立反向隧道。


私钥在学校 GPU 服务器上：


```Bash
/home/<GPU_USER>/.ssh/id_ed25519_tunnel
```


公钥放在阿里云的：


```Bash
/home/tunnel/.ssh/authorized_keys
```


这套密钥和 Windows 上的 `id_rsa` 不是同一把。


---


### 3. 阿里云服务器配置


下面所有命令都在阿里云 ECS 上执行。


先登录阿里云：


```Bash
ssh <JUMP_USER>@<YOUR_VPS_IP>
```


---


### 4. 在阿里云上创建 tunnel 用户


创建专门用于反向隧道的用户：


```Bash
adduser tunnel
mkdir -p /home/tunnel/.ssh
touch /home/tunnel/.ssh/authorized_keys
chmod 700 /home/tunnel/.ssh
chmod 600 /home/tunnel/.ssh/authorized_keys
chown -R tunnel:tunnel /home/tunnel/.ssh

tunnel-user-a
mkdir -p /home/tunnel-user-a/.ssh
touch /home/tunnel-user-a/.ssh/authorized_keys
chmod 700 /home/tunnel-user-a/.ssh
chmod 600 /home/tunnel-user-a/.ssh/authorized_keys
chown -R tunnel-user-a:tunnel-user-a /home/tunnel-user-a/.ssh
```

> 多节点扩展时，可为第二台节点分配独立的隧道用户（如 `tunnel-node2`）和独立转发端口（`<TUNNEL_PORT_2>`）。


检查用户是否创建成功：


```Bash
id tunnel
```


正常会看到类似：


```Plain Text
uid=1001(tunnel) gid=1001(tunnel) groups=1001(tunnel)
```


---


### 5. 配置阿里云 SSH 服务


备份 SSH 配置：


```Bash
cp /etc/ssh/sshd_config /etc/ssh/sshd_config.bak.$(date +%F-%H%M%S)
```


编辑配置：


```Bash
vi /etc/ssh/sshd_config
```


在文件末尾追加：


```Plain Text
GatewayPorts no

Match User tunnel
    AllowTcpForwarding remote
    PermitListen 127.0.0.1:<TUNNEL_PORT>
    X11Forwarding no
    PermitTTY no
    MaxSessions 0
```


> 备注：为 `user_d` 在阿里云跳板机增加独立登录用户并共用同一 tunnel 时，可追加如下 `Match` 配置块：


```Plain Text
Match User jump-user                                                                                                                                                  
  PasswordAuthentication no                                                                                                                                        
  AllowTcpForwarding local                                                                                                                                         
  PermitOpen 127.0.0.1:<TUNNEL_PORT>                                                                                                                                       
  AllowAgentForwarding no                                                                                                                                          
  X11Forwarding no                                                                                                                                                 
  PermitTTY no                                                                                                                                                     
  MaxSessions 0  
```

> 备注：第二台节点服务器可分配独立监听端口 `<TUNNEL_PORT_2>`。

说明：

- `GatewayPorts no`：反向端口默认不暴露到公网。
- `PermitListen 127.0.0.1:<TUNNEL_PORT>`：只允许 tunnel 用户在阿里云本机监听 `127.0.0.1:<TUNNEL_PORT>`。
- `PermitTTY no`：tunnel 用户不能拿交互式终端。
- `MaxSessions 0`：进一步限制 tunnel 用户用途。

保存后检查配置语法：

```Bash
sshd -t
```


如果没有任何输出，说明语法正确。


重载 SSH 服务：

```Bash
systemctl reload sshd
```


如果报错，再试：

```Bash
systemctl reload ssh
```


---


### 6. 阿里云安全组配置


阿里云安全组只需要开放 SSH 端口，例如：


```Plain Text
22
```


建议来源地址只允许你自己的公网 IP。


不要开放：


```Plain Text
<TUNNEL_PORT>
```


原因：


- `<TUNNEL_PORT>` 应该只监听在阿里云本机 `127.0.0.1`。
- 外部公网不应该直接访问 `<TUNNEL_PORT>`。
- 正确做法是通过 `ssh -J` 先经跳板机中转，再由跳板机本机访问 `127.0.0.1:<TUNNEL_PORT>`。

---


### 7. 学校 GPU 服务器生成隧道密钥


下面所有命令都在学校 GPU 服务器上执行。


先确认当前用户：


```Bash
whoami
```


应输出：


```Plain Text
<GPU_USER>
```


生成专门用于反向隧道的密钥：


```Bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_tunnel -C "school-to-aliyun-tunnel"
```


如果问：


```Plain Text
Enter passphrase (empty for no passphrase):
```


为了让 systemd 开机自动启动，建议这里直接回车，不设置密码。


生成后会得到：


```Bash
~/.ssh/id_ed25519_tunnel
~/.ssh/id_ed25519_tunnel.pub
```


设置权限：


```Bash
chmod 700 ~/.ssh
chmod 600 ~/.ssh/id_ed25519_tunnel
```


查看公钥：


```Bash
cat ~/.ssh/id_ed25519_tunnel.pub
```


复制完整的一整行，例如：


```Plain Text
ssh-ed25519 AAAA...<YOUR_PUBLIC_KEY> user@host...... school-to-aliyun-tunnel
```


---


### 8. 把学校服务器公钥加入阿里云 tunnel 用户


回到阿里云服务器。


编辑：


```Bash
vi /home/tunnel/.ssh/authorized_keys
```


加入一整行：


```Plain Text
restrict,port-forwarding,permitlisten="127.0.0.1:<TUNNEL_PORT>" ssh-ed25519 AAAA...<YOUR_PUBLIC_KEY> user@host...... school-to-aliyun-tunnel
```


注意：


- `AAAAC3Nza...` 替换成学校 GPU 服务器上 `id_ed25519_tunnel.pub` 的完整内容。
- 必须是一整行。
- 不要手动换行。
- `permitlisten="127.0.0.1:<TUNNEL_PORT>"` 要和 sshd_config 里的 `PermitListen` 对应。

设置权限：


```Bash
chown tunnel:tunnel /home/tunnel/.ssh/authorized_keys
chmod 600 /home/tunnel/.ssh/authorized_keys
```


检查：


```Bash
cat /home/tunnel/.ssh/authorized_keys
```


---


### 9. 学校服务器手工测试反向隧道


回到学校 GPU 服务器。


执行：


```Bash
ssh -vNT \
  -i ~/.ssh/id_ed25519_tunnel \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=60 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:<TUNNEL_PORT>:127.0.0.1:22 \
  tunnel@<YOUR_VPS_IP>
```


如果第一次连接阿里云，可能会提示：


```Plain Text
The authenticity of host '<YOUR_VPS_IP>' can't be established.
Are you sure you want to continue connecting (yes/no/[fingerprint])?
```


输入：


```Plain Text
yes
```


成功后，命令会一直停在那里不退出。


这是正常的，说明隧道正在前台保持连接。


成功时常见输出类似：


```Plain Text
Authenticated to <YOUR_VPS_IP>
remote forward success for: listen 127.0.0.1:<TUNNEL_PORT>, connect 127.0.0.1:22
```


不要按 `Ctrl+C`，除非你只是临时测试完要退出。


---


### 10. 在阿里云上验证 `<TUNNEL_PORT>` 是否建立


另开一个终端登录阿里云：


```Bash
ssh <JUMP_USER>@<YOUR_VPS_IP>
```


执行：


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


成功时会看到类似：


```Plain Text
LISTEN 0 128 127.0.0.1:<TUNNEL_PORT> ...
```


这说明：


- 阿里云本机已经监听 `127.0.0.1:<TUNNEL_PORT>`。
- 这个端口背后转发到学校 GPU 服务器的 `127.0.0.1:22`。

---


### 11. Windows 日常登录命令


在 Windows 电脑上执行：


```PowerShell
ssh -J <JUMP_USER>@<YOUR_VPS_IP> -i C:\Users\<USER>\.ssh\id_rsa -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


解释：


- `-J <JUMP_USER>@<YOUR_VPS_IP>`：先登录阿里云跳板机。
- `-i C:\Users\<USER>\.ssh\id_rsa`：使用 Windows 上登录学校服务器的私钥。
- `-p <TUNNEL_PORT> <GPU_USER>@127.0.0.1`：让阿里云本机访问 `127.0.0.1:<TUNNEL_PORT>`，最终进入学校服务器。

如果这条命令能成功，说明链路已经打通。


---


### 12. 不推荐长期依赖 tmux


tmux 可以用于临时调试，例如：


```Bash
tmux new -s reverse_ssh
```


然后在 tmux 里运行：


```Bash
ssh -NT \
  -i ~/.ssh/id_ed25519_tunnel \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=60 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:<TUNNEL_PORT>:127.0.0.1:22 \
  tunnel@<YOUR_VPS_IP>
```


退出但不关闭会话：


```Plain Text
Ctrl+b 然后按 d
```


重新进入：


```Bash
tmux attach -t reverse_ssh
```


但是：


```Plain Text
tmux 只适合临时测试，不适合作为长期稳定方案。
```


原因：


- 服务器重启后，tmux 会话会消失。
- tmux 里的 ssh -R 进程也会消失。
- 如果你完全依赖这个进程，重启后就无法远程访问学校服务器。
- 正确的长期方案是 systemd + autossh。

---


### 13. 安装 autossh


下面回到学校 GPU 服务器上执行。


安装：


```Bash
sudo apt update
sudo apt install -y autossh
```


检查路径：


```Bash
which autossh
```


正常输出：


```Plain Text
/usr/bin/autossh
```


---


### 14. 确认阿里云主机指纹已写入 known_hosts


systemd 后台启动时不能手动输入 `yes`，所以要提前让当前用户接受阿里云主机指纹。


检查：


```Bash
ssh-keygen -F <YOUR_VPS_IP>
```


如果没有输出，可以执行：


```Bash
ssh-keyscan -H <YOUR_VPS_IP> >> ~/.ssh/known_hosts
```


再检查：


```Bash
ssh-keygen -F <YOUR_VPS_IP>
```


应该能看到记录。


---


### 15. 创建反向隧道启动脚本


在学校 GPU 服务器上执行：


```Bash
mkdir -p ~/bin
nano ~/bin/reverse-ssh-tunnel.sh
```


如果没有 nano，用 vi：


```Bash
vi ~/bin/reverse-ssh-tunnel.sh
```


写入以下内容：


```Bash
#!/usr/bin/env bash

exec /usr/bin/autossh -M 0 -NT \
  -i /home/<GPU_USER>/.ssh/id_ed25519_tunnel \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=60 \
  -o ServerAliveCountMax=3 \
  -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile=/home/<GPU_USER>/.ssh/known_hosts \
  -R 127.0.0.1:<TUNNEL_PORT>:127.0.0.1:22 \
  tunnel@<YOUR_VPS_IP>
```


保存后赋予执行权限：


```Bash
chmod 700 ~/bin/reverse-ssh-tunnel.sh
```


检查：


```Bash
ls -l ~/bin/reverse-ssh-tunnel.sh
cat ~/bin/reverse-ssh-tunnel.sh
```


重点确认：


```Plain Text
-i /home/<GPU_USER>/.ssh/id_ed25519_tunnel
-R 127.0.0.1:<TUNNEL_PORT>:127.0.0.1:22
tunnel@<YOUR_VPS_IP>
```


---


### 16. 创建 systemd 服务


> 说明：以下为系统级 `systemd`（需 `sudo` 权限）配置方案；若无管理员权限，可改用后文的用户级 `systemd --user` 方案。


在学校 GPU 服务器上执行：


```Bash
sudo nano /etc/systemd/system/reverse-ssh-tunnel.service
```


如果没有 nano，用 vi：


```Bash
sudo vi /etc/systemd/system/reverse-ssh-tunnel.service
```


写入：


```TOML
[Unit]
Description=Reverse SSH tunnel from school GPU server to Aliyun
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=<GPU_USER>
WorkingDirectory=/home/<GPU_USER>
Environment="AUTOSSH_GATETIME=0"
Environment="AUTOSSH_LOGLEVEL=7"
ExecStart=/home/<GPU_USER>/bin/reverse-ssh-tunnel.sh
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```


注意：


- 不要写 `StartLimitIntervalSec=0`。
- 某些旧版本 systemd 不认识 `[Service]` 里的 `StartLimitIntervalSec`，会出现警告。
- 当前成功配置中已经删除这一行。

---


### 17. 检查 systemd 服务文件


执行：


```Bash
sudo systemd-analyze verify /etc/systemd/system/reverse-ssh-tunnel.service
```


如果没有输出，说明没有明显问题。


如果出现：


```Plain Text
/lib/systemd/system/snapd.service:23: Unknown key name 'RestartMode' in section 'Service', ignoring.
```


这个是 `snapd.service` 的警告，和你的 `reverse-ssh-tunnel.service` 无关，可以先忽略。


如果出现：


```Plain Text
/etc/systemd/system/reverse-ssh-tunnel.service:15: Unknown key name 'StartLimitIntervalSec' in section 'Service', ignoring.
```


说明你的服务文件里还有：


```TOML
StartLimitIntervalSec=0
```


解决：


```Bash
sudo nano /etc/systemd/system/reverse-ssh-tunnel.service
```


删除：


```TOML
StartLimitIntervalSec=0
```


然后重新检查。


---


### 18. 重新加载 systemd


执行：


```Bash
sudo systemctl daemon-reload
```


---


### 19. 设置开机自启


这里分两种情况。


---


#### 19.1 当前没有 tmux 手工隧道占用 `<TUNNEL_PORT>`


如果你当前没有手工运行 `ssh -R 127.0.0.1:<TUNNEL_PORT>...`，可以直接执行：


```Bash
sudo systemctl enable --now reverse-ssh-tunnel.service
```


查看状态：


```Bash
sudo systemctl status reverse-ssh-tunnel.service --no-pager
```


如果看到：


```Plain Text
Active: active (running)
```


说明服务正在运行。


---


#### 19.2 当前 tmux 里已经有旧隧道占用 `<TUNNEL_PORT>`


这是实际部署时更常见的情况。


如果你当前是靠 tmux 里的旧 `ssh -R` 维持远程访问，那么阿里云上的 `<TUNNEL_PORT>` 已经被旧隧道占用。


这时不要执行：


```Bash
sudo systemctl enable --now reverse-ssh-tunnel.service
```


也不要执行：


```Bash
sudo systemctl start reverse-ssh-tunnel.service
```


否则新服务可能因为抢不到 `<TUNNEL_PORT>` 而启动失败。


正确做法是只设置开机自启：


```Bash
sudo systemctl enable reverse-ssh-tunnel.service
```


确认：


```Bash
systemctl is-enabled reverse-ssh-tunnel.service
```


正常输出：


```Plain Text
enabled
```


这表示：


- 当前这次运行周期里，还是由 tmux 里的旧隧道维持连接。
- 下次重启后，tmux 会消失。
- systemd 会自动启动 `reverse-ssh-tunnel.service`。
- 新的反向隧道会自动占用 `<TUNNEL_PORT>`。

---


### 20. 重启前最终检查


在学校 GPU 服务器上执行：


```Bash
ls -l /home/<GPU_USER>/bin/reverse-ssh-tunnel.sh
ls -l /home/<GPU_USER>/.ssh/id_ed25519_tunnel
which autossh
systemctl is-enabled reverse-ssh-tunnel.service
sudo systemd-analyze verify /etc/systemd/system/reverse-ssh-tunnel.service
```


应满足：


- `reverse-ssh-tunnel.sh` 存在且可执行。
- `id_ed25519_tunnel` 存在且权限安全。
- `autossh` 路径为 `/usr/bin/autossh`。
- `reverse-ssh-tunnel.service` 是 `enabled`。
- `systemd-analyze verify` 没有你的服务文件相关错误。

---


### 21. 重启学校 GPU 服务器


确认前面都没问题后，再执行：


```Bash
sudo reboot
```


重启后：


- 原来的 tmux 会话会消失。
- 原来的手工 ssh -R 进程会消失。
- systemd 会自动启动 `reverse-ssh-tunnel.service`。
- 学校服务器会主动重新连接阿里云。
- 阿里云本机应该重新出现 `127.0.0.1:<TUNNEL_PORT>`。

---


### 22. 重启后在阿里云验证


登录阿里云：


```Bash
ssh <JUMP_USER>@<YOUR_VPS_IP>
```


检查：


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


如果成功，会看到类似：


```Plain Text
LISTEN 0 128 127.0.0.1:<TUNNEL_PORT> ...
```


---


### 23. 重启后从 Windows 登录学校服务器


在 Windows 上执行：


```PowerShell
ssh -J <JUMP_USER>@<YOUR_VPS_IP> -i C:\Users\<USER>\.ssh\id_rsa -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


如果能进入学校服务器，说明 systemd 自启动隧道配置成功。


以后就不需要长期维护 tmux 里的 ssh -R 进程了。


---


### 24. 回到学校服务器后检查服务状态


登录学校服务器后执行：


```Bash
sudo systemctl status reverse-ssh-tunnel.service --no-pager
```


正常应看到：


```Plain Text
Active: active (running)
```


查看最近日志：


```Bash
sudo journalctl -u reverse-ssh-tunnel.service -n 80 --no-pager
```


实时查看日志：


```Bash
sudo journalctl -u reverse-ssh-tunnel.service -f
```


---


### 25. 成功后可以关闭 tmux 旧隧道


如果你已经确认：


- 阿里云上 `<TUNNEL_PORT>` 存在；
- Windows 可以通过 `<TUNNEL_PORT>` 登录学校服务器；
- `reverse-ssh-tunnel.service` 状态为 active；
- `systemctl is-enabled reverse-ssh-tunnel.service` 输出 enabled；

那么就不需要再维护 tmux 里的旧隧道。


查看 tmux 会话：


```Bash
tmux ls
```


如果旧会话名是 `reverse_ssh`，可以关闭：


```Bash
tmux kill-session -t reverse_ssh
```


如果会话名不是 `reverse_ssh`，用 `tmux ls` 看到的实际名称替换。


---


### 26. 日常维护命令


#### 26.1 查看服务状态


```Bash
sudo systemctl status reverse-ssh-tunnel.service --no-pager
```


---


#### 26.2 查看是否开机自启


```Bash
systemctl is-enabled reverse-ssh-tunnel.service
```


正常：


```Plain Text
enabled
```


---


#### 26.3 启动服务


```Bash
sudo systemctl start reverse-ssh-tunnel.service
```


---


#### 26.4 停止服务


```Bash
sudo systemctl stop reverse-ssh-tunnel.service
```


---


#### 26.5 重启服务


```Bash
sudo systemctl restart reverse-ssh-tunnel.service
```


---


#### 26.6 禁用开机自启


```Bash
sudo systemctl disable reverse-ssh-tunnel.service
```


---


#### 26.7 查看最近日志


```Bash
sudo journalctl -u reverse-ssh-tunnel.service -n 100 --no-pager
```


---


#### 26.8 实时查看日志


```Bash
sudo journalctl -u reverse-ssh-tunnel.service -f
```


---


#### 26.9 在阿里云检查反向端口


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


---


### 27. Windows SSH config 推荐配置


为了避免每次输入很长的命令，可以在 Windows 上编辑：


```PowerShell
C:\Users\<USER>\.ssh\config
```


加入：


```Plain Text
Host aliyun-jump
    HostName <YOUR_VPS_IP>
    User <JUMP_USER>
    Port 22

Host school-gpu
    HostName 127.0.0.1
    User <GPU_USER>
    Port <TUNNEL_PORT>
    IdentityFile C:/Users/<USER>/.ssh/id_rsa
    IdentitiesOnly yes
    ProxyJump aliyun-jump
    ServerAliveInterval 60
    ServerAliveCountMax 3
```


保存后在 Windows 终端测试：


```PowerShell
ssh school-gpu
```


如果能登录，说明配置成功。


之后 VS Code Remote-SSH 也可以直接选择：


```Plain Text
school-gpu
```


---


### 28. VS Code Remote-SSH 使用方式


前提：


- Windows 上的 `C:\Users\<USER>\.ssh\config` 已经写好。
- `ssh school-gpu` 在 PowerShell 或 CMD 中能成功。

步骤：


1. 打开 VS Code。
2. 安装 `Remote - SSH` 扩展。
3. 按 `Ctrl + Shift + P`，输入 `Remote-SSH: Connect to Host...`。
4. 选择 `school-gpu`。
5. 远端平台选择 Linux，连接成功后即可打开远程目录。

常见问题：


- 如果 SSH 能通，但 VS Code 连不上，可能是 VS Code Server 下载或安装失败。
- 可以先用普通终端 `ssh school-gpu` 验证底层 SSH 是否正常。
- 底层 SSH 正常后，再排查 VS Code Server。

---


### 29. Termius 使用方式


可以建两个 Host。


#### 29.1 阿里云跳板 Host


名称：


```Plain Text
aliyun-jump
```


配置：


```Plain Text
Address: <YOUR_VPS_IP>
Username: <JUMP_USER>
Port: 22
Authentication: 使用你登录阿里云的认证方式
```


先测试阿里云能否单独连接。


---


#### 29.2 学校 GPU Host


名称：


```Plain Text
school-gpu
```


配置：


```Plain Text
Address: 127.0.0.1
Username: <GPU_USER>
Port: <TUNNEL_PORT>
Authentication: 使用 Windows 上登录学校服务器的私钥 id_rsa
Jump Host / Host Chain: aliyun-jump
```


注意：


目标地址必须是：


```Plain Text
127.0.0.1
```


而不是学校服务器的内网 IP。


原因：


- Termius 先连到阿里云。
- 然后从阿里云本机访问 `127.0.0.1:<TUNNEL_PORT>`。
- `<TUNNEL_PORT>` 背后才是学校 GPU 服务器。

---


### 30. Jupyter / TensorBoard 使用方式


不要把 Jupyter 或 TensorBoard 直接暴露到公网。


正确做法是在 SSH 连接里加本地端口转发。


例如，学校服务器上 Jupyter 运行在：


```Plain Text
127.0.0.1:8888
```


Windows 上执行：


```PowerShell
ssh school-gpu -L 8888:127.0.0.1:8888
```


然后本机浏览器打开：


```Plain Text
http://127.0.0.1:8888
```


如果不用 `ssh config`，完整命令是：


```PowerShell
ssh -J <JUMP_USER>@<YOUR_VPS_IP> -i C:\Users\<USER>\.ssh\id_rsa -L 8888:127.0.0.1:8888 -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


TensorBoard 类似，例如远端 TensorBoard 在 `6006`：


```PowerShell
ssh school-gpu -L 6006:127.0.0.1:6006
```


本机浏览器打开：


```Plain Text
http://127.0.0.1:6006
```


---


### 31. 常见报错与处理


#### 31.1 ssh -NT 一直不退出


这是正常现象。


说明隧道正在前台保持连接。


不要误以为卡住了。


---


#### 31.2 Permission denied (publickey)


可能出现的位置不同，含义也不同。


如果你在阿里云上执行：


```Bash
ssh -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


然后报：


```Plain Text
Permission denied (publickey)
```


这通常不代表隧道坏了。


它说明：


- 阿里云已经能通过 `<TUNNEL_PORT>` 连接到学校服务器；
- 但是学校服务器不信任阿里云本机的私钥。

日常登录应该从 Windows 电脑执行：


```PowerShell
ssh -J <JUMP_USER>@<YOUR_VPS_IP> -i C:\Users\<USER>\.ssh\id_rsa -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


---


#### 31.3 `ss -lntp | grep <TUNNEL_PORT>` 没输出


说明阿里云本机没有监听 `127.0.0.1:<TUNNEL_PORT>`。


可能原因：


- 学校服务器上的隧道服务没启动。
- 学校服务器网络还没起来。
- systemd 服务文件路径写错。
- 私钥路径写错。
- 阿里云 `sshd_config` 没允许 `PermitListen 127.0.0.1:<TUNNEL_PORT>`。
- 阿里云 `authorized_keys` 没写 `permitlisten="127.0.0.1:<TUNNEL_PORT>"`。
- 阿里云 SSH 服务没有 reload。
- 学校服务器还没成功启动完成。

排查：


在学校服务器上：


```Bash
sudo systemctl status reverse-ssh-tunnel.service --no-pager
sudo journalctl -u reverse-ssh-tunnel.service -n 100 --no-pager
```


在阿里云上：


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


---


#### 31.4 `remote port forwarding failed for listen port <TUNNEL_PORT>`


可能原因：


- 阿里云上的 `<TUNNEL_PORT>` 已经被旧的 tmux 隧道占用。
- 有另一个反向隧道进程已经占用了该端口。
- 阿里云不允许 tunnel 用户监听这个端口。

在阿里云上检查：


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


如果已经有监听，说明端口被占用。


如果是旧 tmux 隧道占用，解决方法是：


- 当前运行周期不启动 systemd 服务；
- 只执行 `sudo systemctl enable reverse-ssh-tunnel.service`；
- 重启后旧 tmux 消失，systemd 自动接管。

---


#### 31.5 systemd-analyze verify 出现 snapd 警告


例如：


```Plain Text
/lib/systemd/system/snapd.service:23: Unknown key name 'RestartMode' in section 'Service', ignoring.
```


这个和你的服务无关，可以忽略。


---


#### 31.6 systemd-analyze verify 提示 StartLimitIntervalSec


例如：


```Plain Text
/etc/systemd/system/reverse-ssh-tunnel.service:15: Unknown key name 'StartLimitIntervalSec' in section 'Service', ignoring.
```


解决：


编辑服务文件：


```Bash
sudo nano /etc/systemd/system/reverse-ssh-tunnel.service
```


删除：


```TOML
StartLimitIntervalSec=0
```


重新加载：


```Bash
sudo systemctl daemon-reload
```


重新检查：


```Bash
sudo systemd-analyze verify /etc/systemd/system/reverse-ssh-tunnel.service
```


---


#### 31.7 autossh: command not found


说明没安装 autossh。


Ubuntu / Debian：


```Bash
sudo apt update
sudo apt install -y autossh
```


检查：


```Bash
which autossh
```


---


#### 31.8 apt: command not found


说明系统可能不是 Ubuntu / Debian，可能是 CentOS、Rocky Linux、AlmaLinux、Alibaba Cloud Linux 等。


可以尝试：


```Bash
sudo yum install -y autossh
```


或：


```Bash
sudo dnf install -y autossh
```


---


### 32. 多台学校服务器的扩展方式


如果有第二台学校服务器，可以使用不同的端口和不同的 tunnel 用户。


例如第二台服务器使用：


```Plain Text
tunnel-node2
<TUNNEL_PORT_2>
```


手工测试命令：


```Bash
ssh -vNT \
  -i ~/.ssh/id_ed25519_tunnel_node2 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=60 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:<TUNNEL_PORT_2>:127.0.0.1:22 \
  tunnel-node2@<YOUR_VPS_IP>
```


阿里云 `sshd_config` 增加：


```Plain Text
Match User tunnel-node2
    AllowTcpForwarding remote
    PermitListen 127.0.0.1:<TUNNEL_PORT_2>
    X11Forwarding no
    PermitTTY no
    MaxSessions 0
```


Windows SSH config 可增加：


```Plain Text
Host school-gpu-node2
    HostName 127.0.0.1
    User <GPU_USER>
    Port <TUNNEL_PORT_2>
    IdentityFile C:/Users/<USER>/.ssh/id_rsa
    IdentitiesOnly yes
    ProxyJump aliyun-jump
    ServerAliveInterval 60
    ServerAliveCountMax 3
```


连接：


```PowerShell
ssh school-gpu-node2
```


---


### 33. 和 NVIDIA 驱动重启修复的关系


之前 NVIDIA 报错：


```Plain Text
Failed to initialize NVML: Driver/library version mismatch
NVML library version: 580.159
```


这种问题经常需要重启服务器，重新加载 NVIDIA 内核模块。


但你的远程访问依赖反向 SSH 隧道。


因此正确顺序是：


```Plain Text
先配置 reverse-ssh-tunnel.service 开机自启
确认 systemctl is-enabled 输出 enabled
再 sudo reboot 修 NVIDIA 驱动
重启后用 Windows 重新连接 school-gpu
连接成功后再检查 nvidia-smi
```


重启后检查 NVIDIA：


```Bash
nvidia-smi
```


如果正常显示 GPU 信息，说明驱动问题也可能已经恢复。


---


### 34. 最终最常用命令清单


#### 34.1 Windows 登录学校服务器


```PowerShell
ssh school-gpu
```


或完整命令：


```PowerShell
ssh -J <JUMP_USER>@<YOUR_VPS_IP> -i C:\Users\<USER>\.ssh\id_rsa -p <TUNNEL_PORT> <GPU_USER>@127.0.0.1
```


---


#### 34.2 阿里云检查反向端口


```Bash
ss -lntp | grep <TUNNEL_PORT>
```


---


#### 34.3 学校服务器查看隧道服务


```Bash
sudo systemctl status reverse-ssh-tunnel.service --no-pager
```


---


#### 34.4 学校服务器查看服务日志


```Bash
sudo journalctl -u reverse-ssh-tunnel.service -n 100 --no-pager
```


---


#### 34.5 学校服务器重启隧道服务


```Bash
sudo systemctl restart reverse-ssh-tunnel.service
```


---


#### 34.6 学校服务器确认开机自启


```Bash
systemctl is-enabled reverse-ssh-tunnel.service
```


---


#### 34.7 学校服务器重启


```Bash
sudo reboot
```


---


### 35. 当前最终结论


当前成功方案是：


```Plain Text
学校 GPU 服务器：systemd + autossh 自动维护反向隧道
阿里云 ECS：只作为公网跳板，不直接暴露 `<TUNNEL_PORT>`
Windows 电脑：通过 ssh -J / ProxyJump 连接学校服务器
tmux：只用于临时调试，不再作为长期维护方案
```


只要：


```Bash
systemctl is-enabled reverse-ssh-tunnel.service
```


输出：


```Plain Text
enabled
```


并且重启后 Windows 能重新执行：


```PowerShell
ssh school-gpu
```


成功进入学校服务器，就说明配置完成。


以后不需要再长期维护 tmux 里的 `ssh -R` 进程。
