---
title: "VS Code Remote Python 插件导致服务器进程死循环吃满 CPU 排查"
date: 2026-04-15
summary: "定位远程开发环境下 VS Code / Trae Python 插件异常拉满宿主机 CPU 的根因、止血杀进程与远程缓存清理方案。"
tags:
  - "Linux"
  - "VS Code Remote"
  - "CPU打满"
  - "排障"
featured: false
order: 3
---
# VS Code Remote Python 插件导致服务器进程死循环吃满 CPU 排查

## VS Code Remote / Trae Remote Python 插件异常进程问题排查与解决笔记


### 0. 问题背景


在服务器上使用 VS Code Remote 或 Trae Remote 时，安装 Python 相关插件后，服务器 CPU 占用异常升高，`htop` 中出现大量 Python 相关进程。


典型现象如下：


- 服务器 `load average` 很高；
- `htop` 中出现大量 `/usr/share/python` 进程；
- 每个进程 CPU 占用较高；
- 进程命令类似下面这种：

```Bash
/usr/share/python -c import json, sys; print(...)
```


或者 Trae 中出现类似：


```Bash
/home/user_c/.trae-server/extensions/ms-python.python-2026.4.0-universal/python_files/get_output_via_markers.py
```


这类进程不是普通训练脚本，而是 **VS Code / Trae 的 Python 插件在远程服务器上做解释器探测时异常循环拉起的辅助进程**。


---


### 1. 问题根因判断


本次问题最终确认与 VS Code Python 插件的解释器发现机制有关。


尤其是下面这个配置容易触发问题：


```JSON
{
  "python.locator": "native"
}
```


`python.locator` 是 Python 插件用于发现 Python 解释器和环境的机制。


当设置为：


```JSON
"python.locator": "native"
```


时，某些服务器环境中可能会出现解释器探测异常，导致大量 Python 辅助进程被反复拉起。


最终有效解决方案是：


```JSON
"python.locator": "js"
```


也就是把 Python Locator 从 `native` 切回 `js`。


---


### 2. 先确认异常进程


#### 2.1 查看当前用户的异常 Python 探测进程


假设当前用户是 `zincion`，可以执行：


```Bash
pgrep -a -u zincion -f '/usr/share/python -c import json, sys'
```


如果输出很多类似下面的内容，就说明问题存在：


```Bash
405248 /usr/share/python -c import json, sys; print(...)
408470 /usr/share/python -c import json, sys; print(...)
408569 /usr/share/python -c import json, sys; print(...)
```


#### 2.2 查看进程数量


```Bash
pgrep -a -u zincion -f '/usr/share/python -c import json, sys' | wc -l
```


如果数量很多，例如几十个、上百个，就说明 VS Code Python 插件正在异常拉起进程。


---


### 3. 先止血：杀掉异常进程


#### 3.1 温和终止异常 Python 探测进程


```Bash
pkill -TERM -u zincion -f '/usr/share/python -c import json, sys'
```


等待几秒：


```Bash
sleep 3
```


#### 3.2 如果没杀干净，再强杀


```Bash
pkill -9 -u zincion -f '/usr/share/python -c import json, sys'
```


#### 3.3 再次确认是否清理干净


```Bash
pgrep -a -u zincion -f '/usr/share/python -c import json, sys'
```


如果没有输出，说明这些异常进程已经被杀掉。


---


### 4. 如果异常进程不断重启，杀掉 VS Code Server


如果刚杀完异常 Python 进程，它们又马上重新出现，说明 VS Code Remote Server 还在后台继续拉起它们。


这时需要杀掉 VS Code Server。


```Bash
pkill -TERM -u zincion -f '\.vscode-server'
sleep 3
pkill -9 -u zincion -f '\.vscode-server'
```


再次检查：


```Bash
pgrep -a -u zincion -f '\.vscode-server'
```


没有输出说明 VS Code Server 已经停止。


---


### 5. 清理 VS Code Remote 缓存


#### 5.1 推荐做法：先备份，再清理


如果当前登录用户就是 `zincion`，可以执行：


```Bash
mv ~/.vscode-server ~/.vscode-server.bak.$(date +%F_%H%M%S)
```


这样做比直接删除更安全。


如果后面确认没问题，可以再删除备份目录。


#### 5.2 彻底删除做法


如果确定不需要保留旧缓存，可以直接删除：


```Bash
rm -rf ~/.vscode-server
```


注意：


```Bash
~/.vscode-server
```


这里的 `~` 代表当前用户的家目录。


如果当前用户是 `zincion`，那么它等价于：


```Bash
/home/<USER>/.vscode-server
```


---


### 6. 如果要清理其他用户的缓存


如果当前身份是 `zincion`，但要清理其他用户，例如：


- 清理 `user_c` 用户的 Trae 缓存；
- 清理 `user_a` 用户的 VS Code 缓存；

就不能使用 `~`，必须使用绝对路径，并且通常需要 `sudo`。


#### 6.1 清理 user_c 用户的 Trae Server


先杀进程：


```Bash
sudo pkill -TERM -u user_c -f '\.trae-server'
sleep 3
sudo pkill -9 -u user_c -f '\.trae-server'
```


推荐先备份：


```Bash
sudo mv /home/user_c/.trae-server /home/user_c/.trae-server.bak.$(date +%F_%H%M%S)
```


如果确定直接删除：


```Bash
sudo rm -rf /home/user_c/.trae-server
```


#### 6.2 清理 user_a 用户的 VS Code Server


先杀进程：


```Bash
sudo pkill -TERM -u ubuntu -f '\.vscode-server'
sleep 3
sudo pkill -9 -u ubuntu -f '\.vscode-server'
```


推荐先备份：


```Bash
sudo mv /home/user_a/.vscode-server /home/user_a/.vscode-server.bak.$(date +%F_%H%M%S)
```


如果确定直接删除：


```Bash
sudo rm -rf /home/ubuntu/.vscode-server
```


#### 6.3 检查是否删除成功


```Bash
ls -ld /home/user_c/.trae-server /home/user_a/.vscode-server
```


如果显示：


```Bash
No such file or directory
```


说明已经清理成功。


---


### 7. 重新配置 VS Code Remote 的 Python 设置


清理完成后，重新连接 VS Code Remote。


然后打开远程设置 `settings.json`。


可以通过 VS Code 命令面板打开：


```Plain Text
Ctrl + Shift + P
```


搜索：


```Plain Text
Preferences: Open Remote Settings (JSON)
```


或者搜索：


```Plain Text
Open Remote Settings
```


然后把 Python 相关配置改成下面这种保守配置。


---


### 8. 推荐的最终配置


```JSON
{
  "python.condaPath": "<DATA_DIR>/<USER>/miniconda3/bin/conda",
  "python.defaultInterpreterPath": "<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python",

  "python.locator": "js",

  "python.languageServer": "Pylance",
  "python.analysis.typeCheckingMode": "basic",
  "python.analysis.indexing": false,

  "python.experiments.enabled": false,
  "python.terminal.activateEnvironment": false,
  "python.terminal.activateEnvInCurrentTerminal": false
}
```


---


### 9. 配置解释


#### 9.1 `python.condaPath`


```JSON
"python.condaPath": "<DATA_DIR>/<USER>/miniconda3/bin/conda"
```


告诉 VS Code Python 插件，conda 命令在哪里。


可以用下面命令确认自己的 conda 路径：


```Bash
which conda
```


如果输出：


```Bash
<DATA_DIR>/<USER>/miniconda3/bin/conda
```


那么上面的配置就是正确的。


---


#### 9.2 `python.defaultInterpreterPath`


```JSON
"python.defaultInterpreterPath": "<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python"
```


告诉 VS Code 默认使用哪个 Python 解释器。


可以用下面命令确认环境里的 Python 是否存在：


```Bash
ls -l <DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python
```


也可以测试：


```Bash
<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python --version
```


如果能输出 Python 版本，说明路径正确。


---


#### 9.3 `python.locator`


关键配置是这一行：


```JSON
"python.locator": "js"
```


不要使用：


```JSON
"python.locator": "native"
```


本次问题就是在使用 `native` 后，Python 插件环境发现机制异常，导致大量 Python 探测进程被反复拉起。


因此这里明确改成：


```JSON
"python.locator": "js"
```


---


#### 9.4 `python.languageServer`


```JSON
"python.languageServer": "Pylance"
```


使用 Pylance 作为 Python 语言服务器。


Pylance 提供以下功能：


- Ctrl + 鼠标左键跳转函数定义；
- F12 跳转定义；
- 鼠标悬停显示函数注释；
- 鼠标悬停显示变量类型；
- 自动补全；
- 类型检查；
- 函数签名提示。

---


#### 9.5 `python.analysis.indexing`


```JSON
"python.analysis.indexing": false
```


关闭 Pylance 的大规模索引。


如果服务器项目目录很大，Pylance 索引可能导致 CPU 和内存占用升高。


为了稳定，先关闭：


```JSON
"python.analysis.indexing": false
```


后续如果确认没有问题，可以再改回：


```JSON
"python.analysis.indexing": true
```


---


#### 9.6 禁用自动激活终端环境


```JSON
"python.terminal.activateEnvironment": false,
"python.terminal.activateEnvInCurrentTerminal": false
```


这两项可以避免 VS Code 在终端里自动激活 conda 环境。


如果服务器环境复杂，自动激活可能触发额外的环境探测或 shell 初始化问题。


因此建议先关闭。


---


### 10. 插件安装建议


#### 10.1 必装插件


只需要先安装两个插件：


```Plain Text
Python
Pylance
```


发布者都选择 Microsoft。


#### 10.2 暂时不要安装太多插件


问题刚解决时，不建议一次性安装很多 Python 相关插件。


暂时不要安装或先禁用：


```Plain Text
Jupyter
Python Environments
其他 Python 自动补全插件
其他 AI 补全插件
其他格式化/检查插件
```


原因是这些插件也可能参与 Python 环境发现、Jupyter kernel 发现、解释器探测，容易再次触发大量后台进程。


---


### 11. 打开项目目录时的注意事项


不要在 VS Code Remote 中直接打开过大的目录。


不推荐打开：


```Bash
/Data1
<DATA_DIR>/<USER>
/home/<USER>
/
```


推荐只打开具体项目目录，例如：


```Bash
<DATA_DIR>/<USER>/soa
```


原因是：


- VS Code Python 插件会扫描工作区；
- Pylance 会分析项目文件；
- 工作区越大，扫描越重；
- 大目录中可能包含很多 conda 环境、缓存、数据文件、历史项目；
- 容易触发环境发现异常或索引卡死。

---


### 12. 重新连接后的验证步骤


#### 12.1 连接 VS Code Remote


重新打开 VS Code，通过 Remote SSH 连接服务器。


#### 12.2 只安装 Python 和 Pylance


安装插件：


```Plain Text
Python
Pylance
```


#### 12.3 打开具体项目目录


例如：


```Bash
<DATA_DIR>/<USER>/soa
```


不要打开 `/Data1` 或 `/home/<USER>`。


#### 12.4 观察异常进程是否复现


在服务器终端执行：


```Bash
watch -n 1 "pgrep -a -u zincion -f '/usr/share/python -c import json, sys' | wc -l"
```


如果输出一直是：


```Bash
0
```


或者很短暂出现后马上消失，说明正常。


如果数字不断增加，说明问题仍然存在。


---


### 13. 检查 VS Code Python 功能是否正常


打开一个 Python 文件，然后测试：


#### 13.1 Ctrl + 鼠标左键跳转


把鼠标放在函数名上，按住：


```Plain Text
Ctrl
```


然后点击函数名。


如果能跳转到函数定义，说明 Pylance 正常工作。


#### 13.2 鼠标悬停显示注释


把鼠标放到函数名上。


如果能看到 docstring、参数信息、返回类型，说明 Pylance 正常工作。


#### 13.3 查看当前解释器


在 VS Code 右下角看 Python 解释器是否是：


```Bash
<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python
```


如果不是，可以手动选择：


```Plain Text
Ctrl + Shift + P
```


搜索：


```Plain Text
Python: Select Interpreter
```


选择：


```Bash
<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python
```


---


### 14. 常用排查命令汇总


#### 14.1 查看当前用户 Python 异常探测进程


```Bash
pgrep -a -u zincion -f '/usr/share/python -c import json, sys'
```


#### 14.2 统计异常进程数量


```Bash
pgrep -a -u zincion -f '/usr/share/python -c import json, sys' | wc -l
```


#### 14.3 杀掉异常 Python 探测进程


```Bash
pkill -TERM -u zincion -f '/usr/share/python -c import json, sys'
sleep 3
pkill -9 -u zincion -f '/usr/share/python -c import json, sys'
```


#### 14.4 杀掉 VS Code Server


```Bash
pkill -TERM -u zincion -f '\.vscode-server'
sleep 3
pkill -9 -u zincion -f '\.vscode-server'
```


#### 14.5 删除当前用户 VS Code Server


```Bash
rm -rf ~/.vscode-server
```


#### 14.6 备份当前用户 VS Code Server


```Bash
mv ~/.vscode-server ~/.vscode-server.bak.$(date +%F_%H%M%S)
```


#### 14.7 测试系统 Python 是否正常


```Bash
timeout 5 /usr/share/python -I -c "import json, sys; print(sys.executable); print(sys.version)"
echo $?
```


正常情况下应该快速输出并返回：


```Bash
0
```


#### 14.8 测试 conda 环境 Python 是否正常


```Bash
timeout 5 <DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python -I -c "import json, sys; print(sys.executable); print(sys.version)"
echo $?
```


正常情况下应该快速输出并返回：


```Bash
0
```


---


### 15. 最终解决方案总结


本次问题的最终有效解决步骤是：


1. 杀掉异常 Python 探测进程；
2. 杀掉 VS Code Server；
3. 清理 `~/.vscode-server` 或至少清理 Python 插件缓存；
4. 重新连接 VS Code Remote；
5. 只安装 `Python` 和 `Pylance`；
6. 不安装过多 Python/Jupyter 相关插件；
7. 修改 Remote Settings；
8. 重点把：

```JSON
"python.locator": "native"
```


改成：


```JSON
"python.locator": "js"
```


1. 关闭 Pylance 大规模索引：

```JSON
"python.analysis.indexing": false
```


1. 只打开具体项目目录，不打开 `/Data1`、`/home/<USER>`、`/` 等大目录。

---


### 16. 最终推荐 settings.json


```JSON
{
  "python.condaPath": "<DATA_DIR>/<USER>/miniconda3/bin/conda",
  "python.defaultInterpreterPath": "<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python",

  "python.locator": "js",

  "python.languageServer": "Pylance",
  "python.analysis.typeCheckingMode": "basic",
  "python.analysis.indexing": false,

  "python.experiments.enabled": false,
  "python.terminal.activateEnvironment": false,
  "python.terminal.activateEnvInCurrentTerminal": false
}
```


---


### 17. 避坑提醒


#### 17.1 不要直接杀所有 Python


不要随便执行：


```Bash
pkill -9 -u zincion -f python
```


这会杀掉当前用户所有 Python 进程，包括：


- 正在训练的模型；
- Jupyter；
- 后台脚本；
- 数据处理任务；
- VS Code 插件进程。

更推荐精确匹配异常命令：


```Bash
pkill -9 -u zincion -f '/usr/share/python -c import json, sys'
```


---


#### 17.2 不要误用 `~`


如果你是 `zincion` 用户：


```Bash
rm -rf ~/.vscode-server
```


删除的是：


```Bash
/home/<USER>/.vscode-server
```


如果要删除 `user_a` 用户的缓存，不能写：


```Bash
rm -rf ~/.vscode-server
```


而要写：


```Bash
sudo rm -rf /home/user_a/.vscode-server
```


如果要删除 `user_c` 用户的 Trae 缓存，要写：


```Bash
sudo rm -rf /home/user_c/.trae-server
```


---


#### 17.3 不要打开过大的远程目录


尽量不要用 VS Code Remote 打开：


```Bash
/
```


或者：


```Bash
/Data1
```


或者：


```Bash
/home/<USER>
```


推荐打开具体项目目录：


```Bash
<DATA_DIR>/<USER>/soa
```


---


### 18. 一键修复参考流程


如果以后再次复现，可以按下面流程执行。


```Bash
# 1. 杀掉异常 Python 探测进程
pkill -TERM -u zincion -f '/usr/share/python -c import json, sys'
sleep 3
pkill -9 -u zincion -f '/usr/share/python -c import json, sys'

# 2. 杀掉 VS Code Server
pkill -TERM -u zincion -f '\.vscode-server'
sleep 3
pkill -9 -u zincion -f '\.vscode-server'

# 3. 备份 VS Code Server 缓存
mv ~/.vscode-server ~/.vscode-server.bak.$(date +%F_%H%M%S)

# 4. 重新连接 VS Code Remote
# 5. 只安装 Python 和 Pylance
# 6. Remote Settings 中使用 python.locator = js
```


然后在 VS Code Remote Settings 中写入：


```JSON
{
  "python.condaPath": "<DATA_DIR>/<USER>/miniconda3/bin/conda",
  "python.defaultInterpreterPath": "<DATA_DIR>/<USER>/miniconda3/envs/pinp/bin/python",

  "python.locator": "js",

  "python.languageServer": "Pylance",
  "python.analysis.typeCheckingMode": "basic",
  "python.analysis.indexing": false,

  "python.experiments.enabled": false,
  "python.terminal.activateEnvironment": false,
  "python.terminal.activateEnvInCurrentTerminal": false
}
```


---


### 19. 本次结论


本次问题不是 conda 环境本身损坏，也不是 Python 路径单纯写错，而是 VS Code / Trae 的 Python 插件在远程服务器上进行解释器发现时出现异常。


最终有效方案是：


```Plain Text
把 python.locator 从 native 改为 js
清理 VS Code Remote 缓存
只安装 Python + Pylance
关闭 Pylance indexing
不要打开过大的 workspace
```


修改后，VS Code 的 Python 功能仍然可以正常使用，包括：


- Ctrl 跳转函数；
- 鼠标悬停显示函数注释；
- 鼠标悬停显示变量类型；
- 自动补全；
- 类型检查；
- 函数签名提示。
