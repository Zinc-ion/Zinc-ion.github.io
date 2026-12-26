---
title: "远程训练必备：tmux 会话管理与 Linux 系统盘清理扩容"
date: 2025-11-25
summary: "整合 tmux 会话/窗口/窗格高频用法，以及 GPU 服务器系统盘被 conda/.cache 撑爆后的数据盘软链接迁移方案。"
tags:
  - "Linux"
  - "tmux"
  - "磁盘清理"
  - "远程训练"
featured: false
order: 6
---
# 远程训练必备：tmux 会话管理与 Linux 系统盘清理扩容

[tmux screen byobu - CharyGao - 博客园](https://www.cnblogs.com/Chary/articles/15021571.html)

另外套壳版便捷操作 byobu

推荐使用 tmux 的重新打包版:byobu (发音 biubiu)，快捷键等比 tmux 更友好


## 原tmux使用教程

首先[screen](https://zhida.zhihu.com/search?content_id=173927568&content_type=Article&match_order=1&q=screen&zhida_source=entity)是Linux中比较常用的可以“接入”和“离开”的shell对话框，很大的方便了我们ssh登录服务器跑任务，如果不用screen，我们合上电脑，ssh就断开了，相应的服务器运行任务也断开了，会非常令人头疼。

但是screen在使用中很多问题，如：使用[zsh](https://zhida.zhihu.com/search?content_id=173927568&content_type=Article&match_order=1&q=zsh&zhida_source=entity)时和插件不兼容显示乱码，操作失误套娃了就进不去这个窗口，只能命令控制无法交互，翻页查看功能非常有限等局限。

而tmux是screen的替代品，它比screen有很多方便的地方

业务逻辑大致为：

```Bash
# tmux的层次：
-session1
---window1
------subwindow1
------subwindow2
------subwindow3
------subwindow4
---window2
-session2
---window3
---window4
```

- tmux服务可以开启多个session
- 一个session可以开多个window
- 一个window可以分多个subwindow

![图 1](/images/tmux-and-disk-cleanup/img-1.jpg)

这里就是tmux开了一个session，当你开启一个session的时候会默认开启一个window，这个截图就是一个window，而这个window可以拆成很多分subwindow，在这里就是：左上角Asubwindow，左下角Bsubwindow，右半边Csubwindow。这样就可以同时监控和使用三个命令行窗口，而且可以随时断开连接关机走人，不需要担心ssh断掉的问题！

明天睡完一觉回来接入该session又可以继续使用这三个命令行，还可以查看左上角的Asubwindow中的Snakemake任务跑完了没，以及如果出错了，进到Asubwindow中可以上下翻页查看错误日志，而不需要 cmd >> log 写入log文件一点点去debug，多方便！

---

### 下面是一些常用方法：

> tmux默认的前缀操作都是 ctrl + b （类似screen的 ctrl + a）需要提醒大家的是，所有的快捷键都是ctrl + b，按完松开，再去按下一个功能键！，不是一下子全按上  
> \# 当然你也可以自己把C + b设置为更合适的键，这里不再详谈如何设置  
> \# 我还是比较习惯默认的C + b 的

```Plain Text
# 开启新session
tmux
# 开启新session并命名
tmux new -s my_session


# 显示所有session
tmux ls


# 使用session编号接入
tmux attach -t 0
# 使用session名称接入
tmux attach -t <session-name>
tmux a -t name #简写


# 使用session编号kill
tmux kill-session -t 0
# 使用session名称kill
tmux kill-session -t <session-name>


# 使用session编号切换
tmux switch -t 0
# 使用session名称切换
tmux switch -t <session-name>


# 重命名会话
tmux rename-session -t 0 <new-name>


# 选择需要跳转的session会话
C + b s

# 重命名当前会话
C + b $

# 断开当前session，退出到普通终端
C + b d

# 在当前session中多加一个window
C + b c

# 在一个session中的多个window中作出选择
C + b w

# 关闭当前session中的当前window
C + b x

# 进入tmux翻屏模式, 实现上下翻页
C + b [  
### 进入翻屏模式后PgUp PgDn 实现上下翻页（mac可以用fn + ↑ ↓实现上下翻页）
### q 退出翻屏模式

#############
# 其他常用快捷键
##############

C + b ！  #关闭一个session中所有窗口
C + b % #将当前窗口分成左右两分
C + b " #将当前窗口分成上下两分
C + b 方向键 #让光标在不同的窗口中跳转 
C + b 方向键 #按住C+b不放，同时按住方向键，可以调节光标所在窗口的大小 

```


### 补充：结对编程

关于结对编程：

Tom 与 John 两个人同时登陆了服务器。

有一天两个人需要对同一段代码进行编程。

那么这个时候两个人可以使用tmux来进行编程，这样对方在文件中进行的任何操作，自己都能实时看见：

举例：Tom与John在不同的地方登录到服务器，Tom打开tmux简历一个会话：tmux new -s for_John,那么，当John登录到服务器后，就可以tmux a -t for_John登陆同一对话框，这样的话，两个人各自在自己的工位工作，不用挪屁股找对方（或者一个在深圳一个在北京），另外一方都可以看见，那么这个时候两个人配合语音电话交流，就可以一起协作工作或者John帮Tom debug解决问题了，十分不错。


## **一个非常有趣的命令终端-Byobu**

### **Byobu**

通过Secure Shell(ssh)链接到一个服务器,并且工作在远程shell下。你需要打开另一个shell窗口这样你可以使得两个shell窗口同时运行。也许当你在第2个窗口中敲入命令行时,需要第1个窗口的输出。这时你会怎么处理?大部分人都会选择打开另一个SSH链接,事实上这是浪费而且没有必要的。Byobu命令可以使得你在一个终端下运行多个终端。

### [Byobu官网](http://byobu.co/index.html)

> # **install**

```Plain Text
sudo apt install byobu
```

> # **基本入门**

我们先跟着快速入门指南来学习一下基本的操作（这里只列出最常用的，具体的大家可以自己查阅）：

- `Shift-F1` 在一个新窗口中显示帮助。有什么操作忘记的话，这是最快捷的方法
- `F2` 创建一个新窗口。跟 F2 相关的操作都是跟界面相关的（其中 Session 部分因为不太直观，这里不介绍）

  - `Shift-F2` 水平切分窗口
  - `Ctrl-F2` 垂直切分窗口
- `F3`/`F4` 用来切换窗口。

  - `Alt`-`Left`/`Right` 切换窗口
  - `Shift`-`Left`/`Right`/`Up`/`Down` 在切分的窗口间切换
  - `Shift`-`F3`/`F4` 在切分的窗口间切换
- `F5` 重载 profile，刷新数据
- `F6` 关闭会话，但是在 Mac 上键盘是冲突的
- `F7` 进入滚动模式，用来查看历史记录
- `F8` 给当前的窗口重命名，方便以后辨认
- `F9` 启动 byobu 配置窗口

  - `Ctrl`-`F9` 输入命令，并且在所有的窗口中执行
  - `Shift`-`F9` 输入命令，并且在所有的切分面板中执行

> # **Anohter Something**

当你退出了byobu的最后一个终端,相应的你也就退出了byobu,byobu程序关闭并且你回到了常规的终端界面。除此之外,还有其他两种退出byobu的方法:锁住和断开链接。F12锁住进入你的屏幕直到你输入系统密码。断开链接是screen最为强大的特征,同样在byobu中也可以完美工作。你可以断开链接退出屏幕去做其他的事情,然后再重新链接;screen和byobu都可以保存你断开时的状态。例如,你可以在你的写字台上输入,然后断开这个session,回到家,重新链接,继续输入,就像什么都没发生过一样。而且,即使screen和byobu断开,所有从screen和byobu运行的程序仍然继续运行。当screen或byobu处于lock状态(Ctrl+a+x)时,如果其他人关闭了你的终端,它会自动断开链接。按住F6即可断开链接,你又回到了你最开始打开screen或者byobu的界面,你可以继续工作,关闭你之前打开的终端,甚至完全退出screen或byobu。当你想要重新链接时,运行命令screen -r或者byobu -r。你可以断开链接再重新建立链接一个session任意多次。

更多信息可查询man byobu。

https://blog.yelvlab.cn/archives/335/

 


　　Vim的vsplit用得爽吧！多命令行模式，同样让你爽得不蛋疼！

　　下面介绍一下两个终端多控制台软件：Tmux 和 Byobu！本文还是以Xshell为主进行介绍！

**--------------Tmux 让控制台更简单实用高效简洁----------------**

　　工欲善其事，必先利其器，先来个大局观：

　　**开启Tmux服务器 >> 初始化一个会话（Session） >>  创建一个窗口  >>初始化一个面板**

　　安装命令如下：

vagrant@vagrant-ubuntu-trusty:\~\$ sudo apt-get install tmux

　　

　　tmux使用也是相当简单，直接命令行：

vagrant@vagrant-ubuntu-trusty:\~\$ tmux

　　进入如下界面，这时候就随便你搓揉捏挤了，当然，少侠请轻点\~

　　

![图 2](/images/tmux-and-disk-cleanup/img-2.png)

　　激活控制台，按一次 【Ctrl + b】， 注意，按一次就可以了，按多次你也只能听到系统反馈的duang\~duang\~声。。

　　此时，不同的键入可以让你拥有可供蹂躏的“横竖撇捺”**多个小面板**（**注意**：这里使用的是“面板”这个词，目前仍在同一个窗口中！OS：小猴子，你还没飞出我的五指山呢，不信你闻闻！）：

　　　　第一种：【" 】 横向切割当前面板为两块；

　　　　第二种：【%】 纵向切割当前面板；效果如下：

　　

![图 3](/images/tmux-and-disk-cleanup/img-3.png)

　　嗯，本屌（丝）嫩了五个面板，终端在屏幕不够切割的时候是不让你再新建的，会告诉你：小婊砸，pane is too small！

　　（本屌不幸被终端给鄙视了，奉劝各位试验对象小心点尝试！%>\_<%）

　　言归正传，用过Vim大法的人都知道，Split下的屏幕切换直接【Ctrl + w】唰唰唰的。

**　　**那么Tmux下怎么**切换**呢，命令很简单：

　　　　第一步，激活控制台【Ctrl + b】（注意：所有的命令都必须要先激活一下控制台！！！！！！）；

　　　　第二步，【←】 【→】【↑】【↓】，没错，你没看错，就是方向键。

　　　　第三步，【{】【}】，纯粹的前进后退，根据面板编号来进行，面板编号可用【q】。

　　面板那么多，**关掉**一两个，怎么办？

　　　　第一种，切换到要丢弃的面板中【x】；

　　　　第二种，命令行键入：

vagrant@vagrant-ubuntu-trusty:\~\$ exit

 　　以上，属于面板操作的部分，基本上足够在Xshell下使用了。

　　1、关于多窗口模式，其实不如用Xshell开启多个窗口，否则挺容易忘掉还开着一个窗口的哎。想用你直接看看附录一吧。

　　2、关于配置文档\~/.tmux.conf，实际也是tmux的命令集合，可自行变更，更多方便，仅需命令行模式下【man tmux】

　　附录一列出了常用的命令  // PS : 你也可以命令行直接 【Ctrl + b】 + 【?】

 　　

**--------------Byobu 让控制台操作更方便大气----------------**

　　据某位大神（有Mac，妈妈我要，pia！）说，另外某位大神（windows黑！pialapiala操作想象不能，直到遇到他！）推荐了Byobu这玩意儿，于是，我如获至宝一般的装B了一下:

 

vagrant@vagrant-ubuntu-trusty:\~\$ sudo apt-get install byobu

vagrant@vagrant-ubuntu-trusty:\~\$ sudo apt-get install screen byobu

 

　　本屌建议直接使用第二条命令\~

　　看出来上面两个命令行的差别了吗！？Screen其实是一个可以在多个进程之间多路复用一个物理终端的全屏窗口管理器，而Byobu是对Screen的强化。

　　启动：

vagrant@vagrant-ubuntu-trusty:\~\$ byobu

　　妈呀，一大波状态栏信息霸屏而来！不要问本屌心情如何，我想静静！

　　

![图 4](/images/tmux-and-disk-cleanup/img-4.png)

　　好吧，SSH类终端默认是开启VT模式下的 auto wrap mode：

　　1、Xshell下：文件->属性->终端->VT模式->初始VT模式->去掉 Auto Wrap Mode (DECAWM) 勾选->退出SSH重新登录一次

　　2、SecureCRT下：选项->会话选项->终端->仿真模式->去掉 [换行] 勾选->退出SSH重新登录一次

　　附图：左X右S，\\(^o^)/\~

　　

![图 5](/images/tmux-and-disk-cleanup/img-5.png)

   

![图 6](/images/tmux-and-disk-cleanup/img-6.png)

　　嗯，再次连入，本屌又一口气新建了好几个面板，看亮骚的紫兰色╰(๑◕ ▽ ◕๑)╯

　　

![图 7](/images/tmux-and-disk-cleanup/img-7.png)

　　**新建：**

　　　　【F2】大法带你飞！（仅限本窗口，OS：尼玛怎么还有尿骚味！）

　　**切换**：

　　　　【F3】【F4】进可攻，退可受！

　　**关闭窗口：**

**　　　　**命令行【exit】 或者直接【Ctrl + d】 叔叔我们不约不约！而当你退出最后一个窗口，意味着你关闭了本次会话

　　**断开链接：**

　　　　【F6】叔叔再见！(。⌒∇⌒)

　　**状态保存及恢复现场：**

　　　　Byobu基于Screen，相应的，你会发现它断开链接后仍然保存有工作现场，即，你再重新启动byobu时会发现，所有的窗口与断开链接时一致！

　　**其他命令：**

　　　　在SSH终端中，切割窗口命令【Ctrl / Shift + F2】无法生效（还是乖乖用原生linux或者MAC吧！）

　　

https://stackoverflow.com/questions/48501221/byobu-shift-f2-not-working-on-windows

如何使用我最常用的 Ctrl + A 命令。

Ctrl + A 然后 | 会给你一个水平分割

Ctrl + A 然后 % 会给你一个垂直分割

 

https://askubuntu.com/questions/179368/shiftf2-is-ignored-when-using-byobu-with-putty-windows-7

 

## Byobu 键盘快捷键不起作用

### 问题

[**Byobu**](https://codeyarns.com/tech/2013-01-21-byobu.html)支持一长串**键盘快捷键**。键绑定的完整列表可以在 中找到`/usr/share/byobu/keybindings/f-keys.tmux`。但是，您可能会发现其中一个或多个不起作用。例如，我发现按`Shift+F1`查看帮助和按`Ctrl+F2`进行水平拆分不起作用。

### 解决方案

Byobu 没有收到或无法执行您按下的热键的原因有很多。

一种可能性是您的桌面环境、窗口管理器或终端程序已经在使用该键盘快捷键。您需要禁用这些键盘快捷键才能在 Byobu 中工作。这就是我`Ctrl+F2`在 Byobu 工作的方式。

以下是您可以检查的一些地方：

- **XFCE**：检查键盘 -> 应用程序快捷方式。还要检查窗口管理器-> 键盘。
- **KDE**：检查全局键盘快捷键。

另一种可能性是 Byobu 正在接收您按下的键绑定，但它正在执行一个失败的 shell 命令。

这是`Shift-F1`失败的情况，罪魁祸首是我的鱼壳。这个热键执行的命令可以在`/usr/share/byobu/keybindings/f-keys.tmux`. 它正在执行一个只能在 Sh 或 Bash 中工作的命令。

为了覆盖它，我创建了一个`~/.byobu/keybindings.tmux`，复制了该行并编辑以向其添加`sh -c`前缀，以便它使用正确的外壳。

**尝试过：** Byobu 5.74 和 Ubuntu 14.04

![图 8](/images/tmux-and-disk-cleanup/img-8.png)

 

 

## **Byobu的使用教程**

### **1.Byobu 简介**

Byobu是一个易于使用的tmux（或screen）终端多路复用器包装器。这意味着它可以轻松打开多个窗口并在单个终端连接中运行多个命令。

#### **1.1 安装**

`sudo apt-get install byobu` 命令安装byobu

#### **1.2 登录启动**

`byobu-enable` 表示Byobu窗口管理器将在每次文本登录时自动启动  
`byobu-disable` 表示Byobu窗口管理器将不再在登录时自动启动

#### **1.3 色彩提示**

`byobu-enable-prompt` 启动Byobu的彩色提示  
`byobu-disable-prompt` 禁用Byobu的彩色提示

### **2.Byobu 使用**

> ##### **更多相关操作可以按 `F9` 选项查看帮助指南**

#### **2.1 使用会话**

一个会话仅仅是byobu的运行实例。会话由一组窗口组成，这些窗口基本上是shell会话，默认开启byobu只开0这一个窗口

##### **(1) 创建窗口**

`F2` 创建新的窗口

##### **(2) 切换窗口**

`F3` 回到先前窗口  
`F4` 跳到下一个窗口

##### **(3) 重命名窗口**

`F8` 重新命名一个窗口

##### **(4) 窗口操作**

`F5` 重新加载文件  
`F6` 释放该次对话  
`F7` 进入 复制/回滚模式  
`F9` 配置菜单  
`Ctrl + D`关闭当前窗口

#### **2.2 使用窗格**

Byobu提供了将窗口分成多个窗格的功能，包括水平和垂直分割。这些允许您在同一窗口中进行多任务，而不是跨多个窗口。

##### **(1) 创建窗格**

`SHIFT + F2` 创建一个水平窗格  
`CTRL + F2` 创造一个垂直窗格

##### **(2) 切换窗格**

以下三个快捷键都可以让窗格切换:  
`SHIFT + LEFT/RIGHT/UP/DOWN`  
`SHIFT + F3/F4`  
`CTRL + F3/F4`

##### **(3) 设置窗格**

`SHIFT + ALT + LEFT/RIGHT/UP/DOWN` 调整当前窗格的大小  
`SHIFT + F11` 切换窗格以暂时填充整个窗口  
`ALT + F11` 永久地将窗格拆分为自己的新窗口

#### **2.3 配置通知栏**

①.按`F9`进入Byobu配置菜单。

②.导航到 `切换状态通知`选项，然后按 `ENTER`

③.选择要启用或禁用的状态通知。(启用状态通知后，它们将显示在底部状态栏中，与窗口指示器一起显示。)

④.选择要启用的状态通知后，选择 `应用`，按 `F5` 才能刷新状态栏

有很多不同的通知可供选择，一些常用的通知是：  
`date` 显示当前系统日期。  
`disk` 显示当前磁盘空间使用情况。  
`hostname` 显示当前系统主机名。  
`ip_address` 显示当前系统的IP地址。  
`load_average` 显示当前系统负载平均值。  
`memory` 显示当前的内存使用情况。  
`network` 显示当前的网络使用情况，发送和接收。  
`reboot_required` 显示需要重新启动系统时的指示灯。  
`release` 显示当前的分发版本（例如14.04）。  
`time` 显示当前系统时间。  
`updates_available` 在有可用更新时显示指示符。  
`uptime` 显示当前系统正常运行时间。  
`whoami` 显示当前登录的用户。

### **3.SecureCRT配置**

![图 9](/images/tmux-and-disk-cleanup/img-9.png)

### **4.PUTTY的设置**

默认的快捷键不能使用，需要按下图修改

![图 10](/images/tmux-and-disk-cleanup/img-10.png)

F1  to  \e[[A

https://www.byobu.org/

---

## conda环境和模型下载位置记得挂载到数据盘去，不然会把系统盘撑爆

其一是 conda 环境与缓存，其二是 pip 缓存，其三是 Hugging Face 模型缓存。通过 `du -sh` 排查通常能直接定位根分区下的空间大户：

```Bash
$ du -h --max-depth=1 ~ | sort -hr
62G     ~/.cache
38G     ~/miniconda3
...
```


## Linux 服务器系统盘清理与大文件迁移（软链接方案）

### 📌 背景与核心思路

**问题场景**：服务器系统盘（`/` 根目录）空间爆满。经排查，主要是由于家目录下的 Conda 环境文件夹（`~/miniconda3` 或 `~/anaconda3`）以及深度学习大模型缓存（`~/.cache/huggingface`）占用过大。

**解决思路**：采用 **“跨盘移动 + 软链接（Symlink）映射”** 的方案。将物理文件迁移到空间宽裕的数据盘（如 `/Data1`），并在原系统盘位置创建一个指向新位置的“快捷方式”。

**优势**：对上层应用（如 Conda、Python 脚本、环境变量）**完全透明**。不需要修改任何环境变量或底层配置，正在运行的项目和虚拟环境无缝衔接。

---

### 🛠️ 操作步骤

#### 排查空间占用情况

在进行任何迁移前，先确认磁盘整体使用率和具体大文件的位置。

Bash

```Plain Text
# 查看所有磁盘的总容量、已用空间和挂载点
df -h

# 查看当前用户家目录下各个一级文件夹的大小，并按易读格式排序
du -sh ~/* | sort -h

# 专门排查隐藏目录下的缓存大户（如 .cache、.conda）
du -sh ~/.conda ~/.cache ~/anaconda3 ~/miniconda3 2>/dev/null
```

#### 在数据盘创建专属存储目录

假设宽裕的数据盘挂载在 `/Data1`，当前账号名为 `ubuntu`。

Bash

```Plain Text
# 借用管理员权限在数据盘根目录创建专属文件夹
sudo mkdir -p /Data1/ubuntu_data

# 将该文件夹的所有权正式交还给当前账号（极其重要，否则后续无法写入）
sudo chown -R ubuntu:ubuntu /Data1/ubuntu_data
```

#### 核心：迁移数据并建立软链接

**操作原则**：先移动（`mv`），再链接（`ln -s`）。

*注意：跨盘移动包含海量碎片的文件夹（如 miniconda3）耗时较长，终端无输出时请耐心等待，切勿按 `Ctrl+C` 中断。*

**迁移 Hugging Face 大模型缓存：**

Bash

```Plain Text
# 1. 将真实的缓存文件夹移动到数据盘
mv ~/.cache/huggingface /Data1/ubuntu_data/

# 2. 在原位置创建一个软链接，指向数据盘的新位置
ln -s /Data1/ubuntu_data/huggingface ~/.cache/huggingface
```

**迁移 Miniconda 环境：**

Bash

```Plain Text
# 1. 移动整个 miniconda 文件夹（耗时较长）
mv ~/miniconda3 /Data1/ubuntu_data/

# 2. 创建软链接
ln -s /Data1/ubuntu_data/miniconda3 ~/miniconda3
```

#### 验证与验收

执行完毕后，通过以下三步确保迁移成功且未破坏原有环境：

Bash

```Plain Text
# 1. 检查软链接状态
ls -ld ~/.cache/huggingface ~/miniconda3
# 成功标志：输出结果以 'lrwxrwxrwx' 开头，且路径末尾带有 '-> /Data1/ubuntu_data/...' 箭头指向新位置。# 2. 验证 Conda 运行状态
conda env list
# 成功标志：能正常列出所有的虚拟环境，未报错。# 3. 查看系统盘满血复活情况
df -h
# 成功标志：系统盘（/）的 Use% 大幅下降，Avail 空间恢复健康状态。
```
