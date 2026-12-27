# AI 语音输入法

一个运行在 Mac（Apple Silicon）上的轻量 AI 语音输入法客户端。

客户端本身只是一个纯粹的轻量外壳（仅占几十 MB 内存），不捆绑任何模型文件。平时不管是微信/飞书聊天、写文档、回邮件、记笔记，还是在编辑器、终端里写代码或给 AI 提需求——只要把光标点进任意输入框，按下快捷键（默认 `右 Option`）直接说话，说完就能自动把识别并整理通顺的文字填进输入框里。录音中途切去别的窗口查资料，说完也会自动填回原来的输入框。

> 💡 **提示**：如果你不熟悉命令行，可以直接把下面这份文档连同你的电脑配置（如 M1/M2/M3/M4、内存大小）复制给任意 AI 助手，让 AI 一步步引导或自动帮你配好本地服务。

---

## 一、全新用户完整本地环境搭建教程（千问模型 + 魔搭社区国内直连）

> 📝 **说明**：以下本地环境与模型安装步骤由 AI 辅助整理生成，随着工具或模型版本更新可能存在疏漏或出入，如有错误欢迎提交 Issue 或 PR 指正，非常感谢！

本客户端默认对接本机运行的**千问语音识别服务（端口 `8765`）**与**千问大模型润色服务（端口 `9931`）**。按下面步骤配好后，打开客户端**无需修改任何设置即可自动连上**。

### 硬件与内存选型参考
- **设备要求**：Apple Silicon 芯片 Mac（M1 / M2 / M3 / M4 系列），系统 macOS 13.0 及以上。
- **推荐模型组合**：
  - **16GB / 24GB / 32GB+ 内存 Mac（推荐主力组合）**：语音模型 `Qwen3-ASR-1.7B`（约占 3.4GB） + 润色模型 `Qwen3-8B`（约占 5GB）。
  - **8GB / 16GB 内存想省资源的 Mac（轻量组合）**：语音模型 `Qwen3-ASR-0.6B`（约占 1.2GB） + 润色模型 `Qwen3-4B`（约占 2.5GB），或者不跑润色模型只跑语音识别。

---

### 第 1 步：安装 Python 运行环境（3.11 及以上）

如果你电脑上还没装过 Python（用来运行苹果 MLX 语音识别服务以及从魔搭社区下载模型），任选一种方式安装：

- **方式 A（最简单，官网安装包）**：打开 Python 官网 <https://www.python.org/downloads/macos/> 下载最新 macOS `.pkg` 安装包（Python 3.12+），双击一路默认安装即可。
- **方式 B（如果装了 Homebrew）**：终端运行 `brew install python@3.12`。

装完后打开 Mac「终端（Terminal）」，输入 `python3 --version` 能看到版本号（`3.11` 及以上）即成功。

---

### 第 2 步：安装苹果 MLX 语音识别环境 & 下载千问语音模型（必选）

在终端依次复制执行以下命令（自动创建一个独立的 `~/ai-ime-env` 环境，避免污染系统）：

#### 1. 安装苹果 MLX 语音服务包与魔搭社区（ModelScope）下载工具
```bash
python3 -m venv ~/ai-ime-env
~/ai-ime-env/bin/pip install -U pip
~/ai-ime-env/bin/pip install "mlx-qwen3-asr[serve]" modelscope
```

#### 2. 从魔搭社区下载千问语音识别模型（国内直连满速，二选一）
```bash
# 选项 A（推荐，识别准确率更高，约 3.4GB）：
~/ai-ime-env/bin/modelscope download \
  --model Qwen/Qwen3-ASR-1.7B \
  --local_dir ~/ai-ime-models/Qwen3-ASR-1.7B

# 选项 B（轻量极速版，适合小内存机型，约 1.2GB）：
~/ai-ime-env/bin/modelscope download \
  --model Qwen/Qwen3-ASR-0.6B \
  --local_dir ~/ai-ime-models/Qwen3-ASR-0.6B
```

#### 3. 启动本地语音识别服务（默认端口 `8765`、口令 `local`）
```bash
~/ai-ime-env/bin/mlx-qwen3-asr serve \
  --host 127.0.0.1 \
  --port 8765 \
  --api-key local \
  --model ~/ai-ime-models/Qwen3-ASR-1.7B \
  --dtype bfloat16
```
*(注：如果上一步下载的是 `0.6B`，把 `--model` 后面的路径改成 `~/ai-ime-models/Qwen3-ASR-0.6B` 即可；保持该终端窗口运行。)*

---

### 第 3 步：安装 `llama.cpp` & 下载千问大语言模型（可选，用于去口吃与错字润色）

大模型服务只做一件事：把语音识别出来的口语初稿去掉“呃、这个这个”等口吃重复、补准标点并结合上下文修正同音错字。  
*(如果你不想在本地跑大模型，可以跳过第 3 步，打开客户端「偏好设置 → 本地服务」，把「文本润色服务地址」清空即可，客户端会直接输出语音识别结果。)*

#### 1. 安装 `llama.cpp`（任选一种方式）
- **方式 A（已安装 Homebrew，最省事）**：
  ```bash
  brew install llama.cpp
  ```
- **方式 B（未装 Homebrew，直接下载官方编译好的 Mac 免安装包）**：
  1. 打开 <https://github.com/ggml-org/llama.cpp/releases>
  2. 在最新版本里找到 **`llama-*-bin-macos-arm64.zip`** 下载并解压（比如解压到 `~/ai-ime-models/llama` 文件夹）
  3. 首次运行前在终端执行一句命令解除 macOS 下载隔离限制：
     ```bash
     xattr -rd com.apple.quarantine ~/ai-ime-models/llama
     ```

#### 2. 从魔搭社区下载千问 `Qwen3` GGUF 量化模型（只下单个 `Q4_K_M` 文件即可，二选一）
```bash
# 选项 A（推荐主力 8B 版，约 4.7GB，适合 16GB 及以上内存）：
~/ai-ime-env/bin/modelscope download \
  --model Qwen/Qwen3-8B-GGUF \
  Qwen3-8B-Q4_K_M.gguf \
  --local_dir ~/ai-ime-models

# 选项 B（轻量 4B 版，约 2.5GB，适合 8GB / 16GB 内存）：
~/ai-ime-env/bin/modelscope download \
  --model Qwen/Qwen3-4B-GGUF \
  Qwen3-4B-Q4_K_M.gguf \
  --local_dir ~/ai-ime-models
```

#### 3. 新开一个终端窗口，启动 `llama-server` 本地润色服务（默认端口 `9931`）
```bash
# 如果是通过 brew 安装的：
llama-server \
  -m ~/ai-ime-models/Qwen3-8B-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 9931 \
  -ngl 99 \
  -c 8192
```
*(注：如果是方式 B 下载解压的免安装包，把开头的 `llama-server` 换成 `~/ai-ime-models/llama/build/bin/llama-server` 或解压目录里对应的 `llama-server` 路径；如果下载的是 `4B` 模型，把模型文件名换成 `Qwen3-4B-Q4_K_M.gguf`。)*

---

## 二、启动客户端（安装包运行 / 源码运行）

### 1. 如果你下载的是 `.dmg` 安装包
1. 双击 `.dmg` 将 **`AI语音输入法.app`** 拖入「应用程序（Applications）」后双击打开，屏幕右上角菜单栏会出现麦克风图标。
2. 首次启动按系统弹窗提示，在「系统设置 → 隐私与安全性」里开启 **麦克风** 和 **辅助功能** 两项权限。
3. 点击菜单栏麦克风图标 → **「偏好设置… → 本地服务」**，看到 `● 已连接` 绿点后，在任意输入框按下 **`右 Option`** 即可开始说话输入。

### 2. 如果你是从本仓库源码运行或本地自行打包
```bash
# 1. 安装客户端依赖
pip install -e .

# 2. 直接启动菜单栏客户端
ai-ime

# 3. （可选）在本机编译生成 .app 应用包（输出在 dist/AI语音输入法.app）
./scripts/build_app.sh
```

---

## 三、不想折腾本地模型？（改接云端接口说明）

- 如果你手头已有兼容 OpenAI 接口格式的云端语音识别和大模型服务，无需改代码，直接在客户端「偏好设置 → 本地服务」里填入云端地址和访问口令就能用。
- 如果你想对接其他云厂商的不同接口协议，直接把本仓库源码拉下来，交给你常用的 AI 编程助手让它帮你改一下接口请求部分即可——代码里内置的文本润色提示词已经调好了，基本不需要改动。

---

## 四、常见问题（Q&A）与卸载方式

- **Q1：按了 `右 Option` 没反应？**  
  请确认两点：①「系统设置 → 隐私与安全性 → 辅助功能」里已开启 `AI语音输入法`；② 鼠标光标已经点进了可以打字的输入框里（默认开启了防误触，不在输入框里按键不会启动录音）。
- **Q2：不想每次开机都手动开终端窗口跑模型服务怎么办？**  
  可以直接把上面第 2 步和第 3 步的启动命令发给 AI 助手，让它帮你生成两个 macOS `LaunchAgents` 后台开机自启配置文件，以后开机就能直接按热键说话。
- **Q3：客户端会在电脑哪些位置写文件？怎么彻底卸载？**  
  录音数据和最近输入记录全部只在内存里处理，不会写入硬盘。除应用本身外，只会在 `~/Library/Application Support/AI-IME/` 存放配置文件和运行日志。  
  **彻底卸载**：直接删掉 `AI语音输入法.app` 和 `~/Library/Application Support/AI-IME` 这个文件夹即可（如需顺带清除系统权限记录，可在终端执行 `tccutil reset All com.victor.ai-ime`）。

---

## 开源协议

本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](./LICENSE)** 协议开源，详见根目录 `LICENSE` 文件。
