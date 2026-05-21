# 大语言模型部署与横向对比实验

本项目为《人工智能导论》第三次课程作业，主要内容是在 ModelScope 魔搭平台上部署多个开源大语言模型，并通过中文问答测试比较不同模型在语义理解、逻辑推理、指代消解和多义词解释等方面的表现。

## 1. 项目说明

本实验选择了 3 个开源大语言模型进行部署和测试：

- Qwen-7B-Chat
- ChatGLM3-6B
- Baichuan2-7B-Chat

实验过程包括：

- 在 ModelScope 魔搭平台启动 CPU Notebook 环境
- 安装 PyTorch、Transformers、ModelScope 等依赖
- 使用 `git clone` 下载模型文件
- 编写 Python 推理脚本
- 使用统一的中文测试问题进行问答测试
- 对 3 个模型的回答结果进行横向对比分析

本项目仅保存实验脚本、测试问题、截图和分析说明，不上传大模型权重文件。

## 2. 实验环境

| 项目 | 内容 |
|---|---|
| 实验平台 | ModelScope 魔搭 |
| 计算资源 | CPU Notebook |
| 操作系统 | Linux 云端环境 |
| Python 版本 | Python 3.11 |
| 推理方式 | 本地推理 |
| 模型形式 | 非量化模型 |
| 主要依赖 | PyTorch、Transformers、ModelScope、sentencepiece、tiktoken |

由于本次实验使用免费 CPU 云计算资源，模型加载和生成速度较慢，尤其是 7B 级别模型在 CPU 上推理时会出现较长等待时间。这属于正常现象。

## 3. 环境配置

首先更新基础构建工具：

```bash
pip install -U pip setuptools wheel
```

安装 CPU 版本 PyTorch：

```bash
pip install \
torch==2.3.0+cpu \
torchvision==0.18.0+cpu \
--index-url https://download.pytorch.org/whl/cpu
```

安装模型推理所需依赖：

```bash
pip install \
"intel-extension-for-transformers==1.4.2" \
"neural-compressor==2.5" \
"transformers==4.33.3" \
"modelscope==1.9.5" \
"pydantic==1.10.13" \
"sentencepiece" \
"tiktoken" \
"einops" \
"transformers_stream_generator" \
"uvicorn" \
"fastapi" \
"yacs" \
"setuptools_scm"
```

安装其他辅助依赖：

```bash
pip install fschat --use-pep517
pip install tqdm huggingface-hub
```

如果运行 Qwen 模型时出现 `DisjunctiveConstraint` 相关导入错误，可以重新固定依赖版本：

```bash
pip uninstall -y transformers transformers_stream_generator
pip install "transformers==4.33.3" "transformers_stream_generator==0.0.4"
```

## 4. 模型下载

进入数据目录：

```bash
cd /mnt/data
```

下载 Qwen-7B-Chat：

```bash
git clone https://www.modelscope.cn/qwen/Qwen-7B-Chat.git
```

下载 ChatGLM3-6B：

```bash
git clone https://www.modelscope.cn/ZhipuAI/chatglm3-6b.git
```

下载 Baichuan2-7B-Chat：

```bash
git clone https://www.modelscope.cn/baichuan-inc/Baichuan2-7B-Chat.git
```

由于 7B 模型体积较大，下载和加载时间较长。实验过程中可以根据磁盘空间情况一次只保留一个或两个模型。

## 5. 测试脚本

本项目包含 3 个模型测试脚本：

| 脚本 | 对应模型 |
|---|---|
| `run_qwen_cpu.py` | Qwen-7B-Chat |
| `run_chatglm3_cpu.py` | ChatGLM3-6B |
| `run_baichuan2_cpu.py` | Baichuan2-7B-Chat |

运行 Qwen 测试：

```bash
cd /mnt/workspace
python run_qwen_cpu.py
```

运行 ChatGLM3 测试：

```bash
cd /mnt/workspace
python run_chatglm3_cpu.py
```

运行 Baichuan2 测试：

```bash
cd /mnt/workspace
python run_baichuan2_cpu.py
```

## 6. 测试问题

本实验选取中文语义理解、歧义分析、指代关系和多义词解释类问题进行测试。测试问题如下：

### 问题 1：语境差异理解

```text
请说出以下两句话区别在哪里？
1、冬天：能穿多少穿多少
2、夏天：能穿多少穿多少
```

该问题考察模型能否根据季节语境理解同一句式在不同场景下的含义差异。

### 问题 2：歧义句分析

```text
请说出以下两句话区别在哪里？
单身狗产生的原因有两个，一是谁都看不上，二是谁都看不上。
```

该问题考察模型能否识别相同文字在不同主语关系下的歧义含义：一种是“自己看不上别人”，另一种是“别人看不上自己”。

### 问题 3：复杂指代关系

```text
他知道我知道你知道他不知道吗？这句话里，到底谁不知道？
```

该问题考察模型对多层嵌套指代和知识状态的理解能力。

### 问题 4：中文断句和人物关系

```text
明明明明明白白白喜欢他，可她就是不说。
这句话里，明明和白白谁喜欢谁？
```

该问题考察模型对中文断句、姓名识别和人物关系的综合理解能力。

### 问题 5：多义词语境解释

```text
请解释下面对话中每个“意思”的含义：
领导：你这是什么意思？
小明：没什么意思。意思意思。
领导：你这就不够意思了。
小明：小意思，小意思。
领导：你这人真有意思。
小明：其实也没有别的意思。
领导：那我就不好意思了。
小明：是我不好意思。
```

该问题考察模型能否根据上下文解释“意思”在不同语境中的不同含义。

## 7. 实验结果概述

三个模型均能正常加载并完成中文问答测试。整体来看，三个模型都具备基础中文对话能力，能够对大部分问题给出相关回答，但在复杂中文歧义、双关语、指代消解和语境推理问题上都存在一定不足。

### Qwen-7B-Chat

Qwen-7B-Chat 的回答整体较完整，对部分问题能够给出较清楚的解释。例如在“冬天能穿多少穿多少”和“夏天能穿多少穿多少”的问题中，模型能够识别出两句话虽然形式相同，但语境不同：冬天强调保暖，夏天强调透气或少穿。

不足之处是，在复杂指代问题和部分歧义句中，模型的推理过程不够稳定，有时会没有准确抓住题目中的隐藏含义。

### ChatGLM3-6B

ChatGLM3-6B 的中文表达较自然，回答形式较规范。在部分问题中，它能够给出较完整的解释，并且回答语言比较流畅。

不足之处是，对于复杂指代关系和脑筋急转弯式问题，模型有时会给出泛化解释，而不是直接解出题目真正考察的逻辑关系。

### Baichuan2-7B-Chat

Baichuan2-7B-Chat 的回答较简洁，能够完成基本中文问答。在一些基础语义差异问题中，它可以抓住大致方向。

不足之处是，面对多义词解释和深层语境分析时，回答容易偏概括，部分解释不够准确或不够完整。

## 8. 横向对比分析

| 对比维度 | Qwen-7B-Chat | ChatGLM3-6B | Baichuan2-7B-Chat |
|---|---|---|---|
| 中文表达流畅度 | 较好，回答完整 | 较好，语言自然 | 一般，回答较简洁 |
| 语义理解能力 | 能理解部分语境差异 | 能理解基础语义 | 能抓住部分大意 |
| 复杂指代推理 | 不够稳定 | 不够稳定 | 不够稳定 |
| 歧义句分析 | 部分问题能解释 | 有时解释偏泛化 | 容易遗漏隐藏含义 |
| 多义词解释 | 部分解释较合理 | 解释较规范但不总是准确 | 解释较简略 |
| 运行速度 | CPU 上较慢 | CPU 上较慢 | CPU 上较慢 |
| 综合表现 | 中等偏好 | 中等 | 中等 |

从测试结果看，三个模型在普通中文问答任务中都能给出相关回答，但在本实验选择的语言陷阱类问题中，准确性都不是特别稳定。模型通常可以识别问题的大致方向，但对于细节推理、语境反转、多义词精确解释和复杂指代关系，仍然容易出现理解偏差。

其中，Qwen-7B-Chat 的回答相对完整，适合需要较详细解释的问题；ChatGLM3-6B 的中文表达较自然，但有时会回避关键逻辑；Baichuan2-7B-Chat 回答较简洁，适合基础问答，但在复杂语义分析方面表现一般。

## 9. 实验总结

本次实验完成了在 ModelScope 魔搭平台上对 Qwen-7B-Chat、ChatGLM3-6B 和 Baichuan2-7B-Chat 三个开源大语言模型的部署与测试。通过统一的问题集进行横向对比，可以看出 7B 级开源大语言模型已经具备一定的中文对话和语义理解能力，但面对复杂中文语言现象时仍然存在明显局限。

实验表明：

- 大语言模型能够处理基础中文问答任务。
- 模型对明显语境差异问题有一定理解能力。
- 模型在复杂指代、歧义句、双关语和多义词解释方面表现不稳定。
- 不同模型之间存在差异，但在本次测试问题上整体水平接近。
- CPU 环境可以完成部署体验，但推理速度较慢，不适合大规模测试。

总体而言，本次实验达到了大语言模型部署体验和模型横向比较的目的，也反映出当前开源大语言模型在中文复杂语义理解方面仍有提升空间。

## 10. 截图说明

建议在仓库中建立 `screenshots` 文件夹，并保存以下截图：

```text
screenshots/
├── qwen_clone.png
├── chatglm3_clone.png
├── baichuan2_clone.png
├── qwen_test.png
├── chatglm3_test.png
└── baichuan2_test.png
```

其中：

- `qwen_clone.png`：Qwen-7B-Chat 下载完成截图
- `chatglm3_clone.png`：ChatGLM3-6B 下载完成截图
- `baichuan2_clone.png`：Baichuan2-7B-Chat 下载完成截图
- `qwen_test.png`：Qwen-7B-Chat 问答测试截图
- `chatglm3_test.png`：ChatGLM3-6B 问答测试截图
- `baichuan2_test.png`：Baichuan2-7B-Chat 问答测试截图

## 11. 注意事项

ModelScope 免费 CPU Notebook 环境在长时间未使用后可能会自动释放，环境中的依赖配置可能被清空。因此，如果重新进入 Notebook 后出现依赖错误，需要重新安装相关依赖。

同时，7B 级模型体积较大，下载和加载时会占用较多磁盘空间和内存。实验过程中可以根据实际空间情况删除已经测试完成的模型，再下载新的模型。

## 12. 项目文件结构

```text
.
├── README.md
├── run_qwen_cpu.py
├── run_chatglm3_cpu.py
├── run_baichuan2_cpu.py
└── screenshots/
    ├── qwen_clone.png
    ├── chatglm3_clone.png
    ├── baichuan2_clone.png
    ├── qwen_test.png
    ├── chatglm3_test_1.png
    ├── chatglm3_test_2.png
    └── baichuan2_test.png
```

## 13. 公开访问说明

本仓库作为课程作业的公开项目链接，用于展示模型部署过程、测试脚本、测试截图和横向对比结论。

模型权重文件未上传至本仓库，如需复现实验，请根据上文提供的 ModelScope 链接自行下载对应模型。
