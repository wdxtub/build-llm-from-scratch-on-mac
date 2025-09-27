# 在 Mac 电脑上训练大模型

主要参考：https://github.com/karpathy/nanoGPT

## 环境配置

```bash
uv init .
# 创建虚拟环境
uv venv --python 3.12
# 同步依赖，用清华源，解决网络慢的问题
uv sync --default-index https://mirrors.aliyun.com/pypi/simple/

# 安装支持 apple chip 的 pytorch
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu
# 安装其他需要的包
uv add tiktoken wandb
```

验证 torch 是否正确安装

```python
import torch
if torch.backends.mps.is_available():
    mps_device = torch.device("mps")
    x = torch.ones(1, device=mps_device)
    print (x)
else:
    print ("MPS device not found.")
```

使用命令 `uv run utils/check_mps.py`，应该输出 `tensor([1.], device='mps:0')`

## 训练模型

```bash
# 构造训练数据
uv run data/cn_novel/prepare.py   
# 训练模型，配置在 config 文件夹对应文件中
uv run train.py config/train_cn_novel.py
# 输出样例（并不是一个可用的模型，但是能正常输出）
uv run sample.py --out_dir=out-cn-novel

# 实际上微调是更加靠谱的路径
```