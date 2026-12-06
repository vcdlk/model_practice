# model_practice

最基础的模型结构练习。**不追求性能，只追求正确性。**

目前从零手写 Qwen3-0.6B 的 PyTorch 模型结构，练习张量维度、Attention、RoPE、归一化和残差连接，再加载官方权重验证前向计算与文本续写。

## 当前内容

- Qwen3-0.6B 的 GQA、Q/K RMSNorm、RoPE、因果 Attention、SwiGLU 和 DecoderLayer。
- 使用官方 tokenizer，通过参数名和形状加载 safetensors 权重。
- CPU FP32 推理，逐条处理输入，每次选取分数最高的 token 继续生成。
- embedding 和 lm_head 保留为独立参数，分别加载权重。

## 运行

使用 Python 3.12 和 uv，在项目目录执行：

```bash
uv sync
uv run python main.py
```

首次运行会从 Hugging Face 下载 `Qwen/Qwen3-0.6B` 的 tokenizer 和模型权重，之后使用本地缓存。模型使用 CPU FP32，运行时需要数 GB 内存。

在 `main.py` 的 `texts` 中修改输入。示例直接做文本续写，每条输入最多生成 32 个 token，遇到结束标记提前停止。

## 文件

- `model/Qwen3.py`：手写模型结构。
- `main.py`：加载 tokenizer、权重并运行文本续写。
- `model.txt`：参考模型的结构输出。
- `mymodel.txt`：手写模型的结构输出，方便对照。

当前练习范围是无 padding 的完整序列前向。KV cache、批量 padding mask、GPU 和低精度推理留待后续练习。

## 参考

- [Qwen3 技术报告](https://arxiv.org/abs/2505.09388)
- [Qwen3-0.6B 模型、权重和 tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B)
