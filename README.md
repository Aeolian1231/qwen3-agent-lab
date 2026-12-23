# Qwen3 与 Agent 工程实践

目标是接到一条失败的 Agent 轨迹后，能判断应该改模型输入、工具接口、检索、训练数据还是推理配置。已有 Python、PyTorch 和数学基础可以直接开始。

## 从这里开始

在本目录运行以下命令。第一课只依赖 Python 标准库，无需下载权重。

```powershell
python labs/context.py
python labs/context.py --tool 256 --sessions 4
```

从 [第一课 · 上下文与 KV Cache](lessons/01.md) 或 [第二课 · 分词与聊天模板](lessons/02.md) 开始。用 [完整学习计划](PLAN.md) 浏览后续主题，用 [进度表](PROGRESS.md) 记录下一步。

课程正文、实验步骤和练习统一写在 `lessons/` 下。聊天用于发文档入口、报告进度和处理学习中遇到的问题。

## 设备与预算

按 8 GiB 级显卡、16 GB 内存设计。先用 Qwen3-0.6B 做推理，短序列、单样本起步。训练先用微型随机模型，LoRA 作为选做。只有实际遇到持续显存不足或确需多卡并发测试时，才估算云端小时数和预算。

## 保存与同步

只提交学习笔记、代码和脱敏后的汇总结果。原始轨迹和数据放在 private/。提交前检查差异，首次推送需连接已有的 GitHub 仓库。

```powershell
git status --short
git add -- PROGRESS.md
git diff --cached
git commit -m "记录本次实验"
git push -u origin main
```

新笔记和代码按文件名加入 git add。之后可用 git push 同步已提交内容。没有后台自动上传。
