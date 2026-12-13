# LinguaLab · 中英文神经机器翻译

基于 PyTorch 从零实现的 **Transformer 编码器—解码器**，中英双向互译；前端为 Flask 单页应用。
所有译文均由模型**实时推理**产生，无任何预置答案或检索库。

## ✨ 功能

- 中→英 / 英→中 双向翻译（Beam Search 解码 + sentencepiece BPE 子词分词）
- 五个页面：**翻译 / 数据管理 / 模型配置 / 训练管理 / 模型管理**
- OOV 未登录词透明提示、训练损失曲线与准确率曲线、超参数调试面板

## 🤖 模型

| 方向 | 语料 | 分词 | 结构 | 检查点 |
|---|---|---|---|---|
| en → zh | 10 万句（Tatoeba + OPUS-100） | BPE 8000 | 256d / 4L / 8h | `checkpoints/transformer-en-zh-256d-4L.best.pt` |
| zh → en | 3.4 万句（Tatoeba） | 按字 | 256d / 4L / 8h | `checkpoints/transformer-zh-en-256d-4L.best.pt` |

## 🚀 运行

```bash
pip install -r requirements.txt
python app.py
```

浏览器打开 <http://127.0.0.1:5000>。启动时会自动加载 en-zh 模型与默认数据集。

## 📁 目录结构

```
.
├── app.py                 # Flask 后端入口（路由 + 启动自动加载）
├── translation_engine.py  # Transformer 模型、训练、推理、BLEU 评测
├── index.html             # 前端页面
├── app.js                 # 前端交互逻辑
├── styles.css             # 前端样式
├── _train_bpe.py          # BPE 训练入口（可复现训练）
├── run_eval.py            # BLEU 评测脚本
├── requirements.txt       # Python 依赖
├── README.md
├── checkpoints/           # 推理检查点 + BPE 分词器
│   ├── transformer-en-zh-256d-4L.best.pt
│   ├── transformer-zh-en-256d-4L.best.pt
│   └── spm-en.model / spm-en.vocab
└── data/                  # 训练语料
    ├── cmn.txt            # Tatoeba 英文-中文（34,464 句）
    └── train_100k.txt     # 当前训练集（100,000 句）
```

## 📊 复现训练

```bash
python _train_bpe.py --direction en-zh --epochs 8 --d_model 256
python run_eval.py --direction en-zh
```

## ⚠️ 说明

- `checkpoints/` 下两个 `.best.pt` 各约 50 MB，随仓库一并提交以便直接推理；其余变体与备份已被 `.gitignore` 排除。
- 数据集原始大文件（OPUS parquet 等）未入库，仅保留精选的 `data/train_100k.txt` 与 `data/cmn.txt`。
- 纯 CPU 训练与推理，无需 GPU。
