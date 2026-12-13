"""
LinguaLab — 真实中英文神经机器翻译引擎
基于 PyTorch nn.TransformerEncoder/nn.TransformerDecoder 构建小型 Transformer。
不做任何模拟训练，所有 forward/loss/backward/optimizer.step 都是真实调用。
"""

import os
import re
import json
import time
import random
import hashlib
import threading
import math
from collections import Counter
from typing import Optional, List, Tuple, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

try:
    import sentencepiece as spm
    _HAS_SPM = True
except Exception:  # 未安装则回退整词分词
    spm = None
    _HAS_SPM = False

# ---------------------------------------------------------------------------
# 全局状态（供 Flask 后端与后台训练线程共享）
# ---------------------------------------------------------------------------

STATE_LOCK = threading.RLock()  # 改成可重入锁，避免 train_background -> refresh_model_list 死锁

state = {
    "dataset": {"loaded": False, "total": 0, "train": 0, "validation": 0, "test": 0,
                "path": "data/train_100k.txt", "size": 0, "train_pairs": [], "val_pairs": [], "test_pairs": []},
    "config": {
        "direction": "en-zh",
        "d_model": 256, "nhead": 8, "encoder_layers": 4, "decoder_layers": 4,
        "dim_feedforward": 1024, "dropout": 0.1, "max_len": 100,
        "batch_size": 32, "epochs": 10, "min_freq": 2, "warmup": 4000,
        "seed": 42, "optimizer": "adam"
    },
    "training": {
        "status": "idle", "epoch": 0, "total_epochs": 10,
        "progress": 0.0, "train_loss": None, "val_loss": None,
        "best_val_loss": None, "history": [], "logs": [], "stop_requested": False
    },
    "models": [],           # list of dicts describing checkpoint files
    "active_model": None,   # filename of currently loaded checkpoint
    "_model": None,         # loaded nn.Module
    "_src_vocab": None,
    "_tgt_vocab": None,
    "_device": None,
    "_config_snapshot": None
}

import sys as _sys

# 打包成可执行文件后，资源位于 exe 同级目录，而非临时解包目录
BASE_DIR = os.path.dirname(os.path.abspath(
    _sys.executable if getattr(_sys, "frozen", False) else __file__
))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

PAD, BOS, EOS, UNK = 0, 1, 2, 3

# 英文子词分词器（BPE）。训练时在语料上训练并注入；推理时从检查点还原。
_EN_SPM = None


def _set_en_tokenizer(sp):
    global _EN_SPM
    _EN_SPM = sp


# ---------------------------------------------------------------------------
# 数据处理
# ---------------------------------------------------------------------------

def _en_tokenize(text: str) -> List[str]:
    if _EN_SPM is not None:
        return _EN_SPM.encode(text.lower(), out_type=str) or [text]
    text = text.lower()
    return re.findall(r"[a-z0-9']+|[^\w\s]", text) or [text]

def _zh_tokenize(text: str) -> List[str]:
    return [c for c in text.strip() if c.strip()]

def _tokenize(text: str, language: str) -> List[str]:
    if language in ("zh", "chinese", "中文"):
        return _zh_tokenize(text)
    return _en_tokenize(text)


class Vocabulary:
    """词表：token2id / id2token / 高频截断 / 特殊 token。"""
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.token2id = {"<pad>": PAD, "<bos>": BOS, "<eos>": EOS, "<unk>": UNK}
        self.id2token = {PAD: "<pad>", BOS: "<bos>", EOS: "<eos>", UNK: "<unk>"}
        self.freqs = Counter()
        self.built = False

    def add(self, tokens: List[str]):
        for t in tokens:
            self.freqs[t] += 1

    def build(self):
        if self.built:
            return
        for token, freq in self.freqs.most_common():
            if freq < self.min_freq:
                break
            if token not in self.token2id:
                idx = len(self.token2id)
                self.token2id[token] = idx
                self.id2token[idx] = token
        self.built = True

    def __len__(self):
        return len(self.token2id)

    def encode(self, tokens: List[str]) -> List[int]:
        return [BOS] + [self.token2id.get(t, UNK) for t in tokens] + [EOS]

    def decode(self, ids: List[int], skip_special: bool = True, sep: str = "") -> str:
        tokens = []
        for i in ids:
            if skip_special and i in (PAD, BOS, EOS):
                continue
            tokens.append(self.id2token.get(i, "<unk>"))
        return sep.join(tokens)


class TranslationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], src_lang: str, tgt_lang: str,
                 src_vocab: Vocabulary, tgt_vocab: Vocabulary, max_len: int):
        self.samples = []
        # pair 固定为 (en, zh)；src_lang 决定取哪一端作为源
        for pair in pairs:
            en_text, zh_text = pair[0], pair[1]
            src_text = zh_text if src_lang == "zh" else en_text
            tgt_text = en_text if src_lang == "zh" else zh_text
            src_ids = src_vocab.encode(_tokenize(src_text, src_lang))[:max_len]
            tgt_ids = tgt_vocab.encode(_tokenize(tgt_text, tgt_lang))[:max_len]
            if len(src_ids) < 2 or len(tgt_ids) < 2:
                continue
            self.samples.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    src_ids = [b[0] for b in batch]
    tgt_ids = [b[1] for b in batch]
    max_src = max(len(s) for s in src_ids)
    max_tgt = max(len(t) for t in tgt_ids)
    src_tensor = torch.tensor([s + [PAD] * (max_src - len(s)) for s in src_ids], dtype=torch.long)
    tgt_tensor = torch.tensor([t + [PAD] * (max_tgt - len(t)) for t in tgt_ids], dtype=torch.long)
    src_mask = (src_tensor != PAD).long()
    tgt_mask = (tgt_tensor != PAD).long()
    return src_tensor, src_mask, tgt_tensor, tgt_mask


# ---------------------------------------------------------------------------
# 真实 Transformer 模型
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MiniTransformer(nn.Module):
    """小型 Transformer Encoder-Decoder，真实调用 nn.Transformer。"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256,
                 nhead: int = 8, num_encoder_layers: int = 4, num_decoder_layers: int = 4,
                 dim_feedforward: int = 1024, dropout: float = 0.1, max_len: int = 500):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        self.pos_decoder = PositionalEncoding(d_model, max_len, dropout)

        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_encoder_layers, num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True
        )
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_key_padding_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None):
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_decoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        # causal mask for decoder self-attention
        tgt_len = tgt.size(1)
        tgt_mask = self.transformer.generate_square_subsequent_mask(tgt_len).to(src.device)
        memory_key_padding_mask = memory_key_padding_mask if memory_key_padding_mask is not None else src_key_padding_mask
        out = self.transformer(
            src_emb, tgt_emb,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_mask=tgt_mask
        )
        return self.output_proj(out)

    @torch.no_grad()
    def greedy_decode(self, src, max_len: int, bos_id: int, eos_id: int, pad_id: int,
                      src_key_padding_mask=None):
        self.eval()
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        batch_size = src.size(0)
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            tgt_emb = self.pos_decoder(self.tgt_embedding(generated) * math.sqrt(self.d_model))
            tgt_mask = self.transformer.generate_square_subsequent_mask(generated.size(1)).to(src.device)
            dec_out = self.transformer.decoder(
                tgt_emb, memory, tgt_mask=tgt_mask,
                tgt_key_padding_mask=(generated == pad_id),
                memory_key_padding_mask=src_key_padding_mask
            )
            logits = self.output_proj(dec_out[:, -1, :])
            next_ids = logits.argmax(dim=-1).unsqueeze(1)
            generated = torch.cat([generated, next_ids], dim=1)
            if (next_ids == eos_id).all():
                break
        return generated.tolist()

    @torch.no_grad()
    def beam_search_decode(self, src, max_len: int, bos_id: int, eos_id: int, pad_id: int,
                           beam_size: int = 4, length_penalty: float = 0.6,
                           no_repeat_ngram: int = 2, repetition_penalty: float = 1.2,
                           src_key_padding_mask=None):
        """Beam search 解码：带长度惩罚、重复 n-gram 阻止与重复惩罚。

        相比纯 greedy，能显著缓解短输入上的重复生成与词序错乱。
        返回 list[list[int]]，每个序列以 BOS 开头（可能含 EOS 结尾）。
        """
        self.eval()
        device = src.device
        batch_size = src.size(0)
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)
        results = []
        for b in range(batch_size):
            mem = memory[b:b + 1].expand(beam_size, -1, -1).contiguous()
            smask = (src_key_padding_mask[b:b + 1].expand(beam_size, -1).contiguous()
                     if src_key_padding_mask is not None else None)
            # 初始化：beam 个候选都从 [BOS] 开始，分数 0
            seqs = torch.full((beam_size, 1), bos_id, dtype=torch.long, device=device)
            beam_scores = torch.zeros(beam_size, device=device)
            done = []  # (list[int], normalized_score)
            for _step in range(max_len):
                cur_len = seqs.size(1)
                tgt_emb = self.pos_decoder(self.tgt_embedding(seqs) * math.sqrt(self.d_model))
                tgt_mask = self.transformer.generate_square_subsequent_mask(cur_len).to(device)
                dec_out = self.transformer.decoder(
                    tgt_emb, mem, tgt_mask=tgt_mask,
                    tgt_key_padding_mask=(seqs == pad_id),
                    memory_key_padding_mask=smask
                )
                logits = self.output_proj(dec_out[:, -1, :])  # (beam, V)
                # 重复惩罚：对已出现过的 token 按其 logit 符号缩放
                if repetition_penalty != 1.0:
                    for i in range(seqs.size(0)):
                        for tok in set(seqs[i].tolist()):
                            if tok in (pad_id, bos_id):
                                continue
                            if logits[i, tok] > 0:
                                logits[i, tok] = logits[i, tok] / repetition_penalty
                            else:
                                logits[i, tok] = logits[i, tok] * repetition_penalty
                log_probs = torch.log_softmax(logits.float(), dim=-1)  # (beam, V)
                V = log_probs.size(-1)
                # 阻止重复 n-gram：若末尾 n-1 个 token 与历史某 n-gram 前缀相同，禁用其末 token
                if no_repeat_ngram and cur_len >= no_repeat_ngram:
                    for i in range(seqs.size(0)):
                        gen = seqs[i].tolist()
                        prefix = tuple(gen[-(no_repeat_ngram - 1):])
                        for j in range(len(gen) - no_repeat_ngram + 1):
                            if tuple(gen[j:j + no_repeat_ngram - 1]) == prefix:
                                log_probs[i, gen[j + no_repeat_ngram - 1]] = -float('inf')
                # 累计分数，取 top 2*beam 以便有足够活跃候选
                scores = beam_scores.unsqueeze(1) + log_probs  # (beam, V)
                cand = min(beam_size * 2, scores.numel())
                top_scores, top_idx = scores.view(-1).topk(cand, dim=-1)
                beam_idx = top_idx // V
                token_idx = top_idx % V
                new_seqs = torch.cat([seqs[beam_idx], token_idx.unsqueeze(1)], dim=1)
                active_seqs, active_scores = [], []
                for k in range(cand):
                    tok = token_idx[k].item()
                    seq = new_seqs[k].tolist()
                    sc = top_scores[k].item()
                    if tok == eos_id:
                        norm = sc / (((5.0 + len(seq)) / 6.0) ** length_penalty)
                        done.append((seq, norm))
                    else:
                        active_seqs.append(seq)
                        active_scores.append(sc)
                active_seqs = active_seqs[:beam_size]
                active_scores = active_scores[:beam_size]
                if not active_seqs:
                    break
                seqs = torch.tensor(active_seqs, dtype=torch.long, device=device)
                beam_scores = torch.tensor(active_scores, dtype=torch.float, device=device)
                if len(done) >= beam_size:
                    break
            # 未结束的候选也纳入最终比较
            for i in range(seqs.size(0)):
                seq = seqs[i].tolist()
                sc = beam_scores[i].item()
                norm = sc / (((5.0 + len(seq)) / 6.0) ** length_penalty)
                done.append((seq, norm))
            best = max(done, key=lambda x: x[1])
            results.append(best[0])
        return results


# ---------------------------------------------------------------------------
# 数据加载与划分
# ---------------------------------------------------------------------------

def load_corpus(path: str) -> List[Tuple[str, str]]:
    pairs = []
    if not os.path.exists(path):
        raise FileNotFoundError(f"语料文件不存在：{path}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            en, zh = cols[0].strip(), cols[1].strip()
            if en and zh:
                pairs.append((en, zh))
    return pairs


def split_pairs(pairs: List[Tuple[str, str]], seed: int = 42) -> Tuple[List, List, List]:
    rng = random.Random(seed)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    n = len(pairs)
    n_train = int(n * 0.98)
    n_val = int(n * 0.01)
    train_idx = set(order[:n_train])
    val_idx = set(order[n_train:n_train + n_val])
    return ([pairs[i] for i in sorted(train_idx)],
            [pairs[i] for i in sorted(val_idx)],
            [pairs[i] for i in sorted(order[n_train + n_val:])])


def _spread_preview(items, count):
    """从整个语料中均匀抽取示例句对，优先选择长度适中的句子。"""
    pool = [p for p in items if 12 <= len(p[0]) <= 100] or list(items)
    if not pool:
        return []
    step = max(1, len(pool) // count)
    return pool[::step][:count]


def load_dataset(path: str) -> Dict:
    pairs = load_corpus(path)
    train, val, test = split_pairs(pairs, seed=state["config"]["seed"])
    file_size = os.path.getsize(path)
    # 预览用样本：在各数据划分中均匀抽样，展示真实语料
    samples = (
        [{"en": p[0], "zh": p[1], "split": "train"} for p in _spread_preview(train, 6)]
        + [{"en": p[0], "zh": p[1], "split": "validation"} for p in _spread_preview(val, 1)]
        + [{"en": p[0], "zh": p[1], "split": "test"} for p in _spread_preview(test, 1)]
    )
    with STATE_LOCK:
        state["dataset"] = {
            "loaded": True, "total": len(pairs),
            "train": len(train), "validation": len(val), "test": len(test),
            "path": path, "size": file_size,
            "train_pairs": train, "val_pairs": val, "test_pairs": test,
            "preview": samples
        }
    return {
        "success": True,
        "dataset": {
            "loaded": True, "total": len(pairs),
            "train": {"count": len(train)},
            "validation": {"count": len(val)},
            "test": {"count": len(test)},
            "path": path, "size": file_size,
            "samples": samples
        }
    }


# ---------------------------------------------------------------------------
# 模型构建 & 训练
# ---------------------------------------------------------------------------

def _build_vocabs(train_pairs, direction, min_freq):
    if direction == "en-zh":
        src_lang, tgt_lang = "en", "zh"
    else:
        src_lang, tgt_lang = "zh", "en"
    src_vocab = Vocabulary(min_freq=min_freq)
    tgt_vocab = Vocabulary(min_freq=min_freq)
    # pair 固定为 (en, zh)；zh-en 方向需交换源/目标文本
    for pair in train_pairs:
        en_text, zh_text = pair[0], pair[1]
        src_text = zh_text if direction == "zh-en" else en_text
        tgt_text = en_text if direction == "zh-en" else zh_text
        src_vocab.add(_tokenize(src_text, src_lang))
        tgt_vocab.add(_tokenize(tgt_text, tgt_lang))
    src_vocab.build()
    tgt_vocab.build()
    return src_vocab, tgt_vocab, src_lang, tgt_lang


def _noam_scheduler(optimizer, d_model: int, warmup_steps: int):
    """Noam 学习率调度器封装。"""
    step = {"n": 0}

    def lr_lambda(_):
        step["n"] += 1
        arg1 = step["n"] ** (-0.5)
        arg2 = step["n"] * warmup_steps ** (-1.5)
        return d_model ** (-0.5) * min(arg1, arg2) * 10000  # base LR scaling: 1e-4

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _device():
    cuda = torch.cuda.is_available()
    return torch.device("cuda" if cuda else "cpu")


def _train_en_spm(train_pairs, vocab_size: int = 8000):
    """在英文语料上训练 BPE 子词模型（sentencepiece），返回处理器。"""
    if not _HAS_SPM:
        raise RuntimeError("sentencepiece 未安装")
    import tempfile
    lines = [p[0].strip().lower() for p in train_pairs if p[0].strip()]
    fd, tmp = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        prefix = os.path.join(CHECKPOINT_DIR, "spm-en")
        spm.SentencePieceTrainer.train(
            input=tmp, model_prefix=prefix, vocab_size=vocab_size,
            model_type="bpe", character_coverage=0.9995,
            unk_id=UNK, bos_id=BOS, eos_id=EOS, pad_id=PAD,
            normalization_rule_name="identity", hard_vocab_limit=False,
            num_threads=os.cpu_count() or 4,
        )
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    sp = spm.SentencePieceProcessor()
    sp.load(prefix + ".model")
    return sp


def _decode_target(ids, tgt_vocab, tgt_lang: str) -> str:
    """把生成的目标 id 序列还原为文本：中文按字拼接，英文走 BPE 反解。"""
    if tgt_lang == "zh":
        text = tgt_vocab.decode(ids, skip_special=True)
        text = text.replace("<pad>", "").replace("<unk>", "")
        return " ".join(text.split())
    # 英文目标
    if _EN_SPM is not None:
        pieces = []
        for i in ids:
            tok = tgt_vocab.id2token.get(i, "")
            if not tok or tok in ("<pad>", "<bos>", "<eos>", "<unk>"):
                continue
            pieces.append(tok)
        text = _EN_SPM.decode(pieces) if pieces else ""
        return re.sub(r"\s+", " ", text).strip()
    text = tgt_vocab.decode(ids, skip_special=True, sep=" ")
    text = text.replace("<pad>", "").replace("<unk>", "")
    text = re.sub(r"\s+([,.?!;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def append_log(msg: str):
    ts = time.strftime("%H:%M:%S")
    entry = f"[{ts}] {msg}"
    with STATE_LOCK:
        state["training"]["logs"].append(entry)
        if len(state["training"]["logs"]) > 200:
            state["training"]["logs"] = state["training"]["logs"][-200:]


def train_background():
    """后台真实训练线程。"""
    cfg = state["config"]
    dataset = state["dataset"]
    if not dataset["loaded"] or not dataset["train_pairs"]:
        append_log("训练失败：数据集未加载")
        with STATE_LOCK:
            state["training"]["status"] = "error"
            state["training"]["error"] = "数据集未加载"
        return

    _write_training_lock()
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    device = _device()

    # 断点续训：可从既有检查点恢复词表、BPE 分词器与模型权重
    resume_ckpt = None
    resume_name = cfg.get("resume_from")
    if resume_name:
        rp = os.path.join(CHECKPOINT_DIR, resume_name)
        if os.path.isfile(rp):
            resume_ckpt = torch.load(rp, map_location="cpu", weights_only=False)
            append_log(f"断点续训：加载检查点 {resume_name}")
        else:
            append_log(f"断点续训：检查点不存在 {resume_name}，改为从头训练")

    if resume_ckpt is not None:
        src_vocab = resume_ckpt["src_vocab"]
        tgt_vocab = resume_ckpt["tgt_vocab"]
        src_lang, tgt_lang = ("en", "zh") if cfg["direction"] == "en-zh" else ("zh", "en")
        if resume_ckpt.get("en_spm_proto") is not None and _HAS_SPM:
            sp = spm.SentencePieceProcessor()
            sp.load_from_serialized_proto(resume_ckpt["en_spm_proto"])
            _set_en_tokenizer(sp)
            append_log(f"断点续训：还原 BPE 分词器，piece 数 {sp.get_piece_size()}")
        append_log(f"断点续训：沿用词表 源 {len(src_vocab)}，目标 {len(tgt_vocab)}")
    else:
        # 训练英文 BPE 子词模型，显著降低未登录词（UNK）
        bpe_min_freq = cfg["min_freq"]
        try:
            sp = _train_en_spm(dataset["train_pairs"], vocab_size=8000)
            _set_en_tokenizer(sp)
            bpe_min_freq = 1
            append_log(f"训练英文 BPE 分词器：piece 数 {sp.get_piece_size()}，UNK 率将大幅下降")
        except Exception as exc:
            _set_en_tokenizer(None)
            append_log(f"BPE 分词不可用，回退整词分词：{exc}")

        src_vocab, tgt_vocab, src_lang, tgt_lang = _build_vocabs(
            dataset["train_pairs"], cfg["direction"], bpe_min_freq
        )

        append_log(f"构建词表：源词表 {len(src_vocab)}，目标词表 {len(tgt_vocab)}")
    append_log(f"翻译方向：{src_lang.upper()} → {tgt_lang.upper()}，设备：{device}")

    # DataLoader
    train_ds = TranslationDataset(dataset["train_pairs"], src_lang, tgt_lang, src_vocab, tgt_vocab, cfg["max_len"])
    val_ds = TranslationDataset(dataset["val_pairs"], src_lang, tgt_lang, src_vocab, tgt_vocab, cfg["max_len"])
    if len(train_ds) < 10:
        append_log("训练样本过少，尝试降低 min_freq")
        # rebuild with min_freq=1
        src_vocab, tgt_vocab, src_lang, tgt_lang = _build_vocabs(dataset["train_pairs"], cfg["direction"], 1)
        train_ds = TranslationDataset(dataset["train_pairs"], src_lang, tgt_lang, src_vocab, tgt_vocab, cfg["max_len"])
        val_ds = TranslationDataset(dataset["val_pairs"], src_lang, tgt_lang, src_vocab, tgt_vocab, cfg["max_len"])
        append_log(f"词表重建：源 {len(src_vocab)}，目标 {len(tgt_vocab)}，训练样本 {len(train_ds)}")

    if len(train_ds) == 0:
        append_log("训练样本为空，终止")
        with STATE_LOCK:
            state["training"]["status"] = "error"
            state["training"]["error"] = "训练样本为空"
        return

    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              collate_fn=collate_fn, generator=g, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn)

    # 构建模型
    try:
        model = MiniTransformer(
            src_vocab_size=len(src_vocab), tgt_vocab_size=len(tgt_vocab),
            d_model=cfg["d_model"], nhead=cfg["nhead"],
            num_encoder_layers=cfg["encoder_layers"], num_decoder_layers=cfg["decoder_layers"],
            dim_feedforward=cfg["dim_feedforward"], dropout=cfg["dropout"],
            max_len=cfg["max_len"] + 10
        )
    except Exception as exc:
        append_log(f"模型构建失败：{exc}")
        with STATE_LOCK:
            state["training"]["status"] = "error"
            state["training"]["error"] = str(exc)
        return

    model = model.to(device)
    if resume_ckpt is not None:
        try:
            model.load_state_dict(resume_ckpt["model_state_dict"])
            append_log("断点续训：已加载模型权重")
        except Exception as exc:
            append_log(f"断点续训：加载权重失败，改为随机初始化（{exc}）")
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    append_log(f"模型参数量：{param_count:,}")

    optimizer = optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)
    scheduler = _noam_scheduler(optimizer, cfg["d_model"], cfg["warmup"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    best_val = cfg.get("resume_best_val", float("inf")) if resume_ckpt is not None else float("inf")
    history = []

    # 状态初始化
    with STATE_LOCK:
        state["training"].update({
            "status": "running", "epoch": 0, "current_epoch": 0, "total_epochs": cfg["epochs"],
            "progress": 0.0, "train_loss": None, "val_loss": None,
            "best_val_loss": None, "history": [], "stop_requested": False,
            "error": None
        })

    checkpoint_base = os.path.join(CHECKPOINT_DIR,
                                   f"transformer-{cfg['direction']}-{cfg['d_model']}d-{cfg['encoder_layers']}L")
    total_batches = max(len(train_loader), 1)

    for epoch in range(1, cfg["epochs"] + 1):
        # ---- stop requested? ----
        with STATE_LOCK:
            if state["training"].get("stop_requested"):
                append_log(f"收到停止信号，在 epoch {epoch-1} 后保存 latest 检查点")
                _save_checkpoint(checkpoint_base + ".interrupt.pt", model, src_vocab, tgt_vocab, cfg, device)
                state["training"]["status"] = "stopped"
                return

        # ---- train ----
        model.train()
        total_loss = 0.0
        n_batches = 0
        train_correct = 0
        train_total = 0
        t0 = time.time()
        for src, src_mask, tgt, tgt_mask in train_loader:
            src, src_mask = src.to(device), src_mask.to(device)
            tgt, tgt_mask = tgt.to(device), tgt_mask.to(device)
            # teacher forcing: decoder input = tgt[:, :-1], target = tgt[:, 1:]
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            tgt_input_mask = tgt_mask[:, :-1]
            logits = model(src, tgt_input, src_key_padding_mask=(src_mask == 0),
                           tgt_key_padding_mask=(tgt_input_mask == 0))
            logits = logits.reshape(-1, logits.size(-1))
            tgt_output_flat = tgt_output.reshape(-1)
            loss = criterion(logits, tgt_output_flat)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
            with torch.no_grad():
                pred_flat = logits.argmax(dim=-1)
                keep = tgt_output_flat != PAD
                train_correct += int((pred_flat[keep] == tgt_output_flat[keep]).sum().item())
                train_total += int(keep.sum().item())

            with STATE_LOCK:
                if state["training"].get("stop_requested"):
                    break
                # 每 5 个 batch 刷新一次进度，让前端在第一轮内也能看到进展
                if n_batches % 5 == 0:
                    frac = min(n_batches / total_batches, 0.999)
                    state["training"].update({
                        "current_epoch": epoch,
                        "progress": ((epoch - 1) + frac) / cfg["epochs"] * 100.0,
                    })

        with STATE_LOCK:
            if state["training"].get("stop_requested"):
                append_log(f"训练已在 epoch {epoch} 中途停止，保存中断检查点")
                _save_checkpoint(checkpoint_base + ".interrupt.pt", model, src_vocab, tgt_vocab, cfg, device)
                state["training"]["status"] = "stopped"
                return

        train_loss = total_loss / max(n_batches, 1)

        # ---- validate ----
        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for src, src_mask, tgt, tgt_mask in val_loader:
                src, src_mask = src.to(device), src_mask.to(device)
                tgt, tgt_mask = tgt.to(device), tgt_mask.to(device)
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                tgt_input_mask = tgt_mask[:, :-1]
                logits = model(src, tgt_input, src_key_padding_mask=(src_mask == 0),
                               tgt_key_padding_mask=(tgt_input_mask == 0))
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))
                val_loss_sum += loss.item()
                val_batches += 1
                pred_flat = logits.reshape(-1, logits.size(-1)).argmax(dim=-1)
                tgt_flat = tgt_output.reshape(-1)
                keep = tgt_flat != PAD
                val_correct += int((pred_flat[keep] == tgt_flat[keep]).sum().item())
                val_total += int(keep.sum().item())

        val_loss = val_loss_sum / max(val_batches, 1)
        train_acc = 100.0 * train_correct / max(train_total, 1)
        val_acc = 100.0 * val_correct / max(val_total, 1)
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        append_log(f"Epoch {epoch}/{cfg['epochs']}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                   f"train_acc={train_acc:.2f}%  val_acc={val_acc:.2f}%  lr={lr:.6f}  [{elapsed:.1f}s]")

        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "train_acc": round(train_acc, 2), "val_acc": round(val_acc, 2),
                        "learning_rate": f"{lr:.6f}"})

        # save checkpoint
        _save_checkpoint(checkpoint_base + ".latest.pt", model, src_vocab, tgt_vocab, cfg, device)
        if val_loss < best_val:
            best_val = val_loss
            _save_checkpoint(checkpoint_base + ".best.pt", model, src_vocab, tgt_vocab, cfg, device)
            append_log(f"  ★ 新的最佳验证损失 {best_val:.4f}，已保存 best.pt")

        with STATE_LOCK:
            state["training"].update({
                "epoch": epoch, "current_epoch": epoch, "progress": epoch / cfg["epochs"] * 100.0,
                "train_loss": train_loss, "val_loss": val_loss,
                "train_acc": train_acc, "val_acc": val_acc, "best_val_loss": best_val,
                "history": list(history)
            })

    # training done
    _save_checkpoint(checkpoint_base + ".final.pt", model, src_vocab, tgt_vocab, cfg, device)
    append_log(f"训练完成！最佳验证损失 {best_val:.4f}")

    with STATE_LOCK:
        state["training"].update({
            "status": "completed", "progress": 100.0,
            "epoch": cfg["epochs"], "train_loss": train_loss,
            "val_loss": val_loss, "best_val_loss": best_val,
            "history": list(history)
        })
        state["_model"] = model
        state["_src_vocab"] = src_vocab
        state["_tgt_vocab"] = tgt_vocab
        state["_device"] = device
        state["_config_snapshot"] = dict(cfg)
        state["active_model"] = os.path.basename(checkpoint_base + ".final.pt")
        refresh_model_list()


def _save_checkpoint(path: str, model: MiniTransformer, src_vocab: Vocabulary,
                     tgt_vocab: Vocabulary, cfg: Dict, device: torch.device):
    payload = {
        "model_state_dict": model.state_dict(),
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab,
        "config": dict(cfg),
        "d_model": cfg["d_model"], "nhead": cfg["nhead"],
        "num_encoder_layers": cfg["encoder_layers"],
        "num_decoder_layers": cfg["decoder_layers"],
        "dim_feedforward": cfg["dim_feedforward"],
        "tokenizer": "bpe" if _EN_SPM is not None else "word",
        "device": str(device)
    }
    if _EN_SPM is not None:
        # 序列化 BPE 模型，保证推理时能还原完全一致的分词
        payload["en_spm_proto"] = _EN_SPM.serialized_model_proto()
    torch.save(payload, path)


def find_best_checkpoint(direction: str):
    """按方向查找可用的最佳检查点（优先 best，其次最新非中断）。"""
    if not os.path.isdir(CHECKPOINT_DIR):
        return None
    prefix = f"transformer-{direction}-"
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith(prefix) and f.endswith(".pt")]
    if not files:
        return None
    best = [f for f in files if f.endswith(".best.pt")]
    pool = best or [f for f in files if "interrupt" not in f] or files
    return max(pool, key=lambda f: os.path.getmtime(os.path.join(CHECKPOINT_DIR, f)))


def refresh_model_list():
    models = []
    if os.path.isdir(CHECKPOINT_DIR):
        for fname in sorted(os.listdir(CHECKPOINT_DIR), reverse=True):
            fpath = os.path.join(CHECKPOINT_DIR, fname)
            if not os.path.isfile(fpath):
                continue
            if fname.startswith("."):
                continue
            if not fname.endswith(".pt"):
                continue
            size = os.path.getsize(fpath)
            try:
                # 只加载元数据（torch.load 会整体反序列化，但我们只取需要的字段）
                ckpt = torch.load(fpath, map_location="cpu", weights_only=False)
                cfg = ckpt.get("config", {})
                val_loss = None
                models.append({
                    "filename": fname,
                    "direction": cfg.get("direction", "en-zh"),
                    "epoch": fname.split("-")[-1].replace(".pt", "").replace("interrupt", "interrupted"),
                    "val_loss": val_loss,
                    "size": size,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(fpath)))
                })
            except Exception:
                models.append({
                    "filename": fname,
                    "direction": "—",
                    "epoch": "—",
                    "val_loss": None,
                    "size": size,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(fpath)))
                })
    with STATE_LOCK:
        state["models"] = models


def load_checkpoint(filename: str) -> Dict:
    path = os.path.join(CHECKPOINT_DIR, filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"检查点不存在：{filename}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = _device()

    src_vocab = ckpt["src_vocab"]
    tgt_vocab = ckpt["tgt_vocab"]

    # 还原 BPE 分词器（若检查点使用子词分词）
    if ckpt.get("en_spm_proto") is not None and _HAS_SPM:
        sp = spm.SentencePieceProcessor()
        sp.load_from_serialized_proto(ckpt["en_spm_proto"])
        _set_en_tokenizer(sp)
    else:
        _set_en_tokenizer(None)

    model = MiniTransformer(
        src_vocab_size=len(src_vocab), tgt_vocab_size=len(tgt_vocab),
        d_model=ckpt["d_model"], nhead=ckpt["nhead"],
        num_encoder_layers=ckpt["num_encoder_layers"],
        num_decoder_layers=ckpt["num_decoder_layers"],
        dim_feedforward=ckpt["dim_feedforward"], dropout=0.0,
        max_len=cfg["max_len"] + 10
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    with STATE_LOCK:
        state["_model"] = model
        state["_src_vocab"] = src_vocab
        state["_tgt_vocab"] = tgt_vocab
        state["_device"] = device
        state["_config_snapshot"] = dict(cfg)
        state["active_model"] = filename

    refresh_model_list()
    param_count = sum(p.numel() for p in model.parameters())
    return {"filename": filename, "device": str(device), "params": param_count}


def translate(text: str) -> Dict:
    with STATE_LOCK:
        model = state["_model"]
        src_vocab = state["_src_vocab"]
        tgt_vocab = state["_tgt_vocab"]
        device = state["_device"]
        cfg = state["_config_snapshot"]
        active_model = state["active_model"]
    if model is None or src_vocab is None or tgt_vocab is None:
        raise RuntimeError("请先加载模型")

    direction = cfg["direction"] if cfg else "en-zh"
    src_lang = "zh" if direction == "zh-en" else "en"
    tgt_lang = "en" if direction == "zh-en" else "zh"

    tokens = _tokenize(text.strip(), src_lang)
    ids = src_vocab.encode(tokens)[:cfg["max_len"]]
    # 统计未登录词（OOV）：content 部分去掉 BOS/EOS 后 UNK 的占比
    content_ids = ids[1:-1]
    oov_count = sum(1 for i in content_ids if i == UNK)
    unk_ratio = oov_count / len(content_ids) if content_ids else 0.0
    oov_tokens = [t for t, i in zip(tokens, content_ids) if i == UNK]
    src = torch.tensor([ids], dtype=torch.long, device=device)
    src_mask = (src != PAD).to(device)

    with torch.no_grad():
        generated = model.beam_search_decode(
            src, max_len=cfg["max_len"], bos_id=BOS, eos_id=EOS, pad_id=PAD,
            beam_size=4, length_penalty=0.6, no_repeat_ngram=2, repetition_penalty=1.2,
            src_key_padding_mask=(src_mask == 0)
        )
    predicted_ids = generated[0][1:]  # skip BOS in output
    # truncate at first EOS
    try:
        first_eos = predicted_ids.index(EOS)
        predicted_ids = predicted_ids[:first_eos]
    except ValueError:
        pass
    translation = _decode_target(predicted_ids, tgt_vocab, tgt_lang)
    return {
        "translation": translation,
        "tokens_in": len(tokens),
        "tokens_out": len(predicted_ids),
        "model": active_model,
        "direction": direction,
        "decoding": "beam_search",
        "unk_ratio": round(unk_ratio, 3),
        "oov_tokens": oov_tokens[:10]
    }


def evaluate_sacrebleu(limit: int = 100) -> Dict:
    from sacrebleu.metrics import BLEU, BLEUScore
    with STATE_LOCK:
        model = state["_model"]
        src_vocab = state["_src_vocab"]
        tgt_vocab = state["_tgt_vocab"]
        device = state["_device"]
        cfg = state["_config_snapshot"]
        test_pairs = state["dataset"].get("test_pairs", [])
    if model is None:
        raise RuntimeError("请先加载模型")
    if not test_pairs:
        raise RuntimeError("测试集为空")

    direction = cfg["direction"] if cfg else "en-zh"
    src_lang = "zh" if direction == "zh-en" else "en"
    tgt_lang = "en" if direction == "zh-en" else "zh"

    # sacrebleu expects tokenized strings; we'll also provide raw refs for display
    targets = test_pairs[:limit]
    preds_raw = []   # 最终字符串
    refs_raw = []    # 参考字符串
    samples = []
    batch_size = 8

    for start in range(0, len(targets), batch_size):
        chunk = targets[start:start + batch_size]
        src_ids_list = []
        chunk_src = []  # 按方向取出的源文本（用于 samples 展示）
        # pair 固定为 (en, zh)；zh-en 方向源是中文
        for pair in chunk:
            en_text, zh_text = pair[0], pair[1]
            src_text = zh_text if direction == "zh-en" else en_text
            chunk_src.append(src_text)
            toks = _tokenize(src_text.strip(), src_lang)
            ids = src_vocab.encode(toks)[:cfg["max_len"]]
            src_ids_list.append(ids)
        # pad
        max_len = max(len(ids) for ids in src_ids_list)
        src_tensor = torch.tensor(
            [ids + [PAD] * (max_len - len(ids)) for ids in src_ids_list], dtype=torch.long, device=device
        )
        src_mask = (src_tensor != PAD).to(device)
        with torch.no_grad():
            generated = model.beam_search_decode(
                src_tensor, max_len=cfg["max_len"], bos_id=BOS, eos_id=EOS, pad_id=PAD,
                beam_size=4, length_penalty=0.6, no_repeat_ngram=2, repetition_penalty=1.2,
                src_key_padding_mask=(src_mask == 0)
            )
        for i in range(len(chunk)):
            ids = generated[i][1:]
            try:
                first_eos = ids.index(EOS)
                ids = ids[:first_eos]
            except ValueError:
                pass
            if tgt_lang == "zh":
                pred_text = tgt_vocab.decode(ids, skip_special=True)
                pred_text = pred_text.replace("<pad>", "").replace("<unk>", "").strip()
                pred_text = " ".join(pred_text.split())
            else:
                pred_text = _decode_target(ids, tgt_vocab, tgt_lang)
            en_text, zh_text = chunk[i][0], chunk[i][1]
            ref_text = en_text if direction == "zh-en" else zh_text
            preds_raw.append(pred_text)
            refs_raw.append(ref_text)
            if len(samples) < 8:
                samples.append({"source": chunk_src[i], "prediction": pred_text, "reference": ref_text})

    # 中文无空格，必须用字级 tokenizer（WMT 中译标准），否则 bigram 恒为 0
    tok = "zh" if tgt_lang == "zh" else "13a"
    bleu = BLEU(lowercase=True, tokenize=tok)
    bleu_score_obj = bleu.corpus_score(preds_raw, [refs_raw])

    return {
        "score": bleu_score_obj.score,
        "direction": direction,
        "bp": bleu_score_obj.bp,
        "sys_len": bleu_score_obj.sys_len,
        "ref_len": bleu_score_obj.ref_len,
        "precisions": list(bleu_score_obj.precisions),
        "samples": samples,
        "limit": len(targets)
    }


# ---------------------------------------------------------------------------
# 环境信息
# ---------------------------------------------------------------------------

def environment_info() -> Dict:
    import importlib.metadata
    try:
        torch_version = importlib.metadata.version("torch")
    except Exception:
        torch_version = getattr(torch, "__version__", "unknown")
    return {
        "torch_installed": True,
        "torch_version": torch_version,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }


TRAINING_LOCK_PATH = os.path.join("logs", "training.lock")


def _pid_alive(pid: int) -> bool:
    """Windows 安全地检测进程是否存活（不发送信号，避免误杀）。"""
    try:
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    except Exception:
        return False


def _write_training_lock():
    try:
        os.makedirs(os.path.dirname(TRAINING_LOCK_PATH) or ".", exist_ok=True)
        with open(TRAINING_LOCK_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass


def external_training_pid():
    """若存在其他仍在运行的训练进程（如后台脚本），返回其 PID。"""
    try:
        with open(TRAINING_LOCK_PATH, encoding="utf-8") as f:
            pid = int(f.read().strip())
        if pid != os.getpid() and _pid_alive(pid):
            return pid
    except Exception:
        pass
    return None


def public_training_state() -> Dict:
    """对外暴露的训练状态；外部训练进程运行时合成 running 状态，
    避免网页误以为空闲而重复启动训练。"""
    t = {k: v for k, v in state["training"].items() if k != "stop_requested"}
    if t.get("status") != "running" and external_training_pid():
        t = {**t, "status": "running", "external": True,
             "current_epoch": 0, "total_epochs": 0, "progress": 0.0}
    return t


def get_status() -> Dict:
    dataset = state["dataset"]
    dataset_preview = {
        "loaded": dataset["loaded"], "total": dataset["total"],
        "train": {"count": dataset["train"]},
        "validation": {"count": dataset["validation"]},
        "test": {"count": dataset["test"]},
        "path": dataset["path"], "size": dataset["size"],
        "samples": dataset.get("preview", [])
    }
    training = public_training_state()
    return {
        "environment": environment_info(),
        "config": dict(state["config"]),
        "dataset": dataset_preview,
        "training": training,
        "models": list(state["models"]),
        "active_model": state["active_model"]
    }


def set_config(new_config: Dict) -> Dict:
    # sanitize
    allowed = {"direction", "d_model", "nhead", "encoder_layers", "decoder_layers",
               "dim_feedforward", "dropout", "max_len", "batch_size", "epochs",
               "min_freq", "warmup", "seed", "optimizer"}
    for key in allowed:
        if key in new_config and new_config[key] is not None:
            if key in ("direction", "optimizer"):
                state["config"][key] = str(new_config[key])
            else:
                try:
                    state["config"][key] = float(new_config[key]) if key == "dropout" else int(new_config[key])
                except (TypeError, ValueError):
                    pass
    # validate d_model divisible by nhead
    if state["config"]["d_model"] % state["config"]["nhead"] != 0:
        # auto fix nhead
        for h in (8, 4, 2, 1):
            if state["config"]["d_model"] % h == 0:
                state["config"]["nhead"] = h
                break
    return {"config": dict(state["config"])}


def start_training():
    with STATE_LOCK:
        if state["training"]["status"] == "running":
            raise RuntimeError("训练已在运行中")
        if external_training_pid():
            raise RuntimeError("训练已在运行中")
        state["training"]["stop_requested"] = False
    t = threading.Thread(target=train_background, daemon=True)
    t.start()
    return {"thread_started": True}


def stop_training():
    with STATE_LOCK:
        if state["training"]["status"] != "running":
            return {"already_stopped": True}
        state["training"]["stop_requested"] = True
    append_log("收到停止请求，当前 epoch 结束后将保存检查点")
    return {"stop_requested": True}
