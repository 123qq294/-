# -*- coding: utf-8 -*-
"""后台训练脚本：BPE 子词分词 + 指定方向/轮数/语料，训练完自动评测 BLEU。
日志同时写入项目内 logs/ 目录，避免临时目录被系统清理而丢失进度。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import translation_engine as te

direction = sys.argv[1] if len(sys.argv) > 1 else "en-zh"
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
corpus = sys.argv[3] if len(sys.argv) > 3 else "data/train_100k.txt"
resume_from = sys.argv[4] if len(sys.argv) > 4 else None
resume_best = float(sys.argv[5]) if len(sys.argv) > 5 else None

os.makedirs("logs", exist_ok=True)
_logpath = os.path.join("logs", f"train_{direction}.log")
_logf = open(_logpath, "a", encoding="utf-8")

def _emit(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    _logf.write(line + "\n")
    _logf.flush()

_orig_log = te.append_log
def _log(m):
    _orig_log(m)
    _emit(m)
te.append_log = _log

_emit(f"=== start training direction={direction} epochs={epochs} corpus={corpus} tokenizer=BPE resume={resume_from} ===")
upd = {"direction": direction, "epochs": epochs}
if resume_from:
    upd["resume_from"] = resume_from
    upd["warmup"] = 600
    if resume_best is not None:
        upd["resume_best_val"] = resume_best
te.state["config"].update(upd)
te.load_dataset(corpus)
te.train_background()
_emit("=== TRAIN_DONE ===")

try:
    r = te.evaluate_sacrebleu(limit=300)
    _emit(f"=== BLEU {r['direction']} = {r['score']:.2f} ===")
    for s in r["samples"][:5]:
        _emit(f"  SRC: {s['source']}\n  PRED: {s['prediction']}\n  REF: {s['reference']}")
except Exception as e:
    _emit(f"=== EVAL_ERR {e} ===")
_emit("=== ALL_DONE ===")
