"""
LinguaLab — Flask 后端
只调用 translation_engine 中的真实 PyTorch 逻辑，不做任何模拟。
启动：python app.py  （默认 http://127.0.0.1:5000）
"""

import os
import sys

from flask import Flask, request, jsonify, send_from_directory

import translation_engine as engine

app = Flask(__name__, static_folder=None)

ROOT = os.path.dirname(os.path.abspath(
    sys.executable if getattr(sys, "frozen", False) else __file__
))


@app.get("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:filename>")
def static_files(filename):
    # 安全地只放行顶层静态文件与 data/ 目录
    top_level = ("styles.css", "app.js", "favicon.ico")
    if filename in top_level:
        return send_from_directory(ROOT, filename)
    if filename.startswith("data/"):
        data_path = os.path.join(ROOT, filename)
        if os.path.isfile(data_path):
            return send_from_directory(ROOT, filename)
    return ("Not Found", 404)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/status")
def api_status():
    try:
        return jsonify({"success": True, **engine.get_status()})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/api/dataset/load")
def api_dataset_load():
    data = request.get_json(force=True, silent=True) or {}
    path = data.get("path", "data/cmn.txt")
    try:
        result = engine.load_dataset(path)
        engine.refresh_model_list()
        return jsonify(result)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/config")
def api_config():
    data = request.get_json(force=True, silent=True) or {}
    try:
        result = engine.set_config(data)
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/train/start")
def api_train_start():
    try:
        # 先确保已加载数据集
        if not engine.state["dataset"]["loaded"]:
            engine.load_dataset(engine.state["config"].get("path", "data/cmn.txt"))
        result = engine.start_training()
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/train/stop")
def api_train_stop():
    try:
        result = engine.stop_training()
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.get("/api/train/status")
def api_train_status():
    try:
        return jsonify({"success": True, "training": engine.public_training_state()})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.get("/api/models")
def api_models():
    try:
        engine.refresh_model_list()
        return jsonify({"success": True, "models": engine.state["models"],
                        "active_model": engine.state["active_model"]})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/api/models/load")
def api_models_load():
    data = request.get_json(force=True, silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"success": False, "error": "filename 不能为空"}), 400
    try:
        result = engine.load_checkpoint(filename)
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/evaluate")
def api_evaluate():
    data = request.get_json(force=True, silent=True) or {}
    limit = int(data.get("limit", 100))
    try:
        result = engine.evaluate_sacrebleu(limit=limit)
        return jsonify({"success": True, "evaluation": result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.post("/api/translate")
def api_translate():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"success": False, "error": "text 不能为空"}), 400
    direction = (data.get("direction") or "").strip().lower()
    try:
        # 若请求方向与当前加载模型不一致，自动加载对应方向的检查点，避免用错模型
        if direction in ("en-zh", "zh-en"):
            snapshot = engine.state.get("_config_snapshot")
            current = (snapshot or {}).get("direction")
            if current != direction:
                fname = engine.find_best_checkpoint(direction)
                if not fname:
                    return jsonify({"success": False,
                                    "error": f"缺少 {direction.upper()} 方向的模型，请先训练或加载"}), 400
                engine.load_checkpoint(fname)
        result = engine.translate(text)
        return jsonify({"success": True, **result})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


def startup():
    """加载模型与默认数据集，供本地运行和打包启动器共用。"""
    engine.refresh_model_list()
    try:
        fname = engine.find_best_checkpoint("en-zh")
        if fname:
            engine.load_checkpoint(fname)
            print(f"启动时自动加载模型：{fname}", flush=True)
    except Exception as exc:
        print(f"启动自动加载模型失败：{exc}", flush=True)
    try:
        default_path = engine.state["dataset"].get("path")
        if default_path and os.path.exists(default_path):
            engine.load_dataset(default_path)
            print(f"启动时自动加载数据集：{default_path}", flush=True)
    except Exception as exc:
        print(f"启动自动加载数据集失败：{exc}", flush=True)


if __name__ == "__main__":
    startup()
    app.run(host="0.0.0.0", port=7860, debug=False, threaded=True)
