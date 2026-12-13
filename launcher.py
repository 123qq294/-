"""
LinguaLab 便携版启动器。
双击后：启动本地 Flask 服务 -> 自动打开浏览器 -> 关闭窗口即退出。

打包命令（在项目根目录执行）：
    pyinstaller --noconfirm --clean --name LinguaLab --collect-all sentencepiece launcher.py
打包后把 checkpoints/、data/、index.html、app.js、styles.css 复制到 dist/LinguaLab/ 下。
"""

import os
import sys
import time
import threading
import webbrowser


def _base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def main():
    base = _base_dir()
    os.chdir(base)                      # 保证相对路径（data/、checkpoints/）可用
    sys.path.insert(0, base)

    import app as backend

    port = int(os.environ.get("PORT", "5000"))
    backend.startup()

    server = threading.Thread(
        target=lambda: backend.app.run(
            host="127.0.0.1", port=port, debug=False,
            threaded=True, use_reloader=False
        ),
        daemon=True,
    )
    server.start()

    time.sleep(2.0)
    url = f"http://127.0.0.1:{port}"
    try:
        webbrowser.open(url)
    except Exception:
        pass

    print(f"LinguaLab 已启动：{url}")
    print("关闭本窗口即停止服务。")
    try:
        while server.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
