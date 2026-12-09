#!/bin/bash
# 笔鉴 macOS 启动器
# 用法：双击本文件，或在终端执行  ./启动笔鉴-mac.command [端口]
# 默认端口 8011（8010 若被占用可自行改端口）
cd "$(dirname "$0")" || exit 1

PORT="${1:-8011}"

# 优先使用已装好 opencv / numpy / python-docx / pypdf 的 Python 3.14 环境
PY="/Users/apple/mambaenv/py314/bin/python3.14"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

echo "使用 Python: $PY"
echo "启动后访问：http://127.0.0.1:$PORT"
exec "$PY" -m app.server --port "$PORT"
