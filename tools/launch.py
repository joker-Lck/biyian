"""笔鉴启动器：铸 token（尽力）→ 清端口 → 起服务 → 开浏览器。

LLM token：优先调 mimo llm-server issue（须在 MiMoCode 会话启动目录执行，
否则 base_url=null 会静默回退 mock）；失败则以 mock 模式启动并在控制台提示。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8010
MIMO_CWD = Path(os.path.expanduser("~"))  # 会话启动目录
LABEL = "biyjian-launcher"


def mint_token() -> dict:
    try:
        out = subprocess.run(
            ["mimo", "llm-server", "issue", "--json", "--label", LABEL, "--ttl", "12h"],
            capture_output=True, text=True, timeout=20, cwd=str(MIMO_CWD),
        )
        if out.returncode == 0 and out.stdout.strip():
            return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {}


def free_port(port: int) -> None:
    try:
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, timeout=10,
        )
        for line in out.stdout.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                pid = line.split()[-1]
                subprocess.run(["taskkill", "/f", "/pid", pid],
                               capture_output=True, timeout=10)
    except Exception:
        pass


def main() -> int:
    env = os.environ.copy()
    # 优先使用 .env 中的持久化 LLM 配置；否则铸 capability token；再否则 mock
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                env[key.strip()] = val.strip().strip('"').strip("'")
    if env.get("LLM_BASE_URL") and env.get("LLM_API_KEY") and env.get("LLM_MODEL"):
        print(f"[launcher] LLM config from .env -> vision mode (model={env['LLM_MODEL']})")
    else:
        tok = mint_token()
        if tok.get("api_key") and tok.get("base_url"):
            env["LLM_BASE_URL"] = tok["base_url"]
            env["LLM_API_KEY"] = tok["api_key"]
            env["LLM_MODEL"] = "xiaomi/mimo-v2.6-pro"
            print("[launcher] LLM token minted -> vision mode")
        else:
            print("[launcher] WARN: token mint failed -> mock mode (offline demo only)")

    free_port(PORT)
    time.sleep(0.5)
    log = open(ROOT / "server.log", "w", encoding="utf-8")
    subprocess.Popen(
        [sys.executable, "-m", "app.server", "--port", str(PORT)],
        cwd=str(ROOT), env=env,
        stdout=log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    url = f"http://127.0.0.1:{PORT}"
    for _ in range(20):
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            continue
    print(f"[launcher] ready: {url}")
    webbrowser.open(url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
