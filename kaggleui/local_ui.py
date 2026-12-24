"""Local launcher UI for KaggleUI: one-click Modal deploy with live full terminal.

Run on your Mac (always local, no tunnel):
    python3 -m kaggleui.local_ui
then open http://127.0.0.1:8891

Features:
- Pick GPU (including cpu for free/no payment method) and press Run -> `modal deploy modal_app.py`
  streams the entire terminal live in the browser (same command can be re-run any number of times).
- Modal setup / install / logs presets + optional custom command.
- Copy-ready cells for Kaggle, Colab, Paperspace and restore commands.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
GPU_OPTIONS = ("cpu", "T4", "L4", "A10G", "L40S", "A100-40GB", "A100-80GB")

CELLS = {
    "kaggle": (
        'import os\nos.environ["KAGGLEUI_PERSIST"] = "1"\n'
        "!git clone https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git\n"
        "%cd kaggleui-llamacpp\n!pip install -q -e . ninja\n"
        "import kaggleui\nkaggleui.launch()"
    ),
    "colab": (
        "!git clone -q https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git && "
        "cd kaggleui-llamacpp && pip install -q -e . ninja && "
        'KAGGLEUI_PERSIST=1 python3 -c "import kaggleui; kaggleui.launch()"'
    ),
    "paperspace": (
        "!git clone https://github.com/Aadhavan-Pachauri/kaggleui-llamacpp.git\n"
        "%cd kaggleui-llamacpp\n!pip install -q -e . ninja\n"
        "import kaggleui\nkaggleui.launch()"
    ),
    "restore_datasets": "bash restore.sh YOURNAME/kaggleui-system YOURNAME/kaggleui-models",
    "restore_s3": "bash restore.sh",
    "modal_cli": "pip install -q modal && python3 -m modal setup && modal deploy modal_app.py",
}


@dataclass
class Job:
    id: str
    label: str
    cmd: list[str]
    cwd: str
    lines: list[str] = field(default_factory=list)
    status: str = "running"
    code: int | None = None
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    subscribers: list[asyncio.Queue] = field(default_factory=list)
    loop: asyncio.AbstractEventLoop | None = None

    def _push(self, item: str | None) -> None:
        loop = self.loop
        if loop is None or not loop.is_running() or not self.subscribers:
            return
        for q in list(self.subscribers):
            try:
                loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:
                pass

    def emit(self, line: str) -> None:
        text = line.rstrip("\r\n")
        self.lines.append(text)
        if len(self.lines) > 5000:
            del self.lines[:1000]
        self._push(text)

    def finish(self, code: int) -> None:
        self.status = "done" if code == 0 else "failed"
        self.code = code
        self.ended_at = time.time()
        self._push(None)


_jobs: dict[str, Job] = {}
_recent: deque[str] = deque(maxlen=20)


def _run_job(job: Job, env_extra: dict[str, str]) -> None:
    env = {**os.environ, **env_extra}
    try:
        proc = subprocess.Popen(job.cmd, cwd=job.cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        job.emit("$ " + " ".join(shlex.quote(c) for c in job.cmd))
        assert proc.stdout is not None
        for line in proc.stdout:
            job.emit(line)
        code = proc.wait()
    except Exception as exc:  # noqa: BLE001
        job.emit(f"ERROR: {type(exc).__name__}: {exc}")
        code = 1
    job.finish(code)


def start_job(label: str, cmd: list[str], env_extra: dict[str, str] | None = None) -> Job:
    job = Job(id=uuid.uuid4().hex[:10], label=label, cmd=cmd, cwd=str(REPO_ROOT))
    job.loop = asyncio.get_running_loop()
    _jobs[job.id] = job
    _recent.append(job.id)
    threading.Thread(target=_run_job, args=(job, env_extra or {}), daemon=True).start()
    return job


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>KaggleUI · Local Launcher</title>
<style>
:root{--bg:#0d1014;--panel:#151a20;--panel2:#1c222a;--line:#28313c;--fg:#e8edf2;--fg2:#9aa7b4;--fg3:#677584;--signal:#ff6b3d;--ok:#35c88a;--bad:#ff5c5c;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 20px;border-bottom:1px solid var(--line);background:var(--panel)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;letter-spacing:-.02em}
.bars{display:flex;align-items:flex-end;gap:3px;height:18px}.bars i{display:block;width:4px;background:var(--signal);border-radius:2px}.bars i:nth-child(1){height:8px}.bars i:nth-child(2){height:13px}.bars i:nth-child(3){height:18px}
.pill{font:12px var(--mono);color:var(--fg2);border:1px solid var(--line);border-radius:99px;padding:3px 10px}
main{max-width:1400px;margin:0 auto;padding:20px;display:grid;grid-template-columns:340px minmax(0,1fr);gap:20px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}
h2{margin:0 0 12px;font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--fg2)}
label{display:block;font-size:12px;color:var(--fg2);margin:10px 0 5px}
select,input,textarea{width:100%;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font:13px var(--mono)}
textarea{resize:vertical;min-height:64px}
button{cursor:pointer;border-radius:8px;border:1px solid var(--line);background:var(--panel2);color:var(--fg);padding:8px 12px;font-size:13px;font-weight:600;transition:.15s}
button:hover{border-color:var(--fg3)}button:disabled{opacity:.45;cursor:not-allowed}
.primary{background:var(--signal);border-color:var(--signal);color:#140b06}.primary:hover{filter:brightness(1.1)}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}.row>button{flex:1}
.hint{color:var(--fg3);font-size:12px;margin-top:8px}
.term-wrap{display:flex;flex-direction:column;min-height:640px}
.term-head{display:flex;align-items:center;gap:10px;justify-content:space-between;margin-bottom:10px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--fg3)}.dot.run{background:var(--signal);box-shadow:0 0 8px var(--signal)}.dot.ok{background:var(--ok)}.dot.bad{background:var(--bad)}
#term{flex:1;overflow:auto;background:#080a0d;border:1px solid var(--line);border-radius:10px;padding:14px;font:12.5px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;min-height:560px;max-height:72vh}
#term .cmd{color:var(--signal)}#term .err{color:var(--bad)}#term .ok{color:var(--ok)}
.cell{margin-top:10px;border-top:1px solid var(--line);padding-top:10px}
.cell-head{display:flex;align-items:center;justify-content:space-between;font-size:12.5px;color:var(--fg2)}
pre{margin:8px 0 0;padding:10px;background:var(--bg);border:1px solid var(--line);border-radius:8px;font:11.5px/1.45 var(--mono);white-space:pre-wrap;overflow:auto;max-height:120px;color:var(--fg2)}
.status{font:12px var(--mono);color:var(--fg2)}
</style></head><body>
<header><div class="brand"><span class="bars"><i></i><i></i><i></i></span> KaggleUI · Local Launcher</div>
<span class="pill" id="repo"></span></header>
<main>
<section class="card">
  <h2>1 · Deploy to Modal</h2>
  <label for="gpu">GPU</label><select id="gpu"></select>
  <p class="hint" id="gpu-hint"></p>
  <div class="row"><button class="primary" id="deploy">▶ Run modal deploy</button></div>
  <div class="row"><button id="setup">Modal setup</button><button id="install">Install modal</button><button id="logs">App logs</button></div>
  <p class="hint">Runs <code>modal deploy modal_app.py</code> locally with <code>MODAL_GPU</code> set. Press Run again anytime — full terminal is streamed on the right.</p>

  <div class="cell"><div class="cell-head"><span>Custom command (local)</span></div>
    <textarea id="custom" placeholder="bash change.sh  /  git pull  /  python3 -m pytest -q"></textarea>
    <div class="row"><button id="run-custom">Run command</button></div>
  </div>

  <div class="cell"><div class="cell-head"><span>Copy a cell for another platform</span></div>
    <label for="preset">Target</label><select id="preset"></select>
    <div class="row"><button id="copy-cell">Copy command / cell</button></div>
    <pre id="cell-preview"></pre>
  </div>
</section>

<section class="card term-wrap">
  <div class="term-head"><div style="display:flex;align-items:center;gap:8px"><span class="dot" id="dot"></span><b id="job-label">Terminal</b><span class="status" id="status"></span></div>
  <div class="row" style="margin:0"><button id="copy-log">Copy log</button><button id="clear">Clear</button></div></div>
  <div id="term"></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
let ws = null, current = null, log = [];
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function lineHtml(s){
  let t = esc(s);
  if(t.startsWith('$ ')) return '<span class="cmd">'+t+'</span>';
  if(/error|failed|traceback|exception|not found/i.test(t)) return '<span class="err">'+t+'</span>';
  if(/success|ready|deployed|built image|saved image/i.test(t)) return '<span class="ok">'+t+'</span>';
  return t;
}
function append(line){log.push(line); $('term').innerHTML += lineHtml(line)+'\n'; $('term').scrollTop=$('term').scrollHeight}
function connect(id){
  if(ws) ws.close();
  $('term').innerHTML=''; log=[];
  $('dot').className='dot run'; $('status').textContent='running…';
  ws = new WebSocket((location.protocol==='https:'?'wss':'ws')+'://'+location.host+'/ws?job='+encodeURIComponent(id));
  ws.onmessage = ev => {
    const msg = JSON.parse(ev.data);
    if(msg.type==='line') append(msg.line);
    else if(msg.type==='done'){
      $('dot').className='dot '+(msg.code===0?'ok':'bad');
      $('status').textContent='exit '+msg.code+' · '+((msg.elapsed||0).toFixed(1))+'s';
    }
  };
  ws.onclose = () => { if($('dot').className==='dot run'){$('dot').className='dot bad';$('status').textContent='disconnected'} };
}
async function run(body,label){
  $('job-label').textContent=label||'Terminal';
  const r = await fetch('/api/run',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});
  const d = await r.json();
  if(d.error){append('ERROR: '+d.error);$('dot').className='dot bad';return}
  current=d.id; connect(d.id);
}
$('deploy').onclick = () => run({preset:'modal_deploy',gpu:$('gpu').value},'modal deploy · '+$('gpu').value);
$('setup').onclick = () => run({preset:'modal_setup'},'modal setup');
$('install').onclick = () => run({preset:'modal_install'},'pip install modal');
$('logs').onclick = () => run({preset:'modal_logs'},'modal app logs');
$('run-custom').onclick = () => { const c=$('custom').value.trim(); if(c) run({custom:c},'custom command'); };
$('copy-log').onclick = () => navigator.clipboard.writeText(log.join('\n'));
$('clear').onclick = () => {$('term').innerHTML='';log=[]};
$('copy-cell').onclick = () => navigator.clipboard.writeText($('cell-preview').textContent);
$('preset').onchange = () => $('cell-preview').textContent = CELLS[$('preset').value];
(async()=>{
  const c = await (await fetch('/api/config')).json();
  $('repo').textContent = c.repo_root;
  $('gpu').innerHTML = c.gpus.map(g=>'<option value="'+g+'"'+(g===c.default_gpu?' selected':'')+'>'+g+'</option>').join('');
  $('gpu-hint').textContent = c.modal_installed ? 'Modal CLI detected locally.' : 'Modal is not installed here — press Install modal first.';
  window.CELLS = c.cells;
  $('preset').innerHTML = Object.keys(c.cells).map(k=>'<option value="'+k+'">'+k+'</option>').join('');
  $('cell-preview').textContent = c.cells[$('preset').value];
  if(c.last_job){ current=c.last_job.id; $('job-label').textContent=c.last_job.label; connect(c.last_job.id); }
})();
</script></body></html>"""


def create_app() -> FastAPI:
    app = FastAPI(title="KaggleUI Local Launcher", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTML

    @app.get("/api/config")
    async def config():
        last = _jobs[_recent[-1]] if _recent else None
        return {
            "repo_root": str(REPO_ROOT),
            "gpus": list(GPU_OPTIONS),
            "default_gpu": "cpu",
            "modal_installed": shutil.which("modal") is not None,
            "cells": CELLS,
            "last_job": {"id": last.id, "label": last.label} if last else None,
        }

    @app.post("/api/run")
    async def run_job(body: dict = Body(...)):
        preset = str(body.get("preset") or "").strip()
        gpu = str(body.get("gpu") or "cpu").strip()
        custom = str(body.get("custom") or "").strip()
        if custom:
            job = start_job("custom command", ["bash", "-lc", custom])
            return {"id": job.id, "label": job.label}
        modal_exe = shutil.which("modal") or sys.executable
        if preset == "modal_deploy":
            if not shutil.which("modal") and modal_exe == sys.executable:
                return JSONResponse({"error": "modal CLI not installed — press 'Install modal' first"}, status_code=400)
            job = start_job(f"modal deploy · {gpu}", [modal_exe, "deploy", "modal_app.py"], {"MODAL_GPU": gpu})
        elif preset == "modal_setup":
            job = start_job("modal setup", [sys.executable, "-m", "modal", "setup"])
        elif preset == "modal_install":
            job = start_job("pip install modal", [sys.executable, "-m", "pip", "install", "-q", "modal"])
        elif preset == "modal_logs":
            job = start_job("modal app logs", [modal_exe, "app", "logs", "kaggleui"])
        else:
            return JSONResponse({"error": f"unknown preset '{preset}'"}, status_code=400)
        return {"id": job.id, "label": job.label}

    @app.get("/api/jobs")
    async def jobs():
        return [{"id": j.id, "label": j.label, "status": j.status, "code": j.code,
                 "lines": len(j.lines), "started_at": j.started_at} for j in (_jobs[i] for i in _recent)]

    @app.get("/api/jobs/{job_id}/log")
    async def job_log(job_id: str):
        job = _jobs.get(job_id)
        if not job:
            return JSONResponse({"error": "no such job"}, status_code=404)
        return {"id": job.id, "label": job.label, "status": job.status, "code": job.code, "log": "\n".join(job.lines)}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        job_id = websocket.query_params.get("job") or (_recent[-1] if _recent else "")
        job = _jobs.get(job_id)
        await websocket.accept()
        if job is None:
            await websocket.send_json({"type": "line", "line": "No job selected."})
            await websocket.send_json({"type": "done", "code": 1, "elapsed": 0})
            await websocket.close()
            return
        q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        job.loop = asyncio.get_running_loop()
        job.subscribers.append(q)
        try:
            for line in list(job.lines):
                await websocket.send_json({"type": "line", "line": line})
            if job.status == "running":
                while True:
                    item = await q.get()
                    if item is None:
                        break
                    await websocket.send_json({"type": "line", "line": item})
            await websocket.send_json({"type": "done", "code": job.code,
                                       "elapsed": (job.ended_at or time.time()) - job.started_at})
        except WebSocketDisconnect:
            pass
        finally:
            if q in job.subscribers:
                job.subscribers.remove(q)
    return app


def main(port: int = 8891, host: str = "127.0.0.1") -> None:
    print(f"KaggleUI Local Launcher → http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
