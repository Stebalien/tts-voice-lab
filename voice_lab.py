#!/usr/bin/env python3
"""tts-voice-lab: design a Qwen3-TTS voice in your browser, verify the clone.

Runs two gufo TTS servers (VoiceDesign for iterating on voice descriptions,
Base for cloning the take you liked) and a tiny stdlib web UI that manages
takes, the "best" reference, and clone verification.

Synthesis goes through gufo's OpenAI-compatible /v1/audio/speech, so the
models can sit on the NPU while you play. The winning take lands in the work
directory as reference.wav + reference.txt, ready for `--voice NAME=...`
server flags or a `reference_audio` request.
"""

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DESIGN_TEXT = "The morning fog drifted over the reservoir, and the city below was still asleep."
CLONE_TEXT = "Quick brown foxes jump over lazy dogs; six magpies watched the whole strange parade."

PRESET_VOICES = [
    "A calm, warm female narrator reading at an even, unhurried pace.",
    "A low, gravelly male voice, dry and deadpan, like a late-night radio host.",
    "A bright, friendly female voice with a slight smile, speaking clearly at a moderate pace.",
    "A measured, authoritative male voice, mid-thirties, precise consonants, minimal inflection.",
    "A soft, breathy young voice, gentle and quiet, close to the microphone.",
    "A mature female voice, kind and a little wry, with natural conversational rhythm.",
]


class Lab:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.workdir).expanduser()
        (self.work / "takes").mkdir(parents=True, exist_ok=True)
        self.servers = {}  # name -> (proc, port, ready)
        self.lock = threading.Lock()
        self.take_locks = {}

    # ---------------------------------------------------------------- takes

    def take_path(self, tid):
        return self.work / "takes" / f"{tid}.wav"

    def take_meta_path(self, tid):
        return self.work / "takes" / f"{tid}.json"

    def load_take(self, tid):
        meta_path = self.take_meta_path(tid)
        if not meta_path.exists() or not self.take_path(tid).exists():
            return None
        return json.loads(meta_path.read_text())

    def save_take(self, meta, wav):
        tid = meta["id"]
        self.take_path(tid).write_bytes(wav)
        self.take_meta_path(tid).write_text(json.dumps(meta, indent=1))
        return meta

    def takes(self):
        out = []
        for meta_path in sorted(
            (self.work / "takes").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError:
                continue
            out.append(meta)
        return out

    def best(self):
        path = self.work / "best.json"
        if path.exists():
            try:
                return json.loads(path.read_text()).get("id")
            except json.JSONDecodeError:
                return None
        return None

    def set_best(self, tid):
        take = self.load_take(tid)
        if take is None:
            raise ValueError("no such take")
        if take.get("kind") != "design":
            raise ValueError("only design takes can become the reference")
        (self.work / "best.json").write_text(json.dumps({"id": tid}))
        reference_wav = self.work / "reference.wav"
        reference_wav.write_bytes(self.take_path(tid).read_bytes())
        # The transcript is exact by construction: it is the text this take
        # was asked to speak, which is what a clone needs beside its audio.
        (self.work / "reference.txt").write_text(take["text"])
        return take

    # -------------------------------------------------------------- servers

    def start_server(self, name, model, port):
        cmd = [
            self.args.gufo,
            "serve",
            "tts",
            "--model",
            model,
            "--served-model-name",
            name,
            "--port",
            str(port),
        ]
        if not self.args.no_npu:
            cmd.append("--npu")
        log = open(self.work / f"{name}.log", "ab", buffering=0)
        print(f"[lab] starting {name}: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        self.servers[name] = [proc, port]

    def model_names(self):
        """Served model id per role; llama-swap names in proxy mode, our own
        --served-model-name in managed mode."""
        if self.args.tts_url:
            return {"design": self.args.design_model_name, "base": self.args.base_model_name}
        return {"design": "design", "base": "base"}

    def server_ready(self, name):
        """'ready' | 'loading' | 'idle' | 'dead' | None (role not configured).

        llama-swap owns model lifetime in proxy mode (load on demand, ttl
        unload), so 'idle' is normal, not an error; the managed servers should
        always be up, so anything but ready is 'dead'."""
        if self.args.tts_url:
            try:
                with urllib.request.urlopen(
                    self.args.tts_url.rstrip("/") + "/running", timeout=5
                ) as resp:
                    running = json.load(resp).get("running", [])
            except Exception:
                return "dead"
            want = self.model_names()[name]
            for entry in running:
                if entry.get("model") == want:
                    return "ready" if entry.get("state") == "running" else "loading"
            return "idle"
        entry = self.servers.get(name)
        if entry is None:
            return None  # not configured
        proc, _ = entry
        if proc.poll() is not None:
            return "dead"
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{entry[1]}/ready", timeout=2
            ) as resp:
                return "ready" if resp.status == 200 else "loading"
        except Exception:
            return "loading"

    def speech(self, name, body):
        if self.args.tts_url:
            base = self.args.tts_url.rstrip("/")
        else:
            if name not in self.servers:
                raise ValueError(f"no {name} server configured")
            base = f"http://127.0.0.1:{self.servers[name][1]}"
        body = dict(body, model=self.model_names()[name])
        req = urllib.request.Request(
            f"{base}/v1/audio/speech",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return resp.status, resp.read(), resp.headers.get("Content-Type", "audio/wav")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get("Content-Type", "application/json")

    def stop_servers(self):
        for name, (proc, _) in self.servers.items():
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass

    # ------------------------------------------------------------- requests

    def state(self):
        return {
            "design": (
                self.server_ready("design")
                if (self.args.tts_url or "design" in self.servers)
                else None
            ),
            "base": (
                self.server_ready("base")
                if (self.args.tts_url or "base" in self.servers)
                else None
            ),
            "takes": self.takes(),
            "best": self.best(),
            "presets": PRESET_VOICES,
            "design_text": DESIGN_TEXT,
            "clone_text": CLONE_TEXT,
            "workdir": str(self.work),
            "backend": self.args.tts_url or "managed",
        }

    def do_design(self, payload):
        instructions = (payload.get("instructions") or "").strip()
        text = (payload.get("text") or DESIGN_TEXT).strip()
        if not instructions:
            raise ValueError("instructions are required")
        status, body, _ = self.speech(
            "design",
            {"instructions": instructions, "input": text},
        )
        if status != 200:
            raise RuntimeError(f"design server: {body[:400]!r}")
        return self.save_take(
            {
                "id": time.strftime("%H%M%S-") + uuid.uuid4().hex[:6],
                "kind": "design",
                "instructions": instructions,
                "text": text,
                "ts": time.time(),
            },
            body,
        )

    def do_clone(self, payload):
        text = (payload.get("text") or CLONE_TEXT).strip()
        reference_wav = self.work / "reference.wav"
        reference_txt = self.work / "reference.txt"
        if not reference_wav.exists():
            raise ValueError("mark a design take as the reference first (star it)")
        body = {
            "input": text,
            "reference_audio": "data:audio/wav;base64,"
            + base64.b64encode(reference_wav.read_bytes()).decode(),
            "reference_text": reference_txt.read_text(),
        }
        status, audio, _ = self.speech("base", body)
        if status != 200:
            raise RuntimeError(f"base server: {audio[:400]!r}")
        return self.save_take(
            {
                "id": time.strftime("%H%M%S-") + uuid.uuid4().hex[:6],
                "kind": "clone",
                "text": text,
                "ts": time.time(),
            },
            audio,
        )

    def delete_take(self, tid):
        if self.best() == tid:
            raise ValueError("unstar it first")
        self.take_path(tid).unlink(missing_ok=True)
        self.take_meta_path(tid).unlink(missing_ok=True)


# --------------------------------------------------------------------- HTTP

INDEX = """<!doctype html>
<meta charset="utf-8">
<title>voice lab</title>
<style>
 body { font: 15px/1.45 system-ui; max-width: 52rem; margin: 2rem auto; padding: 0 1rem; color: #ddd; background: #191919; }
 h1 { font-size: 1.3rem; } h2 { font-size: 1.05rem; margin-top: 1.6rem; }
 textarea, input[type=text], select { width: 100%; box-sizing: border-box; background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: .45rem; font: inherit; }
 textarea { height: 4.2rem; }
 button { background: #3c6; color: #08130c; border: 0; border-radius: 4px; padding: .45rem .9rem; font: inherit; font-weight: 600; cursor: pointer; }
 button.minor { background: #333; color: #ccc; font-weight: 400; }
 button:disabled { opacity: .45; cursor: default; }
 .row { display: flex; gap: .6rem; align-items: center; margin: .5rem 0; }
 .dot { display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .3rem; }
 .dot.ok { background: #3c6; } .dot.wait { background: #fa4; } .dot.dead { background: #e43; } .dot.idle { background: #779; } .dot.off { background: #555; }
 table { width: 100%; border-collapse: collapse; margin-top: .6rem; }
 td, th { text-align: left; padding: .3rem .4rem; border-bottom: 1px solid #333; vertical-align: middle; font-size: .85rem; }
 .instr { color: #9c9; } audio { height: 2rem; width: 17rem; }
 .note { color: #888; font-size: .82rem; }
 .spin { display: none; } .spin.on { display: inline; }
</style>
<h1>voice lab</h1>
<div><span class="dot" id="d-dot"></span>design&nbsp;
<span class="dot" id="b-dot"></span>base-clone &nbsp;<span class="note" id="workdir"></span></div>

<h2>1. design a voice</h2>
<select id="preset" onchange="usePreset()"></select>
<div class="row" style="margin-top:.5rem"><textarea id="instructions" placeholder="describe the voice…"></textarea></div>
<div class="row"><input type="text" id="design-text"></div>
<div class="row"><button id="gen" onclick="design()">&#9654; speak it</button><span class="spin" id="gen-spin">synthesizing…</span></div>
<audio id="preview" controls></audio>

<h2>2. verify the clone</h2>
<div class="row"><input type="text" id="clone-text"></div>
<div class="row"><button id="ver" onclick="clone()" class="minor">&#129535; verify clone</button><span class="spin" id="ver-spin">synthesizing…</span></div>
<audio id="clone-preview" controls></audio>
<p class="note">star a design take to make it the clone reference; the transcript is exact by construction.
The reference lives at <span id="refpath"></span>.</p>

<h2>takes</h2>
<table id="takes"></table>

<script>
let state = null;
const $ = (id) => document.getElementById(id);

async function refresh() {
  state = await (await fetch('/api/state')).json();
  $('workdir').textContent = state.workdir + ' \u00b7 ' + state.backend;
  $('refpath').textContent = state.workdir + '/reference.wav';
  setDot('d-dot', state.design); setDot('b-dot', state.base);
  if (!$('design-text').value) $('design-text').value = state.design_text;
  if (!$('clone-text').value) $('clone-text').value = state.clone_text;
  const sel = $('preset');
  if (sel.options.length === 0) {
    sel.add(new Option('(write your own)', ''));
    state.presets.forEach((p, i) => sel.add(new Option(p, i)));
  }
  renderTakes();
}
function setDot(id, s) {
  const cls = { ready: 'ok', loading: 'wait', idle: 'idle', dead: 'dead' };
  $(id).className = 'dot ' + (s === null ? 'off' : (cls[s] || 'dead'));
}
function usePreset() {
  const i = $('preset').value;
  if (i !== '') $('instructions').value = state.presets[+i];
}
async function design() {
  $('gen-spin').classList.add('on'); $('gen').disabled = true;
  try {
    const r = await post('/api/design', {instructions: $('instructions').value, text: $('design-text').value});
    $('preview').src = '/takes/' + r.id + '.wav?' + Date.now();
    $('preview').play().catch(()=>{});
  } catch (e) { alert(e.message); }
  $('gen-spin').classList.remove('on'); $('gen').disabled = false;
  refresh();
}
async function clone() {
  $('ver-spin').classList.add('on'); $('ver').disabled = true;
  try {
    const r = await post('/api/clone', {text: $('clone-text').value});
    $('clone-preview').src = '/takes/' + r.id + '.wav?' + Date.now();
    $('clone-preview').play().catch(()=>{});
  } catch (e) { alert(e.message); }
  $('ver-spin').classList.remove('on'); $('ver').disabled = false;
  refresh();
}
async function star(id) { await post('/api/best', {id}); refresh(); }
async function del(id) { await post('/api/delete', {id}); refresh(); }
function renderTakes() {
  const t = $('takes');
  t.innerHTML = '<tr><th></th><th>kind</th><th>voice / text</th><th></th></tr>';
  for (const k of state.takes) {
    const tr = document.createElement('tr');
    const label = k.kind === 'design'
      ? '<span class="instr">' + esc(k.instructions) + '</span><br><span class="note">' + esc(k.text) + '</span>'
      : '<span class="note">clone check: ' + esc(k.text) + '</span>';
    tr.innerHTML = '<td>' + (k.id === state.best ? '&#9733;' : '&nbsp;') + '</td><td>' + k.kind + '</td><td>' + label + '</td>'
      + '<td><audio controls preload="none" src="/takes/' + k.id + '.wav"></audio></td>'
      + '<td>' + (k.kind === 'design' ? '<button class="minor" onclick="star(\\'' + k.id + '\\')">use as reference</button> ' : '')
      + '<button class="minor" onclick="del(\\'' + k.id + '\\')">&#10005;</button></td>';
    t.append(tr);
  }
}
function esc(s) { return (s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;'); }
async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || (r.status + ' ' + r.statusText));
  return j;
}
refresh();
setInterval(refresh, 5000);
</script>
"""


class Handler(BaseHTTPRequestHandler):
    lab: Lab  # set on the class before serving

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[lab] {self.address_string()} {fmt % args}\n")

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message):
        self._json({"error": str(message)}, status)

    def _wav(self, path):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        lab = self.lab
        if self.path == "/" or self.path.startswith("/index"):
            body = INDEX.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            self._json(lab.state())
        elif self.path.startswith("/takes/"):
            name = os.path.basename(self.path.split("?")[0])
            path = lab.work / "takes" / name
            if name.endswith(".wav") and path.exists():
                self._wav(path)
            else:
                self._error(404, "no such take")
        else:
            self._error(404, "not found")

    def do_POST(self):
        lab = self.lab
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/design":
                self._json(lab.do_design(payload))
            elif self.path == "/api/clone":
                self._json(lab.do_clone(payload))
            elif self.path == "/api/best":
                lab.set_best(payload["id"])
                self._json({"ok": True})
            elif self.path == "/api/delete":
                lab.delete_take(payload["id"])
                self._json({"ok": True})
            else:
                self._error(404, "not found")
        except (ValueError, KeyError) as e:
            self._error(400, e)
        except Exception as e:
            self._error(502, e)


def main():
    default_work = os.path.join(
        os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")),
        "tts-voice-lab",
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gufo", default=os.environ.get("VOICE_LAB_GUFO", "gufo"),
                    help="gufo binary (default: $VOICE_LAB_GUFO or PATH)")
    ap.add_argument("--design-model",
                    default=os.environ.get("VOICE_LAB_DESIGN_MODEL"),
                    help="Qwen3-TTS VoiceDesign snapshot directory")
    ap.add_argument("--base-model", default=os.environ.get("VOICE_LAB_BASE_MODEL"),
                    help="Qwen3-TTS Base snapshot directory (optional)")
    ap.add_argument("--tts-url", default=os.environ.get("VOICE_LAB_TTS_URL"),
                    help="llama-swap base URL (e.g. http://localhost:8080); "
                    "proxy mode: llama-swap starts models on demand and "
                    "their ttl unloads them, the lab manages nothing")
    ap.add_argument("--design-model-name", default=os.environ.get("VOICE_LAB_DESIGN_MODEL_NAME", "qwen3-tts-voicedesign"),
                    help="served model id for voice design (proxy mode)")
    ap.add_argument("--base-model-name", default=os.environ.get("VOICE_LAB_BASE_MODEL_NAME", "qwen3-tts-base"),
                    help="served model id for clone verification (proxy mode)")
    ap.add_argument("--port", type=int, default=5940,
                    help="UI port; servers use port+1 (design) and port+2 (base)")
    ap.add_argument("--workdir", default=os.environ.get("VOICE_LAB_WORKDIR", default_work))
    ap.add_argument("--no-npu", action="store_true",
                    help="synthesize on the GPU instead of the NPU")
    args = ap.parse_args()

    if not args.tts_url and not args.design_model:
        ap.error("need --tts-url (proxy mode) or --design-model (managed mode)")

    lab = Lab(args)
    if not args.tts_url:
        lab.start_server("design", args.design_model, args.port + 1)
        if args.base_model:
            lab.start_server("base", args.base_model, args.port + 2)

    Handler.lab = lab
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    # SIGTERM must not deadlock with serve_forever (same thread), so tear the
    # gufo process groups down and exit; Ctrl-C takes the finally below.
    signal.signal(
        signal.SIGTERM, lambda *_: (lab.stop_servers(), os._exit(0))
    )
    print(f"[lab] http://127.0.0.1:{args.port}  workdir={lab.work}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        lab.stop_servers()


if __name__ == "__main__":
    main()
