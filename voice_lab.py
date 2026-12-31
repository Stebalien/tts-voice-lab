#!/usr/bin/env python3
"""tts-voice-lab: design or import a Qwen3-TTS voice in your browser.

One concept: the current voice. Produce takes by describing a voice
(VoiceDesign) or uploading a clip (transcribed locally with qwen3-asr),
click "use" on any take to make it the voice, and the speak panel clones
whatever you type with it.

Synthesis goes through gufo's OpenAI-compatible /v1/audio/speech, so the
models can sit on the NPU while you play. The chosen voice lands in the work
directory as reference.wav + reference.txt, ready for a `reference_audio`
request.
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

MAX_UPLOAD = 25 * 1024 * 1024

# Starter sentences for the two panels; descriptions, by contrast, are
# deliberately blank - a borrowed voice description is how every take ends up
# sounding like the same person.
DESIGN_TEXT = "The morning fog drifted over the reservoir, and the city below was still asleep."
SPEAK_TEXT = "Quick brown foxes jump over lazy dogs; six magpies watched the whole strange parade."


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
        if take.get("kind") not in ("design", "sample"):
            raise ValueError("only design takes and uploaded samples can become the voice")
        (self.work / "best.json").write_text(json.dumps({"id": tid}))
        reference_wav = self.work / "reference.wav"
        reference_wav.write_bytes(self.take_path(tid).read_bytes())
        # For design takes the transcript is exact by construction (it is the
        # text the take was asked to speak); for samples it is the ASR pass,
        # which the UI lets you correct.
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
            return {
                "design": self.args.design_model_name,
                "base": self.args.base_model_name,
                "asr": self.args.asr_model_name,
            }
        return {"design": "design", "base": "base", "asr": None}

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

    def transcribe(self, wav):
        """Local ASR through llama-swap's OpenAI-compatible transcriptions
        endpoint (multipart form, like whisper.cpp's)."""
        if not self.args.tts_url:
            raise ValueError("transcribing a sample needs proxy mode (--tts-url)")
        boundary = "----voicelab" + uuid.uuid4().hex
        parts = [
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="model"\r\n\r\n'
                f"{self.model_names()['asr']}\r\n"
            ).encode()
        ]
        parts.append(
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; '
                'filename="sample.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode()
            + wav
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            self.args.tts_url.rstrip("/") + "/v1/audio/transcriptions",
            data=b"".join(parts),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp).get("text", "").strip()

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
            "asr": self.server_ready("asr") if self.args.tts_url else None,
            "takes": self.takes(),
            "best": self.best(),
            "workdir": str(self.work),
            "backend": self.args.tts_url or "managed",
        }

    def do_design(self, payload):
        instructions = (payload.get("instructions") or "").strip()
        text = (payload.get("text") or "").strip()
        if not instructions:
            raise ValueError("describe the voice first")
        if not text:
            raise ValueError("give the new voice a sample line")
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

    def do_import(self, payload):
        audio = payload.get("audio") or ""
        if not audio.startswith("data:audio/"):
            raise ValueError("audio must be a data: URI")
        wav = base64.b64decode(audio.split(",", 1)[1])
        if not 0 < len(wav) <= MAX_UPLOAD:
            raise ValueError(f"clip must be a nonempty wav under {MAX_UPLOAD} bytes")
        text = (payload.get("text") or "").strip()
        warning = None
        if not text:
            try:
                text = self.transcribe(wav)
            except Exception as e:
                # Keep the clip; a wrong or empty transcript is fixable in
                # the UI, losing the upload is not.
                warning = f"transcription failed: {e}"
        meta = self.save_take(
            {
                "id": time.strftime("%H%M%S-") + uuid.uuid4().hex[:6],
                "kind": "sample",
                "text": text,
                "source": payload.get("name") or "upload",
                "ts": time.time(),
            },
            wav,
        )
        self.set_best(meta["id"])
        return {"take": meta, "warning": warning}

    def do_patch(self, payload):
        tid = payload["id"]
        take = self.load_take(tid)
        if take is None:
            raise ValueError("no such take")
        take["text"] = (payload.get("text") or "").strip()
        self.take_meta_path(tid).write_text(json.dumps(take, indent=1))
        if self.best() == tid:
            (self.work / "reference.txt").write_text(take["text"])
        return take

    def do_clone(self, payload):
        text = (payload.get("text") or "").strip()
        if not text:
            raise ValueError("nothing to say")
        reference_wav = self.work / "reference.wav"
        reference_txt = self.work / "reference.txt"
        if not reference_wav.exists():
            raise ValueError("no voice yet: design one or upload a sample, then use it")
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
            # Deleting the current voice clears it rather than leaving a
            # dangling reference the UI would keep cloning from.
            (self.work / "best.json").unlink(missing_ok=True)
            (self.work / "reference.wav").unlink(missing_ok=True)
            (self.work / "reference.txt").unlink(missing_ok=True)
        self.take_path(tid).unlink(missing_ok=True)
        self.take_meta_path(tid).unlink(missing_ok=True)


# --------------------------------------------------------------------- HTTP

INDEX = """<!doctype html>
<meta charset="utf-8">
<title>voice lab</title>
<style>
 body { font: 15px/1.45 system-ui; max-width: 52rem; margin: 2rem auto; padding: 0 1rem; color: #ddd; background: #191919; }
 h1 { font-size: 1.3rem; } h2 { font-size: 1.05rem; margin-top: 1.6rem; }
 textarea, input[type=text] { width: 100%; box-sizing: border-box; background: #222; color: #eee; border: 1px solid #444; border-radius: 4px; padding: .45rem; font: inherit; }
 textarea { height: 3.6rem; }
 button { background: #3c6; color: #08130c; border: 0; border-radius: 4px; padding: .45rem .9rem; font: inherit; font-weight: 600; cursor: pointer; }
 button.minor { background: #333; color: #ccc; font-weight: 400; }
 button:disabled { opacity: .45; cursor: default; }
 .row { display: flex; gap: .6rem; align-items: center; margin: .5rem 0; }
 .dot { display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .3rem; }
 .dot.ok { background: #3c6; } .dot.wait { background: #fa4; } .dot.dead { background: #e43; } .dot.idle { background: #779; } .dot.off { background: #555; }
 table { width: 100%; border-collapse: collapse; margin-top: .6rem; }
 td, th { text-align: left; padding: .35rem .4rem; border-bottom: 1px solid #333; vertical-align: middle; font-size: .85rem; }
 tr.voice td { background: #20281f; }
 .instr { color: #9c9; }
 .note { color: #888; font-size: .82rem; }
 .tag { font-size: .68rem; border: 1px solid #3c6; color: #3c6; border-radius: 3px; padding: 0 .35rem; white-space: nowrap; }
 .spin { color: #888; font-size: .85rem; display: none; } .spin.on { display: inline; }
</style>
<h1>voice lab</h1>
<div><span class="dot" id="d-dot"></span>design&nbsp;
<span class="dot" id="b-dot"></span>clone&nbsp;
<span class="dot" id="a-dot"></span>asr &nbsp;<span class="note" id="workdir"></span>
<button class="minor" id="stop" onclick="stopAll()" style="visibility:hidden; float:right">&#9632; stop</button></div>

<h2>describe a voice</h2>
<textarea id="instructions" placeholder="pitch, age, texture, pace, mood\u2026"></textarea>
<div class="row"><input type="text" id="design-text" value="@@design_text@@" placeholder="a sample line for the new voice\u2026"></div>
<div class="row"><button id="gen" onclick="design()">design</button><span class="spin" id="gen-spin">synthesizing\u2026</span></div>

<h2>or upload a clip</h2>
<div class="row"><input type="file" id="sample" accept="audio/*" onchange="importSample()"><span class="spin" id="imp-spin">transcribing\u2026</span></div>
<p class="note">transcribed locally (asr) so it can seed a clone; the transcript is editable in the table.</p>

<h2>speak with the current voice</h2>
<div class="row"><input type="text" id="speak-text" value="@@speak_text@@" placeholder="anything \u2014 cloned from the take marked \u2018voice\u2019\u2026"></div>
<div class="row"><button id="speak" onclick="speak()">speak</button><span class="spin" id="speak-spin">synthesizing\u2026</span></div>

<h2>takes</h2>
<table id="takes"></table>

<script>
let state = null;
let player = null, playingId = null;
const $ = (id) => document.getElementById(id);

// playback is tracked by take id, not button element: the 5s refresh rebuilds
// the takes table and must not orphan a playing clip without a stop control
function play(btn, id) {
  if (player && playingId === id) {
    if (player.paused) player.play(); else player.pause();
    return;
  }
  if (player) player.pause();
  player = new Audio('/takes/' + id + '.wav');
  playingId = id;
  player.onended = () => { playingId = null; paint(); };
  player.play().catch(() => { playingId = null; });
  paint();
}
function stopAll() { if (player && !player.paused) player.pause(); }
function paint() {
  const live = player && playingId && !player.paused;
  document.querySelectorAll('#takes button[data-id]').forEach(b =>
    b.textContent = (live && b.dataset.id === playingId) ? '\\u25a0' : '\\u25b6');
  $('stop').style.visibility = live ? 'visible' : 'hidden';
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') stopAll(); });
window.addEventListener('play', paint, true);
window.addEventListener('pause', paint, true);

async function refresh() {
  state = await (await fetch('/api/state')).json();
  $('workdir').textContent = state.workdir + ' \\u00b7 ' + state.backend;
  setDot('d-dot', state.design); setDot('b-dot', state.base); setDot('a-dot', state.asr);
  $('speak').disabled = !state.best;
  renderTakes();
}
function setDot(id, s) {
  const cls = { ready: 'ok', loading: 'wait', idle: 'idle', dead: 'dead' };
  $(id).className = 'dot ' + (s === null || s === undefined ? 'off' : (cls[s] || 'dead'));
}
async function run(btnId, spinId, fn) {
  $(spinId).classList.add('on'); $(btnId).disabled = true;
  try { await fn(); } catch (e) { alert(e.message); }
  $(spinId).classList.remove('on'); $(btnId).disabled = false;
  refresh();
}
function design() {
  return run('gen', 'gen-spin', async () => {
    const r = await post('/api/design', {instructions: $('instructions').value, text: $('design-text').value});
    autoPlay(r.id);
  });
}
function importSample() {
  const f = $('sample').files[0];
  if (!f) return;
  return run('sample', 'imp-spin', async () => {
    const audio = await new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(r.result);
      r.onerror = rej;
      r.readAsDataURL(f);
    });
    const r = await post('/api/import', {name: f.name, audio});
    if (r.warning) alert(r.warning);
    autoPlay(r.take.id);
  }).finally(() => { $('sample').value = ''; });
}
function speak() {
  return run('speak', 'speak-spin', async () => {
    const r = await post('/api/clone', {text: $('speak-text').value});
    autoPlay(r.id);
  });
}
let pending = null;
function autoPlay(id) { pending = id; }
async function use(id) { await post('/api/best', {id}); refresh(); }
async function del(id) { await post('/api/delete', {id}); refresh(); }
async function fix(id) {
  const k = state.takes.find(x => x.id === id) || {};
  const text = prompt('transcript (what the clip actually says):', k.text || '');
  if (text === null) return;
  await post('/api/patch', {id, text}); refresh();
}
function renderTakes() {
  const t = $('takes');
  t.innerHTML = '<tr><th></th><th></th><th></th><th></th></tr>';
  for (const k of state.takes) {
    const tr = document.createElement('tr');
    if (k.id === state.best) tr.className = 'voice';
    const label = k.kind === 'design'
      ? '<span class="instr">' + esc(k.instructions) + '</span><br><span class="note">' + esc(k.text) + '</span>'
      : k.kind === 'sample'
        ? '<span class="tag">clip</span> ' + esc(k.source || '') + '<br><span class="note">' + esc(k.text) + '</span>'
        : '<span class="note">\\u2192 ' + esc(k.text) + '</span>';
    const canUse = k.kind === 'design' || k.kind === 'sample';
    tr.innerHTML =
      '<td><button class="minor" data-id="' + k.id + '" onclick="play(this, \\'' + k.id + '\\')">\\u25b6</button></td>'
      + '<td>' + (k.id === state.best ? '<span class="tag">voice</span>' : '') + '</td>'
      + '<td>' + label + '</td>'
      + '<td style="white-space:nowrap">'
      + (canUse && k.id !== state.best ? '<button class="minor" onclick="use(\\'' + k.id + '\\')">use</button> ' : '')
      + (k.kind === 'sample' ? '<button class="minor" title="fix transcript" onclick="fix(\\'' + k.id + '\\')">\\u270e</button> ' : '')
      + '<button class="minor" onclick="del(\\'' + k.id + '\\')">\\u2715</button></td>';
    t.append(tr);
  }
  if (pending) {
    const id = pending;
    pending = null;
    const btn = t.querySelector('button[data-id="' + id + '"]');
    if (btn) play(btn, id);
  } else {
    paint();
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
""".replace("@@design_text@@", DESIGN_TEXT).replace("@@speak_text@@", SPEAK_TEXT)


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
            elif self.path == "/api/import":
                self._json(lab.do_import(payload))
            elif self.path == "/api/patch":
                self._json(lab.do_patch(payload))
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
                    help="served model id for cloning (proxy mode)")
    ap.add_argument("--asr-model-name", default=os.environ.get("VOICE_LAB_ASR_MODEL_NAME", "qwen3-asr"),
                    help="served model id for transcribing uploaded clips (proxy mode)")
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
