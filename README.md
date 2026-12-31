# tts-voice-lab

Design a [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) voice in your
browser — or clone one from a clip — all served locally by
[gufo](https://github.com/gufo-org/gufo), so synthesis can run on the NPU
while you iterate.

One concept: **the current voice**. Two ways to produce takes:

- **Describe.** Write a voice description, speak a sample line. Each render
  is kept as a *take* with its exact instructions and text.
- **Upload a clip.** Any wav becomes a take; its words are transcribed
  locally (qwen3-asr through llama-swap) into the clone transcript, and you
  can correct the transcription in the table (✎).

Click **use** on any take to make it the current voice: its audio +
transcript become `reference.wav` / `reference.txt` in the work dir. The
**speak** panel then re-voices anything you type through the Base variant —
you hear the *voice*, not the *recording*.

## Modes

**Proxy mode** (recommended when a llama-swap is around): the lab owns no
models. Requests go to llama-swap, which starts the two TTS variants on
demand and `ttl`-unloads them when quiet. Clone references travel in each
request (`reference_audio`), so no server ever needs restarting per voice.

```sh
VOICE_LAB_TTS_URL=http://localhost:8080 nix run .   # model ids:
# design: $VOICE_LAB_DESIGN_MODEL_NAME (default qwen3-tts-voicedesign)
# base:   $VOICE_LAB_BASE_MODEL_NAME   (default qwen3-tts-base)
# asr:    $VOICE_LAB_ASR_MODEL_NAME    (default qwen3-asr; clip uploads)
```

Transcribing uploads needs the ASR model in proxy mode; in managed mode an
upload still works if you supply the transcript (✎) yourself.

**Managed mode** (dev boxes without llama-swap): the lab starts its own
`gufo serve tts` processes (see Run below) and kills them on exit; it does
*not* idle-manage them.

## Requirements

- A `gufo` binary with the Qwen3-TTS extension (`serve tts`).
- Two model snapshots: **Qwen3-TTS-12Hz-1.7B-VoiceDesign** and
  **Qwen3-TTS-12Hz-1.7B-Base** (Base is optional — the design loop works
  without it). E.g. from your nix-config:

  ```sh
  nix build --no-link --print-out-paths \
    '<nix-config>#legacyPackages.x86_64-linux.aiModels.qwen3-tts-voicedesign' \
    '<nix-config>#legacyPackages.x86_64-linux.aiModels.qwen3-tts-base'
  ```

## Run

```sh
VOICE_LAB_GUFO=$(which gufo) \
VOICE_LAB_DESIGN_MODEL=/nix/store/…-Qwen3-TTS-12Hz-1.7B-VoiceDesign \
VOICE_LAB_BASE_MODEL=/nix/store/…-Qwen3-TTS-12Hz-1.7B-Base \
nix run github:Stebalien/tts-voice-lab
# → http://127.0.0.1:5940  (SSH: ssh -L 5940:localhost:5940 server)
```

Flags: `--gufo`, `--design-model`, `--base-model`, `--port`, `--workdir`,
`--no-npu` (every flag also reads `$VOICE_LAB_*`).

## Files

```
~/.local/state/tts-voice-lab/
  takes/<id>.wav + <id>.json   every design / sample / speak take with metadata
  reference.wav + .txt         the take marked "voice", ready for reference_audio
  design.log / base.log        gufo server logs (managed mode)
```

Design notes: references should stay short (~5–20 s); gufo's speaker encoder
window is 250 frames and longer references are unqualified. Cloning from
synthetic audio is fine for timbre; check the voice on *different* text than
the reference — the speak panel exists for exactly that.
