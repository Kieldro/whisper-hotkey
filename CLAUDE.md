# Whisper Hotkey

Push-to-talk voice transcription daemon for macOS and Linux. Hotkey toggles recording, transcribes locally (Apple SFSpeech streaming, Parakeet TDT or faster-whisper), pastes text into active window.

## Architecture

- `transcribe-daemon.py` — Main daemon. Loads model once, stays resident. Signal-based IPC (SIGUSR2 start, SIGUSR1 stop) with client script.
- `scripts/hotkey-wrapper.sh` — Client script bound to hotkey. Signals the daemon (after checking the lock-file PID really is `transcribe-daemon.py`), starts it on first press.
- `scripts/setup-hotkey.sh` — Configures hotkey binding. macOS: installs skhd + writes `~/.config/skhd/skhdrc`. Linux: i3/sway/GNOME/KDE.
- `whisper-status-macos.py` (AppKit, venv Python) / `whisper-status.py` (GTK3, system `python3`) — Status overlay pill. Polls `whisper-hotkey-status.json`. Spawned by the daemon when `ENABLE_OVERLAY=true`.
- `install.sh` — One-command installer (deps, venv, engine, GPU, hotkey, model download).

## Key Design Decisions

- **State file toggle**: `whisper-hotkey-state` in runtime dir (`$XDG_RUNTIME_DIR` on Linux, `$TMPDIR` on macOS) exists = recording. Hotkey wrapper creates/removes it; the daemon removes it when a start fails or max duration auto-stops.
- **Auto-start on first press**: Daemon creates state file before model load, plays wind chime during load, auto-starts recording when ready. Clears queued signals after load to avoid race conditions.
- **Lazy daemon**: Starts on first hotkey press, optionally unloads after IDLE_TIMEOUT. Not a systemd service by default.
- **Auto-update**: the daemon runs `scripts/update.sh` at start and every `AUTO_UPDATE_INTERVAL` (throttled across restarts by a stamp file). It only fast-forwards a clean checkout, import-checks the new daemon and the platform's pill (rolls back on failure), then SIGHUPs the daemon, which exits once idle. It exits rather than re-execs so the next press cold-starts through skhd. A dirty working tree blocks updates, so local development is never overwritten.
- **Warm mic + pre-roll** (apple-streaming): a cold AVAudioEngine start gives its first sample ~65 ms after the press, and the built-in mic then delivers ~170 ms of near-silence (decays to −150 dBFS); with the wrapper's ~28 ms, ~270 ms of onset was lost, which dropped the first word. So the engine keeps running for `MIC_WARM_SECONDS` after a stop, the tap fills a `PREROLL_SECONDS` ring, and `_begin_capture` seeds the new request with it. A config change, a different default input, or 1 s without buffers (sleep) rebuilds the engine; Bluetooth inputs are never kept warm (an open mic forces call-quality audio). The `[sfs] summary` logs `capture_lag` (negative = pre-roll) and `preroll`. The start chime means "speak now": a cold start plays it only once `_mic_live` sees real input (logged `mic live Ns after start`), never while the mic is still silent.
- **Main loop sleeps on signals**: `signal.set_wakeup_fd` + a CFRunLoop source (macOS) / `select` (Linux). On macOS the main CFRunLoop must keep running, or SFSpeech callbacks never fire.
- **Instant paste**: Uses CGEvent Cmd+V (macOS, clipboard written via NSPasteboard), `xdotool type --delay 0` (X11), or `ydotool key Shift+Insert` with text in both CLIPBOARD and PRIMARY (Wayland — works in terminals and GUI apps alike). On Wayland both are set with `xclip` through XWayland (mutter bridges them to Wayland apps; `wl-copy` is the fallback): on GNOME `wl-copy` must take keyboard focus to set CLIPBOARD, which cost ~300 ms of lost focus before every paste.
- **Shift-to-submit**: Detects Shift at paste time via Quartz/CGEvent (macOS), X11 XQueryKeymap (Linux X11), or evdev EVIOCGKEY on `/dev/input/by-{id,path}/*-event-kbd` (Wayland; needs read access, e.g. a udev `TAG+="uaccess"` rule for keyboards); Shift counts if held at any point from the stop hotkey until paste (watcher thread), and GNOME gets a second `<Shift><Super>space` binding since `<Super>space` doesn't fire with Shift held; presses Enter after paste (0.25 s later on Wayland, `SUBMIT_DELAY`; it was 0.6 s until 2026-11-14 and felt slow). On Wayland a Shift still held at that point is lifted first (`_evdev_release_shift` writes the key-up to the keyboard's own evdev node; ydotool can't release another keyboard's key), so the app gets Enter, not Shift+Enter.
- **Wayland focus wait**: Something around the stop hotkey can briefly take focus off the target window (mostly on the first dictation after a pause), losing the paste. A system-python AT-SPI helper is spawned at stop, keeps the ACTIVE window cached, and on "go" answers at once if it is still active, else waits (≤1.5 s); result logged as `Focus before paste:`. AT-SPI calls are capped at 100 ms (`Atspi.set_timeout`) and apps that time out or run headless are skipped: one hung app (nm-applet spinning, 2026-11-02) otherwise stalled every paste 2.5 s.
- **Adaptive stop tail** (Linux): instead of always recording `TRAILING_SPEECH_DELAY` after the stop press, Silero checks the newest 0.3 s already in parecord's WAV. No speech → stop after `STOP_TAIL_MIN` (0.1 s); speech → wait for `STOP_TAIL_QUIET` (0.2 s) of non-speech, at most `TRAILING_SPEECH_DELAY`. A `VadStream` runs Silero during the recording, so almost no VAD is left after the stop. After the press, energy alone counts only while it continues speech (≤1 window gap) and ≤128 ms past the press: the stop hotkey's own key clicks otherwise restarted the quiet wait (tails ~420 ms, 33% capped). Logged as `Stop tail N ms (...; windows flagged/counted ...)`.
- **VAD without torch**: Silero runs as the `silero-vad` package's bundled ONNX model on onnxruntime CPU (`SileroVad`, `speech_timestamps` mirror `get_speech_timestamps` at its defaults; timestamps identical on 2,500 clips). torch is never imported (−440 MB RSS); the package is still installed for the .onnx file.
- **Failures are loud**: a CUDA out-of-memory error (long clips need ~1 GB more VRAM; Chrome can hold ~2 GB of the 6 GB card) retries on a lazily loaded CPU Parakeet (`cpu_model()`, ~14 s for 110 s of audio). Any transcription error that remains calls `alert_failure()`: `SOUND_ERROR`, a critical notification that stays up, and the WAV copied to `FAILED_AUDIO_DIR` instead of deleted.
- **Status overlay**: child process of the daemon, 200ms poll of `whisper-hotkey-status.json`, exits when the daemon dies; respawned unless it crashes on launch 3 times in a row. Success results hide after ~1s; empty, error and unknown states after 3s.
- **Status contract**: `update_status` is the only writer and only the main thread calls it (the audio tap and config observer set attributes; `AudioRecorderDaemon._publish` snapshots them). `state` is loading|recording|processing|transcribing|idle|error and results always end in idle or error, since waybar/polybar and older pills only know those. Extra optional fields: `outcome`, `message`, `warning`, `live_text`, `level`, `input`, `started_at`. Every result goes through `finish()` (pill state, sound, banner).
- **Stop acknowledgement and noise rules**: pressing stop publishes `processing` before the ~1s stop work. Recordings under 0.5s (taps) end silently, with no sound, banner or diag snapshot. A start immediately followed by a queued stop while idle is dropped as a replayed press. A failed paste or copy never presses Enter or plays the success sound.
- **Notifications**: `NOTIFICATIONS=auto` shows only errors while the pill runs (it already shows progress) and everything when it doesn't.
- **Diagnostics**: each apple-streaming recording logs a summary and per-second peak; an empty one appends a system snapshot to `~/Library/Logs/whisper-hotkey/diag.log`; `hotkey-wrapper.sh` logs each press as `[WRAPPER]`.

## Engines

- **apple-streaming** (macOS): SFSpeechRecognizer on-device, live transcript in the overlay. Apple finalizes a task on ~1-2s silence, so the daemon chains tasks and dedupes Apple's re-transcriptions (`_sfs_handle`).
- **Parakeet TDT** (default): `nemo-parakeet-tdt-0.6b-v3` via onnx-asr. ~50-160 ms on a GTX 1660 Super. 25 languages.
  On CUDA the TDT decoder step replays as a CUDA graph (`_use_cuda_graph_decoder`, onnx-asr 0.10.2 only since it replaces the private `_decoding`), sessions use one intra-op thread, the never-used resamplers sit on CPU, and `wake_gpu()` runs one step at record start and every 5 s while recording (the GPU drops to idle clocks after ~16 s; the first call then costs ~16 ms).
  On CUDA it loads 8-bit MatMul weights (`PARAKEET_WEIGHTS=q8`, built once by `scripts/quantize-parakeet.py` into `~/.cache/whisper-hotkey`) with a shrinking `kSameAsRequested` arena: ~1.2 GB VRAM instead of ~3.5 GB, which starved Chrome of GPU buffers (black canvases). fp16 is not used: ~6x slower MatMul on GTX 16xx (no tensor cores). TensorRT is left out of the provider list (its failed init drops the CUDA options).
- **faster-whisper**: CTranslate2-based. Configurable model sizes. ~0.5s on GPU. Multilingual. No Apple GPU backend (`DEVICE=mps` fails and falls back to CPU).

## Config

All config in `.env` (loaded via python-dotenv). See `.env.example` for all options.

## Testing

- Importing the daemon module writes its log and status files to `$TMPDIR`; point `TMPDIR` at a temp dir first or a test pops the live overlay.
- `venv/bin/python test_sfs_handle.py` — streaming handler logic with fake results.
- `venv/bin/python test_preroll.py` — warm-mic pre-roll routing with fake buffers.
- `venv/bin/python test_paste_output.py` — what gets pasted (dictation separator, replacements.json).
- `sudo venv/bin/python -B test_shift_release.py` — Enter follows the Shift lift; kernel check on a private, grabbed uinput keyboard (nothing reaches the session).
- `venv/bin/python test_status_contract.py` — status file, outcomes, stop acknowledgement, input warnings, failed paste, live reload; `venv/bin/python test_overlay_states.py` — pill logic and launch smoke test; `python3 test_gtk_pill_logic.py` — GTK pill logic with a stub `gi`.
- `bash test_update.sh` — updater against throwaway git repos; `venv/bin/python test_auto_update.py` — daemon restart-when-idle on SIGHUP.
- `venv/bin/python test_sfs_live.py` — real SFSpeechRecognizer fed from `say` audio (no mic/paste); needs Speech Recognition granted to the terminal.
- Kill daemon: `pkill -f transcribe-daemon` (the next hotkey press cold-starts it)
- Check logs: `tail -f "${XDG_RUNTIME_DIR:-$TMPDIR}/whisper-hotkey.log"`
- macOS permissions (Mic, Speech Recognition, Accessibility for paste) are granted to skhd, the process that launches the daemon.

## Known Limitations

- Shift-to-submit on Wayland needs read access to the keyboard evdev nodes (udev uaccess rule or `input` group); without it Shift reads as not held. Lifting a still-held Shift needs write access too
- Wayland paste uses ydotool Shift+Insert (clipboard + primary based) to avoid ydotool type Unicode bugs
- onnxruntime pinned to avoid version 1.21 (HF symlink bug)
- ctranslate2 pinned to 4.4.0 for Ubuntu 24.04 cuDNN 8 compatibility

## Dependencies

Linux system: pulseaudio-utils, xclip/wl-clipboard, xdotool/ydotool, libnotify-bin, python3-gi (GTK3 for overlay)
macOS system: skhd (brew); recording, paste and speech go through pyobjc (see requirements.txt)
Python: see requirements.txt + onnx-asr[hub] for parakeet engine
