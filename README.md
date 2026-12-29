# Speech-Specific Audio Compressor

A Streamlit website for speech-aware preprocessing and Opus compression.

## Features
- Upload common mono or stereo audio formats
- Analyse duration, sample rate and channels
- Detect active audio regions conservatively with Librosa
- Inspect source codec, container, effective bitrate, metadata, and embedded media overhead
- Adaptive background noise reduction (zero-latency soft-floor STFT Wiener denoiser + zero-phase
  50/60 Hz electrical hum notch) that skips clean speech and protects speaker volume and timbre
- Intelligent speech-aware silence removal using multi-feature Voice Activity Detection (VAD)
  that combines adaptive speech-band (300–3400 Hz) SNR, spectral flatness, and hysteresis
  hangover to physically remove long silent samples (> 700 ms → 200 ms natural pause) with
  15 ms raised-cosine crossfades — even in noisy recordings
- Reads actual output duration directly from the generated audio file (never estimated) and
  displays Original Duration, New Duration, Silence Removed, Original Size, New Size, and
  Compression Percentage
- Test speech-optimized Opus candidates (`6/8/10/12/16/20/24/32 kbps` mono, `16/20/24/32/48/64 kbps`
  stereo, `60 ms` frames, DTX, `60 s` Ogg pages)
- Losslessly strip metadata, cover art, and container overhead when smaller than the source
- Protect speech quality with two internal modes (**High Quality Mode** and **Balanced Compression Mode**)
  using decoded playback/duration checks, STOI, ESTOI, aligned active-speech SNR, and LSD
- Report honestly across three distinct outcomes: successful compression, lossless remux,
  original preserved (already efficiently compressed), or compression not achieved
- Compare original and output file sizes
- Listen to the original and processed audio
- Responsive dashboard layout with automatic speech-processing defaults

## Important technical note
Before encoding, the app inspects the uploaded file with FFprobe to measure its codec,
container format, stream/effective bitrate, metadata tags, and attached media streams. It
also attempts lossless stream copying (`-c:a copy`) to strip unnecessary metadata, cover
art, and Ogg page overhead when that yields meaningful savings and decodes cleanly.

For already-compressed low-bitrate mono sources (such as ~11 kbps Opus or 12.2 kbps AMR),
the app does **not** blindly skip compression. Instead, it tests ultra-low speech Opus
configurations (`6/8/10/12 kbps`, comparing `audio` vs `voip` modes and 16 kHz wideband vs
native sample rate, with `60 ms` frames, DTX enabled, and `60 s` Ogg pages). For
uncompressed, lossless, and higher-bitrate mono sources, it tests `6/8/10/12/16/20/24/32 kbps`
(wideband 16 kHz for 6–12 kbps, native Opus-supported rate for 16–32 kbps). Stereo sources
with matched or silent channels are downmixed to mono; distinct stereo is tested at
`16/20/24/32/48/64 kbps`.

Empirical benchmarks showed that `-application audio` avoids libopus's internal ~50 Hz
high-pass/phase shift enabled by `-application voip` (eliminating the ~3-sample lag at
16 kHz and improving active-speech SNR by +12 to +22 dB at equivalent size and equal/higher
STOI/ESTOI). Enabling DTX saves ~3–4% extra on speech with short pauses at identical STOI,
ESTOI, and SNR. Using `60 ms` frames and `60 s` Ogg `page_duration` cuts packet and
container overhead by ~2–12% compared with `20 ms` / `1 s` defaults.

Every candidate is decoded back and checked with FFmpeg resampling for both reference and
decoded audio (including `.ogg`/`.oga`/`.opus` sources). A candidate is evaluated across
two internal quality modes without adding extra frontend knobs:

1. **High Quality Mode** (tried first; preserves wideband speech fidelity):
   - Strictly smaller than the original and valid decoded duration (`max(0.25 s, 2%)`)
   - `STOI >= 0.950`, `ESTOI >= 0.920` (unshifted)
   - Lag-aligned (±4 ms) active-speech `SNR >= 15.0 dB`
   - Speech-band Log-Spectral Distance (`LSD`, 100–7500 Hz) within `+8.0 dB` of the best
     tested candidate (rejects narrowband 4 kHz cutoffs such as `6–8 kbps` Opus without
     falsely failing lossy MP3 or sparse upper-band voices)
   - On uncompressed/high-bitrate sources, within `0.015` STOI of the best tested candidate
2. **Balanced Compression Mode** (fallback when High Quality finds no smaller output, e.g.
   real-world room-noise recordings or already-compressed low-bitrate speech):
   - Strictly smaller than the original and valid decoded duration
   - `STOI >= 0.850`, `ESTOI >= 0.780`, lag-aligned active-speech `SNR >= 11.0 dB`
   - Explicitly labeled as Balanced Mode with measured quality trade-offs (never claimed
     identical to the original)

If a lossless remux saves at least as much as the best valid Opus candidate (or if neither
mode finds a valid smaller Opus output), the lossless remux is returned. Otherwise, if no
smaller output passes Balanced Mode, the original file is preserved unchanged alongside
the full tested candidate table (`STOI`, `ESTOI`, `SNR`, `LSD`, actual bitrate, and exact
rejection reason). STOI, ESTOI, SNR, and LSD are objective indicators, not substitutes for
a listening test.

## Compatibility and audio formats

The interface uses responsive browser-native controls and has been checked at desktop,
tablet, and mobile viewport sizes. Supported uploads: WAV, MP3, M4A, AAC, FLAC, OGG/OGA,
Opus, WebM, AIFF/AIF, WMA, CAF, 3GP, and AMR. Uploads are limited to 200 MB each.
Original and processed playback use browser-friendly WAV previews; the download remains
the actual Opus output.

Audio processing happens on the machine running Streamlit, not on the visitor's phone or
computer. The server needs FFmpeg and FFprobe with the libopus encoder available; client
devices only need a supported browser and do not need FFmpeg installed.

Each FFmpeg/FFprobe subprocess has a five-minute timeout. Audio is decoded, compared,
and kept in process memory; the app does not create temporary audio files. The 200 MB
upload cap is not a guarantee that every hosting plan has enough memory for every
200 MB audio file. Set a lower limit if required by the selected host. This app does not
provide authentication or rate limiting, so put it behind suitable access control and
request throttling before exposing it publicly.

## Install and run

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install Python packages:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Install FFmpeg on the **server** and make both `ffmpeg` and `ffprobe` available on
   `PATH`. If they are installed outside `PATH`, configure `FFMPEG_BINARY` and
   `FFPROBE_BINARY` with their executable paths:

   - Windows: `winget install --id Gyan.FFmpeg --exact`
   - macOS: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt install ffmpeg`
   - Fedora: `sudo dnf install ffmpeg`

5. Start the website:

   ```bash
   streamlit run app.py
   ```

The website opens in your browser, usually at http://localhost:8501. For access from
another device on a trusted local network, start Streamlit with
`streamlit run app.py --server.address 0.0.0.0` and visit the server's LAN address.
Do not expose an unauthenticated instance to a public network.

## Deploy
You can deploy this app to Streamlit Community Cloud by pushing `app.py`,
`requirements.txt`, `packages.txt`, and `.streamlit/config.toml` to a GitHub repository,
then selecting the repository in Streamlit Community Cloud. `packages.txt` installs
FFmpeg on the server, and the Streamlit config sets the 200 MB per-file upload limit.
