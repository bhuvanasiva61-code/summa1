import io
import hashlib
import html
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pystoi import stoi
from scipy import signal as scipy_signal
import streamlit as st


SUPPORTED_AUDIO_TYPES = [
    "wav", "mp3", "m4a", "aac", "flac", "ogg", "oga", "opus",
    "webm", "aiff", "aif", "wma", "caf", "3gp", "amr",
]
MAX_UPLOAD_SIZE_MB = 200


st.set_page_config(
    page_title="Speech-Specific Audio Compressor",
    page_icon="🎙️",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17243b;
        --muted: #65728a;
        --navy: #172b4d;
        --blue: #4263eb;
        --purple: #7657e8;
        --line: #e4eaf3;
        --canvas: #f4f7fc;
        --green: #14804a;
        --red: #b54738;
    }
    html, body, [class*="css"] {
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] { background: var(--canvas); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
    .block-container {
        max-width: 1160px;
        padding: 4.75rem 2rem 3.5rem;
    }
    #upload-audio, #workflow { scroll-margin-top: 5rem; }
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.25rem;
        min-height: 58px;
        padding: .55rem 0 1.1rem;
        border-bottom: 1px solid var(--line);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: .7rem;
        color: var(--navy);
        font-size: 1rem;
        font-weight: 750;
        text-decoration: none;
        letter-spacing: -.02em;
    }
    .brand-mark {
        display: grid;
        width: 38px;
        height: 38px;
        place-items: center;
        border-radius: 12px;
        color: white;
        background: linear-gradient(135deg, var(--blue), var(--purple));
        box-shadow: 0 5px 14px #4263eb33;
        font-size: 1.1rem;
    }
    .nav-items { display: flex; align-items: center; gap: 1.5rem; }
    .nav-items a {
        color: var(--muted);
        font-size: .88rem;
        font-weight: 600;
        text-decoration: none;
        transition: color .18s ease;
    }
    .nav-items a:hover { color: var(--blue); }
    .nav-chip {
        padding: .45rem .75rem;
        border: 1px solid #dfe5ff;
        border-radius: 999px;
        color: #4b5fc0;
        background: #f0f2ff;
        font-size: .78rem;
        font-weight: 650;
        white-space: nowrap;
    }
    .hero {
        padding: 3.3rem 0 2.25rem;
        text-align: center;
    }
    .file-name {
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        margin-bottom: .95rem;
        color: #5267cb;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: var(--navy);
        font-size: clamp(2.2rem, 5vw, 3.6rem);
        font-weight: 780;
        line-height: 1.08;
        letter-spacing: -.055em;
    }
    .hero h1 span {
        color: var(--blue);
        background: linear-gradient(90deg, var(--blue), var(--purple));
        background-clip: text;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p {
        max-width: 650px;
        margin: 1rem auto 0;
        color: var(--muted);
        font-size: 1.04rem;
        line-height: 1.7;
    }
    .section-heading {
        margin: 1.8rem 0 .8rem;
        color: var(--navy);
        font-size: 1.3rem;
        font-weight: 730;
        letter-spacing: -.025em;
    }
    .section-copy { margin: -.3rem 0 1rem; color: var(--muted); font-size: .93rem; }
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #b8c5e1;
        border-radius: 18px;
        background: #fff;
        transition: border-color .2s ease, box-shadow .2s ease, transform .2s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: var(--blue);
        box-shadow: 0 10px 28px #294b9412;
        transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] button {
        min-height: 48px;
        border-radius: 10px;
        color: white;
        background: var(--navy);
        border: 0;
        touch-action: manipulation;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 18px;
        background: #fff;
        box-shadow: 0 8px 26px #1f37620a;
    }
    [data-testid="stMetric"] {
        min-height: 104px;
        padding: 1rem 1.05rem;
        border: 1px solid var(--line);
        border-radius: 15px;
        background: #fff;
        transition: box-shadow .2s ease, transform .2s ease;
    }
    [data-testid="stMetric"]:hover {
        box-shadow: 0 9px 24px #1f376214;
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .82rem; font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--navy); font-size: 1.42rem; font-weight: 740; }
    [data-testid="stAudio"] { width: 100%; }
    [data-testid="stButton"] > button, [data-testid="stDownloadButton"] > button {
        min-height: 48px;
        border: 0;
        border-radius: 12px;
        color: #fff;
        background: linear-gradient(100deg, var(--blue), var(--purple));
        box-shadow: 0 6px 16px #4263eb30;
        font-weight: 700;
        transition: filter .2s ease, transform .2s ease, box-shadow .2s ease;
        touch-action: manipulation;
        -webkit-tap-highlight-color: transparent;
    }
    [data-testid="stButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {
        color: #fff;
        border: 0;
        filter: brightness(1.05);
        box-shadow: 0 9px 22px #4263eb40;
        transform: translateY(-1px);
    }
    a:focus-visible, button:focus-visible {
        outline: 3px solid #8da3ff;
        outline-offset: 3px;
    }
    [data-testid="stAlert"] { border-radius: 13px; }
    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 13px;
        background: #fff;
    }
    .status-note {
        margin: .2rem 0 .9rem;
        padding: .95rem 1.1rem;
        border: 1px solid #d8e4ff;
        border-radius: 13px;
        color: #304875;
        background: #f4f7ff;
        line-height: 1.55;
    }
    .workflow-card {
        height: 100%;
        padding: 1.15rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #fff;
        box-shadow: 0 7px 22px #1f37620a;
    }
    .workflow-icon {
        display: grid;
        width: 34px;
        height: 34px;
        margin-bottom: .75rem;
        place-items: center;
        border-radius: 11px;
        color: #4a5fd0;
        background: #eef1ff;
        font-weight: 800;
    }
    .workflow-card strong { display: block; margin-bottom: .35rem; color: var(--navy); }
    .workflow-card span { color: var(--muted); font-size: .88rem; line-height: 1.55; }
    .site-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: .82rem;
        text-align: center;
    }
    @media (min-width: 701px) and (max-width: 980px) {
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .8rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 45% !important;
            width: 45% !important;
            min-width: 220px !important;
        }
    }
    @media (max-width: 700px) {
        .block-container { padding: 4.75rem 1rem 2.5rem; }
        .topbar { align-items: flex-start; flex-wrap: wrap; }
        .nav-items { gap: .55rem; flex-wrap: wrap; }
        .nav-items a { display: block; font-size: .75rem; }
        .nav-chip { display: none; }
        .hero { padding: 2.5rem 0 1.5rem; }
        .hero p { font-size: .96rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .7rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 0 !important;
        }
    }
    @media (max-width: 700px) and (orientation: landscape) {
        .hero { padding: 1.5rem 0 1rem; }
        .hero h1 { font-size: clamp(1.9rem, 6vw, 2.8rem); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TRIM_SILENCE = True
SILENCE_MERGE_GAP_MS = 250       # Bridge tiny intra-word gaps <= 250 ms
MIN_SPEECH_BURST_MS = 80         # Ignore isolated clicks/noise pops < 80 ms
MAX_NATURAL_PAUSE_MS = 700       # Keep natural pauses <= 700 ms untouched
TARGET_TRIMMED_PAUSE_MS = 200    # Shorten long pauses (> 700 ms) to 200 ms total
OUTER_SILENCE_PAD_MS = 150       # Keep 150 ms margin at start and end of recording
BOUNDARY_CROSSFADE_MS = 15       # Smooth raised-cosine crossfade at cut boundaries
VAD_FRAME_MS = 20
ENABLE_NOISE_REDUCTION = True
NOISE_REDUCTION_FLOOR_TRIGGER_DB = -62.0
NOISE_REDUCTION_MAX_SNR_TRIGGER_DB = 45.0
NOISE_REDUCTION_MAX_ATTEN_DB = 12.0
NOISE_REDUCTION_GENTLE_ATTEN_DB = 9.0
MAX_OPUS_BITRATE_KBPS = 32
MAX_STEREO_OPUS_BITRATE_KBPS = 64
MONO_OPUS_BITRATES_KBPS = (6, 8, 10, 12, 16, 20, 24, 32)
LOW_BITRATE_CANDIDATE_KBPS = (6, 8, 10, 12, 16, 20, 24)
STEREO_OPUS_BITRATES_KBPS = (16, 20, 24, 32, 48, 64)
OPUS_FRAME_DURATION_MS = 60
OPUS_OGG_PAGE_DURATION_US = 60_000_000
WIDEBAND_SPEECH_RATE = 16000
DURATION_TOLERANCE_SECONDS = 0.25
MAX_ALIGNMENT_LAG_SAMPLES = 64  # ±4 ms at 16 kHz for lag-compensated SNR only

# Two internal speech-quality modes (validated against clean, office 18 dB, room 12 dB,
# and noisy 8 dB speech re-encodes; STOI/ESTOI are never shifted or manipulated):
# 1. High Quality Mode (tried first):
#    - STOI >= 0.950, ESTOI >= 0.920, lag-aligned active-speech SNR >= 15.0 dB
#    - Relative speech-band LSD (100-7500 Hz) <= best_LSD + 8.0 dB (rejects narrowband
#      4 kHz cutoffs such as 6-8 kbps Opus where LSD jumps to ~47 dB)
#    - On uncompressed/high-bitrate sources, within 0.015 STOI of the best tested candidate.
# 2. Balanced Compression Mode (fallback when High Quality finds no smaller output, e.g.
#    real-world room-noise recordings or already-compressed low-bitrate speech):
#    - STOI >= 0.850, ESTOI >= 0.780, lag-aligned active-speech SNR >= 11.0 dB
#    - Explicitly labeled as Balanced mode with measured quality trade-offs.
MIN_ACCEPTABLE_STOI = 0.95
MIN_ACCEPTABLE_ESTOI = 0.92
STOI_QUALITY_TOLERANCE = 0.015
MIN_ACCEPTABLE_SNR_DB = 15.0
MAX_LSD_DEGRADATION_DB = 8.0

BALANCED_MIN_STOI = 0.85
BALANCED_MIN_ESTOI = 0.78
BALANCED_MIN_SNR_DB = 11.0

QUALITY_SAMPLE_RATE = 16000
AUDIO_PROCESS_TIMEOUT_SECONDS = 300
LOSSLESS_CODECS = {
    "flac", "alac", "wavpack", "ape", "tta", "tak", "mlp", "truehd",
}
MODERN_EFFICIENT_CODECS = {
    "opus", "aac", "amr_nb", "amr_wb", "speex", "vorbis", "ilbc", "libopus",
}
HIGHLY_COMPRESSED_BITRATE_PER_CH_BPS = 16_000
EFFICIENT_CODEC_BITRATE_PER_CH_BPS = 24_000
logger = logging.getLogger(__name__)

st.markdown(
    """
    <nav class="topbar">
      <a class="brand" href="/">
        <span class="brand-mark">〰</span>
        <span>ClearVoice <span style="font-weight:500;color:#65728a">Studio</span></span>
      </a>
      <div class="nav-items">
        <a href="#workflow">How it works</a>
        <a href="#upload-audio">Compress audio</a>
        <span class="nav-chip">Speech-first · Opus</span>
      </div>
    </nav>
    <section class="hero">
      <span class="eyebrow">◉ &nbsp; SPEECH AUDIO WORKSPACE</span>
      <h1>Keep speech clear.<br><span>Make files lighter.</span></h1>
      <p>Turn recordings into compact, easy-to-share Opus audio. We compare the actual output size with your source and clearly flag when compression is not achieved.</p>
    </section>
    <div id="upload-audio"></div>
    <h2 class="section-heading">Start with your recording</h2>
    <p class="section-copy">Drop in a voice note, interview, or lecture to begin.</p>
    """,
    unsafe_allow_html=True,
)

def format_bytes(size):
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024


def format_bitrate(bps):
    if bps is None or bps <= 0:
        return "unknown"
    return f"{bps / 1000:.1f} kbps"


def inspect_source_audio(file_bytes, file_name, sample_rate, channels, duration):
    """Inspect source codec, container, bitrate, metadata overhead, and efficiency."""
    effective_bitrate_bps = (len(file_bytes) * 8 / duration) if duration > 0 else None
    suffix = Path(file_name).suffix.lower()
    info = {
        "codec_name": suffix.lstrip(".") or "unknown",
        "codec_long_name": "",
        "format_name": suffix.lstrip(".") or "unknown",
        "sample_rate": sample_rate,
        "channels": channels,
        "duration": duration,
        "stream_bitrate_bps": None,
        "format_bitrate_bps": None,
        "effective_bitrate_bps": effective_bitrate_bps,
        "has_attached_media": False,
        "tag_count": 0,
        "tag_bytes": 0,
        "is_lossless": False,
        "is_opus": False,
        "efficiency_tier": "unknown",
        "highly_compressed": False,
        "efficiency_label": "Unknown",
        "efficiency_reason": "Source codec metadata could not be inspected.",
    }

    ffprobe_path = find_ffprobe()
    if ffprobe_path is not None:
        probe = subprocess.run(
            [
                ffprobe_path,
                "-v", "error",
                "-show_format",
                "-show_streams",
                "-of", "json",
                "pipe:0",
            ],
            input=file_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
        )
        if probe.returncode == 0 and probe.stdout:
            try:
                parsed = json.loads(probe.stdout)
                fmt = parsed.get("format", {}) or {}
                streams = parsed.get("streams", []) or []
                audio_stream = next(
                    (s for s in streams if s.get("codec_type") == "audio"),
                    None,
                )
                extra_streams = [
                    s for s in streams if s.get("codec_type") != "audio"
                ]
                tags = dict(fmt.get("tags", {}) or {})
                if audio_stream:
                    tags.update(audio_stream.get("tags", {}) or {})
                    codec_name = (audio_stream.get("codec_name") or "").lower()
                    if codec_name:
                        info["codec_name"] = codec_name
                    info["codec_long_name"] = audio_stream.get("codec_long_name") or ""
                    if audio_stream.get("bit_rate"):
                        info["stream_bitrate_bps"] = int(audio_stream["bit_rate"])
                if fmt.get("format_name"):
                    info["format_name"] = fmt["format_name"].lower()
                if fmt.get("bit_rate"):
                    info["format_bitrate_bps"] = int(fmt["bit_rate"])
                info["has_attached_media"] = len(extra_streams) > 0
                info["tag_count"] = len(tags)
                info["tag_bytes"] = sum(
                    len(str(k).encode("utf-8")) + len(str(v).encode("utf-8"))
                    for k, v in tags.items()
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    codec = info["codec_name"]
    is_pcm = codec.startswith("pcm_")
    info["is_lossless"] = is_pcm or codec in LOSSLESS_CODECS
    info["is_opus"] = codec in {"opus", "libopus"}
    bitrate_for_check = (
        info["stream_bitrate_bps"]
        if info["stream_bitrate_bps"] and info["stream_bitrate_bps"] > 0
        else effective_bitrate_bps
    )
    # Use effective file bitrate if overhead pushes total above stream bitrate check,
    # while checking actual stream bitrate to avoid overestimating metadata-bloated files.
    per_ch_effective = (
        effective_bitrate_bps / channels if effective_bitrate_bps and channels else None
    )
    per_ch_stream = (
        bitrate_for_check / channels if bitrate_for_check and channels else None
    )

    if is_pcm:
        info["efficiency_tier"] = "uncompressed"
        info["efficiency_label"] = "Uncompressed PCM"
        info["efficiency_reason"] = (
            f"Uncompressed {codec} at {format_bitrate(effective_bitrate_bps)}; "
            "ideal candidate for speech-optimized Opus compression."
        )
    elif info["is_lossless"]:
        info["efficiency_tier"] = "lossless"
        info["efficiency_label"] = "Lossless compressed"
        info["efficiency_reason"] = (
            f"Lossless {codec.upper()} at {format_bitrate(effective_bitrate_bps)}; "
            "can usually be compressed significantly with Opus."
        )
    elif per_ch_stream is not None and (
        per_ch_stream <= HIGHLY_COMPRESSED_BITRATE_PER_CH_BPS
        or (
            codec in MODERN_EFFICIENT_CODECS
            and per_ch_stream <= EFFICIENT_CODEC_BITRATE_PER_CH_BPS
        )
    ):
        info["efficiency_tier"] = "highly_compressed"
        info["highly_compressed"] = True
        info["efficiency_label"] = "Already highly compressed"
        info["efficiency_reason"] = (
            f"Source uses {codec.upper()} at {format_bitrate(bitrate_for_check)} "
            f"({format_bitrate(effective_bitrate_bps)} overall including container/metadata). "
            "Lossy re-encoding is likely to increase file size or cause generation loss."
        )
    elif per_ch_effective is not None and per_ch_effective <= HIGHLY_COMPRESSED_BITRATE_PER_CH_BPS:
        info["efficiency_tier"] = "highly_compressed"
        info["highly_compressed"] = True
        info["efficiency_label"] = "Already highly compressed"
        info["efficiency_reason"] = (
            f"Source is already at {format_bitrate(effective_bitrate_bps)} overall; "
            "lossy re-encoding is unlikely to beat it without losing quality."
        )
    elif per_ch_stream is not None and per_ch_stream <= 40_000:
        info["efficiency_tier"] = "moderate_lossy"
        info["efficiency_label"] = "Moderately compressed"
        info["efficiency_reason"] = (
            f"Source uses {codec.upper()} at {format_bitrate(bitrate_for_check)}; "
            "Opus may reduce size if it passes speech-quality checks."
        )
    else:
        info["efficiency_tier"] = "inefficient_lossy"
        info["efficiency_label"] = "High-bitrate lossy"
        info["efficiency_reason"] = (
            f"Source uses {codec.upper()} at {format_bitrate(effective_bitrate_bps)}; "
            "good candidate for Opus compression."
        )

    return info


def remux_strip_overhead(file_bytes, file_name, source_info):
    """Losslessly strip metadata, cover art, and container overhead if smaller."""
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        return None

    fmt_name = source_info.get("format_name", "")
    is_opus = source_info.get("is_opus", False)
    has_overhead = (
        source_info.get("has_attached_media", False)
        or source_info.get("tag_bytes", 0) >= 64
        or source_info.get("tag_count", 0) >= 2
    )
    if not (is_opus or has_overhead):
        return None

    # Determine a safe output container matching the source bitstream (lossless copy).
    suffix = Path(file_name).suffix.lower()
    if is_opus:
        out_format = "ogg"
        out_ext = ".opus"
        out_mime = "audio/ogg"
        display_format = "Opus (lossless remux)"
        extra_args = ["-page_duration", str(OPUS_OGG_PAGE_DURATION_US)]
    elif "mp3" in fmt_name or suffix == ".mp3":
        out_format = "mp3"
        out_ext = ".mp3"
        out_mime = "audio/mpeg"
        display_format = "MP3 (metadata stripped)"
        extra_args = ["-write_id3v1", "0", "-id3v2_version", "0"]
    elif "flac" in fmt_name or suffix == ".flac":
        out_format = "flac"
        out_ext = ".flac"
        out_mime = "audio/flac"
        display_format = "FLAC (metadata stripped)"
        extra_args = []
    elif "ogg" in fmt_name or suffix in {".ogg", ".oga"}:
        out_format = "ogg"
        out_ext = suffix or ".ogg"
        out_mime = "audio/ogg"
        display_format = f"{source_info['codec_name'].upper()} (lossless remux)"
        extra_args = ["-page_duration", str(OPUS_OGG_PAGE_DURATION_US)]
    elif "matroska" in fmt_name or "webm" in fmt_name or suffix == ".webm":
        out_format = "webm"
        out_ext = ".webm"
        out_mime = "audio/webm"
        display_format = f"{source_info['codec_name'].upper()} (lossless remux)"
        extra_args = []
    elif "mov" in fmt_name or "mp4" in fmt_name or suffix in {".m4a", ".mp4"}:
        out_format = "ipod"
        out_ext = ".m4a"
        out_mime = "audio/mp4"
        display_format = f"{source_info['codec_name'].upper()} (metadata stripped)"
        extra_args = ["-movflags", "frag_keyframe+empty_moov"]
    else:
        return None

    cmd = [
        ffmpeg_path,
        "-v", "error",
        "-i", "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-map", "0:a:0",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-c:a", "copy",
        *extra_args,
        "-f", out_format,
        "pipe:1",
    ]
    result = subprocess.run(
        cmd,
        input=file_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    min_savings = min(256, max(16, len(file_bytes) // 200))
    if len(file_bytes) - len(result.stdout) < min_savings:
        return None

    # Verify the remuxed bytes actually decode cleanly before trusting them.
    try:
        decoded = decode_opus_pcm(result.stdout, max(1, source_info["channels"]))
        if len(decoded) == 0:
            return None
    except RuntimeError:
        return None

    return {
        "audio": result.stdout,
        "size": len(result.stdout),
        "format": display_format,
        "extension": out_ext,
        "mime": out_mime,
        "duration": len(decoded) / QUALITY_SAMPLE_RATE,
        "saved_bytes": len(file_bytes) - len(result.stdout),
    }


def analyse_audio(audio, sample_rate):
    """Return mono signal, duration and basic audio statistics."""
    if audio.ndim == 2:
        mono = np.mean(audio, axis=1)
    else:
        mono = audio
    duration = len(mono) / sample_rate
    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    return mono.astype(np.float32), duration, rms, peak


def estimate_noise_profile(audio, sample_rate):
    """Estimate background noise floor, SNR, and narrowband 50/60 Hz hum."""
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    frame_len = max(1, sample_rate // 50)  # 20 ms
    usable = len(mono) - len(mono) % frame_len
    profile = {
        "noise_floor_db": -120.0,
        "speech_level_db": -120.0,
        "estimated_snr_db": 0.0,
        "hum_freq_hz": None,
        "needs_denoise": False,
    }
    if usable < frame_len * 5:
        return profile

    frames = mono[:usable].reshape(-1, frame_len)
    rms = np.sqrt(np.mean(np.square(frames), axis=1)) + 1e-12
    rms_db = 20.0 * np.log10(rms)
    noise_db = float(np.percentile(rms_db, 10))
    speech_db = float(np.percentile(rms_db, 90))
    est_snr_db = max(0.0, speech_db - noise_db)
    profile["noise_floor_db"] = noise_db
    profile["speech_level_db"] = speech_db
    profile["estimated_snr_db"] = est_snr_db

    # Detect narrowband electrical hum (50 Hz or 60 Hz) in the quietest frames.
    hum_frame_len = int(sample_rate * 0.2)
    hum_usable = len(mono) - len(mono) % hum_frame_len
    if hum_usable >= hum_frame_len * 2:
        hum_frames = mono[:hum_usable].reshape(-1, hum_frame_len)
        hum_rms = np.sqrt(np.mean(np.square(hum_frames), axis=1))
        quiet = hum_frames[hum_rms <= np.percentile(hum_rms, 30)]
        if len(quiet) > 0:
            win = np.hanning(hum_frame_len)
            mag = np.mean(np.abs(np.fft.rfft(quiet * win, axis=1)), axis=0)
            freqs = np.fft.rfftfreq(hum_frame_len, 1.0 / sample_rate)
            for f0 in (50.0, 60.0):
                idx = int(np.argmin(np.abs(freqs - f0)))
                local = (
                    (freqs >= f0 - 15.0)
                    & (freqs <= f0 + 15.0)
                    & (np.abs(freqs - f0) >= 4.0)
                )
                if np.any(local):
                    ratio = float(mag[idx]) / (float(np.median(mag[local])) + 1e-12)
                    peak_db = 20.0 * np.log10(float(mag[idx]) / hum_frame_len + 1e-12)
                    if ratio > 4.0 and peak_db > -65.0:
                        profile["hum_freq_hz"] = f0
                        break

    profile["needs_denoise"] = (
        profile["hum_freq_hz"] is not None
        or (
            noise_db >= NOISE_REDUCTION_FLOOR_TRIGGER_DB
            and est_snr_db < NOISE_REDUCTION_MAX_SNR_TRIGGER_DB
            and speech_db > -55.0
        )
    )
    return profile


def _remove_hum_zero_phase(audio, sample_rate, hum_freq_hz):
    """Apply narrow zero-phase notch filters at f0, 2*f0, 3*f0 (no phase shift)."""
    out = audio.astype(np.float32, copy=True)
    nyquist = sample_rate / 2.0
    for harmonic in (1, 2, 3):
        freq = hum_freq_hz * harmonic
        if freq >= nyquist - 10.0:
            continue
        q = 25.0 if harmonic == 1 else 30.0
        b, a = scipy_signal.iirnotch(freq, q, fs=sample_rate)
        axis = 0
        if out.shape[0] > 3 * max(len(a), len(b)):
            out = scipy_signal.filtfilt(b, a, out, axis=axis).astype(np.float32)
    return out


def _stft_wiener_denoise_channel(channel, sample_rate, strength, max_atten_db, over_sub):
    """Zero-latency gentle STFT Wiener noise reduction with soft gain floor."""
    n = len(channel)
    n_fft = 512 if sample_rate <= 16000 else (1024 if sample_rate <= 32000 else 2048)
    if n < n_fft:
        return channel.astype(np.float32, copy=True)

    hop = n_fft // 4
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    x = np.pad(channel.astype(np.float32), (pad, pad))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    spec = np.fft.rfft(frames * win, axis=1)
    pwr = np.abs(spec) ** 2

    # Estimate stationary noise PSD from quietest 15% of frames (median resists speech leakage).
    frame_energy = np.mean(pwr, axis=1)
    quiet_count = max(3, int(len(frame_energy) * 0.15))
    quiet_idx = np.argsort(frame_energy)[:quiet_count]
    noise_psd = np.median(pwr[quiet_idx], axis=0, keepdims=True) + 1e-12

    snr_post = pwr / noise_psd
    gain_floor = 10.0 ** (-max_atten_db / 20.0)
    raw_gain = np.maximum(
        gain_floor,
        1.0 - (over_sub * strength) / np.maximum(snr_post, 1e-6),
    )

    # Smooth gain across frequency (3-bin average) and time (fast attack / gentle release)
    # to avoid musical noise, clipped word onsets, or metallic/robotic speech artifacts.
    smooth = np.copy(raw_gain)
    smooth[:, 1:-1] = (
        0.25 * raw_gain[:, :-2] + 0.5 * raw_gain[:, 1:-1] + 0.25 * raw_gain[:, 2:]
    )
    alpha_up = 0.45
    alpha_dn = 0.20
    out_gain = np.empty_like(smooth)
    out_gain[0] = smooth[0]
    for i in range(1, len(smooth)):
        prev = out_gain[i - 1]
        cur = smooth[i]
        out_gain[i] = np.where(
            cur > prev,
            prev + alpha_up * (cur - prev),
            prev + alpha_dn * (cur - prev),
        )

    y_frames = np.fft.irfft(spec * out_gain, n=n_fft, axis=1).astype(np.float32) * win
    y = np.zeros(len(x), dtype=np.float32)
    wsum = np.zeros(len(x), dtype=np.float32)
    for i in range(len(y_frames)):
        start = i * hop
        y[start:start + n_fft] += y_frames[i]
        wsum[start:start + n_fft] += win ** 2
    y = y / np.maximum(wsum, 1e-8)
    return np.clip(y[pad:pad + n], -1.0, 1.0).astype(np.float32)


def reduce_background_noise(audio, sample_rate):
    """Apply gentle adaptive noise reduction only when measurable noise is detected.

    Preserves clean speech unchanged, keeps original speaker volume and timbre natural,
    removes narrowband 50/60 Hz electrical hum with zero-phase notches when present, and
    rolls back automatically if active-speech level drops or intelligibility degrades.
    """
    profile_before = estimate_noise_profile(audio, sample_rate)
    stats = {
        "applied": False,
        "noise_floor_before_db": profile_before["noise_floor_db"],
        "noise_floor_after_db": profile_before["noise_floor_db"],
        "noise_reduction_db": 0.0,
        "estimated_snr_before_db": profile_before["estimated_snr_db"],
        "hum_freq_hz": profile_before["hum_freq_hz"],
        "speech_rms_ratio": 1.0,
        "reason": "clean recording — noise reduction skipped",
    }
    if not ENABLE_NOISE_REDUCTION or not profile_before["needs_denoise"]:
        return audio, stats

    hum_removed = audio.astype(np.float32, copy=True)
    if profile_before["hum_freq_hz"] is not None:
        hum_removed = _remove_hum_zero_phase(
            hum_removed, sample_rate, profile_before["hum_freq_hz"]
        )
    denoised = hum_removed.copy()

    # Scale suppression gently with estimated SNR (capped at 12 dB to stay natural).
    if profile_before["estimated_snr_db"] < 25.0:
        strength, max_atten, over_sub = 0.85, NOISE_REDUCTION_MAX_ATTEN_DB, 1.35
    else:
        strength, max_atten, over_sub = 0.70, NOISE_REDUCTION_GENTLE_ATTEN_DB, 1.15

    if denoised.ndim == 2:
        denoised = np.stack(
            [
                _stft_wiener_denoise_channel(
                    denoised[:, c], sample_rate, strength, max_atten, over_sub
                )
                for c in range(denoised.shape[1])
            ],
            axis=1,
        )
    else:
        denoised = _stft_wiener_denoise_channel(
            denoised, sample_rate, strength, max_atten, over_sub
        )

    # Quality protection: ensure we preserved active-speech volume and intelligibility.
    # Compare against `hum_removed` so removing a strong 50/60 Hz hum tone isn't misread
    # as speech distortion by STOI's low-frequency modulation bands.
    orig_m = np.mean(hum_removed, axis=1) if hum_removed.ndim == 2 else hum_removed
    den_m = np.mean(denoised, axis=1) if denoised.ndim == 2 else denoised
    fl = max(1, sample_rate // 50)
    u = len(orig_m) - len(orig_m) % fl
    if u >= fl * 2:
        of = orig_m[:u].reshape(-1, fl)
        o_rms = np.sqrt(np.mean(np.square(of), axis=1))
        thr = max(float(np.max(o_rms)) * 10 ** (-35 / 20), 1e-5)
        active = np.repeat(o_rms > thr, fl)
        if np.any(active):
            orig_sp_rms = float(np.sqrt(np.mean(np.square(orig_m[:u][active])))) + 1e-12
            den_sp_rms = float(np.sqrt(np.mean(np.square(den_m[:u][active]))))
            rms_ratio = den_sp_rms / orig_sp_rms
            stats["speech_rms_ratio"] = rms_ratio
            if rms_ratio < 0.85:
                stats["reason"] = "noise reduction reverted (would attenuate speech level)"
                return audio, stats

    # Verify intelligibility did not drop abruptly on clips >= 1 s.
    if len(orig_m) >= sample_rate:
        ref_16 = resample_pcm_ffmpeg(orig_m, sample_rate, QUALITY_SAMPLE_RATE)
        den_16 = resample_pcm_ffmpeg(den_m, sample_rate, QUALITY_SAMPLE_RATE)
        n = min(len(ref_16), len(den_16))
        if n >= QUALITY_SAMPLE_RATE and float(np.max(np.abs(ref_16[:n]))) > 1e-8:
            nr_stoi = float(stoi(ref_16[:n], den_16[:n], QUALITY_SAMPLE_RATE, extended=False))
            if np.isfinite(nr_stoi) and nr_stoi < 0.82:
                stats["reason"] = f"noise reduction reverted (STOI vs source {nr_stoi:.3f} too low)"
                return audio, stats

    profile_after = estimate_noise_profile(denoised, sample_rate)
    reduction_db = profile_before["noise_floor_db"] - profile_after["noise_floor_db"]
    # Only keep the denoised output if it actually reduced the background noise floor.
    if reduction_db < 1.0 and profile_before["hum_freq_hz"] is None:
        stats["reason"] = "background noise was already minimal; original kept"
        return audio, stats

    stats["applied"] = True
    stats["noise_floor_after_db"] = profile_after["noise_floor_db"]
    stats["noise_reduction_db"] = max(0.0, reduction_db)
    hum_note = (
        f" and {int(profile_before['hum_freq_hz'])} Hz hum notch"
        if profile_before["hum_freq_hz"] is not None
        else ""
    )
    stats["reason"] = (
        f"gentle STFT Wiener reduction{hum_note} lowered background noise floor "
        f"by {stats['noise_reduction_db']:.1f} dB"
    )
    return denoised, stats


def _concat_with_crossfade(parts, fade_samples):
    """Join audio segments using short raised-cosine crossfades to prevent clicks."""
    if not parts:
        return np.array([], dtype=np.float32)
    out = parts[0].astype(np.float32, copy=True)
    for nxt in parts[1:]:
        nxt = nxt.astype(np.float32, copy=False)
        if len(nxt) == 0:
            continue
        f = min(fade_samples, len(out) // 4, len(nxt) // 4)
        if f > 4:
            t = np.linspace(0.0, np.pi, f, dtype=np.float32)
            fade_out = 0.5 * (1.0 + np.cos(t))
            fade_in = 1.0 - fade_out
            if out.ndim == 2:
                fade_out = fade_out[:, None]
                fade_in = fade_in[:, None]
            overlap = out[-f:] * fade_out + nxt[:f] * fade_in
            out = np.concatenate([out[:-f], overlap, nxt[f:]], axis=0)
        else:
            out = np.concatenate([out, nxt], axis=0)
    return out


def verify_encoded_output(audio_bytes, fallback_channels=1):
    """Independently inspect generated output bytes via FFprobe (codec, rate, duration)."""
    info = {
        "codec_name": "unknown",
        "format_name": "unknown",
        "channels": fallback_channels,
        "sample_rate": None,
        "duration": 0.0,
        "sha256": hashlib.sha256(audio_bytes).hexdigest(),
    }
    if not audio_bytes:
        return info

    ffprobe_path = find_ffprobe()
    if ffprobe_path is not None:
        probe = subprocess.run(
            [
                ffprobe_path,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_name,channels,sample_rate,duration:format=format_name,duration",
                "-of", "json",
                "pipe:0",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
        )
        if probe.returncode == 0 and probe.stdout:
            try:
                parsed = json.loads(probe.stdout)
                streams = parsed.get("streams") or []
                fmt = parsed.get("format") or {}
                if streams:
                    st_info = streams[0]
                    info["codec_name"] = (st_info.get("codec_name") or "unknown").lower()
                    if st_info.get("channels"):
                        info["channels"] = int(st_info["channels"])
                    if st_info.get("sample_rate"):
                        info["sample_rate"] = int(st_info["sample_rate"])
                if fmt.get("format_name"):
                    info["format_name"] = fmt["format_name"].lower()
                for cand in (
                    streams[0].get("duration") if streams else None,
                    fmt.get("duration"),
                ):
                    if cand is not None and cand != "N/A":
                        val = float(cand)
                        if np.isfinite(val) and val > 0:
                            info["duration"] = val
                            break
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    if info["duration"] <= 0.0:
        decoded = decode_opus_pcm(audio_bytes, max(1, info["channels"]))
        info["duration"] = len(decoded) / QUALITY_SAMPLE_RATE
    return info


def probe_actual_output_duration(audio_bytes, fallback_channels=1):
    """Read actual decoded duration directly from the generated audio file bytes."""
    return verify_encoded_output(audio_bytes, fallback_channels)["duration"]


def detect_speech_segments(audio, sample_rate, frame_ms=VAD_FRAME_MS):
    """Multi-feature Voice Activity Detection (VAD) for real-world speech.

    Combines:
    - Adaptive speech-band (300-3400 Hz) noise-floor SNR tracking (not a fixed dB threshold)
    - Spectral flatness (separates harmonic/voiced speech from fan noise, hiss, and static)
    - Speech-band energy ratio (rejects low-frequency rumble/hum and high-frequency hiss)
    - Hysteresis hangover + minimum speech-burst filtering (protects quiet word tails)

    Returns (segments, vad_info) where segments is a list of (start_sample, end_sample).
    """
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio
    mono = mono.astype(np.float32, copy=False)
    n = len(mono)
    frame_len = max(16, int(sample_rate * frame_ms / 1000))
    n_frames = n // frame_len
    if n_frames < 5:
        return ([(0, n)] if n > 0 else []), {"mode": "short_clip", "noise_band_db": -120.0}

    usable = n_frames * frame_len
    frames = mono[:usable].reshape(n_frames, frame_len)
    win = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1))
    pwr = (spec ** 2) + 1e-18
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sample_rate)

    total_pwr = np.sum(pwr, axis=1) + 1e-18
    speech_mask = (freqs >= 300.0) & (freqs <= min(3400.0, sample_rate * 0.48))
    if not np.any(speech_mask):
        speech_mask = freqs >= 100.0
    speech_pwr = np.sum(pwr[:, speech_mask], axis=1) + 1e-18

    # Normalized speech-band energy in dB (relative to full-scale frame power)
    speech_db = 10.0 * np.log10(speech_pwr / max(1, int(np.sum(speech_mask))))
    total_db = 10.0 * np.log10(total_pwr / pwr.shape[1])
    band_ratio = speech_pwr / total_pwr

    # Spectral flatness (geometric mean / arithmetic mean) in the speech band:
    # lower for harmonic/voiced speech, higher (~0.5-0.9) for broadband noise/fan/hiss.
    sp = pwr[:, speech_mask]
    geo = np.exp(np.mean(np.log(sp), axis=1))
    arith = np.mean(sp, axis=1) + 1e-18
    flatness = geo / arith

    # Robust adaptive noise-floor estimate from the quietest frames
    noise_band_db = float(np.percentile(speech_db, 10))
    speech_high_db = float(np.percentile(speech_db, 92))
    dynamic_range = speech_high_db - noise_band_db

    # If there is essentially no dynamic range (< 6 dB), treat as uniform signal/continuous.
    if dynamic_range < 6.0:
        return [(0, n)], {
            "mode": "uniform_energy",
            "noise_band_db": noise_band_db,
            "speech_high_db": speech_high_db,
            "dynamic_range_db": dynamic_range,
        }

    # Onset threshold adapts to both quiet studio files and noisy fan/room recordings.
    onset_db = max(noise_band_db + 7.5, speech_high_db - 36.0)
    # Hangover threshold is gentler to capture quiet speech tails and soft consonants.
    hold_db = max(noise_band_db + 4.0, speech_high_db - 42.0)

    # Active speech requires speech-band SNR AND either non-noise-like flatness
    # or strong speech-band concentration (avoids triggering on fan rumble / hiss).
    is_tonal_or_speech = (flatness < 0.45) | (band_ratio > 0.42)
    strong_speech = speech_db >= onset_db + 4.0
    onset = (speech_db >= onset_db) & (is_tonal_or_speech | strong_speech)
    # Also keep frames whose total energy is strongly above floor with speech dominance
    # (catches quiet unvoiced fricatives like /s/, /sh/, /f/ near speech).
    fricative_like = (total_db >= float(np.percentile(total_db, 10)) + 9.0) & (band_ratio > 0.25)
    active = onset | fricative_like

    # Hysteresis: extend active regions forward and backward into adjacent `hold_db` frames
    # so word beginnings and endings are never clipped.
    hold = (speech_db >= hold_db) & (is_tonal_or_speech | (band_ratio > 0.28))
    if np.any(active):
        # 2-pass dilation restricted to `hold` (captures up to ~120 ms quiet ramps)
        for _ in range(6):
            dilated = active.copy()
            dilated[1:] |= active[:-1] & hold[1:]
            dilated[:-1] |= active[1:] & hold[:-1]
            if np.array_equal(dilated, active):
                break
            active = dilated

    # Convert frame boolean mask to raw sample intervals
    raw_segments = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            seg_start = i * frame_len
            in_seg = True
        elif not flag and in_seg:
            raw_segments.append((seg_start, i * frame_len))
            in_seg = False
    if in_seg:
        raw_segments.append((seg_start, n))

    if not raw_segments:
        return [(0, n)], {
            "mode": "no_speech_detected_fallback",
            "noise_band_db": noise_band_db,
            "speech_high_db": speech_high_db,
            "dynamic_range_db": dynamic_range,
        }

    # Merge tiny intra-word gaps (<= 250 ms)
    merge_gap = int(sample_rate * SILENCE_MERGE_GAP_MS / 1000)
    merged = []
    for s, e in raw_segments:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Drop isolated micro-bursts (< 80 ms) that are almost certainly clicks/pops,
    # unless doing so would remove everything.
    min_burst = int(sample_rate * MIN_SPEECH_BURST_MS / 1000)
    filtered = [(s, e) for s, e in merged if (e - s) >= min_burst]
    if filtered:
        merged = filtered

    return merged, {
        "mode": "multi_feature_vad",
        "noise_band_db": noise_band_db,
        "speech_high_db": speech_high_db,
        "dynamic_range_db": dynamic_range,
        "onset_db": onset_db,
        "raw_segment_count": len(raw_segments),
        "speech_segment_count": len(merged),
    }


def speech_aware_silence_trim(
    audio,
    sample_rate,
    max_natural_pause_ms=MAX_NATURAL_PAUSE_MS,
    target_pause_ms=TARGET_TRIMMED_PAUSE_MS,
    outer_pad_ms=OUTER_SILENCE_PAD_MS,
    crossfade_ms=BOUNDARY_CROSSFADE_MS,
):
    """Physically remove unnecessary long silent samples using multi-feature VAD.

    - Preserves natural pauses <= max_natural_pause_ms (700 ms) untouched.
    - Shortens longer silences (> 700 ms) to target_pause_ms total (200 ms:
      100 ms after the previous speech segment + 100 ms before the next),
      eliminating the old double-padding bug that left 1.2 s gaps intact.
    - Keeps outer_pad_ms (150 ms) at recording start/end.
    - Uses 15 ms raised-cosine crossfades at every splice to prevent clicks.
    """
    n = len(audio)
    if n == 0:
        return audio, np.empty((0, 2), dtype=np.int64)

    segments, _vad_info = detect_speech_segments(audio, sample_rate)
    if not segments:
        return audio, np.empty((0, 2), dtype=np.int64)

    max_pause = int(sample_rate * max_natural_pause_ms / 1000)
    target_pause = int(sample_rate * target_pause_ms / 1000)
    tail_pad = target_pause // 2
    lead_pad = target_pause - tail_pad
    outer_pad = int(sample_rate * outer_pad_ms / 1000)
    fade_samples = int(sample_rate * crossfade_ms / 1000)

    # Build contiguous chunks to keep by cutting excess silence between segments.
    pieces = []
    # Start boundary: keep up to outer_pad before first speech segment
    first_start = max(0, segments[0][0] - outer_pad)
    seg_start = first_start
    for i, (s, e) in enumerate(segments):
        if i < len(segments) - 1:
            next_s = segments[i + 1][0]
            gap = next_s - e
            if gap <= max_pause:
                # Natural short pause: keep intact inside the current contiguous piece!
                continue
            # Long unnecessary pause: keep tail_pad after current speech,
            # cut the excess silence, and start a new piece lead_pad before next speech.
            cut_end = min(n, e + tail_pad)
            pieces.append(audio[seg_start:cut_end])
            seg_start = max(cut_end, next_s - lead_pad)
        else:
            last_end = min(n, e + outer_pad)
            pieces.append(audio[seg_start:last_end])

    if not pieces:
        return audio, np.asarray(segments, dtype=np.int64)

    trimmed = _concat_with_crossfade(pieces, fade_samples)
    return trimmed, np.asarray(segments, dtype=np.int64)


def read_uploaded_audio(file_bytes, file_name):
    """Decode common audio formats while preserving mono or stereo samples.

    Compressed Ogg/Opus containers are decoded through FFmpeg so source decoding
    matches the exact decoder used during Opus quality verification.
    """
    suffix = Path(file_name).suffix.lower()
    soundfile_formats = {".wav", ".flac", ".aiff", ".aif"}

    if suffix in soundfile_formats:
        try:
            return sf.read(io.BytesIO(file_bytes), dtype="float32", always_2d=False)
        except (sf.LibsndfileError, ValueError):
            pass

    ffmpeg_path = find_ffmpeg()

    if ffmpeg_path is None:
        raise RuntimeError(
            f"Cannot decode {suffix or 'this'} audio format because FFmpeg is not available."
        )

    ffprobe_path = find_ffprobe()
    if ffprobe_path is None:
        raise RuntimeError("FFprobe is required to inspect compressed audio inputs.")

    probe = subprocess.run(
        [
            ffprobe_path,
            "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels",
            "-of", "json",
            "pipe:0",
        ],
        input=file_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if probe.returncode != 0:
        detail = probe.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or f"FFmpeg could not decode this {suffix} file.")

    streams = json.loads(probe.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"No audio stream was found in this {suffix} file.")
    sample_rate = int(streams[0]["sample_rate"])
    channels = int(streams[0]["channels"])
    decoded = subprocess.run(
        [
            ffmpeg_path,
            "-v", "error",
            "-i", "pipe:0",
            "-map", "0:a:0",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "pipe:1",
        ],
        input=file_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if decoded.returncode != 0:
        detail = decoded.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or f"FFmpeg could not decode this {suffix} file.")
    audio = np.frombuffer(decoded.stdout, dtype="<f4")
    if channels > 1:
        audio = audio.reshape(-1, channels)
    return audio, sample_rate


def find_ffmpeg():
    return find_ffmpeg_tool("ffmpeg")


def find_ffprobe():
    return find_ffmpeg_tool("ffprobe")


def find_ffmpeg_tool(tool_name):
    configured_path = os.environ.get(f"{tool_name.upper()}_BINARY")
    if configured_path and Path(configured_path).is_file():
        return configured_path

    if tool_name == "ffprobe":
        configured_ffmpeg = os.environ.get("FFMPEG_BINARY")
        if configured_ffmpeg:
            ffmpeg_path = Path(configured_ffmpeg)
            sibling_ffprobe = ffmpeg_path.with_name(
                f"ffprobe{ffmpeg_path.suffix}"
            )
            if sibling_ffprobe.is_file():
                return str(sibling_ffprobe)

    tool_path = shutil.which(tool_name)
    if tool_path:
        return tool_path

    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            winget_base = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
            candidates = list(
                winget_base.glob(f"Gyan.FFmpeg*/ffmpeg-*/bin/{tool_name}.exe")
            )
            if candidates:
                return str(candidates[0])
    return None


def decode_audio_preview(audio, sample_rate):
    """Create a browser-friendly WAV preview without changing the source samples."""
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg is required to prepare the audio preview.")

    pcm = np.ascontiguousarray(audio, dtype="<f4")
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    result = subprocess.run(
        [
            ffmpeg_path,
            "-v", "error",
            "-f", "f32le",
            "-ar", str(sample_rate),
            "-ac", str(channels),
            "-i", "pipe:0",
            "-map", "0:a:0",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            "-f", "wav",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or "The source audio could not be prepared for playback.")
    return result.stdout


def prepare_audio_for_opus(audio):
    """Downmix only duplicated stereo channels; otherwise preserve the stereo image."""
    if audio.ndim == 1:
        return audio, "mono"
    if audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError("Only mono or stereo audio can be Opus encoded.")

    sample_step = max(1, len(audio) // 50000)
    sample = audio[::sample_step].astype(np.float64, copy=False)
    left, right = sample[:, 0], sample[:, 1]
    rms = np.sqrt(np.mean(np.square(sample), axis=0))
    if float(np.max(rms)) < 1e-8:
        return np.mean(audio, axis=1).astype(np.float32), "mono (silent channels)"
    if float(np.min(rms)) < float(np.max(rms)) * 0.0001:
        active_channel = int(np.argmax(rms))
        return audio[:, active_channel].astype(np.float32), "mono (active channel)"

    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    correlation = (
        float(np.dot(left_centered, right_centered) / denominator)
        if denominator > 1e-12
        else 0.0
    )
    if correlation >= 0.995:
        return np.mean(audio, axis=1).astype(np.float32), "mono (matched stereo)"
    return audio.astype(np.float32, copy=False), "stereo preserved"


def opus_sample_rate(sample_rate):
    supported_rates = (8000, 12000, 16000, 24000, 48000)
    return next(
        (rate for rate in supported_rates if rate >= sample_rate),
        supported_rates[-1],
    )


def encode_opus(
    audio,
    sample_rate,
    bitrate_kbps,
    application="audio",
    frame_duration_ms=OPUS_FRAME_DURATION_MS,
    page_duration_us=OPUS_OGG_PAGE_DURATION_US,
    target_sample_rate=None,
    dtx=True,
):
    """Encode float PCM directly to speech-optimized Ogg Opus without metadata.

    Supports testing both `voip` and `audio` application modes, DTX for pause
    savings, 60 ms frames, 60 s Ogg page duration, and optional wideband (16 kHz)
    sample-rate conversion for ultra-low-bitrate mono speech (6-12 kbps).
    """
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        raise RuntimeError("Opus encoding requires FFmpeg.")

    pcm = np.ascontiguousarray(audio, dtype="<f4")
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    target_rate = (
        opus_sample_rate(target_sample_rate)
        if target_sample_rate is not None
        else opus_sample_rate(sample_rate)
    )
    cmd = [
        ffmpeg_path,
        "-v", "error",
        "-f", "f32le",
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-i", "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-ac", str(channels),
        "-ar", str(target_rate),
        "-c:a", "libopus",
        "-b:a", f"{bitrate_kbps}k",
        "-vbr", "on",
        "-compression_level", "10",
        "-application", application,
        "-frame_duration", str(frame_duration_ms),
    ]
    if dtx:
        cmd.extend(["-dtx", "1"])
    cmd.extend([
        "-page_duration", str(page_duration_us),
        "-f", "ogg",
        "pipe:1",
    ])
    result = subprocess.run(
        cmd,
        input=pcm.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or "FFmpeg could not encode the Opus output.")

    return result.stdout, target_rate


def resample_pcm_ffmpeg(audio, sample_rate, target_rate):
    """Resample PCM via FFmpeg so reference and decoded Opus share one resampler."""
    if sample_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        return librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=target_rate,
            axis=0,
        )
    pcm = np.ascontiguousarray(audio, dtype="<f4")
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    result = subprocess.run(
        [
            ffmpeg_path,
            "-v", "error",
            "-f", "f32le",
            "-ar", str(sample_rate),
            "-ac", str(channels),
            "-i", "pipe:0",
            "-ac", str(channels),
            "-ar", str(target_rate),
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        return librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=target_rate,
            axis=0,
        )
    resampled = np.frombuffer(result.stdout, dtype="<f4")
    if channels > 1:
        resampled = resampled.reshape(-1, channels)
    return resampled


def decode_opus_pcm(encoded_audio, channels):
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg is required to verify encoded audio quality.")

    result = subprocess.run(
        [
            ffmpeg_path,
            "-v", "error",
            "-i", "pipe:0",
            "-map", "0:a:0",
            "-ac", str(channels),
            "-ar", str(QUALITY_SAMPLE_RATE),
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "pipe:1",
        ],
        input=encoded_audio,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or "The encoded audio could not be decoded for quality checks.")

    decoded = np.frombuffer(result.stdout, dtype="<f4")
    if channels > 1:
        decoded = decoded.reshape(-1, channels)
    return decoded


def estimate_alignment_lag(reference, degraded, max_lag=MAX_ALIGNMENT_LAG_SAMPLES):
    """Estimate sub-4 ms codec filter lag via bounded cross-correlation."""
    ref_m = reference.mean(axis=1) if reference.ndim == 2 else reference
    deg_m = degraded.mean(axis=1) if degraded.ndim == 2 else degraded
    n = min(len(ref_m), len(deg_m), QUALITY_SAMPLE_RATE * 5)
    if n <= max_lag * 2:
        return 0
    x = ref_m[:n] - np.mean(ref_m[:n])
    y = deg_m[:n] - np.mean(deg_m[:n])
    best_lag = 0
    best_corr = -1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            u, v = x[:n - lag], y[lag:n]
        else:
            u, v = x[-lag:n], y[:n + lag]
        denom = np.linalg.norm(u) * np.linalg.norm(v)
        if denom > 1e-12:
            corr = float(np.dot(u, v) / denom)
            if corr > best_corr:
                best_corr = corr
                best_lag = lag
    return best_lag


def compute_log_spectral_distance(reference, degraded, sample_rate=QUALITY_SAMPLE_RATE):
    """Compute mean Log-Spectral Distance (dB) over active speech frames (100-7500 Hz).

    Detects high-frequency bandwidth loss (e.g., 6-8 kbps Opus dropping above 4 kHz
    produces LSD ~47 dB vs ~5-6 dB for wideband 10-24 kbps Opus).
    """
    ref_m = reference.mean(axis=1) if reference.ndim == 2 else reference
    deg_m = degraded.mean(axis=1) if degraded.ndim == 2 else degraded
    n = min(len(ref_m), len(deg_m))
    n_fft = 512
    hop = 256
    if n < n_fft:
        return None
    win = np.hanning(n_fft)
    frames_r = np.lib.stride_tricks.sliding_window_view(ref_m[:n], n_fft)[::hop] * win
    frames_d = np.lib.stride_tricks.sliding_window_view(deg_m[:n], n_fft)[::hop] * win
    rms = np.sqrt(np.mean(np.square(frames_r), axis=1))
    threshold = max(float(np.max(rms)) * 10 ** (-40 / 20), 1e-5)
    active = rms > threshold
    if not np.any(active):
        return None
    spec_r = np.abs(np.fft.rfft(frames_r[active], axis=1)) + 1e-7
    spec_d = np.abs(np.fft.rfft(frames_d[active], axis=1)) + 1e-7
    bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    band = (bins >= 100.0) & (bins <= min(7500.0, sample_rate * 0.48))
    if not np.any(band):
        return None
    diff_db = 20.0 * np.log10(spec_r[:, band] / spec_d[:, band])
    return float(np.mean(np.sqrt(np.mean(np.square(diff_db), axis=1))))


def compare_audio_quality(reference, sample_rate, encoded_audio):
    channels = 1 if reference.ndim == 1 else reference.shape[1]
    decoded = decode_opus_pcm(encoded_audio, channels)
    reference_16k = resample_pcm_ffmpeg(reference, sample_rate, QUALITY_SAMPLE_RATE)
    sample_count = min(len(reference_16k), len(decoded))
    reference_16k = reference_16k[:sample_count]
    decoded = decoded[:sample_count]

    stoi_score = None
    estoi_score = None
    has_reference_signal = (
        sample_count > 0 and float(np.max(np.abs(reference_16k))) > 1e-8
    )
    quality_note = None
    if sample_count < QUALITY_SAMPLE_RATE:
        quality_note = "clip shorter than one second"
    elif not has_reference_signal:
        quality_note = "no measurable speech signal"

    if sample_count >= QUALITY_SAMPLE_RATE and has_reference_signal:
        if channels == 1:
            scores = [stoi(reference_16k, decoded, QUALITY_SAMPLE_RATE, extended=False)]
            escores = [stoi(reference_16k, decoded, QUALITY_SAMPLE_RATE, extended=True)]
        else:
            scores = [
                stoi(reference_16k[:, channel], decoded[:, channel], QUALITY_SAMPLE_RATE, extended=False)
                for channel in range(channels)
            ]
            escores = [
                stoi(reference_16k[:, channel], decoded[:, channel], QUALITY_SAMPLE_RATE, extended=True)
                for channel in range(channels)
            ]
        finite_scores = [float(score) for score in scores if np.isfinite(score)]
        finite_escores = [float(score) for score in escores if np.isfinite(score)]
        if finite_scores:
            stoi_score = float(np.mean(finite_scores))
        else:
            quality_note = "STOI did not produce a valid score"
        if finite_escores:
            estoi_score = float(np.mean(finite_escores))

    # Align only within ±4 ms for active-speech SNR so tiny codec filter delays
    # (e.g., 1-3 samples in VoIP or narrowband modes) aren't mistaken for noise.
    # STOI and ESTOI above remain strictly unshifted.
    lag_samples = (
        estimate_alignment_lag(reference_16k, decoded)
        if has_reference_signal and sample_count >= QUALITY_SAMPLE_RATE
        else 0
    )
    if lag_samples > 0:
        ref_aligned, dec_aligned = reference_16k, decoded[lag_samples:]
    elif lag_samples < 0:
        ref_aligned, dec_aligned = reference_16k[-lag_samples:], decoded
    else:
        ref_aligned, dec_aligned = reference_16k, decoded

    aligned_count = min(len(ref_aligned), len(dec_aligned))
    lsd_db = (
        compute_log_spectral_distance(ref_aligned[:aligned_count], dec_aligned[:aligned_count])
        if has_reference_signal and aligned_count >= 512
        else None
    )

    frame_length = QUALITY_SAMPLE_RATE // 50
    usable_samples = aligned_count - aligned_count % frame_length
    if usable_samples == 0:
        return (
            stoi_score, estoi_score, None, lsd_db, lag_samples,
            len(decoded) / QUALITY_SAMPLE_RATE, quality_note,
        )

    reference_frames = ref_aligned[:usable_samples].reshape(-1, frame_length, channels)
    frame_rms = np.sqrt(np.mean(np.square(reference_frames), axis=(1, 2)))
    threshold = max(float(np.max(frame_rms)) * 10 ** (-45 / 20), 1e-5)
    active_frames = frame_rms > threshold
    active_samples = np.repeat(active_frames, frame_length)
    reference_active = ref_aligned[:usable_samples][active_samples]
    decoded_active = dec_aligned[:usable_samples][active_samples]
    signal_power = float(np.mean(np.square(reference_active))) if reference_active.size else 0.0
    noise_power = (
        float(np.mean(np.square(reference_active - decoded_active)))
        if reference_active.size
        else 0.0
    )
    if signal_power > 0 and noise_power == 0:
        snr_db = float("inf")
    elif signal_power > 0 and noise_power > 0:
        snr_db = float(10 * np.log10(signal_power / noise_power))
    else:
        snr_db = None
    return (
        stoi_score, estoi_score, snr_db, lsd_db, lag_samples,
        len(decoded) / QUALITY_SAMPLE_RATE, quality_note,
    )


def is_candidate_playback_valid(candidate, expected_duration):
    if candidate["size"] <= 0 or candidate["duration"] <= 0:
        return False
    allowed_drift = max(DURATION_TOLERANCE_SECONDS, expected_duration * 0.02)
    return abs(candidate["duration"] - expected_duration) <= allowed_drift


def candidate_rejection_reasons(
    candidate,
    best_stoi,
    best_lsd=None,
    apply_relative_tolerance=True,
    quality_mode="high_quality",
):
    """Return human-readable reasons a candidate failed the given quality tier."""
    reasons = []
    if not candidate.get("playback_valid", True):
        reasons.append("playback duration mismatch")

    if quality_mode == "balanced":
        min_stoi = BALANCED_MIN_STOI
        min_estoi = BALANCED_MIN_ESTOI
        min_snr = BALANCED_MIN_SNR_DB
        check_lsd = False
        check_rel = False
    else:
        min_stoi = MIN_ACCEPTABLE_STOI
        min_estoi = MIN_ACCEPTABLE_ESTOI
        min_snr = MIN_ACCEPTABLE_SNR_DB
        check_lsd = True
        check_rel = apply_relative_tolerance

    if candidate["stoi"] is None:
        reasons.append(candidate.get("quality_note") or "STOI unavailable")
    elif candidate["stoi"] < min_stoi:
        reasons.append(f"STOI {candidate['stoi']:.3f} < {min_stoi:.3f}")
    if candidate.get("estoi") is not None and candidate["estoi"] < min_estoi:
        reasons.append(f"ESTOI {candidate['estoi']:.3f} < {min_estoi:.3f}")
    if (
        check_rel
        and best_stoi is not None
        and candidate["stoi"] is not None
        and best_stoi - candidate["stoi"] > STOI_QUALITY_TOLERANCE
    ):
        reasons.append(
            f"STOI {best_stoi - candidate['stoi']:.3f} below best ({best_stoi:.3f})"
        )
    if (
        candidate["snr_db"] is not None
        and not np.isinf(candidate["snr_db"])
        and candidate["snr_db"] < min_snr
    ):
        reasons.append(f"SNR {candidate['snr_db']:.1f} dB < {min_snr:.1f} dB")
    if (
        check_lsd
        and best_lsd is not None
        and candidate.get("lsd_db") is not None
        and candidate["lsd_db"] - best_lsd > MAX_LSD_DEGRADATION_DB
    ):
        reasons.append(
            f"LSD +{candidate['lsd_db'] - best_lsd:.1f} dB above best ({best_lsd:.1f} dB)"
        )
    return reasons


def is_candidate_quality_acceptable(
    candidate,
    best_stoi,
    best_lsd=None,
    apply_relative_tolerance=True,
    quality_mode="high_quality",
):
    """Apply validated multi-metric speech-quality and playback checks."""
    return (
        candidate.get("playback_valid", True)
        and candidate["stoi"] is not None
        and len(
            candidate_rejection_reasons(
                candidate,
                best_stoi,
                best_lsd=best_lsd,
                apply_relative_tolerance=apply_relative_tolerance,
                quality_mode=quality_mode,
            )
        )
        == 0
    )


def build_opus_candidate_specs(
    sample_rate,
    channels,
    max_bitrate_kbps,
    is_low_bitrate_source=False,
    source_bitrate_bps=None,
    is_opus_source=False,
):
    """Build speech-optimized Opus test configs for the input characteristics."""
    native_rate = opus_sample_rate(sample_rate)
    wideband_rate = min(native_rate, WIDEBAND_SPEECH_RATE)
    specs = []

    if channels == 1 and is_low_bitrate_source:
        # Avoid pointless re-encodes above the source bitrate for already-efficient Opus.
        per_ch_bps = (source_bitrate_bps / channels) if source_bitrate_bps else None
        if is_opus_source and per_ch_bps is not None and per_ch_bps <= 12_500:
            candidate_rates = (6, 8, 10)
        else:
            candidate_rates = LOW_BITRATE_CANDIDATE_KBPS
        for br in candidate_rates:
            if br > max_bitrate_kbps:
                continue
            target_sr = wideband_rate if br <= 12 else native_rate
            specs.append((br, "audio", target_sr, OPUS_FRAME_DURATION_MS, True))
            if br in (8, 10):
                specs.append((br, "voip", wideband_rate, OPUS_FRAME_DURATION_MS, True))
                if native_rate > wideband_rate:
                    specs.append((br, "audio", native_rate, OPUS_FRAME_DURATION_MS, True))
    elif channels == 1:
        for br in MONO_OPUS_BITRATES_KBPS:
            if br > max_bitrate_kbps:
                continue
            target_sr = wideband_rate if br <= 12 else native_rate
            specs.append((br, "audio", target_sr, OPUS_FRAME_DURATION_MS, True))
    else:
        for br in STEREO_OPUS_BITRATES_KBPS:
            if br > max_bitrate_kbps:
                continue
            specs.append((br, "audio", native_rate, OPUS_FRAME_DURATION_MS, True))

    return specs


def encode_best_opus(
    audio,
    sample_rate,
    original_size,
    max_bitrate_kbps,
    is_low_bitrate_source=False,
    source_bitrate_bps=None,
    is_opus_source=False,
):
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    expected_duration = len(audio) / sample_rate if sample_rate else 0.0
    specs = build_opus_candidate_specs(
        sample_rate,
        channels,
        max_bitrate_kbps,
        is_low_bitrate_source=is_low_bitrate_source,
        source_bitrate_bps=source_bitrate_bps,
        is_opus_source=is_opus_source,
    )
    if not specs:
        raise ValueError("The maximum Opus bitrate is below the available speech settings.")

    apply_relative_tolerance = not is_low_bitrate_source

    def evaluate(br, app_mode, target_sr, fd_ms, use_dtx):
        encoded, actual_sr = encode_opus(
            audio,
            sample_rate,
            br,
            application=app_mode,
            frame_duration_ms=fd_ms,
            page_duration_us=OPUS_OGG_PAGE_DURATION_US,
            target_sample_rate=target_sr,
            dtx=use_dtx,
        )
        stoi_score, estoi_score, snr_db, lsd_db, lag_samples, duration, quality_note = (
            compare_audio_quality(audio, sample_rate, encoded)
        )
        actual_bitrate_bps = (len(encoded) * 8 / duration) if duration > 0 else None
        candidate = {
            "bitrate": br,
            "actual_bitrate_bps": actual_bitrate_bps,
            "application": app_mode,
            "sample_rate": actual_sr,
            "frame_duration_ms": fd_ms,
            "dtx": use_dtx,
            "audio": encoded,
            "size": len(encoded),
            "stoi": stoi_score,
            "estoi": estoi_score,
            "snr_db": snr_db,
            "lsd_db": lsd_db,
            "lag_samples": lag_samples,
            "duration": duration,
            "quality_note": quality_note,
        }
        candidate["playback_valid"] = is_candidate_playback_valid(
            candidate, expected_duration
        )
        return candidate

    candidates = [evaluate(*spec) for spec in specs]
    scored = [c for c in candidates if c["stoi"] is not None]
    best_stoi = max((c["stoi"] for c in scored), default=None)
    lsd_vals = [c["lsd_db"] for c in scored if c.get("lsd_db") is not None]
    best_lsd = min(lsd_vals, default=None)

    def find_valid(pool, best_val, best_l, mode):
        return [
            c
            for c in pool
            if is_candidate_quality_acceptable(
                c,
                best_val,
                best_lsd=best_l,
                apply_relative_tolerance=apply_relative_tolerance,
                quality_mode=mode,
            )
        ]

    hq_candidates = find_valid(scored, best_stoi, best_lsd, "high_quality") if scored else []
    hq_smaller = [c for c in hq_candidates if c["size"] < original_size]

    # If no 60 ms candidate met High Quality Mode and is smaller, also probe a
    # 20 ms fallback at the top rate to check if shorter framing helps this clip.
    if scored and not hq_smaller:
        top_rate = max(spec[0] for spec in specs)
        native_rate = opus_sample_rate(sample_rate)
        alt = evaluate(top_rate, "audio", native_rate, 20, False)
        candidates.append(alt)
        if alt["stoi"] is not None:
            scored.append(alt)
            best_stoi = max(c["stoi"] for c in scored)
            lsd_vals = [c["lsd_db"] for c in scored if c.get("lsd_db") is not None]
            best_lsd = min(lsd_vals, default=None)
            hq_candidates = find_valid(scored, best_stoi, best_lsd, "high_quality")
            hq_smaller = [c for c in hq_candidates if c["size"] < original_size]

    balanced_candidates = find_valid(scored, best_stoi, best_lsd, "balanced") if scored else []
    balanced_smaller = [c for c in balanced_candidates if c["size"] < original_size]

    # Record honest pass/reject status across High Quality and Balanced modes.
    for c in candidates:
        hq_reasons = candidate_rejection_reasons(
            c, best_stoi, best_lsd=best_lsd, apply_relative_tolerance=apply_relative_tolerance, quality_mode="high_quality"
        )
        bal_reasons = candidate_rejection_reasons(
            c, best_stoi, best_lsd=best_lsd, apply_relative_tolerance=False, quality_mode="balanced"
        )
        c["hq_accepted"] = len(hq_reasons) == 0 and c["size"] < original_size
        c["balanced_accepted"] = len(bal_reasons) == 0 and c["size"] < original_size
        if c["hq_accepted"]:
            c["status"] = "High Quality (Accepted)"
        elif c["balanced_accepted"]:
            c["status"] = "Balanced (Accepted)"
        elif c["size"] >= original_size:
            c["status"] = "Not smaller than original"
        else:
            c["status"] = "; ".join(bal_reasons)

    quality_tier = None
    if hq_smaller:
        selected = min(hq_smaller, key=lambda c: (c["size"], -(c["stoi"] or 0.0)))
        quality_tier = "high_quality"
    elif balanced_smaller:
        # In Balanced Mode prefer the smallest valid candidate that stays within
        # the wideband LSD window when one is available, avoiding unnecessary 4 kHz cutoffs.
        selected = min(balanced_smaller, key=lambda c: (c["size"], -(c["stoi"] or 0.0)))
        quality_tier = "balanced"
    elif scored:
        selected = max(
            scored,
            key=lambda c: (
                c["stoi"],
                c["estoi"] if c["estoi"] is not None else -1.0,
                c["snr_db"] if c["snr_db"] is not None else -999.0,
            ),
        )
    else:
        selected = max(candidates, key=lambda c: (c["bitrate"], -c["size"]))

    compressed = quality_tier is not None
    quality_note = selected["quality_note"]
    if scored and not compressed:
        reasons = candidate_rejection_reasons(
            selected, best_stoi, best_lsd=best_lsd, apply_relative_tolerance=False, quality_mode="balanced"
        )
        if selected["size"] >= original_size:
            reasons.append("best tested candidate was not smaller than original")
        quality_note = ", ".join(reasons) or "no smaller candidate met Balanced Mode quality criteria"

    return {
        **selected,
        "quality_tier": quality_tier,
        "tested": [
            {
                "bitrate": c["bitrate"],
                "actual_bitrate_bps": c["actual_bitrate_bps"],
                "application": c["application"],
                "sample_rate": c["sample_rate"],
                "frame_duration_ms": c["frame_duration_ms"],
                "dtx": c["dtx"],
                "size": c["size"],
                "stoi": c["stoi"],
                "estoi": c["estoi"],
                "snr_db": c["snr_db"],
                "lsd_db": c["lsd_db"],
                "lag_samples": c["lag_samples"],
                "duration": c["duration"],
                "playback_valid": c["playback_valid"],
                "hq_accepted": c["hq_accepted"],
                "balanced_accepted": c["balanced_accepted"],
                "status": c["status"],
            }
            for c in candidates
        ],
        "compressed": compressed,
        "size_reduced": selected["size"] < original_size,
        "quality_acceptable": compressed,
        "quality_checked": selected["stoi"] is not None,
        "quality_note": quality_note,
        "relative_tolerance_applied": apply_relative_tolerance,
    }


def decode_opus_preview(encoded_audio, channels):
    ffmpeg_path = find_ffmpeg()
    if ffmpeg_path is None:
        raise RuntimeError("FFmpeg is required to prepare the audio preview.")

    result = subprocess.run(
        [
            ffmpeg_path,
            "-v", "error",
            "-i", "pipe:0",
            "-ac", str(channels),
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            "-f", "wav",
            "pipe:1",
        ],
        input=encoded_audio,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=AUDIO_PROCESS_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or "The encoded audio could not be decoded for playback.")
    return result.stdout


def compress_uploaded_audio(file_bytes, file_name, file_mime=None, include_previews=False):
    """Run: Original -> Analysis -> Noise Reduction -> Speech Detection ->
    Intelligent Silence Removal -> Speech-Optimized Opus Encoding -> Verification.
    """
    audio, sample_rate = read_uploaded_audio(file_bytes, file_name)
    if audio.ndim not in (1, 2):
        raise ValueError("Unsupported channel count; only mono or stereo audio is supported.")
    if len(audio) == 0:
        raise ValueError("The uploaded audio file is empty.")

    _, original_duration, _, _ = analyse_audio(audio, sample_rate)
    source_channels = 1 if audio.ndim == 1 else audio.shape[1]
    source_info = inspect_source_audio(
        file_bytes,
        file_name,
        sample_rate,
        source_channels,
        original_duration,
    )
    original_size = len(file_bytes)

    # Step 1: Adaptive background noise reduction (only when measurable noise exists).
    enhanced_audio, nr_stats = reduce_background_noise(audio, sample_rate)

    # Step 2: Speech detection (multi-feature VAD) & physical silence removal on the
    # denoised signal so background fan/hiss noise doesn't mask long silent pauses.
    if TRIM_SILENCE:
        processed, intervals = speech_aware_silence_trim(
            enhanced_audio,
            sample_rate,
            max_natural_pause_ms=MAX_NATURAL_PAUSE_MS,
            target_pause_ms=TARGET_TRIMMED_PAUSE_MS,
            outer_pad_ms=OUTER_SILENCE_PAD_MS,
            crossfade_ms=BOUNDARY_CROSSFADE_MS,
        )
    else:
        processed = enhanced_audio.copy()
        intervals = np.array([[0, len(enhanced_audio)]])

    trimmed_duration = len(processed) / sample_rate if sample_rate else 0.0
    seconds_removed = max(0.0, original_duration - trimmed_duration)
    trimmed_ratio = (
        seconds_removed / original_duration if original_duration > 0 else 0.0
    )

    remux_result = remux_strip_overhead(file_bytes, file_name, source_info)
    encoding_audio, channel_mode = prepare_audio_for_opus(processed)
    max_bitrate = (
        MAX_OPUS_BITRATE_KBPS
        if encoding_audio.ndim == 1
        else MAX_STEREO_OPUS_BITRATE_KBPS
    )
    encoding_result = encode_best_opus(
        encoding_audio,
        sample_rate,
        original_size,
        max_bitrate,
        is_low_bitrate_source=source_info["highly_compressed"],
        source_bitrate_bps=source_info["effective_bitrate_bps"],
        is_opus_source=source_info["is_opus"],
    )
    output_channels = 1 if encoding_audio.ndim == 1 else encoding_audio.shape[1]

    # Prefer lossless remux only when no audio enhancement (NR or meaningful silence trim)
    # was applied and stream copy beats or matches the valid Opus output.
    enhancement_applied = nr_stats["applied"] or seconds_removed >= 0.25
    if remux_result is not None and (
        (not enhancement_applied and remux_result["size"] <= encoding_result["size"])
        or not encoding_result["compressed"]
    ):
        verified_out = verify_encoded_output(remux_result["audio"], source_channels)
        actual_out_duration = verified_out["duration"]
        orig_sha = hashlib.sha256(file_bytes).hexdigest()
        result = {
            "mode": "lossless_remux",
            "audio": remux_result["audio"],
            "processed": audio,
            "sample_rate": sample_rate,
            "duration": actual_out_duration,
            "original_duration": original_duration,
            "size": remux_result["size"],
            "original_size": original_size,
            "original_sha256": orig_sha,
            "output_sha256": verified_out["sha256"],
            "output_codec": verified_out["codec_name"],
            "interval_count": len(intervals),
            "trimmed": False,
            "trimmed_ratio": 0.0,
            "seconds_removed": 0.0,
            "noise_reduction": nr_stats,
            "format": remux_result["format"],
            "mime": remux_result["mime"],
            "extension": remux_result["extension"],
            "success": True,
            "size_reduced": True,
            "quality_acceptable": True,
            "quality_tier": "lossless",
            "bitrate": None,
            "actual_bitrate_bps": (
                remux_result["size"] * 8 / actual_out_duration
                if actual_out_duration > 0
                else None
            ),
            "application": "copy",
            "output_sample_rate": verified_out["sample_rate"] or sample_rate,
            "frame_duration_ms": None,
            "tested": encoding_result["tested"],
            "stoi": None,
            "estoi": None,
            "snr_db": None,
            "lsd_db": None,
            "lag_samples": 0,
            "quality_checked": False,
            "quality_note": "lossless stream copy — zero audio re-encoding",
            "channel_mode": "stereo" if source_channels == 2 else "mono",
            "source_info": source_info,
            "decision_reason": (
                "Losslessly stripping metadata/container overhead removed "
                f"{format_bytes(remux_result['saved_bytes'])} with zero quality loss."
            ),
        }
        if include_previews:
            result["preview"] = decode_opus_preview(remux_result["audio"], source_channels)
        return result

    if encoding_result["compressed"]:
        output_bytes = encoding_result["audio"]
        # Independently verify the generated Opus file bytes (codec, duration, SHA-256).
        verified_out = verify_encoded_output(output_bytes, output_channels)
        orig_sha = hashlib.sha256(file_bytes).hexdigest()
        actual_out_duration = verified_out["duration"]
        actual_seconds_removed = max(0.0, original_duration - actual_out_duration)
        actual_trimmed_ratio = (
            actual_seconds_removed / original_duration if original_duration > 0 else 0.0
        )
        result = {
            "mode": "opus_encoded",
            "audio": output_bytes,
            "processed": processed,
            "sample_rate": sample_rate,
            "duration": actual_out_duration,
            "original_duration": original_duration,
            "size": encoding_result["size"],
            "original_size": original_size,
            "original_sha256": orig_sha,
            "output_sha256": verified_out["sha256"],
            "output_codec": verified_out["codec_name"],
            "interval_count": len(intervals),
            "trimmed": TRIM_SILENCE and actual_seconds_removed >= 0.1,
            "trimmed_ratio": actual_trimmed_ratio,
            "seconds_removed": actual_seconds_removed,
            "noise_reduction": nr_stats,
            "format": "Opus",
            "mime": "audio/ogg",
            "extension": ".opus",
            "success": True,
            "size_reduced": True,
            "quality_acceptable": True,
            "quality_tier": encoding_result["quality_tier"],
            "bitrate": encoding_result["bitrate"],
            "actual_bitrate_bps": (
                encoding_result["size"] * 8 / actual_out_duration
                if actual_out_duration > 0
                else encoding_result["actual_bitrate_bps"]
            ),
            "application": encoding_result["application"],
            "output_sample_rate": verified_out["sample_rate"] or encoding_result["sample_rate"],
            "frame_duration_ms": encoding_result["frame_duration_ms"],
            "dtx": encoding_result["dtx"],
            "tested": encoding_result["tested"],
            "stoi": encoding_result["stoi"],
            "estoi": encoding_result["estoi"],
            "snr_db": encoding_result["snr_db"],
            "lsd_db": encoding_result.get("lsd_db"),
            "lag_samples": encoding_result.get("lag_samples", 0),
            "quality_checked": True,
            "quality_note": encoding_result["quality_note"],
            "channel_mode": channel_mode,
            "source_info": source_info,
            "decision_reason": source_info["efficiency_reason"],
        }
        if include_previews:
            result["preview"] = decode_opus_preview(output_bytes, output_channels)
        return result

    outcome_mode = (
        "preserved_efficient" if source_info["highly_compressed"] else "not_compressed"
    )
    if outcome_mode == "preserved_efficient":
        reason = (
            f"Source is already efficiently compressed ({source_info['codec_name'].upper()} at "
            f"{format_bitrate(source_info['effective_bitrate_bps'])}). "
            f"Tested {len(encoding_result['tested'])} lower-bitrate configuration(s); further "
            f"lossy compression was skipped because no smaller output met quality checks "
            f"({encoding_result['quality_note']})."
        )
    else:
        reason = (
            f"Tested {len(encoding_result['tested'])} speech-optimized Opus configuration(s) "
            "and lossless container remuxing. No smaller output passed High Quality or Balanced "
            f"Mode speech-quality checks ({encoding_result['quality_note']})."
        )

    result = {
        "mode": outcome_mode,
        "audio": file_bytes,
        "processed": audio,
        "sample_rate": sample_rate,
        "duration": original_duration,
        "size": original_size,
        "original_size": original_size,
        "interval_count": len(intervals),
        "trimmed": False,
        "trimmed_ratio": 0.0,
        "seconds_removed": 0.0,
        "noise_reduction": nr_stats,
        "format": f"Original ({source_info['codec_name'].upper()})",
        "mime": file_mime or "application/octet-stream",
        "extension": Path(file_name).suffix or ".audio",
        "success": False,
        "size_reduced": False,
        "quality_acceptable": False,
        "quality_tier": None,
        "bitrate": encoding_result["bitrate"],
        "actual_bitrate_bps": source_info["effective_bitrate_bps"],
        "application": encoding_result["application"],
        "output_sample_rate": encoding_result["sample_rate"],
        "frame_duration_ms": encoding_result["frame_duration_ms"],
        "tested": encoding_result["tested"],
        "stoi": encoding_result["stoi"],
        "estoi": encoding_result["estoi"],
        "snr_db": encoding_result["snr_db"],
        "lsd_db": encoding_result.get("lsd_db"),
        "lag_samples": encoding_result.get("lag_samples", 0),
        "quality_checked": encoding_result["quality_checked"],
        "quality_note": encoding_result["quality_note"],
        "opus_candidate_audio": encoding_result["audio"],
        "opus_candidate_size": encoding_result["size"],
        "channel_mode": channel_mode,
        "source_info": source_info,
        "decision_reason": reason,
    }
    if include_previews:
        result["preview"] = decode_audio_preview(audio, sample_rate)
        result["opus_candidate_preview"] = decode_opus_preview(
            encoding_result["audio"], output_channels
        )
    return result


uploaded = st.file_uploader(
    "Browse files or drop an audio file here",
    type=SUPPORTED_AUDIO_TYPES,
)

if uploaded is not None:
    try:
        if uploaded.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            st.error(f"Choose an audio file smaller than {MAX_UPLOAD_SIZE_MB} MB.")
            st.stop()
        file_bytes = uploaded.getvalue()
        upload_key = hashlib.sha256(uploaded.name.encode("utf-8") + file_bytes).hexdigest()
        if st.session_state.get("upload_key") != upload_key:
            st.session_state["upload_key"] = upload_key
            st.session_state.pop("result", None)
        audio, sample_rate = read_uploaded_audio(file_bytes, uploaded.name)
        if audio.ndim not in (1, 2):
            st.error("This audio format is not supported. Please upload a mono or stereo audio file.")
            st.stop()
        if len(audio) == 0:
            st.error("The uploaded audio file is empty.")
            st.stop()

        mono, original_duration, rms, peak = analyse_audio(audio, sample_rate)
        source_channels = 1 if audio.ndim == 1 else audio.shape[1]
        source_info = inspect_source_audio(
            file_bytes,
            uploaded.name,
            sample_rate,
            source_channels,
            original_duration,
        )
        input_preview = decode_audio_preview(audio, sample_rate)

        st.markdown(
            f'<h2 class="section-heading">Original recording</h2>'
            f'<p class="section-copy file-name">{html.escape(uploaded.name)}</p>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.audio(input_preview, format="audio/wav")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Original File Size", format_bytes(len(file_bytes)))
            c2.metric("Duration", f"{original_duration:.1f} sec")
            c3.metric("Sample rate", f"{sample_rate:,} Hz")
            c4.metric("Channels", "Stereo" if audio.ndim == 2 else "Mono")
            overhead_parts = []
            if source_info["has_attached_media"]:
                overhead_parts.append("embedded media/cover art detected")
            if source_info["tag_count"] > 0:
                overhead_parts.append(
                    f"{source_info['tag_count']} metadata tag(s) (~{format_bytes(source_info['tag_bytes'])})"
                )
            overhead_note = (
                f" · Overhead: {', '.join(overhead_parts)}." if overhead_parts else ""
            )
            st.caption(
                f"Codec: {source_info['codec_name'].upper()} ({source_info['format_name']}) · "
                f"Effective bitrate: {format_bitrate(source_info['effective_bitrate_bps'])} · "
                f"Efficiency: {source_info['efficiency_label']}.{overhead_note}"
            )

        with st.expander("View original waveform"):
            st.line_chart(mono[::max(1, len(mono)//5000)])

        if st.button("✨ Compress speech audio", type="primary", use_container_width=True):
            with st.spinner("Analysing speech and evaluating compression options..."):
                st.session_state["result"] = compress_uploaded_audio(
                    file_bytes,
                    uploaded.name,
                    file_mime=uploaded.type,
                    include_previews=True,
                )

        result = st.session_state.get("result")
        if result:
            st.markdown(
                '<h2 class="section-heading">Compression results</h2>'
                '<p class="section-copy">Actual source and encoded file sizes.</p>',
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                mode = result.get("mode", "opus_encoded")
                saved_pct = (
                    (result["original_size"] - result["size"]) / result["original_size"] * 100.0
                    if result["original_size"] > 0
                    else 0.0
                )
                orig_dur = result.get(
                    "original_duration",
                    result.get("source_info", {}).get("duration", result["duration"]),
                )
                sil_removed = max(0.0, orig_dur - result["duration"])

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Original File Size", format_bytes(result["original_size"]))
                r2.metric("New File Size", format_bytes(result["size"]))
                r3.metric("Compression", f"{saved_pct:.1f}%" if saved_pct > 0 else "0.0%")
                r4.metric("Audio format", result["format"])

                d1, d2, d3 = st.columns(3)
                d1.metric("Original Duration", f"{orig_dur:.1f} sec")
                d2.metric("Processed Duration", f"{result['duration']:.1f} sec")
                d3.metric("Silence Removed", f"{sil_removed:.1f} sec")

                if mode == "preserved_efficient":
                    st.info(
                        "Original preserved — already efficiently compressed. "
                        "Further lossy re-encoding would cause unacceptable quality loss."
                    )
                    st.caption(
                        f"{result['decision_reason']} "
                        f"Detected {result['interval_count']} active audio region(s)."
                    )
                elif mode == "not_compressed":
                    st.warning(
                        "Compression not achieved — original preserved unchanged. "
                        "No smaller tested output maintained the required speech quality."
                    )
                    st.caption(
                        f"{result['decision_reason']} "
                        f"Detected {result['interval_count']} active audio region(s)."
                    )
                elif mode == "lossless_remux":
                    st.success(
                        f"Successful compression (lossless · {saved_pct:.1f}% smaller) · "
                        "metadata/container overhead stripped with zero audio re-encoding."
                    )
                    st.caption(
                        f"{result['decision_reason']} "
                        f"Detected {result['interval_count']} active audio region(s)."
                    )
                else:
                    tier = result.get("quality_tier", "high_quality")
                    tier_label = (
                        "High Quality Mode"
                        if tier == "high_quality"
                        else "Balanced Compression Mode"
                    )
                    estoi_text = (
                        f", ESTOI {result['estoi']:.3f}"
                        if result.get("estoi") is not None
                        else ""
                    )
                    lsd_text = (
                        f", LSD {result['lsd_db']:.1f} dB"
                        if result.get("lsd_db") is not None
                        else ""
                    )
                    dtx_text = ", DTX" if result.get("dtx") else ""
                    sr_khz = (
                        f"{result['output_sample_rate'] // 1000} kHz"
                        if result.get("output_sample_rate")
                        else ""
                    )
                    summary_msg = (
                        f"Successful compression ({saved_pct:.1f}% smaller · {tier_label}) · "
                        f"{result['channel_mode']} Opus {result['bitrate']} kbps "
                        f"(actual {format_bitrate(result.get('actual_bitrate_bps'))}, "
                        f"{result.get('application', 'audio')} mode, {sr_khz}, "
                        f"{result.get('frame_duration_ms', OPUS_FRAME_DURATION_MS)} ms{dtx_text})"
                    )
                    if tier == "high_quality":
                        st.success(summary_msg)
                    else:
                        st.info(
                            f"{summary_msg}. Note: Balanced Mode allows a measured quality "
                            "trade-off and is not identical to the original."
                        )
                    min_stoi = MIN_ACCEPTABLE_STOI if tier == "high_quality" else BALANCED_MIN_STOI
                    min_estoi = MIN_ACCEPTABLE_ESTOI if tier == "high_quality" else BALANCED_MIN_ESTOI
                    min_snr = MIN_ACCEPTABLE_SNR_DB if tier == "high_quality" else BALANCED_MIN_SNR_DB
                    snr_summary = (
                        " Aligned active-speech SNR is unbounded (zero measured residual)."
                        if result["snr_db"] is not None and np.isinf(result["snr_db"])
                        else (
                            f" Aligned active-speech SNR: {result['snr_db']:.1f} dB "
                            f"(min {min_snr:.1f} dB; lag {result.get('lag_samples', 0)} smp)."
                            if result["snr_db"] is not None
                            else ""
                        )
                    )
                    nr = result.get("noise_reduction") or {}
                    nr_summary = (
                        f" Noise reduction: −{nr['noise_reduction_db']:.1f} dB floor"
                        + (
                            f" ({int(nr['hum_freq_hz'])} Hz hum notch)"
                            if nr.get("hum_freq_hz") is not None
                            else ""
                        )
                        + "."
                        if nr.get("applied")
                        else " Noise reduction: not needed (clean signal)."
                    )
                    sil_removed = result.get("seconds_removed", 0.0)
                    sil_summary = (
                        f" Silence trimmed: {sil_removed:.1f} sec removed ({result['interval_count']} speech region(s))."
                        if sil_removed >= 0.05
                        else f" Detected {result['interval_count']} active audio region(s)."
                    )
                    st.caption(
                        f"Verified decoded Opus STOI: {result['stoi']:.3f}{estoi_text}{lsd_text} "
                        f"({tier_label}: min STOI {min_stoi:.3f}, min ESTOI {min_estoi:.3f})."
                        f"{snr_summary}{nr_summary}{sil_summary}"
                    )

                if result.get("tested"):
                    with st.expander("View all tested encoding configurations"):
                        rows = []
                        for c in result["tested"]:
                            delta = (
                                (c["size"] - result["original_size"])
                                / result["original_size"]
                                * 100.0
                                if result["original_size"] > 0
                                else 0.0
                            )
                            rows.append(
                                {
                                    "Target": f"{c['bitrate']} kbps",
                                    "Mode": c.get("application", "audio"),
                                    "Rate": f"{c.get('sample_rate', 0) // 1000} kHz",
                                    "Frame": f"{c.get('frame_duration_ms', OPUS_FRAME_DURATION_MS)} ms",
                                    "DTX": "On" if c.get("dtx") else "Off",
                                    "Size": format_bytes(c["size"]),
                                    "Actual": format_bitrate(c.get("actual_bitrate_bps")),
                                    "vs Orig": f"{delta:+.1f}%",
                                    "STOI": f"{c['stoi']:.3f}" if c["stoi"] is not None else "n/a",
                                    "ESTOI": f"{c['estoi']:.3f}" if c.get("estoi") is not None else "n/a",
                                    "SNR": (
                                        f"{c['snr_db']:.1f} dB"
                                        if c.get("snr_db") is not None and np.isfinite(c["snr_db"])
                                        else "n/a"
                                    ),
                                    "LSD": (
                                        f"{c['lsd_db']:.1f} dB"
                                        if c.get("lsd_db") is not None
                                        else "n/a"
                                    ),
                                    "Status": c.get("status", ""),
                                }
                            )
                        st.dataframe(rows, use_container_width=True, hide_index=True)

                st.markdown('<h3 class="section-heading">Listen to the result</h3>', unsafe_allow_html=True)
                st.audio(result["preview"], format="audio/wav")
                if mode == "lossless_remux":
                    st.download_button(
                        f"Download optimized {result['format']}",
                        data=result["audio"],
                        file_name=f"{Path(uploaded.name).stem}_optimized{result['extension']}",
                        mime=result["mime"],
                        use_container_width=True,
                        key="download-lossless-optimized",
                    )
                elif mode == "opus_encoded":
                    st.download_button(
                        f"Download compressed {result['format']}",
                        data=result["audio"],
                        file_name=f"{Path(uploaded.name).stem}_speech_compressed{result['extension']}",
                        mime=result["mime"],
                        use_container_width=True,
                        key="download-compressed-opus",
                    )
                else:
                    st.info(
                        "Recommended download: keep the original; no smaller tested candidate "
                        "met the speech-quality and playback checks."
                    )
                    original_column, opus_column = st.columns(2)
                    with original_column:
                        st.download_button(
                            "Download original (recommended)",
                            data=file_bytes,
                            file_name=uploaded.name,
                            mime=uploaded.type or "application/octet-stream",
                            use_container_width=True,
                            key="download-original-recommended",
                        )
                    with opus_column:
                        st.download_button(
                            "Download best tested Opus (not recommended)",
                            data=result.get("opus_candidate_audio", result["audio"]),
                            file_name=f"{Path(uploaded.name).stem}_speech_test.opus",
                            mime="audio/ogg",
                            use_container_width=True,
                            key="download-opus-output",
                        )

            with st.expander("View processed waveform"):
                st.line_chart(result["processed"].mean(axis=1)[::max(1, len(result["processed"])//5000)]
                              if result["processed"].ndim == 2
                              else result["processed"][::max(1, len(result["processed"])//5000)])

            if result.get("trimmed"):
                st.warning(
                    "Compare the original and processed audio before sharing. Silence reduction "
                    "can mistake quiet speech for silence; keep the original if anything sounds clipped."
                )

    except subprocess.TimeoutExpired:
        logger.exception("Audio processing timed out")
        st.error(
            f"Audio processing exceeded the {AUDIO_PROCESS_TIMEOUT_SECONDS // 60}-minute limit. "
            "Try a shorter recording."
        )
    except Exception:
        logger.exception("Audio processing failed")
        st.error(
            "Could not process this audio file. Check that it is a supported, "
            "unencrypted recording and try again."
        )
else:
    st.markdown(
        """
        <div id="workflow"></div>
        <h2 class="section-heading">A simple speech-first workflow</h2>
        <p class="section-copy">A few steps from original recording to a ready-to-share audio file.</p>
        """
        ,
        unsafe_allow_html=True,
    )

    workflow = st.columns(3)
    workflow[0].markdown(
        '<div class="workflow-card"><div class="workflow-icon">01</div>'
        '<strong>Upload audio</strong><span>Drop in a WAV, MP3, M4A, or another supported recording.</span></div>',
        unsafe_allow_html=True,
    )
    workflow[1].markdown(
        '<div class="workflow-card"><div class="workflow-icon">02</div>'
        '<strong>Speech-aware processing</strong><span>Trim long pauses and choose quality-first mono or stereo Opus.</span></div>',
        unsafe_allow_html=True,
    )
    workflow[2].markdown(
        '<div class="workflow-card"><div class="workflow-icon">03</div>'
        '<strong>Compare and download</strong><span>Review actual file sizes, listen, and download the result.</span></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="site-footer">ClearVoice Studio · Speech-first audio compression · '
    'Built with Librosa, FFmpeg, NumPy, SoundFile, STOI, and Streamlit</div>',
    unsafe_allow_html=True,
)
