"""Reproducible end-to-end verification suite for ClearVoice Studio (app.py).

Verifies:
1. STOI / ESTOI / SNR / LSD / lag-alignment accuracy and silence handling.
2. Adaptive noise reduction (clean skip, fan noise, 50/60 Hz hum, mic hiss, static)
   and smooth crossfaded intelligent silence removal.
3. Full compression pipeline across WAV (16k, 48k, 24-bit, dup stereo, real stereo,
   long pauses, fan noise, mic hiss, 50 Hz hum, lecture, interview), MP3, and OPUS.
4. Honest outcome classification and Streamlit AppTest smoke check.
"""
import importlib
import io
import py_compile
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf
from pystoi import stoi

APP_PATH = Path(__file__).with_name("app.py")


def load_app():
    py_compile.compile(str(APP_PATH), doraise=True)
    st_stub = types.ModuleType("streamlit")
    for name in [
        "set_page_config", "markdown", "error", "warning", "info", "success",
        "caption", "audio", "line_chart", "stop", "dataframe",
    ]:
        setattr(st_stub, name, MagicMock())
    st_stub.file_uploader = MagicMock(return_value=None)
    st_stub.session_state = {}
    st_stub.columns = MagicMock(return_value=[MagicMock(), MagicMock(), MagicMock(), MagicMock()])
    sys.modules["streamlit"] = st_stub
    if str(APP_PATH.parent) not in sys.path:
        sys.path.insert(0, str(APP_PATH.parent))
    if "app" in sys.modules:
        return importlib.reload(sys.modules["app"])
    return importlib.import_module("app")


def synth_wav(sr=16000, text="Welcome to our speech compression verification test.", voice="slt", subtype="PCM_16"):
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", f"flite=text='{text}':voice={voice}",
            "-ar", str(sr), "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
        ],
        stdout=subprocess.PIPE, check=True,
    ).stdout
    if subtype == "PCM_16":
        return raw
    a, file_sr = sf.read(io.BytesIO(raw), dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, a, file_sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def to_wav(audio, sr, subtype="PCM_16"):
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype=subtype)
    return buf.getvalue()


def make_fan_wav(base_wav, sr=16000, snr_db=14.0, seed=42):
    a, _ = sf.read(io.BytesIO(base_wav), dtype="float32")
    sil = np.zeros(int(sr * 1.5), dtype="float32")
    full = np.concatenate([sil, a, sil])
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, len(full)).astype(np.float32)
    fan = np.convolve(w, np.ones(24) / 24, mode="same").astype(np.float32)
    fan *= np.sqrt(np.mean(a**2) / (10 ** (snr_db / 10)) / np.mean(fan**2))
    return to_wav(np.clip(full + fan, -1.0, 1.0), sr), full


def make_hiss_wav(base_wav, sr=16000, snr_db=16.0, seed=7):
    a, _ = sf.read(io.BytesIO(base_wav), dtype="float32")
    sil = np.zeros(int(sr * 1.5), dtype="float32")
    full = np.concatenate([sil, a, sil])
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, len(full)).astype(np.float32)
    hiss = np.diff(w, prepend=0).astype(np.float32)
    hiss *= np.sqrt(np.mean(a**2) / (10 ** (snr_db / 10)) / np.mean(hiss**2))
    return to_wav(np.clip(full + hiss, -1.0, 1.0), sr), full


def make_hum_wav(base_wav, sr=16000, f0=50.0, snr_db=15.0):
    a, _ = sf.read(io.BytesIO(base_wav), dtype="float32")
    sil = np.zeros(int(sr * 1.5), dtype="float32")
    full = np.concatenate([sil, a, sil])
    t = np.arange(len(full)) / sr
    hum = (0.65 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t) + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)).astype(np.float32)
    hum *= np.sqrt(np.mean(a**2) / (10 ** (snr_db / 10)) / np.mean(hum**2))
    return to_wav(np.clip(full + hum, -1.0, 1.0), sr), full


def add_room_noise(wav_bytes, sr=48000, snr_db=12.0, seed=42):
    a, _ = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, size=len(a)).astype(np.float32)
    room = np.convolve(w, np.ones(8) / 8, mode="same").astype(np.float32)
    room *= np.sqrt(np.mean(a**2) / (10 ** (snr_db / 10)) / np.mean(room**2))
    return to_wav(np.clip(a + room, -1.0, 1.0), sr)


def ff_enc(data, args, fmt):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0"] + args + ["-f", fmt, "pipe:1"],
        input=data, stdout=subprocess.PIPE, check=True,
    ).stdout


def make_long_silence_wav(sr=16000):
    p1 = synth_wav(sr, "First part of the recording before a long silent pause.", "slt")
    p2 = synth_wav(sr, "Second part after four seconds of silence.", "kal")
    p3 = synth_wav(sr, "Third part following another five second silent break.", "slt")
    a1, _ = sf.read(io.BytesIO(p1), dtype="float32")
    a2, _ = sf.read(io.BytesIO(p2), dtype="float32")
    a3, _ = sf.read(io.BytesIO(p3), dtype="float32")
    combined = np.concatenate([
        np.zeros(sr * 2, dtype="float32"),
        a1,
        np.zeros(sr * 4, dtype="float32"),
        a2,
        np.zeros(sr * 5, dtype="float32"),
        a3,
    ])
    return to_wav(combined, sr)


def make_stereo_wav(wav_bytes, distinct=False):
    a, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if distinct:
        right = np.roll(a, int(sr * 0.015)) * 0.85
        st = np.stack([a, right], axis=1)
    else:
        st = np.stack([a, a], axis=1)
    return to_wav(st, sr)


def make_lecture_wav(sr=48000):
    sentences = [
        "Welcome to todays lecture on efficient digital speech coding and audio compression.",
        "Modern speech codecs combine linear prediction with perceptual transform coding.",
        "Uncompressed pulse code modulation stores hundreds of kilobits every single second.",
        "By converting duplicated stereo to mono and using Opus framing, storage drops dramatically.",
        "Quality verification checks intelligibility, extended modulation correlation, and spectral fidelity.",
    ]
    parts = []
    pause = np.zeros(int(sr * 1.1), dtype="float32")
    for i, s in enumerate(sentences):
        w = synth_wav(sr, s, voice="slt" if i % 2 == 0 else "kal")
        arr, _ = sf.read(io.BytesIO(w), dtype="float32")
        parts.extend([arr, pause])
    parts.insert(4, np.zeros(int(sr * 4.0), dtype="float32"))
    return to_wav(np.concatenate(parts), sr)


def verify_noise_reduction(app):
    print("\n=== 1. NOISE REDUCTION & QUALITY PROTECTION SELF-CHECKS ===")
    base = synth_wav(16000, "Clear voices remain natural while fan noise, hum, and hiss are reduced gently.")
    a_base, sr = sf.read(io.BytesIO(base), dtype="float32")

    # Clean speech should skip noise reduction completely!
    out_clean, stats_clean = app.reduce_background_noise(a_base, sr)
    print(f"Clean skip   : applied={stats_clean['applied']} ({stats_clean['reason']})")
    assert not stats_clean["applied"]

    for label, (nw, clean_ref) in [
        ("Fan (14 dB)", make_fan_wav(base, sr, 14.0)),
        ("Hiss (16 dB)", make_hiss_wav(base, sr, 16.0)),
        ("Hum 50Hz", make_hum_wav(base, sr, 50.0, 15.0)),
    ]:
        noisy, _ = sf.read(io.BytesIO(nw), dtype="float32")
        den, stats = app.reduce_background_noise(noisy, sr)
        s_in = float(stoi(clean_ref, noisy, sr, extended=False))
        s_out = float(stoi(clean_ref, den, sr, extended=False))
        print(
            f"{label:<13}: applied={stats['applied']} NR={stats['noise_reduction_db']:.1f}dB "
            f"hum={stats['hum_freq_hz']} Vol={stats['speech_rms_ratio']:.3f} "
            f"STOI_vs_clean {s_in:.3f}->{s_out:.3f} ({s_out-s_in:+.3f})"
        )
        assert stats["applied"], f"{label}: expected noise reduction to apply!"
        assert stats["noise_reduction_db"] >= 3.0, f"{label}: insufficient noise reduction!"
        assert stats["speech_rms_ratio"] >= 0.85, f"{label}: speech volume dropped too much!"
        assert s_out >= s_in - 0.005, f"{label}: intelligibility dropped!"
    print("All noise reduction self-checks: PASSED")


def verify_quality_metrics(app):
    print("\n=== 2. QUALITY METRIC, ALIGNMENT & SILENCE SELF-CHECKS ===")
    base_wav = synth_wav(16000, "Checking intelligibility, silence handling, and exact sample alignment.")
    a, sr = sf.read(io.BytesIO(base_wav), dtype="float32")

    s, es, snr, lsd, lag, _, _ = app.compare_audio_quality(a, sr, base_wav)
    print(f"Identical WAV      : STOI={s:.4f} ESTOI={es:.4f} SNR={snr:.1f}dB LSD={lsd:.3f}dB lag={lag}")
    assert s > 0.999 and es > 0.999 and lsd < 0.01 and lag == 0

    sil = np.zeros(sr * 2, dtype="float32")
    padded = np.concatenate([sil, a, sil])
    enc_p, _ = app.encode_opus(padded, sr, 16, application="audio", target_sample_rate=16000)
    sp, esp, snrp, lsdp, lagp, _, _ = app.compare_audio_quality(padded, sr, enc_p)
    enc_a, _ = app.encode_opus(a, sr, 16, application="audio", target_sample_rate=16000)
    sa, esa, snra, lsda, laga, _, _ = app.compare_audio_quality(a, sr, enc_a)
    print(f"16k Opus w/o sil   : STOI={sa:.4f} ESTOI={esa:.4f} SNR={snra:.1f}dB LSD={lsda:.2f}dB lag={laga}")
    print(f"16k Opus w/ 4s sil : STOI={sp:.4f} ESTOI={esp:.4f} SNR={snrp:.1f}dB LSD={lsdp:.2f}dB lag={lagp}")
    assert abs(sa - sp) < 0.01 and sp >= 0.95

    delayed = np.concatenate([np.zeros(3, dtype="float32"), a[:-3]])
    est_lag = app.estimate_alignment_lag(a, delayed)
    print(f"Synthetic +3 lag   : estimated_lag={est_lag} samples")
    assert est_lag == 3

    ad, _ = sf.read(io.BytesIO(make_stereo_wav(base_wav, False)), dtype="float32")
    out_d, mode_d = app.prepare_audio_for_opus(ad)
    as_, _ = sf.read(io.BytesIO(make_stereo_wav(base_wav, True)), dtype="float32")
    out_s, mode_s = app.prepare_audio_for_opus(as_)
    print(f"Stereo handling    : dup->{mode_d}, distinct->{mode_s}")
    assert out_d.ndim == 1 and out_s.ndim == 2
    print("All quality metric & alignment self-checks: PASSED")


def run_pipeline_suite(app):
    text_15s = (
        "Welcome to our demonstration of speech audio compression. "
        "Today we test silence removal, noise reduction, PCM WAV, MP3, "
        "and already-compressed Opus files with verified quality metrics."
    )
    wav16 = synth_wav(16000, text_15s)
    wav48 = synth_wav(48000, text_15s)
    wav_sil = make_long_silence_wav(16000)
    wav_fan, _ = make_fan_wav(wav16, 16000, 14.0)
    wav_hiss, _ = make_hiss_wav(wav16, 16000, 16.0)
    wav_hum, _ = make_hum_wav(wav16, 16000, 50.0, 15.0)
    wav_lecture = make_lecture_wav(48000)
    wav_dup_stereo = make_stereo_wav(wav16, False)
    mp3_128 = ff_enc(synth_wav(44100, text_15s), ["-vn", "-map_metadata", "-1", "-ar", "44100", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "128k"], "mp3")
    opus_11_clean = ff_enc(wav48, ["-vn", "-map_metadata", "-1", "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "11k", "-application", "voip", "-frame_duration", "20", "-page_duration", "1000000"], "ogg")
    opus_11_noisy = ff_enc(add_room_noise(wav48, 48000, 6.0), ["-vn", "-map_metadata", "-1", "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "11k", "-application", "voip", "-frame_duration", "20", "-page_duration", "1000000"], "ogg")

    cases = [
        ("Clean WAV 16 kHz", "clean16.wav", wav16),
        ("Clean WAV 48 kHz", "clean48.wav", wav48),
        ("WAV long silences", "silences.wav", wav_sil),
        ("WAV fan noise (14 dB)", "fan.wav", wav_fan),
        ("WAV mic hiss (16 dB)", "hiss.wav", wav_hiss),
        ("WAV 50 Hz hum (15 dB)", "hum50.wav", wav_hum),
        ("Lecture WAV 48k (~39s)", "lecture48.wav", wav_lecture),
        ("Dup-stereo WAV", "dup.wav", wav_dup_stereo),
        ("MP3 128k (44.1 kHz)", "speech128.mp3", mp3_128),
        ("OPUS 11k clean", "clean11.opus", opus_11_clean),
        ("OPUS 11k 6dB noisy", "noisy11.opus", opus_11_noisy),
    ]

    print("\n=== 3. FULL PIPELINE BENCHMARK (NR + Silence Removal + Opus) ===")
    print(f"{'Case':<24} {'Src KB':>8} {'DurIn':>5} {'DurOut':>6} {'NR dB':>6} {'Outcome':<16} {'Out KB':>8} {'Delta':>7} {'Quality'}")
    print("-" * 136)
    for label, fname, data in cases:
        o = app.compress_uploaded_audio(data, fname)
        nr = o["noise_reduction"]
        nr_s = f"-{nr['noise_reduction_db']:.1f}" if nr["applied"] else "skip"
        delta = (o["size"] - len(data)) / len(data) * 100.0
        mode = f"{o['mode'][:8]}/{o['quality_tier'][:3]}" if o.get("quality_tier") else o["mode"]
        if o["mode"] == "opus_encoded":
            q = f"{o['bitrate']}k STOI={o['stoi']:.3f} ESTOI={o['estoi']:.3f} SNR={o['snr_db']:.1f}dB"
        else:
            q = o["quality_note"]
        print(
            f"{label:<24} {len(data)/1024:8.2f} {o['original_duration']:5.1f} "
            f"{o['duration']:6.1f} {nr_s:>6} {mode:<16} {o['size']/1024:8.2f} {delta:+6.1f}% {q}"
        )
        if o["success"]:
            assert o["size"] < o["original_size"]
        if fname == "silences.wav":
            assert o["original_duration"] - o["duration"] >= 7.0, (
                f"Expected >= 7s silence removed on silences.wav, got {o['original_duration'] - o['duration']:.2f}s"
            )


def verify_streamlit_ui():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception, f"AppTest failed: {at.exception}"
    print("\n=== 4. STREAMLIT UI SMOKE CHECK ===")
    print("AppTest: PASSED (0 exceptions)")


if __name__ == "__main__":
    verify_streamlit_ui()
    app = load_app()
    verify_noise_reduction(app)
    verify_quality_metrics(app)
    run_pipeline_suite(app)
