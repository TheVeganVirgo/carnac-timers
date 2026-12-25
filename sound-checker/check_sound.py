"""Writes a short, timed sound report next to a video. Runs offline.

python check_sound.py video.mp4 [more videos]     write "<video>.sound.txt"
python check_sound.py --setup                     download the speech model once
"""
import os
import sys
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"
RATE = 48000      # for loudness
SPEECH_RATE = 16000
STEP = RATE // 10  # loudness is measured every 0.1 s


def clock(t):
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def decode(path, track, rate, layout):
    """Yield float32 arrays (channels, samples) of one sound track."""
    with av.open(str(path)) as box:
        out = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        for frame in box.decode(box.streams.audio[track]):
            for f in out.resample(frame):
                yield f.to_ndarray()
        for f in out.resample(None):
            yield f.to_ndarray()


# ---- loudness, measured as in ITU-R BS.1770 (the LUFS that YouTube uses)
def k_weight(freqs):
    z = np.exp(-2j * np.pi * freqs / RATE)
    shelf = (1.53512485958697 - 2.69169618940638 * z + 1.19839281085285 * z**2) / (
        1 - 1.69065929318241 * z + 0.73248077421585 * z**2)
    high = (1 - 2 * z + z**2) / (1 - 1.99004745483398 * z + 0.99007225036621 * z**2)
    return shelf * high


def powers(chunks):
    """Mean K-weighted power per 0.1 s, and the highest sample."""
    block, lead = RATE * 30, RATE  # filter 30 s at a time, with 1 s of run-up
    size = 2 ** int(np.ceil(np.log2(block + lead + RATE)))
    curve = k_weight(np.fft.rfftfreq(size, 1 / RATE))
    tail, have, wait, out, peak = np.zeros((2, lead)), 0, [], [], 0.0

    def run(x):
        nonlocal tail
        y = np.fft.irfft(np.fft.rfft(np.hstack([tail, x]), size) * curve, size)[:, lead:lead + x.shape[1]]
        tail = np.hstack([tail, x])[:, -lead:]
        n = y.shape[1] // STEP
        out.append((y[:, :n * STEP].reshape(2, n, STEP) ** 2).mean(axis=2).sum(axis=0))

    for c in chunks:
        if c.size:
            peak = max(peak, float(np.abs(c).max()))
        wait.append(c)
        have += c.shape[1]
        while have >= block:
            x = np.hstack(wait)
            run(x[:, :block])
            wait, have = [x[:, block:]], have - block
    if have >= STEP:
        run(np.hstack(wait))
    return (np.concatenate(out) if out else np.zeros(0)), peak


def lufs(p):
    return -0.691 + 10 * np.log10(np.maximum(p, 1e-12))


def smooth(p, n):
    return np.convolve(p, np.ones(n) / n, "valid") if len(p) >= n else np.array([p.mean()])


def whole_loudness(p):
    b = smooth(p, 4)
    b = b[lufs(b) > -70]
    if not len(b):
        return None
    b = b[lufs(b) > lufs(b.mean()) - 10]
    return float(lufs(b.mean()))


def quiet_gaps(p, least=2.0):
    gaps, start = [], None
    for i, q in enumerate(np.append(lufs(p) < -60, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) / 10 >= least:
                gaps.append((start / 10, i / 10))
            start = None
    return gaps


def loudness_lines(p, peak):
    total = whole_loudness(p) if len(p) else None
    if total is None:
        return ["No sound: this track is silent."]
    word = ("very quiet" if total < -24 else "quiet" if total < -18 else "normal" if total <= -10 else "very loud")
    top = 20 * np.log10(max(peak, 1e-6))
    lines = [f"Overall: {total:.1f} LUFS, {word}. YouTube turns louder videos down to about -14."]
    three = lufs(smooth(p, 30))
    if len(three) > 1:
        lines.append(f"Loudest 3 seconds: from {clock(three.argmax() / 10)} ({three.max():.1f}). "
                     f"Quietest: from {clock(three.argmin() / 10)} ({'silent' if three.min() < -60 else f'{three.min():.1f}'}).")
    lines.append(f"Highest peak: {top:.1f} dB." + (" It reaches the limit, so it may crackle." if top > -0.1 else ""))
    gaps = quiet_gaps(p)
    if gaps:
        lines.append("Silent: " + ", ".join(f"{clock(a)} to {clock(b)}" for a, b in gaps[:10])
                     + (f", and {len(gaps) - 10} more" if len(gaps) > 10 else "") + ".")
    return lines


# ---- speech
def voices(audio):
    """Times where something sounds like a voice. Tuned to report too much, not too little."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    found = get_speech_timestamps(audio, VadOptions(threshold=0.3, min_speech_duration_ms=150,
                                                    min_silence_duration_ms=700, speech_pad_ms=300))
    return [(f["start"] / SPEECH_RATE, f["end"] / SPEECH_RATE) for f in found]


def load_model():
    from faster_whisper import WhisperModel
    return WhisperModel(str(MODEL), device="cpu", compute_type="int8", local_files_only=True)


def words(model, audio, spans):
    """(start, end, text, unsure) for each voice-like part."""
    out = []
    for a, b in spans:
        part = audio[int(a * SPEECH_RATE):int(b * SPEECH_RATE)]
        segs, info = model.transcribe(part, beam_size=5, condition_on_previous_text=False)
        segs = [s for s in segs if s.text.strip()]
        if not segs:
            out.append((a, b, "", True))
        for s in segs:
            text = " ".join(s.text.split())
            if info.language != "en":
                text += f" [language: {info.language}]"
            out.append((a + s.start, min(a + s.end, b), text, s.avg_logprob < -0.8 or s.no_speech_prob > 0.5))
    return out


def speech_lines(found):
    lines = []
    for a, b, text, unsure in found:
        when = f"{clock(a)} to {clock(max(b, a + 1))}"
        lines.append(f"{when}  " + (f'"{text}"' + (" (not sure)" if unsure else "") if text
                                    else "Sounds like a voice, no clear words"))
    return lines


# ---- report
def report(path, model):
    with av.open(str(path)) as box:
        tracks = len(box.streams.audio)
        length = (box.duration or 0) / 1e6
    body, talk = [], False
    for t in range(tracks):
        p, peak = powers(decode(path, t, RATE, "stereo"))
        parts = [c[0] for c in decode(path, t, SPEECH_RATE, "mono")]
        audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        spans = voices(audio) if len(audio) else []
        found = words(model, audio, spans)
        talk = talk or bool(found)
        if tracks > 1:
            body += [f"SOUND TRACK {t + 1} OF {tracks}", ""]
        body += ["SPEECH", *(speech_lines(found) or ["None found. Quiet talk under music can be missed."]), "",
                 "LOUDNESS", *loudness_lines(p, peak), ""]
    if not tracks:
        head = "This video has no sound track."
    elif talk:
        head = "LISTEN: something here sounds like speech. Listen to those times before you post."
    else:
        head = "No speech found, but still listen before you post. This tool can miss quiet talk."
    return "\n".join([f"Sound report: {path.name} ({clock(length)})", head, "", *body,
                      "Sung lyrics can look like speech, and words can be wrong. This report never means \"safe to post\".", ""])


def main(args):
    if args == ["--setup"]:
        from faster_whisper import download_model
        download_model("small", output_dir=str(MODEL))
        load_model()
        print("Ready.")
        return 0
    if not args:
        print("Drag a video onto \"Check sound.bat\".")
        return 1
    if not (MODEL / "model.bin").exists():
        print("The speech model is missing. Run \"Install.bat\" first.")
        return 1
    os.environ["HF_HUB_OFFLINE"] = "1"
    model, bad = load_model(), 0
    for a in args:
        path = Path(a)
        print(f"Checking {path.name} ...", flush=True)
        try:
            text = report(path, model)
            out = path.with_name(path.name + ".sound.txt")
            out.write_text(text, encoding="utf-8-sig")
            print(text + f"\nSaved as {out.name}\n")
        except (OSError, av.error.FFmpegError) as e:
            bad += 1
            print(f"Could not check {path.name}: {e}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main(sys.argv[1:]))
