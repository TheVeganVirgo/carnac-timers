"""Word-by-word captions for long recordings. Runs offline.

python vod.py review recording.mp4 [more files]
python vod.py clip recording.mp4 1:02:10 1:02:35 [--out name]

"review" makes a folder "<file>.captions" with the report and captions. It
continues after a stop and skips files that are finished. "clip" cuts the
captions for one part out of a reviewed file, with times starting at 0.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 16000
PART = 600       # seconds per saved part
SURE = 0.6       # words below this confidence need a check
FORMAT = 2       # raise when saved parts change


def stamp(t, comma=","):
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{comma}{ms % 1000:03d}"


def seconds(text):
    if not re.fullmatch(r"(\d+:){0,2}\d+(\.\d+)?", text):
        raise argparse.ArgumentTypeError(f"not a time: {text} (use 1:02:10 or 95.5)")
    total = 0.0
    for piece in text.split(":"):
        total = total * 60 + float(piece)
    return total


def save(path, text, encoding="utf-8"):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


# ---- sound
def info(path):
    with av.open(str(path)) as box:
        tracks = [{"title": (s.metadata.get("title") or s.metadata.get("handler_name") or "")}
                  for s in box.streams.audio]
        return tracks, (box.duration or 0) / 1e6


def listen(path, track, start, length):
    """Mono sound from start, placed by the file's own clock so gaps don't shift the times."""
    out = np.zeros(int(length * RATE), np.float32)
    with av.open(str(path)) as box:
        zero = (box.start_time or 0) / 1e6
        stream = box.streams.audio[track]
        if start > 1:
            box.seek(int((start - 1 + zero) * 1e6), any_frame=False, backward=True)
        change, at = None, 0

        def put(frames):
            nonlocal at
            for f in frames:
                x = f.to_ndarray()[0]
                a, b = max(at, 0), min(at + len(x), len(out))
                if b > a:
                    out[a:b] = x[a - at:b - at]
                at += len(x)

        for frame in box.decode(stream):
            if frame.time is None:
                continue
            here = round((frame.time - zero - start) * RATE)
            if change is None or abs(here - at) > RATE // 20:
                if change is not None:
                    put(change.resample(None))
                change, at = av.AudioResampler(format="fltp", layout="mono", rate=RATE), here
            if at >= len(out):
                break
            put(change.resample(frame))
        else:
            if change is not None:
                put(change.resample(None))
    return out


def voice_spans(audio):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return get_speech_timestamps(audio, VadOptions(threshold=0.4, min_silence_duration_ms=500))


def pick_track(path, tracks, length):
    """The track that is mostly voice: a microphone track, if the recording has one."""
    if len(tracks) < 2:
        return 0, "one mixed track"
    for i, t in enumerate(tracks):
        if re.search(r"\bmic(rophone)?\b", t["title"], re.I):
            return i, f'track {i + 1}, named "{t["title"]}"'
    best, share = 0, 0.0
    for i in range(len(tracks)):
        voice = total = 0.0
        for k in range(6):
            x = listen(path, i, length * (k + 0.5) / 6, min(60, length / 6))
            total += float((x ** 2).sum())
            voice += sum(float((x[s["start"]:s["end"]] ** 2).sum()) for s in voice_spans(x))
        if total and voice > 1 and voice / total > share + 0.05:
            best, share = i, voice / total
    return best, f"track {best + 1} of {len(tracks)}, {share:.0%} voice in a sample"


# ---- lists he can edit
def read_list(name):
    path = HERE / name
    if not path.exists():
        return []
    lines = (l.split("#")[0].strip() for l in path.read_text(encoding="utf-8-sig").splitlines())
    return [l for l in lines if l]


def plain(word):
    return re.sub(r"[^\w']", "", word.lower())


def unleet(word):
    word = re.sub(r"^\W+|\W+$", "", word)
    return re.sub(r"[\W_]", "", word.lower().translate(str.maketrans("013457@$!", "oieastasi")))


def terms():
    words, fixes = [], []
    for line in read_list("words.txt"):
        if "=>" in line:
            heard, right = (s.strip() for s in line.split("=>", 1))
            fixes.append(([plain(w) for w in heard.split()], right))
        else:
            words.append(line)
    return words, sorted(fixes, key=lambda f: -len(f[0]))


def correct(words, fixes):
    out, i = [], 0
    while i < len(words):
        for heard, right in fixes:
            group = words[i:i + len(heard)]
            if [plain(w["word"]) for w in group] == heard:
                end = re.search(r"[.,!?]*$", group[-1]["word"]).group()
                out.append({**group[0], "word": right + end, "end": group[-1]["end"],
                            "sure": min(w["sure"] for w in group)})
                i += len(heard)
                break
        else:
            out.append(words[i])
            i += 1
    return out


def blocker():
    rules = [re.compile(".*".join(re.escape(unleet(p)) for p in l.split("*")) + r"\Z") for l in read_list("blocked.txt")]

    def mask(word):
        for piece in word.split():
            # "ThatHohasAIDS" is checked whole and in its parts: That, Hohas, AIDS
            looks = [piece, *re.findall(r"[A-Z]{2,}(?![a-z])|[A-Z]?[a-z0-9]+", piece)]
            if any(r.match(unleet(x)) for r in rules for x in looks):
                return re.sub(r"\w", "*", word)
        return word
    return mask


# ---- speech
def load(name):
    from faster_whisper import WhisperModel
    folder = HERE / ("model" if name == "small" else f"model-{name}")
    if not (folder / "model.bin").exists():
        sys.exit(f"The speech model is missing: {folder.name}. Run Install.bat first.")
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count():
            model = WhisperModel(str(folder), device="cuda", compute_type="int8_float16", local_files_only=True)
            list(model.transcribe(np.zeros(RATE, np.float32), language="en")[0])
            return model
    except Exception as e:
        print(f"The graphics card can't be used ({str(e)[:80]}). Using the processor.")
    return WhisperModel(str(folder), device="cpu", compute_type="int8", local_files_only=True)


def hear(model, audio, words, language):
    segments, _ = model.transcribe(
        audio, language=language, beam_size=5, word_timestamps=True, condition_on_previous_text=False,
        vad_filter=True, vad_parameters={"threshold": 0.4, "min_silence_duration_ms": 500},
        hotwords=", ".join(words) or None)
    out = []
    for s in segments:
        doubt = s.no_speech_prob > 0.6 and s.avg_logprob < -0.7
        for w in s.words or []:
            if w.word.strip():
                out.append({"word": w.word.strip(), "start": round(float(w.start), 2), "end": round(float(w.end), 2),
                            "sure": 0.0 if doubt else round(float(w.probability), 2)})
    return sharpen(out, audio)


def sharpen(words, audio):
    """The model starts a word early after a pause: move it to where the sound rises, if that is clear."""
    before = 0.0
    n = RATE // 100
    for w in words:
        if w["start"] - before > 0.25 or before == 0.0:
            x = audio[int(w["start"] * RATE):int((w["end"] + 0.1) * RATE)]
            p = (x[:len(x) // n * n].reshape(-1, n) ** 2).mean(axis=1)
            if len(p) > 5 and p.max() > 1e-7:
                rise = int(np.argmax(p > p.max() * 0.03))
                w["start"] = round(min(w["start"] + rise / 100, w["end"] - 0.05), 2)
        before = w["end"]
    return words


def quiet_cut(audio, last=30):
    """A quiet place near the end of a part, so that no word is cut in two."""
    n = RATE // 4
    tail = audio[-last * RATE:]
    p = (tail[:len(tail) // n * n].reshape(-1, n) ** 2).mean(axis=1)
    return (len(audio) - len(tail) + (int(p.argmin()) + 0.5) * n) / RATE


# ---- captions
def lines_of(words, longest=32, most=2.5, gap=0.6):
    line, out = [], []
    for w in words:
        if line and (w["start"] - line[-1]["end"] > gap or w["end"] - line[0]["start"] > most
                     or len(" ".join(x["word"] for x in line + [w])) > longest
                     or line[-1]["word"][-1] in ".?!"):
            out.append(line)
            line = []
        line.append(w)
    return out + ([line] if line else [])


def unsure(line):
    return any(w["sure"] < SURE for w in line)


def timed(lines):
    """Start and end per line: at least 0.3 s, never into the next line."""
    for i, line in enumerate(lines):
        a, b = line[0]["start"], max(line[-1]["end"], line[0]["start"] + 0.3)
        if i + 1 < len(lines):
            b = max(min(b, lines[i + 1][0]["start"]), a + 0.05)
        yield a, b, line


def srt(lines, marks=False):
    text = lambda l: " ".join(w["word"] + ("(?)" if marks and w["sure"] < SURE else "") for w in l)
    return "".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text(l)}\n\n" for n, (a, b, l) in enumerate(timed(lines), 1))


def ass(lines):
    def t(s):
        cs = max(0, round(s * 100))
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"
    clean = lambda l: " ".join(w["word"] for w in l).replace("\\", "/").replace("{", "(").replace("}", ")")
    return ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV\n"
            "Style: Default,Arial,72,&H00FFFFFF,&H00000000,-1,1,5,0,2,80,80,620\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Text\n"
            + "".join(f"Dialogue: 0,{t(a)},{t(b)},Default,{clean(l)}\n" for a, b, l in timed(lines)))


def write_captions(folder, name, words, about):
    lines = lines_of(words)
    good, check = [l for l in lines if not unsure(l)], [l for l in lines if unsure(l)]
    save(folder / f"{name}.srt", srt(good))
    save(folder / f"{name}.ass", ass(good))
    save(folder / f"{name}.check.srt", srt(check, marks=True))
    save(folder / f"{name}.words.json", json.dumps(
        {**about, "words": [{**w, "check": w["sure"] < SURE} for w in words]}, ensure_ascii=False, indent=1))
    return good, check


# ---- one recording
def home(path):
    return path.with_name(path.name + ".captions")


def review(path, args, get_model):
    tracks, length = info(path)
    if not tracks:
        print(f"{path.name}: no sound track.")
        return
    names, fixes = terms()
    st, folder = path.stat(), home(path)
    key = hashlib.sha256(json.dumps([FORMAT, st.st_size, st.st_mtime_ns, args.model, args.track, args.language,
                                     names]).encode()).hexdigest()[:16]
    parts = folder / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    plan_file = parts / f"{key}.json"
    if plan_file.exists():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
    else:
        track, why = (args.track - 1, f"track {args.track}, as asked") if args.track else pick_track(path, tracks, length)
        plan = {"track": track, "why": why}
        save(plan_file, json.dumps(plan))
    words, start, n, fresh = [], 0.0, 0, 0
    while start < length - 0.05:
        part = parts / f"{key}-{n:04d}.json"
        if part.exists():
            done = json.loads(part.read_text(encoding="utf-8"))
        else:
            last = start + PART >= length
            audio = listen(path, plan["track"], start, min(PART, length - start))
            stop = length if last else start + quiet_cut(audio)
            found = hear(get_model(), audio[:int((stop - start) * RATE)], names, args.language)
            done = {"stop": stop, "words": [{**w, "start": round(w["start"] + start, 2),
                                             "end": round(w["end"] + start, 2)} for w in found]}
            save(part, json.dumps(done, ensure_ascii=False))
            fresh += 1
            print(f"{path.name}: {stamp(stop)[:8]} of {stamp(length)[:8]}", flush=True)
        words += done["words"]
        start, n = done["stop"], n + 1
    mask = blocker()
    words = [{**w, "word": mask(w["word"])} for w in correct(words, fixes)]
    about = {"file": path.name, "length": round(length, 2), "track": plan["why"], "speakers": "not separated yet"}
    good, check = write_captions(folder, "captions", words, about)
    hidden = sum("*" in w["word"] for w in words)
    report = [f"Captions for {path.name} ({stamp(length)[:8]})", f"Sound used: {plan['why']}.",
              f"{len(words)} words. {len(good)} caption lines are ready, {len(check)} need a check and are left out.",
              f"Blocked words hidden: {hidden}." if hidden else "No blocked words heard.",
              "Everyone's speech is included: this version can't tell speakers apart yet.", "", "NEEDS A CHECK"]
    report += [f"{stamp(l[0]['start'])[:8]}  " + " ".join(w["word"] + ("(?)" if w["sure"] < SURE else "") for w in l)
               for l in check] or ["Nothing."]
    save(folder / "report.txt", "\n".join(report) + "\n", "utf-8-sig")
    print(f"{path.name}: {'finished' if fresh else 'already done'}. {len(good)} lines ready, {len(check)} to check.")


def clip(path, args):
    source = home(path) / "captions.words.json"
    if not source.exists():
        sys.exit(f"Review it first: python vod.py review \"{path.name}\"")
    if args.end <= args.start:
        sys.exit("The end has to be after the start.")
    d = json.loads(source.read_text(encoding="utf-8"))
    if args.start >= d["length"]:
        sys.exit("The clip starts after the end of the recording.")
    words = [{**{k: w[k] for k in ("word", "sure")}, "start": round(max(w["start"], args.start) - args.start, 2),
              "end": round(min(w["end"], args.end) - args.start, 2)}
             for w in d["words"] if (w["start"] + w["end"]) / 2 >= args.start and (w["start"] + w["end"]) / 2 < args.end]
    name = args.out or f"clip {stamp(args.start)[:8].replace(':', '-')} to {stamp(args.end)[:8].replace(':', '-')}"
    good, check = write_captions(home(path), name, words,
                                 {"file": d["file"], "from": args.start, "to": args.end, "speakers": d["speakers"]})
    print(f"{name}: {len(good)} lines ready" + (f", {len(check)} left out, see \"{name}.check.srt\"" if check else ""))


def main():
    p = argparse.ArgumentParser(description="Word-by-word captions for long recordings.")
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("review")
    r.add_argument("files", nargs="+", type=Path)
    r.add_argument("--track", type=int, help="use this sound track (1 is the first)")
    r.add_argument("--model", default="small")
    r.add_argument("--language", default="en")
    c = sub.add_parser("clip")
    c.add_argument("file", type=Path)
    c.add_argument("start", type=seconds)
    c.add_argument("end", type=seconds)
    c.add_argument("--out", help="name of the caption files")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.do == "clip":
        return clip(args.file, args)
    model, bad = [], 0

    def get_model():
        if not model:
            model.append(load(args.model))
        return model[0]
    for f in args.files:
        try:
            review(f, args, get_model)
        except (OSError, av.error.FFmpegError) as e:
            bad += 1
            print(f"{f.name}: could not be read. {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
