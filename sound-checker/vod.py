"""Word-by-word captions for long recordings. Runs offline.

python vod.py review recording.mp4 [more files]
python vod.py clip recording.mp4 1:02:10 1:02:35 [--who zachary|friends|everyone] [--out name]
python vod.py montage cuts.json [--who ...] [--out name]

"review" makes a folder "<file>.captions" with the report and captions. It
continues after a stop and skips files that are finished. "clip" cuts the
captions for one part out of a reviewed file, with times starting at 0.
"montage" does that for several cuts and puts them in one file. cuts.json:
[{"file": "recording.mp4", "start": "1:02:10", "end": "1:02:14", "at": 0}, ...]
"at" is where the cut starts in the montage. Review the recordings first.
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
FORMAT = 3       # raise when saved parts change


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


def faint_track(path, track, length):
    return all(np.abs(listen(path, track, length * (k + 0.5) / 12, min(20, length / 12))).max(initial=0) < 0.03 for k in range(12))


def has_voice(path, track, length):
    return any(voice_spans(listen(path, track, length * (k + 0.5) / 8, min(60, length / 8))) for k in range(8))


def pick_voices(path, tracks, length, args):
    """[[who, track, why]]: his microphone and Discord apart if they were recorded apart."""
    if args.track:
        return [["unknown", args.track - 1, f"track {args.track}, as asked"]]
    find = lambda words: next((i for i, t in enumerate(tracks) if re.search(words, t["title"], re.I)), None)
    mine, friends = find(r"\bmic(rophone)?\b"), find(r"\bdiscord\b")
    if mine is None and friends is None and len(tracks) >= 5:
        mine, friends = 3, 4  # his OBS setup: 4 is his microphone, 5 is Discord
    if args.mine or args.friends:
        mine, friends = (args.mine or 0) - 1, (args.friends or 0) - 1
        mine, friends = mine if mine >= 0 else None, friends if friends >= 0 else None
    if mine is not None and has_voice(path, mine, length):
        out = [["Zachary", mine, f"track {mine + 1}, his microphone"]]
        if friends is not None:
            out.append(["friend", friends, f"track {friends + 1}, Discord"])
        return out
    track, why = pick_track(path, tracks, length)
    return [["unknown", track, why]]


# ---- lists and settings he can edit
LOOK = {"width": 1440, "height": 2560, "left": 0.08, "right": 0.18, "font": "Arial", "size": 0.033,
        "zachary": {"bottom": 0.80, "color": "FFFFFF"}, "friends": {"bottom": 0.72, "color": "FFD94A"}}


def look():
    path = HERE / "look.json"
    return {**LOOK, **(json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {})}


def wanted(words, who):
    if who == "everyone":
        return words
    return [w for w in words if (w["who"] == "friend") == (who == "friends")]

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
def lines_of(words, **limits):
    """Caption lines. Each speaker has his own, so people talking at once don't mix."""
    out = [l for who in dict.fromkeys(w["who"] for w in words)
           for l in one_voice([w for w in words if w["who"] == who], **limits)]
    return sorted(out, key=lambda l: l[0]["start"])


def one_voice(words, longest=32, most=2.5, gap=0.6):
    line, out = [], []
    for w in words:
        if line and (w["start"] - line[-1]["end"] > gap or w.get("cut") != line[-1].get("cut") or w["end"] - line[0]["start"] > most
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
        after = next((l for l in lines[i + 1:] if l[0]["who"] == line[0]["who"]), None)
        if after:
            b = max(min(b, after[0]["start"]), a + 0.05)
        yield a, b, line


def srt(lines, marks=False):
    def text(l):
        t = " ".join(w["word"] + ("(?)" if marks and w["sure"] < SURE else "") for w in l)
        return f"<i>{t}</i>" if l[0]["who"] == "friend" else t
    return "".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text(l)}\n\n" for n, (a, b, l) in enumerate(timed(lines), 1))


def ass(lines):
    def t(s):
        cs = max(0, round(s * 100))
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"
    clean = lambda l: " ".join(w["word"] for w in l).replace("\\", "/").replace("{", "(").replace("}", ")")
    k = look()
    wide, high = k["width"], k["height"]

    def style(name, d):
        c = d["color"]
        return (f"Style: {name},{k['font']},{round(k['size'] * high)},&H00{c[4:6]}{c[2:4]}{c[0:2]},&H00000000,-1,1,"
                f"{round(high * 0.0025)},0,2,{round(k['left'] * wide)},{round(k['right'] * wide)},"
                f"{round((1 - d['bottom']) * high)}\n")
    return (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {wide}\nPlayResY: {high}\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV\n"
            + style("Zachary", k["zachary"]) + style("Friends", k["friends"])
            + "\n[Events]\nFormat: Layer, Start, End, Style, Text\n"
            + "".join(f"Dialogue: 0,{t(a)},{t(b)},{'Friends' if l[0]['who'] == 'friend' else 'Zachary'},{clean(l)}\n"
                      for a, b, l in timed(lines)))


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
    key = lambda *more: hashlib.sha256(json.dumps([FORMAT, st.st_size, st.st_mtime_ns, *more]).encode()).hexdigest()[:16]
    parts = folder / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    plan_file = parts / f"plan-{key(args.track, args.mine, args.friends)}.json"
    if plan_file.exists():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
    else:
        plan = pick_voices(path, tracks, length, args)
        save(plan_file, json.dumps(plan))
    words, fresh = [], 0
    for who, track, why in plan:
        start, n, own, mark = 0.0, 0, [], key(args.model, args.language, names, track)
        while start < length - 0.05:
            part = parts / f"{mark}-{n:04d}.json"
            if part.exists():
                done = json.loads(part.read_text(encoding="utf-8"))
            else:
                last = start + PART >= length
                audio = listen(path, track, start, min(PART, length - start))
                stop = length if last else start + quiet_cut(audio)
                found = hear(get_model(), audio[:int((stop - start) * RATE)], names, args.language)
                done = {"stop": stop, "words": [{**w, "start": round(w["start"] + start, 2),
                                                 "end": round(w["end"] + start, 2)} for w in found]}
                save(part, json.dumps(done, ensure_ascii=False))
                fresh += 1
                print(f"{path.name}, {why.split(',')[0]}: {stamp(stop)[:8]} of {stamp(length)[:8]}", flush=True)
            own += done["words"]
            start, n = done["stop"], n + 1
        words += [{**w, "who": who} for w in correct(own, fixes)]
    words.sort(key=lambda w: w["start"])
    mask = blocker()
    words = [{**w, "word": mask(w["word"])} for w in words]
    used = " and ".join(why for _, _, why in plan)
    apart = plan[0][0] != "unknown"
    about = {"file": path.name, "length": round(length, 2), "sound": used, "speakers_known": apart}
    good, check = write_captions(folder, "captions", words, about)
    hidden = sum("*" in w["word"] for w in words)
    faint = not words and all(faint_track(path, track, length) for _, track, _ in plan)
    report = [f"Captions for {path.name} ({stamp(length)[:8]})", f"Sound used: {used}.",
              f"{len(words)} words. {len(good)} caption lines are ready, {len(check)} need a check and are left out.",
              f"Blocked words hidden: {hidden}." if hidden else "No blocked words heard.",
              ("Zachary: {} words. Friends: {} words.".format(*(sum(w["who"] == x for w in words) for x in ("Zachary", "friend")))
               if apart else "Speakers can't be told apart: everyone is in one sound track."), "", "NEEDS A CHECK"]
    report += [f"{stamp(l[0]['start'])[:8]}  " + " ".join(w["word"] + ("(?)" if w["sure"] < SURE else "") for w in l)
               for l in check] or ["Nothing."]
    if faint:
        report.insert(1, "ALMOST SILENT: this recording has no usable sound. Check the sound settings in OBS.")
        print(f"{path.name}: almost silent, no usable sound.")
    save(folder / "report.txt", "\n".join(report) + "\n", "utf-8-sig")
    print(f"{path.name}: {'finished' if fresh else 'already done'}. {len(good)} lines ready, {len(check)} to check.")


def part_of(path, start, end, who):
    """Words of a reviewed recording between two times, counted from start."""
    source = home(path) / "captions.words.json"
    if not source.exists():
        sys.exit(f"Review it first: python vod.py review \"{path.name}\"")
    if end <= start:
        sys.exit("The end has to be after the start.")
    d = json.loads(source.read_text(encoding="utf-8"))
    if start >= d["length"]:
        sys.exit(f"{stamp(start)[:8]} is after the end of {path.name}.")
    if who != "everyone" and not d.get("speakers_known"):
        sys.exit(f"{path.name} has everyone in one sound track, so only \"everyone\" works.")
    return [{**{k: w[k] for k in ("word", "sure", "who")}, "start": round(max(w["start"], start) - start, 2),
             "end": round(min(w["end"], end) - start, 2)}
            for w in wanted(d["words"], who) if start <= (w["start"] + w["end"]) / 2 < end]


def told(name, good, check):
    print(f"{name}: {len(good)} lines ready" + (f", {len(check)} left out, see \"{name}.check.srt\"" if check else ""))


def clip(path, args):
    words = part_of(path, args.start, args.end, args.who)
    name = args.out or f"clip {stamp(args.start)[:8].replace(':', '-')} to {stamp(args.end)[:8].replace(':', '-')}"
    told(name, *write_captions(home(path), name, words, {"file": path.name, "from": args.start, "to": args.end}))


def montage(path, args):
    words, cuts = [], json.loads(path.read_text(encoding="utf-8-sig"))
    for i, c in enumerate(cuts):
        start, end = (seconds(str(c[k])) for k in ("start", "end"))
        at = float(c["at"])
        for w in part_of(path.parent / c["file"], start, end, args.who):
            words.append({**w, "start": round(w["start"] + at, 2), "end": round(w["end"] + at, 2), "cut": i})
    words.sort(key=lambda w: w["start"])
    told(args.out or path.stem, *write_captions(path.parent, args.out or path.stem, words, {"cuts": cuts}))


def main():
    p = argparse.ArgumentParser(description="Word-by-word captions for long recordings.")
    sub = p.add_subparsers(dest="do", required=True)
    r = sub.add_parser("review")
    r.add_argument("files", nargs="+", type=Path)
    r.add_argument("--track", type=int, help="use this sound track (1 is the first)")
    r.add_argument("--mine", type=int, help="the track with only his microphone")
    r.add_argument("--friends", type=int, help="the track with only Discord")
    r.add_argument("--model", default="turbo" if (HERE / "model-turbo" / "model.bin").exists() else "small")
    r.add_argument("--language", default="en")
    c = sub.add_parser("clip")
    c.add_argument("file", type=Path)
    c.add_argument("start", type=seconds)
    c.add_argument("end", type=seconds)
    m = sub.add_parser("montage")
    m.add_argument("file", type=Path)
    for x in (c, m):
        x.add_argument("--out", help="name of the caption files")
        x.add_argument("--who", choices=("everyone", "zachary", "friends"), default="everyone")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.do != "review":
        return (clip if args.do == "clip" else montage)(args.file, args)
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
