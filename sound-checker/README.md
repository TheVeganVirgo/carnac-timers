# Sound checker

Writes a short report next to a video: when there is speech, the words, and how loud it is. Free, and the audio stays on the PC.

1. Put this folder on the PC and run `Install.bat` once (about 570 MB; needs Python 3.12, 3.13 or 3.14 from python.org).
2. Drag a video onto `Check sound.bat`. The report is saved as `<video>.sound.txt`.

"LISTEN" means something sounds like speech. No report ever means "safe to post": quiet talk under music can be missed, and sung lyrics can look like speech.

To remove it, delete the folder. Everything it installs is inside, apart from pip's and the model downloader's usual download caches.

## Captions for long recordings

    env\Scripts\python.exe vod.py review "recording.mp4"
    env\Scripts\python.exe vod.py clip "recording.mp4" 1:02:10 1:02:35
    env\Scripts\python.exe vod.py montage cuts.json

`review` makes a folder `recording.mp4.captions` with `report.txt`, `captions.srt`, `captions.ass` and `captions.words.json`. It continues after a stop and skips finished files. Lines with a doubtful word go to `captions.check.srt` and never into the captions.

`clip` cuts out one part, with times starting at 0. `montage` does that for several cuts:

    [{"file": "recording.mp4", "start": "1:02:10", "end": "1:02:14", "at": 0}]

`at` is where the cut starts in the montage. Review the original recordings first, before a song is mixed in.

**Speakers.** Tracks named "mic" and "discord" are used apart. With five or more tracks, 4 is his microphone and 5 is Discord. `--mine 4 --friends 5` sets them by hand. `--who zachary`, `friends` or `everyone` (the default) chooses who is in a clip or montage. With one mixed track, speakers can't be told apart yet.

**Settings.** `words.txt`: names and game words. `blocked.txt`: words that must never show. `look.json`, if you make one, changes the position, size and colors of the `.ass` captions; the names and defaults are under `LOOK` in `vod.py`.

**Speech model.** The larger model (1.6 GB) is used if the folder `model-turbo` is there, otherwise the small one.
