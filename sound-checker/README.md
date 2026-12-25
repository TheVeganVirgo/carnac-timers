# Sound checker

Writes a short report next to a video: when there is speech, the words, and how loud it is. Free, and the audio stays on the PC.

1. Put this folder on the PC and run `Install.bat` once (about 570 MB; needs Python 3.12, 3.13 or 3.14 from python.org).
2. Drag a video onto `Check sound.bat`. The report is saved as `<video>.sound.txt`.

"LISTEN" means something sounds like speech. No report ever means "safe to post": quiet talk under music can be missed, and sung lyrics can look like speech.

To remove it, delete the folder. Everything it installs is inside, apart from pip's and the model downloader's usual download caches.

## Captions for long recordings (stage 1)

    env\Scripts\python.exe vod.py review "recording.mp4"
    env\Scripts\python.exe vod.py clip "recording.mp4" 1:02:10 1:02:35

`review` makes a folder `recording.mp4.captions` with `report.txt`, `captions.srt`, `captions.ass` and `captions.words.json`. It continues after a stop and skips finished files. Lines with a doubtful word go to `captions.check.srt` and never into the captions. `clip` cuts out one part, with times starting at 0.

Add names and game words to `words.txt`, and words that must never show to `blocked.txt`.

It can't tell speakers apart yet: everyone's speech is in the captions.
