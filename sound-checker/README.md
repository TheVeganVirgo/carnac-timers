# Sound checker

Writes a short report next to a video: when there is speech, the words, and how loud it is. Free, and the audio stays on the PC.

1. Put this folder on the PC and run `Install.bat` once (about 570 MB; needs Python 3.12, 3.13 or 3.14 from python.org).
2. Drag a video onto `Check sound.bat`. The report is saved as `<video>.sound.txt`.

"LISTEN" means something sounds like speech. No report ever means "safe to post": quiet talk under music can be missed, and sung lyrics can look like speech.

To remove it, delete the folder. Everything it installs is inside, apart from pip's and the model downloader's usual download caches.
