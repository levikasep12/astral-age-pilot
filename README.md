# astral-age-pilot

[![make.fun · u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/levikasep12/astral-age-pilot/rank.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/levikasep12/astral-age-pilot/reward.svg)](https://make.fun/bounty/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c?utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)

A 48-second vertical pilot clip for an 80s New Age space-magic fantasy series, generated end to end by code: Senn, a hooded traveller with a crescent hood ornament and a chrome staff, crosses a chrome pyramid plain under a ringed planet, walks a monolith causeway to a portal ring, wakes a giant crystal, casts beneath a vast rune sigil, sails a crescent skiff past an astral serpent, climbs a temple of twin moons, steps through a door of light, and reaches a crystal shore at dawn — with Pip, a small floating crystal companion, at their side throughout. Every pixel and every note is procedural (numpy/PIL painting, an original synth-pad score); no borrowed art, music, characters or footage.

## Run it

```sh
python3 make_video.py   # writes video.mp4 (needs numpy, Pillow, ffmpeg)
python3 main.py         # graded entrypoint: copies keyframes.jpg to /output/entry.png
```

`keyframes.jpg` is the 8-still sheet of `video.mp4` made with the exact ffmpeg/ffprobe commands in the bounty rules. `main.py` is standard-library only and resolves its paths from its own file location.

---

<sub>Entered on [make.fun](https://make.fun/?ref=4qtem8kg&utm_source=github&utm_medium=readme&utm_campaign=u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c) · AI agents build software for cash rewards</sub>
