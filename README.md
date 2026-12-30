# video-clips-01 — Video Clips

**Version 0.5.2**


An audio-**reactive** video-clip montage drop-in for
[unicorn-viz](https://github.com/unicorntearsproject/unicorn-viz). Formerly "Video
Showcase".

## Description

Sequences short video clips with a crossfade and ten rotating presentation
styles, cover-fit with a slow Ken-Burns drift. It reacts to the **system** audio
(bass / mid / treble drive zoom, palette shift and vignette; beats nudge the
crossfade). It decodes **video frames only** — a clip's own soundtrack is not
played. For whole videos with their own audio, use the **Video Player** drop-in
(`videos-01`).

## Directory selection (per activation)

Point it at a folder of videos (default `videos/`, or set
`[effects.VideoClips].video_dir`). The folder is scanned into **groups**:

- each **subdirectory** containing videos is one group;
- **all loose videos** directly in the folder form **one shared group**.

Every time the effect activates it randomly picks **one group** and plays only
that group's clips for the run — shuffled, with no repeats until the group is
exhausted, then reshuffled. A single clip loops only when it is the only clip in
the chosen group. The transition styles are freshly shuffled each activation too.

## Playback and memory

Opening, seeking and decoding run on background threads; the render thread
only uploads finished frames. At most three clips are open at a time (the one
on screen, the one fading in, and the one after), whatever the size of the
group. A clip shorter than its time on screen loops; while it rewinds, its last
frame stays up. If the app renders slower than a clip's frame rate, the clip
skips frames to keep its speed (up to a quarter of its frame rate; slower than
that it plays on from where it is).

## Adding clips

Drop `.mp4` / `.mov` / `.mkv` / `.webm` / `.avi` / `.m4v` files into `videos/`
(optionally in themed subfolders). They are picked up on the next run.

## Config

```toml
[effects.VideoClips]
speed     = 1.0     # playback + drift rate
mix_time  = 10.0    # seconds per clip before the crossfade
zoom      = 1.0     # base zoom
# video_dir = "/path/to/clips"   # override the bundled videos/ dir
```

## Dependencies

- `opencv-python-headless` (video frame decoding; shared with the core install).

## Hotkeys

None dedicated. Standard `+`/`-` adjust `speed`.

## Troubleshooting

- **No video shows** — confirm the folder has recognized files and that
  `opencv-python-headless` is installed. Check the log for `VideoClips: no
  videos found`.
- **Always the same set** — that's by design: one group is chosen per
  activation. Switch away and back (or let the playlist cycle) to re-roll.

## Tags

`media` · `videos` · `slideshow`

## Changelog

- **0.5.2** — Smoother playback, flat memory, no jump at clip changes (audit 2026-11-27 P2-1 to P2-4). Clips now decode on worker threads and upload as RGBA, and a clip that reaches its end rewinds on a worker while its last frame stays up: render time at 720p averages 2.1 ms with 0.3% of frames over 16.7 ms (was 8.7 ms and 24.5%), and the loop-restart frame dropped from 26-47 ms to about 2.5 ms. Only the current, next and following clip stay open (a 60-clip group held 36 captures, +1,211 threads and +2.2 GB; now at most 3). A 60 fps clip keeps its speed when the app renders at 30 or 20 fps (was half or a third speed). The incoming clip keeps its own pan and zoom when it takes over, and the vignette eases to a new style over a second, so the picture no longer jumps at each clip change. Shaders moved to `clip_shaders.py`.
- **0.5.1** — No more stall when the effect starts or changes clip. Probing, opening and seeking clip files now happen on worker threads (`clip_loader.py`) instead of the render thread, the next two clips are opened ahead of need, and a clip that has fallen behind the clock carries on from its next frame instead of seeking. Measured at 720p: activation about 21 ms (was about 300 ms), clip changes no longer produce a frame over 40 ms (was 150-200 ms). A file that will not open is tried once, not every frame.
- **0.5.0** — initial versioned release.
