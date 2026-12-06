"""Video Clips drop-in effect (formerly Video Showcase).

An audio-*reactive* clip montage: sequences short video clips with a crossfade
and ten rotating presentation styles, cover-fit with Ken-Burns drift, reacting to
the *system* audio (bass/mid/treble → zoom/palette/vignette).  It decodes video
frames only — the clip's own audio is not played (that is the Video Player
drop-in's job).

Directory selection (per activation)
------------------------------------
The videos directory (default ``drop-ins/video-clips-01/videos/`` or
``[effects.VideoClips].video_dir``) is scanned into **groups**:

- each immediate **subdirectory** containing videos is one group;
- **all loose videos** directly in the videos dir form **one shared group**.

On every activation the effect randomly picks **one group** and plays only that
group's clips for the run, shuffled (no repeats until the group is exhausted,
then reshuffled).  A single clip loops only when it is the only clip in the
chosen group.  The transition styles are freshly shuffled per activation too.
All randomisation uses ``self.rng`` so runs are independent.

Preload / memory
----------------
Clip metadata (fps/size/frame count) is probed once and cached per file.  Each
effect instance keeps a capture and one RGBA texture open for the current
clip, the next one and the one after it, and closes a clip as soon as it
leaves that window, so at most three are open however large the group is (a
capture costs about 66 MB and 31 decoder threads).

Threads
-------
Probing, opening, seeking and decoding run on worker pools
(``clip_loader.py``); the render thread never opens, seeks or decodes a file.
The group is probed in the background on activation, and the current clip, the
next one and the one after it are opened ahead of need.  Each frame the render
thread uploads the frame a worker decoded and asks for the next one; when a
clip reaches its end the worker rewinds it while the last frame stays on
screen.  Until a clip is ready the effect draws the other one (or nothing for
the first few frames of an activation).
"""
from __future__ import annotations

__version__ = '0.5.2'

import importlib.util
import logging
import math
from concurrent.futures import Future
from pathlib import Path
from typing import Any, NamedTuple

import moderngl
import numpy as np

try:
    import cv2  # type: ignore
    _CV2 = True
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore
    _CV2 = False

from unicornviz.effects.base import BaseEffect, AudioData

log = logging.getLogger(__name__)


def _load_sibling(stem: str):
    """Load the sibling ``<stem>.py`` by path (the drop-in directory is
    hyphenated, so it is not importable as a package)."""
    spec = importlib.util.spec_from_file_location(
        f'video_clips_01_{stem}', Path(__file__).resolve().parent / f'{stem}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_loader_mod = _load_sibling('clip_loader')
_shaders = _load_sibling('clip_shaders')

_VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}
# Clips kept open: the current one, the next, and the one after it.
_OPEN_AHEAD = 3
# A clip this many frames or fewer behind the clock catches up by skipping
# frames on the worker (a 60 fps clip at a 15 fps render rate); further
# behind, it carries on from its next frame instead of seeking.
_MAX_CATCH_UP = 4
# The two Ken-Burns motions (pan offset; zoom rate in rad/s at look 0 and its
# change per unit of look; zoom phase offset).  A clip keeps its motion for
# its whole time on screen: slot B's when it fades in, still when it becomes
# slot A (audit 2026-11-27, P2-3: it used to take slot A's, a jump of up to
# 72 px at every clip change).
_MOTION_DRIFT = (0.1, 1.4)
_MOTION_ZOOM_RATE = ((0.21, 0.03), (0.17, 0.02))
_MOTION_ZOOM_OFFSET = (0.0, math.pi / 2.0)    # sin and cos, as before
# Seconds for the style look (vignette strength, palette and zoom rates) to
# settle on a new transition style, instead of stepping on the change frame.
_LOOK_EASE_S = 1.0

def scan_groups(video_dir: Path) -> list[list[Path]]:
    """Return playback groups for ``video_dir``.

    Each immediate subdirectory that contains ≥1 video becomes one group; all
    loose videos directly in ``video_dir`` form one additional shared group.
    Returns a list of non-empty groups (each a sorted list of file paths); the
    list is empty when no videos are found.  Pure/testable — no GL, no cv2.
    """
    if not video_dir.exists() or not video_dir.is_dir():
        return []

    groups: list[list[Path]] = []
    loose: list[Path] = []
    for entry in sorted(video_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            vids = sorted(
                (p for p in entry.rglob('*')
                 if p.is_file() and p.suffix.lower() in _VIDEO_EXTS),
                key=lambda p: str(p).lower(),
            )
            if vids:
                groups.append(vids)
        elif entry.is_file() and entry.suffix.lower() in _VIDEO_EXTS:
            loose.append(entry)

    if loose:
        groups.append(loose)
    return groups


class _VideoClip:
    """Per-instance streaming state wrapping a shared ``clip_loader.ClipMeta``."""

    __slots__ = ('meta', 'texture', 'cap', 'last_frame_index', 'loaded',
                 'opening', 'failed', 'index_offset', 'reading')

    def __init__(self, meta: Any) -> None:
        self.meta = meta
        self.texture: moderngl.Texture | None = None
        self.cap = None  # cv2.VideoCapture or None
        self.last_frame_index: int = -1
        self.loaded: bool = False
        self.opening: Future | None = None    # background open in flight
        self.reading: Future | None = None    # background frame read in flight
        self.failed: bool = False             # the file would not open
        # Added to the clock-derived frame index so playback carries on from
        # the frame the worker seeked to, without a second seek here.
        self.index_offset: int = 0


class _StylePreset(NamedTuple):
    name: str
    mix_shape: str


_STYLE_NAMES = [
    'soft', 'pulse', 'drift', 'flash', 'cinema',
    'halo', 'split', 'glow', 'dream', 'nervous',
]


class VideoClips(BaseEffect):
    """Audio-reactive video-clip montage with per-activation group selection."""

    NAME = 'Video Clips'
    AUTHOR = 'unicorn-viz drop-in'
    TAGS = ['media', 'videos', 'slideshow',
            'chill', 'groovy', 'energetic', 'intense', 'hard']

    def _init(self) -> None:
        self.parameters = {
            'speed': float(self.config.get('speed', 1.0)),
            'mix_time': float(self.config.get('mix_time', 10.0)),
            'zoom': float(self.config.get('zoom', 1.0)),
        }
        self.scale_when_framed = bool(self.config.get('scale_when_framed', True))

        self._prog = self._make_program(_shaders.VERT, _shaders.FRAG)
        self._vao, self._vbo = self._fullscreen_quad(self._prog)

        self._timer = 0.0
        self._mix = 0.0
        self._bass = 0.0
        self._mid = 0.0
        self._treble = 0.0

        # Per-activation clip selection + shuffle (independent per instance).
        # The group is chosen here; probing its files (an open each, 14-95 ms)
        # happens on a worker and update() installs the result.
        self._loader = _loader_mod.ClipLoader()
        self._clips: list[_VideoClip] = []
        self._clip_order: list[int] = []
        self._order_pos = 0
        self._probing: Future | None = None
        chosen = self._select_group()
        if chosen:
            self._probing = self._loader.submit(_loader_mod.probe_group, chosen)

        # Per-activation transition-style shuffle.
        self._style_order: list[int] = list(self.rng.permutation(len(_STYLE_NAMES)))
        self._style_index = 0

        # Motion state, integrated per frame so neither a clip change nor a
        # style change can step it.  Started where the old clock-derived
        # formulas would have been at this (randomized) time.
        self._look = self._style_order[0] / 10.0
        self._motion_slot_a = 0      # which motion slot A's clip has
        self._zoom_phase = [
            self.time * (rate + self._look * per_look) + offset
            for (rate, per_look), offset in zip(_MOTION_ZOOM_RATE, _MOTION_ZOOM_OFFSET)]
        self._palette_phase = self.time * (0.05 + self._look * 0.03)

    def _advance_motion(self, dt: float) -> None:
        """Ease the style look toward the current style and integrate the
        zoom and palette phases at the rates it implies."""
        target = self._style_order[self._style_index] / 10.0
        self._look += (target - self._look) * min(1.0, dt / _LOOK_EASE_S)
        for k, (rate, per_look) in enumerate(_MOTION_ZOOM_RATE):
            self._zoom_phase[k] += dt * (rate + self._look * per_look)
        self._palette_phase += dt * (0.05 + self._look * 0.03)

    def _select_group(self) -> list[Path]:
        """Pick one directory group at random; returns its file paths."""
        video_dir = self._video_dir(self.config)
        groups = scan_groups(video_dir)
        if not groups:
            log.warning('VideoClips: no videos found in %s', video_dir)
            return []
        gi = int(self.rng.integers(len(groups)))
        log.info('VideoClips: group %d/%d selected (%d files) from %s',
                 gi + 1, len(groups), len(groups[gi]), video_dir)
        return groups[gi]

    def _install_probed_group(self) -> None:
        """Adopt the probed clip list once the worker has it.  Render thread."""
        fut = self._probing
        if fut is None or not fut.done():
            return
        self._probing = None
        try:
            metas = fut.result()
        except Exception as exc:
            log.warning('VideoClips: probing the group failed: %s', exc)
            return
        self._clips = [_VideoClip(meta) for meta in metas]
        n = len(self._clips)
        self._clip_order = list(self.rng.permutation(n)) if n else []
        self._order_pos = 0

    @classmethod
    def _video_dir(cls, cfg: dict) -> Path:
        override = str(cfg.get('video_dir', '')).strip()
        if override:
            return Path(override).expanduser()
        return Path(__file__).resolve().parent / 'videos'

    def _order_index(self, offset: int) -> int:
        """Return the clip index at ``offset`` from the current order position."""
        if not self._clip_order:
            return 0
        return self._clip_order[(self._order_pos + offset) % len(self._clip_order)]

    def _clock_index(self, clip: _VideoClip) -> int:
        """The frame the effect clock points at for *clip*, before its offset."""
        return int(self.time * clip.meta.fps * max(0.1, self.parameters['speed']))

    def _ensure_loaded(self, clip: _VideoClip) -> None:
        """Start opening *clip* in the background, or adopt it once it is open.

        Never blocks: the open and the seek to the current position run on a
        worker; this only uploads the frame that comes back.
        """
        if clip.loaded or clip.failed or not _CV2:
            return
        frame_count = max(1, clip.meta.frame_count)
        if clip.opening is None:
            clip.opening = self._loader.open_clip(
                clip.meta.path, self._clock_index(clip) % frame_count)
            return
        if not clip.opening.done():
            return
        fut, clip.opening = clip.opening, None
        self._loader.collected(fut)
        try:
            cap, frame, frame_index = fut.result()
        except Exception as exc:
            clip.failed = True
            log.warning('VideoClips: %s', exc)
            return
        if frame is not None:
            tex = self.ctx.texture((frame.shape[1], frame.shape[0]), 4, frame)
        else:
            w, h = clip.meta.size
            tex = self.ctx.texture((w, h), 4, np.zeros((h, w, 4), dtype=np.uint8))
        tex.filter = moderngl.LINEAR, moderngl.LINEAR
        clip.texture = tex
        clip.cap = cap
        clip.last_frame_index = frame_index
        # The clock moved on while the worker was busy; carry on from the
        # frame it decoded instead of seeking again on this thread.
        clip.index_offset = frame_index - self._clock_index(clip)
        clip.loaded = True

    def update(self, dt: float, audio: AudioData) -> None:
        super().update(dt, audio)
        self._bass = audio.bass
        self._mid = audio.mid
        self._treble = audio.treble
        self._advance_motion(dt)

        self._install_probed_group()
        if not self._clips:
            return

        self._timer += dt * max(0.1, self.parameters['speed'])
        mix_time = max(1.0, self.parameters['mix_time'])
        phase = self._timer / mix_time
        if audio.beat:
            phase = min(1.0, phase + 0.12)

        if phase >= 1.0:
            self._timer = 0.0
            self._mix = 0.0
            # Slot B's clip becomes slot A's and keeps its own motion.
            self._motion_slot_a ^= 1
            # Advance to the next clip in the shuffled order; reshuffle on wrap.
            self._order_pos += 1
            if self._order_pos >= len(self._clip_order):
                self._order_pos = 0
                if len(self._clip_order) > 1:
                    last = self._clip_order[-1]
                    self._clip_order = list(self.rng.permutation(len(self._clip_order)))
                    if self._clip_order[0] == last:
                        self._clip_order[0], self._clip_order[-1] = (
                            self._clip_order[-1], self._clip_order[0])
            # Advance the transition style; reshuffle on wrap.
            self._style_index += 1
            if self._style_index >= len(self._style_order):
                self._style_index = 0
                self._style_order = list(self.rng.permutation(len(_STYLE_NAMES)))
            self._close_clips_outside_window()
        else:
            self._mix = phase

        # The current clip, the next one, and the one after that: opened
        # ahead so a clip change finds its file already open and seeked.
        for offset in range(min(_OPEN_AHEAD, len(self._clips))):
            self._ensure_loaded(self._clips[self._order_index(offset)])

    def _close_clips_outside_window(self) -> None:
        """Close every clip that is not current, next or the one after.

        Each open capture holds about 66 MB and 31 decoder threads; keeping
        every visited clip open grew to 3.2 GB and 1,860 threads on a 60-clip
        group (audit 2026-11-27, P2-2).  The capture is released on a worker,
        or when its in-flight read ends.
        """
        keep = {self._order_index(o) for o in range(min(_OPEN_AHEAD, len(self._clips)))}
        for i, clip in enumerate(self._clips):
            if i not in keep:
                self._unload(clip)

    def _unload(self, clip: _VideoClip) -> None:
        """Drop *clip*'s capture, texture and in-flight work.  Render thread."""
        if clip.opening is not None:
            self._loader.abandon(clip.opening)
            clip.opening = None
        if clip.cap is not None:
            self._loader.release(clip.cap, after=clip.reading)
            clip.cap = None
        clip.reading = None
        if clip.texture is not None:
            clip.texture.release()
            clip.texture = None
        clip.loaded = False
        clip.last_frame_index = -1
        clip.index_offset = 0

    def _collect_read(self, clip: _VideoClip) -> None:
        """Upload the frame a worker finished decoding for *clip*, if any."""
        fut = clip.reading
        if fut is None or not fut.done():
            return
        clip.reading = None
        try:
            frame, frame_index = fut.result()
        except Exception as exc:
            # Keep the last frame on screen; stop reading this clip.
            log.warning('VideoClips: reading %s failed: %s', clip.meta.name, exc)
            frame, frame_index = None, clip.last_frame_index
        if frame is None:
            # Not even the first frame reads back: hold the last picture
            # rather than asking again every frame.
            self._loader.release(clip.cap)
            clip.cap = None
            return
        clip.texture.write(frame)
        clip.last_frame_index = frame_index

    def _request_next_frame(self, clip: _VideoClip) -> None:
        """Ask a worker for the frame the clock points at, if it moved on."""
        frame_count = max(1, clip.meta.frame_count)
        want = (self._clock_index(clip) + clip.index_offset) % frame_count
        last = clip.last_frame_index
        if want == last:
            return
        gap = want - last
        if gap < 0 or gap > _MAX_CATCH_UP:
            # The clock ran ahead of this clip (it was opened early and sat
            # idle, the speed changed, or decoding fell behind), or the
            # clock wrapped: a montage clip has no sound to stay in step
            # with, so carry on from the next frame instead of seeking.
            clip.index_offset -= gap - 1
            gap = 1
        clip.reading = self._loader.read_frame(clip.cap, (last + gap) % frame_count, gap)

    def _clip_frame_texture(self, clip: _VideoClip) -> moderngl.Texture | None:
        self._ensure_loaded(clip)
        if clip.texture is None:
            return None
        self._collect_read(clip)
        if clip.cap is not None and clip.reading is None:
            self._request_next_frame(clip)
        return clip.texture

    def render(self) -> None:
        if not self._clips:
            return
        clip_a = self._clips[self._order_index(0)]
        clip_b = self._clips[self._order_index(1)]
        tex_a = self._clip_frame_texture(clip_a)
        tex_b = self._clip_frame_texture(clip_b)
        if tex_a is None and tex_b is None:
            return
        # One side still opening (or unreadable): show the other on both.
        if tex_a is None:
            tex_a, clip_a = tex_b, clip_b
        elif tex_b is None:
            tex_b, clip_b = tex_a, clip_a
        tex_a.use(location=0)
        tex_b.use(location=1)

        def set_uniform(name: str, value) -> None:
            try:
                self._prog[name].value = value
            except KeyError:
                pass

        set_uniform('texA', 0)
        set_uniform('texB', 1)
        set_uniform('texASize', tuple(float(v) for v in clip_a.meta.size))
        set_uniform('texBSize', tuple(float(v) for v in clip_b.meta.size))
        set_uniform('iResolution', (float(self.width), float(self.height)))
        set_uniform('iTime', self.time)
        set_uniform('iMid', self._mid)
        set_uniform('iMix', self._mix)
        set_uniform('iStyle', int(self._style_order[self._style_index]))
        set_uniform('iZoom', float(self.parameters['zoom']))
        # Motion 0 zooms with the bass, motion 1 with the treble.
        ma = self._motion_slot_a
        mb = 1 - ma
        audio_zoom = (self._bass, self._treble)
        set_uniform('iDriftA', _MOTION_DRIFT[ma])
        set_uniform('iDriftB', _MOTION_DRIFT[mb])
        set_uniform('iZoomA', 1.0 + 0.04 * math.sin(self._zoom_phase[ma]) + audio_zoom[ma] * 0.04)
        set_uniform('iZoomB', 1.0 + 0.04 * math.sin(self._zoom_phase[mb]) + audio_zoom[mb] * 0.04)
        set_uniform('iPalettePhase', self._palette_phase)
        set_uniform('iLook', self._look)
        self._vao.render(moderngl.TRIANGLE_STRIP)

    def destroy(self) -> None:
        self._loader.close()              # releases captures still being opened
        for clip in self._clips:
            clip.opening = None
            self._unload(clip)            # a capture mid-read goes when the read ends
        self._vao.release()
        self._vbo.release()
        self._prog.release()
