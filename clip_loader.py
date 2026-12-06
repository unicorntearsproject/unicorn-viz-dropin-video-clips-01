"""Background file work for the Video Clips effect.

Opening a clip, probing it and seeking into it each cost tens to hundreds of
milliseconds (59-294 ms to open, 93-392 ms to seek, measured 2026-11-27).
The effect used to do all three on the render thread, which stalled the frame
about 300 ms on activation and 150-200 ms at every clip change.  This module
runs them on a small worker pool; the render thread only polls a future and
uploads the frame that comes back.

Decoding runs here too (audit P2-1): the render thread asks for a clip's next
frame with ``read_next`` and uploads the result a frame or so later, so a
decode, a color conversion or a loop restart (a seek back to the first frame,
up to 78 ms) never lands on the render thread.  Frames come back as RGBA,
which this GPU uploads 2-3x faster than 3-channel RGB (audit 2026-11-27).

Thread safety: a ``cv2.VideoCapture`` is used by one thread at a time.  The
worker opens and seeks it, then hands it over through the future.  After
that, the render thread owns it and lends it to exactly one ``read_next``
at a time; it never touches a capture while a read on it is in flight, and a
capture released while a read is in flight is released when that read ends
(``release_after``).

Not an effect module: it holds no ``BaseEffect`` subclass, so effect discovery
loads it and finds nothing.
"""
from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, NamedTuple

log = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore


class ClipMeta(NamedTuple):
    """Immutable, shareable metadata for a single clip file."""

    path: Path
    name: str
    fps: float
    frame_count: int
    size: tuple[int, int]


# Probed metadata keyed by resolved file path; shared by every effect instance.
# Written from worker threads: a duplicate probe of the same file is harmless.
META_CACHE: dict[str, ClipMeta] = {}


def probe_meta(path: Path) -> ClipMeta:
    """Probe (and cache) immutable clip metadata.  Opens the file."""
    key = str(path.resolve() if path.exists() else path)
    cached = META_CACHE.get(key)
    if cached is not None:
        return cached
    if cv2 is None:
        raise RuntimeError('opencv-python-headless is required for VideoClips')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'failed to open {path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0.0:
        fps = 30.0
    if frame_count <= 0:
        frame_count = max(1, int(fps * 10.0))
    if width <= 0 or height <= 0:
        width, height = 1, 1
    meta = ClipMeta(path=path, name=path.stem, fps=fps,
                    frame_count=frame_count, size=(width, height))
    META_CACHE[key] = meta
    return meta


def probe_group(paths: list[Path]) -> list[ClipMeta]:
    """Probe every file of a group, skipping the ones that will not open."""
    metas: list[ClipMeta] = []
    for path in paths:
        try:
            metas.append(probe_meta(path))
        except Exception as exc:                   # noqa: BLE001 - one bad file
            log.warning('VideoClips: failed to probe %s: %s', path, exc)
    return metas


def to_upload(frame: Any) -> Any:
    """Convert a decoded BGR frame to the RGBA, bottom-up, contiguous ``uint8``
    array the effect uploads as-is (no ``tobytes()`` copy)."""
    return cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA), 0)


def read_next(cap: Any, target: int, count: int) -> tuple[Any, int]:
    """Advance *cap* by *count* frames and return ``(frame, frame_index)``.

    The first ``count - 1`` frames are only grabbed (decoded, not converted),
    so a render loop running slower than the clip catches up instead of
    playing it in slow motion.  At the end of the file the capture is
    rewound and its first frame returned as index 0: the loop restart.
    ``frame`` is ready for upload (see ``to_upload``), or ``None`` when even
    the first frame cannot be read.
    """
    ok = True
    for _ in range(count - 1):
        if not cap.grab():
            ok = False
            break
    frame = None
    if ok:
        ok, frame = cap.read()
    if not ok or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
        target = 0
    if not ok or frame is None:
        return None, target
    return to_upload(frame), target


def open_at(path: Path, frame_index: int) -> tuple[Any, Any, int]:
    """Open *path*, seek to *frame_index* and decode one frame.

    Returns ``(capture, frame, frame_index)`` where ``frame`` is an RGBA,
    bottom-up ``uint8`` array ready for a texture upload, or ``None`` when the
    file opened but gave no picture.  Raises ``RuntimeError`` when the file
    cannot be opened.
    """
    if cv2 is None:
        raise RuntimeError('opencv-python-headless is required for VideoClips')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'failed to open {path}')
    if frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    if (not ok or frame is None) and frame_index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # past the real end: start over
        ok, frame = cap.read()
        frame_index = 0
    if not ok or frame is None:
        return cap, None, 0
    return cap, to_upload(frame), frame_index


class ClipLoader:
    """Two small worker pools for one effect instance's file work.

    Opens and probes share one two-worker pool; frame reads get their own two
    workers, so a slow open of an upcoming clip never holds back the
    pictures on screen.  Nothing here blocks the caller.  ``close`` stops
    accepting work and releases the capture of every ``open_at`` result
    nobody collected, including ones that finish after the effect is gone.
    """

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='uv-clip')
        self._reads = ThreadPoolExecutor(max_workers=2, thread_name_prefix='uv-clip-read')
        self._opens: set[Future] = set()
        self._closed = False

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        """Run ``fn(*args)`` on a worker."""
        return self._pool.submit(fn, *args)

    def open_clip(self, path: Path, frame_index: int,
                  opener: Callable[[Path, int], tuple[Any, Any, int]] = open_at) -> Future:
        """Open and seek a clip on a worker; the result owns a live capture."""
        fut = self._pool.submit(opener, path, frame_index)
        self._opens.add(fut)
        return fut

    def collected(self, fut: Future) -> None:
        """The render thread took ownership of this future's capture."""
        self._opens.discard(fut)

    def abandon(self, fut: Future) -> None:
        """Nobody will collect this open: release its capture when it ends."""
        self._opens.discard(fut)
        fut.add_done_callback(_release_capture)

    def read_frame(self, cap: Any, target: int, count: int,
                   reader: Callable[[Any, int, int], tuple[Any, int]] = read_next) -> Future:
        """Read a clip's next frame on a read worker (see ``read_next``)."""
        return self._reads.submit(reader, cap, target, count)

    def release(self, cap: Any, after: Future | None = None) -> None:
        """Release *cap* off the caller's thread.

        With *after*, the capture is still lent to that read: it is released
        once the read finishes (or is cancelled), on whichever thread ends it.
        """
        if after is not None:
            after.add_done_callback(lambda _fut: _release(cap))
        elif self._closed:
            _release(cap)
        else:
            self._reads.submit(_release, cap)

    def close(self) -> None:
        """Shut down; release captures that were opened but never collected."""
        if self._closed:
            return
        self._closed = True
        for fut in list(self._opens):
            fut.add_done_callback(_release_capture)
        self._opens.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._reads.shutdown(wait=False, cancel_futures=True)


def _release(cap: Any) -> None:
    try:
        cap.release()
    except Exception as exc:                       # noqa: BLE001 - teardown path
        log.debug('VideoClips: releasing a capture failed: %s', exc)


def _release_capture(fut: Future) -> None:
    if fut.cancelled() or fut.exception() is not None:
        return
    try:
        fut.result()[0].release()
    except Exception as exc:                       # noqa: BLE001 - teardown path
        log.debug('VideoClips: releasing an uncollected capture failed: %s', exc)
