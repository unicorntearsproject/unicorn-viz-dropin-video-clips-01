"""Background file work for the Video Clips effect.

Opening a clip, probing it and seeking into it each cost tens to hundreds of
milliseconds (59-294 ms to open, 93-392 ms to seek, measured 2026-11-27).
The effect used to do all three on the render thread, which stalled the frame
about 300 ms on activation and 150-200 ms at every clip change.  This module
runs them on a small worker pool; the render thread only polls a future and
uploads the frame that comes back.

Thread safety: a ``cv2.VideoCapture`` is used by one thread at a time.  The
worker opens and seeks it, then hands it over through the future; after that
only the render thread touches it.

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


def open_at(path: Path, frame_index: int) -> tuple[Any, Any, int]:
    """Open *path*, seek to *frame_index* and decode one frame.

    Returns ``(capture, frame, frame_index)`` where ``frame`` is an RGB,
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
    frame = cv2.flip(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 0)
    return cap, frame, frame_index


class ClipLoader:
    """A two-worker pool for one effect instance's file work.

    ``submit`` never blocks.  ``close`` stops accepting work and releases the
    capture of every ``open_at`` result nobody collected, including ones that
    finish after the effect is gone.
    """

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='uv-clip')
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

    def close(self) -> None:
        """Shut down; release captures that were opened but never collected."""
        if self._closed:
            return
        self._closed = True
        for fut in list(self._opens):
            fut.add_done_callback(_release_capture)
        self._opens.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _release_capture(fut: Future) -> None:
    if fut.cancelled() or fut.exception() is not None:
        return
    try:
        fut.result()[0].release()
    except Exception as exc:                       # noqa: BLE001 - teardown path
        log.debug('VideoClips: releasing an uncollected capture failed: %s', exc)
