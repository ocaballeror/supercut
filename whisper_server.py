"""whisper.cpp server management, run as a child of the supercut process.

`WhisperServer` launches whisper-server once -- loading the model a single time --
keeps it warm across every chunk of a run, POSTs audio chunks to it, and drives a
progress bar by parsing the server's console directly. Because the server is our
own child, no inter-process rendezvous (registry, lock, progress file) is needed;
the server lives for the duration of the run and is stopped when it ends.
"""

from __future__ import annotations

import json
import os
import pty
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

# whisper.cpp prints "... progress = NN%" with -pp/--print-progress.
_PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)\s*%")
# ... and each segment as "[hh:mm:ss.mmm --> hh:mm:ss.mmm] text" (per word with
# max_len=1); the end timestamp gives second-level progress within the chunk.
_SEG_RE = re.compile(r"-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]")

# The zero-copy request path requires canonical PCM: mono, 16-bit, 16 kHz --
# exactly what supercut's extract_audio produces. Anything else (e.g. a
# user-supplied --audio) falls back to the ffmpeg slice path.
_WAV_RATE = 16000
_WAV_CHANNELS = 1
_WAV_BITS = 16
_WAV_BYTES_PER_SAMPLE = _WAV_BITS // 8  # 2 bytes per mono sample


def parse_console_line(line: str) -> tuple[str, float] | None:
    """Map one console line to a progress event, or None if it carries none.

    Returns ("sec", seconds) for a segment end timestamp (fine-grained) or
    ("pct", percent) for the coarse percent signal; segment lines take priority.
    """
    seg = _SEG_RE.search(line)
    if seg:
        h, m, s, ms = seg.groups()
        return "sec", ((int(h) * 60 + int(m)) * 60 + int(s)) + int(ms) / 1000.0
    pct = _PROGRESS_RE.search(line)
    if pct:
        return "pct", float(pct.group(1))
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _multipart_prefix(
    fields: dict[str, str], file_field: str, filename: str, boundary: str
) -> bytes:
    """The multipart/form-data bytes that precede the file part's raw content."""
    buf = bytearray()
    for name, value in fields.items():
        buf += f"--{boundary}\r\n".encode()
        buf += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        buf += f"{value}\r\n".encode()
    buf += f"--{boundary}\r\n".encode()
    buf += (
        f'Content-Disposition: form-data; name="{file_field}"; '
        f'filename="{filename}"\r\n'
    ).encode()
    buf += b"Content-Type: audio/wav\r\n\r\n"
    return bytes(buf)


def probe_canonical_wav(path: Path) -> tuple[int, int] | None:
    """Return (data_offset, data_len) if `path` is canonical PCM s16le/mono/16k.

    Walks the RIFF chunk list to locate `fmt ` (to verify the format) and `data`
    (its byte offset and length). Returns None if the file isn't a WAV we can
    safely byte-slice, so the caller takes the ffmpeg fallback.
    """
    try:
        with path.open("rb") as f:
            riff = f.read(12)
            if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
                return None
            fmt_ok = False
            while True:
                head = f.read(8)
                if len(head) < 8:
                    return None
                cid = head[:4]
                size = int.from_bytes(head[4:8], "little")
                if cid == b"fmt ":
                    fmt = f.read(size)
                    if len(fmt) < 16:
                        return None
                    audio_format = int.from_bytes(fmt[0:2], "little")
                    channels = int.from_bytes(fmt[2:4], "little")
                    rate = int.from_bytes(fmt[4:8], "little")
                    bits = int.from_bytes(fmt[14:16], "little")
                    fmt_ok = (
                        audio_format == 1  # PCM
                        and channels == _WAV_CHANNELS
                        and rate == _WAV_RATE
                        and bits == _WAV_BITS
                    )
                    if size % 2:  # RIFF chunks are word-aligned (skip pad byte)
                        f.seek(1, os.SEEK_CUR)
                elif cid == b"data":
                    if not fmt_ok:
                        return None
                    return f.tell(), size
                else:
                    f.seek(size + (size % 2), os.SEEK_CUR)  # skip other chunks
    except OSError:
        return None


def wav_slice_bytes(
    canonical: tuple[int, int], start_s: float, end_s: float
) -> tuple[int, int]:
    """Map a [start_s, end_s) time range to (byte_offset, byte_length) in a WAV.

    `canonical` is the (data_offset, data_len) returned by `probe_canonical_wav`.
    The end is clamped to the data chunk so a range past EOF can't be requested.
    """
    data_start, data_len = canonical
    offset = data_start + int(round(start_s * _WAV_RATE)) * _WAV_BYTES_PER_SAMPLE
    end = data_start + min(
        data_len, int(round(end_s * _WAV_RATE)) * _WAV_BYTES_PER_SAMPLE
    )
    return offset, max(0, end - offset)


def _wav_header(data_len: int) -> bytes:
    """Build a 44-byte canonical PCM WAV header for `data_len` bytes of samples."""
    byte_rate = _WAV_RATE * _WAV_CHANNELS * _WAV_BYTES_PER_SAMPLE
    block_align = _WAV_CHANNELS * _WAV_BYTES_PER_SAMPLE
    return b"".join(
        [
            b"RIFF",
            (36 + data_len).to_bytes(4, "little"),
            b"WAVE",
            b"fmt ",
            (16).to_bytes(4, "little"),  # fmt chunk size
            (1).to_bytes(2, "little"),  # PCM
            _WAV_CHANNELS.to_bytes(2, "little"),
            _WAV_RATE.to_bytes(4, "little"),
            byte_rate.to_bytes(4, "little"),
            block_align.to_bytes(2, "little"),
            _WAV_BITS.to_bytes(2, "little"),
            b"data",
            data_len.to_bytes(4, "little"),
        ]
    )


class _StreamingBody:
    """A read()-able request body: a sequence of in-memory blobs and file byte-ranges.

    Each part is either ``bytes`` (held in memory) or a ``(path, offset, length)``
    tuple read lazily from disk in read()-sized pieces, so memory stays bounded no
    matter how large a chunk's audio is. ``content_length`` is exact, so the POST
    needs no chunked transfer-encoding. This serves both request shapes: a zero-copy
    WAV byte-range (synthesized header + source slice) and a ready WAV file streamed
    as-is, without ever staging the body on disk.
    """

    def __init__(self, parts: list[bytes | tuple[Path, int, int]]):
        self._parts = parts
        self.content_length = sum(
            len(p) if isinstance(p, bytes) else p[2] for p in parts
        )
        self._i = 0  # index of the part currently being emitted
        self._off = 0  # bytes already emitted from that part
        self._fh = None  # open handle for the current file part, if any

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.content_length
        out = bytearray()
        while size > 0 and self._i < len(self._parts):
            piece = self._read_current(size)
            if not piece:  # current part exhausted; move to the next
                self._advance()
                continue
            out += piece
            size -= len(piece)
        return bytes(out)

    def _read_current(self, size: int) -> bytes:
        part = self._parts[self._i]
        if isinstance(part, bytes):
            piece = part[self._off : self._off + size]
        else:
            path, offset, length = part
            if self._fh is None:
                self._fh = path.open("rb")
                self._fh.seek(offset + self._off)
            piece = self._fh.read(min(size, length - self._off))
        self._off += len(piece)
        return piece

    def _advance(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._i += 1
        self._off = 0


def to_segments(payload: dict) -> list[dict]:
    """Normalize a server response's segments to {offsets:{from,to}, text} (ms).

    Handles the schema variations across whisper.cpp builds: native `offsets`
    (ms), OpenAI-style `start`/`end` (seconds), or `t0`/`t1` (centiseconds).
    """
    segments: list[dict] = []
    for seg in payload.get("segments", payload.get("transcription", [])):
        text = (seg.get("text") or "").strip()
        if "offsets" in seg and seg["offsets"]:
            frm, to = seg["offsets"].get("from"), seg["offsets"].get("to")
        elif "start" in seg and "end" in seg:
            frm, to = float(seg["start"]) * 1000, float(seg["end"]) * 1000
        elif "t0" in seg and "t1" in seg:
            frm, to = float(seg["t0"]) * 10, float(seg["t1"]) * 10
        else:
            continue
        if frm is None or to is None:
            continue
        segments.append({"offsets": {"from": int(frm), "to": int(to)}, "text": text})
    return segments


class WhisperServer:
    """A whisper-server child process: load the model once, transcribe chunks.

    The console is tailed on a background thread, which parses each line into a
    progress event and queues it; `transcribe` drains that queue to drive the bar
    while its POST is in flight. The model stays loaded across chunks for the life
    of this object, which owns the child process and tears it down on `stop`.
    """

    def __init__(
        self,
        server_bin: str,
        model: str,
        whisper_args: list[str],
        ready_timeout: float = 600.0,
    ):
        self.server_bin = server_bin
        self.model = model
        self.whisper_args = whisper_args
        self.ready_timeout = ready_timeout
        self.port = _free_port()
        self.proc: subprocess.Popen | None = None
        self._tail: list[str] = []
        self._master_fd = -1
        self._events: "queue.Queue[tuple[str, float]]" = queue.Queue()

    # -- process lifecycle ---------------------------------------------------

    def start(self) -> None:
        print("starting whisper-server", file=sys.stderr)
        # -pr makes whisper print each segment as it's produced (second-level
        # progress). Some builds reject it; fall back to coarse percent progress.
        try:
            self._spawn(["-pr"])
        except RuntimeError:
            print(
                "note: whisper-server rejected the realtime-print flag; progress "
                "will update coarsely (in ~5% steps)",
                file=sys.stderr,
            )
            self._spawn([])

    def _spawn(self, extra_flags: list[str]) -> None:
        """Launch the server process and wait until it accepts connections."""
        cmd = [
            self.server_bin,
            "-m",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-pp",  # print progress to console so we can drive the bar
            *extra_flags,
            *self.whisper_args,
        ]
        master, slave = pty.openpty()
        self._master_fd = master
        self.proc = subprocess.Popen(cmd, stdout=slave, stderr=slave, close_fds=True)
        os.close(slave)
        threading.Thread(target=self._reader, args=(master,), daemon=True).start()
        try:
            self._wait_ready()
        except RuntimeError:
            self.stop()  # clean up the failed process/fd before any retry
            raise

    def _reader(self, fd: int) -> None:
        """Drain the server console, queueing progress events and keeping a tail."""
        buf = b""
        while True:
            try:
                data = os.read(fd, 65536)
            except OSError:  # EIO on PTY close == EOF
                break
            if not data:
                break
            buf += data
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", "replace").rstrip("\r")
                self._tail.append(line)
                del self._tail[:-200]
                event = parse_console_line(line)
                if event:
                    self._events.put(event)

    def _wait_ready(self) -> None:
        deadline = time.time() + self.ready_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                sys.stderr.write("\n".join(self._tail[-40:]) + "\n")
                raise RuntimeError(
                    f"whisper-server exited during startup "
                    f"(code {self.proc.returncode})"
                )
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                    return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("whisper-server did not become ready in time")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._master_fd >= 0:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = -1

    # -- transcription -------------------------------------------------------

    def _drain_events(self) -> None:
        """Discard any queued events (the server is serial, so these are stale)."""
        while True:
            try:
                self._events.get_nowait()
            except queue.Empty:
                return

    def transcribe(
        self,
        bar,
        base: float,
        span: float,
        *,
        chunk_file: Path | None = None,
        byte_range: tuple[Path, int, int] | None = None,
    ) -> list[dict]:
        """POST one chunk and advance the shared `bar` over its `span` seconds.

        The chunk is supplied either as a ready WAV file (`chunk_file`) or as a
        byte range of a canonical source WAV (`byte_range` = (source, offset,
        length)) streamed straight into the request body with no temp copy.
        Exactly one must be given. The chunk's audio starts at 0 within the
        request, so its segment end timestamps (or percent) map to absolute file
        progress by adding `base`. The bar is owned by the caller and spans the
        whole file, so chunks are transparent -- one bar per audio file.
        """
        boundary = uuid.uuid4().hex
        fields = {
            "temperature": "0.0",
            "response_format": "verbose_json",
            "language": "en",  # English only for now; skip auto-detect
            "max_len": "1",  # one word per segment
            "split_on_word": "true",  # split on word boundaries
            "print_realtime": "true",  # emit per-segment lines for fine progress
        }

        # Build the request body, streamed with no temp copy: either a zero-copy
        # byte-range of a canonical source WAV (synthesizing its 44-byte header), or
        # the ready WAV file produced by the ffmpeg fallback, streamed as-is.
        suffix = f"\r\n--{boundary}--\r\n".encode()
        if byte_range is not None:
            source, offset, length = byte_range
            prefix = _multipart_prefix(fields, "file", source.name, boundary)
            body = _StreamingBody(
                [prefix + _wav_header(length), (source, offset, length), suffix]
            )
        else:
            prefix = _multipart_prefix(fields, "file", chunk_file.name, boundary)
            size = chunk_file.stat().st_size
            body = _StreamingBody([prefix, (chunk_file, 0, size), suffix])
        content_length = body.content_length

        # The server processes requests serially; drop any leftover events so the
        # bar only reflects this request's progress.
        self._drain_events()
        result: dict = {}
        error: list[Exception] = []

        def _post() -> None:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.port}/inference",
                    data=body,
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "Content-Length": str(content_length),
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req) as resp:
                    result["json"] = json.loads(resp.read())
            except Exception as exc:  # surfaced after the bar closes
                error.append(exc)

        # daemon=True so a Ctrl-C in the main thread can exit immediately instead
        # of blocking on this in-flight request (the server only replies at the
        # end of a chunk). The abandoned request keeps running on whisper-server,
        # but that's harmless -- it just finishes and is ignored.
        thread = threading.Thread(target=_post, daemon=True)
        thread.start()

        # Drive the bar from queued console events until the POST returns. Events
        # left in the queue when the request finishes are drained first; the final
        # snap to `cap` covers any segment line still buffered in the PTY.
        cap = int(base + span)
        while True:
            try:
                kind, value = self._events.get(timeout=0.2)
            except queue.Empty:
                if not thread.is_alive():
                    break
                continue
            target = base + (value if kind == "sec" else value / 100.0 * span)
            target = min(cap, int(target))
            if target > bar.n:
                bar.update(target - bar.n)
        thread.join()
        if bar.n < cap:
            bar.update(cap - bar.n)

        if error:
            exc = error[0]
            # A request failure never aborts the whole run: skip this chunk (treat
            # it as empty) and carry on. Progress is saved per chunk, so a skipped
            # region isn't retried on resume. The usual cause is the whisper.cpp
            # 1.9.1 VAD bug on a chunk with no speech (zero speech segments -> it
            # language-auto-detects 0-length audio): on some builds the server
            # segfaults (process dies), on others it returns HTTP 500 and stays up.
            # We only respawn when the process actually died.
            died = not self._server_alive()
            if not self._no_speech_in_tail():
                print(
                    f"\nwhisper-server {'died' if died else 'failed'} on this chunk "
                    f"({type(exc).__name__}); skipping it"
                    f"{' and restarting' if died else ''} ...",
                    file=sys.stderr,
                )
                self._dump_console_tail()
            if died:
                self._restart()
            return []

        payload = result.get("json", {})
        segments = to_segments(payload)
        if not segments and payload.get("segments", payload.get("transcription")):
            # The server returned segments we couldn't parse -- a schema mismatch,
            # not silence; surface it. (A genuinely empty result is just no speech.)
            raise RuntimeError(
                "whisper-server returned segments in an unrecognized schema; check "
                "that this build supports the max_len/split_on_word inference params"
            )
        return segments

    def _server_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _no_speech_in_tail(self) -> bool:
        """True if the console shows the known no-speech VAD failure for this chunk.

        Whisper.cpp 1.9.1 mishandles a chunk with zero speech segments: depending
        on the build it then segfaults or returns HTTP 500. Both leave the same
        marker on the console, which we use to log it as benign rather than an error.
        """
        tail = "\n".join(self._tail[-20:])
        return (
            "past the end of the audio" in tail
            or "Final speech segments after filtering: 0" in tail
        )

    def _restart(self) -> None:
        """Bring up a fresh server (new port, clean queue/tail) after a crash."""
        self.stop()
        self.port = _free_port()
        self._events = queue.Queue()
        self._tail = []
        self.start()

    def _dump_console_tail(self) -> None:
        """On error, surface the tail of the server console."""
        if self._tail:
            sys.stderr.write("\n".join(self._tail[-40:]) + "\n")
