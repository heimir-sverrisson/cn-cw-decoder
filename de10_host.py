"""Host CLI for streaming CW audio and STFT frames to DE10-Lite JTAG-UART."""

from __future__ import annotations

import argparse
import base64
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from cw_features import FRONTEND_SAMPLE_RATE, StreamingCwFrontend
from cw_tokenizer import compute_cer
from morse_generator import normalize_qso_prosigns
from pack_de10_roms import (
    UFM_MAGIC_U32,
    compute_ufm_hash_u32,
    unpack_u64_to_8x_i8,
)
from wav_spectrogram import load_wav_mono

logger = logging.getLogger(__name__)

BANNER_PREFIXES: Final[tuple[str, ...]] = (
    "juart-terminal:",
    "nios2-terminal:",
)
PCM_BLOCK_SAMPLES: Final[int] = 24
FAST_PCM_SYNC_BLOCKS: Final[int] = 8
FAST_STFT_SYNC_FRAMES: Final[int] = 16
MODEL_BLOCK_WORDS: Final[int] = 12
MODEL_SYNC_LINES: Final[int] = 24
DEFAULT_UFM_HEX_PATH: Final[Path] = Path("de10/rom/weights_ufm_32b.hex")
DEFAULT_TAIL_SECONDS: Final[float] = 1.0


class LineTransport(Protocol):
    """Protocol for line-oriented JTAG-UART host transports."""

    def write_line(self, line: str) -> None:
        """Send one newline-terminated ASCII command to the FPGA."""

    def read_line(self, timeout_s: float) -> str | None:
        """Read one response line from the FPGA, or None on timeout."""

    def close(self) -> None:
        """Terminate transport session cleanly."""


class SubprocessJtagTransport:
    """LineTransport backed by Intel juart-terminal or nios2-terminal."""

    def __init__(
        self,
        binary: str,
        cable: int | None = None,
        instance: int = 0,
    ) -> None:
        cmd: list[str] = [binary]
        is_juart = Path(binary).name.startswith("juart")
        if cable is not None:
            cmd.extend(
                ["--cable", str(cable)] if is_juart else ["-c", str(cable)]
            )
        cmd.extend(
            ["--instance", str(instance)]
            if is_juart
            else ["-i", str(instance)]
        )

        self._proc: subprocess.Popen[str] = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._lines: queue.Queue[str] = queue.Queue()
        self._ready_event: threading.Event = threading.Event()
        self._closed: bool = False
        self._reader: threading.Thread = threading.Thread(
            target=self._pump_stdout,
            daemon=True,
        )
        self._reader.start()

    def _pump_stdout(self) -> None:
        """Read stdout lines asynchronously and filter tool banners."""
        assert self._proc.stdout is not None
        for raw in self._proc.stdout:
            # Drop NULs/control chars so stray link bytes never hide a reply
            clean = "".join(
                ch for ch in raw.rstrip("\r\n") if ch >= " " or ch == "\t"
            ).strip()
            if not clean:
                continue
            if clean.startswith(BANNER_PREFIXES):
                logger.info("%s", clean)
                if "Ctrl-C" in clean:
                    self._ready_event.set()
                continue
            self._ready_event.set()
            self._lines.put(clean)

    def wait_until_ready(self, timeout_s: float = 5.0) -> None:
        """Block until juart-terminal prints its ready banner on stdout."""
        self._ready_event.wait(timeout=max(0.05, timeout_s))
        time.sleep(0.15)

    def write_line(self, line: str) -> None:
        """Write an ASCII command line and flush stdin pipe."""
        if self._closed or self._proc.stdin is None:
            raise RuntimeError("JTAG-UART transport is closed")
        payload = line if line.endswith("\n") else f"{line}\n"
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

    def read_line(self, timeout_s: float) -> str | None:
        """Pop next non-banner FPGA response line within timeout_s."""
        try:
            return self._lines.get(timeout=max(0.0005, timeout_s))
        except queue.Empty:
            return None

    def close(self) -> None:
        """Close stdin and terminate the JTAG terminal subprocess."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            self._proc.terminate()
            self._proc.wait(timeout=1.5)
        except OSError, subprocess.TimeoutExpired:
            self._proc.kill()


def find_jtag_terminal_binary(explicit: str | None = None) -> str:
    """Locate juart-terminal or nios2-terminal on PATH or near quartus_sh."""
    if explicit is not None:
        found_exp = shutil.which(explicit)
        if found_exp is not None:
            return found_exp
        if Path(explicit).is_file():
            return explicit
        raise FileNotFoundError(f"JTAG terminal binary not found: {explicit}")

    for name in ("juart-terminal", "nios2-terminal"):
        hit = shutil.which(name)
        if hit is not None:
            return hit

    qsh = shutil.which("quartus_sh")
    if qsh is not None:
        qbin = Path(qsh).resolve().parent
        rel_candidates = (
            qbin / "juart-terminal",
            qbin / "../sopc_builder/bin/juart-terminal",
            qbin / "../../nios2eds/bin/nios2-terminal",
            qbin / "../../riscfree/debugger/juart-terminal/juart-terminal",
        )
        for cand in rel_candidates:
            if cand.is_file():
                return str(cand.resolve())

    raise FileNotFoundError(
        "Could not locate juart-terminal or nios2-terminal. "
        "Pass --terminal /path/to/juart-terminal."
    )


def format_stft_frame_cmd(
    frame_i8: Sequence[int] | NDArray[np.int8],
    quiet: bool = False,
) -> str:
    """Encode 16 int8 STFT bins [0..127] into 'F <32hex>' or 'S <32hex>'."""
    vals = [int(v) for v in frame_i8]
    if len(vals) != 16:
        raise ValueError(f"Expected 16 STFT bins, got {len(vals)}")
    hex_body = "".join(f"{v & 0xFF:02x}" for v in vals)
    prefix = "S" if quiet else "F"
    return f"{prefix} {hex_body}"


def format_pcm_block_cmds(pcm_i16: NDArray[np.int16]) -> list[str]:
    """Pack signed 16-bit PCM array into Base64 'W <b64>' & 'A <4hex>' cmds."""
    flat = np.asarray(pcm_i16, dtype="<i2").reshape(-1)
    cmds: list[str] = []
    idx = 0
    n_total = int(flat.size)

    while idx + 3 <= n_total:
        chunk_len = min(PCM_BLOCK_SAMPLES, ((n_total - idx) // 3) * 3)
        raw_bytes = flat[idx : idx + chunk_len].tobytes()
        b64_str = base64.b64encode(raw_bytes).decode("ascii")
        cmds.append(f"W {b64_str}")
        idx += chunk_len

    while idx < n_total:
        val = int(flat[idx]) & 0xFFFF
        cmds.append(f"A {val:04x}")
        idx += 1
    return cmds


def format_model_load_cmds(
    words_u32: Sequence[int] | NDArray[np.uint32],
) -> list[str]:
    """Pack 32-bit 'CW12' model image words into 'L <b64>' & 'U <8hex>'."""
    flat = np.asarray(words_u32, dtype="<u4").reshape(-1)
    cmds: list[str] = []
    idx = 0
    n_total = int(flat.size)

    while idx + 3 <= n_total:
        chunk_len = min(MODEL_BLOCK_WORDS, ((n_total - idx) // 3) * 3)
        raw_bytes = flat[idx : idx + chunk_len].tobytes()
        b64_str = base64.b64encode(raw_bytes).decode("ascii")
        cmds.append(f"L {b64_str}")
        idx += chunk_len

    while idx < n_total:
        val = int(flat[idx]) & 0xFFFFFFFF
        cmds.append(f"U {val:08X}")
        idx += 1
    return cmds


def load_ufm_hex_words(hex_path: str | Path) -> NDArray[np.uint32]:
    """Load and validate a 32-bit 'CW12' UFM/JTAG model image (.hex)."""
    path = Path(hex_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model UFM hex image not found: {path}")
    words = [
        int(ln.strip(), 16) & 0xFFFFFFFF
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(words) < 4 or words[0] != UFM_MAGIC_U32:
        raise ValueError(
            f"Invalid 'CW12' model image header in {path} (len={len(words)})"
        )
    calc_hash = compute_ufm_hash_u32(words[4:])
    if calc_hash != words[3]:
        raise ValueError(
            f"Corrupt 'CW12' digest in {path}: "
            f"header={words[3]:08X} != calc={calc_hash:08X}"
        )
    return np.asarray(words, dtype=np.uint32)


def parse_status_reply(reply: str) -> tuple[bool, bool, str] | None:
    """Parse 'STAT <M><S> <8hex>' into (model_ready, sdram_ready, hash_hex)."""
    tokens = reply.strip().split()
    if len(tokens) != 3 or tokens[0] != "STAT" or len(tokens[1]) != 2:
        return None
    flags, hash_tok = tokens[1], tokens[2].upper()
    if flags[0] not in ("0", "1") or flags[1] not in ("0", "1"):
        return None
    if len(hash_tok) != 8:
        return None
    try:
        int(hash_tok, 16)
    except ValueError:
        return None
    return (flags[0] == "1", flags[1] == "1", hash_tok)


def parse_decoded_char_from_reply(reply: str) -> str:
    """Extract emitted CW character from 'F_OK <PK> <HH> ...' or 'D <HH>'."""
    tokens = reply.strip().split()
    hex_tok: str | None = None
    if len(tokens) >= 3 and tokens[0] == "F_OK":
        hex_tok = tokens[2]
    elif len(tokens) >= 2 and tokens[0] == "D":
        hex_tok = tokens[1]

    if hex_tok is None or len(hex_tok) != 2:
        return ""
    try:
        code = int(hex_tok, 16)
    except ValueError:
        return ""
    return chr(code) if 32 <= code <= 126 else ""


def load_packed_stft_hex(hex_path: str | Path) -> NDArray[np.int8]:
    """Read golden_stft_64b.hex (2x 64-bit words/frame) into (T, 16) int8."""
    path = Path(hex_path)
    if not path.is_file():
        raise FileNotFoundError(f"Packed STFT hex file not found: {path}")
    words = [
        int(ln.strip(), 16)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(words) % 2 != 0:
        raise ValueError(
            f"Expected even number of 64-bit words in {path}, got {len(words)}"
        )
    rows: list[list[int]] = []
    for idx in range(0, len(words), 2):
        lo = unpack_u64_to_8x_i8(words[idx])
        hi = unpack_u64_to_8x_i8(words[idx + 1])
        rows.append(lo + hi)
    return np.asarray(rows, dtype=np.int8)


def load_wav_pcm16(
    wav_path: str | Path,
    tail_s: float = DEFAULT_TAIL_SECONDS,
) -> NDArray[np.int16]:
    """Load an 8 kHz .wav(.gz) file into signed 16-bit PCM with tail pad."""
    rate, samples = load_wav_mono(wav_path)
    if rate != FRONTEND_SAMPLE_RATE:
        raise ValueError(
            f"Expected {FRONTEND_SAMPLE_RATE} Hz audio, got {rate} Hz"
        )
    tail_n = max(0, int(round(tail_s * FRONTEND_SAMPLE_RATE)))
    padded = (
        np.concatenate((samples, np.zeros(tail_n, dtype=np.float32)))
        if tail_n > 0
        else samples
    )
    return np.round(np.clip(padded, -1.0, 1.0) * 32767.0).astype(np.int16)


def extract_wav_stft_int8(
    wav_path: str | Path,
    tail_s: float = DEFAULT_TAIL_SECONDS,
) -> NDArray[np.int8]:
    """Extract causal 16-bin INT8 [0..127] STFT frames from a .wav(.gz) QSO."""
    fe = StreamingCwFrontend()
    rate, samples = load_wav_mono(wav_path)
    if rate != fe.config.sample_rate:
        raise ValueError(
            f"Expected {fe.config.sample_rate} Hz audio, got {rate} Hz"
        )
    tail_n = max(0, int(round(tail_s * fe.config.sample_rate)))
    padded = (
        np.concatenate((samples, np.zeros(tail_n, dtype=np.float32)))
        if tail_n > 0
        else samples
    )
    stft_f32 = fe.extract_features(padded, pad_end=True)
    return np.clip(np.round(stft_f32 * 127.0), 0, 127).astype(np.int8)


class De10HostClient:
    """High-level command client for the DE10-Lite CW FPGA decoder."""

    def __init__(
        self,
        transport: LineTransport,
        timeout_s: float = 15.0,
    ) -> None:
        self._tr: LineTransport = transport
        self._timeout_s: float = timeout_s

    def __enter__(self) -> De10HostClient:
        """Enter managed transport session."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close underlying JTAG-UART transport."""
        self.close()

    def close(self) -> None:
        """Close the transport connection."""
        self._tr.close()

    def ping(self) -> str:
        """Send PING ('P') and verify 'OK DE10 CW' reply (with retry)."""
        step_wait = max(0.01, self._timeout_s / 2.0)
        for attempt in range(2):
            if attempt > 0:
                self._tr.write_line("")
            self._tr.write_line("P")
            deadline = time.monotonic() + step_wait
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                resp = self._tr.read_line(rem)
                if resp is None:
                    break
                if resp.startswith("OK DE10"):
                    return resp
        raise TimeoutError("Timed out waiting for DE10-Lite PING reply")

    def reset_board(self) -> str:
        """Send RESET ('R') to clear marquee, S-meter, DSP, CTC, and FIFOs."""
        step_wait = max(0.01, self._timeout_s / 2.0)
        for attempt in range(2):
            if attempt > 0:
                self._tr.write_line("")
            self._tr.write_line("R")
            deadline = time.monotonic() + step_wait
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                resp = self._tr.read_line(rem)
                if resp is None:
                    break
                if resp.startswith("OK RST"):
                    return resp
        raise TimeoutError("Timed out waiting for DE10-Lite RESET reply")

    def query_status(self) -> tuple[bool, bool, str]:
        """Query ('Q') -> (model_ready, sdram_init_done, hash_8hex)."""
        step_wait = max(0.01, self._timeout_s / 2.0)
        for attempt in range(2):
            if attempt > 0:
                self._tr.write_line("")
            self._tr.write_line("Q")
            deadline = time.monotonic() + step_wait
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                resp = self._tr.read_line(rem)
                if resp is None:
                    break
                parsed = parse_status_reply(resp)
                if parsed is not None:
                    return parsed
        raise TimeoutError("Timed out waiting for DE10-Lite STATUS ('Q')")

    def _begin_model_load(self) -> None:
        """Send 'B' command and wait for 'OK B' ack from cmd_parser."""
        self._tr.write_line("B")
        deadline = time.monotonic() + self._timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            resp = self._tr.read_line(rem)
            if resp is None:
                break
            if resp.startswith("OK B"):
                return
        raise TimeoutError("Timed out waiting for DE10-Lite 'OK B' reply")

    def upload_model_image(
        self,
        words_u32: Sequence[int] | NDArray[np.uint32],
        sync_every: int = MODEL_SYNC_LINES,
    ) -> str:
        """Stream a 32-bit 'CW12' model image into SDRAM Bank 0 & M9K RAMs."""
        arr = np.asarray(words_u32, dtype=np.uint32).reshape(-1)
        if arr.size < 4 or int(arr[0]) != UFM_MAGIC_U32:
            raise ValueError("upload_model_image requires a 'CW12' image")
        expected_hash = f"{int(arr[3]) & 0xFFFFFFFF:08X}"
        self._begin_model_load()

        cmds = format_model_load_cmds(arr)
        stride = max(1, int(sync_every))
        unsynced = 0
        sink_chars: list[str] = []
        for cmd in cmds:
            self._tr.write_line(cmd)
            unsynced += 1
            if unsynced >= stride:
                self._sync_ping_barrier(sink_chars, None)
                unsynced = 0
        if unsynced > 0:
            self._sync_ping_barrier(sink_chars, None)

        model_ok, sdram_ok, got_hash = self.query_status()
        if not (sdram_ok and model_ok and got_hash == expected_hash):
            raise RuntimeError(
                f"Model upload verification failed: model_ok={model_ok} "
                f"sdram_ok={sdram_ok} hash={got_hash} (exp {expected_hash})"
            )
        return got_hash

    def ensure_model_loaded(
        self,
        ufm_hex_path: str | Path = DEFAULT_UFM_HEX_PATH,
    ) -> str:
        """Auto-upload 'CW12' weights if volatile .sof booted blank UFM."""
        model_ok, sdram_ok, got_hash = self.query_status()
        if not sdram_ok:
            raise RuntimeError("DE10-Lite SDRAM controller not initialized")
        if model_ok:
            return got_hash
        words = load_ufm_hex_words(ufm_hex_path)
        logger.info(
            "Volatile .sof detected (STAT 01); uploading %d-word C=128 model "
            "from %s...",
            words.size,
            ufm_hex_path,
        )
        t0 = time.monotonic()
        loaded_hash = self.upload_model_image(words)
        logger.info(
            "Uploaded & verified C=128 model (%s) in %.2f s.",
            loaded_hash,
            time.monotonic() - t0,
        )
        return loaded_hash

    def send_marquee(
        self,
        text: str,
        char_delay_s: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[str]:
        """Scroll text onto DE10-Lite HEX5..0 immediately or as a ticker."""
        replies: list[str] = []
        if char_delay_s <= 0.0:
            self._tr.write_line(f"M {text}")
            resp = self._tr.read_line(self._timeout_s)
            if resp is not None:
                replies.append(resp)
            return replies

        for ch in text:
            self._tr.write_line(f"M {ch}")
            resp = self._tr.read_line(self._timeout_s)
            if resp is not None:
                replies.append(resp)
            sleep_fn(char_delay_s)
        return replies

    def listen(
        self,
        duration_s: float = 0.0,
        on_char: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> str:
        """Collect autonomous 'D <HH> <C>' chars (SW[0] = 1 A0 audio mode).

        Runs for duration_s seconds (0 = until KeyboardInterrupt) and returns
        the decoded transcript.
        """
        chars: list[str] = []
        deadline = clock() + duration_s if duration_s > 0.0 else None
        try:
            while True:
                if deadline is not None:
                    rem = deadline - clock()
                    if rem <= 0.0:
                        break
                    wait_s = min(0.25, rem)
                else:
                    wait_s = 0.25
                resp = self._tr.read_line(wait_s)
                if resp is None:
                    continue
                ch = parse_decoded_char_from_reply(resp)
                if ch:
                    chars.append(ch)
                    if on_char is not None:
                        on_char(ch)
                else:
                    logger.debug("Ignoring unexpected line: %r", resp)
        except KeyboardInterrupt:
            pass
        return "".join(chars)

    def _sync_ping_barrier(
        self,
        chars: list[str],
        on_char: Callable[[str], None] | None,
    ) -> None:
        """Send 'P' barrier and drain any 'D <HH>' chars until 'OK DE10 CW'."""
        self._tr.write_line("P")
        while True:
            resp = self._tr.read_line(self._timeout_s)
            if resp is None:
                raise TimeoutError(
                    "Timed out waiting for DE10-Lite sync barrier"
                )
            ch = parse_decoded_char_from_reply(resp)
            if ch:
                chars.append(ch)
                if on_char is not None:
                    on_char(ch)
            if resp.startswith("OK DE10"):
                return
            if not ch:
                logger.debug("Ignoring unexpected line: %r", resp)

    def _collect_reply(
        self,
        replies: list[str],
        on_char: Callable[[str], None] | None,
    ) -> None:
        """Read one frame reply and invoke on_char if a CW symbol arrived."""
        resp = self._tr.read_line(self._timeout_s)
        if resp is None:
            return
        replies.append(resp)
        ch = parse_decoded_char_from_reply(resp)
        if ch and on_char is not None:
            on_char(ch)

    def stream_stft_frames(
        self,
        frames_i8: NDArray[np.int8],
        frame_delay_s: float = 0.008,
        max_inflight: int = 1,
        on_char: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[str]:
        """Stream (T, 16) INT8 STFT frames with 'F_OK' replies."""
        if frames_i8.ndim != 2 or frames_i8.shape[1] != 16:
            raise ValueError(
                f"Expected STFT array (T, 16), got {frames_i8.shape}"
            )
        window = max(1, int(max_inflight))
        replies: list[str] = []
        inflight = 0

        for row in frames_i8:
            self._tr.write_line(format_stft_frame_cmd(row, quiet=False))
            inflight += 1
            if inflight >= window:
                self._collect_reply(replies, on_char)
                inflight -= 1
            if frame_delay_s > 0.0:
                sleep_fn(frame_delay_s)

        while inflight > 0:
            self._collect_reply(replies, on_char)
            inflight -= 1
        return replies

    def decode_stft_frames(
        self,
        frames_i8: NDArray[np.int8],
        fast: bool = False,
        on_char: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> str:
        """Reset TCN state, stream STFT frames, and return decoded CW text."""
        if frames_i8.ndim != 2 or frames_i8.shape[1] != 16:
            raise ValueError(
                f"Expected STFT array (T, 16), got {frames_i8.shape}"
            )
        self.reset_board()
        chars: list[str] = []

        if not fast:

            def _handle(ch: str) -> None:
                chars.append(ch)
                if on_char is not None:
                    on_char(ch)

            self.stream_stft_frames(
                frames_i8,
                frame_delay_s=0.008,
                max_inflight=1,
                on_char=_handle,
                sleep_fn=sleep_fn,
            )
            return " ".join("".join(chars).split())

        # Fast quiet-STFT streaming ('S <32hex>') into 8 KiB JTAG-UART RX FIFO
        unsynced = 0
        for row in frames_i8:
            self._tr.write_line(format_stft_frame_cmd(row, quiet=True))
            unsynced += 1
            if unsynced >= FAST_STFT_SYNC_FRAMES:
                self._sync_ping_barrier(chars, on_char)
                unsynced = 0
        if unsynced > 0:
            self._sync_ping_barrier(chars, on_char)
        return " ".join("".join(chars).split())

    def decode_pcm_samples(
        self,
        pcm_i16: NDArray[np.int16],
        fast: bool = False,
        on_char: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> str:
        """Stream 8 kHz 16-bit PCM audio through DE10 on-chip STFT+AGC+TCN."""
        self.reset_board()
        cmds = format_pcm_block_cmds(pcm_i16)
        chars: list[str] = []
        sync_every = FAST_PCM_SYNC_BLOCKS if fast else 16
        block_delay = 0.0 if fast else (PCM_BLOCK_SAMPLES / 8000.0)
        unsynced = 0

        for cmd in cmds:
            self._tr.write_line(cmd)
            unsynced += 1
            if block_delay > 0.0 and cmd.startswith("W "):
                sleep_fn(block_delay)
            if unsynced >= sync_every:
                self._sync_ping_barrier(chars, on_char)
                unsynced = 0

        if unsynced > 0:
            self._sync_ping_barrier(chars, on_char)
        return " ".join("".join(chars).split())

    def run_diagnostics(
        self,
        ufm_hex_path: Path | None = None,
    ) -> list[tuple[str, bool, float]]:
        """Run 8 escalating SDRAM/model/JTAG-UART/DSP/TCN hardware probes."""
        results: list[tuple[str, bool, float]] = []
        t0_q = time.monotonic()
        try:
            model_ok, sdram_ok, _ = self.query_status()
            if not sdram_ok:
                dt_q = (time.monotonic() - t0_q) * 1000.0
                results.append(("0. SDRAM & Model Status ('Q')", False, dt_q))
                return results
            if not model_ok and ufm_hex_path is not None:
                if ufm_hex_path.is_file():
                    self.ensure_model_loaded(ufm_hex_path)
                    model_ok = True
            dt_q = (time.monotonic() - t0_q) * 1000.0
            results.append(("0. SDRAM & Model Status ('Q')", model_ok, dt_q))
            if not model_ok:
                return results
        except TimeoutError, RuntimeError:
            dt_q = (time.monotonic() - t0_q) * 1000.0
            results.append(("0. SDRAM & Model Status ('Q')", False, dt_q))
            return results

        probes: list[tuple[str, list[str]]] = [
            ("1. PING ('P')", []),
            ("2. Single hex PCM ('A 0100')", ["A 0100"]),
            ("3. 16x hex PCM ('A 0100' x16)", ["A 0100"] * 16),
            ("4. 128x hex PCM -> Frame 0 STFT+AGC+TCN", ["A 0100"] * 128),
            ("5. Short 8-char Base64 ('W AAAAAAAA')", ["W AAAAAAAA"]),
            ("6. Full 64-char Base64 ('W ' + 64x'A')", [f"W {'A' * 64}"]),
            ("7. Burst 8x 64-char Base64 (538 B)", [f"W {'A' * 64}"] * 8),
        ]
        self.reset_board()
        chars: list[str] = []
        for label, cmds in probes:
            t0 = time.monotonic()
            try:
                for idx, cmd in enumerate(cmds):
                    self._tr.write_line(cmd)
                    if len(cmds) >= 32 and (idx + 1) % 16 == 0:
                        self._sync_ping_barrier(chars, None)
                self._sync_ping_barrier(chars, None)
                dt_ms = (time.monotonic() - t0) * 1000.0
                results.append((label, True, dt_ms))
            except TimeoutError:
                dt_ms = (time.monotonic() - t0) * 1000.0
                results.append((label, False, dt_ms))
                break
        return results


def infer_reference_text(
    wav_path: Path,
    explicit_ref: Path | None,
) -> str | None:
    """Locate matching QSO .txt transcript and normalize prosigns."""
    if explicit_ref is not None:
        raw = explicit_ref.read_text(encoding="utf-8").strip()
        return normalize_qso_prosigns(raw)
    name = wav_path.name
    for suffix in (".wav.gz", ".wav"):
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            cand = Path("samples") / f"{stem}.txt"
            if cand.is_file():
                raw = cand.read_text(encoding="utf-8").strip()
                return normalize_qso_prosigns(raw)
    return None


def _print_live_char(ch: str) -> None:
    """Write a single decoded CW character to stdout immediately."""
    sys.stdout.write(ch)
    sys.stdout.flush()


def _run_diagnostics(
    client: De10HostClient,
    weights_hex: Path,
) -> None:
    """Print escalating JTAG-UART probe results and SW[9] LED decode guide."""
    for label, ok, dt_ms in client.run_diagnostics(ufm_hex_path=weights_hex):
        status = "PASS" if ok else "FAIL"
        print(f"{status} {label} ({dt_ms:.1f} ms)")
        if not ok:
            print(
                "Tip: Flip SW[9] UP and check LEDR[9:3] "
                "(9=rx_ready, 8=dsp_busy, 7=tcn_busy, "
                "6=pcm_valid, 5=pcm_ready, 4=sdram_ok, 3=model_ready)."
            )


def _run_pcm_wav_decode(
    client: De10HostClient,
    args: argparse.Namespace,
) -> None:
    """Stream raw 8 kHz 16-bit PCM audio from .wav(.gz) to DE10 DSP+TCN."""
    assert args.wav is not None
    pcm16 = load_wav_pcm16(args.wav)
    if args.max_frames > 0:
        max_samples = 128 + max(0, args.max_frames - 1) * 64
        pcm16 = pcm16[:max_samples]
    audio_dur_s = float(pcm16.size) / float(FRONTEND_SAMPLE_RATE)
    logger.info(
        "Streaming %d PCM samples (%.1f s audio) from %s to on-chip STFT+TCN "
        "(fast=%s)...",
        pcm16.size,
        audio_dur_s,
        args.wav,
        args.fast,
    )
    t0 = time.monotonic()
    transcript = client.decode_pcm_samples(
        pcm16,
        fast=bool(args.fast),
        on_char=_print_live_char,
    )
    elapsed_s = max(1e-6, time.monotonic() - t0)
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.info(
        "On-chip STFT+TCN decoded %.1f s audio in %.2f s (%.2fx real-time): "
        "%s",
        audio_dur_s,
        elapsed_s,
        audio_dur_s / elapsed_s,
        transcript,
    )
    ref_txt = infer_reference_text(args.wav, args.ref_text)
    if ref_txt is not None:
        cer = compute_cer(ref_txt, transcript) * 100.0
        logger.info("End-to-end DE10-Lite PCM->Text CER: %.2f%%", cer)


def _run_host_stft_wav_decode(
    client: De10HostClient,
    args: argparse.Namespace,
) -> None:
    """Extract STFT frames on host PC and decode on DE10-Lite TCN."""
    assert args.decode_wav is not None
    frames = extract_wav_stft_int8(args.decode_wav)
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    logger.info(
        "Streaming %d host-extracted STFT frames from %s (fast=%s)...",
        len(frames),
        args.decode_wav,
        args.fast,
    )
    t0 = time.monotonic()
    transcript = client.decode_stft_frames(
        frames,
        fast=bool(args.fast),
        on_char=_print_live_char,
    )
    elapsed_s = max(1e-6, time.monotonic() - t0)
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.info(
        "Decoded %d STFT frames in %.2f s (%.1f fps = %.2fx real-time): %s",
        len(frames),
        elapsed_s,
        len(frames) / elapsed_s,
        (len(frames) / 125.0) / elapsed_s,
        transcript,
    )
    ref_txt = infer_reference_text(args.decode_wav, args.ref_text)
    if ref_txt is not None:
        cer = compute_cer(ref_txt, transcript) * 100.0
        logger.info("Hardware DE10-Lite CER vs reference: %.2f%%", cer)


def _run_demo_stft(
    client: De10HostClient,
    args: argparse.Namespace,
) -> None:
    """Stream packed golden STFT frames and print FPGA-decoded CW."""
    frames = load_packed_stft_hex(args.demo_stft)
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    transcript = client.decode_stft_frames(
        frames,
        fast=bool(args.fast),
        on_char=_print_live_char,
    )
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.info(
        "Decoded %d golden STFT frames -> %r",
        len(frames),
        transcript,
    )


def _run_listen(client: De10HostClient, duration_s: float) -> None:
    """Print CW decoded on-chip from live Arduino A0 audio (SW[0] UP)."""
    logger.info(
        "Listening for CW decoded from Arduino A0 audio (SW[0] must be UP)%s",
        "" if duration_s <= 0.0 else f" for {duration_s:.0f} s",
    )
    transcript = client.listen(duration_s=duration_s, on_char=_print_live_char)
    sys.stdout.write("\n")
    sys.stdout.flush()
    logger.info("A0 transcript: %r", transcript)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for DE10-Lite JTAG-UART CW decoding."""
    parser = argparse.ArgumentParser(
        description="Stream CW audio or STFT frames to DE10-Lite FPGA decoder."
    )
    parser.add_argument(
        "--terminal",
        type=str,
        default=None,
        help="Optional path to juart-terminal or nios2-terminal.",
    )
    parser.add_argument(
        "--cable",
        type=int,
        default=None,
        help="Optional USB-Blaster cable index (e.g., 1).",
    )
    parser.add_argument(
        "--ping",
        action="store_true",
        help="Send PING ('P') and print board response.",
    )
    parser.add_argument(
        "--diag",
        action="store_true",
        help="Run 8 escalating SDRAM, model, JTAG-UART & DSP/TCN probes.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Query ('Q') SDRAM init, C=128 model ready state, and digest.",
    )
    parser.add_argument(
        "--load-weights",
        type=Path,
        nargs="?",
        const=DEFAULT_UFM_HEX_PATH,
        default=None,
        metavar="HEX_PATH",
        help="Upload 32-bit 'CW12' model image over JTAG-UART into SDRAM/M9K.",
    )
    parser.add_argument(
        "--weights-hex",
        type=Path,
        default=DEFAULT_UFM_HEX_PATH,
        help="Default 'CW12' model image auto-uploaded on volatile .sof boot.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Send soft RESET ('R') to clear display, DSP, CTC, and TCN.",
    )
    parser.add_argument(
        "--marquee",
        type=str,
        default=None,
        help="Scroll ASCII text across DE10-Lite HEX5..HEX0.",
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=180.0,
        help="Per-character marquee scroll delay in ms (0 for instant).",
    )
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Stream raw 8 kHz 16-bit PCM from .wav(.gz) to on-chip STFT+TCN.",
    )
    parser.add_argument(
        "--demo-stft",
        type=Path,
        nargs="?",
        const=Path("de10/rom/golden_stft_64b.hex"),
        default=None,
        help="Stream packed golden STFT frames and print FPGA-decoded CW.",
    )
    parser.add_argument(
        "--decode-wav",
        type=Path,
        default=None,
        help="Extract STFT on PC from .wav(.gz) and decode on DE10-Lite TCN.",
    )
    parser.add_argument(
        "--ref-text",
        type=Path,
        default=None,
        help="Optional reference .txt transcript to compute live FPGA CER.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Stream at full 8 KiB FIFO pipelined USB-Blaster throughput.",
    )
    parser.add_argument(
        "--listen",
        type=float,
        nargs="?",
        const=0.0,
        default=None,
        metavar="SECONDS",
        help="Print text decoded from live Arduino A0 audio (set SW[0] UP); "
        "runs for SECONDS, or until Ctrl-C if omitted.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional cap on frames streamed (0 = entire file).",
    )
    return parser


def _dispatch_decode_actions(
    client: De10HostClient,
    args: argparse.Namespace,
) -> None:
    """Run marquee and/or CW decode subcommands on an active client."""
    if args.marquee is not None:
        reps = client.send_marquee(
            args.marquee,
            char_delay_s=max(0.0, args.delay_ms / 1000.0),
        )
        if reps:
            print(reps[-1])
    if args.demo_stft is not None:
        _run_demo_stft(client, args)
    if args.wav is not None:
        _run_pcm_wav_decode(client, args)
    if args.decode_wav is not None:
        _run_host_stft_wav_decode(client, args)
    if args.listen is not None:
        _run_listen(client, args.listen)


def _run_model_and_status_actions(
    client: De10HostClient,
    args: argparse.Namespace,
) -> bool:
    """Handle --load-weights, --status, --reset, and auto-model upload."""
    did_action = False
    if args.load_weights is not None:
        words = load_ufm_hex_words(args.load_weights)
        t0 = time.monotonic()
        digest = client.upload_model_image(words)
        dt_s = time.monotonic() - t0
        print(f"LOADED {digest} ({words.size} words in {dt_s:.2f} s)")
        did_action = True
    if args.status:
        m_ok, s_ok, h_hex = client.query_status()
        print(f"STAT {int(m_ok)}{int(s_ok)} {h_hex}")
        did_action = True
    if args.reset:
        print(client.reset_board())
        did_action = True

    decode_targets = (args.wav, args.demo_stft, args.decode_wav, args.listen)
    if any(t is not None for t in decode_targets):
        if args.load_weights is None:
            client.ensure_model_loaded(args.weights_hex)
        did_action = True
    return did_action or (args.marquee is not None)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for DE10-Lite hardware communication and CW decoding."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    binary = find_jtag_terminal_binary(args.terminal)
    transport = SubprocessJtagTransport(binary=binary, cable=args.cable)

    t_out = 4.0 if args.diag else 15.0
    with De10HostClient(transport, timeout_s=t_out) as client:
        transport.wait_until_ready(timeout_s=5.0)
        if args.diag:
            _run_diagnostics(client, args.weights_hex)
            return 0
        has_action = _run_model_and_status_actions(client, args)
        if args.ping or not has_action:
            print(client.ping())
        _dispatch_decode_actions(client, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
