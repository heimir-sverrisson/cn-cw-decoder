"""Host CLI for streaming CW commands and STFT frames over DE10 JTAG-UART."""

from __future__ import annotations

import argparse
import logging
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from pack_de10_roms import unpack_u64_to_8x_i8

logger = logging.getLogger(__name__)

BANNER_PREFIXES: Final[tuple[str, ...]] = (
    "juart-terminal:",
    "nios2-terminal:",
)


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
            clean = raw.rstrip("\r\n")
            if not clean:
                continue
            if clean.startswith(BANNER_PREFIXES):
                logger.info("%s", clean)
                continue
            self._lines.put(clean)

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
            return self._lines.get(timeout=max(0.001, timeout_s))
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
        except (OSError, subprocess.TimeoutExpired):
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
) -> str:
    """Encode 16 int8 STFT bins [0..127] into a Ctrl-D-safe 'F <32hex>' cmd."""
    vals = [int(v) for v in frame_i8]
    if len(vals) != 16:
        raise ValueError(f"Expected 16 STFT bins, got {len(vals)}")
    hex_body = "".join(f"{v & 0xFF:02x}" for v in vals)
    return f"F {hex_body}"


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


class De10HostClient:
    """High-level command client for the DE10-Lite CW FPGA shell."""

    def __init__(
        self,
        transport: LineTransport,
        timeout_s: float = 2.0,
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
        """Send PING ('P') and verify 'OK DE10 CW' reply."""
        self._tr.write_line("P")
        resp = self._tr.read_line(self._timeout_s)
        if resp is None:
            raise TimeoutError("Timed out waiting for DE10-Lite PING reply")
        return resp

    def reset_board(self) -> str:
        """Send RESET ('R') to clear marquee, S-meter, and FIFOs."""
        self._tr.write_line("R")
        resp = self._tr.read_line(self._timeout_s)
        if resp is None:
            raise TimeoutError("Timed out waiting for DE10-Lite RESET reply")
        return resp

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

    def stream_stft_frames(
        self,
        frames_i8: NDArray[np.int8],
        frame_delay_s: float = 0.008,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> list[str]:
        """Stream (T, 16) INT8 STFT frames and collect FPGA responses."""
        if frames_i8.ndim != 2 or frames_i8.shape[1] != 16:
            raise ValueError(
                f"Expected STFT array (T, 16), got {frames_i8.shape}"
            )
        replies: list[str] = []
        for row in frames_i8:
            self._tr.write_line(format_stft_frame_cmd(row))
            resp = self._tr.read_line(self._timeout_s)
            if resp is not None:
                replies.append(resp)
            if frame_delay_s > 0.0:
                sleep_fn(frame_delay_s)
        return replies


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for DE10-Lite JTAG-UART testing."""
    parser = argparse.ArgumentParser(
        description="Communicate with DE10-Lite CW decoder over JTAG-UART."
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
        "--reset",
        action="store_true",
        help="Send soft RESET ('R') to clear display and FIFOs.",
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
        "--demo-stft",
        type=Path,
        nargs="?",
        const=Path("de10/rom/golden_stft_64b.hex"),
        default=None,
        help="Stream packed golden STFT frames at 125 fps to drive S-meter.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=250,
        help="Maximum frames to stream in --demo-stft (default: 250 = 2.0 s).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for DE10-Lite Phase F2 hardware verification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    binary = find_jtag_terminal_binary(args.terminal)
    transport = SubprocessJtagTransport(binary=binary, cable=args.cable)

    with De10HostClient(transport) as client:
        # Pause briefly for juart-terminal JTAG handshake to settle.
        time.sleep(0.35)
        if args.reset:
            print(client.reset_board())
        if args.ping or (
            not args.reset and args.marquee is None and args.demo_stft is None
        ):
            print(client.ping())
        if args.marquee is not None:
            reps = client.send_marquee(
                args.marquee,
                char_delay_s=max(0.0, args.delay_ms / 1000.0),
            )
            if reps:
                print(reps[-1])
        if args.demo_stft is not None:
            frames = load_packed_stft_hex(args.demo_stft)[: args.max_frames]
            reps = client.stream_stft_frames(frames, frame_delay_s=0.008)
            logger.info(
                "Streamed %d STFT frames (%d acks received).",
                len(frames),
                len(reps),
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
