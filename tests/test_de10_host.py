"""Unit tests for DE10-Lite JTAG-UART host client with mocked transport."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from de10_host import (
    De10HostClient,
    find_jtag_terminal_binary,
    format_stft_frame_cmd,
    load_packed_stft_hex,
)
from pack_de10_roms import pack_8x_i8_to_u64


class FakeJtagTransport:
    """In-memory mock of DE10-Lite Phase F2 cmd_parser responses."""

    def __init__(self, drop_replies: bool = False) -> None:
        self.sent_lines: list[str] = []
        self.replies: list[str] = []
        self.closed: bool = False
        self._drop: bool = drop_replies

    def write_line(self, line: str) -> None:
        """Record command and enqueue realistic FPGA response."""
        cmd = line.strip()
        self.sent_lines.append(cmd)
        if self._drop:
            return
        if cmd.upper() == "P":
            self.replies.append("OK DE10 CW")
        elif cmd.upper() == "R":
            self.replies.append("OK RST")
        elif cmd.upper().startswith("M "):
            self.replies.append(f"> {cmd[2:]}")
        elif cmd.upper().startswith("F ") and len(cmd) == 34:
            bins = [int(cmd[2 + 2 * i : 4 + 2 * i], 16) for i in range(16)]
            peak = max(b for b in bins if b < 128)
            self.replies.append(f"F_OK {peak:02X}")
        else:
            self.replies.append("ERR")

    def read_line(self, timeout_s: float) -> str | None:
        """Pop queued simulated FPGA response or None if empty."""
        _ = timeout_s
        if not self.replies:
            return None
        return self.replies.pop(0)

    def close(self) -> None:
        """Mark fake JTAG transport closed."""
        self.closed = True


def test_stft_hex_formatting_and_packed_hex_loader(tmp_path: Path) -> None:
    """Verify 16-bin 'F <32hex>' encoding and 64-bit hex file loading."""
    row = list(range(0, 128, 8))
    cmd = format_stft_frame_cmd(row)
    assert cmd == "F 00081018202830384048505860687078"

    with pytest.raises(ValueError, match="16 STFT bins"):
        format_stft_frame_cmd([1, 2, 3])

    w0 = pack_8x_i8_to_u64(row[:8])
    w1 = pack_8x_i8_to_u64(row[8:16])
    hex_file = tmp_path / "stft64.hex"
    hex_file.write_text(f"{w0:016x}\n{w1:016x}\n", encoding="utf-8")

    loaded = load_packed_stft_hex(hex_file)
    assert loaded.shape == (1, 16)
    assert loaded[0].tolist() == row

    bad_hex = tmp_path / "odd.hex"
    bad_hex.write_text("0011223344556677\n", encoding="utf-8")
    with pytest.raises(ValueError, match="even number"):
        load_packed_stft_hex(bad_hex)
    with pytest.raises(FileNotFoundError):
        load_packed_stft_hex(tmp_path / "missing.hex")


def test_host_client_ping_reset_marquee_and_stft_stream() -> None:
    """Verify De10HostClient protocol exchange without real USB hardware."""
    fake = FakeJtagTransport()
    sleeps: list[float] = []

    with De10HostClient(fake) as client:
        assert client.ping() == "OK DE10 CW"
        assert client.reset_board() == "OK RST"

        instant = client.send_marquee("CQ DE W1ANT", char_delay_s=0.0)
        assert instant == ["> CQ DE W1ANT"]

        ticker = client.send_marquee(
            "73",
            char_delay_s=0.05,
            sleep_fn=sleeps.append,
        )
        assert ticker == ["> 7", "> 3"]
        assert len(sleeps) == 2

        frames = np.zeros((3, 16), dtype=np.int8)
        frames[0, 4] = 32
        frames[1, 4] = 127
        frames[2, 4] = 10
        stft_acks = client.stream_stft_frames(
            frames,
            frame_delay_s=0.008,
            sleep_fn=sleeps.append,
        )
        assert stft_acks == ["F_OK 20", "F_OK 7F", "F_OK 0A"]

        with pytest.raises(ValueError, match="Expected STFT array"):
            client.stream_stft_frames(np.zeros((2, 8), dtype=np.int8))

    assert fake.closed is True

    silent = FakeJtagTransport(drop_replies=True)
    client_timeout = De10HostClient(silent, timeout_s=0.01)
    with pytest.raises(TimeoutError, match="PING"):
        client_timeout.ping()
    with pytest.raises(TimeoutError, match="RESET"):
        client_timeout.reset_board()


def test_find_jtag_terminal_binary_discovery(tmp_path: Path) -> None:
    """Verify JTAG terminal binary lookup via explicit path and quartus_sh."""
    fake_bin = tmp_path / "juart-terminal"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert find_jtag_terminal_binary(str(fake_bin)) == str(fake_bin)

    with pytest.raises(FileNotFoundError):
        find_jtag_terminal_binary(str(tmp_path / "nope"))

    qroot = tmp_path / "intelFPGA_lite" / "24.1" / "quartus"
    qbin = qroot / "bin"
    sopc = qroot / "sopc_builder" / "bin"
    qbin.mkdir(parents=True)
    sopc.mkdir(parents=True)
    qsh = qbin / "quartus_sh"
    juart = sopc / "juart-terminal"
    qsh.write_text("#!/bin/sh\n", encoding="utf-8")
    juart.write_text("#!/bin/sh\n", encoding="utf-8")

    def fake_which(cmd: str) -> str | None:
        if cmd == "quartus_sh":
            return str(qsh)
        return None

    with patch("shutil.which", side_effect=fake_which):
        resolved = find_jtag_terminal_binary(None)
        assert Path(resolved) == juart.resolve()

    with (
        patch("shutil.which", return_value=None),
        pytest.raises(FileNotFoundError, match="juart-terminal"),
    ):
        find_jtag_terminal_binary(None)
