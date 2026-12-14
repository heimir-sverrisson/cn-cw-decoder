"""Unit tests for DE10-Lite JTAG-UART host client with mocked transport."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from de10_host import (
    De10HostClient,
    extract_wav_stft_int8,
    find_jtag_terminal_binary,
    format_stft_frame_cmd,
    load_packed_stft_hex,
    parse_decoded_char_from_reply,
)
from morse_generator import MorseCodeGenerator
from pack_de10_roms import pack_8x_i8_to_u64


class FakeJtagTransport:
    """In-memory mock of DE10-Lite Phase F3 cmd_parser + TCN responses."""

    def __init__(
        self,
        drop_replies: bool = False,
        scheduled_chars: dict[int, str] | None = None,
    ) -> None:
        self.sent_lines: list[str] = []
        self.replies: list[str] = []
        self.closed: bool = False
        self._drop: bool = drop_replies
        self._scheduled: dict[int, str] = (
            dict(scheduled_chars) if scheduled_chars is not None else {}
        )
        self._frame_idx: int = 0

    def write_line(self, line: str) -> None:
        """Record command and enqueue realistic FPGA response."""
        cmd = line.strip()
        self.sent_lines.append(cmd)
        if self._drop:
            return
        if cmd.upper() == "P":
            self.replies.append("OK DE10 CW")
        elif cmd.upper() == "R":
            self._frame_idx = 0
            self.replies.append("OK RST")
        elif cmd.upper().startswith("M "):
            self.replies.append(f"> {cmd[2:]}")
        elif cmd.upper().startswith("F ") and len(cmd) == 34:
            bins = [int(cmd[2 + 2 * i : 4 + 2 * i], 16) for i in range(16)]
            peak = max(b for b in bins if b < 128)
            if self._frame_idx in self._scheduled:
                ch = self._scheduled[self._frame_idx]
                self.replies.append(f"F_OK {peak:02X} {ord(ch):02X} {ch}")
            else:
                self.replies.append(f"F_OK {peak:02X}")
            self._frame_idx += 1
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


def test_parse_decoded_char_from_reply() -> None:
    """Verify whitespace-safe hex character parsing from F_OK and D lines."""
    assert parse_decoded_char_from_reply("F_OK 7F") == ""
    assert parse_decoded_char_from_reply("F_OK 7F 43 C") == "C"
    # Even if trailing space was trimmed by terminal pipe, hex '20' -> ' '
    assert parse_decoded_char_from_reply("F_OK 05 20") == " "
    assert parse_decoded_char_from_reply("D 51 Q") == "Q"
    assert parse_decoded_char_from_reply("D ZZ ?") == ""
    assert parse_decoded_char_from_reply("OK DE10 CW") == ""


def test_host_client_ping_reset_marquee_and_pipelined_decode() -> None:
    """Verify De10HostClient protocol and pipelined CTC decoding."""
    scheduled = {1: "C", 4: "Q", 7: " ", 9: "K"}
    fake = FakeJtagTransport(scheduled_chars=scheduled)
    sleeps: list[float] = []
    live_chars: list[str] = []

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

        frames = np.zeros((12, 16), dtype=np.int8)
        frames[:, 4] = 90
        decoded = client.decode_stft_frames(
            frames,
            fast=True,
            on_char=live_chars.append,
            sleep_fn=sleeps.append,
        )
        assert decoded == "CQ K"
        assert "".join(live_chars) == "CQ K"

        with pytest.raises(ValueError, match="Expected STFT array"):
            client.stream_stft_frames(np.zeros((2, 8), dtype=np.int8))

    assert fake.closed is True

    silent = FakeJtagTransport(drop_replies=True)
    client_timeout = De10HostClient(silent, timeout_s=0.01)
    with pytest.raises(TimeoutError, match="PING"):
        client_timeout.ping()
    with pytest.raises(TimeoutError, match="RESET"):
        client_timeout.reset_board()


def test_extract_wav_stft_int8_on_wav_gz(tmp_path: Path) -> None:
    """Verify causal 16-bin INT8 STFT extraction from an 8 kHz .wav.gz file."""
    wav_gz = tmp_path / "test_cw.wav.gz"
    gen = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    gen.transmit_text("CQ", output_file=wav_gz)

    stft_i8 = extract_wav_stft_int8(wav_gz, tail_s=0.25)
    assert stft_i8.ndim == 2
    assert stft_i8.shape[1] == 16
    assert stft_i8.dtype == np.int8
    assert int(np.min(stft_i8)) >= 0
    assert int(np.max(stft_i8)) <= 127
    assert int(np.max(stft_i8)) > 64

    bad_wav = tmp_path / "bad_rate.wav.gz"
    gen_16k = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        sample_rate=16000,
        speaker_enabled=False,
    )
    gen_16k.transmit_text("E", output_file=bad_wav)
    with pytest.raises(ValueError, match="8000 Hz"):
        extract_wav_stft_int8(bad_wav)


def test_find_jtag_terminal_binary_discovery(tmp_path: Path) -> None:
    """Verify JTAG terminal binary lookup via explicit path and quartus_sh."""
    fake_bin = tmp_path / "juart-terminal"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert find_jtag_terminal_binary(str(fake_bin)) == str(fake_bin)

    with pytest.raises(FileNotFoundError):
        find_jtag_terminal_binary(str(tmp_path / "nope"))

    qroot = tmp_path / "intelFPGA_lite" / "23.1std" / "quartus"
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
