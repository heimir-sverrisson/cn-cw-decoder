"""Unit tests for DE10-Lite JTAG-UART host client (STFT & Base64 PCM)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from de10_host import (
    De10HostClient,
    SubprocessJtagTransport,
    extract_wav_stft_int8,
    find_jtag_terminal_binary,
    format_model_load_cmds,
    format_pcm_block_cmds,
    format_stft_frame_cmd,
    infer_reference_text,
    load_packed_stft_hex,
    load_ufm_hex_words,
    load_wav_pcm16,
    parse_decoded_char_from_reply,
    parse_status_reply,
)
from morse_generator import MorseCodeGenerator
from pack_de10_roms import (
    UFM_MAGIC_U32,
    compute_ufm_hash_u32,
    pack_8x_i8_to_u64,
)


class FakeJtagTransport:
    """In-memory mock of DE10-Lite Phase C4 cmd_parser + loader + TCN."""

    def __init__(
        self,
        drop_replies: bool = False,
        scheduled_chars: dict[int, str] | None = None,
        scheduled_pcm_chars: dict[int, str] | None = None,
        initial_model_ready: bool = True,
        initial_sdram_ready: bool = True,
        initial_hash: str = "A633A439",
    ) -> None:
        self.sent_lines: list[str] = []
        self.replies: list[str] = []
        self.decoded_pcm: list[int] = []
        self.uploaded_words: list[int] = []
        self.model_ready: bool = initial_model_ready
        self.sdram_ready: bool = initial_sdram_ready
        self.model_hash: str = initial_hash
        self._load_active: bool = False
        self._expected_words: int = 0
        self.closed: bool = False
        self._drop: bool = drop_replies
        self._scheduled: dict[int, str] = (
            dict(scheduled_chars) if scheduled_chars is not None else {}
        )
        self._pcm_chars: dict[int, str] = (
            dict(scheduled_pcm_chars)
            if scheduled_pcm_chars is not None
            else {}
        )
        self._frame_idx: int = 0

    def _ingest_model_words(self, words: list[int]) -> None:
        """Simulate ufm_weight_loader 'CW12' header & digest checks."""
        if not self._load_active:
            return
        for w in words:
            if not self._load_active:
                break
            idx = len(self.uploaded_words)
            val = int(w) & 0xFFFFFFFF
            if idx == 0 and val != UFM_MAGIC_U32:
                self._load_active = False
                self.model_ready = False
                break
            self.uploaded_words.append(val)
            if len(self.uploaded_words) == 3:
                n_w64 = self.uploaded_words[1]
                n_bm = self.uploaded_words[2]
                self._expected_words = 4 + (2 * n_w64) + (2 * n_bm) + 256
            if (
                self._expected_words >= 4
                and len(self.uploaded_words) >= self._expected_words
            ):
                calc = compute_ufm_hash_u32(self.uploaded_words[4:])
                self.model_hash = f"{calc:08X}"
                self.model_ready = calc == self.uploaded_words[3]
                self._load_active = False

    def _record_pcm_samples(self, samples: list[int]) -> None:
        """Append decoded signed 16-bit PCM samples and emit D lines."""
        for s in samples:
            idx = len(self.decoded_pcm)
            self.decoded_pcm.append(s)
            if idx in self._pcm_chars:
                ch = self._pcm_chars[idx]
                self.replies.append(f"D {ord(ch):02X} {ch}")

    def _handle_stft_cmd(self, cmd: str, quiet: bool) -> None:
        """Simulate 'F <32hex>' or quiet 'S <32hex>' TCN frame execution."""
        bins = [int(cmd[2 + 2 * i : 4 + 2 * i], 16) for i in range(16)]
        peak = max(b for b in bins if b < 128)
        ch = (
            self._scheduled[self._frame_idx]
            if self._frame_idx in self._scheduled
            else ""
        )
        if quiet:
            if ch:
                self.replies.append(f"D {ord(ch):02X} {ch}")
        elif ch:
            self.replies.append(f"F_OK {peak:02X} {ord(ch):02X} {ch}")
        else:
            self.replies.append(f"F_OK {peak:02X}")
        self._frame_idx += 1

    def _handle_model_cmd(self, cmd: str, up: str) -> bool:
        """Handle Phase C4 'Q', 'B', 'L', and 'U' commands if matched."""
        if up == "Q":
            m_ch = "1" if self.model_ready else "0"
            s_ch = "1" if self.sdram_ready else "0"
            self.replies.append(f"STAT {m_ch}{s_ch} {self.model_hash}")
            return True
        if up == "B":
            self.uploaded_words.clear()
            self._expected_words = 0
            self._load_active = True
            self.model_ready = False
            self.model_hash = "811C9DC5"
            self.replies.append("OK B")
            return True
        if up.startswith("L "):
            raw = base64.b64decode(cmd[2:].encode("ascii"))
            arr_u32 = np.frombuffer(raw, dtype="<u4")
            self._ingest_model_words([int(v) for v in arr_u32])
            return True
        if up.startswith("U ") and len(cmd) == 10:
            self._ingest_model_words([int(cmd[2:10], 16)])
            return True
        return False

    def write_line(self, line: str) -> None:
        """Record command and enqueue realistic Phase C4 FPGA responses."""
        cmd = line.strip()
        self.sent_lines.append(cmd)
        if self._drop:
            return
        up = cmd.upper()
        if self._handle_model_cmd(cmd, up):
            return
        if up == "P":
            self.replies.append("OK DE10 CW")
        elif up == "R":
            self._frame_idx = 0
            self.decoded_pcm.clear()
            self.replies.append("OK RST")
        elif up.startswith("M "):
            self.replies.append(f"> {cmd[2:]}")
        elif up.startswith(("F ", "S ")) and len(cmd) == 34:
            self._handle_stft_cmd(cmd, quiet=up.startswith("S "))
        elif up.startswith("W "):
            raw = base64.b64decode(cmd[2:].encode("ascii"))
            arr = np.frombuffer(raw, dtype="<i2")
            self._record_pcm_samples([int(v) for v in arr])
        elif up.startswith("A ") and len(cmd) == 6:
            u16 = int(cmd[2:6], 16)
            s16 = u16 - 65536 if u16 >= 32768 else u16
            self._record_pcm_samples([s16])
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


def test_stft_and_pcm_base64_formatting(tmp_path: Path) -> None:
    """Verify STFT 'F'/'S' formatting and Base64 'W'/'A' PCM block packing."""
    row = list(range(0, 128, 8))
    assert format_stft_frame_cmd(row) == "F 00081018202830384048505860687078"
    assert (
        format_stft_frame_cmd(row, quiet=True)
        == "S 00081018202830384048505860687078"
    )

    with pytest.raises(ValueError, match="16 STFT bins"):
        format_stft_frame_cmd([1, 2, 3])

    pcm = np.arange(-13, 13, dtype=np.int16)  # 26 samples = 24 ('W') + 2 ('A')
    cmds = format_pcm_block_cmds(pcm)
    assert len(cmds) == 3
    assert cmds[0].startswith("W ") and len(cmds[0]) == 66
    assert cmds[1].startswith("A ") and cmds[2].startswith("A ")

    w0 = pack_8x_i8_to_u64(row[:8])
    w1 = pack_8x_i8_to_u64(row[8:16])
    hex_file = tmp_path / "stft64.hex"
    hex_file.write_text(f"{w0:016x}\n{w1:016x}\n", encoding="utf-8")
    loaded = load_packed_stft_hex(hex_file)
    assert loaded.shape == (1, 16)
    assert loaded[0].tolist() == row


def test_parse_decoded_char_from_reply() -> None:
    """Verify whitespace-safe hex character parsing from F_OK and D lines."""
    assert parse_decoded_char_from_reply("F_OK 7F") == ""
    assert parse_decoded_char_from_reply("F_OK 7F 43 C") == "C"
    assert parse_decoded_char_from_reply("F_OK 05 20") == " "
    assert parse_decoded_char_from_reply("D 51 Q") == "Q"
    assert parse_decoded_char_from_reply("D 20") == " "
    assert parse_decoded_char_from_reply("D ZZ ?") == ""
    assert parse_decoded_char_from_reply("OK DE10 CW") == ""


def test_host_client_fast_stft_and_pcm_streaming() -> None:
    """Verify fast quiet-STFT ('S') and Base64 PCM ('W'/'A') decoding."""
    scheduled_stft = {1: "C", 4: "Q", 7: " ", 9: "K"}
    scheduled_pcm = {10: "C", 45: "Q"}
    fake = FakeJtagTransport(
        scheduled_chars=scheduled_stft,
        scheduled_pcm_chars=scheduled_pcm,
    )
    sleeps: list[float] = []
    live_stft: list[str] = []
    live_pcm: list[str] = []

    with De10HostClient(fake) as client:
        assert client.ping() == "OK DE10 CW"
        assert client.reset_board() == "OK RST"
        assert client.send_marquee("73", char_delay_s=0.0) == ["> 73"]

        frames = np.zeros((12, 16), dtype=np.int8)
        frames[:, 4] = 90
        dec_fast = client.decode_stft_frames(
            frames,
            fast=True,
            on_char=live_stft.append,
            sleep_fn=sleeps.append,
        )
        assert dec_fast == "CQ K"
        assert "".join(live_stft) == "CQ K"

        dec_slow = client.decode_stft_frames(
            frames,
            fast=False,
            sleep_fn=sleeps.append,
        )
        assert dec_slow == "CQ K"

        pcm_in = (np.arange(77, dtype=np.int16) * 101) - 3000
        dec_pcm = client.decode_pcm_samples(
            pcm_in,
            fast=True,
            on_char=live_pcm.append,
            sleep_fn=sleeps.append,
        )
        assert dec_pcm == "CQ"
        assert "".join(live_pcm) == "CQ"
        assert fake.decoded_pcm == pcm_in.tolist()
        diag = client.run_diagnostics()
        assert len(diag) == 8
        assert all(ok for _, ok, _ in diag)

    assert fake.closed is True

    # Verify retry & stale-reply draining on ping/reset_board
    stale_tr = FakeJtagTransport()
    stale_tr.replies.extend(["ERR", "D 43 C"])
    with De10HostClient(stale_tr, timeout_s=0.1) as client2:
        assert client2.reset_board() == "OK RST"
        stale_tr.replies.append("ERR")
        assert client2.ping() == "OK DE10 CW"

    silent = FakeJtagTransport(drop_replies=True)
    client_timeout = De10HostClient(silent, timeout_s=0.03)
    with pytest.raises(TimeoutError, match="PING"):
        client_timeout.ping()
    with pytest.raises(TimeoutError, match="RESET"):
        client_timeout.reset_board()


def test_load_wav_pcm16_and_extract_stft(tmp_path: Path) -> None:
    """Verify 8 kHz .wav.gz PCM16 and STFT loading helpers."""
    wav_gz = tmp_path / "test_cw.wav.gz"
    gen = MorseCodeGenerator(
        wpm=20.0,
        tone_hz=700.0,
        sample_rate=8000,
        speaker_enabled=False,
    )
    gen.transmit_text("CQ", output_file=wav_gz)

    pcm16 = load_wav_pcm16(wav_gz, tail_s=0.25)
    assert pcm16.dtype == np.int16
    assert pcm16.ndim == 1
    assert int(np.max(np.abs(pcm16))) > 10000

    stft_i8 = extract_wav_stft_int8(wav_gz, tail_s=0.25)
    assert stft_i8.shape[1] == 16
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
        load_wav_pcm16(bad_wav)
    with pytest.raises(ValueError, match="8000 Hz"):
        extract_wav_stft_int8(bad_wav)


def test_find_jtag_terminal_binary_discovery(tmp_path: Path) -> None:
    """Verify JTAG terminal binary lookup via explicit path and quartus_sh."""
    fake_bin = tmp_path / "juart-terminal"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    assert find_jtag_terminal_binary(str(fake_bin)) == str(fake_bin)

    qroot = tmp_path / "intelFPGA_lite" / "23.1std" / "quartus"
    qbin = qroot / "bin"
    qbin.mkdir(parents=True)
    qsh = qbin / "quartus_sh"
    juart = qbin / "juart-terminal"
    qsh.write_text("#!/bin/sh\n", encoding="utf-8")
    juart.write_text("#!/bin/sh\n", encoding="utf-8")

    def fake_which(cmd: str) -> str | None:
        if cmd == "quartus_sh":
            return str(qsh)
        return None

    with patch("shutil.which", side_effect=fake_which):
        resolved = find_jtag_terminal_binary(None)
        assert Path(resolved) == juart.resolve()


def test_subprocess_transport_filters_nuls_and_banners() -> None:
    """Verify SubprocessJtagTransport strips stray NULs and tool banners."""
    fake_stdout = io.StringIO(
        "juart-terminal: connected (Use Ctrl-C to terminate)\n"
        "\x00\x00\n"
        "\x00OK DE10 CW\x00\r\n"
        "D 43 C\n"
    )
    fake_stdin = io.StringIO()
    mock_proc = MagicMock()
    mock_proc.stdout = fake_stdout
    mock_proc.stdin = fake_stdin

    with patch("subprocess.Popen", return_value=mock_proc):
        tr = SubprocessJtagTransport("/usr/bin/juart-terminal", cable=1)
        assert tr.read_line(1.0) == "OK DE10 CW"
        assert tr.read_line(1.0) == "D 43 C"
        tr.write_line("P")
        assert fake_stdin.getvalue() == "P\n"
        tr.close()
        mock_proc.terminate.assert_called_once()


def test_host_client_listen_collects_autonomous_a0_chars() -> None:
    """Verify --listen gathers 'D <HH> <C>' lines pushed in SW[0]=1 mode."""
    lines = ["D 43 C", "D 51 Q", "OK DE10 CW", None, "D 20", "D 4B K"]
    now = [0.0]

    class ListenTransport:
        def write_line(self, line: str) -> None:
            raise AssertionError(f"listen must not send commands: {line!r}")

        def read_line(self, timeout_s: float) -> str | None:
            now[0] += 0.1
            return lines.pop(0) if lines else None

        def close(self) -> None:
            pass

    seen: list[str] = []
    client = De10HostClient(ListenTransport(), timeout_s=1.0)
    text = client.listen(
        duration_s=2.0,
        on_char=seen.append,
        clock=lambda: now[0],
    )
    assert text == "CQ K"
    assert "".join(seen) == "CQ K"


def test_model_upload_status_and_auto_ensure(tmp_path: Path) -> None:
    """Verify 'Q'/'B'/'L'/'U' model image upload and volatile .sof fallback."""
    assert parse_status_reply("STAT 11 A633A439") == (True, True, "A633A439")
    assert parse_status_reply("STAT 01 811c9dc5") == (False, True, "811C9DC5")
    assert parse_status_reply("STAT 21 A633A439") is None
    assert parse_status_reply("OK DE10 CW") is None

    # Build a valid 274-word 'CW12' image (N_w64 = 5, N_bm = 4, 64 descs)
    # 4 + 10 + 4 + 4 + 256 = 278 words -> 23x 'L' (276 words) + 2x 'U'
    n_w64, n_bm = 5, 4
    payload = [
        ((i * 0x01020305) ^ 0x5A5AA5A5) & 0xFFFFFFFF for i in range(274)
    ]
    digest = compute_ufm_hash_u32(payload)
    image = [UFM_MAGIC_U32, n_w64, n_bm, digest, *payload]

    cmds = format_model_load_cmds(image)
    assert sum(1 for c in cmds if c.startswith("L ")) == 23
    assert sum(1 for c in cmds if c.startswith("U ")) == 2

    hex_path = tmp_path / "weights_ufm_32b.hex"
    hex_path.write_text(
        "\n".join(f"{w:08x}" for w in image) + "\n",
        encoding="utf-8",
    )
    loaded_arr = load_ufm_hex_words(hex_path)
    assert loaded_arr.tolist() == image

    bad_hex = tmp_path / "bad_ufm.hex"
    bad_hex.write_text("ffffffff\n00000000\n00000000\n00000000\n")
    with pytest.raises(ValueError, match="Invalid 'CW12'"):
        load_ufm_hex_words(bad_hex)

    fake = FakeJtagTransport(
        initial_model_ready=False,
        initial_sdram_ready=True,
        initial_hash="811C9DC5",
    )
    with De10HostClient(fake) as client:
        assert client.query_status() == (False, True, "811C9DC5")
        got_hash = client.ensure_model_loaded(hex_path)
        assert got_hash == f"{digest:08X}"
        assert fake.uploaded_words == image
        assert client.query_status() == (True, True, f"{digest:08X}")
        # Second ensure_model_loaded is an instant no-op (already STAT 11)
        sent_before = len(fake.sent_lines)
        assert client.ensure_model_loaded(hex_path) == f"{digest:08X}"
        assert len(fake.sent_lines) == sent_before + 1

    ref_file = tmp_path / "ref_qso.txt"
    ref_file.write_text(
        "W1AW DE VE5LQF = QTH SASKATOON, SK = BK KN\nTU SK\n",
        encoding="utf-8",
    )
    assert infer_reference_text(tmp_path / "x.wav.gz", ref_file) == (
        "W1AW DE VE5LQF = QTH SASKATOON, SK = <BK> <KN>\nTU <SK>"
    )
