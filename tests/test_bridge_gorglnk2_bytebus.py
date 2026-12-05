"""Tests for GORGLNK2 (SoundLink UDP v1) and ByteBus LAN v1 (BBL1/BBQ1/BBC1) live cross-app bridge."""
from __future__ import annotations

import math
from pathlib import Path
import socket
import struct
import time

import pytest

from hydrapy.bridge import (
    BBC1_BYTES,
    BBL1_BYTES,
    LEASE_SECONDS,
    SOUNDLINK_PACKET_BYTES,
    ByteBusFrame,
    ByteBusLanIn,
    ByteBusLanReceiver,
    SimTextureBridgeDriver,
    SoundLinkIn,
    SoundLinkLane,
    SoundLinkReceiver,
    SoundLinkSnapshot,
    decode_bbc1,
    decode_bbl1,
    decode_soundlink_v1,
    encode_bbl1,
    encode_bbq1,
    encode_soundlink_v1,
    sequence_is_newer,
)
from hydrapy.core import Ctx


def _sample_snapshot(
    seq: int = 1,
    *,
    playing: bool = True,
    beat: float = 4.25,
    gate0: float = 10.0,
    vel0: float = 8.0,
    pitch0: float = 0.5,
) -> SoundLinkSnapshot:
    lanes = [
        SoundLinkLane(
            machine=18,
            mask=0b0000_0011,
            values=(0.25, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            gate=gate0,
            velocity=vel0,
            pitch=pitch0,
        )
    ] + [SoundLinkLane() for _ in range(5)]
    return SoundLinkSnapshot(
        sequence=seq,
        timestamp_ns=seq * 16_666_666,
        playing=playing,
        beat=beat,
        lanes=tuple(lanes),
    )


def test_soundlink_v1_roundtrip_and_strict_rejections():
    snap = _sample_snapshot(seq=42, beat=12.75)
    wire = encode_soundlink_v1(snap)
    assert len(wire) == SOUNDLINK_PACKET_BYTES
    assert wire[:8] == b"GORGLNK2"
    assert decode_soundlink_v1(wire) == snap

    # Reject wrong length, legacy v2 magic, bad playing flag, non-zero reserved pad.
    assert decode_soundlink_v1(wire[:-1]) is None
    assert decode_soundlink_v1(b"1DNSGROG" + wire[8:]) is None
    bad_play = bytearray(wire)
    bad_play[32] = 2
    assert decode_soundlink_v1(bad_play) is None
    bad_pad = bytearray(wire)
    bad_pad[39] = 1
    assert decode_soundlink_v1(bad_pad) is None

    # Masked-off control MUST be positive zero; negative zero (-0.0) MUST be rejected.
    neg_zero_masked = bytearray(wire)
    # Lane 0 control index 2 is masked off (mask=0b11); offset = 48 + 4 + 2*4 = 60.
    neg_zero_masked[60:64] = struct.pack("<f", -0.0)
    assert decode_soundlink_v1(neg_zero_masked) is None

    # Present control MAY be -0.0 and preserves exact bytes on round-trip.
    neg_zero_present = bytearray(wire)
    neg_zero_present[52:56] = struct.pack("<f", -0.0)
    dec_neg = decode_soundlink_v1(neg_zero_present)
    assert dec_neg is not None
    assert math.copysign(1.0, dec_neg.lanes[0].values[0]) == -1.0
    assert encode_soundlink_v1(dec_neg) == bytes(neg_zero_present)

    # Modular 64-bit sequence boundaries.
    assert sequence_is_newer(7, 8)
    assert sequence_is_newer((1 << 64) - 1, 0)
    assert not sequence_is_newer(7, 7)
    assert not sequence_is_newer(7, 6)
    assert not sequence_is_newer(0, 1 << 63)


def test_soundlink_v1_gorgon_fixture_conformance():
    fixture = Path(__file__).resolve().parents[2] / "Gorgon" / "spec" / "fixtures" / "soundlink-udp-v1.txt"
    if not fixture.is_file():
        pytest.skip("sibling Gorgon/spec fixture not present in isolated CI checkout")
    cases = [
        line.split()
        for line in fixture.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert len(cases) >= 30
    for name, verdict, wire_hex in cases:
        data = b"" if wire_hex == "-" else bytes.fromhex(wire_hex)
        decoded = decode_soundlink_v1(data)
        assert (decoded is not None) == (verdict == "accept"), f"fixture case {name!r} mismatch"
        if decoded is not None:
            assert encode_soundlink_v1(decoded) == data, f"fixture re-encode {name!r} mismatch"


def test_soundlink_receiver_lease_baseline_and_rising_edges():
    rx = SoundLinkReceiver(lease_seconds=LEASE_SECONDS)

    # First packet with gate already high establishes baseline: NO synthetic rising edge.
    ok, rising = rx.accept(_sample_snapshot(seq=10, gate0=10.0), now=1.0)
    assert ok and rising == ()
    assert rx.current(1.5) is not None

    # Duplicate and backwards sequence rejected.
    assert rx.accept(_sample_snapshot(seq=10, gate0=0.0), now=1.2) == (False, ())
    assert rx.accept(_sample_snapshot(seq=9, gate0=0.0), now=1.2) == (False, ())

    # Gate falls then rises -> fires rising edge on lane 0.
    assert rx.accept(_sample_snapshot(seq=11, gate0=0.0), now=1.3) == (True, ())
    assert rx.accept(_sample_snapshot(seq=12, gate0=10.0), now=1.4) == (True, (0,))

    # Stopped snapshot is valid & renews lease, but suppresses edges and re-baselines resume.
    assert rx.accept(_sample_snapshot(seq=13, playing=False, gate0=10.0), now=1.5) == (True, ())
    assert rx.accept(_sample_snapshot(seq=14, playing=True, gate0=10.0), now=1.6) == (True, ())

    # After 750 ms expiry: held state clears and fresh sender with reset sequence re-arms cleanly.
    assert rx.current(1.6 + LEASE_SECONDS) is None
    assert rx.accept(_sample_snapshot(seq=1, gate0=10.0), now=1.6 + LEASE_SECONDS + 0.01) == (True, ())


def test_bytebus_lan_v1_vectors_lease_and_session_retirement():
    # Exact wire vector from Leviathan crates/leviathan-app/src/bytebus_lan.rs
    frame = ByteBusFrame(word=0, stream=0x1234, session=1, seq=2, publications=3, micros=4)
    expected = bytes([
        0x42, 0x42, 0x4C, 0x31, 1, 0, 0x34, 0x12,
        1, 0, 0, 0, 0, 0, 0, 0,
        2, 0, 0, 0, 0, 0, 0, 0,
        3, 0, 0, 0, 0, 0, 0, 0,
        4, 0, 0, 0, 0, 0, 0, 0,
    ])
    assert len(expected) == BBL1_BYTES
    assert encode_bbl1(frame) == expected
    assert decode_bbl1(expected) == frame
    assert decode_bbl1(expected[:-1]) is None

    # Exact BBC1 health vector from Leviathan bytebus_lan.rs
    health_wire = (
        bytes([0x42, 0x42, 0x43, 0x31, 1, 3, 0x34, 0x12])
        + struct.pack("<QQQQ", 1, 2, 3, 4)
        + b"\xff" * 24
    )
    assert len(health_wire) == BBC1_BYTES
    assert decode_bbl1(health_wire) is None
    health = decode_bbc1(health_wire)
    assert health is not None and (health.kind, health.flags, health.stream, health.received) == (1, 3, 0x1234, 4)
    assert encode_bbq1(0x1234, 1)[:16] == b"BBQ1\x00\x00\x34\x12\x01\x00\x00\x00\x00\x00\x00\x00"

    # Lease expiry, absent != zero, and retired session protection.
    rx = ByteBusLanReceiver(rx_stream=1, lease_seconds=LEASE_SECONDS)
    f1 = ByteBusFrame(word=0, stream=1, session=1, seq=1, publications=0, micros=0)
    assert rx.accept(f1, now=10.0) is True
    assert rx.word(10.0) == 0  # explicit zero word is present, distinct from None
    assert rx.accept(f1, now=10.700) is False  # duplicate seq rejected
    assert rx.word(10.0 + LEASE_SECONDS) is None  # expired -> absent (None)
    # New session accepted after lease expiry; old retired session rejected even later.
    f2 = ByteBusFrame(word=0xA5, stream=1, session=2, seq=1, publications=0, micros=0)
    assert rx.accept(f2, now=10.0 + LEASE_SECONDS) is True
    assert rx.word(10.0 + LEASE_SECONDS) == 0xA5
    assert rx.accept(ByteBusFrame(word=0xFF, stream=1, session=1, seq=2, publications=0, micros=0), now=12.0) is False


def test_loopback_udp_soundlink_and_bytebus_live_signals():
    now_box = [100.0]

    def fake_clock() -> float:
        return now_box[0]

    ctx = Ctx()
    with SoundLinkIn("127.0.0.1", 0, clock=fake_clock) as sl, ByteBusLanIn(("127.0.0.1", 0), rx_stream=3, clock=fake_clock) as bb:
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            trig0 = sl.trig(0)
            # Send baseline (gate low), then rising edge (gate high) over real loopback UDP.
            sender.sendto(encode_soundlink_v1(_sample_snapshot(seq=1, beat=8.5, gate0=0.0)), ("127.0.0.1", sl.port))
            sender.sendto(
                encode_bbl1(ByteBusFrame(word=0b1010_0101, stream=3, session=9, seq=1, publications=4, micros=100)),
                ("127.0.0.1", bb.bind_port),
            )
            deadline = time.monotonic() + 1.5
            while (sl.connected.value(ctx) < 0.5 or bb.present.value(ctx) < 0.5) and time.monotonic() < deadline:
                time.sleep(0.01)

            assert sl.connected.value(ctx) == 1.0
            assert sl.beat.value(ctx) == pytest.approx(8.5)
            assert sl.param(0, 1).value(ctx) == pytest.approx(0.75)
            assert sl.param(0, 5, default=0.33).value(ctx) == pytest.approx(0.33)
            assert bb.held_byte() == 0b1010_0101
            assert bb.bit(0).value(ctx) == 1.0
            assert bb.bit(1).value(ctx) == 0.0
            assert bb.bit(7).value(ctx) == 1.0

            # Rising edge over UDP fires TrigPhase and queues SimTexture.Seed.
            now_box[0] = 100.1
            sender.sendto(encode_soundlink_v1(_sample_snapshot(seq=2, beat=9.0, gate0=10.0, vel0=9.0)), ("127.0.0.1", sl.port))
            deadline = time.monotonic() + 1.5
            while trig0.count < 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert trig0.count == 1
            assert sl.gate(0).value(ctx) == 1.0
            assert sl.velocity(0).value(ctx) == pytest.approx(0.9)

            driver = SimTextureBridgeDriver(soundlink=sl, bytebus=bb)
            p_live = driver.params(0, 0.0)
            seeds = driver.seeds(0, 0.0)
            assert p_live["beat"] == pytest.approx(9.0)
            assert p_live["tension"] > 0.15
            assert len(seeds) == 1

            # Advance clock past 750 ms lease expiry: both bridges invalidate cleanly.
            now_box[0] = 101.0
            assert sl.connected.value(ctx) == 0.0
            assert sl.gate(0).value(ctx) == 0.0
            assert bb.present.value(ctx) == 0.0
            assert bb.held_byte() is None
            assert bb.bit(0).value(ctx) == 0.0
        finally:
            sender.close()


def test_public_ipv4_rejected_for_bytebus_and_non_loopback_rejected_for_soundlink():
    with pytest.raises(ValueError, match="loopback"):
        SoundLinkIn("192.168.1.50", 9477, start=False)
    with pytest.raises(ValueError, match="private"):
        ByteBusLanIn("8.8.8.8:9488", start=False)


def test_gpu_bridge_driver_drives_simtexture_photosafely():
    moderngl = pytest.importorskip("moderngl")
    from hydrapy.simtexture import CRTConfig, check_photosafe, export_chladni_simtexture, render_simtexture_frames

    now = [0.0]
    sl = SoundLinkIn("127.0.0.1", 0, clock=lambda: now[0], start=False)
    bb = ByteBusLanIn(("127.0.0.1", 0), rx_stream=1, clock=lambda: now[0], start=False)
    driver = SimTextureBridgeDriver(soundlink=sl, bytebus=bb)
    bundle = export_chladni_simtexture("NRTV_BRIDGE", resolution=128, crt=CRTConfig(palette="amber"))

    seq = [0]

    def param_fn(step: int, t: float):
        now[0] = t
        # Feed live packets for first 2 seconds, then let 750 ms lease expire cleanly!
        if step < 30:
            seq[0] += 1
            gate = 10.0 if (step % 6) in (1, 2) else 0.0
            sl.feed_bytes(encode_soundlink_v1(_sample_snapshot(seq=seq[0], beat=t * 2.4, gate0=gate)), now=t)
            bb.feed_bytes(
                encode_bbl1(ByteBusFrame(word=(step * 17) & 0xFF, stream=1, session=7, seq=seq[0], publications=step, micros=int(t * 1e6))),
                now=t,
            )
        return driver.params(step, t)

    ctx = moderngl.create_standalone_context(backend="egl", require=330)
    try:
        frames = render_simtexture_frames(bundle, frames=45, param_fn=param_fn, seed_fn=driver.seeds, ctx=ctx)
    finally:
        ctx.release()
        sl.close()
        bb.close()

    report = check_photosafe(frames, fps=bundle.updaterate)
    assert report["passed"] is True, f"Bridge-driven SimTexture failed photosafety: {report}"
    assert report["flash_pairs_1s"] == 0
    assert report["max_regional_step"] < 0.10
