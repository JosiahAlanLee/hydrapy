"""Live cross-app telemetry bridge for Gorgon SoundLink UDP v1 (GORGLNK2) and ByteBus LAN v1 (BBL1/BBQ1/BBC1).

Implements the normative BSD-3-Clause wire contracts from ``Gorgon/spec/soundlink-udp-v1.md``
and ``Gorgon/spec/bytebus-lan.md`` (matching Leviathan's ``link.rs`` and ``bytebus_lan.rs``)
using only the Python standard library, exposing every field as live HydraPy ``Signal``
objects and direct ``hydrapy.simtexture`` CRT TV uniform/seed drivers:

* **GORGLNK2 (`SoundLink UDP snapshot v1`)**: 336-byte loopback UDP datagrams (default
  ``127.0.0.1:9477``) carrying transport ``beat``, ``playing``, and 6 lanes of
  ``(machine, mask, values[8], gate, velocity, pitch)``. Modular 64-bit forward sequence
  ordering, strict positive-zero masked-control validation, baseline re-arm (no synthetic
  rising edges), and a **750 ms** local monotonic state lease.
* **ByteBus LAN v1 (`BBL1` / `BBQ1` / `BBC1`)**: 40-byte ``BBL1`` state frames at 25 Hz over
  private/loopback IPv4 UDP, 40-byte ``BBQ1`` health queries, 64-byte ``BBC1`` health replies,
  strict per-session monotonicity, retired-session protection, and a **750 ms** lease expiry
  (absent is ``None``, never coerced to ``0``).
* **SimTexture coupling (`SimTextureBridgeDriver`)**: maps live Leviathan / Rack telemetry
  directly into ``hydrapy.simtexture`` ``beat``, ``tension``, ``crt_*`` uniforms and
  ``SimTexture.Seed`` impact pulses with smooth lease-expiry fallback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import ipaddress
import math
import socket
import struct
import threading
import time
from typing import Callable, Optional, Sequence, Tuple, Union

from . import live as _live
from .live import LiveValue, TrigPhase
from .signals import Signal

# =============================================================================
# Normative wire constants (Gorgon/spec/soundlink-udp-v1.md & bytebus-lan.md)
# =============================================================================

SOUNDLINK_MAGIC = b"GORGLNK2"
SOUNDLINK_VERSION = 1
SOUNDLINK_PACKET_BYTES = 336
SOUNDLINK_LANES = 6
SOUNDLINK_PARAMS = 8
SOUNDLINK_DEFAULT_HOST = "127.0.0.1"
SOUNDLINK_DEFAULT_PORT = 9477
LEASE_SECONDS = 0.750

_SL_HEADER = struct.Struct("<8sIIQQB7sd")
_SL_LANE = struct.Struct("<hH8f3f")
assert _SL_HEADER.size == 48 and _SL_LANE.size == 48

BBL1_MAGIC = b"BBL1"
BBQ1_MAGIC = b"BBQ1"
BBC1_MAGIC = b"BBC1"
BBL1_BYTES = 40
BBC1_BYTES = 64
BBL1_PERIOD_SECONDS = 0.040  # 25 Hz
_MAX_I64 = (1 << 63) - 1
_RETIRED_LIMIT = 64

_BBL1_STRUCT = struct.Struct("<4sBBHQQQQ")
_BBC1_STRUCT = struct.Struct("<4sBBHQQQQ24s")
assert _BBL1_STRUCT.size == BBL1_BYTES and _BBC1_STRUCT.size == BBC1_BYTES


# =============================================================================
# GORGLNK2 (SoundLink UDP snapshot v1) wire codec & stateful receiver
# =============================================================================

@dataclass(frozen=True)
class SoundLinkLane:
    """One lane record from a 336-byte ``GORGLNK2`` snapshot."""

    machine: int = -1
    mask: int = 0
    values: Tuple[float, ...] = (0.0,) * SOUNDLINK_PARAMS
    gate: float = 0.0
    velocity: float = 0.0
    pitch: float = 0.0

    def param(self, index: int, default: float = 0.0) -> float:
        if 0 <= index < SOUNDLINK_PARAMS and (self.mask & (1 << index)):
            return self.values[index]
        return default


@dataclass(frozen=True)
class SoundLinkSnapshot:
    """Decoded 336-byte ``GORGLNK2`` snapshot."""

    sequence: int
    timestamp_ns: int
    playing: bool
    beat: float
    lanes: Tuple[SoundLinkLane, ...]


def sequence_is_newer(previous: int, incoming: int) -> bool:
    """Modular-forward 64-bit sequence comparison per Gorgon spec (1..2^63-1)."""
    return 0 < ((incoming - previous) % (1 << 64)) < (1 << 63)


def decode_soundlink_v1(data: Union[bytes, bytearray, memoryview]) -> Optional[SoundLinkSnapshot]:
    """Strictly decode a 336-byte ``GORGLNK2`` UDP snapshot v1 datagram.

    Returns ``None`` on any spec violation (wrong length/magic/version/size, non-zero
    reserved bytes, non-finite or out-of-range floats, invalid machine/mask, or non-zero /
    negative-zero masked-off controls).
    """
    raw = bytes(data)
    if len(raw) != SOUNDLINK_PACKET_BYTES:
        return None
    magic, version, size, seq, ns, playing_byte, pad, beat = _SL_HEADER.unpack_from(raw, 0)
    if (
        magic != SOUNDLINK_MAGIC
        or version != SOUNDLINK_VERSION
        or size != SOUNDLINK_PACKET_BYTES
        or playing_byte not in (0, 1)
        or pad != b"\x00" * 7
    ):
        return None
    if not math.isfinite(beat) or beat < 0.0:
        return None

    lanes = []
    for i in range(SOUNDLINK_LANES):
        offset = 48 + i * 48
        fields = _SL_LANE.unpack_from(raw, offset)
        machine = fields[0]
        mask = fields[1]
        vals = fields[2:10]
        gate, velocity, pitch = fields[10], fields[11], fields[12]
        if not (-1 <= machine <= 191) or mask > 255:
            return None
        for j, x in enumerate(vals):
            if mask & (1 << j):
                if not math.isfinite(x) or not (0.0 <= x <= 1.0):
                    return None
            else:
                # Spec: masked-off controls MUST be exact positive-zero bits (rejects -0.0 too).
                if raw[offset + 4 + j * 4 : offset + 8 + j * 4] != b"\x00\x00\x00\x00":
                    return None
        if gate not in (0.0, 10.0) or not math.isfinite(velocity) or not (0.0 <= velocity <= 10.0):
            return None
        if not math.isfinite(pitch):
            return None
        lanes.append(
            SoundLinkLane(
                machine=machine,
                mask=mask,
                values=tuple(vals),
                gate=gate,
                velocity=velocity,
                pitch=pitch,
            )
        )
    return SoundLinkSnapshot(
        sequence=seq,
        timestamp_ns=ns,
        playing=bool(playing_byte),
        beat=beat,
        lanes=tuple(lanes),
    )


def encode_soundlink_v1(snapshot: SoundLinkSnapshot) -> bytes:
    """Encode a ``SoundLinkSnapshot`` into exact 336-byte ``GORGLNK2`` wire bytes.

    Validates all fields strictly and canonicalizes masked-off controls to positive zero.
    """
    if not (0 <= snapshot.sequence < (1 << 64)):
        raise ValueError("sequence must fit in u64")
    if not (0 <= snapshot.timestamp_ns < (1 << 64)):
        raise ValueError("timestamp_ns must fit in u64")
    if not math.isfinite(snapshot.beat) or snapshot.beat < 0.0:
        raise ValueError("beat must be finite and nonnegative")
    if len(snapshot.lanes) != SOUNDLINK_LANES:
        raise ValueError(f"expected {SOUNDLINK_LANES} lanes, got {len(snapshot.lanes)}")

    out = bytearray(
        _SL_HEADER.pack(
            SOUNDLINK_MAGIC,
            SOUNDLINK_VERSION,
            SOUNDLINK_PACKET_BYTES,
            snapshot.sequence,
            snapshot.timestamp_ns,
            1 if snapshot.playing else 0,
            b"\x00" * 7,
            snapshot.beat,
        )
    )
    for lane in snapshot.lanes:
        if not (-1 <= lane.machine <= 191) or not (0 <= lane.mask <= 255):
            raise ValueError(f"invalid lane machine={lane.machine} or mask={lane.mask}")
        if len(lane.values) != SOUNDLINK_PARAMS:
            raise ValueError(f"expected {SOUNDLINK_PARAMS} control values")
        vals = []
        for j, x in enumerate(lane.values):
            if lane.mask & (1 << j):
                if not math.isfinite(x) or not (0.0 <= x <= 1.0):
                    raise ValueError(f"present control {j} out of [0, 1]: {x!r}")
                vals.append(x)
            else:
                vals.append(0.0)
        if lane.gate not in (0.0, 10.0) or not math.isfinite(lane.velocity) or not (0.0 <= lane.velocity <= 10.0):
            raise ValueError(f"invalid gate/velocity: {lane.gate!r}, {lane.velocity!r}")
        if not math.isfinite(lane.pitch):
            raise ValueError(f"non-finite pitch: {lane.pitch!r}")
        out.extend(_SL_LANE.pack(lane.machine, lane.mask, *vals, lane.gate, lane.velocity, lane.pitch))
    return bytes(out)


class SoundLinkReceiver:
    """Pure state machine for ``GORGLNK2`` sequence ordering, 750 ms lease expiry, and rising-edge detection.

    Enforces ``Gorgon/spec/soundlink-udp-v1.md`` §Delivery and state:
    * First valid packet after arm/expiry establishes a baseline (zero synthetic rising edges).
    * Subsequent packets require modular-forward sequence deltas ``1..2^63-1``.
    * Each accepted packet renews the local monotonic 750 ms lease.
    * Stopped snapshots (``playing=False``) are valid and renew the lease, but hold inactive
      gates and re-baseline rising edges before playback resumes.
    """

    def __init__(self, lease_seconds: float = LEASE_SECONDS):
        if not math.isfinite(lease_seconds) or lease_seconds <= 0.0:
            raise ValueError("lease_seconds must be finite and positive")
        self.lease_seconds = float(lease_seconds)
        self._last: Optional[SoundLinkSnapshot] = None
        self._last_at: Optional[float] = None
        self._prev_active_gates: Optional[Tuple[bool, ...]] = None
        self.accepted_packets: int = 0
        self.rejected_packets: int = 0

    def reset(self) -> None:
        self._last = None
        self._last_at = None
        self._prev_active_gates = None

    def is_fresh(self, now: float) -> bool:
        return self._last is not None and self._last_at is not None and (now - self._last_at) < self.lease_seconds

    def current(self, now: float) -> Optional[SoundLinkSnapshot]:
        if not self.is_fresh(now):
            return None
        return self._last

    def accept(self, snapshot: SoundLinkSnapshot, now: float) -> Tuple[bool, Tuple[int, ...]]:
        """Process a decoded snapshot at local monotonic time ``now``.

        Returns ``(accepted, rising_edge_lanes)``.
        """
        fresh = self.is_fresh(now)
        if fresh and self._last is not None:
            if not sequence_is_newer(self._last.sequence, snapshot.sequence):
                self.rejected_packets += 1
                return False, ()
        else:
            # Expired or initial baseline: re-arm without firing synthetic rising edges.
            self._prev_active_gates = None

        self._last = snapshot
        self._last_at = float(now)
        self.accepted_packets += 1

        if not snapshot.playing:
            # Stopped snapshot is valid but inactive; re-baseline gates on resume.
            self._prev_active_gates = None
            return True, ()

        cur_gates = tuple(lane.gate >= 5.0 for lane in snapshot.lanes)
        if self._prev_active_gates is None:
            self._prev_active_gates = cur_gates
            return True, ()

        rising = tuple(
            idx for idx, (prev_g, cur_g) in enumerate(zip(self._prev_active_gates, cur_gates)) if (not prev_g) and cur_g
        )
        self._prev_active_gates = cur_gates
        return True, rising

    def accept_bytes(self, data: Union[bytes, bytearray, memoryview], now: float) -> Tuple[bool, Tuple[int, ...]]:
        snap = decode_soundlink_v1(data)
        if snap is None:
            self.rejected_packets += 1
            return False, ()
        return self.accept(snap, now)


# =============================================================================
# ByteBus LAN v1 (BBL1 / BBQ1 / BBC1) wire codec & stateful receiver
# =============================================================================

@dataclass(frozen=True)
class ByteBusFrame:
    """Decoded 40-byte ``BBL1`` state frame."""

    word: Optional[int]
    stream: int
    session: int
    seq: int
    publications: int
    micros: int


@dataclass(frozen=True)
class ByteBusHealth:
    """Decoded 64-byte ``BBC1`` management telemetry frame."""

    kind: int
    flags: int
    stream: int
    session: int
    seq: int
    micros: int
    received: int
    tail: bytes = b"\xff" * 24


def encode_bbl1(frame: ByteBusFrame) -> bytes:
    """Encode a ``ByteBusFrame`` into exact 40-byte ``BBL1`` wire bytes."""
    if frame.word is not None and not (0 <= frame.word <= 255):
        raise ValueError(f"word must be 0..255 or None, got {frame.word!r}")
    if not (1 <= frame.stream <= 65535):
        raise ValueError(f"stream must be 1..65535, got {frame.stream!r}")
    if not (1 <= frame.session <= _MAX_I64) or not (1 <= frame.seq <= _MAX_I64):
        raise ValueError("session and seq must be in 1..2^63-1")
    if not (0 <= frame.publications <= _MAX_I64) or not (0 <= frame.micros <= _MAX_I64):
        raise ValueError("publications and micros must be in 0..2^63-1")
    present = 1 if frame.word is not None else 0
    word_val = int(frame.word) if frame.word is not None else 0
    return _BBL1_STRUCT.pack(
        BBL1_MAGIC,
        present,
        word_val,
        frame.stream,
        frame.session,
        frame.seq,
        frame.publications,
        frame.micros,
    )


def decode_bbl1(data: Union[bytes, bytearray, memoryview]) -> Optional[ByteBusFrame]:
    """Strictly decode a 40-byte ``BBL1`` datagram (mirrors Leviathan ``bytebus_lan.rs``)."""
    raw = bytes(data)
    if len(raw) != BBL1_BYTES:
        return None
    magic, present, word_byte, stream, session, seq, publications, micros = _BBL1_STRUCT.unpack(raw)
    if magic != BBL1_MAGIC or present > 1 or (present == 0 and word_byte != 0):
        return None
    if stream == 0 or session == 0 or seq == 0:
        return None
    if any(v > _MAX_I64 for v in (session, seq, publications, micros)):
        return None
    return ByteBusFrame(
        word=word_byte if present == 1 else None,
        stream=stream,
        session=session,
        seq=seq,
        publications=publications,
        micros=micros,
    )


def encode_bbq1(stream: int, session: int) -> bytes:
    """Encode a 40-byte ``BBQ1`` ByteBus LAN health probe."""
    if not (1 <= stream <= 65535) or not (1 <= session <= _MAX_I64):
        raise ValueError("stream must be 1..65535 and session in 1..2^63-1")
    return _BBL1_STRUCT.pack(BBQ1_MAGIC, 0, 0, stream, session, 0, 0, 0)


def decode_bbc1(data: Union[bytes, bytearray, memoryview]) -> Optional[ByteBusHealth]:
    """Decode a 64-byte ``BBC1`` ByteBus LAN health reply."""
    raw = bytes(data)
    if len(raw) != BBC1_BYTES:
        return None
    magic, kind, flags, stream, session, seq, micros, received, tail = _BBC1_STRUCT.unpack(raw)
    if magic != BBC1_MAGIC or stream == 0 or session == 0 or seq == 0:
        return None
    if any(v > _MAX_I64 for v in (session, seq, micros, received)):
        return None
    return ByteBusHealth(
        kind=kind,
        flags=flags,
        stream=stream,
        session=session,
        seq=seq,
        micros=micros,
        received=received,
        tail=tail,
    )


class ByteBusLanReceiver:
    """Stateful ``BBL1`` receiver enforcing stream filter, monotonicity, session retirement, and 750 ms lease."""

    def __init__(self, rx_stream: int = 1, lease_seconds: float = LEASE_SECONDS):
        if not (1 <= rx_stream <= 65535):
            raise ValueError("rx_stream must be in 1..65535")
        if not math.isfinite(lease_seconds) or lease_seconds <= 0.0:
            raise ValueError("lease_seconds must be finite and positive")
        self.rx_stream = int(rx_stream)
        self.lease_seconds = float(lease_seconds)
        self._last: Optional[ByteBusFrame] = None
        self._last_at: Optional[float] = None
        self._retired: deque[int] = deque(maxlen=_RETIRED_LIMIT)
        self.accepted_frames: int = 0
        self.rejected_frames: int = 0

    def accept(self, frame: ByteBusFrame, now: float) -> bool:
        if frame.stream != self.rx_stream:
            return False
        if self._last is not None and self._last_at is not None:
            if self._last.session == frame.session:
                if (
                    frame.seq <= self._last.seq
                    or frame.publications < self._last.publications
                    or frame.micros < self._last.micros
                ):
                    self.rejected_frames += 1
                    return False
            else:
                if (now - self._last_at) < self.lease_seconds or frame.session in self._retired:
                    self.rejected_frames += 1
                    return False
                self._retired.append(self._last.session)
        self._last = frame
        self._last_at = float(now)
        self.accepted_frames += 1
        return True

    def accept_bytes(self, data: Union[bytes, bytearray, memoryview], now: float) -> bool:
        frame = decode_bbl1(data)
        if frame is None:
            self.rejected_frames += 1
            return False
        return self.accept(frame, now)

    def word(self, now: float) -> Optional[int]:
        """Return held ByteBus word ``0..255`` while lease is fresh, else ``None`` (absent, not zero)."""
        if self._last is None or self._last_at is None:
            return None
        if (now - self._last_at) >= self.lease_seconds:
            return None
        return self._last.word

    def is_fresh(self, now: float) -> bool:
        return self._last is not None and self._last_at is not None and (now - self._last_at) < self.lease_seconds

    @property
    def last_frame(self) -> Optional[ByteBusFrame]:
        return self._last


def _validate_private_ipv4_endpoint(host: str, port: int, *, allow_ephemeral_port: bool = False) -> Tuple[str, int]:
    addr = ipaddress.IPv4Address(host)
    if not (addr.is_loopback or addr.is_private or addr.is_link_local):
        raise ValueError(f"Endpoint {host!r} must be loopback, private, or link-local IPv4")
    if not allow_ephemeral_port and not (1 <= port <= 65535):
        raise ValueError(f"Port must be in 1..65535, got {port!r}")
    if allow_ephemeral_port and not (0 <= port <= 65535):
        raise ValueError(f"Port must be in 0..65535, got {port!r}")
    return str(addr), int(port)


def _parse_endpoint(endpoint: Union[str, Tuple[str, int]], *, allow_ephemeral_port: bool = False) -> Tuple[str, int]:
    if isinstance(endpoint, tuple):
        host, port = endpoint
        return _validate_private_ipv4_endpoint(str(host), int(port), allow_ephemeral_port=allow_ephemeral_port)
    host_str, sep, port_str = str(endpoint).rpartition(":")
    if not sep:
        raise ValueError(f"Expected 'IPv4:port', got {endpoint!r}")
    return _validate_private_ipv4_endpoint(host_str, int(port_str), allow_ephemeral_port=allow_ephemeral_port)


# =============================================================================
# Live HydraPy Signal receivers (SoundLinkIn & ByteBusLanIn)
# =============================================================================

class _LeaseSignal(Signal):
    """Dynamic signal reading from a thread-safe live receiver getter at evaluation time."""

    def __init__(self, name: str, getter: Callable[[], float]):
        self.name = name
        self._getter = getter

    def value(self, ctx) -> float:
        return float(self._getter())

    def js(self) -> str:
        return str(float(self._getter()))

    def __repr__(self) -> str:
        return f"<BridgeSignal {self.name}={self._getter():.3f}>"


class SoundLinkIn:
    """Live loopback UDP receiver for ``GORGLNK2`` (default ``127.0.0.1:9477``).

    Exposes transport and per-lane telemetry as ordinary HydraPy ``Signal`` objects
    with automatic 750 ms lease expiry and rising-edge ``TrigPhase`` triggers.
    """

    def __init__(
        self,
        host: str = SOUNDLINK_DEFAULT_HOST,
        port: int = SOUNDLINK_DEFAULT_PORT,
        *,
        lease: float = LEASE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        start: bool = True,
    ):
        addr = ipaddress.IPv4Address(host)
        if not addr.is_loopback:
            raise ValueError(f"GORGLNK2 UDP is loopback-only per Gorgon spec; got {host!r}")
        if not (0 <= int(port) <= 65535):
            raise ValueError(f"Invalid UDP port: {port!r}")
        self.host = str(addr)
        self.port = int(port)
        self._clock = clock
        self._lock = threading.Lock()
        self.receiver = SoundLinkReceiver(lease_seconds=lease)
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._trigs: dict[int, TrigPhase] = {}
        self._pending_seeds: deque[Tuple[float, float, float, int, float]] = deque(maxlen=32)
        self._resource_description = f"GORGLNK2 UDP {self.host}:{self.port}"

        self.beat = _LeaseSignal("soundlink.beat", self._get_beat)
        self.playing = _LeaseSignal("soundlink.playing", self._get_playing)
        self.connected = _LeaseSignal("soundlink.connected", self._get_connected)

        _live._RESOURCES.append(self)
        if start:
            _live._open_resource(self, self._start_socket)
        else:
            self._resource_state = "pending"

    def _start_socket(self) -> None:
        if self._sock is not None:
            return
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.05)
        self.port = int(sock.getsockname()[1])
        self._resource_description = f"GORGLNK2 UDP {self.host}:{self.port}"
        self._sock = sock
        t = threading.Thread(target=self._loop, name="hydrapy-gorglnk2", daemon=True)
        self._thread = t
        t.start()

    def _loop(self) -> None:
        sock = self._sock
        while not self._stop.is_set() and sock is not None:
            try:
                data, _ = sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            self.feed_bytes(data)

    def feed_bytes(self, data: Union[bytes, bytearray, memoryview], now: Optional[float] = None) -> bool:
        """Decode and ingest one datagram (used by the UDP thread and deterministic tests)."""
        ts = self._clock() if now is None else float(now)
        with self._lock:
            accepted, rising = self.receiver.accept_bytes(data, ts)
            if accepted and rising:
                snap = self.receiver.current(ts)
                for lane in rising:
                    trig = self._trigs.get(lane)
                    if trig is not None:
                        trig.fire(when=ts)
                    if snap is not None:
                        vel = max(0.25, snap.lanes[lane].velocity / 10.0)
                        u = 0.16 + 0.136 * lane
                        v = 0.25 + 0.50 * ((snap.lanes[lane].pitch + 2.0) / 4.0)
                        v = min(max(v, 0.12), 0.88)
                        self._pending_seeds.append((u, v, 0.085, 0, min(1.0, vel * 0.85)))
            return accepted

    def _snapshot(self) -> Optional[SoundLinkSnapshot]:
        with self._lock:
            return self.receiver.current(self._clock())

    def _get_beat(self) -> float:
        snap = self._snapshot()
        return snap.beat if snap is not None else 0.0

    def _get_playing(self) -> float:
        snap = self._snapshot()
        return 1.0 if (snap is not None and snap.playing) else 0.0

    def _get_connected(self) -> float:
        return 1.0 if self._snapshot() is not None else 0.0

    def gate(self, lane: int) -> Signal:
        if not (0 <= lane < SOUNDLINK_LANES):
            raise ValueError(f"lane must be 0..{SOUNDLINK_LANES - 1}")

        def _read() -> float:
            snap = self._snapshot()
            if snap is None or not snap.playing:
                return 0.0
            return 1.0 if snap.lanes[lane].gate >= 5.0 else 0.0

        return _LeaseSignal(f"soundlink.gate[{lane}]", _read)

    def velocity(self, lane: int) -> Signal:
        if not (0 <= lane < SOUNDLINK_LANES):
            raise ValueError(f"lane must be 0..{SOUNDLINK_LANES - 1}")

        def _read() -> float:
            snap = self._snapshot()
            if snap is None or not snap.playing:
                return 0.0
            return snap.lanes[lane].velocity / 10.0

        return _LeaseSignal(f"soundlink.vel[{lane}]", _read)

    def pitch(self, lane: int) -> Signal:
        if not (0 <= lane < SOUNDLINK_LANES):
            raise ValueError(f"lane must be 0..{SOUNDLINK_LANES - 1}")

        def _read() -> float:
            snap = self._snapshot()
            return snap.lanes[lane].pitch if snap is not None else 0.0

        return _LeaseSignal(f"soundlink.pitch[{lane}]", _read)

    def param(self, lane: int, index: int, default: float = 0.0) -> Signal:
        if not (0 <= lane < SOUNDLINK_LANES) or not (0 <= index < SOUNDLINK_PARAMS):
            raise ValueError("lane must be 0..5 and index 0..7")

        def _read() -> float:
            snap = self._snapshot()
            return snap.lanes[lane].param(index, default) if snap is not None else float(default)

        return _LeaseSignal(f"soundlink.p[{lane},{index}]", _read)

    def trig(self, lane: int, length: float = 0.5) -> TrigPhase:
        if not (0 <= lane < SOUNDLINK_LANES):
            raise ValueError(f"lane must be 0..{SOUNDLINK_LANES - 1}")
        with self._lock:
            existing = self._trigs.get(lane)
            if existing is None:
                existing = TrigPhase(name=f"soundlink.trig[{lane}]", length=length)
                self._trigs[lane] = existing
            return existing

    def machine(self, lane: int) -> int:
        if not (0 <= lane < SOUNDLINK_LANES):
            raise ValueError(f"lane must be 0..{SOUNDLINK_LANES - 1}")
        snap = self._snapshot()
        return snap.lanes[lane].machine if snap is not None else -1

    def take_simtexture_seeds(self) -> list[Tuple[float, float, float, int, float]]:
        """Drain queued ``SimTexture.Seed`` events generated by observed rising gate edges."""
        with self._lock:
            out = list(self._pending_seeds)
            self._pending_seeds.clear()
            return out

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        self._thread = None

    def __enter__(self) -> "SoundLinkIn":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class ByteBusLanIn:
    """Live private/loopback IPv4 UDP receiver for ``ByteBus LAN v1`` (``BBL1`` / ``BBQ1`` / ``BBC1``).

    Preserves the spec rule that timeout (750 ms) makes the remote word ``None`` (absent),
    never silently zero, while exposing HydraPy ``Signal`` helpers (``word``, ``present``,
    ``bit(0..7)``) for patches and SimTexture CRT TV screens.
    """

    def __init__(
        self,
        bind: Union[str, Tuple[str, int]] = ("127.0.0.1", 9488),
        *,
        peer: Optional[Union[str, Tuple[str, int]]] = None,
        rx_stream: int = 1,
        lease: float = LEASE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        start: bool = True,
    ):
        self.bind_host, self.bind_port = _parse_endpoint(bind, allow_ephemeral_port=True)
        self.peer_endpoint = _parse_endpoint(peer) if peer is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self.receiver = ByteBusLanReceiver(rx_stream=rx_stream, lease_seconds=lease)
        self.last_health: Optional[ByteBusHealth] = None
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._resource_description = f"ByteBus LAN v1 {self.bind_host}:{self.bind_port} rx={rx_stream}"

        self.word = _LeaseSignal("bytebus.word", self._get_word_norm)
        self.present = _LeaseSignal("bytebus.present", self._get_present)

        _live._RESOURCES.append(self)
        if start:
            _live._open_resource(self, self._start_socket)
        else:
            self._resource_state = "pending"

    def _start_socket(self) -> None:
        if self._sock is not None:
            return
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_host, self.bind_port))
        sock.settimeout(0.05)
        self.bind_port = int(sock.getsockname()[1])
        self._resource_description = f"ByteBus LAN v1 {self.bind_host}:{self.bind_port} rx={self.receiver.rx_stream}"
        self._sock = sock
        t = threading.Thread(target=self._loop, name="hydrapy-bytebus-lan", daemon=True)
        self._thread = t
        t.start()

    def _loop(self) -> None:
        sock = self._sock
        while not self._stop.is_set() and sock is not None:
            try:
                data, src = sock.recvfrom(128)
            except socket.timeout:
                continue
            except OSError:
                break
            if self.peer_endpoint is not None and src != self.peer_endpoint:
                continue
            self.feed_bytes(data)

    def feed_bytes(self, data: Union[bytes, bytearray, memoryview], now: Optional[float] = None) -> bool:
        """Ingest one UDP datagram (``BBL1`` state or ``BBC1`` health reply)."""
        ts = self._clock() if now is None else float(now)
        with self._lock:
            if len(data) == BBC1_BYTES:
                health = decode_bbc1(data)
                if health is not None:
                    self.last_health = health
                    return True
                return False
            return self.receiver.accept_bytes(data, ts)

    def request_health(self, stream: int, session: int, peer: Optional[Union[str, Tuple[str, int]]] = None) -> None:
        """Send a 40-byte ``BBQ1`` health probe to the configured or explicit peer."""
        target = _parse_endpoint(peer) if peer is not None else self.peer_endpoint
        if target is None or self._sock is None:
            raise RuntimeError("ByteBusLanIn socket and peer endpoint must be open to send BBQ1")
        self._sock.sendto(encode_bbq1(stream, session), target)

    def held_byte(self, now: Optional[float] = None) -> Optional[int]:
        """Exact held ByteBus word ``0..255``, or ``None`` if absent or lease expired."""
        ts = self._clock() if now is None else float(now)
        with self._lock:
            return self.receiver.word(ts)

    def _get_word_norm(self) -> float:
        b = self.held_byte()
        return (b / 255.0) if b is not None else 0.0

    def _get_present(self) -> float:
        return 1.0 if self.held_byte() is not None else 0.0

    def bit(self, index: int) -> Signal:
        if not (0 <= index <= 7):
            raise ValueError("ByteBus bit index must be in 0..7")

        def _read() -> float:
            b = self.held_byte()
            if b is None:
                return 0.0
            return 1.0 if (b & (1 << index)) else 0.0

        return _LeaseSignal(f"bytebus.bit[{index}]", _read)

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.3)
        self._thread = None

    def __enter__(self) -> "ByteBusLanIn":
        return self

    def __exit__(self, *args) -> None:
        self.close()


# =============================================================================
# Direct coupling to hydrapy.simtexture CRT TV uniforms & SimTexture.Seed
# =============================================================================

class SimTextureBridgeDriver:
    """Translates live ``SoundLinkIn`` and/or ``ByteBusLanIn`` telemetry into ``hydrapy.simtexture`` uniforms & seeds.

    Smoothly slews ``tension`` and CRT modulation parameters so live network bursts or 750 ms
    lease drops never introduce abrupt luminance steps or photosafety violations.
    """

    def __init__(
        self,
        soundlink: Optional[SoundLinkIn] = None,
        bytebus: Optional[ByteBusLanIn] = None,
        *,
        base_tension: float = 0.15,
        tension_slew: float = 0.12,
    ):
        self.soundlink = soundlink
        self.bytebus = bytebus
        self.base_tension = float(base_tension)
        self.tension_slew = max(0.01, min(1.0, float(tension_slew)))
        self._smoothed_tension = self.base_tension
        self._last_beat = 0.0

    def params(self, step: int = 0, t: float = 0.0) -> dict[str, float]:
        """Compute current ``SimTexture`` parameter overrides for ``render_simtexture_frames`` or live GL."""
        beat = self._last_beat
        target_tension = self.base_tension
        byte_mod = 0.0

        if self.soundlink is not None:
            snap = self.soundlink._snapshot()
            if snap is not None and snap.playing:
                beat = snap.beat
                self._last_beat = beat
                active_vel = sum(
                    (lane.velocity / 10.0) for lane in snap.lanes if lane.gate >= 5.0
                )
                target_tension = min(0.95, self.base_tension + active_vel * 0.28)
            else:
                # Lease expired or stopped: keep beat steady (no jump) and relax tension smoothly.
                target_tension = self.base_tension

        if self.bytebus is not None:
            word = self.bytebus.held_byte()
            if word is not None:
                byte_mod = word / 255.0
                target_tension = min(0.95, target_tension + byte_mod * 0.25)

        self._smoothed_tension += (target_tension - self._smoothed_tension) * self.tension_slew
        return {
            "beat": float(beat),
            "tension": float(self._smoothed_tension),
            "crt_jitter": float(0.0018 + 0.0032 * self._smoothed_tension),
            "crt_chroma": float(0.014 + 0.012 * byte_mod),
        }

    def seeds(self, step: int = 0, t: float = 0.0) -> list[Tuple[float, float, float, int, float]]:
        """Drain any live rising-edge ``SimTexture.Seed`` pulses from ``SoundLinkIn``."""
        if self.soundlink is None:
            return []
        return self.soundlink.take_simtexture_seeds()
