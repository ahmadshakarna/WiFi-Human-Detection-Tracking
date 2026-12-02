from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

CSI_MAGIC = 0xC5110001


@dataclass
class CSIFrame:
    node_id: int
    antennas: int
    subcarriers: int
    frequency_mhz: int
    sequence: int
    rssi: int
    noise_floor: int
    amplitudes: np.ndarray
    phases: np.ndarray


def parse_csi_datagram(packet: bytes) -> CSIFrame | None:
    """Parse the project's UDP datagram; accept an optional 4-byte length prefix."""
    candidates = [packet]
    if len(packet) >= 24:
        declared = int.from_bytes(packet[:4], "little")
        if declared in (len(packet), len(packet) - 4):
            candidates.insert(0, packet[4:])

    for buf in candidates:
        if len(buf) < 20:
            continue
        if int.from_bytes(buf[0:4], "little") != CSI_MAGIC:
            continue

        node_id = buf[4]
        antennas = buf[5]
        subcarriers = int.from_bytes(buf[6:8], "little")
        frequency_mhz = int.from_bytes(buf[8:12], "little")
        sequence = int.from_bytes(buf[12:16], "little")
        rssi = int.from_bytes(buf[16:17], "little", signed=True)
        if rssi > 0:
            rssi = -rssi
        noise_floor = int.from_bytes(buf[17:18], "little", signed=True)

        if not (1 <= antennas <= 8 and 1 <= subcarriers <= 512):
            continue

        pairs = antennas * subcarriers
        end = 20 + pairs * 2
        if len(buf) < end:
            continue

        iq = np.frombuffer(buf[20:end], dtype=np.int8).astype(np.float32).reshape(-1, 2)
        i_values, q_values = iq[:, 0], iq[:, 1]
        amplitudes = np.sqrt(i_values * i_values + q_values * q_values)
        phases = np.arctan2(q_values, i_values)
        return CSIFrame(
            node_id=node_id,
            antennas=antennas,
            subcarriers=subcarriers,
            frequency_mhz=frequency_mhz,
            sequence=sequence,
            rssi=rssi,
            noise_floor=noise_floor,
            amplitudes=amplitudes,
            phases=phases,
        )
    return None


@dataclass
class NodeHistory:
    frames: deque = field(default_factory=lambda: deque(maxlen=100))
    baseline: np.ndarray | None = None
    baseline_samples: int = 0
    mean_history: deque = field(default_factory=lambda: deque(maxlen=128))
    last_sequence: int | None = None


class CSIProcessor:
    """Lightweight per-node CSI feature extraction and occupancy baseline."""

    def __init__(self):
        self.nodes: dict[int, NodeHistory] = {}
        self.total_packets = 0
        self.invalid_packets = 0
        self.last_packet_at: float | None = None

    def process(self, packet: bytes) -> dict | None:
        frame = parse_csi_datagram(packet)
        if frame is None:
            self.invalid_packets += 1
            return None

        self.total_packets += 1
        self.last_packet_at = time.time()
        state = self.nodes.setdefault(frame.node_id, NodeHistory())

        if state.frames and state.frames[-1].shape != frame.amplitudes.shape:
            state.frames.clear()
            state.baseline = None
            state.baseline_samples = 0
            state.mean_history.clear()

        current = frame.amplitudes.astype(np.float32)
        previous = state.frames[-1] if state.frames else None
        state.frames.append(current.copy())
        mean_amp = float(np.mean(current))
        state.mean_history.append(mean_amp)

        variance = float(np.var(current))
        spectral_power = float(np.mean(current * current))
        motion_power = float(np.mean((current - previous) ** 2)) if previous is not None else 0.0
        motion_ratio = float(np.sqrt(motion_power) / max(mean_amp, 1.0))

        # Calibrate an empty-room reference during the first 50 frames.
        if state.baseline is None:
            state.baseline = current.copy()
            state.baseline_samples = 1
        elif state.baseline_samples < 50:
            n = state.baseline_samples
            state.baseline += (current - state.baseline) / (n + 1)
            state.baseline_samples += 1

        if state.baseline_samples >= 50 and state.baseline is not None:
            presence_score = float(np.mean(np.abs(current - state.baseline)) /
                                   max(float(np.mean(state.baseline)), 1.0))
        else:
            presence_score = 0.0

        presence = state.baseline_samples >= 50 and presence_score >= 0.08
        moving = presence and motion_ratio >= 0.018
        motion_level = "present_moving" if moving else ("present_stationary" if presence else "absent")

        # Update the empty-room baseline slowly only while the area is judged empty.
        if not presence and state.baseline is not None and state.baseline_samples >= 50:
            state.baseline = 0.995 * state.baseline + 0.005 * current

        means = np.asarray(state.mean_history, dtype=np.float32)
        dominant_hz = 0.0
        if len(means) >= 32:
            centered = means - np.mean(means)
            spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(centered)))) ** 2
            freqs = np.fft.rfftfreq(len(centered), d=0.1)
            valid = np.where((freqs >= 0.1) & (freqs <= 4.0))[0]
            if len(valid):
                dominant_hz = float(freqs[valid[np.argmax(spectrum[valid])]])

        change_points = int(np.count_nonzero(np.abs(np.diff(current)) > max(mean_amp * 0.2, 1.0)))
        confidence = float(np.clip(0.5 + presence_score * 2.0, 0.0, 0.99)) if presence else 0.0

        nodes = []
        for node_id, history in self.nodes.items():
            nodes.append({
                "node_id": node_id,
                "rssi_dbm": float(frame.rssi) if node_id == frame.node_id else 0.0,
                "subcarrier_count": int(frame.subcarriers) if node_id == frame.node_id else int(history.frames[-1].size),
            })

        return {
            "type": "sensing_update",
            "timestamp": time.time(),
            "source": "esp32_udp",
            "tick": self.total_packets,
            "nodes": nodes,
            "features": {
                "mean_rssi": float(frame.rssi),
                "variance": variance,
                "motion_band_power": motion_power,
                "breathing_band_power": float(np.var(means)) if len(means) > 1 else 0.0,
                "dominant_freq_hz": dominant_hz,
                "change_points": change_points,
                "spectral_power": spectral_power,
            },
            "classification": {
                "motion_level": motion_level,
                "presence": bool(presence),
                "confidence": confidence,
            },
            "estimated_persons": 1 if presence else 0,
            "node_features": [{
                "node_id": frame.node_id,
                "sequence": frame.sequence,
                "rssi_dbm": frame.rssi,
                "subcarrier_count": frame.subcarriers,
                "presence_score": presence_score,
                "motion_ratio": motion_ratio,
            }],
        }


class UDPReceiver(asyncio.DatagramProtocol):
    def __init__(self, on_update):
        self.on_update = on_update
        self.transport = None
        self.processor = CSIProcessor()

    def connection_made(self, transport):
        self.transport = transport
        print("WiFiSense AI UDP receiver listening on 0.0.0.0:5005")

    def datagram_received(self, data, addr):
        update = self.processor.process(data)
        if update is not None:
            asyncio.create_task(self.on_update(update))
        elif self.processor.invalid_packets <= 5:
            print(f"Ignored non-CSI UDP packet from {addr}; bytes={len(data)}")

    def error_received(self, exc):
        print("UDP receiver error:", exc)
