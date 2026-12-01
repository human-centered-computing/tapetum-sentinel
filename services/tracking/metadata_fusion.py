"""Drone & field telemetry parser and temporal metadata fusion (JSON, CSV, DJI SRT)."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass

from services.common.contracts import Detection, FrameMetadata, GeoMetadata


@dataclass
class TelemetrySample:
    timestamp_sec: float
    geo: GeoMetadata
    frame_index: int | None = None
    camera_id: str | None = None


_SRT_TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_LAT_RE = re.compile(r"latitude\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_LON_RE = re.compile(r"long(?:itude)?\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_ALT_RE = re.compile(r"(?:rel_alt|abs_alt|altitude|alt)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_HDG_RE = re.compile(r"(?:heading|yaw)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_PITCH_RE = re.compile(r"(?:gimbal_pitch|pitch)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_GPS_TUPLE_RE = re.compile(
    r"GPS\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*(?:,\s*([-+]?\d+(?:\.\d+)?))?\s*\)",
    re.IGNORECASE,
)


def _srt_timestamp_to_sec(match: re.Match[str]) -> float:
    hh, mm, ss, ms = (int(match.group(i)) for i in range(1, 5))
    return hh * 3600.0 + mm * 60.0 + ss + ms / 1000.0


def parse_telemetry_sidecar(raw_text: str, filename: str = "telemetry.json") -> list[TelemetrySample]:
    """Parse drone/field telemetry from JSON, CSV, or DJI SRT subtitle sidecar formats."""
    text = raw_text.strip()
    if not text:
        return []

    lower_name = filename.lower()
    if lower_name.endswith(".json") or text.startswith("{") or text.startswith("["):
        return _parse_json_telemetry(text)
    if lower_name.endswith(".srt") or "-->" in text:
        return _parse_srt_telemetry(text)
    return _parse_csv_telemetry(text)


def _parse_json_telemetry(text: str) -> list[TelemetrySample]:
    data = json.loads(text)
    if isinstance(data, dict):
        if "samples" in data and isinstance(data["samples"], list):
            items = data["samples"]
        elif "frames" in data and isinstance(data["frames"], list):
            items = data["frames"]
        else:
            items = [data]
    elif isinstance(data, list):
        items = data
    else:
        return []

    samples: list[TelemetrySample] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        ts = float(item.get("timestamp_sec", item.get("timestamp", idx)))
        geo = GeoMetadata(
            latitude=_opt_float(item.get("latitude", item.get("lat"))),
            longitude=_opt_float(item.get("longitude", item.get("lon", item.get("lng")))),
            altitude_m=_opt_float(item.get("altitude_m", item.get("altitude", item.get("alt")))),
            heading_deg=_opt_float(item.get("heading_deg", item.get("heading"))),
            gimbal_pitch_deg=_opt_float(item.get("gimbal_pitch_deg", item.get("gimbal_pitch"))),
        )
        frame_idx = int(item["frame_index"]) if "frame_index" in item and item["frame_index"] is not None else None
        samples.append(
            TelemetrySample(
                timestamp_sec=ts,
                geo=geo,
                frame_index=frame_idx,
                camera_id=item.get("camera_id"),
            )
        )
    return samples


def _parse_srt_telemetry(text: str) -> list[TelemetrySample]:
    samples: list[TelemetrySample] = []
    blocks = re.split(r"\r?\n\r?\n+", text)
    for block in blocks:
        time_match = _SRT_TIME_RE.search(block)
        if not time_match:
            continue
        ts = _srt_timestamp_to_sec(time_match)
        lat = _regex_float(_LAT_RE, block)
        lon = _regex_float(_LON_RE, block)
        alt = _regex_float(_ALT_RE, block)
        hdg = _regex_float(_HDG_RE, block)
        pitch = _regex_float(_PITCH_RE, block)

        if lat is None or lon is None:
            tuple_match = _GPS_TUPLE_RE.search(block)
            if tuple_match:
                # DJI legacy GPS(lon, lat, alt)
                lon = float(tuple_match.group(1))
                lat = float(tuple_match.group(2))
                if tuple_match.group(3) is not None and alt is None:
                    alt = float(tuple_match.group(3))

        samples.append(
            TelemetrySample(
                timestamp_sec=round(ts, 3),
                geo=GeoMetadata(
                    latitude=lat,
                    longitude=lon,
                    altitude_m=alt,
                    heading_deg=hdg,
                    gimbal_pitch_deg=pitch,
                ),
            )
        )
    return samples


def _parse_csv_telemetry(text: str) -> list[TelemetrySample]:
    reader = csv.DictReader(io.StringIO(text))
    samples: list[TelemetrySample] = []
    for idx, row in enumerate(reader):
        ts = _opt_float(row.get("timestamp_sec") or row.get("timestamp"))
        samples.append(
            TelemetrySample(
                timestamp_sec=ts if ts is not None else float(idx),
                frame_index=int(row["frame_index"]) if row.get("frame_index") else None,
                camera_id=row.get("camera_id") or None,
                geo=GeoMetadata(
                    latitude=_opt_float(row.get("latitude") or row.get("lat")),
                    longitude=_opt_float(row.get("longitude") or row.get("lon")),
                    altitude_m=_opt_float(row.get("altitude_m") or row.get("altitude")),
                    heading_deg=_opt_float(row.get("heading_deg") or row.get("heading")),
                    gimbal_pitch_deg=_opt_float(row.get("gimbal_pitch_deg")),
                ),
            )
        )
    return samples


def fuse_frame_metadata(
    frame_meta: FrameMetadata,
    telemetry: list[TelemetrySample],
    detections: list[Detection],
) -> tuple[FrameMetadata, list[Detection]]:
    """Attach nearest telemetry sample (by frame_index or timestamp_sec) to frame and detections."""
    if not telemetry:
        return (frame_meta, detections)

    matched = next((s for s in telemetry if s.frame_index == frame_meta.frame_index), None)
    if matched is None:
        matched = min(telemetry, key=lambda s: abs(s.timestamp_sec - frame_meta.timestamp_sec))

    fused_frame = frame_meta.model_copy(
        update={
            "geo": matched.geo,
            "camera_id": matched.camera_id or frame_meta.camera_id,
        }
    )
    fused_detections = [det.model_copy(update={"geo": matched.geo}) for det in detections]
    return (fused_frame, fused_detections)


def _opt_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _regex_float(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    return float(match.group(1)) if match else None
