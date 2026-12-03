-- 0001_initial.sql: Core mission, frame, track, detection, and FTS5 evidence index tables

CREATE TABLE IF NOT EXISTS missions (
    mission_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    task TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    camera_id TEXT,
    fps REAL NOT NULL DEFAULT 1.0,
    total_frames INTEGER NOT NULL DEFAULT 0,
    enhanced_enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'completed',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    mean_luminance_before REAL,
    mean_luminance_after REAL,
    enhancement_applied INTEGER NOT NULL DEFAULT 0,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    heading_deg REAL,
    gimbal_pitch_deg REAL,
    original_image_path TEXT,
    enhanced_image_path TEXT,
    annotated_image_path TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(mission_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_frames_mission_time ON frames(mission_id, timestamp_sec);

CREATE TABLE IF NOT EXISTS tracks (
    track_uid TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    primary_class TEXT NOT NULL,
    first_frame_index INTEGER NOT NULL,
    last_frame_index INTEGER NOT NULL,
    first_timestamp_sec REAL NOT NULL,
    last_timestamp_sec REAL NOT NULL,
    detection_count INTEGER NOT NULL DEFAULT 0,
    avg_confidence REAL NOT NULL DEFAULT 0.0,
    max_confidence REAL NOT NULL DEFAULT 0.0,
    first_latitude REAL,
    first_longitude REAL,
    last_latitude REAL,
    last_longitude REAL,
    UNIQUE(mission_id, track_id)
);

CREATE INDEX IF NOT EXISTS idx_tracks_mission_class ON tracks(mission_id, primary_class);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    track_id INTEGER,
    class_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    model_id TEXT NOT NULL,
    evidence_path TEXT,
    attributes_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_detections_mission_frame ON detections(mission_id, frame_index);
CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(mission_id, class_name);
CREATE INDEX IF NOT EXISTS idx_detections_track ON detections(mission_id, track_id);

CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    detection_id UNINDEXED,
    mission_id UNINDEXED,
    searchable_text
);
