-- 0003_result_pool.sql: Decoupled Producer-Consumer Result Pool for Multi-Enhancer & Multi-Detector Pipelines

CREATE TABLE IF NOT EXISTS pool_frames (
    pool_frame_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    latitude REAL,
    longitude REAL,
    altitude_m REAL,
    heading_deg REAL,
    gimbal_pitch_deg REAL,
    camera_id TEXT,
    raw_image_path TEXT NOT NULL,
    frame_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(mission_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_pool_frames_mission ON pool_frames(mission_id, frame_index);

CREATE TABLE IF NOT EXISTS enhancement_runs (
    enhancement_run_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    enhancer_id TEXT NOT NULL,
    enhancer_name TEXT NOT NULL,
    enhancer_provider TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'running', 'completed', 'failed')
    ),
    total_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_enh_runs_mission ON enhancement_runs(mission_id, created_at);

CREATE TABLE IF NOT EXISTS enhanced_pool_items (
    item_id TEXT PRIMARY KEY,
    enhancement_run_id TEXT NOT NULL REFERENCES enhancement_runs(enhancement_run_id) ON DELETE CASCADE,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    enhancer_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    applied INTEGER NOT NULL DEFAULT 1,
    mean_luminance_before REAL NOT NULL,
    mean_luminance_after REAL NOT NULL,
    contrast_before REAL NOT NULL,
    contrast_after REAL NOT NULL,
    sharpness_before REAL NOT NULL DEFAULT 0.0,
    sharpness_after REAL NOT NULL DEFAULT 0.0,
    processing_ms REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ready',
    created_at TEXT NOT NULL,
    UNIQUE(enhancement_run_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_enh_items_run_frame ON enhanced_pool_items(enhancement_run_id, frame_index);
CREATE INDEX IF NOT EXISTS idx_enh_items_mission_frame ON enhanced_pool_items(mission_id, frame_index);

CREATE TABLE IF NOT EXISTS detection_runs (
    detection_run_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    enhancement_run_id TEXT NOT NULL REFERENCES enhancement_runs(enhancement_run_id) ON DELETE CASCADE,
    enhancer_id TEXT NOT NULL,
    task TEXT NOT NULL,
    detector_id TEXT NOT NULL,
    detector_backend TEXT NOT NULL,
    confidence_threshold REAL NOT NULL DEFAULT 0.25,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'running', 'completed', 'failed')
    ),
    total_frames INTEGER NOT NULL DEFAULT 0,
    processed_frames INTEGER NOT NULL DEFAULT 0,
    total_detections INTEGER NOT NULL DEFAULT 0,
    total_tracks INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    started_at TEXT,
    completed_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_det_runs_mission ON detection_runs(mission_id, created_at);
CREATE INDEX IF NOT EXISTS idx_det_runs_enh ON detection_runs(enhancement_run_id);

CREATE TABLE IF NOT EXISTS detection_pool_frames (
    det_frame_id TEXT PRIMARY KEY,
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(detection_run_id) ON DELETE CASCADE,
    enhancement_run_id TEXT NOT NULL REFERENCES enhancement_runs(enhancement_run_id) ON DELETE CASCADE,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    detection_count INTEGER NOT NULL DEFAULT 0,
    avg_confidence REAL NOT NULL DEFAULT 0.0,
    annotated_image_path TEXT,
    processing_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    UNIQUE(detection_run_id, frame_index)
);

CREATE TABLE IF NOT EXISTS detection_pool_items (
    pool_detection_id TEXT PRIMARY KEY,
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(detection_run_id) ON DELETE CASCADE,
    enhancement_run_id TEXT NOT NULL REFERENCES enhancement_runs(enhancement_run_id) ON DELETE CASCADE,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    timestamp_sec REAL NOT NULL,
    enhancer_id TEXT NOT NULL,
    detector_id TEXT NOT NULL,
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
    annotated_image_path TEXT,
    attributes_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_det_pool_items_run ON detection_pool_items(detection_run_id, frame_index);
CREATE INDEX IF NOT EXISTS idx_det_pool_items_mission ON detection_pool_items(mission_id, frame_index);

CREATE TABLE IF NOT EXISTS pool_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    run_id TEXT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pool_events_mission ON pool_events(mission_id, event_id);
