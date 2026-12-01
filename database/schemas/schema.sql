-- Tapetum Sentinel Canonical Local-First SQLite Schema
-- Applied incrementally via database/migrations/*.sql

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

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

CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
    detection_id UNINDEXED,
    mission_id UNINDEXED,
    searchable_text
);

CREATE TABLE IF NOT EXISTS feedback_items (
    feedback_id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(mission_id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL,
    detection_id TEXT,
    task TEXT NOT NULL,
    feedback_type TEXT NOT NULL CHECK (
        feedback_type IN ('missed_detection', 'false_positive', 'wrong_class', 'poor_bbox')
    ),
    proposed_class TEXT,
    original_class TEXT,
    bbox_x1 REAL,
    bbox_y1 REAL,
    bbox_x2 REAL,
    bbox_y2 REAL,
    frame_width INTEGER NOT NULL,
    frame_height INTEGER NOT NULL,
    frame_sha256 TEXT NOT NULL,
    image_path TEXT,
    contributor_id TEXT NOT NULL DEFAULT 'local-operator',
    license TEXT NOT NULL DEFAULT 'AGPL-3.0',
    privacy_cleared INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'submitted' CHECK (
        status IN ('submitted', 'validation_failed', 'validated', 'approved', 'rejected')
    ),
    validation_errors_json TEXT NOT NULL DEFAULT '[]',
    dedup_signature TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback_reviews (
    review_id TEXT PRIMARY KEY,
    feedback_id TEXT NOT NULL REFERENCES feedback_items(feedback_id) ON DELETE CASCADE,
    reviewer_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    privacy_verified INTEGER NOT NULL DEFAULT 0,
    license_verified INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_exports (
    export_id TEXT PRIMARY KEY,
    dataset_version TEXT NOT NULL UNIQUE,
    task TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    total_samples INTEGER NOT NULL,
    train_count INTEGER NOT NULL,
    val_count INTEGER NOT NULL,
    test_count INTEGER NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_promotions (
    promotion_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    previous_model_id TEXT,
    new_model_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('activate', 'rollback', 'promote')),
    approved_by TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
