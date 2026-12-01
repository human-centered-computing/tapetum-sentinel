-- 0002_feedback_and_registry.sql: Validated feedback loop, dataset exports, and model promotions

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

CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback_items(status);
CREATE INDEX IF NOT EXISTS idx_feedback_task_status ON feedback_items(task, status);
CREATE INDEX IF NOT EXISTS idx_feedback_dedup ON feedback_items(dedup_signature);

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
