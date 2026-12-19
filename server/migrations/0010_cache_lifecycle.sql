-- Adds cache lifecycle metadata and indexes without rewriting or deleting existing rows.
ALTER TABLE blobs ADD COLUMN last_used_at_ms INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS conversations_updated_at
ON conversations(updated_at_ms);

CREATE INDEX IF NOT EXISTS runs_conversation_updated
ON runs(conversation_id, updated_at_ms);

CREATE INDEX IF NOT EXISTS blobs_created_at
ON blobs(created_at_ms);

CREATE INDEX IF NOT EXISTS cursor_run_trace_artifacts_blob
ON cursor_run_trace_artifacts(blob_id);
