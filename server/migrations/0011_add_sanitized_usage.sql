-- Marks usage rows whose counts were replaced or trimmed locally by sanitize_usage.
ALTER TABLE llm_calls ADD COLUMN sanitized_usage INTEGER NOT NULL DEFAULT 0;
