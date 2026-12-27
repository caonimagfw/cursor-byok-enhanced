-- Classifies provider usage reports: trusted, implausible (above the request
-- byte ceiling), inconsistent (cache above total, or far from the local
-- estimate) or missing. Reported values are never rewritten.
ALTER TABLE llm_calls ADD COLUMN usage_trust TEXT;
-- The provider usage object exactly as reported, before any interpretation.
ALTER TABLE llm_calls ADD COLUMN reported_usage_json TEXT;
-- Bytes of the request body actually sent to the provider.
ALTER TABLE llm_calls ADD COLUMN wire_bytes INTEGER;
