//! Row accounting and cleanup for disposable observability data.

use serde::{Deserialize, Serialize};

use crate::Result;

use super::{now_ms, Store};

const NORMAL_BLOB_GRACE_MS: i64 = 10 * 60 * 1000;
const PRESSURE_BLOB_GRACE_MS: i64 = 30 * 1000;
const ACTIVE_PRESSURE_BLOB_GRACE_MS: i64 = 60 * 1000;
const LITE_VACUUM_FREELIST_THRESHOLD_BYTES: i64 = 16 * 1024 * 1024;
const TRACE_PRUNE_BATCH: usize = 200;
const TRACE_PRUNE_MAX_PASSES: usize = 20;
const BLOB_GC_BATCH: usize = 500;
const BLOB_GC_MAX_PASSES: usize = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheUsage {
    pub page_size: i64,
    pub page_count: i64,
    pub freelist_count: i64,
    pub bytes: i64,
    pub live_bytes: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CachePruneReport {
    pub evicted_sessions: u64,
    pub evicted_blobs: u64,
    pub evicted_calls: u64,
    pub evicted_traces: u64,
    pub bytes_before: i64,
    pub bytes_after: i64,
    pub live_bytes_after: i64,
    pub over_limit_active_only: bool,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StatisticsStorage {
    pub call_count: i64,
    pub trace_count: i64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum StatisticsStorageScope {
    #[default]
    Details,
    All,
}

impl Store {
    pub async fn statistics_storage(&self) -> Result<StatisticsStorage> {
        let (call_count, trace_count) = sqlx::query_as::<_, (i64, i64)>(
            "SELECT (SELECT COUNT(*) FROM llm_calls), (SELECT COUNT(*) FROM cursor_run_traces)",
        )
        .fetch_one(&self.pool)
        .await?;

        Ok(StatisticsStorage {
            call_count,
            trace_count,
        })
    }

    pub async fn clear_statistics_storage(&self) -> Result<StatisticsStorage> {
        let _write = self.writes.lock().await;
        let mut transaction = self.pool.begin().await?;
        Self::clear_detail_storage_tx(&mut transaction).await?;
        transaction.commit().await?;
        self.statistics_storage().await
    }

    pub async fn clear_all_statistics_storage(&self) -> Result<StatisticsStorage> {
        let _write = self.writes.lock().await;
        let mut transaction = self.pool.begin().await?;
        Self::clear_trace_artifacts_tx(&mut transaction).await?;
        sqlx::query("DELETE FROM llm_calls")
            .execute(&mut *transaction)
            .await?;
        sqlx::query("DELETE FROM cursor_run_traces")
            .execute(&mut *transaction)
            .await?;
        transaction.commit().await?;
        self.statistics_storage().await
    }

    async fn clear_detail_storage_tx(
        transaction: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    ) -> Result<()> {
        sqlx::query("DELETE FROM llm_call_requests")
            .execute(&mut **transaction)
            .await?;
        sqlx::query("DELETE FROM llm_call_response_chunks")
            .execute(&mut **transaction)
            .await?;
        Self::clear_trace_artifacts_tx(transaction).await
    }

    async fn clear_trace_artifacts_tx(
        transaction: &mut sqlx::Transaction<'_, sqlx::Sqlite>,
    ) -> Result<()> {
        sqlx::query(
            "CREATE TEMP TABLE IF NOT EXISTS clear_statistics_blob_ids(
                blob_id BLOB PRIMARY KEY
             )",
        )
        .execute(&mut **transaction)
        .await?;
        sqlx::query("DELETE FROM clear_statistics_blob_ids")
            .execute(&mut **transaction)
            .await?;
        sqlx::query(
            "INSERT OR IGNORE INTO clear_statistics_blob_ids(blob_id)
             SELECT blob_id FROM cursor_run_trace_artifacts",
        )
        .execute(&mut **transaction)
        .await?;
        sqlx::query("DELETE FROM cursor_run_trace_artifacts")
            .execute(&mut **transaction)
            .await?;
        sqlx::query(
            "DELETE FROM blobs
             WHERE blob_id IN (SELECT blob_id FROM clear_statistics_blob_ids)
               AND NOT EXISTS (
                   SELECT 1 FROM cursor_run_trace_artifacts a WHERE a.blob_id = blobs.blob_id
               )
               AND NOT EXISTS (
                   SELECT 1 FROM blob_edges e
                   WHERE e.parent_blob_id = blobs.blob_id OR e.child_blob_id = blobs.blob_id
               )",
        )
        .execute(&mut **transaction)
        .await?;
        sqlx::query("DROP TABLE clear_statistics_blob_ids")
            .execute(&mut **transaction)
            .await?;
        Ok(())
    }

    pub async fn cache_usage(&self) -> Result<CacheUsage> {
        let page_size: i64 = sqlx::query_scalar("PRAGMA page_size")
            .fetch_one(&self.pool)
            .await?;
        let page_count: i64 = sqlx::query_scalar("PRAGMA page_count")
            .fetch_one(&self.pool)
            .await?;
        let freelist_count: i64 = sqlx::query_scalar("PRAGMA freelist_count")
            .fetch_one(&self.pool)
            .await?;
        let bytes = page_size.saturating_mul(page_count).max(0);
        let live_pages = page_count.saturating_sub(freelist_count).max(0);
        let live_bytes = page_size.saturating_mul(live_pages).max(0);
        Ok(CacheUsage {
            page_size,
            page_count,
            freelist_count,
            bytes,
            live_bytes,
        })
    }

    pub async fn idle_conversation_ids(&self, limit: i64) -> Result<Vec<String>> {
        let cap = limit.clamp(1, 2000);
        let rows: Vec<String> = sqlx::query_scalar(
            "SELECT c.conversation_id
             FROM conversations c
             WHERE c.active_run_id IS NULL
               AND NOT EXISTS (
                   SELECT 1 FROM runs r
                   WHERE r.conversation_id = c.conversation_id AND r.status = 'running'
               )
             ORDER BY c.updated_at_ms ASC
             LIMIT ?",
        )
        .bind(cap)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows)
    }

    pub async fn evict_conversations_by_ids(&self, ids: &[String]) -> Result<u64> {
        if ids.is_empty() {
            return Ok(0);
        }
        let _write = self.writes.lock().await;
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("PRAGMA defer_foreign_keys = ON")
            .execute(&mut *tx)
            .await?;
        sqlx::query("CREATE TEMP TABLE IF NOT EXISTS _evict_ids(conversation_id TEXT PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM _evict_ids")
            .execute(&mut *tx)
            .await?;
        for id in ids {
            let trimmed = id.trim();
            if trimmed.is_empty() {
                continue;
            }
            sqlx::query(
                "INSERT OR IGNORE INTO _evict_ids(conversation_id)
                 SELECT c.conversation_id
                 FROM conversations c
                 WHERE c.conversation_id = ?
                   AND c.active_run_id IS NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM runs r
                       WHERE r.conversation_id = c.conversation_id AND r.status = 'running'
                   )",
            )
            .bind(trimmed)
            .execute(&mut *tx)
            .await?;
        }
        let deleted = Self::delete_evict_ids_tx(&mut tx).await?;
        sqlx::query("DROP TABLE _evict_ids")
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(deleted)
    }

    pub async fn evict_oldest_idle_conversation(&self) -> Result<bool> {
        let _write = self.writes.lock().await;
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("PRAGMA defer_foreign_keys = ON")
            .execute(&mut *tx)
            .await?;
        sqlx::query("CREATE TEMP TABLE IF NOT EXISTS _evict_ids(conversation_id TEXT PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM _evict_ids")
            .execute(&mut *tx)
            .await?;
        sqlx::query(
            "INSERT INTO _evict_ids(conversation_id)
             SELECT c.conversation_id
             FROM conversations c
             WHERE c.active_run_id IS NULL
               AND NOT EXISTS (
                   SELECT 1 FROM runs r
                   WHERE r.conversation_id = c.conversation_id AND r.status = 'running'
               )
             ORDER BY c.updated_at_ms ASC
             LIMIT 1",
        )
        .execute(&mut *tx)
        .await?;
        let deleted = Self::delete_evict_ids_tx(&mut tx).await?;
        sqlx::query("DROP TABLE _evict_ids")
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(deleted > 0)
    }

    async fn delete_evict_ids_tx(tx: &mut sqlx::Transaction<'_, sqlx::Sqlite>) -> Result<u64> {
        let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM _evict_ids")
            .fetch_one(&mut **tx)
            .await?;
        if count == 0 {
            return Ok(0);
        }
        sqlx::query(
            "DELETE FROM tool_round_calls
             WHERE round_id IN (
                 SELECT round_id FROM tool_rounds
                 WHERE run_id IN (
                     SELECT run_id FROM runs WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)
                 )
             )",
        )
        .execute(&mut **tx)
        .await?;
        sqlx::query(
            "DELETE FROM tool_rounds
             WHERE run_id IN (
                 SELECT run_id FROM runs WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)
             )",
        )
        .execute(&mut **tx)
        .await?;
        sqlx::query(
            "DELETE FROM runs WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)",
        )
        .execute(&mut **tx)
        .await?;
        sqlx::query("DELETE FROM checkpoint_messages WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)")
            .execute(&mut **tx)
            .await?;
        sqlx::query("DELETE FROM input_anchors WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)")
            .execute(&mut **tx)
            .await?;
        sqlx::query("DELETE FROM conversation_checkpoints WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)")
            .execute(&mut **tx)
            .await?;
        sqlx::query("DELETE FROM messages WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)")
            .execute(&mut **tx)
            .await?;
        let deleted = sqlx::query(
            "DELETE FROM conversations WHERE conversation_id IN (SELECT conversation_id FROM _evict_ids)",
        )
        .execute(&mut **tx)
        .await?
        .rows_affected();
        Ok(deleted)
    }

    pub async fn prune_traces_before(
        &self,
        cutoff_ms: i64,
        batch_size: usize,
    ) -> Result<(u64, u64)> {
        let limit = batch_size.clamp(1, 2000) as i64;
        let _write = self.writes.lock().await;
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("CREATE TEMP TABLE IF NOT EXISTS _prune_calls(call_id TEXT PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM _prune_calls")
            .execute(&mut *tx)
            .await?;
        sqlx::query(
            "INSERT OR IGNORE INTO _prune_calls(call_id)
             SELECT call_id FROM llm_calls WHERE created_at_ms < ? LIMIT ?",
        )
        .bind(cutoff_ms)
        .bind(limit)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "DELETE FROM llm_call_requests WHERE call_id IN (SELECT call_id FROM _prune_calls)",
        )
        .execute(&mut *tx)
        .await?;
        sqlx::query("DELETE FROM llm_call_response_chunks WHERE call_id IN (SELECT call_id FROM _prune_calls)")
            .execute(&mut *tx)
            .await?;
        let calls = sqlx::query(
            "DELETE FROM llm_calls WHERE call_id IN (SELECT call_id FROM _prune_calls)",
        )
        .execute(&mut *tx)
        .await?
        .rows_affected();
        sqlx::query("DROP TABLE _prune_calls")
            .execute(&mut *tx)
            .await?;

        sqlx::query("CREATE TEMP TABLE IF NOT EXISTS _prune_traces(request_id TEXT PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM _prune_traces")
            .execute(&mut *tx)
            .await?;
        sqlx::query(
            "INSERT OR IGNORE INTO _prune_traces(request_id)
             SELECT request_id FROM cursor_run_traces WHERE received_at_ms < ? LIMIT ?",
        )
        .bind(cutoff_ms)
        .bind(limit)
        .execute(&mut *tx)
        .await?;
        sqlx::query("DELETE FROM cursor_run_trace_artifacts WHERE request_id IN (SELECT request_id FROM _prune_traces)")
            .execute(&mut *tx)
            .await?;
        let traces = sqlx::query("DELETE FROM cursor_run_traces WHERE request_id IN (SELECT request_id FROM _prune_traces)")
            .execute(&mut *tx)
            .await?
            .rows_affected();
        sqlx::query("DROP TABLE _prune_traces")
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok((calls, traces))
    }

    async fn has_running_run(&self) -> Result<bool> {
        Ok(sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT 1 FROM runs WHERE status = 'running')",
        )
        .fetch_one(&self.pool)
        .await?)
    }

    /// Bounds the in-memory lite database by evicting oldest idle conversations
    /// and unreferenced blobs without interrupting active runs.
    pub async fn enforce_lite_memory_limit(
        &self,
        limit_bytes: i64,
        traces_retention_days: i64,
        extra_evict_ids: &[String],
    ) -> Result<CachePruneReport> {
        let initial = self.cache_usage().await?;
        let mut evicted_sessions = 0u64;
        let mut evicted_blobs = 0u64;
        let mut evicted_calls = 0u64;
        let mut evicted_traces = 0u64;

        if !extra_evict_ids.is_empty() {
            evicted_sessions += self.evict_conversations_by_ids(extra_evict_ids).await?;
        }

        if traces_retention_days > 0 {
            let cutoff_ms =
                now_ms().saturating_sub(traces_retention_days.saturating_mul(86_400_000));
            for _ in 0..TRACE_PRUNE_MAX_PASSES {
                let (calls, traces) = self
                    .prune_traces_before(cutoff_ms, TRACE_PRUNE_BATCH)
                    .await?;
                evicted_calls += calls;
                evicted_traces += traces;
                if calls == 0 && traces == 0 {
                    break;
                }
            }
        }

        for _ in 0..BLOB_GC_MAX_PASSES {
            let gc = self
                .gc_unreferenced_blobs(NORMAL_BLOB_GRACE_MS, BLOB_GC_BATCH)
                .await?;
            evicted_blobs += gc.deleted;
            if gc.deleted == 0 {
                break;
            }
        }

        let mut usage = self.cache_usage().await?;
        let mut over_limit_active_only = false;
        while limit_bytes > 0 && usage.live_bytes > limit_bytes {
            if !self.evict_oldest_idle_conversation().await? {
                over_limit_active_only = true;
                break;
            }
            evicted_sessions += 1;
            let grace_ms = if self.has_running_run().await? {
                ACTIVE_PRESSURE_BLOB_GRACE_MS
            } else {
                PRESSURE_BLOB_GRACE_MS
            };
            loop {
                let gc = self.gc_unreferenced_blobs(grace_ms, BLOB_GC_BATCH).await?;
                evicted_blobs += gc.deleted;
                if gc.deleted == 0 {
                    break;
                }
            }
            usage = self.cache_usage().await?;
        }

        if limit_bytes > 0 && usage.live_bytes > limit_bytes {
            let grace_ms = if self.has_running_run().await? {
                ACTIVE_PRESSURE_BLOB_GRACE_MS
            } else {
                PRESSURE_BLOB_GRACE_MS
            };
            for _ in 0..BLOB_GC_MAX_PASSES {
                let gc = self.gc_unreferenced_blobs(grace_ms, BLOB_GC_BATCH).await?;
                evicted_blobs += gc.deleted;
                if gc.deleted == 0 {
                    break;
                }
            }
            usage = self.cache_usage().await?;
            over_limit_active_only = usage.live_bytes > limit_bytes;
        }

        // In SQLite memory mode, DELETE returns pages to the freelist instead of the OS.
        let freelist_bytes = usage.freelist_count.saturating_mul(usage.page_size);
        if limit_bytes > 0
            && usage.bytes > limit_bytes
            && freelist_bytes >= LITE_VACUUM_FREELIST_THRESHOLD_BYTES
        {
            let _write = self.writes.lock().await;
            let _ = sqlx::query("VACUUM").execute(&self.pool).await;
            usage = self.cache_usage().await?;
        }

        Ok(CachePruneReport {
            evicted_sessions,
            evicted_blobs,
            evicted_calls,
            evicted_traces,
            bytes_before: initial.bytes,
            bytes_after: usage.bytes,
            live_bytes_after: usage.live_bytes,
            over_limit_active_only,
        })
    }
}
