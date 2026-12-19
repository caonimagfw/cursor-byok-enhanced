//! Enforces Conversation ownership during concurrent writes.
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};
use sqlx::{Row, Sqlite, Transaction};

use crate::{Error, Result};

use super::{now_ms, Store};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlobId([u8; 32]);

impl BlobId {
    pub fn digest(data: &[u8]) -> Self {
        Self(Sha256::digest(data).into())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let value: [u8; 32] = bytes.try_into().map_err(|_| {
            Error::Protocol(format!("BlobID must be 32 bytes, got {}", bytes.len()))
        })?;
        Ok(Self(value))
    }

    pub fn from_base64(value: &str) -> Result<Self> {
        let decoded = STANDARD
            .decode(value)
            .map_err(|error| Error::Protocol(format!("invalid BlobID base64: {error}")))?;
        Self::from_bytes(&decoded)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
    pub fn to_base64(&self) -> String {
        STANDARD.encode(self.0)
    }
}

#[derive(Clone, Debug)]
pub struct BlobEdge {
    pub child: BlobId,
    pub field_name: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BlobGcResult {
    pub deleted: u64,
    pub visited_roots: u64,
}

impl Store {
    pub async fn put_blob(&self, data: &[u8], edges: &[BlobEdge]) -> Result<BlobId> {
        let _write = self.writes.lock().await;
        let blob_id = BlobId::digest(data);
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        Self::put_blob_tx(&mut tx, &blob_id, data, edges).await?;
        tx.commit().await?;
        Ok(blob_id)
    }

    pub(crate) async fn put_blob_tx(
        tx: &mut Transaction<'_, Sqlite>,
        blob_id: &BlobId,
        data: &[u8],
        edges: &[BlobEdge],
    ) -> Result<()> {
        let now = now_ms();
        // Refresh last_used_at_ms only when older than 10s (below 30s pressure grace) to limit write amplification.
        sqlx::query(
            "INSERT INTO blobs(blob_id, data, created_at_ms, last_used_at_ms) VALUES (?, ?, ?, ?)
             ON CONFLICT(blob_id) DO UPDATE SET last_used_at_ms = excluded.last_used_at_ms
             WHERE blobs.last_used_at_ms < excluded.last_used_at_ms - 10000",
        )
            .bind(blob_id.as_bytes().as_slice())
            .bind(data)
            .bind(now)
            .bind(now)
            .execute(&mut **tx)
            .await?;
        for edge in edges {
            sqlx::query(
                "INSERT OR IGNORE INTO blob_edges(parent_blob_id, child_blob_id, field_name) VALUES (?, ?, ?)",
            )
            .bind(blob_id.as_bytes().as_slice())
            .bind(edge.child.as_bytes().as_slice())
            .bind(&edge.field_name)
            .execute(&mut **tx)
            .await?;
        }
        Ok(())
    }

    pub async fn get_blob(&self, blob_id: &BlobId) -> Result<Option<Vec<u8>>> {
        Ok(sqlx::query("SELECT data FROM blobs WHERE blob_id = ?")
            .bind(blob_id.as_bytes().as_slice())
            .fetch_optional(&self.pool)
            .await?
            .map(|row| row.get(0)))
    }

    pub async fn blob_closure(&self, roots: &[BlobId]) -> Result<Vec<BlobId>> {
        let mut seen = std::collections::HashSet::new();
        let mut stack = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            let rows = sqlx::query("SELECT child_blob_id FROM blob_edges WHERE parent_blob_id = ?")
                .bind(id.as_bytes().as_slice())
                .fetch_all(&self.pool)
                .await?;
            for row in rows {
                stack.push(BlobId::from_bytes(row.get::<Vec<u8>, _>(0).as_slice())?);
            }
        }
        let mut closure: Vec<_> = seen.into_iter().collect();
        closure.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        Ok(closure)
    }

    /// Reclaims unreachable blobs older than `grace_ms` in one bounded batch.
    ///
    /// Roots cover trace artifacts, image references in surviving messages, and
    /// every blob touched within the grace window (protecting in-flight writes
    /// before their reference row commits).
    pub async fn gc_unreferenced_blobs(
        &self,
        grace_ms: i64,
        batch_size: usize,
    ) -> Result<BlobGcResult> {
        let limit = batch_size.clamp(1, 2000);
        let cutoff_ms = now_ms().saturating_sub(grace_ms.max(0));

        let mut reachable = std::collections::HashSet::new();
        let artifact_rows: Vec<Vec<u8>> =
            sqlx::query_scalar("SELECT DISTINCT blob_id FROM cursor_run_trace_artifacts")
                .fetch_all(&self.pool)
                .await?;
        for raw in artifact_rows {
            if let Ok(id) = BlobId::from_bytes(&raw) {
                reachable.insert(id);
            }
        }

        let message_refs: Vec<Option<String>> = sqlx::query_scalar(
            "SELECT json_extract(payload_json, '$.content.image.blob_id')
             FROM messages WHERE payload_json LIKE '%\"blob_id\"%'",
        )
        .fetch_all(&self.pool)
        .await?;
        for encoded in message_refs.into_iter().flatten() {
            if let Ok(id) = BlobId::from_base64(&encoded) {
                reachable.insert(id);
            }
        }

        let recent_rows: Vec<Vec<u8>> = sqlx::query_scalar(
            "SELECT blob_id FROM blobs
             WHERE COALESCE(NULLIF(last_used_at_ms, 0), created_at_ms) >= ?",
        )
        .bind(cutoff_ms)
        .fetch_all(&self.pool)
        .await?;
        for raw in recent_rows {
            if let Ok(id) = BlobId::from_bytes(&raw) {
                reachable.insert(id);
            }
        }

        let visited_roots = reachable.len() as u64;

        let mut children_by_parent: std::collections::HashMap<BlobId, Vec<BlobId>> =
            std::collections::HashMap::new();
        let edge_rows: Vec<(Vec<u8>, Vec<u8>)> =
            sqlx::query_as("SELECT parent_blob_id, child_blob_id FROM blob_edges")
                .fetch_all(&self.pool)
                .await?;
        for (parent_raw, child_raw) in edge_rows {
            if let (Ok(parent), Ok(child)) = (
                BlobId::from_bytes(&parent_raw),
                BlobId::from_bytes(&child_raw),
            ) {
                children_by_parent.entry(parent).or_default().push(child);
            }
        }

        let mut stack: Vec<BlobId> = reachable.iter().cloned().collect();
        while let Some(parent) = stack.pop() {
            if let Some(children) = children_by_parent.get(&parent) {
                for child in children {
                    if reachable.insert(child.clone()) {
                        stack.push(child.clone());
                    }
                }
            }
        }

        let candidates: Vec<Vec<u8>> = sqlx::query_scalar(
            "SELECT blob_id FROM blobs
             WHERE COALESCE(NULLIF(last_used_at_ms, 0), created_at_ms) < ?
             ORDER BY COALESCE(NULLIF(last_used_at_ms, 0), created_at_ms) ASC",
        )
        .bind(cutoff_ms)
        .fetch_all(&self.pool)
        .await?;
        let mut doomed = Vec::new();
        for raw in candidates {
            if doomed.len() >= limit {
                break;
            }
            if let Ok(id) = BlobId::from_bytes(&raw) {
                if !reachable.contains(&id) {
                    doomed.push(raw);
                }
            }
        }
        if doomed.is_empty() {
            return Ok(BlobGcResult {
                deleted: 0,
                visited_roots,
            });
        }

        let _write = self.writes.lock().await;
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("CREATE TEMP TABLE IF NOT EXISTS _gc_doomed(blob_id BLOB PRIMARY KEY)")
            .execute(&mut *tx)
            .await?;
        sqlx::query("DELETE FROM _gc_doomed")
            .execute(&mut *tx)
            .await?;
        for raw in &doomed {
            sqlx::query("INSERT OR IGNORE INTO _gc_doomed(blob_id) VALUES (?)")
                .bind(raw.as_slice())
                .execute(&mut *tx)
                .await?;
        }
        // Re-check references inside the write transaction so concurrent writes cannot lose a blob.
        sqlx::query(
            "DELETE FROM _gc_doomed
             WHERE EXISTS (
                 SELECT 1 FROM blobs b
                 WHERE b.blob_id = _gc_doomed.blob_id
                   AND COALESCE(NULLIF(b.last_used_at_ms, 0), b.created_at_ms) >= ?
             )
             OR EXISTS (
                 SELECT 1 FROM cursor_run_trace_artifacts a
                 WHERE a.blob_id = _gc_doomed.blob_id
             )",
        )
        .bind(cutoff_ms)
        .execute(&mut *tx)
        .await?;
        loop {
            let spared = sqlx::query(
                "DELETE FROM _gc_doomed
                 WHERE EXISTS (
                     SELECT 1 FROM blob_edges e
                     WHERE e.child_blob_id = _gc_doomed.blob_id
                       AND NOT EXISTS (
                           SELECT 1 FROM _gc_doomed d WHERE d.blob_id = e.parent_blob_id
                       )
                 )",
            )
            .execute(&mut *tx)
            .await?
            .rows_affected();
            if spared == 0 {
                break;
            }
        }
        // blob_edges references blobs without ON DELETE CASCADE, so drop incident edges first.
        sqlx::query(
            "DELETE FROM blob_edges
             WHERE parent_blob_id IN (SELECT blob_id FROM _gc_doomed)
                OR child_blob_id IN (SELECT blob_id FROM _gc_doomed)",
        )
        .execute(&mut *tx)
        .await?;
        let deleted = sqlx::query("DELETE FROM blobs WHERE blob_id IN (SELECT blob_id FROM _gc_doomed)")
            .execute(&mut *tx)
            .await?
            .rows_affected();
        sqlx::query("DROP TABLE _gc_doomed")
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(BlobGcResult {
            deleted,
            visited_roots,
        })
    }
}
