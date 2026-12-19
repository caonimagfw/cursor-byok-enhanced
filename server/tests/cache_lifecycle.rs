//! Verifies bounded cache eviction, blob GC roots, and recovery after local eviction.
#[path = "support/fixtures.rs"]
mod fixtures;

use cursor_server::{
    model::{
        CanonicalMessage, ConversationId, MessageContent, Origin, Role, ToolImageReference,
        ToolResultContent,
    },
    store::BlobEdge,
};

#[tokio::test]
async fn evicted_conversation_restores_from_imported_checkpoint() {
    let (_dir, store) = fixtures::temp_store().await;
    let conversation_id = ConversationId::new("restore-after-evict");
    let messages = vec![
        fixtures::user("u1", "first question"),
        CanonicalMessage::text("a1", Role::Assistant, Origin::Assistant, "first answer"),
        fixtures::user("u2", "follow up"),
    ];
    store
        .import_checkpoint(&conversation_id, &messages)
        .await
        .unwrap();

    let evicted = store
        .evict_conversations_by_ids(&[conversation_id.as_str().to_string()])
        .await
        .unwrap();
    assert_eq!(evicted, 1);
    assert!(store
        .conversation(&conversation_id)
        .await
        .unwrap()
        .is_none());

    let restored_checkpoint = store
        .import_checkpoint(&conversation_id, &messages)
        .await
        .unwrap();
    let restored = store
        .load_checkpoint_messages(restored_checkpoint)
        .await
        .unwrap();
    assert_eq!(restored, messages);
}

#[tokio::test]
async fn blob_gc_keeps_message_image_trace_and_grace_blobs_and_drops_orphans() {
    let (_dir, store) = fixtures::temp_store().await;
    let old_ts = 1_000i64;

    let orphan_child = store.put_blob(b"orphan-child", &[]).await.unwrap();
    let orphan_parent = store
        .put_blob(
            b"orphan-parent",
            &[BlobEdge {
                child: orphan_child.clone(),
                field_name: "child".into(),
            }],
        )
        .await
        .unwrap();

    let image_blob = store.put_blob(b"read-image-bytes", &[]).await.unwrap();
    let live_child = store.put_blob(b"live-child", &[]).await.unwrap();
    let recent_parent = store
        .put_blob(
            b"recent-parent",
            &[BlobEdge {
                child: live_child.clone(),
                field_name: "child".into(),
            }],
        )
        .await
        .unwrap();

    let conversation_id = ConversationId::new("image-owner");
    let message = CanonicalMessage {
        message_id: "tool-1".into(),
        role: Role::Tool,
        origin: Origin::Tool,
        content: MessageContent::ToolResult(ToolResultContent {
            call_id: "call-1".into(),
            name: "Read".into(),
            content: "Read image file: a.png".into(),
            is_error: false,
            image: Some(ToolImageReference {
                blob_id: image_blob.to_base64(),
                mime_type: "image/png".into(),
                path: "a.png".into(),
            }),
            provider_parts: Vec::new(),
        }),
        runtime_event_id: None,
    };
    store
        .import_checkpoint(&conversation_id, &[message])
        .await
        .unwrap();

    for id in [&orphan_child, &orphan_parent, &image_blob, &live_child] {
        sqlx::query("UPDATE blobs SET created_at_ms = ?, last_used_at_ms = ? WHERE blob_id = ?")
            .bind(old_ts)
            .bind(old_ts)
            .bind(id.as_bytes().as_slice())
            .execute(store.pool())
            .await
            .unwrap();
    }

    let result = store.gc_unreferenced_blobs(60_000, 100).await.unwrap();
    assert_eq!(result.deleted, 2);
    assert!(store.get_blob(&orphan_parent).await.unwrap().is_none());
    assert!(store.get_blob(&orphan_child).await.unwrap().is_none());
    assert!(store.get_blob(&image_blob).await.unwrap().is_some());
    assert!(store.get_blob(&recent_parent).await.unwrap().is_some());
    assert!(store.get_blob(&live_child).await.unwrap().is_some());
}

#[tokio::test]
async fn lite_memory_limit_evicts_oldest_idle_and_keeps_active_conversation() {
    let store = cursor_server::store::Store::connect_lite().await.unwrap();
    let active_id = ConversationId::new("active-chat");
    let idle_old_id = ConversationId::new("idle-old");
    let idle_new_id = ConversationId::new("idle-new");

    store.ensure_conversation(&active_id).await.unwrap();
    store.ensure_conversation(&idle_old_id).await.unwrap();
    store.ensure_conversation(&idle_new_id).await.unwrap();

    let active_checkpoint = store
        .conversation(&active_id)
        .await
        .unwrap()
        .unwrap()
        .current_checkpoint_id;
    sqlx::query(
        "INSERT INTO runs(
            run_id, conversation_id, base_checkpoint_id, head_checkpoint_id,
            run_kind, status, created_at_ms, updated_at_ms
         ) VALUES ('run-active', ?, ?, ?, 'root', 'running', 1, 1)",
    )
    .bind(active_id.as_str())
    .bind(active_checkpoint.0)
    .bind(active_checkpoint.0)
    .execute(store.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE conversations SET active_run_id = 'run-active', updated_at_ms = 1 WHERE conversation_id = ?")
        .bind(active_id.as_str())
        .execute(store.pool())
        .await
        .unwrap();
    sqlx::query("UPDATE conversations SET updated_at_ms = 2 WHERE conversation_id = ?")
        .bind(idle_old_id.as_str())
        .execute(store.pool())
        .await
        .unwrap();
    sqlx::query("UPDATE conversations SET updated_at_ms = 3 WHERE conversation_id = ?")
        .bind(idle_new_id.as_str())
        .execute(store.pool())
        .await
        .unwrap();

    let skipped = store
        .evict_conversations_by_ids(&[active_id.as_str().to_string()])
        .await
        .unwrap();
    assert_eq!(skipped, 0);

    // A 1-byte limit forces eviction of all idle conversations while keeping the active one.
    let report = store.enforce_lite_memory_limit(1, 0, &[]).await.unwrap();
    assert_eq!(report.evicted_sessions, 2);
    assert!(report.over_limit_active_only);
    assert!(store.conversation(&active_id).await.unwrap().is_some());
    assert!(store.conversation(&idle_old_id).await.unwrap().is_none());
    assert!(store.conversation(&idle_new_id).await.unwrap().is_none());
}
