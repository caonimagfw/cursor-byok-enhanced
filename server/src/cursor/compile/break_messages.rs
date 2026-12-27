//! Compiles runtime information that interrupts the current cycle before appending.
use std::collections::BTreeMap;

use chrono::{Offset, Utc};
use chrono_tz::Tz;

use crate::{
    cursor::{
        prompting::{Mode, PromptCompiler},
        protocol::proto::agent::v1 as pb,
        services::blob_sync::BlobSynchronizer,
    },
    model::{CanonicalMessage, ContentPart, MessageContent, Origin, Role},
    store::BlobId,
    Error, Result,
};

use super::{context, images};

pub(crate) enum RuntimeAction {
    Inject(pb::InjectContextAction),
    UserMessage(pb::UserMessageAction),
    BackgroundCompletion(pb::BackgroundTaskCompletionAction),
}

pub(crate) async fn compile_user_message_action(
    action: &pb::UserMessageAction,
    current_mode: i32,
    compiler: &PromptCompiler,
    blobs: &BlobSynchronizer,
) -> Result<CanonicalMessage> {
    let mut user = action
        .user_message
        .as_ref()
        .ok_or_else(|| Error::Protocol("Cursor user message action has no UserMessage".into()))?
        .clone();
    if user.message_id.is_empty() {
        // Agent-host runs do not assign message ids; keep the event identity
        // stable across retries by deriving it from the text.
        user.message_id = format!("local:{}", BlobId::digest(user.text.as_bytes()).to_base64());
    }
    let mode = if user.mode == pb::AgentMode::Unspecified as i32 {
        current_mode
    } else {
        user.mode
    };
    let mut action_context = action
        .prepend_user_messages
        .iter()
        .map(|message| message.text.trim())
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .collect::<Vec<_>>();
    action_context.extend(
        user.subagent_system_reminder
            .iter()
            .filter(|text| !text.is_empty())
            .cloned(),
    );
    let empty_context = pb::RequestContext::default();
    compile(
        format!("user-message:{}", user.message_id),
        super::run::mode_from_proto(mode)?,
        &user,
        action.request_context.as_ref().unwrap_or(&empty_context),
        &action_context.join("\\n\\n"),
        compiler,
        blobs,
    )
    .await
}

pub(crate) async fn compile_injection(
    injection: &pb::InjectContextAction,
    mode: i32,
    compiler: &PromptCompiler,
    blobs: &BlobSynchronizer,
) -> Result<CanonicalMessage> {
    if injection.injection_id.is_empty() {
        return Err(Error::Protocol(
            "InjectContextAction has no injection_id".into(),
        ));
    }
    let event_id = format!("inject-context:{}", injection.injection_id);
    match injection.payload.as_ref() {
        Some(pb::inject_context_action::Payload::UserContext(context)) => {
            let user = context.user_message.as_ref().ok_or_else(|| {
                Error::Protocol("InjectContextAction UserContext has no UserMessage".into())
            })?;
            if user.message_id.is_empty() {
                return Err(Error::Protocol(
                    "InjectContextAction UserMessage has no message_id".into(),
                ));
            }
            let empty_context = pb::RequestContext::default();
            compile(
                event_id,
                super::run::mode_from_proto(mode)?,
                user,
                context.request_context.as_ref().unwrap_or(&empty_context),
                "",
                compiler,
                blobs,
            )
            .await
        }
        Some(pb::inject_context_action::Payload::SystemContext(context)) => {
            Ok(CanonicalMessage {
                message_id: format!("runtime:{event_id}"),
                role: Role::User,
                origin: Origin::Runtime,
                content: MessageContent::Parts {
                    parts: vec![crate::model::ContentPart::Text {
                        text: format!(
                            "<system_context_injection>\n<producer>{}</producer>\n{}\n</system_context_injection>",
                            context.producer, context.content
                        ),
                    }],
                },
                runtime_event_id: Some(event_id),
            })
        }
        None => Err(Error::Protocol(
            "InjectContextAction has no payload".into(),
        )),
    }
}

pub async fn compile(
    event_id: String,
    mode: Mode,
    user: &pb::UserMessage,
    request_context: &pb::RequestContext,
    action_context: &str,
    compiler: &PromptCompiler,
    blobs: &BlobSynchronizer,
) -> Result<CanonicalMessage> {
    let timestamp = Time::now(
        request_context
            .env
            .as_ref()
            .map(|env| env.time_zone.as_str()),
    )?
    .timestamp;
    compile_with_timestamp(
        event_id,
        mode,
        user,
        request_context,
        action_context,
        timestamp,
        compiler,
        blobs,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn user_event_id(
    input_id: &str,
    mode: Mode,
    user: &pb::UserMessage,
    request_context: &pb::RequestContext,
    action_context: &str,
    projected_request_context: Option<&MessageContent>,
    compiler: &PromptCompiler,
    blobs: &BlobSynchronizer,
) -> Result<String> {
    let runtime = compile_with_timestamp(
        "identity".into(),
        mode,
        user,
        request_context,
        action_context,
        String::new(),
        compiler,
        blobs,
    )
    .await?;
    let semantic = serde_json::to_vec(&(projected_request_context, runtime.content))?;
    Ok(format!(
        "{input_id}:{}",
        BlobId::digest(&semantic).to_base64()
    ))
}

#[allow(clippy::too_many_arguments)]
async fn compile_with_timestamp(
    event_id: String,
    mode: Mode,
    user: &pb::UserMessage,
    request_context: &pb::RequestContext,
    action_context: &str,
    timestamp: String,
    compiler: &PromptCompiler,
    blobs: &BlobSynchronizer,
) -> Result<CanonicalMessage> {
    let mut values = BTreeMap::from([
        ("OPEN_FILES", section(open_files(user))),
        (
            "SELECTED_CONTEXT",
            section(
                context::selected_context(user)
                    .filter(|value| !value.is_empty())
                    .map(|value| format!("<selected_context>\n{value}\n</selected_context>"))
                    .unwrap_or_default(),
            ),
        ),
        ("ACTION_CONTEXT", section(action_context.to_string())),
        ("TIMESTAMP", timestamp),
        ("USER_QUERY", user.text.clone()),
        ("DEBUG_SERVER_ENDPOINT", String::new()),
        ("DEBUG_LOG_PATH", String::new()),
        ("DEBUG_SESSION_ID", String::new()),
    ]);
    if let Some(debug) = &request_context.debug_mode_config {
        values.insert("DEBUG_SERVER_ENDPOINT", debug.server_endpoint.clone());
        values.insert("DEBUG_LOG_PATH", debug.log_path.clone());
        values.insert("DEBUG_SESSION_ID", debug.session_id.clone());
    }
    message(
        event_id,
        user,
        compiler.runtime_message(mode, &values)?,
        blobs,
    )
    .await
}

pub(super) fn compile_request_context_text(
    request_context: &pb::RequestContext,
    mcp_mode: context::McpCatalogMode,
) -> String {
    context::compile_context(request_context, mcp_mode)
}

pub(super) fn compile_request_context(
    event_id: &str,
    text: &str,
    history: &[CanonicalMessage],
) -> Option<CanonicalMessage> {
    if text.is_empty() {
        return None;
    }
    let text = context_update(history, text)?;
    Some(CanonicalMessage::text(
        format!("request-context:{event_id}"),
        Role::User,
        Origin::Prompt,
        text,
    ))
}

const UPDATE_OPEN: &str = "<context_update>";

/// Text to append for a new request context, or `None` when nothing changed.
///
/// The first context is sent whole. Later ones are compared section by
/// section against the state the model has already seen (the last full copy
/// plus any updates after it); only changed sections are appended. On Windows
/// the MCP catalogue flips between connected and disconnected, and a full
/// 35KB copy per flip filled the window. Comparison ignores CRLF and path
/// separators so cosmetic differences never append anything.
fn context_update(history: &[CanonicalMessage], text: &str) -> Option<String> {
    let current = context_sections(text);
    let Some(seen) = seen_context(history) else {
        return Some(text.to_string());
    };
    let mut changed = Vec::new();
    for (name, body) in &current {
        let same = seen.iter().any(|(seen_name, seen_body)| {
            seen_name == name && normalized(seen_body) == normalized(body)
        });
        if !same {
            changed.push(body.as_str());
        }
    }
    let removed = seen
        .iter()
        .filter(|(name, _)| !name.is_empty() && !current.iter().any(|(current, _)| current == name))
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    if changed.is_empty() && removed.is_empty() {
        return None;
    }
    // Unstructured text or a wholesale change: a fresh full copy is clearer.
    if current.iter().any(|(name, _)| name.is_empty()) || changed.len() == current.len() {
        return Some(text.to_string());
    }
    let mut update = format!(
        "{UPDATE_OPEN}\nThese sections replace their earlier versions; every other section is unchanged.\n"
    );
    for body in changed {
        update.push_str(body);
        update.push('\n');
    }
    if !removed.is_empty() {
        update.push_str(&format!(
            "<removed_sections>{}</removed_sections>\n",
            removed.join(", ")
        ));
    }
    update.push_str("</context_update>");
    Some(update)
}

/// Replays stored request contexts into the sections the model has seen.
fn seen_context(history: &[CanonicalMessage]) -> Option<Vec<(String, String)>> {
    let mut seen: Option<Vec<(String, String)>> = None;
    for message in history
        .iter()
        .filter(|message| message.message_id.starts_with("request-context:"))
    {
        let text = message_text(message);
        match text.strip_prefix(UPDATE_OPEN) {
            Some(update) => {
                let state = seen.get_or_insert_with(Vec::new);
                let update = update.strip_suffix("</context_update>").unwrap_or(update);
                // Skip the one-line explanation that precedes the sections.
                let update = update
                    .trim_start()
                    .split_once('\n')
                    .map_or("", |(_, sections)| sections);
                for (name, body) in context_sections(update) {
                    if name == "removed_sections" {
                        let inner = body
                            .trim_start_matches("<removed_sections>")
                            .trim_end_matches("</removed_sections>");
                        let gone = inner.split(", ").collect::<Vec<_>>();
                        state.retain(|(name, _)| !gone.contains(&name.as_str()));
                    } else if !name.is_empty() {
                        match state.iter_mut().find(|(seen, _)| *seen == name) {
                            Some(entry) => entry.1 = body,
                            None => state.push((name, body)),
                        }
                    }
                }
            }
            None => seen = Some(context_sections(&text)),
        }
    }
    seen
}

fn message_text(message: &CanonicalMessage) -> String {
    match &message.content {
        MessageContent::Parts { parts } => parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect(),
        _ => String::new(),
    }
}

/// Splits context text into top-level `<tag>...</tag>` blocks. Text outside
/// any block is kept under an empty name.
fn context_sections(text: &str) -> Vec<(String, String)> {
    let mut sections = Vec::new();
    let mut rest = text;
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            break;
        }
        let name = trimmed
            .strip_prefix('<')
            .and_then(|tail| tail.split(|c: char| c == '>' || c.is_whitespace()).next())
            .filter(|name| !name.is_empty() && !name.starts_with('/'));
        let closed = name.and_then(|name| {
            let close = format!("</{name}>");
            trimmed.find(&close).map(|end| (name, end + close.len()))
        });
        match closed {
            Some((name, end)) => {
                sections.push((name.to_string(), trimmed[..end].to_string()));
                rest = &trimmed[end..];
            }
            None => {
                sections.push((String::new(), trimmed.to_string()));
                break;
            }
        }
    }
    sections
}

/// Ignores CRLF, path separators and Windows drive-letter case (`C:/` vs `c:/`).
fn normalized(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\\', "/");
    let mut chars: Vec<char> = text.chars().collect();
    for index in 0..chars.len() {
        let drive = chars[index].is_ascii_alphabetic()
            && chars.get(index + 1) == Some(&':')
            && chars.get(index + 2) == Some(&'/')
            && (index == 0 || !chars[index - 1].is_ascii_alphanumeric());
        if drive {
            chars[index] = chars[index].to_ascii_lowercase();
        }
    }
    chars.into_iter().collect()
}

pub async fn compile_background(
    event_id: String,
    user: &pb::UserMessage,
    request_context: &pb::RequestContext,
    action_context: &str,
    blobs: &BlobSynchronizer,
) -> Result<(CanonicalMessage, String)> {
    let timestamp = Time::now(
        request_context
            .env
            .as_ref()
            .map(|env| env.time_zone.as_str()),
    )?
    .timestamp;
    let text = format!(
        "<timestamp>{timestamp}</timestamp>\n{}\n<user_query>{}</user_query>",
        action_context.trim(),
        user.text
    );
    let message = message(event_id, user, text.clone(), blobs).await?;
    Ok((message, text))
}

async fn message(
    event_id: String,
    user: &pb::UserMessage,
    text: String,
    blobs: &BlobSynchronizer,
) -> Result<CanonicalMessage> {
    Ok(CanonicalMessage {
        message_id: format!("runtime:{event_id}"),
        role: Role::User,
        origin: Origin::Runtime,
        content: MessageContent::Parts {
            parts: images::parts(user, text, blobs).await?,
        },
        runtime_event_id: Some(event_id),
    })
}

fn section(value: String) -> String {
    let value = value.trim();
    if value.is_empty() {
        String::new()
    } else {
        format!("{value}\n\n")
    }
}

fn open_files(user: &pb::UserMessage) -> String {
    let Some(ide) = user
        .selected_context
        .as_ref()
        .and_then(|selected| selected.invocation_context.as_ref())
        .and_then(|invocation| invocation.data.as_ref())
        .and_then(|data| match data {
            pb::invocation_context::Data::IdeState(ide) => Some(ide),
            _ => None,
        })
    else {
        return String::new();
    };
    if ide.visible_files.is_empty() && ide.recently_viewed_files.is_empty() {
        return String::new();
    }

    let mut output = String::from("<open_and_recently_viewed_files>\n");
    if !ide.recently_viewed_files.is_empty() {
        output.push_str("Recently viewed files (recent at the top, oldest at the bottom):\n");
        for file in &ide.recently_viewed_files {
            output.push_str(&format!(
                "- {} (total lines: {})\n",
                file.path, file.total_lines
            ));
        }
        output.push('\n');
    }
    if !ide.visible_files.is_empty() {
        output.push_str("Files that are currently open and visible in the user's IDE:\n");
        for (index, file) in ide.visible_files.iter().enumerate() {
            output.push_str(&format!("- {} (", file.path));
            if index == 0 {
                output.push_str("currently focused file");
                if let Some(cursor) = &file.cursor_position {
                    output.push_str(&format!(", cursor is on line {}", cursor.line));
                }
                output.push_str(&format!(", total lines: {}", file.total_lines));
            } else {
                output.push_str(&format!("total lines: {}", file.total_lines));
            }
            output.push_str(")\n");
        }
        output.push('\n');
    }
    output.push_str(
        "Note: these files may or may not be relevant to the current conversation. Use the read file tool if you need to get the contents of some of them.\n</open_and_recently_viewed_files>",
    );
    output
}

struct Time {
    timestamp: String,
}

impl Time {
    fn now(time_zone: Option<&str>) -> Result<Self> {
        let zone = match time_zone.filter(|value| !value.is_empty()) {
            Some(value) => value
                .parse::<Tz>()
                .map_err(|_| Error::Protocol(format!("invalid Cursor time zone: {value}")))?,
            None => chrono_tz::UTC,
        };
        let now = Utc::now().with_timezone(&zone);
        let offset = now.offset().fix().local_minus_utc();
        let sign = if offset < 0 { '-' } else { '+' };
        let offset = offset.unsigned_abs();
        let hours = offset / 3600;
        let minutes = (offset % 3600) / 60;
        let utc = if minutes == 0 {
            format!("UTC{sign}{hours}")
        } else {
            format!("UTC{sign}{hours}:{minutes:02}")
        };
        Ok(Self {
            timestamp: format!("{} ({utc})", now.format("%A, %b %-d, %Y, %-I:%M %p")),
        })
    }
}

#[cfg(test)]
mod context_update_tests {
    use super::*;

    const FULL: &str = "<user_info>\nPath: C:\\repo\n</user_info>\n<mcp_meta_tools>\nserver a\n</mcp_meta_tools>\n<git_status>\nclean\n</git_status>";

    fn stored(id: &str, text: &str) -> CanonicalMessage {
        CanonicalMessage::text(
            format!("request-context:{id}"),
            Role::User,
            Origin::Prompt,
            text,
        )
    }

    #[test]
    fn first_context_is_sent_whole() {
        assert_eq!(context_update(&[], FULL).as_deref(), Some(FULL));
    }

    #[test]
    fn cosmetic_differences_append_nothing() {
        let history = [stored("a", FULL)];
        let windows = FULL.replace('\n', "\r\n").replace("C:\\repo", "C:/repo");
        assert_eq!(context_update(&history, &windows), None);
        let lower_drive = FULL.replace("C:\\repo", "c:\\repo");
        assert_eq!(context_update(&history, &lower_drive), None);
    }

    #[test]
    fn drive_letter_normalization_keeps_urls_and_words() {
        assert_eq!(normalized("C:\\a D:/b"), "c:/a d:/b");
        assert_eq!(normalized("https://X"), "https://X");
    }

    #[test]
    fn a_changed_section_appends_only_that_section() {
        let mut history = vec![stored("a", FULL)];
        let flipped = FULL.replace("server a", "server a\nserver b");
        let update = context_update(&history, &flipped).unwrap();
        assert!(update.starts_with(UPDATE_OPEN));
        assert!(update.contains("server b"));
        assert!(!update.contains("<user_info>"));
        assert!(!update.contains("<git_status>"));
        history.push(stored("b", &update));
        assert_eq!(context_update(&history, &flipped), None);
        let back = context_update(&history, FULL).unwrap();
        assert!(back.starts_with(UPDATE_OPEN) && !back.contains("server b"));
    }

    #[test]
    fn removed_sections_are_listed() {
        let history = [stored("a", FULL)];
        let without = FULL.replace("<git_status>\nclean\n</git_status>", "");
        let update = context_update(&history, &without).unwrap();
        assert!(update.contains("<removed_sections>git_status</removed_sections>"));
        let history = [stored("a", FULL), stored("b", &update)];
        assert_eq!(context_update(&history, &without), None);
    }
}
