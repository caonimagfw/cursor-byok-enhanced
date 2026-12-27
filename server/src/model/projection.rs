//! Projects canonical Messages into provider-visible model input.
use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

use super::{
    normalize_tool_name, CanonicalMessage, ContentPart, MessageContent, ProviderReplayState, Role,
    ToolCallContent, ToolResultContent,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub enum ProjectedContent {
    Parts(Vec<ContentPart>),
    Assistant {
        text: String,
        thinking: String,
        replay_state: Option<ProviderReplayState>,
        calls: Vec<ToolCallContent>,
    },
    ToolResult(ToolResultContent),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProjectedMessage {
    pub message_id: String,
    pub role: Role,
    pub content: ProjectedContent,
}

/// How provider-visible history treats generated `request-context:*` messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestContextProjection {
    /// Keep stored context messages untouched so earlier turns remain an exact
    /// prefix; a changed context is only ever appended as a new message.
    Keep,
    /// Drop every generated context message for an explicit compaction reset.
    Clear,
}

/// Projects generated request context for one provider call without changing
/// stored messages.
pub fn project_request_context(
    messages: &[CanonicalMessage],
    projection: RequestContextProjection,
) -> Vec<CanonicalMessage> {
    match projection {
        RequestContextProjection::Keep => messages.to_vec(),
        RequestContextProjection::Clear => messages
            .iter()
            .filter(|message| !is_request_context(message))
            .cloned()
            .collect(),
    }
}

pub(crate) fn is_request_context(message: &CanonicalMessage) -> bool {
    message.message_id.starts_with("request-context:")
        && message.origin == super::Origin::Prompt
        && message.role == Role::User
        && matches!(
            &message.content,
            MessageContent::Parts { parts }
                if matches!(parts.as_slice(), [ContentPart::Text { .. }])
        )
}

/// The projected-history half of [`is_request_context`].
///
/// `ProjectedMessage` drops the origin, so a user-authored message cannot be
/// told apart here; the role and single-text-part shape still exclude tool
/// results and assistant turns that happen to reuse the prefix.
pub(crate) fn is_projected_request_context(message: &ProjectedMessage) -> bool {
    message.message_id.starts_with("request-context:")
        && message.role == Role::User
        && matches!(
            &message.content,
            ProjectedContent::Parts(parts)
                if matches!(parts.as_slice(), [ContentPart::Text { .. }])
        )
}

pub fn project_messages(messages: &[CanonicalMessage]) -> Result<Vec<ProjectedMessage>> {
    let mut projected = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        if let Some((group, next)) = project_tool_round(messages, index)? {
            projected.extend(group);
            index = next;
        } else {
            projected.push(project_message(&messages[index]));
            index += 1;
        }
    }
    Ok(projected)
}

fn project_tool_round(
    messages: &[CanonicalMessage],
    start: usize,
) -> Result<Option<(Vec<ProjectedMessage>, usize)>> {
    let MessageContent::Assistant {
        tool_round_id: Some(group_id),
        tool_calls,
        ..
    } = &messages[start].content
    else {
        return Ok(None);
    };
    if tool_calls.is_empty() {
        return Ok(None);
    }

    let mut cursor = start;
    let mut text = String::new();
    let mut thinking = String::new();
    let mut replay_state = None;
    let mut calls = Vec::new();
    let mut results = Vec::new();
    let mut result_ids = HashSet::new();

    while cursor < messages.len() {
        let MessageContent::Assistant {
            text: part_text,
            thinking: part_thinking,
            tool_round_id: Some(candidate_group),
            replay_state: part_replay,
            tool_calls: part_calls,
        } = &messages[cursor].content
        else {
            break;
        };
        if candidate_group != group_id || part_calls.is_empty() {
            break;
        }
        text.push_str(part_text);
        thinking.push_str(part_thinking);
        if replay_state.is_none() {
            replay_state = part_replay.clone();
        } else if part_replay.is_some() {
            return Err(Error::Protocol(
                "tool round repeats provider replay state".into(),
            ));
        }
        calls.extend(part_calls.iter().map(normalized_tool_call));
        cursor += 1;

        while cursor < messages.len() {
            let MessageContent::ToolResult(result) = &messages[cursor].content else {
                break;
            };
            if !calls.iter().any(|call| call.call_id == result.call_id) {
                break;
            }
            if !result_ids.insert(result.call_id.clone()) {
                return Err(Error::Protocol(format!(
                    "duplicate tool result call_id: {}",
                    result.call_id
                )));
            }
            results.push((messages[cursor].message_id.clone(), result.clone()));
            cursor += 1;
        }
    }

    calls.sort_by_key(|call| call.index);
    for call in &calls {
        if !result_ids.contains(&call.call_id) {
            return Err(Error::Protocol(format!(
                "assistant tool call has no result call_id: {}",
                call.call_id
            )));
        }
    }

    let mut output = Vec::with_capacity(results.len() + 1);
    output.push(ProjectedMessage {
        message_id: messages[start].message_id.clone(),
        role: Role::Assistant,
        content: ProjectedContent::Assistant {
            text,
            thinking,
            replay_state,
            calls,
        },
    });
    output.extend(
        results
            .into_iter()
            .map(|(message_id, result)| ProjectedMessage {
                message_id,
                role: Role::Tool,
                content: ProjectedContent::ToolResult(normalized_tool_result(&result)),
            }),
    );
    Ok(Some((output, cursor)))
}

fn project_message(message: &CanonicalMessage) -> ProjectedMessage {
    let content = match &message.content {
        MessageContent::Parts { parts } => ProjectedContent::Parts(parts.clone()),
        MessageContent::Assistant {
            text,
            thinking,
            replay_state,
            tool_calls,
            ..
        } => ProjectedContent::Assistant {
            text: text.clone(),
            thinking: thinking.clone(),
            replay_state: replay_state.clone(),
            calls: tool_calls.iter().map(normalized_tool_call).collect(),
        },
        MessageContent::ToolResult(result) => {
            ProjectedContent::ToolResult(normalized_tool_result(result))
        }
    };
    ProjectedMessage {
        message_id: message.message_id.clone(),
        role: message.role.clone(),
        content,
    }
}

fn normalized_tool_call(call: &ToolCallContent) -> ToolCallContent {
    let mut call = call.clone();
    call.name = normalize_tool_name(&call.name);
    call
}

fn normalized_tool_result(result: &ToolResultContent) -> ToolResultContent {
    let mut result = result.clone();
    result.name = normalize_tool_name(&result.name);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Origin;
    use serde_json::json;

    #[test]
    fn tool_names_are_normalized_before_provider_dispatch() {
        let messages = [CanonicalMessage {
            message_id: "assistant-1".into(),
            role: Role::Assistant,
            origin: Origin::Assistant,
            content: MessageContent::Assistant {
                text: String::new(),
                thinking: String::new(),
                tool_round_id: None,
                replay_state: None,
                tool_calls: vec![ToolCallContent {
                    index: 0,
                    call_id: "call-1".into(),
                    name: "multi_tool_use.parallel".into(),
                    arguments: json!({}),
                }],
            },
            runtime_event_id: None,
        }];

        let projected = project_messages(&messages).unwrap();
        let ProjectedContent::Assistant { calls, .. } = &projected[0].content else {
            panic!("expected assistant projection");
        };
        assert_eq!(calls[0].name, "multi_tool_use_parallel");
    }

    fn request_context(id: &str, text: &str) -> CanonicalMessage {
        CanonicalMessage::text(id, Role::User, Origin::Prompt, text)
    }

    #[test]
    fn keep_projection_preserves_every_stored_context_message() {
        let messages = [
            request_context("request-context:a", "first catalogue"),
            CanonicalMessage::text("user-1", Role::User, Origin::Prompt, "hello"),
            request_context("request-context:b", "second catalogue"),
            CanonicalMessage::text("user-2", Role::User, Origin::Prompt, "next"),
        ];

        let projected = project_request_context(&messages, RequestContextProjection::Keep);
        assert_eq!(projected, messages);
    }

    #[test]
    fn projection_without_context_is_a_copy() {
        let messages = [CanonicalMessage::text(
            "user-1",
            Role::User,
            Origin::Prompt,
            "hello",
        )];
        for projection in [
            RequestContextProjection::Keep,
            RequestContextProjection::Clear,
        ] {
            assert_eq!(project_request_context(&messages, projection), messages);
        }
    }

    #[test]
    fn clear_projection_drops_all_generated_context_messages() {
        let messages = [
            request_context("request-context:a", "old full catalogue"),
            CanonicalMessage::text("user", Role::User, Origin::User, "keep my input"),
            request_context("request-context:b", "latest catalogue"),
        ];
        assert_eq!(
            project_request_context(&messages, RequestContextProjection::Clear),
            vec![messages[1].clone()]
        );
        assert_eq!(messages.len(), 3);
    }

    #[test]
    fn clear_projection_preserves_user_messages_and_attachments() {
        let messages = [
            CanonicalMessage::text(
                "request-context:user",
                Role::User,
                Origin::User,
                "user-authored content",
            ),
            CanonicalMessage::parts(
                "request-context:attachment",
                Role::User,
                Origin::Prompt,
                vec![
                    ContentPart::Text {
                        text: "rules".into(),
                    },
                    ContentPart::Image {
                        mime_type: "image/png".into(),
                        data: vec![1],
                    },
                ],
            ),
            request_context("request-context:generated", "catalogue"),
        ];
        assert_eq!(
            project_request_context(&messages, RequestContextProjection::Clear),
            messages[..2]
        );
    }
}
