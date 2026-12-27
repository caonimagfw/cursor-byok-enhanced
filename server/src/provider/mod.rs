//! Defines the provider interface and exports provider implementations.
mod anthropic;
mod attempt;
mod event;
mod normalize;
mod openai_chat;
mod openai_responses;
mod recorder;
mod request_template;
mod router;

use std::pin::Pin;

use futures_util::Stream;
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::{
    model::{
        estimate_context_tokens, ContentPart, ModelInvocation, ModelRequest, ProjectedContent,
        ProjectedMessage, Usage,
    },
    Result,
};

/// Reads a cache count relayed either in the OpenAI details object or as a
/// top-level Anthropic-style field some gateways forward verbatim.
pub(crate) fn relayed_cache_tokens(
    value: &serde_json::Value,
    pointer: &str,
    field: &str,
) -> Option<u64> {
    value
        .pointer(pointer)
        .and_then(serde_json::Value::as_u64)
        .or_else(|| value.get(field).and_then(serde_json::Value::as_u64))
}

pub use anthropic::AnthropicProvider;
pub use event::*;
pub use openai_chat::OpenAiChatProvider;
pub use openai_responses::OpenAiResponsesProvider;
pub use recorder::CallRecorder;
pub(crate) use router::custom_headers;

pub(crate) fn native_usage(
    kind: crate::model::ProviderType,
    value: &serde_json::Value,
) -> crate::model::Usage {
    match kind {
        crate::model::ProviderType::OpenAiChat => openai_chat::openai_usage(value),
        crate::model::ProviderType::OpenAiResponses => openai_responses::responses_usage(value),
        crate::model::ProviderType::Anthropic => anthropic::anthropic_usage(value),
        crate::model::ProviderType::Plugin => {
            unreachable!("plugin calls have no native HTTP protocol")
        }
    }
}
pub use router::{build as build_provider, ProviderRouter};

pub type ProviderStream = Pin<Box<dyn Stream<Item = Result<ModelEvent>> + Send>>;

pub trait Provider: Send + Sync {
    fn stream(
        &self,
        invocation: ModelInvocation,
        cancellation: CancellationToken,
    ) -> ProviderStream;
}

fn map_sse_error(
    label: &str,
    error: eventsource_stream::EventStreamError<crate::Error>,
) -> crate::Error {
    match error {
        eventsource_stream::EventStreamError::Transport(error) => error,
        eventsource_stream::EventStreamError::Utf8(error) => {
            crate::Error::Provider(format!("{label} SSE UTF-8 error: {error}"))
        }
        eventsource_stream::EventStreamError::Parser(error) => {
            crate::Error::Provider(format!("{label} SSE parse error: {error}"))
        }
    }
}

fn provider_event_error(label: &str, value: &serde_json::Value) -> Option<crate::Error> {
    let kind = value.get("type").and_then(serde_json::Value::as_str);
    let direct_error = value.get("error").filter(|error| !error.is_null());
    if !matches!(kind, Some("error" | "response.failed")) && direct_error.is_none() {
        return None;
    }

    let message = value
        .get("message")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            value
                .pointer("/error/message")
                .and_then(serde_json::Value::as_str)
        })
        .or_else(|| {
            value
                .pointer("/response/error/message")
                .and_then(serde_json::Value::as_str)
        })
        .or_else(|| direct_error.and_then(serde_json::Value::as_str))
        .or_else(|| {
            value
                .pointer("/response/error")
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or("provider returned an error event without a message");

    Some(crate::Error::Provider(format!("{label} error: {message}")))
}

fn merge_extra_params(body: &mut serde_json::Value, extra: &serde_json::Value) -> Result<()> {
    let extra = extra
        .as_object()
        .ok_or_else(|| crate::Error::Config("model extra params must be an object".into()))?;
    let body = body
        .as_object_mut()
        .ok_or_else(|| crate::Error::Provider("provider request body must be an object".into()))?;
    for (name, value) in extra {
        if matches!(
            name.as_str(),
            "model"
                | "stream"
                | "messages"
                | "input"
                | "tools"
                | "system"
                | "instructions"
                | "prompt_cache_key"
        ) {
            return Err(crate::Error::Config(format!(
                "model extra params cannot replace {name}"
            )));
        }
        body.insert(name.clone(), value.clone());
    }
    Ok(())
}

fn apply_body_allowlist(
    body: &mut serde_json::Value,
    allowed: Option<&std::collections::HashSet<String>>,
) -> Result<()> {
    let Some(allowed) = allowed else {
        return Ok(());
    };
    body.as_object_mut()
        .ok_or_else(|| crate::Error::Provider("provider request body must be an object".into()))?
        .retain(|name, _| allowed.contains(name));
    Ok(())
}

/// Tags OpenAI-style requests so gateways can route them to one prompt cache.
///
/// The key is accepted by any model on OpenAI-compatible gateways; limiting it
/// to `gpt*` left Claude and other models without a stable cache routing hint.
fn apply_openai_prompt_cache_key(body: &mut serde_json::Value) -> Result<()> {
    body.as_object_mut()
        .ok_or_else(|| crate::Error::Provider("provider request body must be an object".into()))?
        .insert(
            "prompt_cache_key".into(),
            serde_json::Value::String("cursor-byok".into()),
        );
    Ok(())
}

/// Replaces provider usage that exceeds the request's own byte length.
///
/// A token encodes at least one byte, so a token count above the serialized
/// request size is physically impossible. Upstream gateways have reported
/// cache-read counts far beyond the prompt; relaying them inflates the context
/// gauge and triggers false automatic compaction, so fall back to a local
/// estimate while keeping the reported numbers in the warning log.
pub(crate) fn sanitize_usage(request: &ModelRequest, usage: Usage) -> Usage {
    let Some(reported_context) = usage.context_input_tokens else {
        return usage;
    };
    let Ok(serialized) = serde_json::to_vec(request) else {
        return usage;
    };
    let request_bytes = serialized.len() as u64;
    if reported_context <= request_bytes {
        return sanitize_cache_fields(usage, reported_context);
    }
    let estimate = estimate_context_tokens(&request.prompt, &request.history);
    tracing::warn!(
        reported_input_tokens = ?usage.input_tokens,
        reported_context_tokens = reported_context,
        reported_cache_read_tokens = ?usage.cache_read_tokens,
        reported_cache_write_tokens = ?usage.cache_write_tokens,
        request_bytes,
        estimated_tokens = estimate,
        "ignoring implausible provider usage"
    );
    let output_tokens = usage.output_tokens;
    Usage {
        input_tokens: Some(estimate),
        context_input_tokens: Some(estimate),
        output_tokens,
        total_tokens: Some(estimate.saturating_add(output_tokens.unwrap_or_default())),
        cache_read_tokens: None,
        cache_write_tokens: None,
        reasoning_tokens: usage.reasoning_tokens,
        sanitized: true,
    }
}

/// Clears a cache count that exceeds the prompt total it is part of.
///
/// Every reporting convention (OpenAI `prompt_tokens` with `cached_tokens`,
/// Anthropic `context_input_tokens = input + cache read + cache write`) reports
/// a cache count inside the prompt total, so a larger one is impossible. Clear
/// only the offending field: the prompt total itself stays trustworthy.
fn sanitize_cache_fields(mut usage: Usage, reported_context: u64) -> Usage {
    let exceeds = |value: Option<u64>| value.is_some_and(|tokens| tokens > reported_context);
    if exceeds(usage.cache_read_tokens) {
        tracing::warn!(
            reported_cache_read_tokens = ?usage.cache_read_tokens,
            reported_context_tokens = reported_context,
            "ignoring cache read count above the prompt total"
        );
        usage.cache_read_tokens = None;
        usage.sanitized = true;
    }
    if exceeds(usage.cache_write_tokens) {
        tracing::warn!(
            reported_cache_write_tokens = ?usage.cache_write_tokens,
            reported_context_tokens = reported_context,
            "ignoring cache write count above the prompt total"
        );
        usage.cache_write_tokens = None;
        usage.sanitized = true;
    }
    usage
}

/// Digests of the parts a provider prompt cache keys on. Comparing them across
/// consecutive calls shows which part moved when a cache hit is lost.
pub(crate) struct PrefixFingerprint {
    pub(crate) instructions: String,
    pub(crate) tools: String,
    pub(crate) request_context: String,
}

pub(crate) fn prefix_fingerprint(request: &ModelRequest) -> Result<PrefixFingerprint> {
    let tools = serde_json::to_vec(&request.prompt.tools)?;
    let request_context = request
        .history
        .iter()
        .rev()
        .find(|message| message.message_id.starts_with("request-context:"))
        .map(latest_request_context_text)
        .unwrap_or_default();
    Ok(PrefixFingerprint {
        instructions: digest_hex(request.prompt.instructions.as_bytes()),
        tools: digest_hex(&tools),
        request_context: digest_hex(request_context.as_bytes()),
    })
}

fn latest_request_context_text(message: &ProjectedMessage) -> String {
    match &message.content {
        ProjectedContent::Parts(parts) => parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect(),
        _ => String::new(),
    }
}

fn digest_hex(bytes: &[u8]) -> String {
    hex::encode(&Sha256::digest(bytes)[..8])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_transport_errors_are_not_relabelled_as_parse_errors() {
        let error = map_sse_error(
            "test provider",
            eventsource_stream::EventStreamError::Transport(crate::Error::Provider(
                "connection closed".into(),
            )),
        );

        let crate::Error::Provider(message) = error else {
            panic!("transport error category must be preserved");
        };
        assert_eq!(message, "connection closed");
    }

    #[test]
    fn provider_error_events_extract_flat_and_nested_messages() {
        assert_provider_error(
            "OpenAI Responses",
            serde_json::json!({
                "type": "error",
                "message": "Internal error during token generation"
            }),
            "OpenAI Responses error: Internal error during token generation",
        );
        assert_provider_error(
            "OpenAI Chat",
            serde_json::json!({
                "error": {"message": "quota exceeded", "type": "server_error"}
            }),
            "OpenAI Chat error: quota exceeded",
        );
        assert_provider_error(
            "Anthropic",
            serde_json::json!({
                "type": "error",
                "error": {"type": "overloaded_error", "message": "Overloaded"}
            }),
            "Anthropic error: Overloaded",
        );
        assert_provider_error(
            "OpenAI Responses",
            serde_json::json!({
                "type": "response.failed",
                "response": {"error": {"message": "generation failed"}}
            }),
            "OpenAI Responses error: generation failed",
        );
    }

    #[test]
    fn successful_provider_events_are_not_errors() {
        assert!(provider_event_error(
            "OpenAI Responses",
            &serde_json::json!({"type": "response.completed", "error": null})
        )
        .is_none());
    }

    fn assert_provider_error(label: &str, value: serde_json::Value, expected: &str) {
        let Some(crate::Error::Provider(message)) = provider_event_error(label, &value) else {
            panic!("expected provider error");
        };
        assert_eq!(message, expected);
    }

    fn fingerprint_request(context_text: &str) -> ModelRequest {
        let context = ProjectedMessage {
            message_id: "request-context:a".into(),
            role: crate::model::Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text {
                text: context_text.into(),
            }]),
        };
        let runtime = ProjectedMessage {
            message_id: "runtime:user".into(),
            role: crate::model::Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text {
                text: "hello".into(),
            }]),
        };
        ModelRequest {
            prompt: crate::model::PromptSpec {
                instructions: "instructions".into(),
                tools: vec![crate::model::ToolDefinition {
                    name: "Read".into(),
                    description: "Read a file".into(),
                    parameters: serde_json::json!({"type": "object"}),
                }],
            },
            model: crate::model::ModelSpec::new("model"),
            history: vec![context, runtime],
        }
    }

    #[test]
    fn prefix_fingerprint_is_stable_until_a_prefixed_part_changes() {
        let first = prefix_fingerprint(&fingerprint_request("catalogue")).unwrap();
        let same = prefix_fingerprint(&fingerprint_request("catalogue")).unwrap();
        assert_eq!(first.instructions, same.instructions);
        assert_eq!(first.tools, same.tools);
        assert_eq!(first.request_context, same.request_context);

        let moved_context = prefix_fingerprint(&fingerprint_request("catalogue v2")).unwrap();
        assert_eq!(moved_context.instructions, first.instructions);
        assert_eq!(moved_context.tools, first.tools);
        assert_ne!(moved_context.request_context, first.request_context);

        let mut moved_tools = fingerprint_request("catalogue");
        moved_tools.prompt.tools[0].description = "Read a file v2".into();
        let moved_tools = prefix_fingerprint(&moved_tools).unwrap();
        assert_eq!(moved_tools.instructions, first.instructions);
        assert_ne!(moved_tools.tools, first.tools);
        assert_eq!(moved_tools.request_context, first.request_context);
    }

    #[test]
    fn plausible_provider_usage_is_kept_unchanged() {
        let request = fingerprint_request("catalogue");
        let usage = Usage {
            input_tokens: Some(10),
            context_input_tokens: Some(20),
            output_tokens: Some(5),
            total_tokens: Some(25),
            cache_read_tokens: Some(6),
            cache_write_tokens: Some(4),
            reasoning_tokens: None,
            sanitized: false,
        };
        assert_eq!(sanitize_usage(&request, usage), usage);
    }

    #[test]
    fn implausible_fable_usage_is_replaced_with_local_estimate() {
        let request = fingerprint_request(&"x".repeat(70_000));
        let serialized_bytes = serde_json::to_vec(&request).unwrap().len() as u64;
        let estimated = estimate_context_tokens(&request.prompt, &request.history);
        let reported = Usage {
            input_tokens: Some(164_349),
            context_input_tokens: Some(164_349),
            output_tokens: Some(97),
            total_tokens: Some(164_446),
            cache_read_tokens: Some(131_182),
            cache_write_tokens: Some(21_307),
            reasoning_tokens: None,
            sanitized: false,
        };
        assert!(
            164_349 > serialized_bytes,
            "request must fit below the reported count"
        );

        let sanitized = sanitize_usage(&request, reported);

        assert_eq!(sanitized.input_tokens, Some(estimated));
        assert_eq!(sanitized.context_input_tokens, Some(estimated));
        assert!(estimated < 164_349);
        assert_eq!(sanitized.cache_read_tokens, None);
        assert_eq!(sanitized.cache_write_tokens, None);
        assert_eq!(sanitized.output_tokens, Some(97));
        assert_eq!(sanitized.total_tokens, Some(estimated + 97));
        assert!(sanitized.sanitized);
    }

    #[test]
    fn cache_counts_above_the_prompt_total_are_cleared_individually() {
        let request = fingerprint_request("catalogue");
        let usage = Usage {
            input_tokens: Some(100),
            context_input_tokens: Some(100),
            output_tokens: Some(5),
            total_tokens: Some(105),
            cache_read_tokens: Some(20),
            cache_write_tokens: Some(40),
            reasoning_tokens: None,
            sanitized: false,
        };

        let read_over = sanitize_usage(
            &request,
            Usage {
                cache_read_tokens: Some(101),
                ..usage
            },
        );
        assert_eq!(read_over.cache_read_tokens, None);
        assert_eq!(read_over.cache_write_tokens, Some(40));
        assert_eq!(read_over.context_input_tokens, Some(100));
        assert!(read_over.sanitized);

        let write_over = sanitize_usage(
            &request,
            Usage {
                cache_write_tokens: Some(101),
                ..usage
            },
        );
        assert_eq!(write_over.cache_read_tokens, Some(20));
        assert_eq!(write_over.cache_write_tokens, None);
        assert_eq!(write_over.input_tokens, Some(100));
        assert!(write_over.sanitized);
    }

    #[test]
    fn openai_cache_key_is_applied_to_non_gpt_models() {
        let mut body = serde_json::json!({"model": "claude-fable-5-1"});
        apply_openai_prompt_cache_key(&mut body).unwrap();
        assert_eq!(body["prompt_cache_key"], "cursor-byok");
    }
}
