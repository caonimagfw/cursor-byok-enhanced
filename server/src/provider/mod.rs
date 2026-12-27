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
        ProjectedMessage, Usage, UsageTrust,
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
/// Sets a per-conversation `prompt_cache_key` unless extra params already set one.
///
/// One shared key for every conversation routes all traffic to the same cache
/// shard; past the per-key rate the provider spills requests to other shards
/// and long sessions lose their prefix hits.
fn apply_openai_prompt_cache_key(
    body: &mut serde_json::Value,
    conversation_id: &str,
) -> Result<()> {
    let key = if conversation_id.is_empty() {
        "cursor-byok".to_string()
    } else {
        format!("cursor-byok-{}", digest_hex(conversation_id.as_bytes()))
    };
    body.as_object_mut()
        .ok_or_else(|| crate::Error::Provider("provider request body must be an object".into()))?
        .entry("prompt_cache_key")
        .or_insert(serde_json::Value::String(key));
    Ok(())
}

/// Lowest and highest plausible ratio of a reported prompt total to the local
/// estimate. The estimate leaves out replayed reasoning, so the band is wide;
/// it only catches gateways that multiply or truncate the count.
const MIN_REPORTED_TO_ESTIMATE: f64 = 0.4;
const MAX_REPORTED_TO_ESTIMATE: f64 = 2.5;
/// Below this the estimate is too coarse for a ratio check.
const RATIO_CHECK_MIN_ESTIMATE: u64 = 2_000;

/// Classifies provider usage without rewriting it.
///
/// The reported numbers are always kept so the record matches what the
/// provider billed. Untrusted reports are flagged (`sanitized`, `trust`) and
/// the gauge, compaction and hit-rate statistics skip them:
/// - `implausible`: the prompt total exceeds the request byte length, which no
///   tokenizer can produce;
/// - `inconsistent`: a cache count above the prompt total, or a total far
///   outside the local estimate;
/// - `missing`: no prompt total reported.
pub(crate) fn sanitize_usage(request: &ModelRequest, usage: Usage) -> Usage {
    let trust = classify_usage(request, &usage);
    Usage {
        sanitized: !matches!(trust, UsageTrust::Trusted | UsageTrust::Missing),
        trust,
        ..usage
    }
}

fn classify_usage(request: &ModelRequest, usage: &Usage) -> UsageTrust {
    let Some(reported) = usage.context_input_tokens else {
        return UsageTrust::Missing;
    };
    let request_bytes = serde_json::to_vec(request)
        .map(|bytes| bytes.len() as u64)
        .unwrap_or(u64::MAX);
    let estimate = estimate_context_tokens(&request.prompt, &request.history);
    let warn = |reason: &str| {
        tracing::warn!(
            reason,
            reported_input_tokens = ?usage.input_tokens,
            reported_context_tokens = reported,
            reported_cache_read_tokens = ?usage.cache_read_tokens,
            reported_cache_write_tokens = ?usage.cache_write_tokens,
            request_bytes,
            estimated_tokens = estimate,
            "provider usage marked untrusted"
        );
    };
    if reported > request_bytes {
        warn("prompt total above request bytes");
        return UsageTrust::Implausible;
    }
    let exceeds = |value: Option<u64>| value.is_some_and(|tokens| tokens > reported);
    if exceeds(usage.cache_read_tokens) || exceeds(usage.cache_write_tokens) {
        warn("cache count above prompt total");
        return UsageTrust::Inconsistent;
    }
    if estimate >= RATIO_CHECK_MIN_ESTIMATE {
        let ratio = reported as f64 / estimate as f64;
        if !(MIN_REPORTED_TO_ESTIMATE..=MAX_REPORTED_TO_ESTIMATE).contains(&ratio) {
            warn("prompt total far from local estimate");
            return UsageTrust::Inconsistent;
        }
    }
    UsageTrust::Trusted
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
            trust: Default::default(),
        };
        let classified = sanitize_usage(&request, usage);
        assert_eq!(classified.trust, UsageTrust::Trusted);
        assert!(!classified.sanitized);
        assert_eq!(
            Usage {
                trust: UsageTrust::Unclassified,
                ..classified
            },
            usage
        );
    }

    #[test]
    fn implausible_fable_usage_is_kept_and_marked_untrusted() {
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
            trust: Default::default(),
        };
        assert!(
            164_349 > serialized_bytes,
            "request must fit below the reported count"
        );

        let sanitized = sanitize_usage(&request, reported);

        assert!(estimated < 164_349);
        assert_eq!(sanitized.input_tokens, Some(164_349));
        assert_eq!(sanitized.context_input_tokens, Some(164_349));
        assert_eq!(sanitized.cache_read_tokens, Some(131_182));
        assert_eq!(sanitized.cache_write_tokens, Some(21_307));
        assert_eq!(sanitized.output_tokens, Some(97));
        assert_eq!(sanitized.total_tokens, Some(164_446));
        assert!(sanitized.sanitized);
        assert_eq!(sanitized.trust, UsageTrust::Implausible);
    }

    #[test]
    fn cache_counts_above_the_prompt_total_are_kept_and_marked_inconsistent() {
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
            trust: Default::default(),
        };

        let read_over = sanitize_usage(
            &request,
            Usage {
                cache_read_tokens: Some(101),
                ..usage
            },
        );
        assert_eq!(read_over.cache_read_tokens, Some(101));
        assert_eq!(read_over.context_input_tokens, Some(100));
        assert!(read_over.sanitized);
        assert_eq!(read_over.trust, UsageTrust::Inconsistent);

        let write_over = sanitize_usage(
            &request,
            Usage {
                cache_write_tokens: Some(101),
                ..usage
            },
        );
        assert_eq!(write_over.cache_write_tokens, Some(101));
        assert!(write_over.sanitized);
        assert_eq!(write_over.trust, UsageTrust::Inconsistent);
    }

    #[test]
    fn a_total_far_above_the_local_estimate_is_inconsistent() {
        let request = fingerprint_request(&"word ".repeat(4_000));
        let estimate = estimate_context_tokens(&request.prompt, &request.history);
        assert!(estimate >= RATIO_CHECK_MIN_ESTIMATE);
        let bytes = serde_json::to_vec(&request).unwrap().len() as u64;
        let inflated = (estimate * 3).min(bytes);
        assert!(inflated as f64 > estimate as f64 * MAX_REPORTED_TO_ESTIMATE);
        let usage = Usage {
            context_input_tokens: Some(inflated),
            ..Default::default()
        };
        assert_eq!(
            sanitize_usage(&request, usage).trust,
            UsageTrust::Inconsistent
        );
        let close = Usage {
            context_input_tokens: Some(estimate),
            ..Default::default()
        };
        assert_eq!(sanitize_usage(&request, close).trust, UsageTrust::Trusted);
    }

    #[test]
    fn missing_usage_is_not_flagged_as_sanitized() {
        let request = fingerprint_request("catalogue");
        let usage = sanitize_usage(&request, Usage::default());
        assert_eq!(usage.trust, UsageTrust::Missing);
        assert!(!usage.sanitized);
    }

    #[test]
    fn openai_cache_key_is_applied_to_non_gpt_models() {
        let mut body = serde_json::json!({"model": "claude-fable-5-1"});
        apply_openai_prompt_cache_key(&mut body, "").unwrap();
        assert_eq!(body["prompt_cache_key"], "cursor-byok");
    }

    #[test]
    fn openai_cache_key_is_per_conversation_and_respects_extra_params() {
        let mut a = serde_json::json!({});
        let mut b = serde_json::json!({});
        apply_openai_prompt_cache_key(&mut a, "conv-a").unwrap();
        apply_openai_prompt_cache_key(&mut b, "conv-b").unwrap();
        assert_ne!(a["prompt_cache_key"], b["prompt_cache_key"]);
        let mut again = serde_json::json!({});
        apply_openai_prompt_cache_key(&mut again, "conv-a").unwrap();
        assert_eq!(a["prompt_cache_key"], again["prompt_cache_key"]);
        let mut custom = serde_json::json!({"prompt_cache_key": "mine"});
        apply_openai_prompt_cache_key(&mut custom, "conv-a").unwrap();
        assert_eq!(custom["prompt_cache_key"], "mine");
    }
}
