//! Estimates provider-visible context size and formats configured token counts.

use super::{ContentPart, ProjectedContent, ProjectedMessage, PromptSpec};

const TOKENS_PER_MESSAGE_OVERHEAD: u64 = 8;
const TOKENS_PER_TOOL_CALL_OVERHEAD: u64 = 6;
const TOKENS_PER_IMAGE: u64 = 1_024;

/// Per-model ratio of trusted provider counts to the local estimate.
///
/// Gateways differ in what they count (some bill replayed reasoning, some do
/// not), so a fixed weight table drifts. Each trusted call nudges the ratio
/// with an exponential moving average; untrusted calls never touch it.
static CALIBRATION: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, f64>>> =
    std::sync::LazyLock::new(Default::default);
const CALIBRATION_ALPHA: f64 = 0.2;
/// Calibration only ever raises the estimate: a gateway that under-reports
/// must not delay compaction past the real window.
const CALIBRATION_MIN: f64 = 1.0;
const CALIBRATION_MAX: f64 = 3.0;

/// Tests share one process; only dedicated ids calibrate so other tests keep
/// exact estimates regardless of run order.
fn calibrates(model_id: &str) -> bool {
    !cfg!(test) || model_id.starts_with("calib-")
}

pub(crate) fn record_calibration(model_id: &str, reported: u64, local: u64) {
    if reported == 0 || local == 0 || !calibrates(model_id) {
        return;
    }
    let sample = (reported as f64 / local as f64).clamp(CALIBRATION_MIN, CALIBRATION_MAX);
    if let Ok(mut map) = CALIBRATION.lock() {
        let ratio = map.entry(model_id.to_string()).or_insert(sample);
        *ratio = (*ratio * (1.0 - CALIBRATION_ALPHA) + sample * CALIBRATION_ALPHA)
            .clamp(CALIBRATION_MIN, CALIBRATION_MAX);
    }
}

pub(crate) fn calibration_ratio(model_id: &str) -> f64 {
    if !calibrates(model_id) {
        return 1.0;
    }
    CALIBRATION
        .lock()
        .ok()
        .and_then(|map| map.get(model_id).copied())
        .unwrap_or(1.0)
}

pub(crate) fn calibrated(model_id: &str, local: u64) -> u64 {
    (local as f64 * calibration_ratio(model_id)).round() as u64
}

pub(crate) fn estimate_context_tokens(prompt: &PromptSpec, messages: &[ProjectedMessage]) -> u64 {
    let instructions = estimate_text_tokens(&prompt.instructions);
    let tools = prompt.tools.iter().fold(0_u64, |total, tool| {
        total.saturating_add(estimate_json_tokens(tool))
    });
    instructions
        .saturating_add(tools)
        .saturating_add(estimate_projected_messages_tokens(messages))
}

pub(crate) fn estimate_projected_messages_tokens(messages: &[ProjectedMessage]) -> u64 {
    messages.iter().fold(0_u64, |total, message| {
        total.saturating_add(estimate_message_tokens(message))
    })
}

fn estimate_message_tokens(message: &ProjectedMessage) -> u64 {
    let content = match &message.content {
        ProjectedContent::Parts(parts) => estimate_parts_tokens(parts),
        ProjectedContent::Assistant {
            text,
            thinking,
            replay_state: _,
            calls,
        } => {
            let calls = calls.iter().fold(0_u64, |total, call| {
                total
                    .saturating_add(TOKENS_PER_TOOL_CALL_OVERHEAD)
                    .saturating_add(estimate_text_tokens(&call.call_id))
                    .saturating_add(estimate_text_tokens(&call.name))
                    .saturating_add(estimate_json_tokens(&call.arguments))
            });
            estimate_text_tokens(text)
                .saturating_add(estimate_text_tokens(thinking))
                .saturating_add(calls)
        }
        ProjectedContent::ToolResult(result) => {
            let content = if result.provider_parts.is_empty() {
                estimate_text_tokens(&result.content).saturating_add(
                    result
                        .image
                        .as_ref()
                        .map(|image| {
                            TOKENS_PER_IMAGE.saturating_add(estimate_text_tokens(&image.mime_type))
                        })
                        .unwrap_or_default(),
                )
            } else {
                estimate_parts_tokens(&result.provider_parts)
            };
            estimate_text_tokens(&result.call_id)
                .saturating_add(estimate_text_tokens(&result.name))
                .saturating_add(content)
        }
    };
    TOKENS_PER_MESSAGE_OVERHEAD.saturating_add(content)
}

fn estimate_parts_tokens(parts: &[ContentPart]) -> u64 {
    parts.iter().fold(0_u64, |total, part| {
        let tokens = match part {
            ContentPart::Text { text } => estimate_text_tokens(text),
            ContentPart::Image { mime_type, .. } => {
                TOKENS_PER_IMAGE.saturating_add(estimate_text_tokens(mime_type))
            }
        };
        total.saturating_add(tokens)
    })
}

fn estimate_json_tokens(value: &impl serde::Serialize) -> u64 {
    serde_json::to_string(value)
        .map(|value| estimate_text_tokens(&value))
        .unwrap_or_default()
}

/// Approximate tokens per UTF-16 unit: ASCII packs about four units per token,
/// CJK and other non-ASCII scripts about two units per token.
///
/// Shares the weights of the Cursor usage breakdown so both local estimates
/// agree; chars/4 undercounted CJK prompts about fourfold and delayed compaction.
const ASCII_TOKEN_UNITS: u64 = 273;
const NON_ASCII_TOKEN_UNITS: u64 = 550;
const TOKEN_UNIT_SCALE: u64 = 1_000;

pub(crate) fn estimate_text_tokens(text: &str) -> u64 {
    let text = text.trim();
    if text.is_empty() {
        return 0;
    }
    let mut units = 0_u64;
    for character in text.chars() {
        let width = character.len_utf16() as u64;
        let weight = if character.is_ascii() {
            ASCII_TOKEN_UNITS
        } else {
            NON_ASCII_TOKEN_UNITS
        };
        units = units.saturating_add(width.saturating_mul(weight));
    }
    units
        .div_ceil(TOKEN_UNIT_SCALE)
        .saturating_add(text.bytes().filter(|byte| *byte == b'\n').count() as u64)
        .max(1)
}

pub(crate) fn parse_token_count(value: &str) -> Option<u64> {
    let value = value.trim().to_ascii_lowercase();
    let (number, multiplier) = match value.chars().last()? {
        'k' => (&value[..value.len() - 1], 1_000),
        'm' => (&value[..value.len() - 1], 1_000_000),
        _ => (value.as_str(), 1),
    };
    number.parse::<u64>().ok()?.checked_mul(multiplier)
}

pub(crate) fn format_token_count(tokens: u64) -> String {
    if tokens >= 1_000_000 && tokens.is_multiple_of(1_000_000) {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 && tokens.is_multiple_of(1_000) {
        format!("{}K", tokens / 1_000)
    } else {
        tokens.to_string()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn calibration_tracks_trusted_ratio_per_model() {
        assert_eq!(super::calibrated("calib-unknown", 1_000), 1_000);
        for _ in 0..30 {
            super::record_calibration("calib-gateway", 1_700, 1_000);
        }
        let value = super::calibrated("calib-gateway", 1_000);
        assert!((1_650..=1_750).contains(&value), "{value}");
        super::record_calibration("calib-wild", 100_000, 10);
        assert_eq!(super::calibrated("calib-wild", 1_000), 3_000);
    }

    use super::*;
    use crate::model::{
        ProviderReplayState, Role, ToolCallContent, ToolDefinition, ToolResultContent,
    };

    fn prompt() -> PromptSpec {
        PromptSpec {
            instructions: "system instructions".into(),
            tools: vec![ToolDefinition {
                name: "Read".into(),
                description: "Read a file".into(),
                parameters: serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            }],
        }
    }

    #[test]
    fn context_estimate_grows_with_provider_visible_text_and_tools() {
        let short = vec![ProjectedMessage {
            message_id: "short".into(),
            role: Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text {
                text: "hello".into(),
            }]),
        }];
        let long = vec![ProjectedMessage {
            message_id: "long".into(),
            role: Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text {
                text: "x".repeat(40_000),
            }]),
        }];
        let without_tools = PromptSpec {
            instructions: prompt().instructions,
            tools: Vec::new(),
        };

        assert!(
            estimate_context_tokens(&prompt(), &short)
                > estimate_context_tokens(&without_tools, &short)
        );
        assert!(
            estimate_context_tokens(&prompt(), &long) > estimate_context_tokens(&prompt(), &short)
        );
    }

    #[test]
    fn context_estimate_counts_tool_calls_results_and_images() {
        let assistant = ProjectedMessage {
            message_id: "assistant".into(),
            role: Role::Assistant,
            content: ProjectedContent::Assistant {
                text: String::new(),
                thinking: "reasoning".into(),
                replay_state: None,
                calls: vec![ToolCallContent {
                    index: 0,
                    call_id: "call-1".into(),
                    name: "Read".into(),
                    arguments: serde_json::json!({"path": "/tmp/file"}),
                }],
            },
        };
        let text_result = ProjectedMessage {
            message_id: "result-text".into(),
            role: Role::Tool,
            content: ProjectedContent::ToolResult(ToolResultContent {
                call_id: "call-1".into(),
                name: "Read".into(),
                content: "file contents".into(),
                is_error: false,
                image: None,
                provider_parts: Vec::new(),
            }),
        };
        let image_result = ProjectedMessage {
            message_id: "result-image".into(),
            role: Role::Tool,
            content: ProjectedContent::ToolResult(ToolResultContent {
                call_id: "call-1".into(),
                name: "Read".into(),
                content: "file contents".into(),
                is_error: false,
                image: None,
                provider_parts: vec![ContentPart::Image {
                    mime_type: "image/png".into(),
                    data: vec![0; 32],
                }],
            }),
        };

        let base = estimate_context_tokens(&prompt(), &[]);
        let with_call = estimate_context_tokens(&prompt(), std::slice::from_ref(&assistant));
        let with_text = estimate_context_tokens(&prompt(), &[assistant.clone(), text_result]);
        let with_image = estimate_context_tokens(&prompt(), &[assistant, image_result]);
        assert!(with_call > base);
        assert!(with_text > with_call);
        assert!(with_image > with_text);
    }

    #[test]
    fn assistant_replay_state_does_not_duplicate_thinking_or_count_signature() {
        let assistant = |replay_state| ProjectedMessage {
            message_id: "assistant".into(),
            role: Role::Assistant,
            content: ProjectedContent::Assistant {
                text: "answer".into(),
                thinking: "reasoning".repeat(1_000),
                replay_state,
                calls: Vec::new(),
            },
        };
        let without_replay = assistant(None);
        let with_replay = assistant(Some(ProviderReplayState {
            provider_kind: "anthropic".into(),
            value: serde_json::json!({
                "blocks": [{
                    "type": "thinking",
                    "thinking": "reasoning".repeat(1_000),
                    "signature": "s".repeat(282_100)
                }]
            }),
        }));

        assert_eq!(
            estimate_projected_messages_tokens(&[without_replay]),
            estimate_projected_messages_tokens(&[with_replay])
        );
    }

    #[test]
    fn cjk_text_estimates_closer_to_one_token_per_character() {
        let ascii = "x".repeat(40_000);
        let cjk = "汉".repeat(10_000);

        assert_eq!(estimate_text_tokens(&ascii), 10_920);
        assert_eq!(estimate_text_tokens(&cjk), 5_500);
    }
}
