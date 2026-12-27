//! Decides when to compact provider-visible context and builds a stable fallback summary.

use std::collections::HashSet;

use crate::model::{
    calibrated, estimate_context_tokens, estimate_projected_messages_tokens, estimate_text_tokens,
    is_projected_request_context, is_request_context, record_calibration, CanonicalMessage,
    ConversationId, ModelSpec, PreparedRun, ProjectedContent, ProjectedMessage, PromptSpec, Role,
    RunAction, RunId, Usage,
};

const FALLBACK_CHARS: usize = 12_000;

/// Fraction of the context window kept free, as a divisor: 10 = 10%.
///
/// The estimate runs behind the provider: the anchor is what the provider
/// charged for the *previous* call, and the next request re-sends request
/// context and carries provider-side overhead the message-tail estimate does
/// not model. A real conversation measured 948K estimated against 1,017,628
/// actual, a 7% shortfall that landed it over a 1M window while the check said
/// there was room. A proportional reserve absorbs that drift and scales with
/// the model: a 200K window keeps 20K free and a 1M window keeps 100K.
const CONTEXT_RESERVE_DIVISOR: u64 = 10;
pub(super) const OUTPUT_TOKENS: u64 = 4_096;
pub(super) const INSTRUCTIONS: &str = "Summarize the conversation for the next model turn. Preserve goals, constraints, decisions, files, commands, errors, results, and unfinished work. Do not call tools. Return only the concise durable summary.";

/// Usable prompt budget: the window minus the proportional reserve.
pub(super) fn context_budget(context_window: u64) -> u64 {
    context_window.saturating_sub(context_window / CONTEXT_RESERVE_DIVISOR)
}

/// Opt-in cost budget: when `CURSOR_BYOK_CONTEXT_BUDGET_TOKENS` is a positive
/// integer, compaction also triggers once the prompt passes that many tokens,
/// because every call bills the whole prompt. Unset, invalid, or `0` leaves
/// only the window threshold.
const COST_BUDGET_ENV: &str = "CURSOR_BYOK_CONTEXT_BUDGET_TOKENS";

fn cost_budget() -> Option<u64> {
    std::env::var(COST_BUDGET_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
}

pub(super) fn input_budget(prepared: &PreparedRun) -> Option<u64> {
    let window = prepared
        .model
        .context_window_tokens
        .filter(|window| *window > 0)
        .map(context_budget)?;
    Some(cost_budget().map_or(window, |cost| window.min(cost)))
}

pub(super) struct ContextUsageAnchor {
    context_input_tokens: u64,
    prefix: Vec<ProjectedMessage>,
    conversation_id: ConversationId,
    run_id: RunId,
    model: ModelSpec,
    prompt: PromptSpec,
}

impl ContextUsageAnchor {
    pub(super) fn from_usage(
        prepared: &PreparedRun,
        prefix: &[ProjectedMessage],
        usage: Usage,
    ) -> Option<Self> {
        if prepared.action == RunAction::Compact || prepared.conversation_id.as_str().is_empty() {
            return None;
        }
        // Untrusted usage keeps the provider's raw numbers for the record but
        // must not anchor the gauge; the local estimate is used instead.
        if usage.sanitized {
            return None;
        }
        let reported = usage.context_input_tokens?;
        // A provider count far above the local prefix estimate is the same
        // inflation sanitize_usage tolerates below the byte ceiling, and one
        // such value would trigger premature compaction on every later turn.
        let local = estimate_context_tokens(&prepared.prompt, prefix);
        let model_id = prepared.model.model_id.as_str();
        let context_input_tokens = if local == 0 {
            reported
        } else {
            // Cap against the calibrated estimate before learning from this
            // sample, so one inflated report cannot both anchor and calibrate.
            let cap = calibrated(model_id, local).saturating_mul(7) / 5;
            let capped = reported.min(cap.max(local.saturating_mul(3) / 2));
            record_calibration(model_id, capped, local);
            capped
        };
        Some(Self {
            context_input_tokens,
            prefix: prefix.to_vec(),
            conversation_id: prepared.conversation_id.clone(),
            run_id: prepared.run_id.clone(),
            model: prepared.model.clone(),
            prompt: prepared.prompt.clone(),
        })
    }

    fn matches(&self, prepared: &PreparedRun, messages: &[ProjectedMessage]) -> bool {
        self.conversation_id == prepared.conversation_id
            && self.run_id == prepared.run_id
            && self.model == prepared.model
            && self.prompt == prepared.prompt
            && prepared.action != RunAction::Compact
            && messages.starts_with(&self.prefix)
    }
}

/// Whether a provider failure means the prompt did not fit.
///
/// Providers report this as a plain 400 with prose, so there is nothing
/// structured to match on. Anthropic says "prompt is too long"; OpenAI-style
/// gateways use `context_length_exceeded` or "maximum context length".
pub(super) fn is_context_overflow(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    lowered.contains("prompt is too long")
        || lowered.contains("context window exceeded")
        || lowered.contains("model_context_window_exceeded")
        || lowered.contains("context_length_exceeded")
        || (lowered.contains("maximum context length") && lowered.contains("token"))
}

/// Builds the history for a compaction call.
///
/// Two properties matter, and replaying the raw history guarantees neither:
///
/// 1. The history must end with a user message. Otherwise providers read the
///    request as an assistant prefill and refuse it outright: Anthropic answers
///    "This model does not support assistant message prefill. The conversation
///    must end with a user message."
/// 2. The history must fit the context window. Compaction runs precisely
///    because the conversation is too large, so replaying all of it asks the
///    summarizer to accept a prompt that is already over the limit and the
///    call fails with "prompt is too long".
///
/// Either failure falls back to the truncated summary, which is usually still
/// too large, so the conversation stays over its window and cannot recover.
///
/// Trimming keeps the most recent turns and only ever cuts at a user-message
/// boundary, so an assistant tool call is never separated from its results.
pub(super) fn compaction_history(
    history: Vec<ProjectedMessage>,
    context_window: Option<u64>,
) -> Vec<ProjectedMessage> {
    super::history::user_terminated(
        trim_to_context(history, context_window),
        "compaction:instruction",
        INSTRUCTIONS,
    )
}

fn trim_to_context(
    mut history: Vec<ProjectedMessage>,
    context_window: Option<u64>,
) -> Vec<ProjectedMessage> {
    let Some(budget) = context_window
        .filter(|window| *window > 0)
        .map(context_budget)
        .map(|budget| budget.saturating_sub(OUTPUT_TOKENS))
        .filter(|budget| *budget > 0)
    else {
        return history;
    };
    if estimate_projected_messages_tokens(&history) <= budget {
        return history;
    }
    // Walk back from the newest turn, keeping whole user-delimited turns.
    let mut kept = 0;
    let mut newest_turn = None;
    for (index, message) in history.iter().enumerate().rev() {
        if !is_turn_boundary(message) {
            continue;
        }
        newest_turn.get_or_insert(index);
        if estimate_projected_messages_tokens(&history[index..]) > budget {
            break;
        }
        kept = history.len() - index;
    }
    if kept == 0 {
        // Not even the newest turn fits. Keep it anyway rather than sending an
        // empty history: an empty summarize call returns a summary of nothing
        // that would then replace the whole conversation.
        let start = newest_turn.unwrap_or(0);
        return history.split_off(start);
    }
    history.split_off(history.len() - kept)
}

fn is_turn_boundary(message: &ProjectedMessage) -> bool {
    message.role == Role::User && matches!(message.content, ProjectedContent::Parts(_))
}

pub(super) const STALE_REQUEST_CONTEXT_DIVISOR: u64 = 5;
pub(super) const STALE_REQUEST_CONTEXT_FALLBACK_TOKENS: u64 = 40_000;

/// Whether stale request-context copies alone justify a compaction reset.
///
/// Append-only history keeps every changed context copy so earlier turns stay
/// an exact prefix; copies older than the newest are waste, and once they
/// exceed a share of the window one compaction reset trims them.
///
/// `generated` holds the ids [`is_request_context`] accepted on the canonical
/// messages: compaction only removes those, so a user-authored message that
/// merely shares the id prefix must not count toward the threshold.
pub(super) fn stale_request_context_over_budget(
    prepared: &PreparedRun,
    messages: &[ProjectedMessage],
    generated: &HashSet<&str>,
) -> bool {
    let is_generated = |message: &ProjectedMessage| {
        is_projected_request_context(message) && generated.contains(message.message_id.as_str())
    };
    let Some(latest) = messages.iter().rposition(is_generated) else {
        return false;
    };
    let stale_tokens = messages[..latest]
        .iter()
        .filter(|message| is_generated(message))
        .map(|message| estimate_projected_messages_tokens(std::slice::from_ref(message)))
        .sum::<u64>();
    let limit = prepared
        .model
        .context_window_tokens
        .filter(|window| *window > 0)
        .map(|window| window / STALE_REQUEST_CONTEXT_DIVISOR)
        .unwrap_or(STALE_REQUEST_CONTEXT_FALLBACK_TOKENS);
    stale_tokens > limit
}

pub(super) fn estimated_tokens(
    prepared: &PreparedRun,
    projected_messages: &[ProjectedMessage],
    anchor: Option<&ContextUsageAnchor>,
) -> u64 {
    anchor
        .filter(|anchor| anchor.matches(prepared, projected_messages))
        .map(|anchor| {
            anchor.context_input_tokens.saturating_add(calibrated(
                &prepared.model.model_id,
                estimate_projected_messages_tokens(&projected_messages[anchor.prefix.len()..]),
            ))
        })
        .unwrap_or_else(|| {
            calibrated(
                &prepared.model.model_id,
                estimate_context_tokens(&prepared.prompt, projected_messages),
            )
        })
}

pub(super) fn compaction_estimate(
    prepared: &PreparedRun,
    projected_messages: &[ProjectedMessage],
    anchor: Option<&ContextUsageAnchor>,
) -> Option<u64> {
    let budget = input_budget(prepared)?;
    let estimated = estimated_tokens(prepared, projected_messages, anchor);
    (estimated > budget).then_some(estimated)
}

#[cfg(test)]
pub(super) fn should_compact(
    prepared: &PreparedRun,
    projected_messages: &[ProjectedMessage],
    anchor: Option<&ContextUsageAnchor>,
) -> bool {
    compaction_estimate(prepared, projected_messages, anchor).is_some()
}

pub(super) fn overflow_message(
    prepared: &PreparedRun,
    projected_messages: &[ProjectedMessage],
    transient_tail: bool,
) -> String {
    let instructions = estimate_text_tokens(&prepared.prompt.instructions);
    let tools = estimate_context_tokens(&prepared.prompt, &[]).saturating_sub(instructions);
    let current_ids = prepared
        .initial_messages
        .iter()
        .map(|message| message.message_id.as_str())
        .collect::<HashSet<_>>();
    let mut request_context = 0_u64;
    let mut current_input = 0_u64;
    let mut history = 0_u64;
    let mut tail = 0_u64;
    for (index, message) in projected_messages.iter().enumerate() {
        let tokens = estimate_projected_messages_tokens(std::slice::from_ref(message));
        let bucket = if transient_tail && index + 1 == projected_messages.len() {
            &mut tail
        } else if message.message_id.starts_with("request-context:") {
            &mut request_context
        } else if current_ids.contains(message.message_id.as_str()) {
            &mut current_input
        } else {
            &mut history
        };
        *bucket = bucket.saturating_add(tokens);
    }
    let estimated = instructions
        .saturating_add(tools)
        .saturating_add(request_context)
        .saturating_add(current_input)
        .saturating_add(history)
        .saturating_add(tail);
    let budget = input_budget(prepared)
        .map(|tokens| tokens.to_string())
        .unwrap_or_else(|| "unknown".into());
    format!(
        "context overflow: provider rejected input and no further history compaction is available; \
         estimated input {estimated} tokens, budget {budget} tokens \
         (instructions={instructions}, tools={tools}, request_context={request_context}, \
         current_input={current_input}, history={history}, transient_tail={tail})"
    )
}

pub(super) fn has_compactable_history(
    prepared: &PreparedRun,
    messages: &[CanonicalMessage],
) -> bool {
    let current_ids = prepared
        .initial_messages
        .iter()
        .map(|message| message.message_id.as_str())
        .collect::<HashSet<_>>();
    messages.iter().any(|message| {
        !is_request_context(message) && !current_ids.contains(message.message_id.as_str())
    })
}

pub(super) fn partition(
    messages: &[CanonicalMessage],
    current_ids: &HashSet<&str>,
) -> (Vec<CanonicalMessage>, Option<CanonicalMessage>) {
    let latest_request_context = messages.iter().rposition(is_request_context);
    let compactable = messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            Some(*index) != latest_request_context
                && !current_ids.contains(message.message_id.as_str())
        })
        .map(|(_, message)| message.clone())
        .collect();
    let retained = latest_request_context
        .and_then(|index| messages.get(index))
        .filter(|message| !current_ids.contains(message.message_id.as_str()))
        .cloned();
    (compactable, retained)
}

pub(super) fn fallback_summary(messages: &[CanonicalMessage]) -> String {
    let serialized = serde_json::to_string(messages).unwrap_or_default();
    let start = serialized
        .char_indices()
        .rev()
        .nth(FALLBACK_CHARS.saturating_sub(1))
        .map_or(0, |(index, _)| index);
    format!(
        "Durable recent conversation state:\n{}",
        &serialized[start..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        project_messages, CanonicalMessage, CheckpointId, ContentPart, ConversationId, ModelSpec,
        Origin, PromptSpec, Role, RunAction, RunId, RunKind, ToolDefinition,
    };

    fn prepared(context_window_tokens: u64) -> PreparedRun {
        let mut model = ModelSpec::new("model");
        model.context_window_tokens = Some(context_window_tokens);
        PreparedRun {
            run_id: RunId::new("run"),
            cursor_request_id: None,
            conversation_id: ConversationId::new("conversation"),
            kind: RunKind::Root,
            model,
            prompt: PromptSpec {
                instructions: String::new(),
                tools: Vec::new(),
            },
            initial_messages: Vec::new(),
            action: RunAction::Start,
            base_checkpoint_id: CheckpointId(1),
        }
    }

    fn anchor(
        prepared: &PreparedRun,
        prefix: &[ProjectedMessage],
        tokens: u64,
    ) -> ContextUsageAnchor {
        ContextUsageAnchor::from_usage(
            prepared,
            prefix,
            Usage {
                context_input_tokens: Some(tokens),
                ..Default::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn automatic_compaction_uses_proportional_reserve_for_every_action() {
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(40_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let estimated = estimate_context_tokens(&prepared(1).prompt, &projected);
        // Smallest multiple-of-ten window whose 90% budget covers the estimate.
        let window = estimated.div_ceil(9) * 10;
        let mut prepared = prepared(window);
        assert!(context_budget(window) >= estimated);
        assert!(context_budget(window - 10) < estimated);

        assert!(!should_compact(&prepared, &projected, None));
        prepared.model.context_window_tokens = Some(window - 10);
        assert!(should_compact(&prepared, &projected, None));

        prepared.action = RunAction::Resume {
            pending_tool_round: None,
        };
        assert!(should_compact(&prepared, &projected, None));
    }

    #[test]
    fn the_reserve_leaves_room_for_the_estimate_to_run_behind() {
        // Reproduces a conversation that wedged itself against a 1M window.
        // The anchor said 947,797 tokens, so a fixed 10K reserve found room
        // and let the request through. Anthropic counted 1,017,628 and
        // refused it, and every retry repeated the same arithmetic.
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(2_800_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(1_000_000);
        let anchor = anchor(&prepared, &projected, 947_797);
        assert!(should_compact(&prepared, &projected, Some(&anchor)));
    }

    #[test]
    fn the_reserve_scales_with_the_window() {
        assert_eq!(context_budget(200_000), 180_000);
        assert_eq!(context_budget(1_000_000), 900_000);
        assert_eq!(context_budget(0), 0);
        assert_eq!(context_budget(1), 1);
    }

    #[test]
    fn provider_refusals_that_mean_the_prompt_did_not_fit_are_recognized() {
        assert!(is_context_overflow(
            "provider error: Anthropic 400 Bad Request: {\"type\":\"error\",\"error\":\
             {\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: \
             1017628 tokens > 1000000 maximum\"}}"
        ));
        assert!(is_context_overflow("model_context_window_exceeded"));
        assert!(is_context_overflow("context_length_exceeded"));
        assert!(is_context_overflow(
            "This model's maximum context length is 128000 tokens"
        ));

        // Unrelated failures must not trigger a compaction, which would
        // destroy history to fix something compaction cannot fix.
        assert!(!is_context_overflow("401 Unauthorized: invalid api key"));
        assert!(!is_context_overflow("429 Too Many Requests"));
        assert!(!is_context_overflow(
            "This model does not support assistant message prefill"
        ));
    }

    fn user(id: &str, text: &str) -> ProjectedMessage {
        ProjectedMessage {
            message_id: id.into(),
            role: Role::User,
            content: ProjectedContent::Parts(vec![ContentPart::Text { text: text.into() }]),
        }
    }

    fn assistant(id: &str, text: &str) -> ProjectedMessage {
        ProjectedMessage {
            message_id: id.into(),
            role: Role::Assistant,
            content: ProjectedContent::Assistant {
                text: text.into(),
                thinking: String::new(),
                replay_state: None,
                calls: Vec::new(),
            },
        }
    }

    #[test]
    fn compaction_history_always_ends_with_a_user_message() {
        // Providers reject an assistant-terminated history as a prefill, which
        // made every automatic compaction fall back to the truncated summary.
        let history = vec![user("u1", "question"), assistant("a1", "answer")];
        let prepared = compaction_history(history, Some(200_000));
        assert_eq!(prepared.last().unwrap().role, Role::User);
        assert_eq!(
            prepared.last().unwrap().message_id,
            "compaction:instruction"
        );

        // An already user-terminated history is left alone.
        let history = vec![assistant("a1", "answer"), user("u2", "next")];
        let prepared = compaction_history(history.clone(), Some(200_000));
        assert_eq!(prepared, history);
    }

    #[test]
    fn compaction_history_is_trimmed_to_fit_the_context_window() {
        // Compaction runs because the conversation is too large, so the
        // summarize call must not replay a prompt that is over the window.
        let big = "x".repeat(400_000);
        let history = vec![
            user("u1", &big),
            assistant("a1", &big),
            user("u2", &big),
            assistant("a2", "recent answer"),
        ];
        let window = 200_000;
        let prepared = compaction_history(history, Some(window));

        let budget = context_budget(window) - OUTPUT_TOKENS;
        assert!(estimate_projected_messages_tokens(&prepared) <= budget);
        assert_eq!(prepared.last().unwrap().role, Role::User);
        // The newest turn survives the trim and is never split.
        assert!(prepared.iter().any(|message| message.message_id == "u2"));
        assert!(prepared.iter().any(|message| message.message_id == "a2"));
        assert!(!prepared.iter().any(|message| message.message_id == "u1"));
    }

    #[test]
    fn compaction_history_keeps_the_newest_turn_even_when_it_is_over_budget() {
        // A history whose newest turn alone exceeds the budget is still sent
        // rather than trimmed to nothing: a summary of nothing would replace
        // the whole conversation.
        let history = vec![
            user("u1", "old"),
            assistant("a1", "old answer"),
            user("u2", &"x".repeat(400_000)),
            assistant("a2", "answer"),
        ];
        let prepared = compaction_history(history, Some(50_000));
        assert_eq!(prepared[0].message_id, "u2");
        assert_eq!(prepared.last().unwrap().role, Role::User);
    }

    #[test]
    fn compaction_history_without_a_context_window_is_untouched_apart_from_termination() {
        let history = vec![user("u1", "question"), assistant("a1", "answer")];
        let prepared = compaction_history(history.clone(), None);
        assert_eq!(prepared[..2], history[..]);
        assert_eq!(prepared.last().unwrap().role, Role::User);
    }

    #[test]
    fn provider_usage_anchor_only_estimates_messages_added_after_last_request() {
        let messages = vec![
            CanonicalMessage::text("old", Role::User, Origin::Runtime, "x".repeat(400_000)),
            CanonicalMessage::text("new", Role::User, Origin::Runtime, "short follow-up"),
        ];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(200_000);
        let anchor = anchor(&prepared, &projected[..1], 103_904);
        let expected = 103_904 + estimate_projected_messages_tokens(&projected[1..]);

        assert_eq!(
            estimated_tokens(&prepared, &projected, Some(&anchor)),
            expected
        );
        assert!(!should_compact(&prepared, &projected, Some(&anchor)));
    }

    #[test]
    fn provider_usage_anchor_triggers_after_new_messages_cross_budget() {
        let messages = vec![
            CanonicalMessage::text("old", Role::User, Origin::Runtime, "x".repeat(520_000)),
            CanonicalMessage::text("new", Role::User, Origin::Runtime, "x".repeat(320_000)),
        ];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(200_000);
        let anchor = anchor(&prepared, &projected[..1], 180_000);

        assert!(should_compact(&prepared, &projected, Some(&anchor)));
    }

    #[test]
    fn missing_anchor_uses_full_fallback() {
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(40_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(200_000);

        assert_eq!(
            estimated_tokens(&prepared, &projected, None),
            estimate_context_tokens(&prepared.prompt, &projected)
        );
    }

    #[test]
    fn invalid_anchor_message_count_uses_full_fallback() {
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(40_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(200_000);
        let expected = estimate_context_tokens(&prepared.prompt, &projected);
        let mut longer = projected.clone();
        longer.push(user("extra", "not present"));
        let anchor = anchor(&prepared, &longer, 1);

        assert_eq!(
            estimated_tokens(&prepared, &projected, Some(&anchor)),
            expected
        );
    }

    #[test]
    fn compacted_history_uses_the_same_estimation_budget() {
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(40_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let estimated = estimate_context_tokens(&prepared(1).prompt, &projected);
        let window = estimated.div_ceil(9) * 10;
        assert!(context_budget(window) >= estimated);
        assert!(context_budget(window - 10) < estimated);

        assert_eq!(
            compaction_estimate(&prepared(window), &projected, None),
            None
        );
        assert_eq!(
            compaction_estimate(&prepared(window - 10), &projected, None),
            Some(estimated)
        );
    }

    #[test]
    fn equal_message_counts_do_not_prove_a_matching_prefix() {
        let prepared = prepared(200_000);
        let prefix = vec![user("same-id", "original catalogue")];
        let anchor = anchor(&prepared, &prefix, 190_000);
        let changed = vec![user("same-id", "replacement catalogue")];
        assert_eq!(
            estimated_tokens(&prepared, &changed, Some(&anchor)),
            estimate_context_tokens(&prepared.prompt, &changed)
        );
        assert!(!should_compact(&prepared, &changed, Some(&anchor)));
    }

    #[test]
    fn usage_anchor_is_invalidated_by_run_conversation_model_and_prompt_changes() {
        let prepared = prepared(200_000);
        let messages = vec![user("user", "hello")];
        let anchor = anchor(&prepared, &messages, 190_000);
        let mut variants = vec![prepared.clone(); 6];
        variants[0].conversation_id = ConversationId::new("other-chat");
        variants[1].run_id = RunId::new("other-run");
        variants[2].model.model_id = "other-model".into();
        variants[3].prompt.instructions = "different-mode".into();
        variants[4].prompt.tools.push(ToolDefinition {
            name: "Read".into(),
            description: "Read a file".into(),
            parameters: serde_json::json!({"type": "object"}),
        });
        variants[5].action = RunAction::Compact;
        for changed in variants {
            assert_eq!(
                estimated_tokens(&changed, &messages, Some(&anchor)),
                estimate_context_tokens(&changed.prompt, &messages)
            );
        }
    }

    fn generated_ids(messages: &[ProjectedMessage]) -> HashSet<&str> {
        messages
            .iter()
            .filter(|message| is_projected_request_context(message))
            .map(|message| message.message_id.as_str())
            .collect()
    }

    #[test]
    fn stale_request_context_copies_stay_bounded_by_a_share_of_the_window() {
        let copy = || user("request-context:copy", &"x".repeat(45_000));
        let prepared = prepared(100_000);
        let below = vec![
            copy(),
            user("u1", "hello"),
            user("request-context:copy-2", &"x".repeat(45_000)),
            user("u2", "again"),
        ];
        assert!(!stale_request_context_over_budget(
            &prepared,
            &below,
            &generated_ids(&below)
        ));
        let mut above = below.clone();
        above.extend([
            user("request-context:copy-3", &"x".repeat(45_000)),
            user("u3", "now"),
        ]);
        assert!(stale_request_context_over_budget(
            &prepared,
            &above,
            &generated_ids(&above)
        ));

        let mut unknown_window = prepared.clone();
        unknown_window.model.context_window_tokens = None;
        assert!(!stale_request_context_over_budget(
            &unknown_window,
            &above,
            &generated_ids(&above)
        ));
        let mut more = above.clone();
        more.extend([
            user("request-context:copy-4", &"x".repeat(45_000)),
            user("u4", "later"),
            user("request-context:copy-5", &"x".repeat(45_000)),
            user("u5", "last"),
        ]);
        assert!(stale_request_context_over_budget(
            &unknown_window,
            &more,
            &generated_ids(&more)
        ));
    }

    #[test]
    fn user_authored_prefix_ids_do_not_count_as_stale_request_context() {
        let prepared = prepared(100_000);
        let messages = vec![
            user("request-context:mine-1", &"x".repeat(45_000)),
            user("request-context:mine-2", &"x".repeat(45_000)),
            user("request-context:copy", &"x".repeat(45_000)),
            user("request-context:mine-3", &"x".repeat(45_000)),
            user("u1", "hello"),
        ];
        let generated: HashSet<&str> = ["request-context:copy"].into_iter().collect();
        assert!(!stale_request_context_over_budget(
            &prepared, &messages, &generated
        ));
    }

    #[test]
    fn sanitized_usage_from_a_small_request_does_not_trigger_compaction() {
        let prepared = prepared(150_000);
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "hello",
        )];
        let projected = project_messages(&messages).unwrap();
        let request = crate::model::ModelRequest {
            prompt: prepared.prompt.clone(),
            model: prepared.model.clone(),
            history: projected.clone(),
        };
        let reported = Usage {
            input_tokens: Some(164_349),
            context_input_tokens: Some(164_349),
            cache_read_tokens: Some(131_182),
            cache_write_tokens: Some(21_307),
            ..Default::default()
        };
        // The raw count is clamped to the local estimate instead of anchoring
        // the conversation to an impossible prompt total.
        let raw_anchor = anchor(&prepared, &projected, 164_349);
        assert!(!should_compact(&prepared, &projected, Some(&raw_anchor)));

        let sanitized = crate::provider::sanitize_usage(&request, reported);
        assert!(sanitized.sanitized);
        assert!(ContextUsageAnchor::from_usage(&prepared, &projected, sanitized).is_none());
        assert!(!should_compact(&prepared, &projected, None));
    }

    #[test]
    fn a_plausible_but_inflated_anchor_is_clamped_to_the_local_estimate() {
        let messages = vec![CanonicalMessage::text(
            "user",
            Role::User,
            Origin::Runtime,
            "x".repeat(70_000),
        )];
        let projected = project_messages(&messages).unwrap();
        let prepared = prepared(50_000);
        let local = estimate_context_tokens(&prepared.prompt, &projected);
        let inflated = local * 3;
        assert!(
            inflated > context_budget(50_000),
            "reproduces early compaction"
        );

        let clamped = anchor(&prepared, &projected, inflated);
        assert!(!should_compact(&prepared, &projected, Some(&clamped)));
    }

    #[test]
    fn empty_conversations_summaries_and_missing_usage_cannot_create_anchors() {
        let mut prepared = prepared(200_000);
        let messages = vec![user("user", "hello")];
        let usage = Usage {
            context_input_tokens: Some(100),
            ..Default::default()
        };
        assert!(ContextUsageAnchor::from_usage(&prepared, &messages, Usage::default()).is_none());
        prepared.action = RunAction::Compact;
        assert!(ContextUsageAnchor::from_usage(&prepared, &messages, usage).is_none());
        prepared.action = RunAction::Start;
        prepared.conversation_id = ConversationId::new("");
        assert!(ContextUsageAnchor::from_usage(&prepared, &messages, usage).is_none());
    }

    #[test]
    fn measured_transient_tails_are_neither_recounted_nor_assumed_persisted() {
        let prepared = prepared(200_000);
        let persisted = vec![
            user("user", &"x".repeat(2_600)),
            assistant("assistant", "answer"),
        ];
        let sent = super::super::history::user_terminated(
            persisted.clone(),
            "runtime:continue",
            "Continue from where you left off.",
        );
        let anchor = anchor(&prepared, &sent, 500);
        assert_eq!(estimated_tokens(&prepared, &sent, Some(&anchor)), 500);
        let mut extended = sent.clone();
        extended.push(user("follow-up", "next"));
        assert_eq!(
            estimated_tokens(&prepared, &extended, Some(&anchor)),
            500 + estimate_projected_messages_tokens(&extended[sent.len()..])
        );
        let mut without_tail = persisted;
        without_tail.push(user("follow-up", "next"));
        assert_eq!(
            estimated_tokens(&prepared, &without_tail, Some(&anchor)),
            estimate_context_tokens(&prepared.prompt, &without_tail)
        );
    }

    #[test]
    fn temporary_tail_can_cross_the_total_input_budget() {
        let history = vec![user("user", "hello"), assistant("assistant", "answer")];
        let sent = super::super::history::user_terminated(
            history.clone(),
            "runtime:continue",
            "Continue from where you left off.",
        );
        let estimated = estimate_projected_messages_tokens(&history);
        let prepared = prepared(estimated.div_ceil(9) * 10);
        assert!(!should_compact(&prepared, &history, None));
        assert!(should_compact(&prepared, &sent, None));
    }

    #[test]
    fn fixed_input_is_not_compactable_and_diagnostics_contain_only_sizes() {
        let mut prepared = prepared(20);
        prepared.prompt.instructions = "private instructions".into();
        prepared.prompt.tools.push(ToolDefinition {
            name: "SecretTool".into(),
            description: "private schema".into(),
            parameters: serde_json::json!({"type": "object"}),
        });
        prepared.initial_messages = vec![
            CanonicalMessage::text(
                "request-context:latest",
                Role::User,
                Origin::Prompt,
                "private catalogue",
            ),
            CanonicalMessage::text("user", Role::User, Origin::User, "private user input"),
        ];
        assert!(!has_compactable_history(
            &prepared,
            &prepared.initial_messages
        ));
        let mut messages = project_messages(&prepared.initial_messages).unwrap();
        messages.push(user("runtime:continue", "private transient tail"));
        let diagnostic = overflow_message(&prepared, &messages, true);
        for field in [
            "instructions=",
            "tools=",
            "request_context=",
            "current_input=",
            "history=",
            "transient_tail=",
        ] {
            assert!(diagnostic.contains(field));
        }
        assert!(!diagnostic.contains("private"));
        assert!(!diagnostic.contains("SecretTool"));
        let mut with_history = prepared.initial_messages.clone();
        with_history.push(CanonicalMessage::text(
            "history",
            Role::User,
            Origin::User,
            "past turn",
        ));
        assert!(has_compactable_history(&prepared, &with_history));
    }
}
