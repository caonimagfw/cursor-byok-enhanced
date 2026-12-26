//! Verifies provider-authoritative budgeting and run-local usage anchors.
#[path = "support/fake_provider.rs"]
mod fake_provider;
#[path = "support/fixtures.rs"]
mod fixtures;

use std::{sync::Arc, time::Duration};

use cursor_server::{
    model::{
        CanonicalMessage, ConversationId, ModelSpec, NewLlmCall, Origin, PreparedRun, PromptSpec,
        ProviderType, Role, RunAction, RunId, RunKind, RuntimeEvent, Usage,
    },
    provider::{FinishReason, ModelEvent},
    run::{self, CommandResult, RunEngine, RunEvent, RunFailure, RunOutcome},
    store::Store,
};

async fn prepared(store: &Store, run_id: &str, input: &str) -> PreparedRun {
    let conversation_id = ConversationId::new("conversation");
    let base_checkpoint_id = store.ensure_conversation(&conversation_id).await.unwrap();
    let mut model = ModelSpec::new("model");
    model.context_window_tokens = Some(100_000);
    PreparedRun {
        run_id: RunId::new(run_id),
        cursor_request_id: None,
        conversation_id,
        kind: RunKind::Root,
        model,
        prompt: PromptSpec {
            instructions: String::new(),
            tools: Vec::new(),
        },
        initial_messages: vec![CanonicalMessage::text(
            format!("user:{run_id}"),
            Role::User,
            Origin::User,
            input,
        )],
        action: RunAction::Start,
        base_checkpoint_id,
    }
}

fn response(text: &str, input: u64) -> Vec<ModelEvent> {
    vec![
        ModelEvent::Start {
            model_call_id: "call".into(),
        },
        ModelEvent::TextStart,
        ModelEvent::TextDelta(text.into()),
        ModelEvent::TextEnd,
        ModelEvent::Usage(Usage {
            input_tokens: Some(input),
            context_input_tokens: Some(input),
            ..Default::default()
        }),
        ModelEvent::Done(FinishReason::Stop),
    ]
}

async fn execute(
    store: &Store,
    provider: &fake_provider::FakeProvider,
    prepared: PreparedRun,
) -> (RunOutcome, usize) {
    let (port, mut session, handle) = run::channel(prepared.run_id.clone(), 32);
    let cancellation = handle.cancellation();
    let engine = RunEngine::new(store.clone(), Arc::new(provider.clone()));
    let task = tokio::spawn(async move { engine.run(prepared, port, cancellation).await });
    let mut compactions = 0;
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), session.events.recv())
            .await
            .unwrap()
            .unwrap();
        match event {
            RunEvent::MessagesCommitted(committed) => committed.barrier.complete(Ok(())),
            RunEvent::AutoCompactionStarted => compactions += 1,
            RunEvent::Ended(outcome) => {
                assert_eq!(task.await.unwrap(), outcome);
                return (outcome, compactions);
            }
            _ => {}
        }
    }
}

#[tokio::test]
async fn overestimated_fixed_input_is_dispatched_and_can_succeed() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    provider.push(response("accepted", 1));
    let input = "x".repeat(400_000);
    let prepared = prepared(&store, "fixed-input", &input).await;
    assert_eq!(
        execute(&store, &provider, prepared).await,
        (RunOutcome::Completed, 0)
    );
    assert_eq!(provider.requests().len(), 1);
}

#[tokio::test]
async fn explicit_compaction_overflow_is_terminal_without_http_status() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    provider.push_error(cursor_server::Error::Provider(
        "context_length_exceeded".into(),
    ));
    let mut prepared = prepared(&store, "compact", "history").await;
    prepared.action = RunAction::Compact;
    let (outcome, compactions) = execute(&store, &provider, prepared).await;
    assert!(matches!(
        outcome,
        RunOutcome::Failed(RunFailure::Protocol(_))
    ));
    assert_eq!(compactions, 0);
    assert_eq!(provider.requests().len(), 1);
}

#[tokio::test]
async fn follow_up_run_extends_the_previous_provider_history_as_a_prefix() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    provider.push(response("first answer", 1));
    provider.push(response("second answer", 1));
    let context = CanonicalMessage::text(
        "request-context:cursor:user:seed",
        Role::User,
        Origin::Prompt,
        "catalogue".repeat(1_000),
    );
    let mut seed = prepared(&store, "seed", "hello").await;
    seed.initial_messages.insert(0, context.clone());
    assert_eq!(
        execute(&store, &provider, seed).await,
        (RunOutcome::Completed, 0)
    );
    let follow_up = prepared(&store, "follow-up", "next").await;
    assert_eq!(
        execute(&store, &provider, follow_up).await,
        (RunOutcome::Completed, 0)
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].history[..requests[0].history.len()],
        requests[0].history[..],
        "the next run must extend the provider history without rewriting it"
    );
    assert!(requests[1]
        .history
        .iter()
        .any(|message| message.message_id == context.message_id));
}

#[tokio::test]
async fn fixed_prompt_is_not_compacted_repeatedly_or_rejected_by_estimate() {
    for rejected in [false, true] {
        let (_directory, store) = fixtures::temp_store().await;
        let provider = fake_provider::FakeProvider::default();
        provider.push(response("past answer", 1));
        let seed = prepared(&store, "seed", "past input").await;
        assert_eq!(
            execute(&store, &provider, seed).await.0,
            RunOutcome::Completed
        );

        provider.push(response("durable summary", 999_999));
        if rejected {
            provider.push_error(cursor_server::Error::Provider("prompt is too long".into()));
        } else {
            provider.push(response("accepted despite estimate", 1));
        }
        let mut next = prepared(&store, "next", "current private input").await;
        next.prompt.instructions = "private fixed instructions\n".repeat(20_000);
        let expected_prompt = next.prompt.clone();
        let (outcome, compactions) = execute(&store, &provider, next).await;
        assert_eq!(compactions, 1);
        let requests = provider.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[1].prompt.tools.is_empty());
        assert_eq!(requests[2].prompt, expected_prompt);
        assert!(requests[2]
            .history
            .iter()
            .any(|message| message.message_id == "user:next"));
        if rejected {
            let RunOutcome::Failed(RunFailure::Protocol(message)) = outcome else {
                panic!("expected terminal context overflow");
            };
            assert!(message.contains("instructions="));
            assert!(message.contains("transient_tail="));
            assert!(!message.contains("private"));
        } else {
            assert_eq!(outcome, RunOutcome::Completed);
        }
    }
}

#[tokio::test]
async fn unverified_database_usage_never_bypasses_full_projection_estimation() {
    for status in ["completed", "error", "cancelled"] {
        let (_directory, store) = fixtures::temp_store().await;
        let provider = fake_provider::FakeProvider::default();
        provider.push(response("past answer", 1));
        let seed = prepared(&store, "seed", &"x".repeat(400_000)).await;
        assert_eq!(
            execute(&store, &provider, seed).await.0,
            RunOutcome::Completed
        );
        store
            .start_llm_call(&NewLlmCall {
                call_id: "unverified-call".into(),
                run_id: "seed".into(),
                conversation_id: "conversation".into(),
                provider_call_index: 1,
                model_hash: "model".into(),
                provider_type: ProviderType::Plugin,
                provider_url: "plugin://test".into(),
                request_type: ProviderType::Plugin,
                request_url: "plugin://test".into(),
                model_id: "model".into(),
                display_name: "model".into(),
                reasoning_effort: None,
                fast: false,
                message_count: 1,
                tool_count: 0,
                detailed: false,
            })
            .await
            .unwrap();
        store
            .record_llm_usage(
                "unverified-call",
                Usage {
                    context_input_tokens: Some(1),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        store
            .finish_llm_call("unverified-call", status, None, 1, None, None)
            .await
            .unwrap();
        provider.push(response("durable summary", 1));
        provider.push(response("answer", 1));
        let next = prepared(&store, "next", "follow-up").await;
        assert_eq!(
            execute(&store, &provider, next).await,
            (RunOutcome::Completed, 1)
        );
        assert_eq!(provider.requests().len(), 3);
    }
}

#[tokio::test]
async fn stale_request_context_copies_trigger_one_compaction_reset() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    let body = "x".repeat(45_000);
    let context = |name: &str| {
        CanonicalMessage::text(
            format!("request-context:{name}"),
            Role::User,
            Origin::Prompt,
            body.clone(),
        )
    };

    provider.push(response("first answer", 1));
    let mut first = prepared(&store, "first", "hello").await;
    first.initial_messages.insert(0, context("rc1"));
    assert_eq!(
        execute(&store, &provider, first).await,
        (RunOutcome::Completed, 0)
    );

    provider.push(response("second answer", 1));
    let mut second = prepared(&store, "second", "again").await;
    second.initial_messages.insert(0, context("rc2"));
    assert_eq!(
        execute(&store, &provider, second).await,
        (RunOutcome::Completed, 0)
    );

    provider.push(response("durable summary", 1));
    provider.push(response("third answer", 1));
    let mut third = prepared(&store, "third", "now").await;
    third.initial_messages.insert(0, context("rc3"));
    let (outcome, compactions) = execute(&store, &provider, third).await;
    assert_eq!(outcome, RunOutcome::Completed);
    assert_eq!(compactions, 1);

    let requests = provider.requests();
    assert_eq!(requests.len(), 4);
    assert!(requests[2].prompt.tools.is_empty(), "compaction call");
    let retained = requests[3]
        .history
        .iter()
        .filter(|message| message.message_id.starts_with("request-context:"))
        .map(|message| message.message_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(retained, vec!["request-context:rc3"]);
}

#[tokio::test]
async fn failed_usage_is_reported_but_does_not_trigger_compaction_after_interruption() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    provider.push(response("past answer", 1));
    let seed = prepared(&store, "seed", "past input").await;
    assert_eq!(
        execute(&store, &provider, seed).await.0,
        RunOutcome::Completed
    );
    let failed_usage = Usage {
        input_tokens: Some(999_999),
        context_input_tokens: Some(999_999),
        ..Default::default()
    };
    provider.push_results(vec![
        Ok(ModelEvent::Start {
            model_call_id: "failed-call".into(),
        }),
        Ok(ModelEvent::Usage(failed_usage)),
        Err(cursor_server::Error::Provider(
            "503 Service Unavailable".into(),
        )),
    ]);
    provider.push(response("after interruption", 1));
    let prepared = prepared(&store, "failed-then-interrupted", "current input").await;
    let (port, mut session, handle) = run::channel(prepared.run_id.clone(), 32);
    let cancellation = handle.cancellation();
    let engine = RunEngine::new(store, Arc::new(provider.clone()));
    let task = tokio::spawn(async move { engine.run(prepared, port, cancellation).await });
    let mut reported_failed_usage = false;
    let mut interruption = None;
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), session.events.recv())
            .await
            .unwrap()
            .unwrap();
        match event {
            RunEvent::MessagesCommitted(committed) => committed.barrier.complete(Ok(())),
            RunEvent::AutoCompactionStarted => panic!("failed usage must not become an anchor"),
            RunEvent::Usage(usage) => reported_failed_usage |= usage == failed_usage,
            RunEvent::ModelAttemptFailed { .. } => {
                let handle = handle.clone();
                interruption = Some(tokio::spawn(async move {
                    handle
                        .break_messages(
                            "interrupt".into(),
                            vec![RuntimeEvent {
                                event_id: "interrupt".into(),
                                text: "continue with this input".into(),
                            }
                            .into_message()],
                        )
                        .await
                }));
            }
            RunEvent::Ended(outcome) => {
                assert_eq!(outcome, RunOutcome::Completed);
                break;
            }
            _ => {}
        }
    }
    assert_eq!(task.await.unwrap(), RunOutcome::Completed);
    assert_eq!(interruption.unwrap().await.unwrap(), CommandResult::Applied);
    assert!(reported_failed_usage);
    assert_eq!(provider.requests().len(), 3);
}
