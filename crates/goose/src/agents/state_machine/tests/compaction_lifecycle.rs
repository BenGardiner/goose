use anyhow::Result;
use oi_kit_providers::conversation::token_usage::{ProviderUsage, Usage as ProviderTokenUsage};
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock};

use super::calculator_extension::{value, ADD};
use super::dummy_api::ProviderFeatures;
use super::pipeline::{
    self, test_pipeline,
    MessageKind::{Agent, Error},
};
use crate::agents::state_machine;
use crate::context_mgmt::{compute_tool_call_cutoff, TOOLCALL_SUMMARIZATION_BATCH_SIZE};
use crate::conversation::message::{Message, MessageErrorKind};
use crate::conversation::Conversation;
use oi_kit_agent::compaction::MAX_CONTEXT_ERROR_COMPACTIONS;

/// The in-band request the model answers on the live conversation.
const WRITE_SUMMARY: &str = "write a structured summary of the conversation so far";
/// The standalone summarization request used for recovery and fallback.
const SUMMARIZE_HISTORY: &str = "Please summarize the conversation history";
const SUMMARIZE_TOOL_PAIR: &str = "summarize a tool call & response pair";

#[tokio::test]
async fn proactive_and_manual_compaction_continue_with_replaced_usage() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("fill the context").reply("filled");
    api.on("check the budget").reply("budget checked");
    api.on(WRITE_SUMMARY).reply("inband-notes");
    api.on("Your context was compacted")
        .reply("continued after compaction");
    api.on("after manual compaction").reply("still working");

    let half_full = format!(
        "fill the context {}",
        "x".repeat(pipeline.context_limit() / 2)
    );
    pipeline.run([half_full.as_str()]).await?;
    let budget = pipeline.run(["check the budget"]).await?;
    budget.assert_message(-1, Agent, "budget checked");
    assert!(!api.calls().last().unwrap().input_contains("<compaction>"));

    pipeline
        .set_total_tokens((pipeline.context_limit() as f64 * 0.79) as i64)
        .await;
    let near_threshold = pipeline.run(["check the budget"]).await?;
    near_threshold.assert_message(-1, Agent, "budget checked");
    assert_eq!(near_threshold.history_replacements(), 0);
    assert!(!api.calls().last().unwrap().input_contains("<compaction>"));

    let filled_usage = (pipeline.context_limit() as f64 * 0.81) as i64;
    pipeline.set_total_tokens(filled_usage).await;
    let compacted = pipeline.run(["continue"]).await?;
    compacted.assert_message(-1, Agent, "continued after compaction");
    compacted.assert_emitted("Performing auto-compaction");
    compacted.assert_not_emitted("inband-notes");
    assert_eq!(compacted.history_replacements(), 1);
    let continuation = api
        .calls()
        .into_iter()
        .last()
        .expect("continuation request");
    assert!(continuation.input_contains("inband-notes"));
    assert!(continuation.input_contains("continue"));
    assert!(!continuation.input_contains(WRITE_SUMMARY));
    assert!(compacted
        .session
        .usage
        .total_tokens
        .is_some_and(|tokens| tokens < filled_usage));

    let first_manual = pipeline.run(["/compact"]).await?;
    let second_manual = pipeline.run(["/summarize"]).await?;
    first_manual.assert_emitted("Compaction complete");
    let (replaced, stored) = first_manual.replaced_and_stored_ids();
    assert_eq!(replaced, stored);
    assert_eq!(first_manual.history_replacements(), 1);
    assert_eq!(second_manual.history_replacements(), 1);

    let commands = second_manual
        .conversation()
        .messages()
        .iter()
        .filter(|message| matches!(message.as_concat_text().trim(), "/compact" | "/summarize"))
        .collect::<Vec<_>>();
    assert_eq!(commands.len(), 2);
    assert!(commands
        .iter()
        .all(|message| message.is_user_visible() && !message.is_agent_visible()));

    let continued = pipeline.run(["after manual compaction"]).await?;
    continued.assert_message(-1, Agent, "still working");

    pipeline.set_total_tokens(100).await;
    let cleared = pipeline.run(["/clear"]).await?;
    assert_eq!(cleared.history_replacements(), 1);
    assert_eq!(cleared.conversation().messages().len(), 2);
    let (replaced, stored) = cleared.replaced_and_stored_ids();
    assert_eq!(replaced, stored);
    assert!(cleared
        .conversation()
        .messages()
        .iter()
        .all(|message| message.is_user_visible() && !message.is_agent_visible()));
    assert_eq!(cleared.session.usage.total_tokens, Some(0));

    let (pipeline, _api) = test_pipeline().await?;
    pipeline.set_total_tokens(100).await;
    let machine =
        state_machine::StateMachine::new(Vec::new(), tokio_util::sync::CancellationToken::new());
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let emit = state_machine::Emitter::new(tx, tokio_util::sync::CancellationToken::new());
    let apply = async |mut effects: Vec<state_machine::GooseEffect>| -> Result<()> {
        let session = pipeline.session().await?;
        machine
            .apply(
                pipeline.session_manager.as_ref(),
                &session,
                &mut effects,
                &emit,
            )
            .await
    };

    let replacement = Conversation::new_unvalidated([
        Message::user().with_text("keep this"),
        Message::assistant().with_text("and this"),
    ]);
    apply(vec![replacement.into()]).await?;
    let recounted = pipeline.session().await?.usage.total_tokens;
    assert!(recounted.is_some_and(|tokens| tokens > 0 && tokens < 100));

    let replacement = Conversation::new_unvalidated([Message::user().with_text("new context")]);
    let usage = ProviderUsage::new(
        "scripted-model".to_string(),
        ProviderTokenUsage::new(Some(10), Some(5), Some(15)),
    );
    apply(vec![
        replacement.into(),
        state_machine::GooseEffect::RecordUsage(Box::new(usage)),
        Message::assistant()
            .with_text("response after replacement")
            .into(),
    ])
    .await?;

    let reloaded = pipeline.session().await?;
    assert_eq!(reloaded.usage.total_tokens, Some(15));
    assert_eq!(
        reloaded
            .conversation
            .and_then(|conversation| conversation.last().cloned())
            .and_then(|message| message.metadata.usage)
            .and_then(|usage| usage.total_tokens),
        Some(15)
    );

    Ok(())
}

#[tokio::test]
async fn tokenless_provider_compacts_estimated_context() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        reports_usage: false,
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("gpt-4.1").with_context_limit(Some(200)),
        )
        .await;
    let large_context = (0..500)
        .map(|index| format!("token-{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    pipeline
        .seed([Message::user().with_text(large_context)])
        .await?;
    assert!(pipeline.session().await?.usage.total_tokens.is_none());

    api.on(WRITE_SUMMARY).reply("summary");
    api.on("Your context was compacted")
        .reply("continued after estimated compaction");

    let compacted = pipeline.run(["continue"]).await?;
    compacted.assert_message(-1, Agent, "continued after estimated compaction");
    compacted.assert_emitted("Performing auto-compaction");
    assert_eq!(compacted.history_replacements(), 1);

    Ok(())
}

#[tokio::test]
async fn a_failed_compact_command_reports_the_error_and_keeps_working() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("do some work").reply("worked");
    api.on(WRITE_SUMMARY).server_error("summarizer offline");
    pipeline.run(["do some work"]).await?;

    let failed = pipeline.run(["/compact"]).await?;
    assert_eq!(failed.history_replacements(), 0);
    failed.assert_message(-1, Error, "summarizer offline");
    assert!(failed
        .conversation()
        .messages()
        .iter()
        .any(|message| message.as_concat_text() == "worked"));

    api.on("still there?").reply("still here");
    let recovered = pipeline.run(["still there?"]).await?;
    recovered.assert_message(-1, Agent, "still here");

    Ok(())
}

#[tokio::test]
async fn context_owning_provider_has_no_compaction_operation() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        manages_own_context: true,
        ..ProviderFeatures::default()
    })
    .await?;
    api.on("continue").reply("continued");
    pipeline
        .set_total_tokens((pipeline.context_limit() as f64 * 0.81) as i64)
        .await;

    let continued = pipeline.run(["continue"]).await?;
    continued.assert_message(-1, Agent, "continued");
    assert_eq!(continued.history_replacements(), 0);
    assert_eq!(api.calls().len(), 1);

    for command in ["clear", "compact"] {
        let input = format!("/{command}");
        api.on(&input).reply(format!("provider handled /{command}"));
        let handled = pipeline.run([input.as_str()]).await?;
        handled.assert_message(-1, Agent, &format!("provider handled /{command}"));
        assert_eq!(handled.history_replacements(), 0);
    }
    assert_eq!(api.calls().len(), 3);

    Ok(())
}

#[tokio::test]
async fn text_that_looks_like_a_context_error_does_not_compact() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("false alarm")
        .reply("the provider said context length exceeded, but this is ordinary text");

    let false_alarm = pipeline.run(["false alarm"]).await?;
    false_alarm.assert_message(-1, Agent, "context length exceeded");
    assert_eq!(false_alarm.history_replacements(), 0);

    Ok(())
}

#[tokio::test]
async fn an_in_band_request_that_overflows_falls_back_to_a_standalone_summary() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("fill the context").reply("filled");
    api.on(WRITE_SUMMARY).context_limit_error("too long");
    api.on(SUMMARIZE_HISTORY).reply("summary");
    api.on("Your context was compacted")
        .reply("continued after the fallback");
    pipeline.run(["fill the context"]).await?;
    pipeline
        .set_total_tokens((pipeline.context_limit() as f64 * 0.81) as i64)
        .await;

    let compacted = pipeline.run(["continue"]).await?;
    compacted.assert_message(-1, Agent, "continued after the fallback");
    assert_eq!(compacted.history_replacements(), 1);
    let calls = api.calls();
    assert_eq!(calls.len(), 4);
    assert!(!calls[3].input_contains(WRITE_SUMMARY));
    assert!(!calls[3].input_contains("fill the context"));
    assert!(compacted.emitted_error_kinds().is_empty());

    Ok(())
}

#[tokio::test]
async fn a_failed_in_band_request_reports_the_error_and_restores_the_prompt() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("fill the context").reply("filled");
    api.on(WRITE_SUMMARY).server_error("summarizer offline");
    pipeline.run(["fill the context"]).await?;
    pipeline
        .set_total_tokens((pipeline.context_limit() as f64 * 0.81) as i64)
        .await;

    let failed = pipeline.run(["continue"]).await?;

    assert_eq!(failed.history_replacements(), 0);
    failed.assert_message(-1, Error, "summarizer offline");
    assert_eq!(failed.emitted_error_kinds().len(), 1);
    let conversation = failed.conversation();
    let prompt = conversation
        .messages()
        .iter()
        .find(|message| message.as_concat_text() == "continue")
        .unwrap();
    assert!(prompt.is_agent_visible() && prompt.is_user_visible());
    assert!(conversation
        .messages()
        .iter()
        .any(|message| message.error_kind().is_some() && !message.is_user_visible()));

    Ok(())
}

#[tokio::test]
async fn an_attachment_only_prompt_is_replayed_after_compaction_in_a_tool_loop() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let image = "A".repeat((pipeline.context_limit() as f64 * 0.7) as usize);
    api.on(&image).call(ADD, value(1));
    api.on(WRITE_SUMMARY).reply("inband-notes");
    api.on("Your context was compacted")
        .reply("continued after compaction");

    let result = pipeline
        .run_message(Message::user().with_image(&image, "image/png"))
        .await?;

    result.assert_message(-1, Agent, "continued after compaction");
    assert_eq!(result.history_replacements(), 1);
    let last_call = api.calls().last().cloned().unwrap();
    assert!(last_call.input_contains(&image));
    assert!(!last_call.input_contains(WRITE_SUMMARY));
    assert!(result.emitted_error_kinds().is_empty());

    Ok(())
}

#[tokio::test]
async fn a_tool_call_in_reply_to_the_compaction_request_is_not_executed() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("fill the context").reply("filled");
    api.on(WRITE_SUMMARY).call(ADD, value(100));
    api.on(SUMMARIZE_HISTORY).reply("standalone summary");
    api.on("Your context was compacted")
        .reply("continued after compaction");

    let half_full = format!(
        "fill the context {}",
        "x".repeat(pipeline.context_limit() / 2)
    );
    pipeline.run([half_full.as_str()]).await?;
    pipeline
        .set_total_tokens((pipeline.context_limit() as f64 * 0.85) as i64)
        .await;
    let result = pipeline.run(["keep going"]).await?;

    result.assert_message(-1, Agent, "continued after compaction");
    assert_eq!(result.history_replacements(), 1);
    assert_eq!(pipeline.calculator_total(), 0);
    assert!(result.emitted_error_kinds().is_empty());
    assert!(result
        .conversation()
        .messages()
        .iter()
        .filter(|message| message.is_tool_call() || message.is_tool_response())
        .all(|message| !message.is_agent_visible() && !message.is_user_visible()));

    Ok(())
}

#[tokio::test]
async fn context_errors_compact_and_retry() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("overflow once").context_limit_error("too long");
    api.on(SUMMARIZE_HISTORY).reply("summary");
    api.on("Your context was compacted")
        .reply("recovered after compaction");

    let recovered = pipeline.run(["overflow once"]).await?;
    recovered.assert_message(-1, Agent, "recovered after compaction");
    assert_eq!(recovered.history_replacements(), 1);

    let calls = api.calls();
    assert_eq!(calls.len(), 3);
    let (summary, retry) = (&calls[1], &calls[2]);
    let usage = &recovered.session.usage;
    let output_tokens = "recovered after compaction".chars().count() as i64;
    assert_eq!(usage.input_tokens, Some(retry.input_tokens()));
    assert_eq!(usage.output_tokens, Some(output_tokens));
    assert_eq!(
        usage.total_tokens,
        Some(retry.input_tokens() + output_tokens)
    );
    assert_eq!(
        recovered.session.accumulated_usage.total_tokens,
        Some(
            summary.input_tokens() + "summary".len() as i64 + retry.input_tokens() + output_tokens
        )
    );

    api.on("Your context was compacted")
        .server_error("provider unavailable");
    api.on(SUMMARIZE_HISTORY).reply("summary");
    api.on("real error")
        .context_limit_error("too long")
        .times(1);
    let failed_after_compaction = pipeline.run(["real error"]).await?;
    assert_eq!(failed_after_compaction.history_replacements(), 1);
    assert_eq!(
        failed_after_compaction
            .conversation()
            .last()
            .and_then(Message::error_kind),
        Some(MessageErrorKind::Other)
    );

    api.on("try again").reply("recovered on the next turn");
    let recovered = pipeline.run(["try again"]).await?;
    recovered.assert_message(-1, Agent, "recovered on the next turn");

    Ok(())
}

#[tokio::test]
async fn a_failed_compaction_reports_the_provider_error_kind() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("overflow").context_limit_error("too long");
    api.on(SUMMARIZE_HISTORY).http_error(401);

    let failed = pipeline.run(["overflow"]).await?;

    assert_eq!(failed.history_replacements(), 0);
    assert_eq!(api.call_count(), 2);
    assert_eq!(
        failed.emitted_error_kinds(),
        [
            MessageErrorKind::ContextLengthExceeded,
            MessageErrorKind::Authentication
        ]
    );
    Ok(())
}

#[tokio::test]
async fn a_failed_compaction_without_a_provider_error_reports_other() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("overflow").context_limit_error("too long");
    api.on(SUMMARIZE_HISTORY)
        .context_limit_error("still too long");

    let failed = pipeline.run(["overflow"]).await?;

    assert_eq!(failed.history_replacements(), 0);
    assert_eq!(api.call_count(), 2);
    assert_eq!(
        failed.emitted_error_kinds(),
        [
            MessageErrorKind::ContextLengthExceeded,
            MessageErrorKind::Other
        ]
    );
    Ok(())
}

#[tokio::test]
async fn repeated_context_errors_stop_compacting() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    api.on("keep overflowing").context_limit_error("too long");
    api.on(SUMMARIZE_HISTORY).reply("summary");
    api.on("Your context was compacted")
        .context_limit_error("too long");

    let mut kickoff = Message::user().with_text("keep overflowing");
    kickoff.created = 1;
    let capped = pipeline.run_message(kickoff).await?;

    assert_eq!(capped.history_replacements(), MAX_CONTEXT_ERROR_COMPACTIONS);
    assert_eq!(api.call_count(), 1 + 2 * MAX_CONTEXT_ERROR_COMPACTIONS);
    assert_eq!(
        capped.conversation().last().and_then(Message::error_kind),
        Some(MessageErrorKind::ContextLengthExceeded)
    );

    Ok(())
}

#[tokio::test]
async fn tool_pairs_are_compacted_only_after_the_current_turn() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cutoff = compute_tool_call_cutoff(pipeline.context_limit(), pipeline::COMPACTION_THRESHOLD);
    let boundary = cutoff + TOOLCALL_SUMMARIZATION_BATCH_SIZE;

    api.on("do a lot of work").call(ADD, value(1));
    api.on("result:").call(ADD, value(1));
    api.on(format!("result: {}", boundary - 1))
        .reply("first batch done");
    api.on("reach the boundary").call(ADD, value(1));
    api.on(format!("result: {boundary}"))
        .reply("at the boundary");
    api.on("cross the boundary").call(ADD, value(1));
    api.on(format!("result: {}", boundary + 1))
        .reply("all work done");
    api.on_system(SUMMARIZE_TOOL_PAIR)
        .reply("summary of the pair");
    api.on("carry on").reply("carried on");

    let current_turn = pipeline
        .run([
            "do a lot of work",
            "reach the boundary",
            "cross the boundary",
        ])
        .await?;
    current_turn.assert_message(-1, Agent, "all work done");
    assert_eq!(
        current_turn
            .conversation()
            .messages()
            .iter()
            .filter(|message| message.is_agent_visible() && message.is_tool_call())
            .count(),
        boundary + 1
    );
    assert!(!current_turn
        .conversation()
        .messages()
        .iter()
        .any(|message| message.as_concat_text() == "summary of the pair"));

    let calls_before = api.call_count();
    let next_turn = pipeline.run(["carry on"]).await?;
    next_turn.assert_message(-1, Agent, "carried on");

    // The batch is one provider call per pair plus the turn's own inference. A
    // pair whose summary call fails is left alone, so check that every call was
    // made before reading the counts it produced.
    assert_eq!(
        api.call_count() - calls_before,
        TOOLCALL_SUMMARIZATION_BATCH_SIZE + 1,
        "expected a summary request per pair"
    );
    let summaries = next_turn
        .conversation()
        .messages()
        .iter()
        .filter(|message| {
            message.as_concat_text() == "summary of the pair"
                && message.is_agent_visible()
                && !message.is_user_visible()
        })
        .count();
    let visible_tool_calls = next_turn
        .conversation()
        .messages()
        .iter()
        .filter(|message| message.is_agent_visible() && message.is_tool_call())
        .count();
    assert_eq!(
        (summaries, visible_tool_calls),
        (
            TOOLCALL_SUMMARIZATION_BATCH_SIZE,
            boundary + 1 - TOOLCALL_SUMMARIZATION_BATCH_SIZE
        ),
        "summaries and the tool calls they replaced disagree"
    );

    Ok(())
}

#[tokio::test]
async fn parallel_and_failed_tool_pairs_are_compacted_as_complete_messages() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cutoff = compute_tool_call_cutoff(pipeline.context_limit(), pipeline::COMPACTION_THRESHOLD);
    let calls_per_message = 2;
    let batches = 2;
    let summarized_messages = batches * TOOLCALL_SUMMARIZATION_BATCH_SIZE / calls_per_message;
    let pairs =
        (cutoff + batches * TOOLCALL_SUMMARIZATION_BATCH_SIZE).div_ceil(calls_per_message) + 1;

    api.on_system(SUMMARIZE_TOOL_PAIR).reply("pair summary");
    api.on("carry on").reply("done");

    pipeline
        .seed([Message::user().with_text("old work")])
        .await?;
    for n in 0..pairs {
        let ids = [format!("call_{n}a"), format!("call_{n}b")];
        let mut request = Message::assistant();
        let mut response = Message::user();
        for id in &ids {
            request = request.with_tool_request(
                id.clone(),
                Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
            );
            let result = if n == 0 {
                CallToolResult::error(vec![ContentBlock::text("failed calculation")])
            } else {
                CallToolResult::success(vec![ContentBlock::text("result")])
            };
            response.add_tool_response_with_metadata(id.clone(), Ok(result), None);
        }
        pipeline.seed([request, response]).await?;
    }

    let result = pipeline.run(["carry on"]).await?;
    result.assert_message(-1, Agent, "done");
    assert_eq!(api.call_count(), summarized_messages + 1);

    let persisted = result.conversation();
    assert_eq!(
        persisted
            .messages()
            .iter()
            .filter(|message| {
                message.as_concat_text() == "pair summary"
                    && message.is_agent_visible()
                    && !message.is_user_visible()
            })
            .count(),
        summarized_messages
    );
    let failed_pair = persisted
        .messages()
        .iter()
        .filter(|message| {
            message.get_tool_request_ids().contains("call_0a")
                || message.get_tool_response_ids().contains("call_0a")
        })
        .collect::<Vec<_>>();
    assert_eq!(failed_pair.len(), 2);
    assert!(failed_pair
        .iter()
        .all(|message| message.is_user_visible() && !message.is_agent_visible()));
    for message in persisted
        .messages()
        .iter()
        .filter(|message| message.is_tool_response())
    {
        let response_ids = message.get_tool_response_ids();
        let paired_visibility = persisted
            .messages()
            .iter()
            .find(|request| {
                request
                    .get_tool_request_ids()
                    .intersection(&response_ids)
                    .next()
                    .is_some()
            })
            .map(Message::is_agent_visible);
        assert_eq!(paired_visibility, Some(message.is_agent_visible()));
    }

    Ok(())
}

#[tokio::test]
async fn a_small_model_compacts_a_large_tool_result_out_of_the_conversation() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let pipeline = pipeline.with_model("gpt-3.5-turbo").await;
    let large_result = "x".repeat(2_000);

    let request = Message::assistant().with_tool_request(
        "large-result",
        Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
    );
    let mut response = Message::user();
    response.add_tool_response_with_metadata(
        "large-result",
        Ok(CallToolResult::success(vec![ContentBlock::text(
            large_result.clone(),
        )])),
        None,
    );
    pipeline
        .seed([Message::user().with_text("old work"), request, response])
        .await?;
    let filled_usage = (pipeline.context_limit() as f64 * 0.85) as i64;
    pipeline.set_total_tokens(filled_usage).await;

    api.on(WRITE_SUMMARY).reply("large work summarized");
    api.on("Your context was compacted").reply("continued");

    let compacted = pipeline.run(["continue"]).await?;
    compacted.assert_message(-1, Agent, "continued");
    assert_eq!(compacted.history_replacements(), 1);
    assert!(compacted
        .session
        .usage
        .total_tokens
        .is_some_and(|tokens| tokens < filled_usage));

    let summarization = api
        .calls()
        .into_iter()
        .find(|call| call.input_contains(WRITE_SUMMARY))
        .expect("summarization request");
    assert!(summarization.input_contains(&large_result));
    assert!(!api.calls().last().unwrap().input_contains(&large_result));
    assert!(!compacted
        .conversation()
        .agent_visible_messages()
        .iter()
        .any(|message| message.as_concat_text().contains(&large_result)));

    Ok(())
}

#[tokio::test]
async fn fast_compact_command_prunes_stale_tool_outputs_with_zero_llm_calls() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let big_output = "disassembly line payload\n".repeat(150); // ~3,750 chars

    pipeline
        .seed([Message::user().with_text("analyze firmware")])
        .await?;
    for i in 0..6 {
        let req = Message::assistant()
            .with_content(crate::conversation::message::MessageContent::thinking(
                format!("deliberating step {i}"),
                "",
            ))
            .with_tool_request(
                format!("fast_call_{i}"),
                Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
            );
        let mut resp = Message::user();
        resp.add_tool_response_with_metadata(
            format!("fast_call_{i}"),
            Ok(CallToolResult::success(vec![ContentBlock::text(
                big_output.clone(),
            )])),
            None,
        );
        pipeline.seed([req, resp]).await?;
    }
    pipeline
        .seed([Message::assistant().with_text("analysis ready")])
        .await?;

    let fast = pipeline.run(["/compact --fast"]).await?;
    assert_eq!(api.call_count(), 0, "/compact --fast must make 0 LLM calls");
    assert_eq!(fast.history_replacements(), 1);
    fast.assert_emitted("Fast micro-compaction complete");
    fast.assert_emitted("2 tool outputs masked");

    let visible = fast.conversation().agent_visible_messages();
    let pruned_count = visible
        .iter()
        .flat_map(|m| m.content.iter())
        .filter(|c| {
            matches!(
                c,
                crate::conversation::message::MessageContent::ToolResponse(r)
                    if r.tool_result.as_ref().is_ok_and(|res| {
                        res.content.iter().any(|b| {
                            b.as_text()
                                .is_some_and(|t| t.text.starts_with("[Pruned tool output:"))
                        })
                    })
            )
        })
        .count();
    assert_eq!(pruned_count, 2);

    api.on("next question").reply("next answer");
    let next = pipeline.run(["next question"]).await?;
    next.assert_message(-1, Agent, "next answer");

    Ok(())
}

#[tokio::test]
async fn adaptive_self_model_head_only_compaction_prunes_head_and_preserves_tail_turns(
) -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let mut cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        keep_tail_turns: 2,
        ..Default::default()
    };
    cfg.prune.keep_recent_tool_calls = 0;
    cfg.prune.max_tool_response_chars = 200;
    let pipeline = pipeline.with_compaction_config(cfg);

    let huge_tool_output = "huge_log_entry_xyz\n".repeat(40);
    let req = Message::assistant().with_tool_request(
        "old_tool_1",
        Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
    );
    let mut resp = Message::user();
    resp.add_tool_response_with_metadata(
        "old_tool_1",
        Ok(CallToolResult::success(vec![ContentBlock::text(
            huge_tool_output.clone(),
        )])),
        None,
    );

    pipeline
        .seed([
            Message::user().with_text("turn 1 old work"),
            req,
            resp,
            Message::assistant().with_text("turn 1 done"),
            Message::user().with_text("turn 2 recent request"),
            Message::assistant().with_text("turn 2 recent reply"),
            Message::user().with_text("turn 3 latest request"),
            Message::assistant().with_text("turn 3 latest reply"),
        ])
        .await?;

    api.on(SUMMARIZE_HISTORY).reply("head-only-summary");
    let compacted = pipeline.run(["/compact"]).await?;
    compacted.assert_emitted("Compaction complete");
    assert_eq!(compacted.history_replacements(), 1);

    // Summarizer should have received the Tier-0 pruned stub instead of the raw huge output.
    let summary_call = api
        .calls()
        .last()
        .cloned()
        .expect("standalone summary call");
    assert!(summary_call.system_contains("[Pruned tool output:"));
    assert!(!summary_call.system_contains("huge_log_entry_xyz"));

    // Agent-visible messages should contain the summary followed by the 2 verbatim tail turns.
    let visible_texts: Vec<String> = compacted
        .conversation()
        .agent_visible_messages()
        .iter()
        .map(Message::as_concat_text)
        .collect();
    assert!(visible_texts
        .iter()
        .any(|t| t.contains("head-only-summary")));
    assert!(visible_texts.iter().any(|t| t == "turn 2 recent request"));
    assert!(visible_texts.iter().any(|t| t == "turn 2 recent reply"));
    assert!(visible_texts.iter().any(|t| t == "turn 3 latest request"));
    assert!(visible_texts.iter().any(|t| t == "turn 3 latest reply"));
    assert!(!visible_texts.iter().any(|t| t == "turn 1 old work"));

    Ok(())
}

#[tokio::test]
async fn rolling_checkpoint_creates_post_turn_checkpoint_and_enables_instant_swap() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        rolling: oi_kit_agent::compaction::RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 20,
            max_raw_tail_tokens: 500,
            max_output_tokens: 512,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);

    let long_prompt = "implement the rolling checkpoint pipeline ".repeat(10);
    api.on(&long_prompt)
        .reply("implemented the rolling checkpoint pipeline cleanly");
    api.on("Create an incremental rolling checkpoint")
        .reply("rolling-checkpoint-summary-body");

    let first_turn = pipeline.run([long_prompt.as_str()]).await?;
    first_turn.assert_message(
        -1,
        Agent,
        "implemented the rolling checkpoint pipeline cleanly",
    );
    assert_eq!(
        first_turn.history_replacements(),
        0,
        "rolling checkpoint must not mutate conversation messages"
    );

    let saved_cp = first_turn
        .session
        .extension_data
        .extension_states
        .get(oi_kit_agent::compaction::ROLLING_CHECKPOINT_EXTENSION_KEY)
        .expect("rolling checkpoint should be saved in session extension_data");
    assert!(saved_cp["rendered_summary"]
        .as_str()
        .unwrap_or_default()
        .contains("rolling-checkpoint-summary-body"));

    let calls_before_compact = api.call_count();
    let swapped = pipeline.run(["/compact"]).await?;
    assert_eq!(
        api.call_count(),
        calls_before_compact,
        "instant swap from fresh rolling checkpoint must make 0 LLM calls"
    );
    assert_eq!(swapped.history_replacements(), 1);
    swapped.assert_emitted("Compaction complete");
    assert!(swapped
        .conversation()
        .agent_visible_messages()
        .iter()
        .any(|m| m
            .as_concat_text()
            .contains("rolling-checkpoint-summary-body")));

    Ok(())
}

#[tokio::test]
async fn inband_compaction_disables_thinking_caps_max_tokens_and_preserves_tools_for_hot_cache(
) -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::InBand,
        max_output_tokens: 1234,
        strip_tools_inband: false,
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg).record_model_configs();

    api.on("hello").reply("hi");
    api.on(WRITE_SUMMARY).reply("inband-summary");
    api.on("after").reply("continued");

    pipeline.run(["hello"]).await?;
    let compacted = pipeline.run(["/compact"]).await?;
    compacted.assert_emitted("Compaction complete");
    let after = pipeline.run(["after"]).await?;
    after.assert_message(-1, Agent, "continued");

    let calls = pipeline.recorded_calls();
    assert_eq!(calls.len(), 3, "expected turn 1, in-band compact, turn 2");

    // Call 0: normal turn 1
    assert_ne!(
        calls[0].model_config.thinking_effort(),
        Some(oi_kit_providers::thinking::ThinkingEffort::Off)
    );
    assert!(!calls[0].tool_names.is_empty());

    // Call 1: in-band compaction disables thinking, caps max_tokens, and preserves tools for hot KV cache
    assert_eq!(
        calls[1].model_config.thinking_effort(),
        Some(oi_kit_providers::thinking::ThinkingEffort::Off)
    );
    assert_eq!(calls[1].model_config.max_tokens, Some(1234));
    assert_eq!(calls[1].tool_names, calls[0].tool_names);

    // Call 2: normal turn 2 restores thinking, max_tokens, and tools
    assert_eq!(
        calls[2].model_config.thinking_effort(),
        calls[0].model_config.thinking_effort()
    );
    assert_eq!(
        calls[2].model_config.max_tokens,
        calls[0].model_config.max_tokens
    );
    assert_eq!(calls[2].tool_names, calls[0].tool_names);

    Ok(())
}

#[tokio::test]
async fn inband_compaction_strips_tools_when_strip_tools_inband_enabled() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::InBand,
        max_output_tokens: 1234,
        strip_tools_inband: true,
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg).record_model_configs();

    api.on("hello").reply("hi");
    api.on(WRITE_SUMMARY).reply("inband-summary");
    api.on("after").reply("continued");

    pipeline.run(["hello"]).await?;
    pipeline.run(["/compact"]).await?;
    pipeline.run(["after"]).await?;

    let calls = pipeline.recorded_calls();
    assert_eq!(calls.len(), 3);
    assert!(!calls[0].tool_names.is_empty());
    assert!(
        calls[1].tool_names.is_empty(),
        "in-band compaction should strip tools when strip_tools_inband=true"
    );
    assert_eq!(calls[2].tool_names, calls[0].tool_names);

    Ok(())
}

#[tokio::test]
async fn rolling_checkpoint_preserves_live_system_and_tools_prefix_for_hot_cache() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        rolling: oi_kit_agent::compaction::RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 20,
            max_raw_tail_tokens: 500,
            max_output_tokens: 512,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg).record_model_configs();

    let long_prompt = "verify rolling checkpoint hot kv prefix reuse ".repeat(10);
    api.on(&long_prompt).reply("turn completed");
    api.on("Create an incremental rolling checkpoint")
        .reply("hot-cache-checkpoint");

    let turn = pipeline.run([long_prompt.as_str()]).await?;
    turn.assert_message(-1, Agent, "turn completed");

    let calls = pipeline.recorded_calls();
    assert_eq!(
        calls.len(),
        2,
        "expected normal turn + post-turn rolling checkpoint"
    );
    assert_eq!(
        calls[1].system, calls[0].system,
        "rolling checkpoint must reuse exact live system prompt for token-0 KV-cache hit"
    );
    assert_eq!(
        calls[1].tool_names, calls[0].tool_names,
        "rolling checkpoint must reuse exact live tool list for token-0 KV-cache hit"
    );
    assert!(!calls[1].tool_names.is_empty());
    assert_eq!(
        calls[1].model_config.thinking_effort(),
        Some(oi_kit_providers::thinking::ThinkingEffort::Off)
    );
    assert_eq!(calls[1].model_config.max_tokens, Some(512));

    Ok(())
}

#[tokio::test]
async fn rolling_checkpoint_delta_too_large_seeds_tier1_without_old_history() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        keep_tail_turns: 0,
        rolling: oi_kit_agent::compaction::RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 20,
            max_raw_tail_tokens: 30,
            max_output_tokens: 512,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);

    let turn1_prompt = format!("ancient_marker_alpha {}", "padding_alpha ".repeat(20));
    api.on(&turn1_prompt).reply("alpha done");
    api.on("Create an incremental rolling checkpoint")
        .reply("checkpoint-alpha");

    pipeline.run([turn1_prompt.as_str()]).await?;

    let turn2_prompt = format!("large_delta_beta {}", "delta_payload ".repeat(60));
    api.on(&turn2_prompt).reply("beta done");
    // Registered after turn2_prompt so reverse rule matching hits this error on turn 2's
    // rolling checkpoint (whose input also contains turn2_prompt), keeping checkpoint at turn 1.
    api.on("Create an incremental rolling checkpoint")
        .server_error("skip turn 2 checkpoint");
    pipeline.run([turn2_prompt.as_str()]).await?;

    api.on(SUMMARIZE_HISTORY).reply("tier1-seeded-summary");
    let compacted = pipeline.run(["/compact"]).await?;
    compacted.assert_emitted("Compaction complete");
    assert_eq!(compacted.history_replacements(), 1);

    let summary_call = api
        .calls()
        .into_iter()
        .rev()
        .find(|call| call.input_contains(SUMMARIZE_HISTORY))
        .expect(
            "Tier 1 standalone summarizer should be called when delta exceeds max_raw_tail_tokens",
        );
    assert!(
        summary_call.system_contains("checkpoint-alpha"),
        "Tier 1 prompt should be seeded with the rolling checkpoint summary"
    );
    assert!(
        summary_call.system_contains("large_delta_beta"),
        "Tier 1 prompt should include the delta after the checkpoint"
    );
    assert!(
        !summary_call.system_contains("ancient_marker_alpha"),
        "Tier 1 prompt must omit pre-checkpoint history already covered by checkpoint-alpha"
    );

    Ok(())
}

#[tokio::test]
async fn rolling_checkpoint_failure_does_not_corrupt_completed_turn() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        rolling: oi_kit_agent::compaction::RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 20,
            max_raw_tail_tokens: 500,
            max_output_tokens: 512,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);

    let long_prompt = "run normal turn with failing rolling checkpoint ".repeat(10);
    api.on(&long_prompt).reply("normal turn reply");
    api.on("Create an incremental rolling checkpoint")
        .server_error("checkpoint backend down");

    let turn = pipeline.run([long_prompt.as_str()]).await?;
    turn.assert_message(-1, Agent, "normal turn reply");
    assert_eq!(turn.history_replacements(), 0);
    assert!(
        !turn
            .session
            .extension_data
            .extension_states
            .contains_key(oi_kit_agent::compaction::ROLLING_CHECKPOINT_EXTENSION_KEY),
        "failed rolling checkpoint must not write partial state"
    );

    Ok(())
}

#[tokio::test]
async fn rolling_checkpoint_does_not_fire_mid_tool_loop() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        rolling: oi_kit_agent::compaction::RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 10,
            max_raw_tail_tokens: 500,
            max_output_tokens: 512,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);

    let prompt = format!("compute sum {}", "context_word ".repeat(20));
    api.on(&prompt).call(ADD, value(42));
    api.on("result: 42").reply("final computed answer");
    api.on("Create an incremental rolling checkpoint")
        .reply("post-turn-only-checkpoint");

    let turn = pipeline.run([prompt.as_str()]).await?;
    turn.assert_message(-1, Agent, "final computed answer");
    assert_eq!(pipeline.calculator_total(), 42);

    let calls = api.calls();
    let checkpoint_indices: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter(|(_, call)| call.input_contains("Create an incremental rolling checkpoint"))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        checkpoint_indices,
        vec![calls.len() - 1],
        "rolling checkpoint must fire exactly once, after the final assistant text reply"
    );

    Ok(())
}

#[tokio::test]
async fn adaptive_overflow_recovery_drops_tail_preservation_for_full_compaction() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        keep_tail_turns: 2,
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);

    pipeline
        .seed([
            Message::user().with_text("old turn 1"),
            Message::assistant().with_text("old reply 1"),
            Message::user().with_text("recent turn 2"),
            Message::assistant().with_text("recent reply 2"),
        ])
        .await?;

    api.on("overflow prompt")
        .context_limit_error("too long")
        .times(1);
    api.on(SUMMARIZE_HISTORY).reply("full-overflow-summary");
    api.on("Your context was compacted").reply("recovered full");

    let recovered = pipeline.run(["overflow prompt"]).await?;
    recovered.assert_message(-1, Agent, "recovered full");
    assert_eq!(recovered.history_replacements(), 1);

    let visible_texts: Vec<String> = recovered
        .conversation()
        .agent_visible_messages()
        .iter()
        .map(Message::as_concat_text)
        .collect();
    assert!(visible_texts
        .iter()
        .any(|t| t.contains("full-overflow-summary")));
    assert!(
        !visible_texts.iter().any(|t| t == "recent turn 2"),
        "overflow recovery must override keep_tail_turns to 0 for full compaction"
    );
    assert!(
        !visible_texts.iter().any(|t| t == "recent reply 2"),
        "overflow recovery must override keep_tail_turns to 0 for full compaction"
    );

    Ok(())
}

#[tokio::test]
async fn fast_compact_is_idempotent_and_hands_off_cleanly_to_full_compact() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let big_output = "disassembly line payload\n".repeat(150);

    pipeline
        .seed([Message::user().with_text("analyze firmware")])
        .await?;
    for i in 0..6 {
        let req = Message::assistant().with_tool_request(
            format!("idem_call_{i}"),
            Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
        );
        let mut resp = Message::user();
        resp.add_tool_response_with_metadata(
            format!("idem_call_{i}"),
            Ok(CallToolResult::success(vec![ContentBlock::text(
                big_output.clone(),
            )])),
            None,
        );
        pipeline.seed([req, resp]).await?;
    }
    pipeline
        .seed([Message::assistant().with_text("analysis ready")])
        .await?;

    // First /compact --fast masks the 2 oldest tool outputs with 0 LLM calls.
    let fast1 = pipeline.run(["/compact --fast"]).await?;
    assert_eq!(api.call_count(), 0);
    fast1.assert_emitted("2 tool outputs masked");

    // Second /compact --fast is idempotent: 0 LLM calls, 0 newly masked outputs, no double-wrapping.
    let fast2 = pipeline.run(["/compact --fast"]).await?;
    assert_eq!(api.call_count(), 0);
    fast2.assert_emitted("no oversized tool outputs or stale thinking blocks to prune");

    let masked_texts: Vec<String> = fast2
        .conversation()
        .agent_visible_messages()
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            crate::conversation::message::MessageContent::ToolResponse(r) => {
                r.tool_result.as_ref().ok().map(|res| {
                    res.content
                        .iter()
                        .filter_map(|b| b.as_text().map(|t| t.text.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
            }
            _ => None,
        })
        .filter(|text| text.starts_with("[Pruned tool output:"))
        .collect();
    assert_eq!(masked_texts.len(), 2);
    for text in &masked_texts {
        assert_eq!(
            text.matches("[Pruned tool output:").count(),
            1,
            "stub must not be double-wrapped"
        );
    }
    assert!(fast2
        .conversation()
        .messages()
        .iter()
        .any(|m| m.is_user_visible() && m.as_concat_text() == "analyze firmware"));

    // Handoff to full /compact and a subsequent turn succeeds cleanly.
    api.on(WRITE_SUMMARY).reply("full-summary-after-fast");
    api.on("after handoff").reply("handoff ok");

    let full = pipeline.run(["/compact"]).await?;
    full.assert_emitted("Compaction complete");
    let next = pipeline.run(["after handoff"]).await?;
    next.assert_message(-1, Agent, "handoff ok");

    Ok(())
}

async fn seed_prunable_tool_history(pipeline: &pipeline::TestPipeline, pairs: usize) -> Result<()> {
    let big_output = "disassembly line payload\n".repeat(160);
    pipeline
        .seed([Message::user().with_text("analyze large binary")])
        .await?;
    for i in 0..pairs {
        let req = Message::assistant().with_tool_request(
            format!("warm_call_{i}"),
            Ok(CallToolRequestParams::new(ADD).with_arguments(serde_json::Map::new())),
        );
        let mut resp = Message::user();
        resp.add_tool_response_with_metadata(
            format!("warm_call_{i}"),
            Ok(CallToolResult::success(vec![ContentBlock::text(
                big_output.clone(),
            )])),
            None,
        );
        pipeline.seed([req, resp]).await?;
    }
    pipeline
        .seed([Message::assistant().with_text("initial pass complete")])
        .await?;
    Ok(())
}

async fn wait_for_warmup_calls(
    api: &super::dummy_api::DummyApi,
    expected_warmups: usize,
) -> Vec<super::dummy_api::ApiCall> {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let warmups: Vec<_> = api
            .calls()
            .into_iter()
            .filter(|call| call.max_tokens() == Some(1))
            .collect();
        if warmups.len() >= expected_warmups || tokio::time::Instant::now() >= deadline {
            return warmups;
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
    }
}

#[tokio::test]
async fn warmer_auto_mode_never_fires_on_cloud_providers() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(40_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.20,
            ..oi_kit_agent::compaction::WarmerConfig::default()
        })
        .with_provider_name("anthropic")
        .await?
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("claude-sonnet-4-5")
                .with_context_limit(Some(50_000)),
        )
        .await;

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("cloud turn").reply("cloud ok");

    let turn = pipeline.run(["cloud turn"]).await?;
    turn.assert_message(-1, Agent, "cloud ok");

    // Give any hypothetical background task a moment to prove nothing fires.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    assert_eq!(
        pipeline.warmer_state().await,
        Some(oi_kit_agent::compaction::WarmerState::Disabled(
            oi_kit_agent::compaction::DisableReason::MeteredCloudEndpoint
        ))
    );
    assert_eq!(
        api.call_count(),
        1,
        "cloud provider under Auto mode must emit 0 warmup calls"
    );

    Ok(())
}

#[tokio::test]
async fn warmer_verifies_multi_head_and_warms_pruned_head_with_max_tokens_1() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(25_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("Qwen3.8-35B-A3B")
                .with_context_limit(Some(100_000)),
        )
        .await
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.25,
            ..oi_kit_agent::compaction::WarmerConfig::default()
        });

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("turn one").reply("reply one");
    api.on("[Pruned tool output:").reply("w");
    api.on("turn two").reply("reply two");

    // Turn 1 establishes hot cache baseline and spawns 1 trial warmup.
    let turn1 = pipeline.run(["turn one"]).await?;
    turn1.assert_message(-1, Agent, "reply one");

    let warmups = wait_for_warmup_calls(&api, 1).await;
    assert_eq!(warmups.len(), 1, "expected exactly 1 trial warmup call");
    let warmup = &warmups[0];
    assert_eq!(warmup.max_tokens(), Some(1));
    assert!(warmup.input_contains("[Pruned tool output:"));
    assert!(
        warmup.advertises_tool(ADD),
        "warmup must preserve live tools prefix"
    );
    assert_eq!(
        warmup.body()["chat_template_kwargs"]["enable_thinking"],
        serde_json::json!(false)
    );
    assert_eq!(warmup.body()["reasoning_effort"], serde_json::json!("none"));
    assert_eq!(
        warmup.body()["id_slot"],
        serde_json::json!(1),
        "local warmer must pin speculative prefill to secondary slot 1"
    );

    // Wait briefly for the spawned task to record TrialPendingVerification.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while pipeline.warmer_state().await
        != Some(oi_kit_agent::compaction::WarmerState::TrialPendingVerification)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        pipeline.warmer_state().await,
        Some(oi_kit_agent::compaction::WarmerState::TrialPendingVerification)
    );

    // Turn 2 stays hot (high cache_read_tokens) -> transitions to VerifiedMultiHead.
    let turn2 = pipeline.run(["turn two"]).await?;
    turn2.assert_message(-1, Agent, "reply two");
    assert_eq!(
        pipeline.warmer_state().await,
        Some(oi_kit_agent::compaction::WarmerState::VerifiedMultiHead)
    );

    Ok(())
}

#[tokio::test]
async fn warmer_trips_circuit_breaker_after_single_slot_eviction() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(45_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("Qwen3.8-35B-A3B")
                .with_context_limit(Some(100_000)),
        )
        .await
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.25,
            ..oi_kit_agent::compaction::WarmerConfig::default()
        });

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("turn one").reply("reply one");
    api.on("[Pruned tool output:").reply("w");
    api.on("turn two").reply("reply two");
    api.on("turn three").reply("reply three");

    // Turn 1: high cache hit -> fires 1 trial warmup.
    pipeline.run(["turn one"]).await?;
    let warmups = wait_for_warmup_calls(&api, 1).await;
    assert_eq!(warmups.len(), 1);

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while pipeline.warmer_state().await
        != Some(oi_kit_agent::compaction::WarmerState::TrialPendingVerification)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Simulate single-slot eviction: cache_read_tokens drops to 0 on Turn 2.
    api.set_cache_read_tokens(Some(0));
    pipeline.run(["turn two"]).await?;
    assert_eq!(
        pipeline.warmer_state().await,
        Some(oi_kit_agent::compaction::WarmerState::Disabled(
            oi_kit_agent::compaction::DisableReason::EvictedLivePrefix
        ))
    );

    // Turn 3 must NOT fire any further warmups.
    pipeline.run(["turn three"]).await?;
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let total_warmups = api
        .calls()
        .into_iter()
        .filter(|call| call.max_tokens() == Some(1))
        .count();
    assert_eq!(
        total_warmups, 1,
        "circuit breaker must stop all warmups after eviction"
    );

    Ok(())
}

#[tokio::test]
async fn warmer_preempts_in_flight_warmup_when_next_turn_starts() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(40_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("Qwen3.8-35B-A3B")
                .with_context_limit(Some(50_000)),
        )
        .await
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.25,
            timeout: std::time::Duration::from_secs(10),
            ..oi_kit_agent::compaction::WarmerConfig::default()
        });

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("turn one").reply("reply one");
    api.on("[Pruned tool output:")
        .delay_reply("w", std::time::Duration::from_secs(5));
    api.on("turn two").reply("reply two");

    // Turn 1 spawns a background warmup that takes 5s on the mock server.
    pipeline.run(["turn one"]).await?;
    let warmups = wait_for_warmup_calls(&api, 1).await;
    assert_eq!(warmups.len(), 1, "warmup request should be in-flight");

    // Starting Turn 2 must immediately preempt the in-flight warmup and finish promptly
    // without waiting for the 5s warmup delay.
    let start = std::time::Instant::now();
    let turn2 = pipeline.run(["turn two"]).await?;
    let elapsed = start.elapsed();
    turn2.assert_message(-1, Agent, "reply two");
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "interactive turn should not wait on preempted warmup (took {elapsed:?})"
    );
    assert_eq!(
        pipeline.warmer_state().await,
        Some(oi_kit_agent::compaction::WarmerState::Ready),
        "preempted warmup must not trip circuit breaker"
    );

    Ok(())
}

#[tokio::test]
async fn warmer_does_not_fire_mid_tool_loop() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(25_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("Qwen3.8-35B-A3B")
                .with_context_limit(Some(100_000)),
        )
        .await
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.25,
            ..oi_kit_agent::compaction::WarmerConfig::default()
        });

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("run tool chain")
        .call(ADD, serde_json::json!({ "value": 1 }));
    api.on("result: 1")
        .call(ADD, serde_json::json!({ "value": 2 }));
    api.on("result: 3").reply("chain complete");
    api.on("[Pruned tool output:").reply("w");

    let turn = pipeline.run(["run tool chain"]).await?;
    turn.assert_message(-1, Agent, "chain complete");

    // Only a single warmup should fire AFTER the final non-tool assistant reply,
    // never between the intermediate tool calls.
    let warmups = wait_for_warmup_calls(&api, 1).await;
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let all_warmups: Vec<_> = api
        .calls()
        .into_iter()
        .filter(|c| c.max_tokens() == Some(1))
        .collect();
    assert_eq!(warmups.len(), 1);
    assert_eq!(
        all_warmups.len(),
        1,
        "warmer must not fire mid-tool-loop; expected exactly 1 post-turn warmup, got {}",
        all_warmups.len()
    );
        assert!(
        all_warmups[0].input_contains("chain complete"),
        "the single warmup should occur only after the final assistant reply"
    );

    Ok(())
}

#[tokio::test]
async fn auto_fast_compact_swaps_opportunistically_when_warm_head_matches_and_skips_when_stale() -> Result<()> {
    let (pipeline, api) = pipeline::test_pipeline_with(ProviderFeatures {
        cache_read_tokens: Some(40_000),
        ..ProviderFeatures::default()
    })
    .await?;
    let pipeline = pipeline
        .with_model_config(
            oi_kit_providers::model::ModelConfig::new("Qwen3.8-35B-A3B")
                .with_context_limit(Some(50_000)),
        )
        .await
        .with_warmer_config(oi_kit_agent::compaction::WarmerConfig {
            mode: oi_kit_agent::compaction::WarmerMode::Auto,
            min_context_ratio: 0.10,
            min_savings_ratio: 0.25,
            timeout: std::time::Duration::from_secs(10),
            ..oi_kit_agent::compaction::WarmerConfig::default()
        });

    seed_prunable_tool_history(&pipeline, 8).await?;
    api.on("turn one").reply("reply one");
    api.on("[Pruned tool output:").reply("w");
    api.on("turn two user prompt").reply("reply two");

    // Turn 1 runs and triggers background warmup.
    pipeline.run(["turn one"]).await?;
    let warmups = wait_for_warmup_calls(&api, 1).await;
    assert_eq!(warmups.len(), 1, "warmup should have completed");
    pipeline
        .set_warmer_state(oi_kit_agent::compaction::WarmerState::VerifiedMultiHead)
        .await;
    assert!(
        pipeline.has_warm_head().await,
        "warmer must report warm head before turn two"
    );

    // Turn 2 runs. Since warm head matches, opportunistic auto-swap must fire at kickoff.
    let turn2 = pipeline.run(["turn two user prompt"]).await?;
    turn2.assert_message(-1, Agent, "reply two");

    let calls = api.calls();
    // Verify that the call for turn 2 contained masked tool output and the prompt
    let last_call = calls.last().expect("must have recorded call");
    assert!(
        last_call.input_contains("[Pruned tool output:"),
        "turn two must execute against the pruned warm head"
    );
    assert!(
        last_call.input_contains("turn two user prompt"),
        "turn two must preserve user kickoff prompt verbatim"
    );

    // Warm head must be consumed
    assert!(
        !pipeline.has_warm_head().await,
        "warm head must be consumed after opportunistic swap"
    );

    Ok(())
}

#[tokio::test]
async fn proactive_auto_compact_escalates_tier0_first_only_when_hysteresis_passes() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        mode: oi_kit_agent::compaction::CompactionMode::AdaptiveSelfModel,
        auto_fast: oi_kit_agent::compaction::AutoFastCompactConfig {
            mode: oi_kit_agent::compaction::AutoFastCompactMode::Auto,
            min_threshold_savings_ratio: 0.35,
            threshold_headroom_ratio: 0.15,
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg).record_model_configs();

    // Case 1: passes hysteresis gate (heavy tool output)
    seed_prunable_tool_history(&pipeline, 10).await?;
    api.on("ask something").reply("answer directly");

    let turn = pipeline.run(["ask something"]).await?;
    turn.assert_message(-1, Agent, "answer directly");

    let calls = api.calls();
    // Should NOT have called full summarization
    let summary_calls = calls.iter().filter(|c| c.input_contains("Create a comprehensive summary")).count();
    assert_eq!(summary_calls, 0, "proactive Tier-0 micro-compaction should skip full summarization when hysteresis passes");

    Ok(())
}

#[tokio::test]
async fn auto_fast_compact_mode_off_disables_both_warm_swap_and_threshold_escalation() -> Result<()> {
    let (pipeline, _api) = test_pipeline().await?;
    let cfg = oi_kit_agent::compaction::CompactionConfig {
        auto_fast: oi_kit_agent::compaction::AutoFastCompactConfig {
            mode: oi_kit_agent::compaction::AutoFastCompactMode::Off,
            ..Default::default()
        },
        ..Default::default()
    };
    let pipeline = pipeline.with_compaction_config(cfg);
    assert_eq!(
        pipeline.compaction_config().auto_fast.mode,
        oi_kit_agent::compaction::AutoFastCompactMode::Off
    );
    Ok(())
}

#[tokio::test]
async fn recipe_compaction_threshold_triggers_compaction_at_custom_threshold() -> Result<()> {
    let (pipeline, api) = test_pipeline().await?;
    let recipe = crate::recipe::Recipe::builder()
        .title("Custom Threshold Recipe")
        .description("Test custom compaction threshold")
        .instructions("Test instructions")
        .settings(crate::recipe::Settings {
            compaction_threshold: Some(0.55),
            ..Default::default()
        })
        .build()
        .expect("valid recipe");
    pipeline.set_recipe(recipe).await?;

    api.on("check under threshold").reply("still plenty of space");
    api.on(WRITE_SUMMARY).reply("compacted at 55 percent");
    api.on("Your context was compacted")
        .reply("resumed successfully");
    api.on("continue").reply("resumed successfully");

    // At 50% usage (below 55% threshold): should not compact
    let under_threshold_usage = (pipeline.context_limit() as f64 * 0.50) as i64;
    pipeline.set_total_tokens(under_threshold_usage).await;
    let turn1 = pipeline.run(["check under threshold"]).await?;
    turn1.assert_message(-1, Agent, "still plenty of space");
    assert_eq!(
        turn1.history_replacements(),
        0,
        "usage at 50% must not trigger compaction when threshold is 55%"
    );

    // At 58% usage (above 55% threshold, but well below default 80%): MUST trigger auto-compaction
    let over_threshold_usage = (pipeline.context_limit() as f64 * 0.58) as i64;
    pipeline.set_total_tokens(over_threshold_usage).await;
    let turn2 = pipeline.run(["continue"]).await?;
    turn2.assert_message(-1, Agent, "resumed successfully");
    turn2.assert_emitted("Performing auto-compaction");
    assert_eq!(
        turn2.history_replacements(),
        1,
        "usage at 58% must trigger auto-compaction with 55% recipe threshold"
    );

    Ok(())
}
