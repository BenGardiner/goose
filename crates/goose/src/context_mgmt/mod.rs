pub mod slot_probe;

pub use oi_kit_context_management::structured;
pub use slot_probe::LlamaServerSlotProbe;

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::conversation::message::{Message, MessageContent, MessageMetadata};
use crate::conversation::Conversation;
use crate::providers::base::Provider;
#[cfg(test)]
use crate::providers::base::{stream_from_single_message, MessageStream};
use crate::{config::Config, token_counter::create_token_counter};
use anyhow::Result;
use indoc::indoc;
use oi_kit_agent::compaction::{
    CompactionConfig, CompactionMode, RollingCheckpointConfig, WarmerConfig, WarmerMode,
    WarmupExecutor, CONVERSATION_CONTINUATION_TEXT, MANUAL_COMPACT_CONTINUATION_TEXT,
    TOOL_LOOP_CONTINUATION_TEXT,
};
use oi_kit_context_management::PruneConfig;
use oi_kit_providers::conversation::token_usage::ProviderUsage;
use oi_kit_providers::errors::ProviderError;
use oi_kit_providers::model::ModelConfig;
use oi_kit_providers::thinking::ThinkingEffort;
use rmcp::model::Role;
#[cfg(test)]
use rmcp::model::{Annotations, ContentBlock, TextContent};
use tracing::log::warn;
use tracing::Instrument;

pub use oi_kit_context_management::DEFAULT_COMPACTION_THRESHOLD;

/// Starts compaction with headroom below OpenAI's long-context price tier
/// (above 272k input tokens). This is not a maximum request size.
pub const DEFAULT_AUTO_COMPACT_TOKEN_LIMIT: usize = 225_000;

pub(crate) const TOOLCALL_SUMMARIZATION_BATCH_SIZE: usize = 10;

/// The configured threshold, lowered so compaction starts by the token limit.
pub fn auto_compact_threshold(context_limit: usize) -> f64 {
    let config = Config::global();
    capped_compaction_threshold(
        config
            .get_param::<f64>("GOOSE_AUTO_COMPACT_THRESHOLD")
            .unwrap_or(DEFAULT_COMPACTION_THRESHOLD),
        config
            .get_param::<usize>("GOOSE_AUTO_COMPACT_TOKEN_LIMIT")
            .unwrap_or(DEFAULT_AUTO_COMPACT_TOKEN_LIMIT),
        context_limit,
    )
}

/// `threshold` of the context, but never more than `token_limit` tokens.
pub fn capped_compaction_threshold(
    threshold: f64,
    token_limit: usize,
    context_limit: usize,
) -> f64 {
    if threshold <= 0.0 || threshold >= 1.0 || context_limit == 0 {
        return threshold;
    }
    threshold.min(token_limit as f64 / context_limit as f64)
}

pub(crate) fn tool_pair_summarization_enabled() -> bool {
    Config::global()
        .get_param::<bool>("GOOSE_TOOL_PAIR_SUMMARIZATION")
        .unwrap_or(false)
}

/// Summaries persisted before the `compaction_summary` flag existed are known
/// by the continuation text compaction merges into them. Conversation repair
/// may have concatenated it onto the summary text, so match the tail.
pub fn is_compaction_summary(message: &Message) -> bool {
    message.is_compaction_summary()
        || (message.is_agent_visible()
            && !message.metadata.user_visible
            && message.content.iter().any(|content| match content {
                MessageContent::Text(text) => [
                    CONVERSATION_CONTINUATION_TEXT,
                    TOOL_LOOP_CONTINUATION_TEXT,
                    MANUAL_COMPACT_CONTINUATION_TEXT,
                ]
                .iter()
                .any(|continuation| text.text.ends_with(continuation)),
                _ => false,
            }))
}

/// Estimate the tokens of the agent-visible messages, counted the same way
/// as the fallback estimation in `check_if_compaction_needed`.
pub(crate) async fn count_context_tokens(messages: &[Message]) -> Result<i64> {
    let counter = create_token_counter()
        .await
        .map_err(|error| anyhow::anyhow!("Failed to create token counter: {error}"))?;
    let total: usize = messages
        .iter()
        .filter(|message| message.is_agent_visible())
        .map(|message| counter.count_message_tokens(message))
        .sum();
    Ok(total.try_into()?)
}

/// Check if messages exceed the auto-compaction threshold
pub async fn check_if_compaction_needed(
    provider: &dyn Provider,
    conversation: &Conversation,
    threshold_override: Option<f64>,
    session: &crate::session::Session,
) -> Result<bool> {
    if provider.manages_own_context() {
        return Ok(false);
    }

    let messages = conversation.messages();

    let model_config = session
        .model_config
        .clone()
        .unwrap_or_else(|| ModelConfig::new("unknown"));
    let context_limit =
        crate::context_limit::get_context_limit(provider, &model_config.model_name).await?;
    let threshold = threshold_override.unwrap_or_else(|| auto_compact_threshold(context_limit));

    let (current_tokens, _token_source) = match session.usage.total_tokens {
        Some(tokens) => (tokens as usize, "session metadata"),
        None => {
            let token_counter = create_token_counter()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to create token counter: {}", e))?;

            let estimated: usize = messages
                .iter()
                .filter(|message| message.is_agent_visible())
                .map(|message| token_counter.count_message_tokens(message))
                .sum();

            (estimated, "estimated")
        }
    };

    let usage_ratio = current_tokens as f64 / context_limit as f64;

    let needs_compaction = if threshold <= 0.0 || threshold >= 1.0 {
        false // Auto-compact is disabled.
    } else {
        usage_ratio > threshold
    };
    Ok(needs_compaction)
}

pub const DEFAULT_COMPACT_MAX_TOKENS: u32 = 2048;
pub const DEFAULT_COMPACT_KEEP_TAIL_TURNS: usize = 2;
pub const DEFAULT_COMPACT_PRUNE_KEEP_RECENT_TOOLS: usize = 4;
pub const DEFAULT_COMPACT_PRUNE_MAX_TOOL_CHARS: usize = 800;
pub const DEFAULT_ROLLING_CHECKPOINT_DELTA_TOKENS: usize = 32_000;
pub const DEFAULT_ROLLING_CHECKPOINT_MAX_RAW_TAIL_TOKENS: usize = 16_000;

pub fn compaction_max_tokens() -> u32 {
    Config::global()
        .get_param::<usize>("GOOSE_COMPACT_MAX_TOKENS")
        .ok()
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_COMPACT_MAX_TOKENS)
}

pub fn compaction_config_from_config(standalone_compaction: bool) -> CompactionConfig {
    let config = Config::global();
    let mode = match config
        .get_param::<String>("GOOSE_COMPACT_MODE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("adaptive" | "adaptive_self_model" | "adaptive-self-model") => {
            CompactionMode::AdaptiveSelfModel
        }
        Some("standalone") => CompactionMode::Standalone,
        Some("inband" | "in_band" | "in-band") => CompactionMode::InBand,
        _ => {
            if standalone_compaction {
                CompactionMode::Standalone
            } else {
                CompactionMode::InBand
            }
        }
    };

    let max_output_tokens = compaction_max_tokens();
    let keep_tail_turns = config
        .get_param::<usize>("GOOSE_COMPACT_KEEP_TAIL_TURNS")
        .unwrap_or(DEFAULT_COMPACT_KEEP_TAIL_TURNS);
    let preprune_standalone = config
        .get_param::<bool>("GOOSE_COMPACT_PREPRUNE_STANDALONE")
        .unwrap_or(true);
    let strip_tools_inband = config
        .get_param::<bool>("GOOSE_COMPACT_STRIP_TOOLS_INBAND")
        .unwrap_or(false);

    let prune = PruneConfig {
        keep_recent_tool_calls: config
            .get_param::<usize>("GOOSE_COMPACT_PRUNE_KEEP_RECENT_TOOLS")
            .unwrap_or(DEFAULT_COMPACT_PRUNE_KEEP_RECENT_TOOLS),
        max_tool_response_chars: config
            .get_param::<usize>("GOOSE_COMPACT_PRUNE_MAX_TOOL_CHARS")
            .unwrap_or(DEFAULT_COMPACT_PRUNE_MAX_TOOL_CHARS),
        ..PruneConfig::default()
    };

    let rolling = RollingCheckpointConfig {
        enabled: config
            .get_param::<bool>("GOOSE_ROLLING_CHECKPOINT")
            .unwrap_or(false),
        delta_tokens_threshold: config
            .get_param::<usize>("GOOSE_ROLLING_CHECKPOINT_DELTA_TOKENS")
            .unwrap_or(DEFAULT_ROLLING_CHECKPOINT_DELTA_TOKENS),
        max_raw_tail_tokens: config
            .get_param::<usize>("GOOSE_ROLLING_CHECKPOINT_MAX_RAW_TAIL_TOKENS")
            .unwrap_or(DEFAULT_ROLLING_CHECKPOINT_MAX_RAW_TAIL_TOKENS),
        max_output_tokens: max_output_tokens.min(1536),
    };

    let auto_fast_mode = match config
        .get_param::<String>("GOOSE_AUTO_FAST_COMPACT")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("warm") => oi_kit_agent::compaction::AutoFastCompactMode::Warm,
        Some("threshold") => oi_kit_agent::compaction::AutoFastCompactMode::Threshold,
        Some("off" | "false" | "disabled") => oi_kit_agent::compaction::AutoFastCompactMode::Off,
        Some("auto") => oi_kit_agent::compaction::AutoFastCompactMode::Auto,
        Some(_) => oi_kit_agent::compaction::AutoFastCompactMode::Auto,
        None => match config.get_param::<bool>("GOOSE_AUTO_FAST_COMPACT").ok() {
            Some(false) => oi_kit_agent::compaction::AutoFastCompactMode::Off,
            Some(true) => oi_kit_agent::compaction::AutoFastCompactMode::Auto,
            None => oi_kit_agent::compaction::AutoFastCompactMode::Auto,
        },
    };

    let auto_fast = oi_kit_agent::compaction::AutoFastCompactConfig {
        mode: auto_fast_mode,
        min_threshold_savings_ratio: config
            .get_param::<f64>("GOOSE_AUTO_FAST_COMPACT_MIN_SAVINGS")
            .unwrap_or(0.35),
        threshold_headroom_ratio: config
            .get_param::<f64>("GOOSE_AUTO_FAST_COMPACT_HEADROOM")
            .unwrap_or(0.15),
    };

    CompactionConfig {
        mode,
        max_output_tokens,
        keep_tail_turns,
        preprune_standalone,
        strip_tools_inband,
        prune,
        rolling,
        auto_fast,
    }
}

/// Resolve [`WarmerConfig`] from global configuration / environment variables.
pub fn warmer_config_from_config() -> WarmerConfig {
    let config = Config::global();
    let defaults = WarmerConfig::default();

    let mode = match config
        .get_param::<String>("GOOSE_COMPACT_WARMER")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("always" | "on" | "true") => WarmerMode::Always,
        Some("off" | "false" | "disabled") => WarmerMode::Off,
        Some("auto") => WarmerMode::Auto,
        Some(_) => WarmerMode::Auto,
        None => match config.get_param::<bool>("GOOSE_COMPACT_WARMER").ok() {
            Some(true) => WarmerMode::Always,
            Some(false) => WarmerMode::Off,
            None => WarmerMode::Auto,
        },
    };

    let min_context_ratio = config
        .get_param::<f64>("GOOSE_COMPACT_WARMER_MIN_CONTEXT_RATIO")
        .ok()
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        .unwrap_or(defaults.min_context_ratio);

    let min_savings_ratio = config
        .get_param::<f64>("GOOSE_COMPACT_WARMER_MIN_SAVINGS_RATIO")
        .ok()
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        .unwrap_or(defaults.min_savings_ratio);

    let timeout_secs = config
        .get_param::<u64>("GOOSE_COMPACT_WARMER_TIMEOUT_SECS")
        .ok()
        .filter(|&v| v > 0)
        .unwrap_or(defaults.timeout.as_secs());

    WarmerConfig {
        mode,
        min_context_ratio,
        min_savings_ratio,
        timeout: Duration::from_secs(timeout_secs),
        ..defaults
    }
}

/// Executes speculative `max_tokens: 1` cache-head warm-ups on the active
/// provider while keeping prompt caching enabled and thinking disabled.
pub(crate) struct GooseWarmupExecutor {
    provider: Arc<dyn Provider>,
    model_config: ModelConfig,
}

impl GooseWarmupExecutor {
    pub(crate) fn new(provider: Arc<dyn Provider>, model_config: ModelConfig) -> Self {
        Self {
            provider,
            model_config,
        }
    }
}

#[async_trait::async_trait]
impl WarmupExecutor for GooseWarmupExecutor {
    async fn warmup(
        &self,
        system_prompt: &str,
        tools: &[rmcp::model::Tool],
        messages: &[Message],
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Duration, ProviderError> {
        self.warmup_in_slot(system_prompt, tools, messages, 1, cancel)
            .await
    }

    async fn warmup_in_slot(
        &self,
        system_prompt: &str,
        tools: &[rmcp::model::Tool],
        messages: &[Message],
        target_slot: usize,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Duration, ProviderError> {
        let mut warmup_config = self
            .model_config
            .clone()
            .with_thinking_effort(ThinkingEffort::Off)
            .with_max_tokens(Some(1));
        if oi_kit_agent::compaction::is_local_zero_cost_endpoint(
            self.provider.get_name(),
            self.provider.endpoint_host(),
        ) {
            warmup_config = warmup_config.with_merged_request_params(
                std::collections::HashMap::from([(
                    "id_slot".to_string(),
                    serde_json::json!(target_slot),
                )]),
            );
        }
        let start = Instant::now();
        tokio::select! {
            biased;
            () = cancel.cancelled() => Ok(start.elapsed()),
            result = self.provider.complete(&warmup_config, system_prompt, messages, tools) => {
                result.map(|_| start.elapsed())
            }
        }
    }
}

pub(crate) struct GooseCompactionModel {
    provider: Arc<dyn Provider>,
    model_config: ModelConfig,
    max_output_tokens: u32,
    last_prefix: Option<oi_kit_agent::inference::SharedInferencePrefix>,
}

impl GooseCompactionModel {
    #[allow(dead_code)]
    pub(crate) fn new(provider: Arc<dyn Provider>, model_config: ModelConfig) -> Self {
        Self::new_with_max_tokens(provider, model_config, compaction_max_tokens())
    }

    pub(crate) fn new_with_max_tokens(
        provider: Arc<dyn Provider>,
        model_config: ModelConfig,
        max_output_tokens: u32,
    ) -> Self {
        Self {
            provider,
            model_config,
            max_output_tokens,
            last_prefix: None,
        }
    }

    pub(crate) fn with_shared_prefix(
        mut self,
        prefix: oi_kit_agent::inference::SharedInferencePrefix,
    ) -> Self {
        self.last_prefix = Some(prefix);
        self
    }
}

#[async_trait::async_trait]
impl oi_kit_context_management::CompactionModel for GooseCompactionModel {
    async fn complete(
        &self,
        system: &str,
        messages: &[Message],
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let session_id = crate::session_context::current_session_id().unwrap_or_default();
        let capped_config = self
            .model_config
            .clone()
            .with_max_tokens(Some(self.max_output_tokens as i32));
        let span = oi_kit_agent::inference::chat_span(
            self.provider.as_ref(),
            &capped_config,
            &session_id,
            "compaction",
        );
        let result = crate::model_config::complete_one_shot(
            self.provider.as_ref(),
            &capped_config,
            &session_id,
            system,
            messages,
            &[],
        )
        .instrument(span.clone())
        .await;
        match &result {
            Ok((_, usage)) => oi_kit_agent::inference::record_chat_usage(&span, usage),
            Err(error) => {
                span.record("error.type", error.telemetry_type());
            }
        }
        result
    }

    async fn complete_rolling(
        &self,
        system: &str,
        messages: &[Message],
        max_tokens: Option<u32>,
    ) -> Result<(Message, ProviderUsage), ProviderError> {
        let session_id = crate::session_context::current_session_id().unwrap_or_default();
        let cap = max_tokens.unwrap_or(self.max_output_tokens);
        // Preserve prompt caching (do NOT call with_prompt_cache_disabled) so the
        // self-model's KV cache stays hot across the rolling checkpoint call.
        let rolling_config = self
            .model_config
            .clone()
            .with_thinking_effort(ThinkingEffort::Off)
            .with_max_tokens(Some(cap as i32));
        let span = oi_kit_agent::inference::chat_span(
            self.provider.as_ref(),
            &rolling_config,
            &session_id,
            "rolling_checkpoint",
        );
        let snapshot = self
            .last_prefix
            .as_ref()
            .and_then(|shared| shared.lock().ok().and_then(|guard| guard.clone()));
        let (effective_system, effective_tools): (&str, &[rmcp::model::Tool]) = match &snapshot {
            Some(snap) => (snap.system_prompt.as_str(), snap.tools.as_slice()),
            None => (system, &[]),
        };
        let result = crate::session_context::with_session_id(
            Some(session_id),
            self.provider
                .complete(&rolling_config, effective_system, messages, effective_tools),
        )
        .instrument(span.clone())
        .await;
        match &result {
            Ok((_, usage)) => oi_kit_agent::inference::record_chat_usage(&span, usage),
            Err(error) => {
                span.record("error.type", error.telemetry_type());
            }
        }
        result
    }
}

pub(crate) struct GooseTokenEstimator;

#[async_trait::async_trait]
impl oi_kit_context_management::TokenEstimator for GooseTokenEstimator {
    async fn count_chat_tokens(&self, system: &str, messages: &[Message]) -> usize {
        match create_token_counter().await {
            Ok(counter) => counter.count_chat_tokens(system, messages, &[]),
            Err(error) => {
                warn!("Failed to create token counter: {error}");
                0
            }
        }
    }

    async fn count_text_tokens(&self, text: &str) -> usize {
        match create_token_counter().await {
            Ok(counter) => counter.count_tokens(text),
            Err(error) => {
                warn!("Failed to create token counter: {error}");
                0
            }
        }
    }
}

pub(crate) fn compaction_templates() -> Result<oi_kit_context_management::Templates> {
    Ok(oi_kit_context_management::Templates {
        compaction: crate::prompt_template::template_source("compaction.md")?,
        summary: crate::prompt_template::template_source("compaction_summary.md")?,
        request: crate::prompt_template::template_source("compaction_request.md")?,
        rolling_checkpoint_request: crate::prompt_template::template_source(
            "rolling_checkpoint_request.md",
        )?,
    })
}

pub use oi_kit_context_management::format_message_for_compacting;

pub fn compute_tool_call_cutoff(context_limit: usize, compaction_threshold: f64) -> usize {
    let threshold = if compaction_threshold > 0.0 && compaction_threshold <= 1.0 {
        compaction_threshold
    } else {
        DEFAULT_COMPACTION_THRESHOLD
    };
    let effective_limit = (context_limit as f64 * threshold) as usize;
    (3 * effective_limit / 20_000).clamp(10, 500)
}

pub fn tool_ids_to_summarize(
    conversation: &Conversation,
    cutoff: usize,
    protect_last_n: usize,
) -> Vec<String> {
    let messages = conversation.messages();

    let mut tool_call_ids: Vec<String> = Vec::new();

    for msg in messages.iter() {
        if !msg.is_agent_visible() {
            continue;
        }

        for content in &msg.content {
            if let MessageContent::ToolRequest(req) = content {
                tool_call_ids.push(req.id.clone());
            }
        }
    }

    // Never summarize the last N tool calls (current turn)
    let eligible = tool_call_ids.len().saturating_sub(protect_last_n);
    if eligible <= cutoff + TOOLCALL_SUMMARIZATION_BATCH_SIZE {
        return Vec::new();
    }

    tool_call_ids
        .into_iter()
        .take(TOOLCALL_SUMMARIZATION_BATCH_SIZE)
        .collect()
}

fn agent_visible_tool_pair(conversation: &Conversation, tool_id: &str) -> Result<Vec<Message>> {
    let matching_messages = conversation
        .messages()
        .iter()
        .filter(|m| {
            m.content.iter().any(|c| match c {
                MessageContent::ToolRequest(req) => req.id == tool_id,
                MessageContent::ToolResponse(resp) => resp.id == tool_id,
                _ => false,
            })
        })
        .cloned()
        .collect::<Vec<_>>();
    let matching_messages =
        Conversation::new_unvalidated(matching_messages).agent_visible_messages();

    let has_request = matching_messages.iter().any(|message| {
        message.content.iter().any(
            |content| matches!(content, MessageContent::ToolRequest(request) if request.id == tool_id),
        )
    });
    let has_response = matching_messages.iter().any(|message| {
        message.content.iter().any(
            |content| matches!(content, MessageContent::ToolResponse(response) if response.id == tool_id),
        )
    });
    if !has_request || !has_response {
        return Err(anyhow::anyhow!(
            "No agent-visible tool pair found for tool id: {}",
            tool_id
        ));
    }
    Ok(matching_messages)
}

pub async fn summarize_tool_call(
    provider: &dyn Provider,
    model_config: &ModelConfig,
    session_id: &str,
    conversation: &Conversation,
    tool_id: &str,
) -> Result<Message> {
    let matching_messages = agent_visible_tool_pair(conversation, tool_id)?;

    let formatted = matching_messages
        .iter()
        .map(format_message_for_compacting)
        .collect::<Vec<_>>()
        .join("\n");

    let user_message = Message::user().with_text(formatted);
    let summarization_request = vec![user_message];

    let system_prompt = indoc! {r#"
                Your task is to summarize a tool call & response pair to save tokens.

                Reply with a single message that describes what happened. Typically a tool call
                asks for something using a bunch of parameters and then the result is also some
                structured output. So the tool might ask to look up something on github and the
                reply might be a json document. So you could reply with something like:

                "A call to github was made to get the project status"

                if that is what it was.
            "#};

    let (mut response, _) = crate::model_config::complete_one_shot(
        provider,
        model_config,
        session_id,
        system_prompt,
        &summarization_request,
        &[],
    )
    .await?;

    response.role = Role::User;
    response.created = matching_messages.last().unwrap().created;
    response.metadata = MessageMetadata::agent_only();

    Ok(response.with_generated_id())
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use oi_kit_providers::conversation::token_usage::Usage;
    use rmcp::model::{CallToolRequestParams, Tool};

    #[test]
    fn summaries_written_before_the_flag_are_still_recognized() {
        let legacy = Message::assistant()
            .with_text("# Conversation Summary\nWe were adding a test.")
            .with_text(CONVERSATION_CONTINUATION_TEXT)
            .with_metadata(MessageMetadata::agent_only());
        let ordinary = Message::assistant()
            .with_text("Continuing.")
            .with_metadata(MessageMetadata::agent_only());
        let quoted = Message::assistant().with_text(CONVERSATION_CONTINUATION_TEXT);

        assert!(is_compaction_summary(&legacy));
        assert!(!is_compaction_summary(&ordinary));
        assert!(!is_compaction_summary(&quoted));

        // The report repairs the conversation first, which concatenates the
        // summary's text blocks.
        let (repaired, _) =
            crate::conversation::fix_conversation(Conversation::new_unvalidated(vec![
                Message::user().with_text("hi"),
                legacy,
                Message::user().with_text("next"),
            ]));
        assert_eq!(repaired.messages()[1].content.len(), 1);
        assert!(is_compaction_summary(&repaired.messages()[1]));
    }

    fn create_tool_pair(
        call_id: &str,
        response_id: &str,
        tool_name: &str,
        response_text: &str,
    ) -> Vec<Message> {
        vec![
            Message::assistant()
                .with_tool_request(
                    call_id,
                    Ok(CallToolRequestParams::new(tool_name.to_string())),
                )
                .with_id(call_id),
            Message::user()
                .with_tool_response(
                    call_id,
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text(response_text),
                    ])),
                )
                .with_id(response_id),
        ]
    }

    struct MockProvider {
        message: Message,
        config: ModelConfig,
    }

    impl MockProvider {
        fn new(message: Message, context_limit: usize) -> Self {
            Self {
                message,
                config: ModelConfig {
                    model_name: "test".to_string(),
                    context_limit: Some(context_limit),
                    temperature: None,
                    max_tokens: None,
                    toolshim: false,
                    toolshim_model: None,
                    request_params: None,
                    reasoning: None,
                    supports_vision: None,
                    request_headers: None,
                },
            }
        }
    }

    #[async_trait]
    impl Provider for MockProvider {
        fn get_name(&self) -> &str {
            "mock"
        }

        async fn stream(
            &self,
            _model_config: &ModelConfig,
            _system: &str,
            _messages: &[Message],
            _tools: &[Tool],
        ) -> Result<MessageStream, ProviderError> {
            let message = self.message.clone();
            let usage = ProviderUsage::new("mock-model".to_string(), Usage::default());
            Ok(stream_from_single_message(message, usage))
        }

        async fn get_context_limit(&self, _model: &str, override_limit: Option<usize>) -> usize {
            override_limit.unwrap_or_else(|| self.config.context_limit())
        }
    }

    #[tokio::test]
    async fn tool_pair_summary_projects_nested_audiences_before_provider_input() {
        let provider = MockProvider::new(Message::assistant().with_text("summary"), 1000);
        let conversation =
            Conversation::new_unvalidated([
                Message::assistant()
                    .with_tool_request("tool_0", Ok(CallToolRequestParams::new("read_file"))),
                Message::user().with_tool_response(
                    "tool_0",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text("visible result"),
                        ContentBlock::Text(TextContent::new("user-only secret").with_annotations(
                            Annotations::default().with_audience(vec![Role::User]),
                        )),
                    ])),
                ),
            ]);

        let projected = agent_visible_tool_pair(&conversation, "tool_0").unwrap();
        let formatted = projected
            .iter()
            .map(format_message_for_compacting)
            .collect::<Vec<_>>()
            .join("\n");

        assert!(formatted.contains("visible result"));
        assert!(!formatted.contains("user-only secret"));

        let user_only_conversation =
            Conversation::new_unvalidated([
                Message::assistant()
                    .with_tool_request("tool_1", Ok(CallToolRequestParams::new("read_file"))),
                Message::user().with_tool_response(
                    "tool_1",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::Text(TextContent::new("user-only secret").with_annotations(
                            Annotations::default().with_audience(vec![Role::User]),
                        )),
                    ])),
                ),
            ]);
        let user_only_formatted = agent_visible_tool_pair(&user_only_conversation, "tool_1")
            .unwrap()
            .iter()
            .map(format_message_for_compacting)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!user_only_formatted.contains("user-only secret"));

        summarize_tool_call(
            &provider,
            &provider.config,
            "test-session-id",
            &conversation,
            "tool_0",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn tool_pair_summary_rejects_agent_hidden_response() {
        let provider = MockProvider::new(Message::assistant().with_text("summary"), 1000);
        let conversation = Conversation::new_unvalidated([
            Message::assistant()
                .with_tool_request("tool_0", Ok(CallToolRequestParams::new("read_file"))),
            Message::user()
                .with_tool_response(
                    "tool_0",
                    Ok(rmcp::model::CallToolResult::success(vec![
                        ContentBlock::text("user-only secret"),
                    ])),
                )
                .with_metadata(MessageMetadata::user_only()),
        ]);

        let error = summarize_tool_call(
            &provider,
            &provider.config,
            "test-session-id",
            &conversation,
            "tool_0",
        )
        .await
        .unwrap_err();

        assert!(error.to_string().contains("No agent-visible tool pair"));
    }

    #[test]
    fn test_compute_tool_call_cutoff_scales_with_context() {
        // Default threshold (0.8)
        assert_eq!(compute_tool_call_cutoff(128_000, 0.8), 15); // 102K effective
        assert_eq!(compute_tool_call_cutoff(200_000, 0.8), 24); // 160K effective
        assert_eq!(compute_tool_call_cutoff(1_000_000, 0.8), 120); // 800K effective
                                                                   // Clamp at minimum
        assert_eq!(compute_tool_call_cutoff(50_000, 0.8), 10);
        assert_eq!(compute_tool_call_cutoff(10_000, 0.8), 10);
        // Clamp at maximum (500)
        assert_eq!(compute_tool_call_cutoff(10_000_000, 0.8), 500);
        // Lower compaction threshold means earlier summarization
        assert_eq!(compute_tool_call_cutoff(200_000, 0.3), 10); // 60K effective
        assert_eq!(compute_tool_call_cutoff(1_000_000, 0.5), 75); // 500K effective
                                                                  // Invalid threshold falls back to default 0.8
        assert_eq!(compute_tool_call_cutoff(200_000, 0.0), 24); // falls back to 0.8
        assert_eq!(compute_tool_call_cutoff(200_000, -1.0), 24); // falls back to 0.8
    }

    #[test]
    fn test_tool_ids_to_summarize_triggers_at_cutoff_plus_batch() {
        // cutoff=5, so we need >5+10=15 to trigger. 15 exactly should NOT trigger.
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..15 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);
        let result = tool_ids_to_summarize(&conversation, 5, 0);
        assert!(result.is_empty(), "Exactly cutoff+batch should not trigger");

        // 16 tool calls: now exceeds cutoff+10, should return a batch of 10
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..16 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);
        let result = tool_ids_to_summarize(&conversation, 5, 0);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);
        assert_eq!(result[0], "call0");
        assert_eq!(result[9], "call9");
    }

    #[test]
    fn test_tool_ids_to_summarize_protects_current_turn() {
        // 20 tool pairs, cutoff=2 → 20 > 12, would normally trigger
        let mut messages = vec![Message::user().with_text("hello")];
        for i in 0..20 {
            messages.extend(create_tool_pair(
                &format!("call{}", i),
                &format!("resp{}", i),
                "read_file",
                "content",
            ));
        }
        let conversation = Conversation::new_unvalidated(messages);

        // No protection: 20 eligible, 20 > 12 → batch of 10
        let result = tool_ids_to_summarize(&conversation, 2, 0);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);

        // Protect last 8: 12 eligible, 12 <= 12 → nothing
        let result = tool_ids_to_summarize(&conversation, 2, 8);
        assert!(
            result.is_empty(),
            "Should not summarize when protected count leaves eligible <= cutoff + batch"
        );

        // Protect last 7: 13 eligible, 13 > 12 → batch of 10
        let result = tool_ids_to_summarize(&conversation, 2, 7);
        assert_eq!(result.len(), TOOLCALL_SUMMARIZATION_BATCH_SIZE);
        assert_eq!(result[0], "call0");
    }

    #[test]
    #[serial_test::serial]
    fn compaction_config_from_config_defaults() {
        let _guard = env_lock::lock_env([
            ("GOOSE_COMPACT_MODE", None::<&str>),
            ("GOOSE_COMPACT_MAX_TOKENS", None),
            ("GOOSE_COMPACT_KEEP_TAIL_TURNS", None),
            ("GOOSE_COMPACT_PREPRUNE_STANDALONE", None),
            ("GOOSE_COMPACT_STRIP_TOOLS_INBAND", None),
            ("GOOSE_COMPACT_PRUNE_KEEP_RECENT_TOOLS", None),
            ("GOOSE_COMPACT_PRUNE_MAX_TOOL_CHARS", None),
            ("GOOSE_ROLLING_CHECKPOINT", None),
            ("GOOSE_ROLLING_CHECKPOINT_DELTA_TOKENS", None),
            ("GOOSE_ROLLING_CHECKPOINT_MAX_RAW_TAIL_TOKENS", None),
        ]);

        let cfg = compaction_config_from_config(false);
        assert_eq!(cfg.mode, CompactionMode::InBand);
        assert_eq!(cfg.max_output_tokens, 2048);
        assert_eq!(cfg.keep_tail_turns, 2);
        assert!(cfg.preprune_standalone);
        assert!(!cfg.strip_tools_inband);
        assert_eq!(cfg.prune.keep_recent_tool_calls, 4);
        assert_eq!(cfg.prune.max_tool_response_chars, 800);
        assert!(!cfg.rolling.enabled);
        assert_eq!(cfg.rolling.delta_tokens_threshold, 32_000);
        assert_eq!(cfg.rolling.max_raw_tail_tokens, 16_000);
        assert_eq!(cfg.rolling.max_output_tokens, 1536);

        let standalone_cfg = compaction_config_from_config(true);
        assert_eq!(standalone_cfg.mode, CompactionMode::Standalone);
    }

    #[test]
    #[serial_test::serial]
    fn compaction_config_from_config_parses_overrides_and_mode_aliases() {
        {
            let _guard = env_lock::lock_env([
                ("GOOSE_COMPACT_MODE", Some("adaptive")),
                ("GOOSE_COMPACT_MAX_TOKENS", Some("1024")),
                ("GOOSE_COMPACT_KEEP_TAIL_TURNS", Some("3")),
                ("GOOSE_COMPACT_PREPRUNE_STANDALONE", Some("false")),
                ("GOOSE_COMPACT_STRIP_TOOLS_INBAND", Some("true")),
                ("GOOSE_COMPACT_PRUNE_KEEP_RECENT_TOOLS", Some("2")),
                ("GOOSE_COMPACT_PRUNE_MAX_TOOL_CHARS", Some("800")),
                ("GOOSE_ROLLING_CHECKPOINT", Some("true")),
                ("GOOSE_ROLLING_CHECKPOINT_DELTA_TOKENS", Some("20000")),
                ("GOOSE_ROLLING_CHECKPOINT_MAX_RAW_TAIL_TOKENS", Some("8000")),
            ]);

            let cfg = compaction_config_from_config(false);
            assert_eq!(cfg.mode, CompactionMode::AdaptiveSelfModel);
            assert_eq!(cfg.max_output_tokens, 1024);
            assert_eq!(cfg.keep_tail_turns, 3);
            assert!(!cfg.preprune_standalone);
            assert!(cfg.strip_tools_inband);
            assert_eq!(cfg.prune.keep_recent_tool_calls, 2);
            assert_eq!(cfg.prune.max_tool_response_chars, 800);
            assert!(cfg.rolling.enabled);
            assert_eq!(cfg.rolling.delta_tokens_threshold, 20_000);
            assert_eq!(cfg.rolling.max_raw_tail_tokens, 8_000);
            assert_eq!(cfg.rolling.max_output_tokens, 1024);
        }

        for (raw, standalone_default, expected) in [
            (
                "adaptive-self-model",
                false,
                CompactionMode::AdaptiveSelfModel,
            ),
            (
                "adaptive_self_model",
                false,
                CompactionMode::AdaptiveSelfModel,
            ),
            ("standalone", false, CompactionMode::Standalone),
            ("inband", true, CompactionMode::InBand),
            ("in-band", true, CompactionMode::InBand),
            ("bogus", false, CompactionMode::InBand),
            ("bogus", true, CompactionMode::Standalone),
        ] {
            let _guard = env_lock::lock_env([("GOOSE_COMPACT_MODE", Some(raw))]);
            assert_eq!(
                compaction_config_from_config(standalone_default).mode,
                expected,
                "mode alias '{raw}' (standalone_default={standalone_default})"
            );
        }
    }

    #[test]
    #[serial_test::serial]
    fn warmer_config_from_config_defaults_and_overrides() {
        {
            let _guard = env_lock::lock_env([
                ("GOOSE_COMPACT_WARMER", None::<&str>),
                ("GOOSE_COMPACT_WARMER_MIN_CONTEXT_RATIO", None),
                ("GOOSE_COMPACT_WARMER_MIN_SAVINGS_RATIO", None),
                ("GOOSE_COMPACT_WARMER_TIMEOUT_SECS", None),
            ]);

            let cfg = warmer_config_from_config();
            assert_eq!(cfg.mode, WarmerMode::Auto);
            assert!((cfg.min_context_ratio - 0.35).abs() < f64::EPSILON);
            assert!((cfg.min_savings_ratio - 0.30).abs() < f64::EPSILON);
            assert_eq!(cfg.timeout, Duration::from_secs(180));
        }

        {
            let _guard = env_lock::lock_env([
                ("GOOSE_COMPACT_WARMER", Some("always")),
                ("GOOSE_COMPACT_WARMER_MIN_CONTEXT_RATIO", Some("0.50")),
                ("GOOSE_COMPACT_WARMER_MIN_SAVINGS_RATIO", Some("0.60")),
                ("GOOSE_COMPACT_WARMER_TIMEOUT_SECS", Some("45")),
            ]);

            let cfg = warmer_config_from_config();
            assert_eq!(cfg.mode, WarmerMode::Always);
            assert!((cfg.min_context_ratio - 0.50).abs() < f64::EPSILON);
            assert!((cfg.min_savings_ratio - 0.60).abs() < f64::EPSILON);
            assert_eq!(cfg.timeout, Duration::from_secs(45));
        }

        for (raw, expected) in [
            ("off", WarmerMode::Off),
            ("false", WarmerMode::Off),
            ("disabled", WarmerMode::Off),
            ("always", WarmerMode::Always),
            ("on", WarmerMode::Always),
            ("auto", WarmerMode::Auto),
            ("bogus", WarmerMode::Auto),
        ] {
            let _guard = env_lock::lock_env([("GOOSE_COMPACT_WARMER", Some(raw))]);
            assert_eq!(warmer_config_from_config().mode, expected);
        }
    }

    #[test]
    #[serial_test::serial]
    fn compaction_config_parses_auto_fast_compact_env_vars() {
        use oi_kit_agent::compaction::AutoFastCompactMode;

        // Default settings (unset env vars)
        {
            let _guard = env_lock::lock_env([
                ("GOOSE_AUTO_FAST_COMPACT", None::<&str>),
                ("GOOSE_AUTO_FAST_COMPACT_MIN_SAVINGS", None),
                ("GOOSE_AUTO_FAST_COMPACT_HEADROOM", None),
            ]);

            let cfg = compaction_config_from_config(false);
            assert_eq!(cfg.auto_fast.mode, AutoFastCompactMode::Auto);
            assert!((cfg.auto_fast.min_threshold_savings_ratio - 0.35).abs() < f64::EPSILON);
            assert!((cfg.auto_fast.threshold_headroom_ratio - 0.15).abs() < f64::EPSILON);
        }

        // Custom settings
        {
            let _guard = env_lock::lock_env([
                ("GOOSE_AUTO_FAST_COMPACT", Some("warm")),
                ("GOOSE_AUTO_FAST_COMPACT_MIN_SAVINGS", Some("0.45")),
                ("GOOSE_AUTO_FAST_COMPACT_HEADROOM", Some("0.20")),
            ]);

            let cfg = compaction_config_from_config(false);
            assert_eq!(cfg.auto_fast.mode, AutoFastCompactMode::Warm);
            assert!((cfg.auto_fast.min_threshold_savings_ratio - 0.45).abs() < f64::EPSILON);
            assert!((cfg.auto_fast.threshold_headroom_ratio - 0.20).abs() < f64::EPSILON);
        }

        // Mode variants
        for (raw, expected) in [
            ("auto", AutoFastCompactMode::Auto),
            ("warm", AutoFastCompactMode::Warm),
            ("threshold", AutoFastCompactMode::Threshold),
            ("off", AutoFastCompactMode::Off),
            ("false", AutoFastCompactMode::Off),
            ("disabled", AutoFastCompactMode::Off),
            ("invalid", AutoFastCompactMode::Auto),
        ] {
            let _guard = env_lock::lock_env([("GOOSE_AUTO_FAST_COMPACT", Some(raw))]);
            assert_eq!(
                compaction_config_from_config(false).auto_fast.mode,
                expected,
                "variant '{raw}'"
            );
        }
    }
}
