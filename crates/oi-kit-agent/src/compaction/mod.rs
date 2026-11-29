//! Compacts the conversation when it outgrows the context window.
//!
//! Supports a 3-tier self-model-resident compaction architecture:
//! - **Tier 0**: Deterministic observation masking (`/compact --fast`, 0 LLM calls)
//!   and pre-pruning of stale tool outputs + thinking blocks before summarization.
//! - **Tier 1**: Self-model compaction (`InBand` with thinking off + max_tokens cap,
//!   or `Standalone` / `AdaptiveSelfModel` with Tier-0 pre-pruning, `tools: []`,
//!   thinking off, max_tokens cap, and head-only tail preservation).
//! - **Tier 2**: Opt-in self-model hot-cache rolling delta checkpoints generated
//!   post-turn without mutating `messages`, enabling instant (< 10 ms) compaction swaps.

mod layout;
pub mod rolling;
pub mod warmer;

use std::sync::Arc;

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use oi_kit_context_management::{
    build_micro_compacted_conversation, build_micro_compacted_conversation_preserving_tail,
    prune_messages_for_compaction, summarize_with_config, summary_message, CompactionModel,
    PruneConfig, Templates, TokenEstimator,
};
use oi_kit_provider_types::conversation::message::{
    Message, MessageContent, MessageErrorKind, MessageMetadata, SystemNotificationType,
};
use oi_kit_provider_types::conversation::{unanswered_tool_requests, Conversation, EffectiveRole};
use oi_kit_provider_types::errors::ProviderError;
use rmcp::model::Role;

use crate::command::Command;
use crate::inference::InferenceEffect;
use crate::machine::MachineSession;
use crate::operation::{
    applied, ends_turn, last_effective_role, messages_since_kickoff, not_applicable,
    trailing_error, yielded_with, ConversationEffect, Emitter, Operation, OperationResult,
};
use layout::{compacted_conversation, latest_prompt};
pub use layout::{
    compacted_conversation_with_tail, find_tail_split_index, CONVERSATION_CONTINUATION_TEXT,
    MANUAL_COMPACT_CONTINUATION_TEXT, TOOL_LOOP_CONTINUATION_TEXT,
};
pub use rolling::{
    InstantSwapCheck, RollingCheckpoint, RollingCheckpointConfig, ROLLING_CHECKPOINT_EXTENSION_KEY,
    ROLLING_CHECKPOINT_EXTENSION_NAME, ROLLING_CHECKPOINT_VERSION,
};
pub use warmer::{
    is_local_zero_cost_endpoint, DisableReason, ServerCapability, SlotProbe, TurnTelemetry,
    WarmerConfig, WarmerController, WarmerMode, WarmerSkipReason, WarmerState, WarmupExecutor,
};

const NAME: &str = "compaction";
const REQUEST_NOTE: &str = "request";
const MANUAL_NOTE: &str = "manual";
const PROMPT_NOTE: &str = "prompt";
const COMPACTION_THINKING_TEXT: &str = "Compacting the conversation...";
const COMPACTION_COMPLETE_TEXT: &str = "Compaction complete";

pub const MAX_CONTEXT_ERROR_COMPACTIONS: usize = 2;

pub trait CompactionEffect: InferenceEffect + From<ConversationEffect> {
    /// Hosts that store messages individually can override this to update them in place.
    fn compact(conversation: Conversation) -> Self {
        Self::from(ConversationEffect::ReplaceConversation(conversation))
    }

    /// Hosts that persist extension state can override this to store rolling
    /// compaction checkpoints without mutating conversation messages.
    fn set_extension_state(_key: &'static str, _value: serde_json::Value) -> Option<Self> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionMode {
    /// Append compaction request onto live prefix (hot KV cache), with thinking off & max_tokens cap.
    InBand,
    /// Tier-0 pre-pruned standalone call on self-model with tools=[] + thinking off + max_tokens cap.
    Standalone,
    /// Smart self-model cascade: Tier-2 instant swap if fresh rolling checkpoint exists ->
    /// else Tier-0 pre-pruned Standalone on self-model (tools=[], thinking off) ->
    /// with `/compact --fast` exposing pure Tier-0 micro-compaction.
    AdaptiveSelfModel,
}

pub const AUTO_FAST_NOTE: &str = "auto_fast";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoFastCompactMode {
    /// Opportunistic verified-warm-head swap (local multi-slot) + hysteresis-gated
    /// Tier-0 escalation before full compaction at the proactive threshold (all providers).
    #[default]
    Auto,
    /// Opportunistic verified-warm-head swap only; never intercepts threshold compaction.
    Warm,
    /// Proactive threshold Tier-0 escalation only; never swaps opportunistically mid-session.
    Threshold,
    /// Manual `/compact --fast` only.
    Off,
}

impl AutoFastCompactMode {
    pub fn allows_warm(self) -> bool {
        matches!(self, Self::Auto | Self::Warm)
    }

    pub fn allows_threshold(self) -> bool {
        matches!(self, Self::Auto | Self::Threshold)
    }
}

impl std::fmt::Display for AutoFastCompactMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto (warm + threshold)"),
            Self::Warm => write!(f, "warm only"),
            Self::Threshold => write!(f, "threshold only"),
            Self::Off => write!(f, "off"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoFastCompactConfig {
    pub mode: AutoFastCompactMode,
    /// Minimum Tier-0 character savings ratio (`0.0..=1.0`) required to preempt
    /// full LLM compaction at the proactive auto-compaction threshold.
    pub min_threshold_savings_ratio: f64,
    /// Required post-prune headroom below `threshold` (e.g. `0.15` means at `0.80`
    /// threshold, post-prune usage must drop to `<= 0.65`) to prevent double-invalidation thrash.
    pub threshold_headroom_ratio: f64,
}

impl Default for AutoFastCompactConfig {
    fn default() -> Self {
        Self {
            mode: AutoFastCompactMode::Auto,
            min_threshold_savings_ratio: 0.35,
            threshold_headroom_ratio: 0.15,
        }
    }
}

impl AutoFastCompactConfig {
    pub fn allows_warm(&self) -> bool {
        self.mode.allows_warm()
    }

    pub fn allows_threshold(&self) -> bool {
        self.mode.allows_threshold()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactionConfig {
    pub mode: CompactionMode,
    pub max_output_tokens: u32,
    pub keep_tail_turns: usize,
    pub preprune_standalone: bool,
    pub strip_tools_inband: bool,
    pub prune: PruneConfig,
    pub rolling: RollingCheckpointConfig,
    pub auto_fast: AutoFastCompactConfig,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            mode: CompactionMode::InBand,
            max_output_tokens: 2048,
            keep_tail_turns: 2,
            preprune_standalone: true,
            strip_tools_inband: false,
            prune: PruneConfig::default(),
            rolling: RollingCheckpointConfig::default(),
            auto_fast: AutoFastCompactConfig::default(),
        }
    }
}

pub struct CompactionOperation {
    model: Arc<dyn CompactionModel>,
    estimator: Arc<dyn TokenEstimator>,
    templates: Templates,
    context_limit: usize,
    threshold: f64,
    config: CompactionConfig,
    compact_command: bool,
    warmer: Option<Arc<WarmerController>>,
    shared_prefix: Option<crate::inference::SharedInferencePrefix>,
}

fn is_compaction_request(message: &Message) -> bool {
    message
        .metadata
        .operation_note(NAME, REQUEST_NOTE)
        .is_some()
}

pub fn awaits_compaction_reply(conversation: &Conversation) -> bool {
    conversation
        .messages()
        .iter()
        .rev()
        .find(|message| message.is_agent_visible())
        .is_some_and(is_compaction_request)
}

async fn agent_visible_tokens(estimator: &dyn TokenEstimator, messages: &[Message]) -> i64 {
    let visible = Conversation::new_unvalidated(messages.to_vec()).agent_visible_messages();
    estimator.count_chat_tokens("", &visible).await as i64
}

/// Reported usage stops at the inference that requested the tools; their results
/// are not counted until the next request.
async fn unreported_tool_tokens(
    conversation: &Conversation,
    estimator: &dyn TokenEstimator,
) -> Result<i64> {
    let messages = conversation.messages();
    if last_effective_role(messages)? != EffectiveRole::Tool {
        return Ok(0);
    }
    let after_request = messages
        .iter()
        .rposition(Message::is_tool_call)
        .map_or(0, |index| index + 1);
    Ok(agent_visible_tokens(estimator, &messages[after_request..]).await)
}

pub async fn proactive_compaction_tokens<S: MachineSession + ?Sized>(
    session: &S,
    conversation: &Conversation,
    estimator: &dyn TokenEstimator,
    context_limit: usize,
    threshold: f64,
) -> Result<Option<i64>> {
    if threshold <= 0.0 || threshold >= 1.0 {
        return Ok(None);
    }
    if last_effective_role(messages_since_kickoff(conversation)?)? == EffectiveRole::Assistant {
        return Ok(None);
    }
    let tokens = match session.reported_context_tokens() {
        Some(reported) => {
            reported.saturating_add(unreported_tool_tokens(conversation, estimator).await?)
        }
        None => agent_visible_tokens(estimator, conversation.messages()).await,
    };
    Ok((tokens > 0 && tokens as f64 / context_limit as f64 > threshold).then_some(tokens))
}

/// Compacting again before the model replied would only summarize the summary.
fn replied_since_last_summary(conversation: &Conversation) -> bool {
    let messages = conversation.messages();
    let Some(summary) = messages
        .iter()
        .rposition(|message| message.is_compaction_summary() && message.is_agent_visible())
    else {
        return true;
    };
    messages[summary + 1..]
        .iter()
        .any(|message| message.role == Role::Assistant && message.metadata.inference.is_some())
}

/// Operations ahead of tool execution may answer part of a tool batch; archiving
/// the rest of the requests would orphan their results.
fn has_outstanding_tool_calls(messages: &[Message]) -> bool {
    unanswered_tool_requests(messages).next().is_some()
}

fn has_history_beyond_prompt(messages: &[Message]) -> bool {
    let prompt = latest_prompt(messages);
    messages.iter().enumerate().any(|(index, message)| {
        Some(index) != prompt && message.is_agent_visible() && !message.is_turn_context()
    })
}

fn is_archived(message: &Message) -> bool {
    !message.is_turn_context() && message.error_kind().is_none()
}

fn message_id(message: &Message) -> Result<String> {
    message
        .id
        .clone()
        .ok_or_else(|| anyhow!("persisted message has no id"))
}

fn set_visibility(
    message: &Message,
    user_visible: bool,
    agent_visible: bool,
) -> Result<ConversationEffect> {
    Ok(ConversationEffect::SetMessageVisibility {
        message_id: message_id(message)?,
        user_visible,
        agent_visible,
    })
}

fn hidden_prompt(messages: &[Message], request_index: usize) -> Option<usize> {
    messages[..request_index]
        .iter()
        .rposition(|message| !message.is_turn_context())
        .filter(|&index| {
            let message = &messages[index];
            message.metadata.operation_note(NAME, PROMPT_NOTE).is_some()
                && !message.is_agent_visible()
        })
}

fn compaction_failure_message(error: &anyhow::Error) -> Message {
    let provider_error = error.downcast_ref::<ProviderError>();
    if let Some(err @ ProviderError::CreditsExhausted { .. }) = provider_error {
        return Message::from_provider_error(err);
    }
    Message::assistant().with_error(
        provider_error.map_or(MessageErrorKind::Other, MessageErrorKind::from),
        format!(
            "Ran into this error trying to compact: {error}.\n\n\
             Please try again or create a new session"
        ),
    )
}

fn complete_message() -> Message {
    Message::assistant()
        .with_text(COMPACTION_COMPLETE_TEXT)
        .with_visibility(true, false)
}

fn is_fast_compact_arg(arguments: &str) -> bool {
    arguments
        .split_whitespace()
        .any(|arg| arg == "--fast" || arg == "fast")
}

impl CompactionOperation {
    pub fn new(
        model: Arc<dyn CompactionModel>,
        estimator: Arc<dyn TokenEstimator>,
        context_limit: usize,
        threshold: f64,
    ) -> Self {
        Self {
            model,
            estimator,
            templates: Templates::default(),
            context_limit,
            threshold,
            config: CompactionConfig::default(),
            compact_command: false,
            warmer: None,
            shared_prefix: None,
        }
    }

    pub fn with_warmer(mut self, warmer: Option<Arc<WarmerController>>) -> Self {
        self.warmer = warmer;
        self
    }

    pub fn with_shared_prefix(mut self, prefix: crate::inference::SharedInferencePrefix) -> Self {
        self.shared_prefix = Some(prefix);
        self
    }

    pub fn with_templates(mut self, templates: Templates) -> Self {
        self.templates = templates;
        self
    }

    pub fn with_mode(mut self, mode: CompactionMode) -> Self {
        self.config.mode = mode;
        self
    }

    pub fn with_config(mut self, config: CompactionConfig) -> Self {
        self.config = config;
        self
    }

    pub fn with_compact_command(mut self) -> Self {
        self.compact_command = true;
        self
    }

    fn request_message(&self, manual: bool) -> Message {
        let mut request = Message::user()
            .with_text(&self.templates.request)
            .with_metadata(MessageMetadata::agent_only());
        request.metadata.hide_response = true;
        request
            .metadata
            .set_operation_note(NAME, REQUEST_NOTE, serde_json::Value::Bool(true));
        request
            .metadata
            .set_operation_note(NAME, MANUAL_NOTE, serde_json::Value::Bool(manual));
        request
    }

    fn request_effects<E: CompactionEffect>(
        &self,
        messages: &[Message],
        manual: bool,
    ) -> Result<Vec<E>> {
        let mut effects = Vec::new();
        if !manual && last_effective_role(messages)? == EffectiveRole::User {
            if let Some(prompt) = latest_prompt(messages).map(|index| &messages[index]) {
                effects.push(E::from(set_visibility(
                    prompt,
                    prompt.is_user_visible(),
                    false,
                )?));
                effects.push(E::from(ConversationEffect::SetMessageOperationNote {
                    message_id: message_id(prompt)?,
                    operation: NAME.to_string(),
                    key: PROMPT_NOTE.to_string(),
                    value: serde_json::Value::Bool(true),
                }));
            }
        }
        effects.push(E::from(self.request_message(manual)));
        Ok(effects)
    }

    fn abandon<E: CompactionEffect>(messages: &[Message], request_index: usize) -> Result<Vec<E>> {
        let tail = &messages[request_index..];
        let mut effects = tail
            .iter()
            .filter(|message| is_archived(message))
            .map(|message| set_visibility(message, false, false).map(E::from))
            .collect::<Result<Vec<_>>>()?;
        if let Some(prompt) = hidden_prompt(messages, request_index) {
            let prompt = &messages[prompt];
            effects.push(E::from(set_visibility(
                prompt,
                prompt.is_user_visible(),
                true,
            )?));
        }
        Ok(effects)
    }

    fn announce(&self, emit: &Emitter) {
        let threshold_k_tokens = (self.context_limit as f64 * self.threshold / 1000.0) as usize;
        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::InlineMessage,
            format!(
                "Exceeded auto-compact threshold of {threshold_k_tokens}k tokens. \
                 Performing auto-compaction..."
            ),
        ));
        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::ThinkingMessage,
            COMPACTION_THINKING_TEXT,
        ));
    }

    #[allow(clippy::too_many_arguments)]
    async fn standalone<E: CompactionEffect>(
        &self,
        messages: &[Message],
        end: usize,
        request_index: Option<usize>,
        prompt: Option<usize>,
        manual: bool,
        keep_tail_turns_override: Option<usize>,
        seed_checkpoint: Option<(Message, usize)>,
        before: Vec<E>,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let keep_tail = keep_tail_turns_override.unwrap_or(self.config.keep_tail_turns);
        let split_index = find_tail_split_index(messages, end, keep_tail);
        let head_end = split_index.min(end);

        let summarizable = match seed_checkpoint {
            Some((cp_summary, cp_idx)) if cp_idx < head_end => {
                let mut combined = vec![cp_summary];
                combined.extend(
                    Conversation::new_unvalidated(
                        messages[cp_idx + 1..head_end]
                            .iter()
                            .filter(|message| !message.is_turn_context())
                            .cloned(),
                    )
                    .agent_visible_messages(),
                );
                combined
            }
            _ => Conversation::new_unvalidated(
                messages[..head_end]
                    .iter()
                    .filter(|message| !message.is_turn_context())
                    .cloned(),
            )
            .agent_visible_messages(),
        };

        let prune_cfg = self
            .config
            .preprune_standalone
            .then_some(&self.config.prune);
        let mut effects = before;
        match summarize_with_config(
            self.model.as_ref(),
            Some(self.estimator.as_ref()),
            &self.templates,
            &summarizable,
            prune_cfg,
        )
        .await
        {
            Ok(summary) => {
                effects.push(E::record_usage(summary.usage));
                self.complete_with_split(
                    messages,
                    end,
                    split_index,
                    request_index,
                    summary.message,
                    prompt,
                    manual,
                    effects,
                    emit,
                )
            }
            Err(error) => {
                if let Some(request_index) = request_index {
                    effects.extend(Self::abandon(messages, request_index)?);
                }
                effects.push(E::from(emit.message(compaction_failure_message(&error))));
                yielded_with(effects)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn complete<E: CompactionEffect>(
        &self,
        messages: &[Message],
        end: usize,
        request_index: Option<usize>,
        summary: Message,
        prompt: Option<usize>,
        manual: bool,
        effects: Vec<E>,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        self.complete_with_split(
            messages,
            end,
            end,
            request_index,
            summary,
            prompt,
            manual,
            effects,
            emit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_with_split<E: CompactionEffect>(
        &self,
        messages: &[Message],
        end: usize,
        split_index: usize,
        request_index: Option<usize>,
        summary: Message,
        prompt: Option<usize>,
        manual: bool,
        mut effects: Vec<E>,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let mut compacted = if split_index < end {
            compacted_conversation_with_tail(messages, end, split_index, summary, prompt, manual)
        } else {
            compacted_conversation(messages, end, summary, prompt, manual)
        };
        if let Some(request_index) = request_index {
            let tail = &messages[request_index..];
            for (offset, _) in tail
                .iter()
                .enumerate()
                .filter(|(_, message)| is_archived(message))
            {
                compacted.messages_mut()[request_index + offset]
                    .metadata
                    .user_visible = false;
            }
        }
        effects.push(E::compact(compacted));
        if manual {
            effects.push(E::from(emit.message(complete_message())));
            return yielded_with(effects);
        }
        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::InlineMessage,
            COMPACTION_COMPLETE_TEXT,
        ));
        applied(effects)
    }

    async fn harvest<E: CompactionEffect>(
        &self,
        conversation: &Conversation,
        request_index: usize,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let messages = conversation.messages();
        let request = &messages[request_index];
        let manual = request
            .metadata
            .operation_note(NAME, MANUAL_NOTE)
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let replies: Vec<&Message> = messages[request_index + 1..]
            .iter()
            .filter(|message| message.role == Role::Assistant && message.error_kind().is_none())
            .collect();

        if let Some(kind) = trailing_error(conversation) {
            if kind != MessageErrorKind::ContextLengthExceeded {
                let mut effects = Self::abandon(messages, request_index)?;
                if let Some(error) = conversation.last() {
                    let mut shown = error.clone();
                    shown.id = None;
                    shown.metadata.user_visible = true;
                    effects.push(E::from(emit.message(shown)));
                }
                return applied(effects);
            }
        } else if replies.is_empty() {
            return not_applicable();
        }
        let prompt = if manual {
            None
        } else {
            hidden_prompt(messages, request_index)
                .or_else(|| latest_prompt(&messages[..request_index]))
        };

        let text = replies
            .iter()
            .flat_map(|message| message.content.iter())
            .filter_map(MessageContent::as_text)
            .collect::<Vec<_>>()
            .join("\n");
        let unusable = trailing_error(conversation).is_some()
            || text.trim().is_empty()
            || replies.iter().any(|message| {
                message.is_tool_call() || message.metadata.output_token_limit_reached
            });
        if unusable {
            let keep_tail_override =
                if trailing_error(conversation) == Some(MessageErrorKind::ContextLengthExceeded) {
                    Some(0)
                } else {
                    None
                };
            return self
                .standalone(
                    messages,
                    request_index,
                    Some(request_index),
                    prompt,
                    manual,
                    keep_tail_override,
                    None,
                    Vec::new(),
                    emit,
                )
                .await;
        }
        let summary = summary_message(&text, &self.templates.summary);
        self.complete(
            messages,
            request_index,
            Some(request_index),
            summary,
            prompt,
            manual,
            Vec::new(),
            emit,
        )
    }

    fn maybe_auto_fast_compact_warm<E: CompactionEffect>(
        &self,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<Option<OperationResult<E>>> {
        if !self.config.auto_fast.allows_warm() {
            return Ok(None);
        }
        let (Some(warmer), Some(shared_prefix)) = (&self.warmer, &self.shared_prefix) else {
            return Ok(None);
        };
        let messages = conversation.messages();
        let turn = messages_since_kickoff(conversation)?;
        let turn_start = messages.len().saturating_sub(turn.len());
        if turn_start == 0 {
            return Ok(None);
        }

        // Must be at user-turn kickoff: last effective role is user, no agent-visible assistant reply, no outstanding tools
        if last_effective_role(turn)? != EffectiveRole::User
            || turn.iter().any(|m| m.role == Role::Assistant && m.is_agent_visible())
            || has_outstanding_tool_calls(messages)
        {
            return Ok(None);
        }

        // Anti-loop check: already auto-fast-compacted in this kickoff
        if turn
            .iter()
            .any(|m| m.metadata.operation_note(NAME, AUTO_FAST_NOTE).is_some())
        {
            return Ok(None);
        }

        let pre_turn_visible =
            Conversation::new_unvalidated(messages[..turn_start].to_vec()).agent_visible_messages();

        let (system_prompt, tools) = {
            let Ok(guard) = shared_prefix.lock() else {
                return Ok(None);
            };
            let Some(snapshot) = guard.as_ref() else {
                return Ok(None);
            };
            (snapshot.system_prompt.clone(), snapshot.tools.clone())
        };

        if !warmer.is_warm_for(
            &system_prompt,
            &tools,
            &pre_turn_visible,
            &self.config.prune,
        ) {
            return Ok(None);
        }

        let fast_prune_cfg = PruneConfig {
            keep_thinking_turns: usize::MAX,
            ..self.config.prune
        };
        let (mut compacted, stats) =
            build_micro_compacted_conversation_preserving_tail(messages, turn_start, &fast_prune_cfg);

        if stats.tool_responses_masked == 0 {
            return Ok(None);
        }

        // Stamp AUTO_FAST_NOTE on the last message (the preserved user prompt)
        if let Some(last) = compacted.messages_mut().last_mut() {
            last.metadata
                .set_operation_note(NAME, AUTO_FAST_NOTE, serde_json::Value::Bool(true));
        }

        warmer.consume_warm_head();

        let orig_kb = stats.original_chars as f64 / 1024.0;
        let pruned_kb = stats.pruned_chars as f64 / 1024.0;
        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::InlineMessage,
            format!(
                "🫠 Auto fast-compacted (warm cache): {orig_kb:.1} KB -> {pruned_kb:.1} KB ({} tool outputs masked, thinking intact)",
                stats.tool_responses_masked
            ),
        ));

        Ok(Some(applied([E::compact(compacted)])?))
    }

    async fn maybe_auto_fast_compact_threshold<E: CompactionEffect>(
        &self,
        conversation: &Conversation,
        current_tokens: i64,
        emit: &Emitter,
    ) -> Result<Option<OperationResult<E>>> {
        if !self.config.auto_fast.allows_threshold() {
            return Ok(None);
        }
        let messages = conversation.messages();
        let turn = messages_since_kickoff(conversation)?;
        if turn
            .iter()
            .any(|m| m.metadata.operation_note(NAME, AUTO_FAST_NOTE).is_some())
        {
            return Ok(None);
        }

        let turn_start = messages.len().saturating_sub(turn.len());
        let prune_end = if last_effective_role(turn)? == EffectiveRole::User
            && !turn.iter().any(|m| m.role == Role::Assistant && m.is_agent_visible())
        {
            turn_start
        } else {
            messages.len()
        };

        let visible_head =
            Conversation::new_unvalidated(messages[..prune_end].to_vec()).agent_visible_messages();

        let fast_prune_cfg = PruneConfig {
            keep_thinking_turns: usize::MAX,
            ..self.config.prune
        };
        let pruned = prune_messages_for_compaction(&visible_head, &fast_prune_cfg);
        if pruned.stats.tool_responses_masked == 0 {
            return Ok(None);
        }

        let savings_ratio =
            1.0 - (pruned.stats.pruned_chars as f64 / pruned.stats.original_chars.max(1) as f64);
        if savings_ratio < self.config.auto_fast.min_threshold_savings_ratio {
            return Ok(None);
        }

        let pre_tok = self.estimator.count_chat_tokens("", &visible_head).await as i64;
        let post_tok = self.estimator.count_chat_tokens("", &pruned.messages).await as i64;
        let removed_tok = pre_tok.saturating_sub(post_tok);
        let estimated_post_total = current_tokens.saturating_sub(removed_tok).max(post_tok);
        let post_ratio = estimated_post_total as f64 / self.context_limit.max(1) as f64;

        let max_allowed_post_ratio =
            (self.threshold - self.config.auto_fast.threshold_headroom_ratio).max(0.0);
        if post_ratio > max_allowed_post_ratio {
            return Ok(None);
        }

        let (mut compacted, stats) =
            build_micro_compacted_conversation_preserving_tail(messages, prune_end, &fast_prune_cfg);

        if stats.tool_responses_masked == 0 {
            return Ok(None);
        }

        if let Some(last) = compacted.messages_mut().last_mut() {
            last.metadata
                .set_operation_note(NAME, AUTO_FAST_NOTE, serde_json::Value::Bool(true));
        }

        if let Some(warmer) = &self.warmer {
            warmer.consume_warm_head();
        }

        let orig_kb = stats.original_chars as f64 / 1024.0;
        let pruned_kb = stats.pruned_chars as f64 / 1024.0;
        emit.message(Message::assistant().with_system_notification(
            SystemNotificationType::InlineMessage,
            format!(
                "Auto fast-compacted at threshold: {orig_kb:.1} KB -> {pruned_kb:.1} KB ({} tool outputs masked, thinking intact) — skipped full LLM summarization",
                stats.tool_responses_masked
            ),
        ));

        Ok(Some(applied([E::compact(compacted)])?))
    }

    async fn fast_micro_compact<E: CompactionEffect>(
        &self,
        conversation: &Conversation,
        command_hidden: E,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let messages = conversation.messages();
        let end = messages.len().saturating_sub(1);
        let fast_prune_cfg = PruneConfig {
            keep_thinking_turns: usize::MAX,
            ..self.config.prune
        };
        let (compacted, stats) = build_micro_compacted_conversation(messages, end, &fast_prune_cfg);
        let orig_kb = stats.original_chars as f64 / 1024.0;
        let pruned_kb = stats.pruned_chars as f64 / 1024.0;
        let status_text = if stats.tool_responses_masked == 0 && stats.thinking_blocks_stripped == 0
        {
            format!(
                "Fast micro-compaction complete: no oversized tool outputs or stale thinking blocks to prune ({orig_kb:.1} KB)"
            )
        } else {
            format!(
                "Fast micro-compaction complete: pruned {orig_kb:.1} KB -> {pruned_kb:.1} KB ({} tool outputs masked, thinking intact)",
                stats.tool_responses_masked
            )
        };
        let status_msg = Message::assistant()
            .with_text(status_text)
            .with_visibility(true, false);

        if let Some(warmer) = &self.warmer {
            warmer.consume_warm_head();
        }

        let mut effects = vec![command_hidden];
        if stats.tool_responses_masked > 0 || stats.thinking_blocks_stripped > 0 {
            effects.push(E::compact(compacted));
        }
        effects.push(E::from(emit.message(status_msg)));
        yielded_with(effects)
    }

    async fn compact<S: MachineSession, E: CompactionEffect>(
        &self,
        arguments: &str,
        session: &S,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let command_message = messages_since_kickoff(conversation)?
            .first()
            .ok_or_else(|| anyhow!("compact command conversation has no kickoff message"))?;
        let command_hidden = E::from(set_visibility(command_message, true, false)?);

        if is_fast_compact_arg(arguments) {
            return self
                .fast_micro_compact(conversation, command_hidden, emit)
                .await;
        }

        let messages = conversation.messages();
        let end = messages.len().saturating_sub(1);

        // Tier 2 instant swap check when rolling checkpoints are enabled or in AdaptiveSelfModel mode.
        let mut seed_checkpoint = None;
        if self.config.rolling.enabled || self.config.mode == CompactionMode::AdaptiveSelfModel {
            let existing =
                rolling::load_checkpoint(session.extension_state(ROLLING_CHECKPOINT_EXTENSION_KEY));
            match rolling::try_instant_swap(
                existing.as_ref(),
                messages,
                end,
                self.estimator.as_ref(),
                &self.config.rolling,
            )
            .await
            {
                InstantSwapCheck::Ready {
                    summary_message,
                    split_index,
                } => {
                    return self.complete_with_split(
                        messages,
                        end,
                        split_index,
                        None,
                        summary_message,
                        None,
                        true,
                        vec![command_hidden],
                        emit,
                    );
                }
                InstantSwapCheck::DeltaTooLarge {
                    summary_message,
                    checkpoint_index,
                } => {
                    seed_checkpoint = Some((summary_message, checkpoint_index));
                }
                InstantSwapCheck::Unavailable => {}
            }
        }

        match self.config.mode {
            CompactionMode::InBand => {
                applied([command_hidden, E::from(self.request_message(true))])
            }
            CompactionMode::Standalone | CompactionMode::AdaptiveSelfModel => {
                self.standalone(
                    messages,
                    end,
                    None,
                    None,
                    true,
                    None,
                    seed_checkpoint,
                    vec![command_hidden],
                    emit,
                )
                .await
            }
        }
    }

    async fn maybe_run_rolling_checkpoint<S: MachineSession, E: CompactionEffect>(
        &self,
        session: &S,
        conversation: &Conversation,
    ) -> Result<OperationResult<E>> {
        if !self.config.rolling.enabled {
            return not_applicable();
        }
        let messages = conversation.messages();
        if !ends_turn(messages) || has_outstanding_tool_calls(messages) {
            return not_applicable();
        }

        let existing =
            rolling::load_checkpoint(session.extension_state(ROLLING_CHECKPOINT_EXTENSION_KEY));
        let Some(pending) = rolling::check_needs_checkpoint(
            messages,
            existing.as_ref(),
            self.estimator.as_ref(),
            &self.config.rolling,
        )
        .await
        else {
            return not_applicable();
        };

        // Append the rolling checkpoint request onto a clone of the live agent-visible
        // conversation (preserving turn_context messages) so the self-model's KV cache
        // prefix matches the completed turn verbatim, without mutating `messages` in the
        // persisted session.
        let mut checkpoint_messages =
            Conversation::new_unvalidated(messages.to_vec()).agent_visible_messages();
        checkpoint_messages
            .push(Message::user().with_text(&self.templates.rolling_checkpoint_request));

        let Ok((response, usage)) = self
            .model
            .complete_rolling(
                "",
                &checkpoint_messages,
                Some(self.config.rolling.max_output_tokens),
            )
            .await
        else {
            // Best-effort background checkpoint: never fail the user's completed turn.
            return not_applicable();
        };

        let raw_text = response.as_concat_text();
        if raw_text.trim().is_empty() {
            return not_applicable();
        }
        let rendered_msg = summary_message(&raw_text, &self.templates.summary);
        let rendered_summary = rendered_msg.as_concat_text();
        let summary_tokens = self.estimator.count_text_tokens(&rendered_summary).await;

        let checkpoint = RollingCheckpoint {
            up_to_message_id: pending.up_to_message_id,
            rendered_summary,
            summary_tokens,
            covered_tokens: pending.delta_tokens,
            created_at: rolling::now_unix_seconds(),
        };
        let value = serde_json::to_value(&checkpoint)?;
        let Some(state_effect) = E::set_extension_state(ROLLING_CHECKPOINT_EXTENSION_KEY, value)
        else {
            return not_applicable();
        };

        applied([E::record_usage(usage), state_effect])
    }

    fn stale_request_effects<E: CompactionEffect>(
        conversation: &Conversation,
        request_index: usize,
    ) -> Result<Vec<E>> {
        let turn_start = conversation.len() - messages_since_kickoff(conversation)?.len();
        Self::abandon(&conversation.messages()[..turn_start], request_index)
    }
}

#[async_trait]
impl<S: MachineSession, E: CompactionEffect> Operation<S, E> for CompactionOperation {
    fn name(&self) -> &'static str {
        NAME
    }

    async fn commands(&self, _session: &S) -> Result<Vec<Command<'_, S, E>>> {
        if !self.compact_command {
            return Ok(Vec::new());
        }
        let mut compact =
            Command::new("compact", "Compact the conversation history", move |call| {
                Box::pin(self.compact(call.arguments, call.session, call.conversation, call.emit))
            });
        compact.aliases.push("summarize".to_string());
        compact.input_hint = Some("[--fast]".to_string());
        Ok(vec![compact])
    }

    async fn run(
        &self,
        session: &S,
        conversation: &Conversation,
        emit: &Emitter,
    ) -> Result<OperationResult<E>> {
        let messages = conversation.messages();
        if let Some(request_index) = messages
            .iter()
            .rposition(|message| message.is_agent_visible() && is_compaction_request(message))
        {
            let turn_start = conversation.len() - messages_since_kickoff(conversation)?.len();
            if request_index < turn_start {
                return applied(Self::stale_request_effects(conversation, request_index)?);
            }
            return self.harvest(conversation, request_index, emit).await;
        }

        if trailing_error(conversation) == Some(MessageErrorKind::ContextLengthExceeded) {
            let context_errors = messages_since_kickoff(conversation)?
                .iter()
                .filter(|message| {
                    message.error_kind() == Some(MessageErrorKind::ContextLengthExceeded)
                })
                .count();
            if context_errors > MAX_CONTEXT_ERROR_COMPACTIONS {
                return not_applicable();
            }
            self.announce(emit);
            return self
                .standalone(
                    messages,
                    messages.len(),
                    None,
                    latest_prompt(messages),
                    false,
                    Some(0),
                    None,
                    Vec::new(),
                    emit,
                )
                .await;
        }

        if let Some(result) = self.maybe_auto_fast_compact_warm(conversation, emit)? {
            return Ok(result);
        }

        // If this kickoff was already auto-fast-compacted (e.g. by warm swap or threshold),
        // do not run proactive full summarization in the same kickoff.
        if messages_since_kickoff(conversation)?
            .iter()
            .any(|m| m.metadata.operation_note(NAME, AUTO_FAST_NOTE).is_some())
        {
            return self
                .maybe_run_rolling_checkpoint(session, conversation)
                .await;
        }

        let proactive_tokens = proactive_compaction_tokens(
            session,
            conversation,
            self.estimator.as_ref(),
            self.context_limit,
            self.threshold,
        )
        .await?;

        let Some(current_tokens) = proactive_tokens else {
            return self
                .maybe_run_rolling_checkpoint(session, conversation)
                .await;
        };

        if !replied_since_last_summary(conversation)
            || !has_history_beyond_prompt(messages)
            || has_outstanding_tool_calls(messages_since_kickoff(conversation)?)
        {
            return self
                .maybe_run_rolling_checkpoint(session, conversation)
                .await;
        }

        if let Some(result) = self
            .maybe_auto_fast_compact_threshold(conversation, current_tokens, emit)
            .await?
        {
            return Ok(result);
        }

        self.announce(emit);

        // Tier 2 instant swap check on proactive auto-compaction.
        let mut seed_checkpoint = None;
        if self.config.rolling.enabled || self.config.mode == CompactionMode::AdaptiveSelfModel {
            let existing =
                rolling::load_checkpoint(session.extension_state(ROLLING_CHECKPOINT_EXTENSION_KEY));
            match rolling::try_instant_swap(
                existing.as_ref(),
                messages,
                messages.len(),
                self.estimator.as_ref(),
                &self.config.rolling,
            )
            .await
            {
                InstantSwapCheck::Ready {
                    summary_message,
                    split_index,
                } => {
                    return self.complete_with_split(
                        messages,
                        messages.len(),
                        split_index,
                        None,
                        summary_message,
                        latest_prompt(messages),
                        false,
                        Vec::new(),
                        emit,
                    );
                }
                InstantSwapCheck::DeltaTooLarge {
                    summary_message,
                    checkpoint_index,
                } => {
                    seed_checkpoint = Some((summary_message, checkpoint_index));
                }
                InstantSwapCheck::Unavailable => {}
            }
        }

        match self.config.mode {
            CompactionMode::InBand => applied(self.request_effects(messages, false)?),
            CompactionMode::Standalone | CompactionMode::AdaptiveSelfModel => {
                self.standalone(
                    messages,
                    messages.len(),
                    None,
                    latest_prompt(messages),
                    false,
                    None,
                    seed_checkpoint,
                    Vec::new(),
                    emit,
                )
                .await
            }
        }
    }
}
