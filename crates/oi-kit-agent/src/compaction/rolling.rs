//! Tier 2 self-model hot-cache rolling delta checkpoints.
//!
//! Generates incremental summaries post-turn on the active self-model without
//! mutating `messages` (preserving the live KV cache prefix), enabling instant
//! (< 10 ms) compaction swaps when the un-checkpointed tail is within budget.

use std::time::{SystemTime, UNIX_EPOCH};

use oi_kit_context_management::TokenEstimator;
use oi_kit_provider_types::conversation::message::{Message, MessageMetadata};
use oi_kit_provider_types::conversation::Conversation;
use serde::{Deserialize, Serialize};

pub const ROLLING_CHECKPOINT_EXTENSION_NAME: &str = "compaction.rolling_checkpoint";
pub const ROLLING_CHECKPOINT_VERSION: &str = "v1";
pub const ROLLING_CHECKPOINT_EXTENSION_KEY: &str = "compaction.rolling_checkpoint.v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RollingCheckpoint {
    /// Message ID of the last message included in this checkpoint.
    pub up_to_message_id: String,
    /// Rendered markdown summary (`# Conversation Summary ...`) ready for direct swap.
    pub rendered_summary: String,
    /// Estimated token count of `rendered_summary`.
    pub summary_tokens: usize,
    /// Cumulative token delta covered up to `up_to_message_id`.
    pub covered_tokens: usize,
    /// Unix timestamp (seconds) when the checkpoint was generated.
    pub created_at: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RollingCheckpointConfig {
    pub enabled: bool,
    pub delta_tokens_threshold: usize,
    pub max_raw_tail_tokens: usize,
    pub max_output_tokens: u32,
}

impl Default for RollingCheckpointConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            delta_tokens_threshold: 32_000,
            max_raw_tail_tokens: 16_000,
            max_output_tokens: 1536,
        }
    }
}

/// Parse a persisted [`RollingCheckpoint`] from raw session extension JSON.
pub fn load_checkpoint(value: Option<&serde_json::Value>) -> Option<RollingCheckpoint> {
    value.and_then(|v| serde_json::from_value(v.clone()).ok())
}

/// Find the index of the checkpoint's `up_to_message_id` within `messages[..end]`,
/// ensuring that the checkpointed message is still agent-visible.
pub fn find_checkpoint_index(
    messages: &[Message],
    end: usize,
    checkpoint: &RollingCheckpoint,
) -> Option<usize> {
    let end = end.min(messages.len());
    messages[..end].iter().rposition(|msg| {
        msg.is_agent_visible() && msg.id.as_deref() == Some(checkpoint.up_to_message_id.as_str())
    })
}

/// Estimate the token count of agent-visible non-turn-context messages in a slice.
async fn estimate_visible_tokens(estimator: &dyn TokenEstimator, messages: &[Message]) -> usize {
    let visible = Conversation::new_unvalidated(
        messages
            .iter()
            .filter(|m| !m.is_turn_context())
            .cloned()
            .collect::<Vec<_>>(),
    )
    .agent_visible_messages();
    if visible.is_empty() {
        return 0;
    }
    estimator.count_chat_tokens("", &visible).await
}

/// Result of checking whether a post-turn rolling checkpoint should be created.
#[derive(Debug, Clone)]
pub struct PendingRollingCheckpoint {
    pub up_to_message_id: String,
    pub delta_tokens: usize,
}

/// Check whether the un-checkpointed portion of `messages` has reached
/// `config.delta_tokens_threshold` and merits a post-turn hot-cache checkpoint.
pub async fn check_needs_checkpoint(
    messages: &[Message],
    existing: Option<&RollingCheckpoint>,
    estimator: &dyn TokenEstimator,
    config: &RollingCheckpointConfig,
) -> Option<PendingRollingCheckpoint> {
    if !config.enabled || config.delta_tokens_threshold == 0 {
        return None;
    }

    let last_visible = messages
        .iter()
        .rev()
        .find(|m| m.is_agent_visible() && !m.is_turn_context())?;
    let last_id = last_visible.id.as_deref()?;

    let delta_slice = match existing {
        Some(cp) if cp.up_to_message_id == last_id => return None,
        Some(cp) => match find_checkpoint_index(messages, messages.len(), cp) {
            Some(cp_idx) => &messages[cp_idx + 1..],
            None => messages,
        },
        None => messages,
    };

    let delta_tokens = estimate_visible_tokens(estimator, delta_slice).await;
    if delta_tokens < config.delta_tokens_threshold {
        return None;
    }

    Some(PendingRollingCheckpoint {
        up_to_message_id: last_id.to_string(),
        delta_tokens,
    })
}

/// Outcome of attempting an instant (< 10 ms, 0 LLM call) swap using a rolling checkpoint.
#[derive(Debug, Clone)]
pub enum InstantSwapCheck {
    /// A fresh checkpoint covers everything up to `split_index` and the raw tail
    /// is within `max_raw_tail_tokens`. Ready for an instant swap!
    Ready {
        summary_message: Message,
        split_index: usize,
    },
    /// A valid checkpoint exists at `checkpoint_index`, but the un-checkpointed tail
    /// exceeds `max_raw_tail_tokens`. Tier 1 can seed from `[summary_message]` plus
    /// `messages[checkpoint_index + 1..]`.
    DeltaTooLarge {
        summary_message: Message,
        checkpoint_index: usize,
    },
    /// No valid rolling checkpoint applies to the current conversation.
    Unavailable,
}

/// Inspect the persisted rolling checkpoint against `messages[..end]`.
pub async fn try_instant_swap(
    existing: Option<&RollingCheckpoint>,
    messages: &[Message],
    end: usize,
    estimator: &dyn TokenEstimator,
    config: &RollingCheckpointConfig,
) -> InstantSwapCheck {
    let Some(cp) = existing else {
        return InstantSwapCheck::Unavailable;
    };
    if cp.rendered_summary.trim().is_empty() {
        return InstantSwapCheck::Unavailable;
    }
    let Some(cp_idx) = find_checkpoint_index(messages, end, cp) else {
        return InstantSwapCheck::Unavailable;
    };

    let summary_message = Message::user()
        .with_text(cp.rendered_summary.clone())
        .with_metadata(MessageMetadata::agent_only().with_compaction_summary());

    let end = end.min(messages.len());
    let tail_start = cp_idx + 1;
    let tail_tokens = if tail_start < end {
        estimate_visible_tokens(estimator, &messages[tail_start..end]).await
    } else {
        0
    };

    if tail_tokens <= config.max_raw_tail_tokens {
        InstantSwapCheck::Ready {
            summary_message,
            split_index: tail_start,
        }
    } else {
        InstantSwapCheck::DeltaTooLarge {
            summary_message,
            checkpoint_index: cp_idx,
        }
    }
}

pub fn now_unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct CharEstimator;

    #[async_trait]
    impl TokenEstimator for CharEstimator {
        async fn count_chat_tokens(&self, system: &str, messages: &[Message]) -> usize {
            let msg_chars: usize = messages
                .iter()
                .map(|m| m.as_concat_text().chars().count())
                .sum();
            (system.chars().count() + msg_chars) / 4
        }

        async fn count_text_tokens(&self, text: &str) -> usize {
            text.chars().count() / 4
        }
    }

    fn msg_with_id(msg: Message, id: &str) -> Message {
        msg.with_id(id)
    }

    #[tokio::test]
    async fn check_needs_checkpoint_triggers_at_threshold_and_skips_when_current() {
        let messages = vec![
            msg_with_id(Message::user().with_text("a".repeat(400)), "m1"),
            msg_with_id(Message::assistant().with_text("b".repeat(400)), "m2"),
        ];
        let config = RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 150,
            max_raw_tail_tokens: 100,
            max_output_tokens: 512,
        };

        let pending = check_needs_checkpoint(&messages, None, &CharEstimator, &config)
            .await
            .expect("should trigger checkpoint");
        assert_eq!(pending.up_to_message_id, "m2");
        assert!(pending.delta_tokens >= 150);

        let cp = RollingCheckpoint {
            up_to_message_id: "m2".to_string(),
            rendered_summary: "# Conversation Summary\nDone.".to_string(),
            summary_tokens: 10,
            covered_tokens: pending.delta_tokens,
            created_at: now_unix_seconds(),
        };
        assert!(
            check_needs_checkpoint(&messages, Some(&cp), &CharEstimator, &config)
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn try_instant_swap_ready_when_tail_within_budget_and_delta_when_large() {
        let messages = vec![
            msg_with_id(Message::user().with_text("old work"), "m1"),
            msg_with_id(Message::assistant().with_text("old answer"), "m2"),
            msg_with_id(Message::user().with_text("small follow-up"), "m3"),
            msg_with_id(Message::assistant().with_text("small reply"), "m4"),
        ];
        let cp = RollingCheckpoint {
            up_to_message_id: "m2".to_string(),
            rendered_summary: "# Conversation Summary\nOld work complete.".to_string(),
            summary_tokens: 12,
            covered_tokens: 500,
            created_at: now_unix_seconds(),
        };

        let small_budget = RollingCheckpointConfig {
            enabled: true,
            delta_tokens_threshold: 100,
            max_raw_tail_tokens: 50,
            max_output_tokens: 512,
        };
        match try_instant_swap(
            Some(&cp),
            &messages,
            messages.len(),
            &CharEstimator,
            &small_budget,
        )
        .await
        {
            InstantSwapCheck::Ready {
                summary_message,
                split_index,
            } => {
                assert_eq!(split_index, 2);
                assert!(summary_message.is_compaction_summary());
                assert!(summary_message
                    .as_concat_text()
                    .contains("Old work complete."));
            }
            other => panic!("expected Ready, got {other:?}"),
        }

        let tiny_budget = RollingCheckpointConfig {
            max_raw_tail_tokens: 1,
            ..small_budget
        };
        match try_instant_swap(
            Some(&cp),
            &messages,
            messages.len(),
            &CharEstimator,
            &tiny_budget,
        )
        .await
        {
            InstantSwapCheck::DeltaTooLarge {
                checkpoint_index, ..
            } => {
                assert_eq!(checkpoint_index, 1);
            }
            other => panic!("expected DeltaTooLarge, got {other:?}"),
        }
    }
}
