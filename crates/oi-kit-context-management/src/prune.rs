//! Tier 0 deterministic observation masking for fast compaction.
//!
//! Strips stale thinking blocks and masks oversized older `ToolResponse` bodies
//! without calling an LLM, preserving all user prompts, assistant text,
//! `ToolRequest` arguments, prior compaction summaries, recent tool responses,
//! and error tails.

use std::collections::HashMap;

use oi_kit_provider_types::conversation::message::{Message, MessageContent};
use oi_kit_provider_types::conversation::Conversation;
use rmcp::model::{CallToolResult, ContentBlock, Role};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PruneConfig {
    /// Keep the last N tool responses completely unmasked.
    pub keep_recent_tool_calls: usize,
    /// Mask older tool responses whose text length exceeds this threshold.
    pub max_tool_response_chars: usize,
    /// Keep the last N assistant turns' Thinking blocks (0 for summarizer input, 2 for /compact --fast).
    pub keep_thinking_turns: usize,
    /// Number of trailing lines retained verbatim when a masked tool response is an error.
    pub error_tail_lines: usize,
}

impl Default for PruneConfig {
    fn default() -> Self {
        Self {
            keep_recent_tool_calls: 4,
            max_tool_response_chars: 800,
            keep_thinking_turns: 0,
            error_tail_lines: 15,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneStats {
    pub original_chars: usize,
    pub pruned_chars: usize,
    pub tool_responses_masked: usize,
    pub thinking_blocks_stripped: usize,
}

#[derive(Debug, Clone)]
pub struct PruneResult {
    pub messages: Vec<Message>,
    pub stats: PruneStats,
}

fn content_char_len(content: &MessageContent) -> usize {
    match content {
        MessageContent::Text(text) => text.text.chars().count(),
        MessageContent::Thinking(thinking) => thinking.thinking.chars().count(),
        MessageContent::RedactedThinking(redacted) => redacted.data.chars().count(),
        MessageContent::ToolRequest(req) => match &req.tool_call {
            Ok(call) => {
                call.name.chars().count()
                    + serde_json::to_string(&call.arguments)
                        .map(|s| s.chars().count())
                        .unwrap_or(0)
            }
            Err(err) => err.to_string().chars().count(),
        },
        MessageContent::ToolResponse(resp) => match &resp.tool_result {
            Ok(result) => tool_result_text(result).chars().count(),
            Err(err) => err.to_string().chars().count(),
        },
        MessageContent::Error(err) => err.message.chars().count(),
        MessageContent::SystemNotification(notification) => notification.msg.chars().count(),
        _ => 0,
    }
}

fn message_char_len(msg: &Message) -> usize {
    msg.content.iter().map(content_char_len).sum()
}

fn tool_result_text(result: &CallToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| block.as_text().map(|t| t.text.as_str()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Take at most `max_chars` trailing characters from `text` without slicing by byte index.
fn take_tail_chars(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    text.chars().skip(total - max_chars).collect()
}

fn format_error_tail(
    tool_name: &str,
    full_text: &str,
    char_count: usize,
    line_count: usize,
    error_tail_lines: usize,
    max_chars: usize,
) -> String {
    let all_lines: Vec<&str> = full_text.lines().collect();
    let keep = error_tail_lines.min(all_lines.len());
    let tail_joined = if keep == 0 {
        String::new()
    } else {
        let start = all_lines.len() - keep;
        all_lines[start..].join("\n")
    };
    let tail_capped = take_tail_chars(&tail_joined, max_chars);
    format!(
        "[Pruned error output: {tool_name} ({char_count} chars, {line_count} lines) — tail preserved]\n{tail_capped}"
    )
}

/// Deterministically prune stale thinking blocks and oversized older tool outputs
/// from a slice of messages.
pub fn prune_messages_for_compaction(messages: &[Message], config: &PruneConfig) -> PruneResult {
    let original_chars: usize = messages.iter().map(message_char_len).sum();

    // Map tool_call_id -> tool_name for descriptive stubs.
    let mut tool_names: HashMap<&str, &str> = HashMap::new();
    for msg in messages {
        for content in &msg.content {
            if let MessageContent::ToolRequest(req) = content {
                if let Ok(call) = &req.tool_call {
                    tool_names.insert(req.id.as_str(), call.name.as_ref());
                }
            }
        }
    }

    // Identify the indices of the last `keep_thinking_turns` assistant messages.
    let assistant_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, msg)| msg.role == Role::Assistant)
        .map(|(i, _)| i)
        .collect();
    let thinking_keep_from = assistant_indices
        .len()
        .saturating_sub(config.keep_thinking_turns);
    let kept_assistant_min_index = assistant_indices
        .get(thinking_keep_from)
        .copied()
        .unwrap_or(usize::MAX);

    // Count total ToolResponse items across all messages so we keep the last N verbatim.
    let total_tool_responses: usize = messages
        .iter()
        .flat_map(|msg| msg.content.iter())
        .filter(|c| matches!(c, MessageContent::ToolResponse(_)))
        .count();
    let keep_tool_from = total_tool_responses.saturating_sub(config.keep_recent_tool_calls);

    let mut seen_tool_responses = 0usize;
    let mut tool_responses_masked = 0usize;
    let mut thinking_blocks_stripped = 0usize;
    let mut pruned_messages = Vec::with_capacity(messages.len());

    for (msg_idx, msg) in messages.iter().enumerate() {
        // Never mutate prior compaction summaries.
        if msg.is_compaction_summary() {
            pruned_messages.push(msg.clone());
            continue;
        }

        let keep_thinking_here = msg.role == Role::Assistant && msg_idx >= kept_assistant_min_index;
        let mut new_msg = msg.clone();
        let mut new_content = Vec::with_capacity(msg.content.len());

        for content in &msg.content {
            match content {
                MessageContent::Thinking(_) | MessageContent::RedactedThinking(_) => {
                    if keep_thinking_here {
                        new_content.push(content.clone());
                    } else {
                        thinking_blocks_stripped += 1;
                    }
                }
                MessageContent::ToolResponse(resp) => {
                    let current_tool_ordinal = seen_tool_responses;
                    seen_tool_responses += 1;

                    if current_tool_ordinal >= keep_tool_from {
                        new_content.push(content.clone());
                        continue;
                    }

                    let tool_name = tool_names.get(resp.id.as_str()).copied().unwrap_or("tool");
                    match &resp.tool_result {
                        Ok(result) => {
                            let full_text = tool_result_text(result);
                            let char_count = full_text.chars().count();
                            if char_count <= config.max_tool_response_chars {
                                new_content.push(content.clone());
                            } else {
                                let line_count = full_text.lines().count();
                                let is_error = result.is_error == Some(true);
                                let replacement_text = if is_error {
                                    format_error_tail(
                                        tool_name,
                                        &full_text,
                                        char_count,
                                        line_count,
                                        config.error_tail_lines,
                                        config.max_tool_response_chars,
                                    )
                                } else {
                                    format!(
                                        "[Pruned tool output: {tool_name} ({char_count} chars, {line_count} lines, exit=ok) — re-read/re-run if needed]"
                                    )
                                };
                                let mut masked_resp = resp.clone();
                                let mut masked_result = result.clone();
                                masked_result.content = vec![ContentBlock::text(replacement_text)];
                                masked_result.structured_content = None;
                                masked_resp.tool_result = Ok(masked_result);
                                new_content.push(MessageContent::ToolResponse(masked_resp));
                                tool_responses_masked += 1;
                            }
                        }
                        Err(err) => {
                            let full_text = err.to_string();
                            let char_count = full_text.chars().count();
                            if char_count <= config.max_tool_response_chars {
                                new_content.push(content.clone());
                            } else {
                                let line_count = full_text.lines().count();
                                let replacement_text = format_error_tail(
                                    tool_name,
                                    &full_text,
                                    char_count,
                                    line_count,
                                    config.error_tail_lines,
                                    config.max_tool_response_chars,
                                );
                                let mut masked_resp = resp.clone();
                                masked_resp.tool_result =
                                    Ok(CallToolResult::error(vec![ContentBlock::text(
                                        replacement_text,
                                    )]));
                                new_content.push(MessageContent::ToolResponse(masked_resp));
                                tool_responses_masked += 1;
                            }
                        }
                    }
                }
                _ => {
                    new_content.push(content.clone());
                }
            }
        }

        // Preserve non-empty messages, or messages that originally had no content.
        if !new_content.is_empty() || msg.content.is_empty() {
            new_msg.content = new_content;
            pruned_messages.push(new_msg);
        }
    }

    let pruned_chars: usize = pruned_messages.iter().map(message_char_len).sum();
    PruneResult {
        messages: pruned_messages,
        stats: PruneStats {
            original_chars,
            pruned_chars,
            tool_responses_masked,
            thinking_blocks_stripped,
        },
    }
}

/// Build a micro-compacted [`Conversation`] for `/compact --fast`:
/// hides the original messages up to `end` from the agent (keeping them user-visible
/// for UI history) and appends agent-only pruned copies with monotonic timestamps.
pub fn build_micro_compacted_conversation(
    messages: &[Message],
    end: usize,
    config: &PruneConfig,
) -> (Conversation, PruneStats) {
    let end = end.min(messages.len());
    let visible: Vec<Message> =
        Conversation::new_unvalidated(messages[..end].to_vec()).agent_visible_messages();

    // In micro-compaction (/compact --fast and speculative warming), historical thinking
    // blocks must NEVER be stripped. Stripping middle thinking blocks alters historical turn
    // prefixes and invalidates the downstream KV cache on prefix-caching inference servers,
    // imposing a multi-minute cold-prefill stall for negligible token savings.
    let micro_cfg = PruneConfig {
        keep_thinking_turns: usize::MAX,
        ..*config
    };
    let pruned = prune_messages_for_compaction(&visible, &micro_cfg);

    if pruned.stats.tool_responses_masked == 0 && pruned.stats.thinking_blocks_stripped == 0 {
        return (Conversation::new_unvalidated(messages.to_vec()), pruned.stats);
    }

    let max_created = messages.iter().map(|m| m.created).max().unwrap_or(0);

    let mut compacted: Vec<Message> = messages
        .iter()
        .map(|message| {
            message
                .clone()
                .with_metadata(message.metadata.clone().with_agent_invisible())
        })
        .collect();

    for mut msg in pruned.messages {
        msg.id = None;
        msg.metadata.user_visible = false;
        msg.metadata.agent_visible = true;
        msg.created = msg.created.max(max_created);
        compacted.push(msg);
    }

    (Conversation::new_unvalidated(compacted), pruned.stats)
}

/// Build a micro-compacted [`Conversation`] that prunes `messages[..prune_end]`
/// while preserving `messages[prune_end..]` verbatim as agent-only copies at the
/// tail (for turn-kickoff warm-swaps and proactive Tier-0 auto-compaction).
///
/// In micro-compaction, historical thinking blocks are NEVER stripped (`keep_thinking_turns: usize::MAX`),
/// ensuring full prefix cache continuity on prefix-caching inference servers.
///
/// If zero tool outputs are masked, the original conversation is returned unmodified
/// without duplicating messages in SQLite.
pub fn build_micro_compacted_conversation_preserving_tail(
    messages: &[Message],
    prune_end: usize,
    config: &PruneConfig,
) -> (Conversation, PruneStats) {
    let prune_end = prune_end.min(messages.len());
    let visible_head: Vec<Message> =
        Conversation::new_unvalidated(messages[..prune_end].to_vec()).agent_visible_messages();

    let micro_cfg = PruneConfig {
        keep_thinking_turns: usize::MAX,
        ..*config
    };
    let pruned = prune_messages_for_compaction(&visible_head, &micro_cfg);

    if pruned.stats.tool_responses_masked == 0 && pruned.stats.thinking_blocks_stripped == 0 {
        return (Conversation::new_unvalidated(messages.to_vec()), pruned.stats);
    }

    let max_created = messages.iter().map(|m| m.created).max().unwrap_or(0);

    let mut compacted: Vec<Message> = messages
        .iter()
        .map(|message| {
            message
                .clone()
                .with_metadata(message.metadata.clone().with_agent_invisible())
        })
        .collect();

    for mut msg in pruned.messages {
        msg.id = None;
        msg.metadata.user_visible = false;
        msg.metadata.agent_visible = true;
        msg.created = msg.created.max(max_created);
        compacted.push(msg);
    }

    for tail_msg in &messages[prune_end..] {
        if tail_msg.is_agent_visible() {
            let mut clone = tail_msg.clone();
            clone.id = None;
            clone.metadata.user_visible = false;
            clone.metadata.agent_visible = true;
            clone.created = clone.created.max(max_created);
            compacted.push(clone);
        }
    }

    (Conversation::new_unvalidated(compacted), pruned.stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oi_kit_provider_types::conversation::message::MessageMetadata;
    use rmcp::model::CallToolRequestParams;

    fn make_tool_pair(id: &str, name: &str, output: &str, is_error: bool) -> (Message, Message) {
        let req = Message::assistant().with_tool_request(
            id.to_string(),
            Ok(CallToolRequestParams::new(name.to_string()).with_arguments(serde_json::Map::new())),
        );
        let result = if is_error {
            CallToolResult::error(vec![ContentBlock::text(output.to_string())])
        } else {
            CallToolResult::success(vec![ContentBlock::text(output.to_string())])
        };
        let resp = Message::user().with_tool_response(id.to_string(), Ok(result));
        (req, resp)
    }

    #[test]
    fn masks_older_large_tool_outputs_and_keeps_recent_window() {
        let big = "line of output\n".repeat(300); // 4500 chars
        let mut messages = vec![Message::user().with_text("initial user request")];
        for i in 0..6 {
            let (req, resp) = make_tool_pair(&format!("call_{i}"), "shell", &big, false);
            messages.push(req);
            messages.push(resp);
        }
        messages.push(Message::assistant().with_text("final assistant reply"));

        let config = PruneConfig {
            keep_recent_tool_calls: 2,
            max_tool_response_chars: 1500,
            keep_thinking_turns: 0,
            error_tail_lines: 15,
        };
        let result = prune_messages_for_compaction(&messages, &config);

        assert_eq!(result.stats.tool_responses_masked, 4);
        assert!(result.stats.pruned_chars < result.stats.original_chars / 2);

        // User prompt and assistant text untouched
        assert_eq!(result.messages[0].as_concat_text(), "initial user request");
        assert_eq!(
            result.messages.last().unwrap().as_concat_text(),
            "final assistant reply"
        );

        // First 4 tool responses are masked with descriptive stub; last 2 are verbatim
        let tool_texts: Vec<String> = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                MessageContent::ToolResponse(r) => {
                    r.tool_result.as_ref().ok().map(tool_result_text)
                }
                _ => None,
            })
            .collect();
        assert_eq!(tool_texts.len(), 6);
        for text in &tool_texts[..4] {
            assert!(text.starts_with("[Pruned tool output: shell ("));
            assert!(text.contains("exit=ok"));
        }
        for text in &tool_texts[4..] {
            assert_eq!(text, &big);
        }

        // All ToolRequests are preserved
        let req_count = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter(|c| matches!(c, MessageContent::ToolRequest(_)))
            .count();
        assert_eq!(req_count, 6);
    }

    #[test]
    fn preserves_small_tool_outputs_and_error_tails() {
        let small = "short ok output";
        let error_output = (1..=40)
            .map(|i| format!("error line {i}: something went wrong here with extra padding"))
            .collect::<Vec<_>>()
            .join("\n");

        let (req1, resp1) = make_tool_pair("c1", "read_file", small, false);
        let (req2, resp2) = make_tool_pair("c2", "cargo_test", &error_output, true);
        let (req3, resp3) = make_tool_pair("c3", "shell", "recent", false);
        let messages = vec![req1, resp1, req2, resp2, req3, resp3];

        let config = PruneConfig {
            keep_recent_tool_calls: 1,
            max_tool_response_chars: 500,
            keep_thinking_turns: 0,
            error_tail_lines: 5,
        };
        let result = prune_messages_for_compaction(&messages, &config);

        assert_eq!(result.stats.tool_responses_masked, 1);

        let tool_texts: Vec<String> = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                MessageContent::ToolResponse(r) => {
                    r.tool_result.as_ref().ok().map(tool_result_text)
                }
                _ => None,
            })
            .collect();
        assert_eq!(tool_texts[0], small);
        assert!(tool_texts[1].starts_with("[Pruned error output: cargo_test ("));
        assert!(tool_texts[1].contains("error line 40"));
        assert!(tool_texts[1].contains("error line 36"));
        assert!(!tool_texts[1].contains("error line 1:"));
        assert_eq!(tool_texts[2], "recent");
    }

    #[test]
    fn strips_thinking_blocks_and_preserves_compaction_summary() {
        let summary = Message::user()
            .with_text("prior compaction summary")
            .with_metadata(MessageMetadata::agent_only().with_compaction_summary());
        let a1 = Message::assistant()
            .with_content(MessageContent::thinking("old reasoning ".repeat(100), ""))
            .with_text("reply 1");
        let a2 = Message::assistant()
            .with_content(MessageContent::redacted_thinking("opaque"))
            .with_text("reply 2");
        let a3 = Message::assistant()
            .with_content(MessageContent::thinking("recent reasoning", ""))
            .with_text("reply 3");

        let messages = vec![summary, a1, a2, a3];
        let config = PruneConfig {
            keep_thinking_turns: 1,
            ..PruneConfig::default()
        };
        let result = prune_messages_for_compaction(&messages, &config);

        assert_eq!(result.stats.thinking_blocks_stripped, 2);
        assert!(result.messages[0].is_compaction_summary());
        assert_eq!(result.messages[1].as_concat_text(), "reply 1");
        assert_eq!(result.messages[2].as_concat_text(), "reply 2");
        assert!(result.messages[3]
            .content
            .iter()
            .any(|c| matches!(c, MessageContent::Thinking(_))));
    }

    #[test]
    fn achieves_over_70_percent_reduction_on_tool_heavy_session() {
        // Mirrors session 20261125_5 profile: 26 tool calls (~280 KB) + dialogue (~8 KB)
        let mut messages = vec![Message::user().with_text("Analyze the firmware binary")];
        let tool_payload = "0x00400000: mov r0, r1 ; disassembly line\n".repeat(260); // ~11 KB each
        for i in 0..26 {
            let mut req = Message::assistant()
                .with_content(MessageContent::thinking("thinking...".repeat(100), ""));
            req = req.with_tool_request(
                format!("t{i}"),
                Ok(CallToolRequestParams::new("shell".to_string())
                    .with_arguments(serde_json::Map::new())),
            );
            let resp = Message::user().with_tool_response(
                format!("t{i}"),
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    tool_payload.clone(),
                )])),
            );
            messages.push(req);
            messages.push(resp);
        }
        messages.push(Message::assistant().with_text("Here is the analysis."));

        let result = prune_messages_for_compaction(&messages, &PruneConfig::default());
        let reduction =
            1.0 - (result.stats.pruned_chars as f64 / result.stats.original_chars as f64);
        assert!(
            reduction >= 0.70,
            "expected >= 70% reduction, got {:.1}% ({} -> {})",
            reduction * 100.0,
            result.stats.original_chars,
            result.stats.pruned_chars
        );
        assert_eq!(result.stats.tool_responses_masked, 22);
        assert_eq!(result.stats.thinking_blocks_stripped, 26);
    }

    #[test]
    fn utf8_multibyte_error_tail_truncation_does_not_panic() {
        let emoji_err = "🔥日本語エラー行\n".repeat(200);
        let (req, resp) = make_tool_pair("u1", "shell", &emoji_err, true);
        let config = PruneConfig {
            keep_recent_tool_calls: 0,
            max_tool_response_chars: 50,
            keep_thinking_turns: 0,
            error_tail_lines: 10,
        };
        let result = prune_messages_for_compaction(&[req, resp], &config);
        assert_eq!(result.stats.tool_responses_masked, 1);
    }

    #[test]
    fn handles_multibyte_utf8_without_panicking() {
        let mixed_chunk = "prefix—中文测试═══🚀";
        let ok_payload = mixed_chunk.repeat(40);
        // Single long line exceeding max_tool_response_chars with no newlines.
        let err_single_line = mixed_chunk.repeat(40);

        let (req_ok, resp_ok) = make_tool_pair("mb_ok", "read_file", &ok_payload, false);
        let (req_err, resp_err) = make_tool_pair("mb_err", "shell", &err_single_line, true);

        let max_chars = 60;
        let config = PruneConfig {
            keep_recent_tool_calls: 0,
            max_tool_response_chars: max_chars,
            keep_thinking_turns: 0,
            error_tail_lines: 5,
        };

        let result = prune_messages_for_compaction(&[req_ok, resp_ok, req_err, resp_err], &config);
        assert_eq!(result.stats.tool_responses_masked, 2);

        let tool_texts: Vec<String> = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                MessageContent::ToolResponse(r) => {
                    r.tool_result.as_ref().ok().map(tool_result_text)
                }
                _ => None,
            })
            .collect();
        assert_eq!(tool_texts.len(), 2);
        assert!(tool_texts[0].starts_with("[Pruned tool output: read_file ("));
        assert!(tool_texts[1].starts_with("[Pruned error output: shell ("));

        // Verify the preserved error tail after the header line is bounded by max_tool_response_chars.
        let mut lines = tool_texts[1].splitn(2, '\n');
        let header = lines.next().unwrap();
        let tail = lines.next().unwrap_or("");
        assert!(header.contains("tail preserved]"));
        assert!(tail.chars().count() <= max_chars);
        assert!(tool_texts[1].chars().count() <= header.chars().count() + 1 + max_chars);
    }

    #[test]
    fn masks_mcp_protocol_err_tool_responses_preserving_tail() {
        let long_multiline_error = (1..=30)
            .map(|i| format!("protocol failure line {i}: detailed diagnostic payload"))
            .collect::<Vec<_>>()
            .join("\n");

        let req1 = Message::assistant().with_tool_request(
            "err_call_1".to_string(),
            Ok(CallToolRequestParams::new("mcp_tool".to_string())
                .with_arguments(serde_json::Map::new())),
        );
        let resp1 = Message::user().with_tool_response(
            "err_call_1".to_string(),
            Err(rmcp::ErrorData::internal_error(long_multiline_error, None)),
        );
        let (req2, resp2) = make_tool_pair("recent_call", "shell", "recent ok", false);

        let config = PruneConfig {
            keep_recent_tool_calls: 1,
            max_tool_response_chars: 400,
            keep_thinking_turns: 0,
            error_tail_lines: 4,
        };
        let result = prune_messages_for_compaction(&[req1, resp1, req2, resp2], &config);
        assert_eq!(result.stats.tool_responses_masked, 1);

        let first_resp = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .find_map(|c| match c {
                MessageContent::ToolResponse(r) if r.id == "err_call_1" => Some(r),
                _ => None,
            })
            .expect("masked protocol error response should be present");

        let call_result = first_resp
            .tool_result
            .as_ref()
            .expect("Err(ErrorData) should be converted to Ok(CallToolResult::error)");
        assert_eq!(call_result.is_error, Some(true));

        let masked_text = tool_result_text(call_result);
        assert!(masked_text.starts_with("[Pruned error output: mcp_tool ("));
        assert!(masked_text.contains("protocol failure line 30"));
        assert!(masked_text.contains("protocol failure line 27"));
        assert!(!masked_text.contains("protocol failure line 1:"));
    }

    #[test]
    fn masking_tool_response_clears_structured_content_but_keeps_recent() {
        let big = "line of output\n".repeat(100); // 1500 chars
        let req1 = Message::assistant().with_tool_request(
            "old_call".to_string(),
            Ok(CallToolRequestParams::new("shell".to_string())
                .with_arguments(serde_json::Map::new())),
        );
        let mut old_res = CallToolResult::success(vec![ContentBlock::text(big.clone())]);
        old_res.structured_content = Some(serde_json::json!({ "stdout": big, "exit_code": 0 }));
        let resp1 = Message::user().with_tool_response("old_call".to_string(), Ok(old_res));

        let req2 = Message::assistant().with_tool_request(
            "recent_call".to_string(),
            Ok(CallToolRequestParams::new("shell".to_string())
                .with_arguments(serde_json::Map::new())),
        );
        let mut recent_res = CallToolResult::success(vec![ContentBlock::text(big.clone())]);
        recent_res.structured_content = Some(serde_json::json!({ "stdout": big, "exit_code": 0 }));
        let resp2 = Message::user().with_tool_response("recent_call".to_string(), Ok(recent_res));

        let config = PruneConfig {
            keep_recent_tool_calls: 1,
            max_tool_response_chars: 100,
            keep_thinking_turns: 0,
            error_tail_lines: 5,
        };
        let result = prune_messages_for_compaction(&[req1, resp1, req2, resp2], &config);
        assert_eq!(result.stats.tool_responses_masked, 1);

        let responses: Vec<_> = result
            .messages
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                MessageContent::ToolResponse(r) => Some(r),
                _ => None,
            })
            .collect();
        assert_eq!(responses.len(), 2);

        let old_masked = responses[0].tool_result.as_ref().unwrap();
        assert!(
            old_masked.structured_content.is_none(),
            "masked older ToolResponse must clear structured_content"
        );

        let recent_kept = responses[1].tool_result.as_ref().unwrap();
        assert!(
            recent_kept.structured_content.is_some(),
            "recent unmasked ToolResponse must retain structured_content"
        );
    }

    #[test]
    fn micro_compact_preserves_thinking_blocks_in_older_turns() {
        let (req1, resp1) = make_tool_pair("old_call", "shell", &"output\n".repeat(100), false);
        let mut msg1 = Message::assistant();
        msg1.content = vec![
            MessageContent::thinking("historical thinking 1", ""),
            MessageContent::text("step 1"),
        ];
        let mut msg2 = Message::assistant();
        msg2.content = vec![
            MessageContent::thinking("historical thinking 2", ""),
            MessageContent::text("step 2"),
        ];

        let messages = vec![msg1, req1, resp1, msg2];
        let config = PruneConfig {
            keep_recent_tool_calls: 0,
            max_tool_response_chars: 50,
            keep_thinking_turns: 0, // Even if keep_thinking_turns is 0, micro_compact must preserve thinking!
            error_tail_lines: 4,
        };

        let (compacted, stats) = build_micro_compacted_conversation(&messages, messages.len(), &config);
        assert_eq!(stats.tool_responses_masked, 1);
        assert_eq!(
            stats.thinking_blocks_stripped, 0,
            "micro-compaction must NEVER strip thinking blocks"
        );

        let thinking_count = compacted
            .agent_visible_messages()
            .iter()
            .flat_map(|m| m.content.iter())
            .filter(|c| matches!(c, MessageContent::Thinking(_)))
            .count();
        assert_eq!(thinking_count, 2, "both thinking blocks must be preserved");
    }

    #[test]
    fn micro_compact_returns_unmodified_conversation_when_zero_tool_responses_masked() {
        let (req1, resp1) = make_tool_pair("small_call", "shell", "tiny", false);
        let mut msg = Message::assistant();
        msg.content = vec![MessageContent::thinking("thoughts", "")];
        let messages = vec![msg, req1, resp1];
        let config = PruneConfig {
            keep_recent_tool_calls: 1,
            max_tool_response_chars: 1000,
            keep_thinking_turns: 0,
            error_tail_lines: 4,
        };

        let (compacted, stats) = build_micro_compacted_conversation(&messages, messages.len(), &config);
        assert_eq!(stats.tool_responses_masked, 0);
        assert_eq!(stats.thinking_blocks_stripped, 0);
        assert_eq!(
            compacted.messages().len(),
            messages.len(),
            "unpruned conversation must not be duplicated or hidden"
        );
        assert_eq!(
            compacted.agent_visible_messages().len(),
            messages.len(),
            "all original messages remain visible"
        );
    }

    #[test]
    fn micro_compacted_preserving_tail_keeps_current_turn_agent_visible_and_prunes_head() {
        let (req1, resp1) = make_tool_pair(
            "large_call",
            "shell",
            &"oversized tool output line\n".repeat(200),
            false,
        );
        let mut msg1 = Message::assistant();
        msg1.content = vec![
            MessageContent::thinking("historical thoughts", ""),
            MessageContent::text("historical assistant reply"),
        ];

        // Current turn prompt that arrived after the tool responses
        let kickoff_user_msg = Message::user().with_text("current turn kickoff prompt");

        let messages = vec![msg1, req1, resp1, kickoff_user_msg];
        let prune_end = messages.len() - 1; // prune up to the current turn prompt

        let config = PruneConfig {
            keep_recent_tool_calls: 0,
            max_tool_response_chars: 100,
            keep_thinking_turns: 0, // must be ignored in micro-compaction
            error_tail_lines: 4,
        };

        let (compacted, stats) =
            build_micro_compacted_conversation_preserving_tail(&messages, prune_end, &config);

        assert_eq!(stats.tool_responses_masked, 1);
        assert_eq!(
            stats.thinking_blocks_stripped, 0,
            "micro-compaction preserving tail must preserve thinking blocks intact"
        );

        let visible = compacted.agent_visible_messages();
        // The last visible message must be the tail user prompt preserved verbatim
        let last_visible = visible.last().expect("must have visible messages");
        assert_eq!(last_visible.role, Role::User);
        assert_eq!(last_visible.as_concat_text(), "current turn kickoff prompt");
        assert!(last_visible.is_agent_visible());
        assert!(!last_visible.metadata.user_visible, "appended copy is agent-only");

        // The original user message in history is agent-invisible
        let orig_tail = &compacted.messages()[prune_end];
        assert!(!orig_tail.is_agent_visible(), "original prompt is masked from agent");
        assert!(orig_tail.metadata.user_visible, "original prompt remains user-visible");

        // Sub-case: when zero tool responses masked, conversation is returned unmodified
        let tiny_messages = vec![Message::user().with_text("just user prompt")];
        let (unmodified, zero_stats) =
            build_micro_compacted_conversation_preserving_tail(&tiny_messages, 1, &config);
        assert_eq!(zero_stats.tool_responses_masked, 0);
        assert_eq!(unmodified.messages().len(), 1);
        assert!(unmodified.messages()[0].is_agent_visible());
    }
}
