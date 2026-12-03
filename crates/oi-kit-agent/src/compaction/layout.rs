use std::collections::HashSet;

use oi_kit_provider_types::conversation::message::{Message, MessageContent, MessageMetadata};
use oi_kit_provider_types::conversation::{merge_consecutive_messages, Conversation};
use rmcp::model::Role;

pub const CONVERSATION_CONTINUATION_TEXT: &str =
    "Your context was compacted. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Just continue the conversation naturally based on the summarized context.";

pub const TOOL_LOOP_CONTINUATION_TEXT: &str =
    "Your context was compacted. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Continue calling tools as necessary to complete the task.";

pub const MANUAL_COMPACT_CONTINUATION_TEXT: &str =
    "Your context was compacted at the user's request. The previous message contains a summary of the conversation so far.
Do not mention that you read a summary or that conversation summarization occurred.
Just continue the conversation naturally based on the summarized context.";

fn is_prompt(message: &Message) -> bool {
    let content = message.agent_visible_content().content;
    !content.is_empty()
        && !content.iter().any(|content| {
            matches!(
                content,
                MessageContent::ToolRequest(_) | MessageContent::ToolResponse(_)
            )
        })
}

pub(super) fn latest_prompt(messages: &[Message]) -> Option<usize> {
    messages.iter().rposition(|message| {
        message.is_agent_visible()
            && !message.is_turn_context()
            && !message.metadata.hide_response
            && message.role == Role::User
            && is_prompt(message)
    })
}

fn is_user_turn_boundary(message: &Message) -> bool {
    message.is_agent_visible()
        && !message.is_turn_context()
        && !message.metadata.hide_response
        && !message.is_compaction_summary()
        && message.role == Role::User
        && is_prompt(message)
}

/// Find the split index in `messages[..end]` so that the last `keep_tail_turns`
/// complete user/assistant turns are preserved verbatim during head-only compaction.
///
/// Guarantees:
/// - Never splits inside a `ToolRequest`/`ToolResponse` pair.
/// - Falls back to `end` (full compaction) when `keep_tail_turns == 0`, when fewer
///   than `keep_tail_turns` turns exist, or when `messages[..split]` contains no
///   summarizable agent-visible messages.
pub fn find_tail_split_index(messages: &[Message], end: usize, keep_tail_turns: usize) -> usize {
    let end = end.min(messages.len());
    if keep_tail_turns == 0 || end == 0 {
        return end;
    }

    let mut found = 0usize;
    let mut split_index = None;
    for index in (0..end).rev() {
        if is_user_turn_boundary(&messages[index]) {
            found += 1;
            if found == keep_tail_turns {
                split_index = Some(index);
                break;
            }
        }
    }

    let Some(mut split) = split_index else {
        return end;
    };

    // Never split inside an open tool batch: if any ToolResponse in `messages[split..end]`
    // references a ToolRequest earlier than `split`, pull `split` back to include it.
    loop {
        let mut needed_ids: HashSet<&str> = HashSet::new();
        for msg in &messages[split..end] {
            if !msg.is_agent_visible() {
                continue;
            }
            for id in msg.get_tool_response_ids() {
                needed_ids.insert(id);
            }
        }
        for msg in &messages[split..end] {
            if !msg.is_agent_visible() {
                continue;
            }
            for id in msg.get_tool_request_ids() {
                needed_ids.remove(id);
            }
        }
        if needed_ids.is_empty() {
            break;
        }
        let earliest_req = messages[..split].iter().enumerate().find_map(|(i, msg)| {
            if !msg.is_agent_visible() {
                return None;
            }
            msg.get_tool_request_ids()
                .iter()
                .any(|id| needed_ids.contains(id))
                .then_some(i)
        });
        match earliest_req {
            Some(req_idx) if req_idx < split => split = req_idx,
            _ => break,
        }
    }

    if split == 0 {
        return end;
    }

    let has_summarizable_head = messages[..split]
        .iter()
        .any(|msg| msg.is_agent_visible() && !msg.is_turn_context());
    if !has_summarizable_head {
        return end;
    }

    split
}

fn reissued(prompt: &Message) -> Message {
    prompt.agent_visible_content().content.into_iter().fold(
        Message::user().with_metadata(MessageMetadata::agent_only()),
        Message::with_content,
    )
}

pub(super) fn compacted_conversation(
    messages: &[Message],
    end: usize,
    summary: Message,
    prompt: Option<usize>,
    manual: bool,
) -> Conversation {
    let prompt_is_latest = prompt.is_some_and(|index| {
        messages[index + 1..end]
            .iter()
            .all(Message::is_turn_context)
    });

    let mut compacted: Vec<Message> = messages
        .iter()
        .map(|message| {
            message
                .clone()
                .with_metadata(message.metadata.clone().with_agent_invisible())
        })
        .collect();

    let continuation_text = if manual {
        MANUAL_COMPACT_CONTINUATION_TEXT
    } else if prompt_is_latest {
        CONVERSATION_CONTINUATION_TEXT
    } else {
        TOOL_LOOP_CONTINUATION_TEXT
    };
    let continuation = Message::assistant()
        .with_text(continuation_text)
        .with_metadata(MessageMetadata::agent_only());
    let continuation_created = continuation.created;
    let (merged, _issues) = merge_consecutive_messages(vec![summary, continuation]);
    compacted.extend(merged);

    if let Some(index) = prompt {
        let mut reissued = reissued(&messages[index]);
        reissued.created = continuation_created;
        compacted.push(reissued);

        // Only the turn's own context event follows the prompt; earlier ones belong
        // to previous turns.
        if let Some(turn_context) = messages[index + 1..]
            .iter()
            .rev()
            .find(|message| message.is_turn_context() && message.is_agent_visible())
        {
            let mut carried = turn_context.clone();
            carried.id = None;
            // Storage reloads order by created timestamp, so the copy must sort
            // after the continuation rather than at the original event's time.
            if let Some(latest) = compacted.iter().map(|message| message.created).max() {
                carried.created = carried.created.max(latest);
            }
            compacted.push(carried);
        }
    }

    Conversation::new_unvalidated(compacted)
}

/// Like [`compacted_conversation`], but supports head-only compaction by preserving
/// `messages[split_index..end]` verbatim as agent-only copies after `[summary, continuation]`.
pub fn compacted_conversation_with_tail(
    messages: &[Message],
    end: usize,
    split_index: usize,
    summary: Message,
    prompt: Option<usize>,
    manual: bool,
) -> Conversation {
    let end = end.min(messages.len());
    if split_index >= end {
        return compacted_conversation(messages, end, summary, prompt, manual);
    }

    let mut compacted: Vec<Message> = messages
        .iter()
        .map(|message| {
            message
                .clone()
                .with_metadata(message.metadata.clone().with_agent_invisible())
        })
        .collect();

    let continuation_text = if manual {
        MANUAL_COMPACT_CONTINUATION_TEXT
    } else if prompt.is_some_and(|idx| messages[idx + 1..end].iter().all(Message::is_turn_context))
    {
        CONVERSATION_CONTINUATION_TEXT
    } else {
        TOOL_LOOP_CONTINUATION_TEXT
    };
    let continuation = Message::assistant()
        .with_text(continuation_text)
        .with_metadata(MessageMetadata::agent_only());
    let mut latest_created = compacted
        .iter()
        .map(|m| m.created)
        .max()
        .unwrap_or(0)
        .max(continuation.created);

    let (merged, _issues) = merge_consecutive_messages(vec![summary, continuation]);
    for mut msg in merged {
        msg.created = msg.created.max(latest_created);
        latest_created = msg.created;
        compacted.push(msg);
    }

    // Re-append the preserved tail turns verbatim (agent-only so UI history isn't duplicated).
    for msg in &messages[split_index..end] {
        if !msg.is_agent_visible() {
            continue;
        }
        let mut carried = msg.agent_visible_content();
        carried.id = None;
        carried.metadata.user_visible = false;
        carried.metadata.agent_visible = true;
        carried.created = carried.created.max(latest_created);
        latest_created = carried.created;
        compacted.push(carried);
    }

    // Only re-issue `prompt` if it was NOT already part of the preserved tail.
    if let Some(index) = prompt {
        if index < split_index {
            let mut reissued = reissued(&messages[index]);
            reissued.created = latest_created;
            compacted.push(reissued);
        }
    }

    Conversation::new_unvalidated(compacted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn_context(text: &str) -> Message {
        Message::user()
            .with_text(text)
            .with_metadata(MessageMetadata::agent_only().with_turn_context())
    }

    #[test]
    fn preserves_the_prompt_and_carries_only_its_own_turn_context() {
        let messages = [
            Message::user().with_text("earlier request"),
            turn_context("<turn-context>stale</turn-context>"),
            Message::assistant().with_text("earlier response"),
            Message::user().with_text("the real current request"),
            turn_context("<turn-context>frozen</turn-context>"),
        ];
        let summary = Message::user()
            .with_text("summary")
            .with_metadata(MessageMetadata::agent_only().with_compaction_summary());
        let compacted = compacted_conversation(
            &messages,
            messages.len(),
            summary,
            latest_prompt(&messages),
            false,
        );

        let agent_texts: Vec<String> = compacted
            .agent_visible_messages()
            .iter()
            .map(Message::as_concat_text)
            .collect();
        assert_eq!(
            agent_texts,
            [
                "summary",
                CONVERSATION_CONTINUATION_TEXT,
                "the real current request",
                "<turn-context>frozen</turn-context>",
            ]
        );
        assert!(compacted
            .messages()
            .iter()
            .filter(|message| !message.is_agent_visible())
            .all(|message| message.is_turn_context() || message.is_user_visible()));
    }

    #[test]
    fn find_tail_split_index_preserves_last_n_turns_and_falls_back_when_short() {
        let messages = [
            Message::user().with_text("turn 1"),
            Message::assistant().with_text("reply 1"),
            Message::user().with_text("turn 2"),
            Message::assistant().with_text("reply 2"),
            Message::user().with_text("turn 3"),
            Message::assistant().with_text("reply 3"),
        ];
        assert_eq!(find_tail_split_index(&messages, messages.len(), 0), 6);
        assert_eq!(find_tail_split_index(&messages, messages.len(), 1), 4);
        assert_eq!(find_tail_split_index(&messages, messages.len(), 2), 2);
        // Keeping 3 turns would leave an empty head -> falls back to full compaction.
        assert_eq!(find_tail_split_index(&messages, messages.len(), 3), 6);
    }

    #[test]
    fn compacted_conversation_with_tail_preserves_verbatim_tail_turns() {
        let messages = [
            Message::user().with_text("old turn 1"),
            Message::assistant().with_text("old reply 1"),
            Message::user().with_text("recent turn 2"),
            Message::assistant().with_text("recent reply 2"),
            Message::user().with_text("recent turn 3"),
            Message::assistant().with_text("recent reply 3"),
        ];
        let split = find_tail_split_index(&messages, messages.len(), 2);
        assert_eq!(split, 2);

        let summary = Message::user()
            .with_text("head summary")
            .with_metadata(MessageMetadata::agent_only().with_compaction_summary());
        let compacted =
            compacted_conversation_with_tail(&messages, messages.len(), split, summary, None, true);

        let agent_texts: Vec<String> = compacted
            .agent_visible_messages()
            .iter()
            .map(Message::as_concat_text)
            .collect();
        assert_eq!(
            agent_texts,
            [
                "head summary",
                MANUAL_COMPACT_CONTINUATION_TEXT,
                "recent turn 2",
                "recent reply 2",
                "recent turn 3",
                "recent reply 3",
            ]
        );
    }

    fn make_tool_req(ids: &[&str], created: i64) -> Message {
        let mut msg = Message::assistant();
        msg.created = created;
        for id in ids {
            msg = msg.with_tool_request(
                id.to_string(),
                Ok(rmcp::model::CallToolRequestParams::new("shell".to_string())
                    .with_arguments(serde_json::Map::new())),
            );
        }
        msg
    }

    fn make_tool_resp(ids: &[&str], created: i64) -> Message {
        let mut msg = Message::user();
        msg.created = created;
        for id in ids {
            msg = msg.with_tool_response(
                id.to_string(),
                Ok(rmcp::model::CallToolResult::success(vec![
                    rmcp::model::ContentBlock::text(format!("output for {id}")),
                ])),
            );
        }
        msg
    }

    #[test]
    fn find_tail_split_index_never_orphans_tool_pairs() {
        let messages = [
            // Turn 1 (0..4)
            Message::user().with_text("old"),
            make_tool_req(&["t1"], 10),
            make_tool_resp(&["t1"], 11),
            Message::assistant().with_text("old done"),
            // Turn 2 (4..8)
            Message::user().with_text("mid"),
            make_tool_req(&["t2a", "t2b"], 20),
            make_tool_resp(&["t2a", "t2b"], 21),
            Message::assistant().with_text("mid done"),
            // Turn 3 (8..12)
            Message::user().with_text("new"),
            make_tool_req(&["t3"], 30),
            make_tool_resp(&["t3"], 31),
            Message::assistant().with_text("new done"),
        ];

        assert_eq!(find_tail_split_index(&messages, messages.len(), 1), 8);
        assert_eq!(find_tail_split_index(&messages, messages.len(), 2), 4);

        // Synthetic edge case: a User text message sits between Asst(ToolReq("t_span"))
        // and User(ToolResp("t_span")). Keeping 1 turn initially lands on the intervening
        // User message, so find_tail_split_index must pull split back to include the ToolReq.
        let synthetic = [
            Message::user().with_text("earlier turn"),
            Message::assistant().with_text("earlier reply"),
            make_tool_req(&["t_span"], 40),
            Message::user().with_text("intervening user steer"),
            make_tool_resp(&["t_span"], 42),
            Message::assistant().with_text("final reply"),
        ];
        assert_eq!(find_tail_split_index(&synthetic, synthetic.len(), 1), 2);
    }

    #[test]
    fn compacted_conversation_with_tail_preserves_matched_tool_pairs_and_monotonic_timestamps() {
        let mut u1 = Message::user().with_text("old");
        u1.created = 100;
        let mut a1 = Message::assistant().with_text("old done");
        a1.created = 103;
        let mut u2 = Message::user().with_text("mid");
        u2.created = 200;
        let mut a2 = Message::assistant().with_text("mid done");
        a2.created = 203;
        let mut u3 = Message::user().with_text("new");
        u3.created = 300;
        let mut a3 = Message::assistant().with_text("new done");
        a3.created = 303;

        let messages = [
            u1,
            make_tool_req(&["t1"], 101),
            make_tool_resp(&["t1"], 102),
            a1,
            u2,
            make_tool_req(&["t2a", "t2b"], 201),
            make_tool_resp(&["t2a", "t2b"], 202),
            a2,
            u3,
            make_tool_req(&["t3"], 301),
            make_tool_resp(&["t3"], 302),
            a3,
        ];

        let split_index = find_tail_split_index(&messages, messages.len(), 2);
        assert_eq!(split_index, 4);

        let mut summary = Message::user()
            .with_text("head summary")
            .with_metadata(MessageMetadata::agent_only().with_compaction_summary());
        summary.created = 50; // intentionally older than tail to test monotonic clamping

        let compacted = compacted_conversation_with_tail(
            &messages,
            messages.len(),
            split_index,
            summary,
            None,
            true,
        );

        let agent_visible = compacted.agent_visible_messages();
        let mut seen_requests: HashSet<String> = HashSet::new();
        let mut seen_responses = 0usize;

        for msg in &agent_visible {
            // Carried copies must not duplicate UI history.
            assert!(!msg.is_user_visible());
            for id in msg.get_tool_request_ids() {
                seen_requests.insert(id.to_string());
            }
            for id in msg.get_tool_response_ids() {
                seen_responses += 1;
                assert!(
                    seen_requests.contains(id),
                    "ToolResponse '{id}' must have a matching earlier ToolRequest"
                );
            }
        }
        assert_eq!(seen_responses, 3); // t2a, t2b, t3

        for pair in agent_visible.windows(2) {
            assert!(
                pair[0].created <= pair[1].created,
                "timestamps must be non-decreasing: {} > {}",
                pair[0].created,
                pair[1].created
            );
        }
    }
}
