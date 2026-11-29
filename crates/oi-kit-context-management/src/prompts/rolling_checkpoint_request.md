Create an incremental rolling checkpoint of the conversation so far so it can be compacted instantaneously later.

Output ONLY a single ```json code block and nothing else. Keep internal reasoning minimal and emit the JSON immediately:

```json
{
  "user_intent": ["1-line goals, active first (max 5 items)"],
  "technical_concepts": ["key invariants, architectures, or env details (max 8 short bullets)"],
  "files": [
    {
      "path": "relative/path.ext:start-end",
      "summary": "1-line summary of role or edits made"
    }
  ],
  "errors_and_fixes": ["exact error string -> concise root cause & fix (max 6 items)"],
  "problem_solving": ["key decisions made and rejected alternatives (max 6 short bullets)"],
  "user_messages": ["concise paraphrase of recent active user requests (max 5 items)"],
  "pending_tasks": ["unresolved tasks in priority order"],
  "current_work": "exact active task, files, and state right now (<= 3 sentences)",
  "next_step": "immediate next action if directly continuing a user instruction, else omit"
}
```

Strict Brevity & Pointer Rules:
- **Hard size budget: keep the entire JSON under 1,000 tokens (~3,800 chars total).**
- **Pointers, NOT code dumps:** Omit `key_code` for files on disk; record `path:lines` and a 1-line summary.
- **No checkpoint snowballing:** Merge with any prior `# Conversation Summary` above; collapse completed items into single `[DONE]` bullets and drop resolved old errors.
- **Keep exact identifiers:** Preserve exact file paths, function/symbol names, CLI commands, and verbatim error messages for *active* issues.
- Exclude `<turn-context>` blocks, system prompt/tool definitions, and this checkpoint instruction from all fields.
- Do not call any tools. Reply only with the single ```json block.
