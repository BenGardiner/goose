## Task Context
- An llm context limit was reached when a user was in a working session with an agent (you)
- Write a **compact, high-density** structured summary of the conversation below so the session can continue seamlessly
- The summary will be read by an agent (you) on a next exchange to allow for continuation of the session

**Conversation History:**
{{ messages }}

Output ONLY a single ```json code block and nothing else, matching this schema:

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
- **Hard size budget: keep the entire JSON under 1,200 tokens (~4,500 chars total).**
- **Pointers, NOT code dumps:** Do NOT paste file contents or `key_code` blocks for code that exists on disk. Record `path:lines` and a 1-line summary; files on disk can be re-read instantly. Only include `key_code` for tiny unsaved formulas/snippets not on disk.
- **No checkpoint snowballing:** If an earlier `# Conversation Summary` exists above, collapse completed historical work into single `[DONE]` bullets and drop superseded file entries or resolved old errors.
- **Keep exact identifiers:** Preserve exact file paths, function/symbol names, CLI commands, and verbatim error messages for *active* issues.
- Every list entry must be a plain string (except `files` entries, which are `{path, summary}` objects). Order every list from most to least important.
- Omit a field rather than inventing content for it; no new ideas unless user confirmed.
