<div align="center">

# Open Intelligence Kit (oi-kit) and goose

_Build agents that run anywhere with oi-kit._

<p align="center">
  <a href="https://opensource.org/licenses/Apache-2.0"
    ><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  <a href="https://discord.gg/n8R5VaWDAn"
    ><img src="https://img.shields.io/discord/1287729918100246654?logo=discord&logoColor=white&label=Join+Us&color=blueviolet" alt="Discord"></a>
  <a href="https://github.com/aaif-goose/goose/actions/workflows/ci.yml"
     ><img src="https://img.shields.io/github/actions/workflow/status/aaif-goose/goose/ci.yml?branch=main" alt="CI"></a>
  <a href="https://insights.linuxfoundation.org/project/goose"><img src="https://insights.linuxfoundation.org/api/badge/health-score?project=goose"></a>
  <a href="https://repology.org/project/goose-cli/versions"><img src="https://repology.org/badge/tiny-repos/goose-cli.svg" alt="Packaging status"></a>
</p>

<a href="https://trendshift.io/repositories/25298?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-25298" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/25298" alt="aaif-goose%2Fgoose | Trendshift" width="250" height="55"/></a>

</div>

---

> [!NOTE]
> ### Ben's Goose Fork & Upstream Staging Repository
>
> This repository is a fork of official upstream [block/goose](https://github.com/block/goose) (mirrored under [aaif-goose/goose](https://github.com/aaif-goose/goose)).
>
> **Core Purpose:**
> 1. **Upstream Contribution Staging**: Hosts isolated, atomic feature branches authored in accordance with upstream `CONTRIBUTING.md` policies, ready for sequential upstream submission once corresponding issues reach **Ready**.
> 2. **Daily Driver Runtime (`dev`)**: Integrates all in-flight performance optimizations, fast micro-compaction, multi-slot speculative KV cache warming, and model delegation into a unified, stable daily driver binary.

### Repository Branch Structure

```
upstream/main (official aaif-goose/goose)
  │
  ├── main (this branch: fork tracking upstream/main with fork documentation)
  │
  ├── [Atomic Upstream Feature Branches (rebased on upstream/main)]
  │     ├── fix/hints-ancestor-dedup [PR #2]
  │     │   └── Deduplicates ancestor .goosehints and AGENTS.md during directory traversal,
  │     │       preventing 50k–90k+ tokens of redundant prompt prefix accumulation.
  │     │
  │     ├── feat/recipe-compaction-threshold [PR #4]
  │     │   └── Adds optional recipe-level compaction_threshold in recipe settings and ACP protocol
  │     │       to allow workload-specific context management without global env changes.
  │     │
  │     ├── feat/inband-compaction [PR #7]
  │     │   └── Disables thinking tokens, enforces output token cap, and preserves tools
  │     │       during in-band compaction turns to retain token-0 hot prefix KV caching (#13575).
  │     │
  │     ├── feat/tier0-fast-compaction [PR #5]
  │     │   └── Deterministic Tier-0 tool output masking (`/compact --fast`), `/slots` multi-slot
  │     │       KV cache warmer (`🫠`), auto fast-compaction, opportunistic warm swap (< 5 ms),
  │     │       and delta-based SQLite token accounting.
  │     │
  │     ├── fix/openai-compatible-vision-support [PR #8]
  │     │   └── Detects local OpenAI-compatible vision models (gemma-4, qwen-vl, llava, pixtral)
  │     │       and adds recipe-level `supports_vision` so images are not silently stripped.
  │     │
  │     ├── fix/recipe-max-tokens-and-vision-cap [PR #9]
  │     │   └── Adds recipe-level `max_tokens` override and a 4096-token safety default for
  │     │       unrecognized local vision models to prevent unbounded `n_predict = -1` lockups.
  │     │
  │     ├── feat/recipe-thinking [PR #10]
  │     │   └── Adds per-recipe `thinking: Option<bool>` mapped to `ThinkingEffort` so perceptual
  │     │       recipes (e.g. OCR) can disable thinking without disabling it globally.
  │     │
  │     ├── fix/windows-test-warnings [PR #11]
  │     │   └── Silences Windows-only `unused_imports` and `dead_code` warnings under `#[cfg(unix)]`
  │     │       in test builds.
  │     │
  │     ├── fix/developer-edit-crlf-matching [PR #12]
  │     │   └── Matches LF `edit` anchors against Windows CRLF files while preserving original
  │     │       `\r\n` line endings instead of failing with spurious "No match found" errors.
  │     │
  │     ├── feat/developer-shell-dialect-guidance [PR #13]
  │     │   └── Unifies Windows `cmd`, PowerShell (`pwsh`/`powershell`), and POSIX shells behind
  │     │       a canonical `ShellDialect` enum for instructions, tool descriptions, and truncation notices.
  │     │
  │     ├── feat/developer-powershell-turn-efficiency [PR #14]
  │     │   └── Adds concise PowerShell, ripgrep (`rg`), and surgical `edit` first-try turn-efficiency
  │     │       guardrails when running under PowerShell (0 token overhead on Unix/cmd).
  │     │
  │     ├── fix/summon-delegate-prompt-clarity [PR #15]
  │     │   └── Replaces ambiguous "call that subagent" wording in `summon.rs` with explicit
  │     │       `delegate()` phrasing so models don't try to run `@<name>` as a shell command.
  │     │
  │     ├── fix/developer-shell-no-color [PR #16]
  │     │   └── Sets `NO_COLOR=1` and `PYTHONUNBUFFERED=1` in the `developer` shell environment so
  │     │       PowerShell 7 and Python scripts emit clean, unbuffered plain text.
  │     │
  │     └── fix/final-output-premature-nag [PR #17]
  │         └── Updates `FINAL_OUTPUT_CONTINUATION_MESSAGE` so narration-only turns nudge models
  │             to invoke a tool if work remains instead of aborting early with `final_output`.
  │
  └── dev (Daily Driver Integration Branch, rooted on upstream/main)
        └── Integrates all 14 atomic feature branches above via sequential `--no-ff` merges.
        └── This is the branch to build and install for daily interactive and fleet operations.
```

### Daily Driver Build & Installation

To build and run the integrated daily driver binary:
```bash
# Check out the integration branch
git checkout dev

# Build optimized release binary
cargo build -p goose-cli --no-default-features --features portable-default --release

# Install to user bin (e.g. ~/.local/bin/goose or ~/.local/bin/goose.exe)
cp target/release/goose ~/.local/bin/goose
```

---


[oi-kit](https://goose-docs.ai/docs/oi-kit/) provides the reusable Rust components for building agents. [goose](https://goose-docs.ai/docs/quickstart) is a complete agent built with oi-kit: use its desktop app or CLI, or make it the agent backend for your own application over ACP.

Both live in this repository. goose is part of the [Agentic AI Foundation (AAIF)](https://aaif.io/) at the Linux Foundation.

## Build with oi-kit

Compose an agent from a state machine, operations, tools, model providers, and context management. Your application owns the interface, policies, and storage.

- **Control how the agent works.** Compose operations for tool execution, approvals, compaction, and your application's own behavior.
- **Resume from saved state.** Supply your own storage and let the state machine determine what to do next from the persisted conversation.
- **Run in different environments.** Use the core runtime in native applications, on servers, or in WebAssembly hosts.
- **Run models in-process.** Load supported local models directly, without Ollama or a separate inference server, with control over model loading and inference.

Rust exposes the full agent runtime. Python and Kotlin bindings currently cover model providers, streaming, and conversation compaction. oi-kit is in alpha; use the documentation version that matches your dependencies.

- [Getting Started](https://goose-docs.ai/docs/oi-kit/hello-world) — build a small Rust agent with tools, streaming, and a saved conversation.
- [Demos](https://goose-docs.ai/docs/oi-kit/demos) — explore working applications and their source code.
- [Concepts](https://goose-docs.ai/docs/oi-kit/concepts) — understand the state machine, operations, providers, and authentication.
- [Reference](https://goose-docs.ai/docs/oi-kit/reference) — choose crates and find generated Rust, Python, and Kotlin API documentation.

## Use goose

goose is a general-purpose agent for coding, research, writing, automation, and data analysis. Use the native desktop app on macOS, Linux, or Windows, or work from the terminal with the CLI. Connect tools and data through the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/).

Load local models directly inside goose, without a separate model server, or connect to [over 85 providers](https://goose-docs.ai/docs/getting-started/providers), including Anthropic, OpenAI, Gemini, OpenRouter, and Amazon Bedrock.

**[Download the desktop app](https://goose-docs.ai/docs/getting-started/installation)** for macOS, Linux, and Windows.

Or install the CLI:

```bash
curl -fsSL https://github.com/aaif-goose/goose/releases/download/stable/download_cli.sh | bash
```

Then follow the [goose Quickstart](https://goose-docs.ai/docs/quickstart) to configure a model and start a session.

## Build an app over ACP

Use the pre-built goose binary as the agent behind your own application through the [Agent Client Protocol (ACP)](https://agentclientprotocol.com/). Start it as a subprocess:

```bash
goose acp
```

Your app sends prompts and receives streamed responses, tool activity, and permission requests. goose supplies the agent, model connections, tools, and saved conversations; your app owns the interface and workflow. This is also how goose Desktop talks to its backend.

Follow [Build an app over ACP](https://goose-docs.ai/docs/oi-kit/acp/) for a working client example, then consult the [ACP extensions reference](https://goose-docs.ai/docs/oi-kit/acp/reference) for goose-specific capabilities.

## Quick links

- [Quickstart](https://goose-docs.ai/docs/quickstart)
- [Installation](https://goose-docs.ai/docs/getting-started/installation)
- [Tutorials](https://goose-docs.ai/docs/category/tutorials)
- [Documentation](https://goose-docs.ai/docs/category/getting-started)
- [Contributing](CONTRIBUTING.md)
- [Governance](https://github.com/aaif-goose/goose/blob/main/GOVERNANCE.md)
- [Custom Distributions](https://github.com/aaif-goose/goose/blob/main/CUSTOM_DISTROS.md) — build your own goose distro with preconfigured providers, extensions, and branding

## Need help?

- [Diagnostics & Reporting](https://goose-docs.ai/docs/troubleshooting/diagnostics-and-reporting)
- [Known Issues](https://goose-docs.ai/docs/troubleshooting/known-issues)

## Community

- [Discord](https://discord.gg/n8R5VaWDAn)
- [YouTube](https://www.youtube.com/@goose-oss)
- [LinkedIn](https://www.linkedin.com/company/goose-oss)
- [Twitter/X](https://x.com/goose_oss)
