//! Asynchronous compaction cache-head warmer with 3-layer runtime safety.
//!
//! Tier 0 `/compact --fast` masks oversized older `ToolResponse` payloads in
//! `< 5 ms` with zero LLM calls, but altering the prompt prefix forces the next
//! user turn to pay a cold prefill unless the pruned prefix is already resident
//! in a secondary KV cache slot or RAM cache.
//!
//! This module implements a speculative `max_tokens: 1` warmer guarded by three
//! independent safety layers so it is safe by default for both cloud and local
//! users:
//!
//! 1. **Layer 1 — Provider & Locality Gate (0 network calls):** In
//!    [`WarmerMode::Auto`] (default), warming is strictly disabled on metered
//!    cloud APIs and only activates on local/loopback/RFC1918 endpoints once
//!    context usage and Tier-0 pruning savings cross configured thresholds.
//! 2. **Layer 2 — Server Capability Probe (1 lightweight `GET`):** Queries an
//!    optional [`SlotProbe`] (for example `GET {origin}/slots` on
//!    `llama-server`). Single-slot servers immediately disable warming; busy
//!    multi-slot servers skip the current window without disabling; proxies
//!    that do not expose `/slots` fall through to Layer 3.
//! 3. **Layer 3 — Empirical Eviction Circuit Breaker & Instant Preemption:**
//!    When server capability is [`ServerCapability::Unknown`], at most one
//!    trial warm-up is issued. If the next normal turn suffers a cache-hit
//!    collapse or TTFT spike, warming is permanently disabled for the session
//!    with [`DisableReason::EvictedLivePrefix`]. Every interactive turn calls
//!    [`WarmerController::cancel_in_flight`] before sending its request so
//!    background warm-ups never queue ahead of user traffic.

use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use oi_kit_context_management::prune::{prune_messages_for_compaction, PruneConfig};
use oi_kit_provider_types::conversation::message::{Message, MessageContent};
use oi_kit_provider_types::conversation::merge_consecutive_messages_for_request;
use oi_kit_provider_types::errors::ProviderError;
use oi_kit_provider_types::maybe_send::{MaybeSend, MaybeSync};
use rmcp::model::Tool;
use tokio_util::sync::CancellationToken;

/// Exponential moving average smoothing factor for baseline telemetry.
const TELEMETRY_EMA_ALPHA: f64 = 0.3;

/// Metered cloud providers that must never receive speculative warm-ups in
/// [`WarmerMode::Auto`], even if `endpoint_host` is omitted or customized.
const CLOUD_PROVIDER_BLOCKLIST: &[&str] = &[
    "anthropic",
    "google",
    "bedrock",
    "databricks",
    "openrouter",
    "azure_openai",
    "azure_foundry",
    "snowflake",
    "vertex",
];

/// Operating mode for speculative compaction cache-head warming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WarmerMode {
    /// Enabled only for local/loopback/RFC1918 zero-marginal-cost endpoints.
    #[default]
    Auto,
    /// Explicitly enabled regardless of endpoint locality (user opt-in).
    Always,
    /// Completely disabled.
    Off,
}

/// Configuration knobs for [`WarmerController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmerConfig {
    /// Whether warming is auto-gated to local endpoints, always on, or off.
    pub mode: WarmerMode,
    /// Minimum `input_tokens / context_limit` ratio before warming activates.
    pub min_context_ratio: f64,
    /// Minimum `(original_chars - pruned_chars) / original_chars` savings from
    /// Tier-0 pruning required to justify warming.
    pub min_savings_ratio: f64,
    /// Hard timeout per background warm-up request; exceeding trips
    /// [`DisableReason::TimeoutExceeded`].
    pub timeout: Duration,
    /// Minimum baseline cache hit ratio before cache-hit eviction detection applies.
    pub baseline_hit_threshold: f64,
    /// Post-trial cache hit ratio below which single-slot eviction is declared.
    pub eviction_hit_floor: f64,
    /// TTFT spike multiplier above baseline (floored by `eviction_ttft_min_ms`)
    /// indicating single-slot prefix eviction.
    pub eviction_ttft_multiplier: f64,
    /// Minimum absolute TTFT (milliseconds) required to declare a TTFT spike.
    pub eviction_ttft_min_ms: u64,
}

impl Default for WarmerConfig {
    fn default() -> Self {
        Self {
            mode: WarmerMode::Auto,
            min_context_ratio: 0.35,
            min_savings_ratio: 0.30,
            timeout: Duration::from_secs(180),
            baseline_hit_threshold: 0.85,
            eviction_hit_floor: 0.50,
            eviction_ttft_multiplier: 4.0,
            eviction_ttft_min_ms: 3_000,
        }
    }
}

/// Multi-slot capability reported by a Layer-2 [`SlotProbe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerCapability {
    /// Endpoint has not been probed yet.
    Unprobed,
    /// Server reported `>= 2` KV slots (`slots.len() >= 2`).
    MultiSlot {
        /// Total KV slots advertised by the server.
        total_slots: usize,
        /// Whether every slot is currently idle (`!is_processing`).
        all_idle: bool,
    },
    /// Server explicitly reported a single KV slot (`slots.len() == 1`).
    SingleSlotConfirmed,
    /// Endpoint did not expose a `/slots` API (for example Lemonade proxy,
    /// LM Studio, vLLM, or Ollama). Safe to run a single Layer-3 trial.
    Unknown,
}

/// Reason why the warmer circuit breaker disabled warming for the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisableReason {
    /// Disabled by configuration (`WarmerMode::Off`).
    ModeOff,
    /// Endpoint is a metered or non-local cloud provider under `WarmerMode::Auto`.
    MeteredCloudEndpoint,
    /// Layer-2 `/slots` probe confirmed a single-slot server.
    SingleSlotServerConfirmed,
    /// Layer-3 telemetry detected that the trial warm-up evicted the live prefix.
    EvictedLivePrefix,
    /// Server responded with rate limiting or overload (HTTP 429 / 503).
    ServerBusyOrRateLimited,
    /// Background warm-up exceeded [`WarmerConfig::timeout`].
    TimeoutExceeded,
}

/// Lifecycle state of a per-session [`WarmerController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmerState {
    /// Eligible; awaiting baseline telemetry or first qualifying idle window.
    Ready,
    /// One trial warm-up completed; awaiting the next normal turn's telemetry
    /// to verify whether Slot 0 stayed hot or was evicted.
    TrialPendingVerification,
    /// Empirical telemetry or multi-slot probe confirmed safe multi-head caching.
    VerifiedMultiHead,
    /// Circuit breaker tripped; no further warm-ups will fire for this session.
    Disabled(DisableReason),
}

/// Reason the most recent idle warm-up check was skipped without disabling the warmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmerSkipReason {
    /// Context utilization is below `min_context_ratio`.
    ContextBelowThreshold {
        /// Observed context percentage (`0..=100`).
        context_pct: u8,
        /// Required minimum context percentage (`0..=100`).
        min_pct: u8,
    },
    /// Tier-0 pruning found zero maskable older tool outputs.
    NoPrunableToolOutputs,
    /// Tier-0 pruning character savings are below `min_savings_ratio`.
    SavingsBelowThreshold {
        /// Observed prunable percentage (`0..=100`).
        savings_pct: u8,
        /// Required minimum prunable percentage (`0..=100`).
        min_pct: u8,
    },
    /// The current pruned head matches `last_warmed_hash` and is already hot.
    AlreadyWarm,
    /// Layer-2 `/slots` probe reported the server is currently busy.
    ServerBusy,
    /// Waiting for the next normal turn's telemetry to verify the pending trial warm-up.
    AwaitingTrialVerification,
    /// Most recent background warm-up exceeded `WarmerConfig::timeout` (transient; not disabled).
    TimedOut {
        /// Configured timeout in seconds.
        timeout_secs: u64,
    },
}

impl std::fmt::Display for WarmerSkipReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextBelowThreshold {
                context_pct,
                min_pct,
            } => write!(f, "{context_pct}% context < {min_pct}% min"),
            Self::NoPrunableToolOutputs => write!(f, "no prunable older tool outputs"),
            Self::SavingsBelowThreshold {
                savings_pct,
                min_pct,
            } => write!(f, "{savings_pct}% prunable < {min_pct}% min"),
            Self::AlreadyWarm => write!(f, "pruned head unchanged"),
            Self::ServerBusy => write!(f, "server busy"),
            Self::AwaitingTrialVerification => write!(f, "awaiting next turn to verify trial"),
            Self::TimedOut { timeout_secs } => write!(f, "timed out after {timeout_secs}s"),
        }
    }
}

/// Telemetry recorded after a normal (non-compaction) inference turn completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnTelemetry {
    /// Prompt / input tokens processed by the model on this turn.
    pub input_tokens: u64,
    /// Cached input tokens read from the server's KV prefix cache, if reported.
    pub cache_read_tokens: Option<u64>,
    /// Time to first token (milliseconds) measured from stream start to first chunk.
    pub ttft_ms: u64,
    /// Effective model context window limit (tokens).
    pub context_limit: usize,
    /// `true` when this turn immediately followed a `/compact --fast` micro-compaction
    /// (so a prefix change is expected and must not trip eviction detection).
    pub was_post_fast_compact: bool,
}

/// Lightweight Layer-2 probe for querying whether a local inference server
/// exposes multiple KV cache slots and whether they are currently idle.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait SlotProbe: MaybeSend + MaybeSync {
    /// Probe the given endpoint host and classify its KV-slot capability.
    async fn probe(&self, endpoint_host: &str) -> ServerCapability;
}

/// Executes a single background `max_tokens: 1` prefill request against the
/// active provider using the exact live `(system_prompt, tools)` prefix and
/// Tier-0 pruned `messages`.
#[cfg_attr(not(target_arch = "wasm32"), async_trait)]
#[cfg_attr(target_arch = "wasm32", async_trait(?Send))]
pub trait WarmupExecutor: MaybeSend + MaybeSync {
    /// Execute a single `max_tokens: 1`, `ThinkingEffort::Off` prefill request
    /// on the active self-model, aborting promptly if `cancel` is triggered.
    async fn warmup(
        &self,
        system_prompt: &str,
        tools: &[Tool],
        messages: &[Message],
        cancel: CancellationToken,
    ) -> Result<Duration, ProviderError>;

    /// Execute a single warm-up request pinned to `target_slot` (defaulting to
    /// [`Self::warmup`] for executors that do not support explicit slot pinning).
    async fn warmup_in_slot(
        &self,
        system_prompt: &str,
        tools: &[Tool],
        messages: &[Message],
        _target_slot: usize,
        cancel: CancellationToken,
    ) -> Result<Duration, ProviderError> {
        self.warmup(system_prompt, tools, messages, cancel).await
    }
}

fn is_cgnat_ipv4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    octets[0] == 100 && (octets[1] & 0b1100_0000) == 64
}

fn is_local_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || is_cgnat_ipv4(ip)
}

fn is_local_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_local_ipv4(mapped);
    }
    let segments = ip.segments();
    let is_ula = (segments[0] & 0xfe00) == 0xfc00;
    let is_link_local = (segments[0] & 0xffc0) == 0xfe80;
    ip.is_loopback() || ip.is_unspecified() || is_ula || is_link_local
}

/// Returns `true` iff `provider_name` and `endpoint_host` unambiguously
/// represent a local/private zero-marginal-cost inference server.
///
/// Metered cloud providers are always rejected regardless of host. When
/// `endpoint_host` is `None`, only `"ollama"` (which defaults to
/// `127.0.0.1:11434`) is treated as local.
pub fn is_local_zero_cost_endpoint(provider_name: &str, endpoint_host: Option<&str>) -> bool {
    let provider_lower = provider_name.trim().to_ascii_lowercase();
    if CLOUD_PROVIDER_BLOCKLIST
        .iter()
        .any(|blocked| *blocked == provider_lower)
    {
        return false;
    }

    let Some(raw_host) = endpoint_host.map(str::trim).filter(|s| !s.is_empty()) else {
        return provider_lower == "ollama";
    };

    let candidate = if raw_host.contains("://") {
        raw_host.to_string()
    } else {
        format!("http://{raw_host}")
    };

    let Ok(parsed) = url::Url::parse(&candidate) else {
        return false;
    };

    match parsed.host() {
        Some(url::Host::Ipv4(ip)) => is_local_ipv4(ip),
        Some(url::Host::Ipv6(ip)) => is_local_ipv6(ip),
        Some(url::Host::Domain(domain)) => {
            let domain_lower = domain.to_ascii_lowercase();
            domain_lower == "localhost"
                || domain_lower == "0.0.0.0"
                || domain_lower.ends_with(".local")
                || domain_lower.ends_with(".localhost")
        }
        None => false,
    }
}

fn canonicalize_for_warmup(messages: Vec<Message>) -> Vec<Message> {
    merge_consecutive_messages_for_request(messages)
}

fn hash_warmup_payload(system_prompt: &str, tools: &[Tool], messages: &[Message]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(system_prompt.as_bytes());
    hasher.update(&[0]);
    for tool in tools {
        hasher.update(tool.name.as_bytes());
        hasher.update(&[0]);
    }
    hasher.update(&[1]);
    for message in messages {
        let role_byte = match message.role {
            rmcp::model::Role::User => 1u8,
            rmcp::model::Role::Assistant => 2u8,
        };
        hasher.update(&[role_byte]);
        for content in &message.content {
            match content {
                MessageContent::Text(text) => {
                    hasher.update(b"T:");
                    hasher.update(text.text.as_bytes());
                }
                MessageContent::Thinking(thinking) => {
                    hasher.update(b"K:");
                    hasher.update(thinking.thinking.as_bytes());
                }
                MessageContent::ToolRequest(req) => {
                    hasher.update(b"Q:");
                    hasher.update(req.id.as_bytes());
                    if let Ok(call) = &req.tool_call {
                        hasher.update(call.name.as_bytes());
                        if let Ok(args) = serde_json::to_string(&call.arguments) {
                            hasher.update(args.as_bytes());
                        }
                    }
                }
                MessageContent::ToolResponse(resp) => {
                    hasher.update(b"R:");
                    hasher.update(resp.id.as_bytes());
                    if let Ok(res) = &resp.tool_result {
                        for block in &res.content {
                            if let Some(t) = block.as_text() {
                                hasher.update(t.text.as_bytes());
                            }
                        }
                    }
                }
                _ => {
                    hasher.update(b"O");
                }
            }
            hasher.update(&[0]);
        }
    }
    *hasher.finalize().as_bytes()
}

fn is_busy_or_rate_limited(err: &ProviderError) -> bool {
    match err {
        ProviderError::RateLimitExceeded { .. } => true,
        ProviderError::RequestFailed(msg) | ProviderError::ExecutionError(msg) => {
            msg.contains("429") || msg.contains("503")
        }
        _ => false,
    }
}

#[derive(Debug)]
struct WarmerInner {
    state: WarmerState,
    capability: ServerCapability,
    last_input_tokens: u64,
    last_context_limit: usize,
    baseline_hit: Option<f64>,
    baseline_ttft_ms: Option<f64>,
    last_warmed_hash: Option<[u8; 32]>,
    last_skip_reason: Option<WarmerSkipReason>,
    in_flight_cancel: Option<CancellationToken>,
    /// Secondary KV slot index (`1` initially, toggling `1 <-> 0` after each
    /// `/compact --fast` swap) so warm-ups never overwrite the live session slot.
    target_slot: usize,
}

/// Per-session controller managing speculative compaction cache-head warm-ups,
/// Layer-2 `/slots` probing, Layer-3 eviction circuit breaking, content-hash
/// deduplication, and instant interactive preemption.
pub struct WarmerController {
    config: WarmerConfig,
    provider_name: String,
    endpoint_host: Option<String>,
    slot_probe: Option<Arc<dyn SlotProbe>>,
    executor: Arc<dyn WarmupExecutor>,
    inner: Arc<Mutex<WarmerInner>>,
}

impl WarmerController {
    /// Create a new per-session warmer controller and evaluate Layer-1
    /// provider/locality eligibility immediately.
    pub fn new(
        config: WarmerConfig,
        provider_name: impl Into<String>,
        endpoint_host: Option<String>,
        slot_probe: Option<Arc<dyn SlotProbe>>,
        executor: Arc<dyn WarmupExecutor>,
    ) -> Self {
        let provider_name = provider_name.into();
        let initial_state = match config.mode {
            WarmerMode::Off => WarmerState::Disabled(DisableReason::ModeOff),
            WarmerMode::Auto
                if !is_local_zero_cost_endpoint(&provider_name, endpoint_host.as_deref()) =>
            {
                WarmerState::Disabled(DisableReason::MeteredCloudEndpoint)
            }
            WarmerMode::Auto | WarmerMode::Always => WarmerState::Ready,
        };

        tracing::debug!(
            target: "goose::compaction::warmer",
            provider = %provider_name,
            endpoint_host = endpoint_host.as_deref().unwrap_or("<none>"),
            mode = ?config.mode,
            initial_state = ?initial_state,
            "initialized compaction cache-head warmer"
        );

        Self {
            config,
            provider_name,
            endpoint_host,
            slot_probe,
            executor,
            inner: Arc::new(Mutex::new(WarmerInner {
                state: initial_state,
                capability: ServerCapability::Unprobed,
                last_input_tokens: 0,
                last_context_limit: 0,
                baseline_hit: None,
                baseline_ttft_ms: None,
                last_warmed_hash: None,
                last_skip_reason: None,
                in_flight_cancel: None,
                target_slot: 1,
            })),
        }
    }

    /// Return the KV slot index currently targeted by background warm-ups
    /// (`1` initially; toggles `1 <-> 0` after each `/compact --fast` swap).
    pub fn target_slot(&self) -> usize {
        self.inner
            .lock()
            .map(|guard| guard.target_slot)
            .unwrap_or(1)
    }

    /// Return the current circuit-breaker state of this controller.
    pub fn state(&self) -> WarmerState {
        self.inner
            .lock()
            .map(|guard| guard.state)
            .unwrap_or(WarmerState::Disabled(DisableReason::ModeOff))
    }

    /// Return the latest Layer-2 server capability verdict.
    pub fn capability(&self) -> ServerCapability {
        self.inner
            .lock()
            .map(|guard| guard.capability)
            .unwrap_or(ServerCapability::Unknown)
    }

    /// Return `true` when a warmed `/compact --fast` KV head is currently parked
    /// in the server cache and the circuit breaker has not been disabled.
    pub fn has_warm_head(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| {
                guard.last_warmed_hash.is_some() && !matches!(guard.state, WarmerState::Disabled(_))
            })
            .unwrap_or(false)
    }

    /// Invalidate any warmed KV head (e.g. after compaction or manual reset).
    pub fn invalidate_warm_head(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.last_warmed_hash = None;
            if let Some(token) = guard.in_flight_cancel.take() {
                token.cancel();
            }
        }
    }

    /// Set the circuit-breaker state directly (useful for tests and harnesses).
    pub fn set_state(&self, state: WarmerState) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.state = state;
        }
    }

    /// Return `true` iff the warmer currently holds a verified warm KV head whose
    /// content hash exactly matches `(system_prompt, tools, Tier-0 pruned(messages))`.
    ///
    /// Guarantees opportunistic auto fast-compaction never swaps onto a stale cache
    /// after hourly system-prompt timestamp rollovers, hint updates, or tool changes,
    /// and ensures multi-head retention is verified before speculative swapping.
    pub fn is_warm_for(
        &self,
        system_prompt: &str,
        tools: &[Tool],
        messages: &[Message],
        prune_config: &PruneConfig,
    ) -> bool {
        let warmed_hash = {
            let Ok(guard) = self.inner.lock() else {
                return false;
            };
            if guard.state != WarmerState::VerifiedMultiHead {
                return false;
            }
            match guard.last_warmed_hash {
                Some(h) => h,
                None => return false,
            }
        };

        let fast_prune_cfg = PruneConfig {
            keep_thinking_turns: usize::MAX,
            ..*prune_config
        };
        let pruned = prune_messages_for_compaction(messages, &fast_prune_cfg);
        if pruned.stats.tool_responses_masked == 0 {
            return false;
        }

        let canonical_messages = canonicalize_for_warmup(pruned.messages);
        let computed_hash = hash_warmup_payload(system_prompt, tools, &canonical_messages);
        computed_hash == warmed_hash
    }

    /// Mark the currently warmed head as consumed (clears `last_warmed_hash` and
    /// `last_skip_reason`, and toggles `target_slot`) after an opportunistic warm-swap
    /// or manual `/compact --fast`.
    pub fn consume_warm_head(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.last_warmed_hash = None;
            guard.last_skip_reason = None;
            guard.target_slot = if guard.target_slot == 0 { 1 } else { 0 };
            if let Some(token) = guard.in_flight_cancel.take() {
                token.cancel();
            }
        }
    }

    /// Return `true` while a background warm-up request is actively in flight.
    pub fn is_warming(&self) -> bool {
        self.inner
            .lock()
            .map(|guard| {
                guard
                    .in_flight_cancel
                    .as_ref()
                    .is_some_and(|token| !token.is_cancelled())
            })
            .unwrap_or(false)
    }

    /// Return the reason the most recent warm-up check was skipped, if any.
    pub fn last_skip_reason(&self) -> Option<WarmerSkipReason> {
        self.inner
            .lock()
            .ok()
            .and_then(|guard| guard.last_skip_reason)
    }

    fn set_skip_reason(&self, reason: WarmerSkipReason) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.last_skip_reason = Some(reason);
        }
    }

    /// Immediately cancel any in-flight background warm-up request.
    ///
    /// Must be called at the start of every interactive inference turn so user
    /// traffic never queues behind speculative prefills.
    pub fn cancel_in_flight(&self) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        if let Some(token) = guard.in_flight_cancel.take() {
            token.cancel();
            tracing::debug!(
                target: "goose::compaction::warmer",
                provider = %self.provider_name,
                "preempted in-flight compaction warmup for interactive turn"
            );
        }
    }

    /// Record telemetry from a completed normal (non-compaction) turn.
    ///
    /// When a Layer-3 trial warm-up is awaiting verification, this checks for
    /// cache-hit collapse or TTFT spikes and transitions to either
    /// [`WarmerState::Disabled`]`(`[`DisableReason::EvictedLivePrefix`]`)` or
    /// [`WarmerState::VerifiedMultiHead`].
    pub fn observe_turn(&self, telemetry: TurnTelemetry) {
        let Ok(mut guard) = self.inner.lock() else {
            return;
        };
        guard.last_input_tokens = telemetry.input_tokens;
        if telemetry.context_limit > 0 {
            guard.last_context_limit = telemetry.context_limit;
        }

        // Invalidate any previously warmed head because the live conversation
        // has completed a new turn with new tokens.
        guard.last_warmed_hash = None;

        if telemetry.was_post_fast_compact {
            guard.target_slot = if guard.target_slot == 0 { 1 } else { 0 };
            return;
        }

        let hit_ratio = telemetry
            .cache_read_tokens
            .map(|cached| cached as f64 / telemetry.input_tokens.max(1) as f64);

        if guard.state == WarmerState::TrialPendingVerification {
            let evicted_by_hit = guard
                .baseline_hit
                .is_some_and(|baseline| baseline >= self.config.baseline_hit_threshold)
                && hit_ratio.is_some_and(|hit| hit < self.config.eviction_hit_floor);

            // Only fall back to TTFT-spike eviction detection when the provider
            // does not report `cache_read_tokens`; a high reported cache hit
            // ratio proves the live prefix was retained even if a large new
            // prompt/tool output increased TTFT.
            let evicted_by_ttft = hit_ratio.is_none()
                && guard.baseline_ttft_ms.is_some_and(|baseline_ms| {
                    baseline_ms > 0.0
                        && telemetry.ttft_ms
                            > ((baseline_ms * self.config.eviction_ttft_multiplier) as u64)
                                .max(self.config.eviction_ttft_min_ms)
                });

            if evicted_by_hit || evicted_by_ttft {
                guard.state = WarmerState::Disabled(DisableReason::EvictedLivePrefix);
                tracing::warn!(
                    target: "goose::compaction::warmer",
                    provider = %self.provider_name,
                    baseline_hit = ?guard.baseline_hit,
                    observed_hit = ?hit_ratio,
                    baseline_ttft_ms = ?guard.baseline_ttft_ms,
                    observed_ttft_ms = telemetry.ttft_ms,
                    evicted_by_hit,
                    evicted_by_ttft,
                    "disabling compaction warmer: trial warmup evicted live KV prefix"
                );
            } else {
                guard.state = WarmerState::VerifiedMultiHead;
                tracing::info!(
                    target: "goose::compaction::warmer",
                    provider = %self.provider_name,
                    observed_hit = ?hit_ratio,
                    observed_ttft_ms = telemetry.ttft_ms,
                    "compaction warmer verified multi-head KV retention"
                );
            }
            return;
        }

        if let Some(hit) = hit_ratio {
            guard.baseline_hit = Some(match guard.baseline_hit {
                Some(prev) => prev * (1.0 - TELEMETRY_EMA_ALPHA) + hit * TELEMETRY_EMA_ALPHA,
                None => hit,
            });
        }

        if telemetry.ttft_ms > 0 {
            let observed = telemetry.ttft_ms as f64;
            guard.baseline_ttft_ms = Some(match guard.baseline_ttft_ms {
                Some(prev) => prev * (1.0 - TELEMETRY_EMA_ALPHA) + observed * TELEMETRY_EMA_ALPHA,
                None => observed,
            });
        }
    }

    /// Evaluate all synchronous Layer-1 gates and, if eligible, spawn an
    /// asynchronous background warm-up task returning `true`.
    pub fn maybe_spawn_warmup(
        &self,
        system_prompt: &str,
        tools: &[Tool],
        messages: &[Message],
        prune_config: &PruneConfig,
        context_limit: usize,
    ) -> bool {
        self.spawn_warmup_handle(system_prompt, tools, messages, prune_config, context_limit)
            .is_some()
    }

    /// Same as [`Self::maybe_spawn_warmup`], returning the spawned task's
    /// [`tokio::task::JoinHandle`] when a warm-up was scheduled.
    pub fn spawn_warmup_handle(
        &self,
        system_prompt: &str,
        tools: &[Tool],
        messages: &[Message],
        prune_config: &PruneConfig,
        context_limit: usize,
    ) -> Option<tokio::task::JoinHandle<()>> {
        let (state, last_input_tokens, effective_context_limit, last_warmed_hash) = {
            let Ok(guard) = self.inner.lock() else {
                return None;
            };
            let limit = if context_limit > 0 {
                context_limit
            } else {
                guard.last_context_limit
            };
            (
                guard.state,
                guard.last_input_tokens,
                limit,
                guard.last_warmed_hash,
            )
        };

        match state {
            WarmerState::Disabled(_) => return None,
            WarmerState::TrialPendingVerification => {
                self.set_skip_reason(WarmerSkipReason::AwaitingTrialVerification);
                return None;
            }
            WarmerState::Ready | WarmerState::VerifiedMultiHead => {}
        }

        if effective_context_limit == 0 {
            return None;
        }

        let context_ratio = last_input_tokens as f64 / effective_context_limit as f64;
        if context_ratio < self.config.min_context_ratio {
            let context_pct = (context_ratio * 100.0).round().clamp(0.0, 100.0) as u8;
            let min_pct = (self.config.min_context_ratio * 100.0)
                .round()
                .clamp(0.0, 100.0) as u8;
            self.set_skip_reason(WarmerSkipReason::ContextBelowThreshold {
                context_pct,
                min_pct,
            });
            tracing::debug!(
                target: "goose::compaction::warmer",
                context_ratio,
                min_context_ratio = self.config.min_context_ratio,
                "skipping warmup: context ratio below threshold"
            );
            return None;
        }

        let fast_prune_cfg = PruneConfig {
            keep_thinking_turns: usize::MAX,
            ..*prune_config
        };
        let pruned = prune_messages_for_compaction(messages, &fast_prune_cfg);
        if pruned.stats.tool_responses_masked == 0 {
            self.set_skip_reason(WarmerSkipReason::NoPrunableToolOutputs);
            return None;
        }

        let savings_ratio =
            1.0 - (pruned.stats.pruned_chars as f64 / pruned.stats.original_chars.max(1) as f64);
        if savings_ratio < self.config.min_savings_ratio {
            let savings_pct = (savings_ratio * 100.0).round().clamp(0.0, 100.0) as u8;
            let min_pct = (self.config.min_savings_ratio * 100.0)
                .round()
                .clamp(0.0, 100.0) as u8;
            self.set_skip_reason(WarmerSkipReason::SavingsBelowThreshold {
                savings_pct,
                min_pct,
            });
            tracing::debug!(
                target: "goose::compaction::warmer",
                savings_ratio,
                min_savings_ratio = self.config.min_savings_ratio,
                "skipping warmup: Tier-0 pruning savings below threshold"
            );
            return None;
        }

        let canonical_messages = canonicalize_for_warmup(pruned.messages);
        let payload_hash = hash_warmup_payload(system_prompt, tools, &canonical_messages);
        if last_warmed_hash == Some(payload_hash) {
            self.set_skip_reason(WarmerSkipReason::AlreadyWarm);
            tracing::debug!(
                target: "goose::compaction::warmer",
                "skipping warmup: pruned head already warm (content hash unchanged)"
            );
            return None;
        }

        let child_cancel = CancellationToken::new();
        {
            let Ok(mut guard) = self.inner.lock() else {
                return None;
            };
            if let Some(prev) = guard.in_flight_cancel.replace(child_cancel.clone()) {
                prev.cancel();
            }
            guard.last_skip_reason = None;
        }

        let inner = Arc::clone(&self.inner);
        let slot_probe = self.slot_probe.clone();
        let endpoint_host = self.endpoint_host.clone();
        let executor = Arc::clone(&self.executor);
        let timeout = self.config.timeout;
        let provider_name = self.provider_name.clone();
        let system_prompt = system_prompt.to_string();
        let tools = tools.to_vec();
        let mut warmup_messages = canonical_messages;
        if warmup_messages
            .last()
            .is_some_and(|m| m.role == rmcp::model::Role::Assistant)
        {
            warmup_messages.push(Message::user().with_text(" "));
        }

        let target_slot = self.target_slot();
        let handle = tokio::spawn(async move {
            if child_cancel.is_cancelled() {
                return;
            }

            // Layer 2: Optional /slots capability & idle check.
            if let (Some(probe), Some(host)) = (slot_probe.as_ref(), endpoint_host.as_deref()) {
                let current_cap = inner
                    .lock()
                    .map(|g| g.capability)
                    .unwrap_or(ServerCapability::Unknown);

                let should_probe = matches!(
                    current_cap,
                    ServerCapability::Unprobed | ServerCapability::MultiSlot { .. }
                );

                let effective_cap = if should_probe {
                    let probed = tokio::select! {
                        biased;
                        () = child_cancel.cancelled() => return,
                        cap = probe.probe(host) => cap,
                    };
                    if let Ok(mut guard) = inner.lock() {
                        guard.capability = probed;
                    }
                    probed
                } else {
                    current_cap
                };

                match effective_cap {
                    ServerCapability::SingleSlotConfirmed => {
                        if let Ok(mut guard) = inner.lock() {
                            guard.state =
                                WarmerState::Disabled(DisableReason::SingleSlotServerConfirmed);
                            guard.in_flight_cancel = None;
                        }
                        tracing::info!(
                            target: "goose::compaction::warmer",
                            provider = %provider_name,
                            host,
                            "disabling compaction warmer: server confirmed single KV slot"
                        );
                        return;
                    }
                    ServerCapability::MultiSlot {
                        all_idle: false,
                        total_slots,
                    } => {
                        tracing::debug!(
                            target: "goose::compaction::warmer",
                            provider = %provider_name,
                            total_slots,
                            "deferring warmup: multi-slot server currently busy"
                        );
                        if let Ok(mut guard) = inner.lock() {
                            guard.last_skip_reason = Some(WarmerSkipReason::ServerBusy);
                            guard.in_flight_cancel = None;
                        }
                        return;
                    }
                    ServerCapability::MultiSlot { all_idle: true, .. }
                    | ServerCapability::Unknown
                    | ServerCapability::Unprobed => {}
                }
            }

            if child_cancel.is_cancelled() {
                return;
            }

            let warmup_result = tokio::time::timeout(
                timeout,
                executor.warmup_in_slot(
                    &system_prompt,
                    &tools,
                    &warmup_messages,
                    target_slot,
                    child_cancel.clone(),
                ),
            )
            .await;

            if child_cancel.is_cancelled() {
                return;
            }

            let Ok(mut guard) = inner.lock() else {
                return;
            };
            guard.in_flight_cancel = None;

            match warmup_result {
                Ok(Ok(elapsed)) => {
                    guard.last_warmed_hash = Some(payload_hash);
                    guard.last_skip_reason = None;
                    if guard.state == WarmerState::Ready {
                        if matches!(guard.capability, ServerCapability::MultiSlot { .. }) {
                            guard.state = WarmerState::VerifiedMultiHead;
                        } else {
                            guard.state = WarmerState::TrialPendingVerification;
                        }
                    }
                    tracing::debug!(
                        target: "goose::compaction::warmer",
                        provider = %provider_name,
                        elapsed_ms = elapsed.as_millis() as u64,
                        state = ?guard.state,
                        "compaction cache-head warmup completed"
                    );
                }
                Ok(Err(err)) => {
                    if is_busy_or_rate_limited(&err) {
                        guard.state = WarmerState::Disabled(DisableReason::ServerBusyOrRateLimited);
                        tracing::warn!(
                            target: "goose::compaction::warmer",
                            provider = %provider_name,
                            %err,
                            "disabling compaction warmer: server busy or rate limited"
                        );
                    } else {
                        tracing::debug!(
                            target: "goose::compaction::warmer",
                            provider = %provider_name,
                            %err,
                            "compaction warmup failed transiently"
                        );
                    }
                }
                Err(_) => {
                    guard.last_warmed_hash = None;
                    guard.last_skip_reason = Some(WarmerSkipReason::TimedOut {
                        timeout_secs: timeout.as_secs(),
                    });
                    tracing::warn!(
                        target: "goose::compaction::warmer",
                        provider = %provider_name,
                        timeout_secs = timeout.as_secs(),
                        "compaction warmup timed out; skipping window without disabling warmer"
                    );
                }
            }
        });

        Some(handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    struct MockSlotProbe {
        capability: Mutex<ServerCapability>,
        calls: AtomicUsize,
    }

    impl MockSlotProbe {
        fn new(capability: ServerCapability) -> Self {
            Self {
                capability: Mutex::new(capability),
                calls: AtomicUsize::new(0),
            }
        }

        fn set(&self, capability: ServerCapability) {
            *self.capability.lock().unwrap() = capability;
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl SlotProbe for MockSlotProbe {
        async fn probe(&self, _endpoint_host: &str) -> ServerCapability {
            self.calls.fetch_add(1, Ordering::SeqCst);
            *self.capability.lock().unwrap()
        }
    }

    enum MockWarmupOutcome {
        Ok,
        RateLimited,
        Http503,
        Slow(Duration),
    }

    struct MockWarmupExecutor {
        calls: AtomicUsize,
        outcome: Mutex<MockWarmupOutcome>,
        last_messages: Mutex<Option<Vec<Message>>>,
    }

    impl MockWarmupExecutor {
        fn new(outcome: MockWarmupOutcome) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                outcome: Mutex::new(outcome),
                last_messages: Mutex::new(None),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn set_outcome(&self, outcome: MockWarmupOutcome) {
            *self.outcome.lock().unwrap() = outcome;
        }

        fn last_messages(&self) -> Option<Vec<Message>> {
            self.last_messages.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl WarmupExecutor for MockWarmupExecutor {
        async fn warmup(
            &self,
            _system_prompt: &str,
            _tools: &[Tool],
            messages: &[Message],
            cancel: CancellationToken,
        ) -> Result<Duration, ProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            *self.last_messages.lock().unwrap() = Some(messages.to_vec());
            let mode = {
                let guard = self.outcome.lock().unwrap();
                match *guard {
                    MockWarmupOutcome::Ok => 0,
                    MockWarmupOutcome::RateLimited => 1,
                    MockWarmupOutcome::Http503 => 2,
                    MockWarmupOutcome::Slow(d) => d.as_millis() as u64 + 100,
                }
            };
            match mode {
                0 => Ok(Duration::from_millis(5)),
                1 => Err(ProviderError::RateLimitExceeded {
                    details: "429 too many requests".to_string(),
                    retry_delay: None,
                }),
                2 => Err(ProviderError::RequestFailed(
                    "HTTP 503 Service Unavailable".to_string(),
                )),
                ms => {
                    let delay = Duration::from_millis(ms - 100);
                    let start = Instant::now();
                    tokio::select! {
                        biased;
                        () = cancel.cancelled() => Ok(start.elapsed()),
                        () = tokio::time::sleep(delay) => Ok(start.elapsed()),
                    }
                }
            }
        }
    }

    fn prunable_conversation(tool_pairs: usize, payload_chars: usize) -> Vec<Message> {
        let mut messages = vec![Message::user().with_text("inspect codebase")];
        let payload = "x".repeat(payload_chars);
        for i in 0..tool_pairs {
            messages.push(Message::assistant().with_tool_request(
                format!("call_{i}"),
                Ok(CallToolRequestParams::new("read_file")),
            ));
            let mut resp = Message::user();
            resp.add_tool_response_with_metadata(
                format!("call_{i}"),
                Ok(CallToolResult::success(vec![ContentBlock::text(
                    payload.clone(),
                )])),
                None,
            );
            messages.push(resp);
        }
        messages.push(Message::assistant().with_text("done"));
        messages
    }

    #[test]
    fn locality_classification_covers_loopback_rfc1918_and_cloud_blocklist() {
        // Loopback & local domains
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://127.0.0.1:13305")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://localhost:8000/v1")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://[::1]:8080")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://0.0.0.0:11434")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://workstation.local:8000")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://llm.localhost:8000")
        ));

        // RFC1918, link-local, CGNAT/Tailscale, IPv6 ULA
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://10.77.0.5:8000")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://172.16.10.2:8000")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://192.168.1.50:11434")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://100.64.12.34:8000")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://[fd12:3456:789a::1]:8000")
        ));
        assert!(is_local_zero_cost_endpoint(
            "openai",
            Some("http://[fe80::1]:8000")
        ));

        // Ollama defaults to local when host is None
        assert!(is_local_zero_cost_endpoint("ollama", None));
        assert!(!is_local_zero_cost_endpoint("openai", None));

        // Public cloud endpoints are rejected
        assert!(!is_local_zero_cost_endpoint(
            "openai",
            Some("https://api.openai.com")
        ));
        assert!(!is_local_zero_cost_endpoint(
            "openai",
            Some("https://172.32.0.1:443")
        ));
        assert!(!is_local_zero_cost_endpoint(
            "openai",
            Some("https://100.128.0.1:443")
        ));

        // Cloud provider blocklist rejects even loopback hosts
        for cloud in CLOUD_PROVIDER_BLOCKLIST {
            assert!(
                !is_local_zero_cost_endpoint(cloud, Some("http://127.0.0.1:8000")),
                "cloud provider '{cloud}' must be blocked"
            );
            assert!(
                !is_local_zero_cost_endpoint(cloud, None),
                "cloud provider '{cloud}' with None host must be blocked"
            );
        }
    }

    #[test]
    fn mode_off_and_auto_cloud_disable_immediately() {
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));

        let off = WarmerController::new(
            WarmerConfig {
                mode: WarmerMode::Off,
                ..WarmerConfig::default()
            },
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec.clone(),
        );
        assert_eq!(off.state(), WarmerState::Disabled(DisableReason::ModeOff));

        let cloud_auto = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("https://api.openai.com".to_string()),
            None,
            exec.clone(),
        );
        assert_eq!(
            cloud_auto.state(),
            WarmerState::Disabled(DisableReason::MeteredCloudEndpoint)
        );

        let cloud_always = WarmerController::new(
            WarmerConfig {
                mode: WarmerMode::Always,
                ..WarmerConfig::default()
            },
            "anthropic",
            Some("https://api.anthropic.com".to_string()),
            None,
            exec,
        );
        assert_eq!(cloud_always.state(), WarmerState::Ready);
    }

    #[tokio::test]
    async fn gates_enforce_context_ratio_savings_ratio_and_content_hash_dedup() {
        let probe = Arc::new(MockSlotProbe::new(ServerCapability::MultiSlot {
            total_slots: 2,
            all_idle: true,
        }));
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let controller = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            Some(probe),
            exec.clone(),
        );
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);

        // Below context_ratio (0.20 < 0.35): skipped.
        controller.observe_turn(TurnTelemetry {
            input_tokens: 20_000,
            cache_read_tokens: Some(19_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert!(!controller.maybe_spawn_warmup("sys", &[], &messages, &prune_cfg, 100_000));
        assert_eq!(exec.calls(), 0);

        // Above context_ratio (0.50 >= 0.35), but 0 masked tools (only 2 pairs <= keep_recent 4): skipped.
        controller.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        let small_msgs = prunable_conversation(2, 3_000);
        assert!(!controller.maybe_spawn_warmup("sys", &[], &small_msgs, &prune_cfg, 100_000));
        assert_eq!(exec.calls(), 0);
        assert_eq!(
            controller.last_skip_reason(),
            Some(WarmerSkipReason::NoPrunableToolOutputs)
        );

        // Qualifying savings: fires once.
        let handle = controller
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .expect("warmup should spawn");
        handle.await.unwrap();
        assert_eq!(exec.calls(), 1);
        assert_eq!(controller.state(), WarmerState::VerifiedMultiHead);
        assert!(controller.has_warm_head());
        assert_eq!(controller.last_skip_reason(), None);

        // Identical payload hash: deduplicated, 0 additional calls.
        assert!(!controller.maybe_spawn_warmup("sys", &[], &messages, &prune_cfg, 100_000));
        assert_eq!(exec.calls(), 1);
        assert_eq!(
            controller.last_skip_reason(),
            Some(WarmerSkipReason::AlreadyWarm)
        );

        // Modified system prompt changes hash: fires again.
        let handle2 = controller
            .spawn_warmup_handle("sys-v2", &[], &messages, &prune_cfg, 100_000)
            .expect("changed hash should spawn");
        handle2.await.unwrap();
        assert_eq!(exec.calls(), 2);
    }

    #[tokio::test]
    async fn layer2_slot_probe_handles_single_slot_and_busy_multi_slot() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);

        // 1) SingleSlotConfirmed disables warmer without executing warmup.
        let single_probe = Arc::new(MockSlotProbe::new(ServerCapability::SingleSlotConfirmed));
        let exec1 = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl1 = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:8001".to_string()),
            Some(single_probe),
            exec1.clone(),
        );
        ctrl1.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl1
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(
            ctrl1.state(),
            WarmerState::Disabled(DisableReason::SingleSlotServerConfirmed)
        );
        assert_eq!(exec1.calls(), 0);

        // 2) MultiSlot { all_idle: false } skips window without disabling; once idle, warms.
        let busy_probe = Arc::new(MockSlotProbe::new(ServerCapability::MultiSlot {
            total_slots: 2,
            all_idle: false,
        }));
        let exec2 = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl2 = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:8001".to_string()),
            Some(busy_probe.clone()),
            exec2.clone(),
        );
        ctrl2.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl2
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl2.state(), WarmerState::Ready);
        assert_eq!(exec2.calls(), 0);
        assert_eq!(ctrl2.last_skip_reason(), Some(WarmerSkipReason::ServerBusy));

        busy_probe.set(ServerCapability::MultiSlot {
            total_slots: 2,
            all_idle: true,
        });
        ctrl2
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl2.state(), WarmerState::VerifiedMultiHead);
        assert_eq!(exec2.calls(), 1);
        assert_eq!(busy_probe.calls(), 2);
    }

    #[tokio::test]
    async fn layer3_circuit_breaker_verifies_multi_head_and_detects_eviction() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);

        // A) Unknown probe -> 1 trial -> hot T+1 -> VerifiedMultiHead.
        let probe_ok = Arc::new(MockSlotProbe::new(ServerCapability::Unknown));
        let exec_ok = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl_ok = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            Some(probe_ok),
            exec_ok.clone(),
        );
        ctrl_ok.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(49_000),
            ttft_ms: 250,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl_ok
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl_ok.state(), WarmerState::TrialPendingVerification);
        // Must not fire a second warmup while TrialPendingVerification.
        assert!(!ctrl_ok.maybe_spawn_warmup("sys-v2", &[], &messages, &prune_cfg, 100_000));
        // Hot T+1 confirms VerifiedMultiHead.
        ctrl_ok.observe_turn(TurnTelemetry {
            input_tokens: 52_000,
            cache_read_tokens: Some(50_000),
            ttft_ms: 280,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert_eq!(ctrl_ok.state(), WarmerState::VerifiedMultiHead);

        // B) Cache hit collapse -> Disabled(EvictedLivePrefix).
        let exec_hit = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl_hit = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec_hit,
        );
        ctrl_hit.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(49_500),
            ttft_ms: 250,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl_hit
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl_hit.state(), WarmerState::TrialPendingVerification);
        ctrl_hit.observe_turn(TurnTelemetry {
            input_tokens: 52_000,
            cache_read_tokens: Some(1_000),
            ttft_ms: 400,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert_eq!(
            ctrl_hit.state(),
            WarmerState::Disabled(DisableReason::EvictedLivePrefix)
        );

        // C) TTFT spike (even without cache_read_tokens) -> Disabled(EvictedLivePrefix).
        let exec_ttft = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl_ttft = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec_ttft,
        );
        ctrl_ttft.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: None,
            ttft_ms: 400,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl_ttft
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl_ttft.state(), WarmerState::TrialPendingVerification);
        ctrl_ttft.observe_turn(TurnTelemetry {
            input_tokens: 52_000,
            cache_read_tokens: None,
            ttft_ms: 4_500,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert_eq!(
            ctrl_ttft.state(),
            WarmerState::Disabled(DisableReason::EvictedLivePrefix)
        );
    }

    #[tokio::test]
    async fn circuit_breaker_trips_on_rate_limit_and_503() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);

        for (outcome, expected) in [
            (
                MockWarmupOutcome::RateLimited,
                DisableReason::ServerBusyOrRateLimited,
            ),
            (
                MockWarmupOutcome::Http503,
                DisableReason::ServerBusyOrRateLimited,
            ),
        ] {
            let exec = Arc::new(MockWarmupExecutor::new(outcome));
            let ctrl = WarmerController::new(
                WarmerConfig {
                    timeout: Duration::from_millis(40),
                    ..WarmerConfig::default()
                },
                "openai",
                Some("http://127.0.0.1:13305".to_string()),
                None,
                exec,
            );
            ctrl.observe_turn(TurnTelemetry {
                input_tokens: 50_000,
                cache_read_tokens: Some(48_000),
                ttft_ms: 200,
                context_limit: 100_000,
                was_post_fast_compact: false,
            });
            ctrl.spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
                .unwrap()
                .await
                .unwrap();
            assert_eq!(ctrl.state(), WarmerState::Disabled(expected));
        }
    }

    #[tokio::test]
    async fn warmup_timeout_is_transient_skip_not_permanent_disable() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);
        let probe = Arc::new(MockSlotProbe::new(ServerCapability::MultiSlot {
            total_slots: 2,
            all_idle: true,
        }));
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Slow(
            Duration::from_secs(5),
        )));
        let ctrl = WarmerController::new(
            WarmerConfig {
                timeout: Duration::from_millis(40),
                ..WarmerConfig::default()
            },
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            Some(probe),
            exec.clone(),
        );
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });

        ctrl.spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(
            ctrl.state(),
            WarmerState::Ready,
            "timeout must not permanently disable the warmer"
        );
        assert!(
            !ctrl.has_warm_head(),
            "timed-out warmup must not report a warm head"
        );
        assert_eq!(
            ctrl.last_skip_reason(),
            Some(WarmerSkipReason::TimedOut { timeout_secs: 0 })
        );

        // Subsequent warmup with fast response succeeds without needing a session restart.
        exec.set_outcome(MockWarmupOutcome::Ok);
        ctrl.spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .expect("warmer should remain eligible after transient timeout")
            .await
            .unwrap();
        assert_eq!(ctrl.state(), WarmerState::VerifiedMultiHead);
        assert!(ctrl.has_warm_head());
        assert_eq!(ctrl.last_skip_reason(), None);

        // An observe_turn representing a new completed turn must invalidate the warm head.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 52_000,
            cache_read_tokens: Some(50_000),
            ttft_ms: 180,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert!(
            !ctrl.has_warm_head(),
            "observe_turn on a new turn must clear stale warm head"
        );

        // Re-warm and verify invalidate_warm_head also clears it.
        ctrl.spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert!(ctrl.has_warm_head());
        ctrl.invalidate_warm_head();
        assert!(
            !ctrl.has_warm_head(),
            "invalidate_warm_head must clear warm head"
        );
    }

    #[tokio::test]
    async fn warmup_closes_trailing_assistant_message_with_user_turn() {
        let prune_cfg = PruneConfig::default();
        let messages_ending_assistant = prunable_conversation(8, 3_000);
        assert_eq!(
            messages_ending_assistant.last().unwrap().role,
            rmcp::model::Role::Assistant
        );

        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec.clone(),
        );
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });

        ctrl.spawn_warmup_handle("sys", &[], &messages_ending_assistant, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        let sent = exec.last_messages().expect("warmup should have recorded messages");
        assert_eq!(
            sent.last().unwrap().role,
            rmcp::model::Role::User,
            "warmup payload must end with a closing user turn when conversation ends with assistant"
        );
        assert_eq!(sent.len(), messages_ending_assistant.len() + 1);

        // When conversation already ends with a User message, do not append an extra closing turn.
        let mut messages_ending_user = prunable_conversation(8, 3_000);
        messages_ending_user.pop(); // remove trailing assistant message -> ends with ToolResponse (User)
        assert_eq!(
            messages_ending_user.last().unwrap().role,
            rmcp::model::Role::User
        );
        let exec2 = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl2 = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec2.clone(),
        );
        ctrl2.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl2
            .spawn_warmup_handle("sys", &[], &messages_ending_user, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        let sent2 = exec2
            .last_messages()
            .expect("warmup should have recorded messages");
        assert_eq!(sent2.last().unwrap().role, rmcp::model::Role::User);
        assert_eq!(sent2.len(), messages_ending_user.len());
    }

    #[tokio::test]
    async fn cancel_in_flight_preempts_slow_warmup_promptly_without_disabling() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Slow(
            Duration::from_secs(10),
        )));
        let ctrl = WarmerController::new(
            WarmerConfig {
                timeout: Duration::from_secs(20),
                ..WarmerConfig::default()
            },
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec,
        );
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 200,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });

        let handle = ctrl
            .spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .expect("warmup should spawn");
        tokio::task::yield_now().await;

        let cancel_start = Instant::now();
        ctrl.cancel_in_flight();
        handle.await.unwrap();
        let elapsed = cancel_start.elapsed();

        assert!(
            elapsed < Duration::from_millis(50),
            "preemption took {elapsed:?}, expected < 50ms"
        );
        assert_eq!(ctrl.state(), WarmerState::Ready);
    }

    #[test]
    fn target_slot_starts_at_secondary_slot_and_toggles_after_fast_compact() {
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec,
        );
        assert_eq!(ctrl.target_slot(), 1, "initial warmup must target secondary slot 1");

        // Normal turns do not flip the target slot.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(49_000),
            ttft_ms: 400,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        assert_eq!(ctrl.target_slot(), 1);

        // Post-/compact --fast turn swaps live session onto the warmed slot -> toggle to slot 0.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 30_000,
            cache_read_tokens: Some(29_900),
            ttft_ms: 500,
            context_limit: 100_000,
            was_post_fast_compact: true,
        });
        assert_eq!(ctrl.target_slot(), 0);

        // Next /compact --fast toggles back to slot 1.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 25_000,
            cache_read_tokens: Some(24_900),
            ttft_ms: 500,
            context_limit: 100_000,
            was_post_fast_compact: true,
        });
        assert_eq!(ctrl.target_slot(), 1);
    }

    #[tokio::test]
    async fn layer3_high_cache_hit_ignores_ttft_spike_on_large_turn() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let ctrl = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            None,
            exec,
        );

        // Baseline: fast small-delta turn (400ms TTFT, 96% hit).
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 400,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });
        ctrl.spawn_warmup_handle("sys", &[], &messages, &prune_cfg, 100_000)
            .unwrap()
            .await
            .unwrap();
        assert_eq!(ctrl.state(), WarmerState::TrialPendingVerification);

        // Post-trial turn appends a large +13.5K tool output (30s TTFT),
        // but reports 86% cache hit -> live prefix was NOT evicted.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 96_000,
            cache_read_tokens: Some(83_000),
            ttft_ms: 30_000,
            context_limit: 200_000,
            was_post_fast_compact: false,
        });
        assert_eq!(
            ctrl.state(),
            WarmerState::VerifiedMultiHead,
            "high reported cache_read_tokens must override TTFT spike heuristic"
        );
    }

    #[tokio::test]
    async fn is_warm_for_requires_exact_prefix_match_and_consume_clears_warm_head() {
        let prune_cfg = PruneConfig::default();
        let messages = prunable_conversation(8, 3_000);
        let exec = Arc::new(MockWarmupExecutor::new(MockWarmupOutcome::Ok));
        let probe = Arc::new(MockSlotProbe::new(ServerCapability::MultiSlot {
            total_slots: 2,
            all_idle: true,
        }));
        let ctrl = WarmerController::new(
            WarmerConfig::default(),
            "openai",
            Some("http://127.0.0.1:13305".to_string()),
            Some(probe),
            exec,
        );

        // Baseline turn to clear context limit / input tokens.
        ctrl.observe_turn(TurnTelemetry {
            input_tokens: 50_000,
            cache_read_tokens: Some(48_000),
            ttft_ms: 400,
            context_limit: 100_000,
            was_post_fast_compact: false,
        });

        // Trigger warmup to establish a verified warm head.
        ctrl.spawn_warmup_handle("system prompt v1", &[], &messages, &prune_cfg, 100_000)
            .expect("should spawn warmup")
            .await
            .expect("warmup join");

        // Verify is_warm_for returns true on exact match
        assert!(
            ctrl.is_warm_for("system prompt v1", &[], &messages, &prune_cfg),
            "is_warm_for must return true for exact warmed prefix"
        );

        // Verify is_warm_for returns false on system prompt mismatch
        assert!(
            !ctrl.is_warm_for("system prompt v2 (timestamp drifted)", &[], &messages, &prune_cfg),
            "is_warm_for must return false when system prompt changes"
        );

        // Verify is_warm_for returns false on tools mismatch
        let dummy_tool = rmcp::model::Tool::new(
            "test_tool".to_string(),
            "description".to_string(),
            serde_json::Map::new(),
        );
        assert!(
            !ctrl.is_warm_for("system prompt v1", &[dummy_tool], &messages, &prune_cfg),
            "is_warm_for must return false when tools change"
        );

        // Verify is_warm_for returns false when conversation diverges
        let diverged_messages = prunable_conversation(4, 1_000);
        assert!(
            !ctrl.is_warm_for("system prompt v1", &[], &diverged_messages, &prune_cfg),
            "is_warm_for must return false when messages diverge"
        );

        let initial_slot = ctrl.target_slot();
        // Consume warm head
        ctrl.consume_warm_head();

        // After consumption: warm head is cleared and target slot flipped
        assert!(
            !ctrl.has_warm_head(),
            "consume_warm_head must clear warm head"
        );
        assert!(
            !ctrl.is_warm_for("system prompt v1", &[], &messages, &prune_cfg),
            "is_warm_for must return false after consume_warm_head"
        );
        assert_ne!(
            ctrl.target_slot(),
            initial_slot,
            "consume_warm_head must flip target_slot"
        );
    }
}
