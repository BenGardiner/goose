//! Layer-2 `/slots` capability probe for local `llama-server`-compatible
//! inference servers.

use std::time::Duration;

use async_trait::async_trait;
use oi_kit_agent::compaction::{ServerCapability, SlotProbe};
use serde::Deserialize;

const DEFAULT_SLOT_PROBE_TIMEOUT: Duration = Duration::from_secs(1);

#[derive(Debug, Deserialize)]
struct LlamaSlotInfo {
    #[serde(default)]
    is_processing: bool,
}

/// Lightweight HTTP probe that queries `GET {origin}/slots` to detect whether a
/// local `llama-server` exposes multiple KV cache slots and whether all slots
/// are currently idle.
///
/// Any non-200 response (such as `404` from proxies like Lemonade, LM Studio,
/// vLLM, or Ollama), timeout, or parse error cleanly returns
/// [`ServerCapability::Unknown`] so the warmer safely delegates to Layer-3
/// empirical eviction detection without ever failing a turn.
#[derive(Debug, Clone)]
pub struct LlamaServerSlotProbe {
    client: reqwest::Client,
    timeout: Duration,
}

impl Default for LlamaServerSlotProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl LlamaServerSlotProbe {
    /// Create a probe with the default 1-second request timeout.
    pub fn new() -> Self {
        Self::with_timeout(DEFAULT_SLOT_PROBE_TIMEOUT)
    }

    /// Create a probe with a custom HTTP request timeout.
    pub fn with_timeout(timeout: Duration) -> Self {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { client, timeout }
    }

    fn slots_url(endpoint_host: &str) -> Option<String> {
        let trimmed = endpoint_host.trim();
        if trimmed.is_empty() {
            return None;
        }
        let candidate = if trimmed.contains("://") {
            trimmed.to_string()
        } else {
            format!("http://{trimmed}")
        };
        let parsed = url::Url::parse(&candidate).ok()?;
        let origin = parsed.origin().ascii_serialization();
        if origin == "null" {
            return None;
        }
        Some(format!("{origin}/slots"))
    }
}

#[async_trait]
impl SlotProbe for LlamaServerSlotProbe {
    async fn probe(&self, endpoint_host: &str) -> ServerCapability {
        let Some(url) = Self::slots_url(endpoint_host) else {
            return ServerCapability::Unknown;
        };

        let response = match self.client.get(&url).timeout(self.timeout).send().await {
            Ok(resp) => resp,
            Err(err) => {
                tracing::debug!(
                    target: "goose::compaction::warmer",
                    %url,
                    %err,
                    "slot probe request failed; delegating to Layer-3 telemetry"
                );
                return ServerCapability::Unknown;
            }
        };

        if !response.status().is_success() {
            tracing::debug!(
                target: "goose::compaction::warmer",
                %url,
                status = %response.status(),
                "slot probe returned non-200 status; delegating to Layer-3 telemetry"
            );
            return ServerCapability::Unknown;
        }

        let Ok(slots) = response.json::<Vec<LlamaSlotInfo>>().await else {
            tracing::debug!(
                target: "goose::compaction::warmer",
                %url,
                "slot probe returned non-slot JSON; delegating to Layer-3 telemetry"
            );
            return ServerCapability::Unknown;
        };

        match slots.len() {
            0 => ServerCapability::Unknown,
            1 => ServerCapability::SingleSlotConfirmed,
            total_slots => ServerCapability::MultiSlot {
                total_slots,
                all_idle: slots.iter().all(|slot| !slot.is_processing),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn probe_detects_multi_slot_all_idle() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "id": 0, "is_processing": false },
                { "id": 1, "is_processing": false }
            ])))
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::new();
        assert_eq!(
            probe.probe(&format!("{}/api/v1", server.uri())).await,
            ServerCapability::MultiSlot {
                total_slots: 2,
                all_idle: true,
            }
        );
    }

    #[tokio::test]
    async fn probe_detects_multi_slot_busy() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "id": 0, "is_processing": true },
                { "id": 1, "is_processing": false }
            ])))
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::new();
        assert_eq!(
            probe.probe(&server.uri()).await,
            ServerCapability::MultiSlot {
                total_slots: 2,
                all_idle: false,
            }
        );
    }

    #[tokio::test]
    async fn probe_detects_single_slot_confirmed() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                { "id": 0, "is_processing": false }
            ])))
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::new();
        assert_eq!(
            probe.probe(&server.uri()).await,
            ServerCapability::SingleSlotConfirmed
        );
    }

    #[tokio::test]
    async fn probe_returns_unknown_on_404_proxy() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::new();
        assert_eq!(probe.probe(&server.uri()).await, ServerCapability::Unknown);
    }

    #[tokio::test]
    async fn probe_returns_unknown_on_malformed_json() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(ResponseTemplate::new(200).set_body_string("{not-an-array"))
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::new();
        assert_eq!(probe.probe(&server.uri()).await, ServerCapability::Unknown);
    }

    #[tokio::test]
    async fn probe_returns_unknown_on_timeout() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/slots"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_millis(250))
                    .set_body_json(json!([
                        { "id": 0, "is_processing": false },
                        { "id": 1, "is_processing": false }
                    ])),
            )
            .mount(&server)
            .await;

        let probe = LlamaServerSlotProbe::with_timeout(Duration::from_millis(50));
        assert_eq!(probe.probe(&server.uri()).await, ServerCapability::Unknown);
    }
}
