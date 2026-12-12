//! ENGRAM through the MCP gateway (Buzz v1.7.0, items B1–B3).
//!
//! With `ENGRAM_VIA_GATEWAY` on, this agent holds **no ENGRAM credential**. Its
//! three ENGRAM paths go to the gateway instead, which holds the agent's PAT:
//!
//! | path | before | with the gateway |
//! |---|---|---|
//! | Goose's `engram` tools | config-file extension with `Authorization: Bearer <PAT>` | an HTTP `mcpServers` entry in `session/new`, `Authorization: Bearer <session token>` |
//! | skill fetch (`get_assigned_skill`) | MCP with the PAT | MCP via the gateway, NIP-98 per request |
//! | turn records (`/api/agent-turns`) | REST with the PAT | REST via the gateway, NIP-98 per request |
//!
//! The trust root is the agent's own Nostr key (already its identity on the
//! relay). A session token is minted with one NIP-98 request per Goose session;
//! it cannot mint another, and it never carries the PAT.
//!
//! Default **off**: with the switch unset nothing here runs and every path is
//! exactly v1.6.x.

use std::sync::OnceLock;
use std::time::Duration;

use base64::Engine;
use nostr::{EventBuilder, Keys, Kind, Tag};
use sha2::{Digest, Sha256};

/// The connection name Goose sees. Kept as `engram` so the model's tool names
/// (`engram__recall` …) and every skill text are unchanged.
pub const ENGRAM_SLUG: &str = "engram";

/// Where the gateway is when `MCP_GATEWAY_URL` is unset: it binds 127.0.0.1 in
/// the netns the agents share with it.
pub const DEFAULT_GATEWAY_URL: &str = "http://127.0.0.1:8840";

const MINT_TIMEOUT: Duration = Duration::from_secs(10);

/// The gateway, as this agent reaches it.
#[derive(Clone)]
pub struct GatewayConfig {
    base: String,
    keys: Keys,
    /// v1.8.0 B4: the session's ENGRAM project (`ENGRAM_PROJECT`), sent when a
    /// session token is minted so the gateway signs it into the token; the agent
    /// cannot change it mid-session (seam v1.23 §3 and §5). `None` mints a token
    /// without one, which is what every harness before v1.8.0 did.
    project: Option<String>,
}

impl std::fmt::Debug for GatewayConfig {
    // Never the key.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayConfig")
            .field("base", &self.base)
            .field("pubkey", &self.keys.public_key().to_hex())
            .field("project", &self.project)
            .finish()
    }
}

fn flag(value: Option<String>) -> bool {
    matches!(
        value
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

impl GatewayConfig {
    /// `Ok(None)` when `ENGRAM_VIA_GATEWAY` is off. `Err` when it is on and the
    /// URL is unusable — the caller must then NOT fall back to a PAT (there is
    /// none in the container), but report the path degraded.
    pub fn from_lookup<F>(get: F, keys: &Keys) -> Result<Option<Self>, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        if !flag(get("ENGRAM_VIA_GATEWAY")) {
            return Ok(None);
        }
        let raw = get("MCP_GATEWAY_URL")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_GATEWAY_URL.to_string());
        let url = reqwest::Url::parse(&raw)
            .map_err(|e| format!("MCP_GATEWAY_URL {raw:?} is not a URL: {e}"))?;
        if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
            return Err(format!("MCP_GATEWAY_URL {raw:?} is not an http(s) URL"));
        }
        let project = get("ENGRAM_PROJECT")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        Ok(Some(Self {
            base: raw.trim_end_matches('/').to_string(),
            keys: keys.clone(),
            project,
        }))
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// v1.8.0: the session's ENGRAM project, when `ENGRAM_PROJECT` is set.
    pub fn project(&self) -> Option<&str> {
        self.project.as_deref()
    }

    /// `<base>/mcp/<slug>/`
    pub fn mcp_url(&self, slug: &str) -> String {
        format!("{}/mcp/{slug}/", self.base)
    }

    /// `<base>/rest/<slug><route>`; `route` starts with `/`.
    pub fn rest_url(&self, slug: &str, route: &str) -> String {
        format!("{}/rest/{slug}{route}", self.base)
    }

    /// `Nostr <base64 kind-27235 event>` for one request. Re-sign per attempt:
    /// the gateway refuses a replayed event.
    pub fn nip98_header(
        &self,
        method: &str,
        url: &str,
        body: Option<&[u8]>,
    ) -> Result<String, String> {
        let mut tags = vec![
            Tag::parse(["u", url]).map_err(|e| format!("NIP-98 tag: {e}"))?,
            Tag::parse(["method", method]).map_err(|e| format!("NIP-98 tag: {e}"))?,
            Tag::parse(["nonce", &uuid::Uuid::new_v4().to_string()])
                .map_err(|e| format!("NIP-98 tag: {e}"))?,
        ];
        if let Some(b) = body.filter(|b| !b.is_empty()) {
            tags.push(
                Tag::parse(["payload", &hex::encode(Sha256::digest(b))])
                    .map_err(|e| format!("NIP-98 tag: {e}"))?,
            );
        }
        let event = EventBuilder::new(Kind::HttpAuth, "")
            .tags(tags)
            .sign_with_keys(&self.keys)
            .map_err(|e| format!("NIP-98 sign: {e}"))?;
        let json = serde_json::to_string(&event).map_err(|e| format!("NIP-98 serialise: {e}"))?;
        Ok(format!(
            "Nostr {}",
            base64::engine::general_purpose::STANDARD.encode(json)
        ))
    }

    /// The mint request's body: the session id and, from v1.8.0 (B4), the
    /// project. An older gateway ignores the extra field.
    pub fn mint_body(&self, sid: &str) -> Result<Vec<u8>, String> {
        let mut body = serde_json::json!({ "sid": sid });
        if let Some(project) = &self.project {
            body["project"] = serde_json::Value::String(project.clone());
        }
        serde_json::to_vec(&body).map_err(|e| format!("mint body: {e}"))
    }

    /// Mint a session token for one Goose session. `sid` is opaque to the
    /// gateway (≤128 printable, no spaces) and lands in its audit log.
    pub async fn mint(&self, sid: &str) -> Result<SessionToken, String> {
        let url = format!("{}/v1/session-token", self.base);
        let body = self.mint_body(sid)?;
        let auth = self.nip98_header("POST", &url, Some(&body))?;
        let http = reqwest::Client::builder()
            .timeout(MINT_TIMEOUT)
            .build()
            .map_err(|e| format!("could not build HTTP client: {e}"))?;
        let resp = http
            .post(&url)
            .header(reqwest::header::AUTHORIZATION, auth)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| format!("gateway unreachable: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status != 200 {
            // The gateway's refusal body is a short reason code, never a secret.
            return Err(format!(
                "gateway refused the token ({status}): {}",
                text.trim()
            ));
        }
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("gateway answer is not JSON: {e}"))?;
        let token = v["token"]
            .as_str()
            .filter(|t| !t.is_empty())
            .ok_or("gateway answer has no token")?
            .to_string();
        let expires_at = v["expires_at"]
            .as_i64()
            .ok_or("gateway answer has no expires_at")?;
        Ok(SessionToken { token, expires_at })
    }
}

/// A Goose session's credential at the gateway. `Debug` never prints the token.
#[derive(Clone)]
pub struct SessionToken {
    pub token: String,
    /// Unix seconds.
    pub expires_at: i64,
}

impl std::fmt::Debug for SessionToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionToken")
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

/// How this agent authenticates its OWN ENGRAM calls (skill fetch, turn records).
#[derive(Clone)]
pub enum EngramAuth {
    /// v1.6.x: the agent's PAT from the container environment.
    Pat(String),
    /// v1.7.0: NIP-98 to the gateway, which holds the PAT.
    Gateway(GatewayConfig),
}

impl std::fmt::Debug for EngramAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pat(_) => f.write_str("EngramAuth::Pat(<redacted>)"),
            Self::Gateway(g) => write!(f, "EngramAuth::Gateway({g:?})"),
        }
    }
}

impl EngramAuth {
    /// The `Authorization` header value for one request.
    pub fn header(&self, method: &str, url: &str, body: Option<&[u8]>) -> Result<String, String> {
        match self {
            Self::Pat(pat) => Ok(format!("Bearer {pat}")),
            Self::Gateway(g) => g.nip98_header(method, url, body),
        }
    }

    /// `/api/version` is open on ENGRAM; the gateway accepts nothing unsigned.
    pub fn version_header(&self, url: &str) -> Result<Option<String>, String> {
        match self {
            Self::Pat(_) => Ok(None),
            Self::Gateway(g) => g.nip98_header("GET", url, None).map(Some),
        }
    }

    pub fn is_gateway(&self) -> bool {
        matches!(self, Self::Gateway(_))
    }
}

// ── process-wide install ────────────────────────────────────────────────────

static INSTALLED: OnceLock<Result<Option<GatewayConfig>, String>> = OnceLock::new();

/// Read the switch once, at process start, with the agent's own keys. Later
/// calls are no-ops. Logs one line saying which path this agent is on.
pub fn install_from_env(keys: &Keys) {
    let result = GatewayConfig::from_lookup(|n| std::env::var(n).ok(), keys);
    match &result {
        Ok(Some(g)) => tracing::info!(
            gateway = %g.base(),
            "engram via gateway: on (skill fetch, turn records and Goose's engram tools go through the gateway; no PAT needed)"
        ),
        Ok(None) => {}
        Err(why) => tracing::error!("engram via gateway: ON but misconfigured: {why}"),
    }
    let _ = INSTALLED.set(result);
}

/// What [`install_from_env`] found. `Ok(None)` if it never ran (tests, tools).
pub fn installed() -> Result<Option<GatewayConfig>, String> {
    INSTALLED.get().cloned().unwrap_or(Ok(None))
}

/// A `sid` for the gateway's audit log: the agent, the channel, and a random
/// suffix so two sessions in one channel stay distinct. Printable, no spaces.
pub fn session_sid(agent: &str, channel: Option<uuid::Uuid>) -> String {
    let agent: String = agent
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .take(32)
        .collect();
    let channel = channel
        .map(|c| c.to_string())
        .unwrap_or_else(|| "none".into());
    let suffix = uuid::Uuid::new_v4().simple().to_string();
    format!(
        "{}:{channel}:{}",
        if agent.is_empty() { "agent" } else { &agent },
        &suffix[..12]
    )
}

/// Whether a session whose token expires at `expires_at` must be replaced
/// before a turn that may last `max_turn`: no turn may outlive its token
/// (plan §6.2: 24 h tokens, renewed at 24 h − `max_turn`).
pub fn token_too_short(expires_at: i64, now: i64, max_turn: Duration) -> bool {
    expires_at - now <= max_turn.as_secs() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use nostr::JsonUtil;

    fn keys() -> Keys {
        Keys::parse("1111111111111111111111111111111111111111111111111111111111111111").unwrap()
    }

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let owned: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| {
            owned
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        }
    }

    // ── v1.8.0 B4: the session token carries the project ────────────────

    #[test]
    fn mint_body_carries_the_project_when_configured() {
        let g = GatewayConfig::from_lookup(
            lookup(&[
                ("ENGRAM_VIA_GATEWAY", "1"),
                ("ENGRAM_PROJECT", " project:b5cb944650f21b76 "),
            ]),
            &keys(),
        )
        .unwrap()
        .unwrap();
        let body: serde_json::Value =
            serde_json::from_slice(&g.mint_body("chan:abc").unwrap()).unwrap();
        assert_eq!(
            body,
            serde_json::json!({"sid": "chan:abc", "project": "project:b5cb944650f21b76"}),
            "trimmed, and sent alongside the sid"
        );
    }

    #[test]
    fn mint_body_without_a_project_is_exactly_the_v1_7_body() {
        // Control: an agent with no ENGRAM_PROJECT (or an empty one) mints as before.
        for env in [
            vec![("ENGRAM_VIA_GATEWAY", "1")],
            vec![("ENGRAM_VIA_GATEWAY", "1"), ("ENGRAM_PROJECT", "  ")],
        ] {
            let g = GatewayConfig::from_lookup(lookup(&env), &keys())
                .unwrap()
                .unwrap();
            let body: serde_json::Value =
                serde_json::from_slice(&g.mint_body("chan:abc").unwrap()).unwrap();
            assert_eq!(body, serde_json::json!({"sid": "chan:abc"}));
        }
    }

    #[test]
    fn off_unless_switched_on() {
        assert!(GatewayConfig::from_lookup(lookup(&[]), &keys())
            .unwrap()
            .is_none());
        assert!(
            GatewayConfig::from_lookup(lookup(&[("ENGRAM_VIA_GATEWAY", "0")]), &keys())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn on_defaults_to_localhost_and_builds_urls() {
        let g = GatewayConfig::from_lookup(lookup(&[("ENGRAM_VIA_GATEWAY", "1")]), &keys())
            .unwrap()
            .unwrap();
        assert_eq!(g.base(), "http://127.0.0.1:8840");
        assert_eq!(g.mcp_url("engram"), "http://127.0.0.1:8840/mcp/engram/");
        assert_eq!(
            g.rest_url("engram", "/api/agent-turns"),
            "http://127.0.0.1:8840/rest/engram/api/agent-turns"
        );
    }

    #[test]
    fn a_bad_url_is_an_error_not_off() {
        let e = GatewayConfig::from_lookup(
            lookup(&[("ENGRAM_VIA_GATEWAY", "on"), ("MCP_GATEWAY_URL", "ftp://x")]),
            &keys(),
        )
        .unwrap_err();
        assert!(e.contains("MCP_GATEWAY_URL"));
    }

    #[test]
    fn nip98_header_is_a_signed_kind_27235_for_this_request() {
        let g = GatewayConfig::from_lookup(lookup(&[("ENGRAM_VIA_GATEWAY", "1")]), &keys())
            .unwrap()
            .unwrap();
        let url = g.mcp_url("engram");
        let h = g.nip98_header("POST", &url, Some(b"{}")).unwrap();
        let json = base64::engine::general_purpose::STANDARD
            .decode(h.strip_prefix("Nostr ").unwrap())
            .unwrap();
        let ev = nostr::Event::from_json(json).unwrap();
        ev.verify().unwrap();
        assert_eq!(ev.kind, Kind::HttpAuth);
        assert_eq!(ev.pubkey, keys().public_key());
        let tag = |name: &str| {
            ev.tags
                .iter()
                .find(|t| t.as_slice()[0] == name)
                .map(|t| t.as_slice()[1].clone())
        };
        assert_eq!(tag("u").as_deref(), Some(url.as_str()));
        assert_eq!(tag("method").as_deref(), Some("POST"));
        assert_eq!(tag("payload"), Some(hex::encode(Sha256::digest(b"{}"))));
        // Fresh per call: the gateway refuses a replay.
        assert_ne!(h, g.nip98_header("POST", &url, Some(b"{}")).unwrap());
    }

    #[test]
    fn a_pat_is_a_bearer_and_never_printed() {
        let auth = EngramAuth::Pat("engram_pat_secret".into());
        assert_eq!(
            auth.header("POST", "u", None).unwrap(),
            "Bearer engram_pat_secret"
        );
        assert!(!format!("{auth:?}").contains("secret"));
        assert!(!auth.is_gateway());
    }

    #[test]
    fn version_needs_a_signature_only_through_the_gateway() {
        assert!(EngramAuth::Pat("p".into())
            .version_header("u")
            .unwrap()
            .is_none());
        let g = GatewayConfig::from_lookup(lookup(&[("ENGRAM_VIA_GATEWAY", "1")]), &keys())
            .unwrap()
            .unwrap();
        assert!(EngramAuth::Gateway(g)
            .version_header("u")
            .unwrap()
            .unwrap()
            .starts_with("Nostr "));
    }

    #[test]
    fn sid_is_printable_without_spaces_and_unique() {
        let ch = uuid::Uuid::nil();
        let a = session_sid("BE Researcher!", Some(ch));
        assert!(a.starts_with("BEResearcher:00000000-0000-0000-0000-000000000000:"));
        assert!(a.len() <= 128 && a.chars().all(|c| c.is_ascii_graphic()));
        assert_ne!(a, session_sid("BE Researcher!", Some(ch)));
    }

    #[test]
    fn a_token_is_too_short_once_it_cannot_cover_a_whole_turn() {
        let turn = Duration::from_secs(7200);
        assert!(!token_too_short(1_000_000 + 86_400, 1_000_000, turn));
        assert!(!token_too_short(1_000_000 + 7201, 1_000_000, turn));
        assert!(token_too_short(1_000_000 + 7200, 1_000_000, turn));
        assert!(token_too_short(1_000_000 - 1, 1_000_000, turn));
    }

    #[test]
    fn debug_never_prints_a_token() {
        let t = SessionToken {
            token: "gw1.secret.mac".into(),
            expires_at: 5,
        };
        assert!(!format!("{t:?}").contains("secret"));
    }
}
