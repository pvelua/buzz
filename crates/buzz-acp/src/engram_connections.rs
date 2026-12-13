//! v1.8.0 B5/B6: which MCP connections this agent has in this project
//! (seam v1.23 §3, `get_assigned_connections`).
//!
//! At session start, and only while ENGRAM's `seam_accepts` lists
//! `connections`, buzz-acp asks ENGRAM for the calling agent's connections and
//! gives Goose one HTTP `mcpServers` entry per REGISTERED connection, each
//! through the gateway with the session's token. The answer never carries a
//! secret: the gateway resolves those itself (§5).
//!
//! Everything that decides meaning here is a pure function over the tool's
//! text, so it is tested without a network. The fetch reuses the skill
//! client's tested three-request handshake.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

/// The capability that turns this on (seam v1.23 §7).
pub const CAP_CONNECTIONS: &str = "connections";

/// The connections lookup gets this long at session start. A slow ENGRAM must
/// not hold a session hostage; on timeout the session starts with `engram` only.
pub const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Set by the hourly capability check (`turn_sender::watch_capabilities`).
/// False until read and on any failure, so a harness facing an ENGRAM without
/// v1.23 keeps today's static `engram` connection.
pub static ACCEPTED: LazyLock<Arc<AtomicBool>> = LazyLock::new(|| Arc::new(AtomicBool::new(false)));

pub fn accepted() -> bool {
    ACCEPTED.load(Ordering::Relaxed)
}

/// A connection a skill requires but that has no usable token (§3 `unbound`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unbound {
    pub slug: String,
    /// `not_bound`, `not_registered`, `retired` or `expired`.
    pub reason: String,
    /// The names of the parts that require it.
    pub required_by: Vec<String>,
}

/// What ENGRAM answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionSet {
    /// `status: connections_disabled`: keep the static configuration, say nothing.
    Disabled,
    Ok {
        /// Registered connections to give Goose, in ENGRAM's order. Never
        /// `engram`, which the session always has.
        registered: Vec<String>,
        unbound: Vec<Unbound>,
    },
}

/// A slug is also part of a URL path here, so it is checked, not trusted.
fn slug_ok(slug: &str) -> bool {
    let b = slug.as_bytes();
    (2..=32).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}

/// Read `get_assigned_connections`' text into a `ConnectionSet`.
pub fn interpret(text: &str) -> Result<ConnectionSet, String> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("connections answer is not JSON: {e}"))?;
    match v.get("status").and_then(|s| s.as_str()) {
        Some("connections_disabled") => return Ok(ConnectionSet::Disabled),
        Some("ok") => {}
        other => return Err(format!("connections answer has status {other:?}")),
    }
    let mut registered = Vec::new();
    for c in v
        .get("connections")
        .and_then(|c| c.as_array())
        .into_iter()
        .flatten()
    {
        let Some(slug) = c.get("slug").and_then(|s| s.as_str()) else {
            continue;
        };
        let built_in = c.get("built_in").and_then(|b| b.as_bool()).unwrap_or(false);
        if built_in || slug == crate::engram_gateway::ENGRAM_SLUG {
            continue; // the session always has engram, through its own entry
        }
        if !slug_ok(slug) {
            tracing::warn!(slug, "ignoring a connection with an invalid slug");
            continue;
        }
        if !registered.iter().any(|s: &String| s == slug) {
            registered.push(slug.to_string());
        }
    }
    let unbound = v
        .get("unbound")
        .and_then(|u| u.as_array())
        .into_iter()
        .flatten()
        .filter_map(|u| {
            let slug = u.get("slug")?.as_str()?.to_string();
            let reason = u
                .get("reason")
                .and_then(|r| r.as_str())
                .unwrap_or("not_bound")
                .to_string();
            let required_by = u
                .get("required_by")
                .and_then(|r| r.as_array())
                .into_iter()
                .flatten()
                .filter_map(|p| p.get("name").and_then(|n| n.as_str()).map(str::to_string))
                .collect();
            Some(Unbound {
                slug,
                reason,
                required_by,
            })
        })
        .collect();
    Ok(ConnectionSet::Ok {
        registered,
        unbound,
    })
}

/// The latest `unbound` set (B6). Process-wide: an agent has one project.
static UNBOUND: LazyLock<std::sync::Mutex<Vec<Unbound>>> =
    LazyLock::new(|| std::sync::Mutex::new(Vec::new()));

/// Record the latest `unbound` set; log once whenever it changes, so a missing
/// token is visible without repeating on every session.
pub fn note_unbound(unbound: &[Unbound]) {
    let mut cur = UNBOUND.lock().unwrap_or_else(|e| e.into_inner());
    if cur.as_slice() == unbound {
        return;
    }
    for u in unbound {
        tracing::warn!(
            slug = %u.slug,
            reason = %u.reason,
            required_by = ?u.required_by,
            "engram connections: a skill requires a connection with no usable token (degraded)"
        );
    }
    if unbound.is_empty() && !cur.is_empty() {
        tracing::info!("engram connections: every required connection is bound again");
    }
    *cur = unbound.to_vec();
}

/// The connections a skill requires that are currently unusable (B6).
pub fn current_unbound() -> Vec<Unbound> {
    UNBOUND.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

// ── B6: degraded mode (seam v1.23 §3) ───────────────────────────────────
//
// A required connection with no usable token is announced in each room the
// agent is woken in, ONCE per change, and the model is told not to attempt the
// work that needs it. The connection is also simply absent from the session, so
// its tools do not exist for the model -- the note is what turns a confusing
// "no such tool" into a clear "cannot until a token is bound".

/// What each room was last told, as an order-free signature of the unbound set.
static TOLD: LazyLock<std::sync::Mutex<std::collections::HashMap<String, String>>> =
    LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub fn signature(unbound: &[Unbound]) -> String {
    let mut parts: Vec<String> = unbound
        .iter()
        .map(|u| format!("{}:{}", u.slug, u.reason))
        .collect();
    parts.sort();
    parts.join(",")
}

/// What to post in a room: `Some(body)` when the room has not been told about
/// the current unbound set, or was told and it has since cleared.
pub fn decide_notice(current: &[Unbound], told: Option<&str>) -> Option<String> {
    let sig = signature(current);
    match (current.is_empty(), told) {
        (false, Some(t)) if t == sig => None,
        (false, _) => Some(notice_body(current)),
        (true, Some(_)) => Some(
            "✅ The note above no longer applies: every connection my skill needs now has a token."
                .to_string(),
        ),
        (true, None) => None,
    }
}

pub fn notice_body(unbound: &[Unbound]) -> String {
    let list = unbound
        .iter()
        .map(|u| {
            let by = if u.required_by.is_empty() {
                String::new()
            } else {
                format!(", needed by {}", u.required_by.join(", "))
            };
            format!("`{}` ({}{})", u.slug, u.reason.replace('_', " "), by)
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "⚠️ My skill needs connections I cannot use yet: {list}. I will not attempt work that needs them; \
         everything else works as usual. They come back automatically once a token is bound in ENGRAM."
    )
}

/// The cheap pre-check the inbound path runs on every accepted event.
pub fn announcement_possible() -> bool {
    !UNBOUND.lock().map(|u| u.is_empty()).unwrap_or(true)
        || !TOLD.lock().map(|t| t.is_empty()).unwrap_or(true)
}

/// Decide against the process-wide state and record what was said.
pub fn announcement_for(channel: &str) -> Option<String> {
    let current = current_unbound();
    let mut told = TOLD.lock().ok()?;
    let body = decide_notice(&current, told.get(channel).map(String::as_str))?;
    if current.is_empty() {
        told.remove(channel);
    } else {
        told.insert(channel.to_string(), signature(&current));
    }
    Some(body)
}

pub async fn maybe_announce(channel_id: uuid::Uuid) {
    if let Some(body) = announcement_for(&channel_id.to_string()) {
        crate::engram_skill::post_notice(channel_id, &body, "connections").await;
    }
}

/// A line for the session's system prompt naming its ENGRAM project (v1.8.0,
/// agreed 2026-12-13). Without it the model guesses: on DEV it passed the Buzz
/// channel's UUID as `project` and `get_assigned_connections` failed.
pub fn project_note(project: &str) -> Option<String> {
    if !project.starts_with("project:") {
        return None;
    }
    Some(format!(
        "Your ENGRAM project in this session is `{project}`. Pass it wherever an ENGRAM tool asks for a \
         project. A Buzz channel id is not an ENGRAM project."
    ))
}

/// A line for the session's system prompt naming what is missing (B6).
pub fn model_note(unbound: &[Unbound]) -> Option<String> {
    if unbound.is_empty() {
        return None;
    }
    let slugs = unbound
        .iter()
        .map(|u| format!("`{}`", u.slug))
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "Connections your skill requires are not available in this session: {slugs} (no usable token). \
         Do not attempt work that needs them, and do not look for another way to reach those services. \
         Say plainly that it cannot be done until the agent's owner binds a token, and continue with \
         everything else."
    ))
}

// ── B7: the connection doorbell (seam v1.23 §6) ─────────────────────────
//
// Recognised like a skill doorbell (author = the pinned seam key, `p`-tags this
// agent) and keyed on `action.tools` naming `get_assigned_connections`, NEVER on
// the kind alone: the owner's copies are the same kind but name
// `list_connection_bindings`, and must reach the model (ENGRAM Lead's B7 note;
// otherwise an agent that owns a sub-agent would swallow token-change and
// expiry warnings).

const CONNECTION_DOORBELL_TOOL: &str = "get_assigned_connections";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionDoorbell {
    pub project: Option<String>,
}

pub fn read_connection_doorbell(body: &str) -> Option<ConnectionDoorbell> {
    for line in body.lines() {
        let line = line.trim();
        if !line.starts_with('{') {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let names_the_tool = value
            .get("tools")
            .and_then(|t| t.as_array())
            .is_some_and(|tools| {
                tools
                    .iter()
                    .any(|t| t.as_str() == Some(CONNECTION_DOORBELL_TOOL))
            });
        if names_the_tool {
            return Some(ConnectionDoorbell {
                project: value
                    .get("args")
                    .and_then(|a| a.get("project"))
                    .and_then(|p| p.as_str())
                    .map(str::to_string),
            });
        }
    }
    None
}

pub fn connection_doorbell_from_adapter(
    seam_pubkey: &str,
    author_hex: &str,
    body: &str,
) -> Option<ConnectionDoorbell> {
    if !author_hex.eq_ignore_ascii_case(seam_pubkey) {
        return None;
    }
    read_connection_doorbell(body)
}

/// The last connection set seen (registered + unbound), to tell a change.
/// (sorted registered slugs, unbound signature).
type SetKey = (Vec<String>, String);

static LAST_SET: LazyLock<std::sync::Mutex<Option<SetKey>>> =
    LazyLock::new(|| std::sync::Mutex::new(None));

/// Whether `(registered, unbound)` differs from the last set seen; records it.
pub fn record_set(registered: &[String], unbound: &[Unbound]) -> bool {
    let mut sorted = registered.to_vec();
    sorted.sort();
    let next = (sorted, signature(unbound));
    let mut last = LAST_SET.lock().unwrap_or_else(|e| e.into_inner());
    let changed = last.as_ref() != Some(&next);
    *last = Some(next);
    changed
}

/// Refetch on a doorbell; on a change, start a fresh session at the next
/// message. Returns the receipt: 🔌 refetched and nothing unbound, ⚠️ something
/// is unbound or the refetch failed, `None` when connections are not in use.
pub async fn handle_connection_doorbell(doorbell: &ConnectionDoorbell) -> Option<&'static str> {
    let gateway = crate::engram_gateway::installed().ok().flatten()?;
    let project = gateway.project()?.to_string();
    if doorbell.project.as_deref().is_some_and(|p| p != project) {
        tracing::warn!(named = ?doorbell.project, %project,
            "connection doorbell names another project; not acting on it");
        return None;
    }
    match fetch(&gateway, &project).await {
        Ok(ConnectionSet::Ok {
            registered,
            unbound,
        }) => {
            if record_set(&registered, &unbound) {
                crate::engram_skill::bump_session_generation();
                tracing::info!(connections = ?registered, unbound = unbound.len(),
                    "engram connections: doorbell refetch changed the set; next message starts a fresh session");
            }
            note_unbound(&unbound);
            Some(if unbound.is_empty() { "🔌" } else { "⚠️" })
        }
        Ok(ConnectionSet::Disabled) => None,
        Err(why) => {
            tracing::warn!("engram connections: doorbell refetch failed ({why})");
            Some("⚠️")
        }
    }
}

/// Ask ENGRAM, through the gateway as this agent, for its connections in `project`.
pub async fn fetch(
    gateway: &crate::engram_gateway::GatewayConfig,
    project: &str,
) -> Result<ConnectionSet, String> {
    let client = crate::engram_skill::EngramSkillClient::new(
        gateway.mcp_url(crate::engram_gateway::ENGRAM_SLUG),
        crate::engram_gateway::EngramAuth::Gateway(gateway.clone()),
        FETCH_TIMEOUT,
    )?;
    let text = client
        .call_tool(
            "get_assigned_connections",
            serde_json::json!({ "project": project }),
        )
        .await?;
    interpret(&text)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_project_note_names_an_engram_project_and_nothing_else() {
        let n = project_note("project:b5cb944650f21b76").unwrap();
        assert!(n.contains("`project:b5cb944650f21b76`"));
        assert!(n.contains("not an ENGRAM project"));
        // A channel UUID or an empty value must never be presented as the project.
        assert_eq!(project_note("7dfc1946-10d3-4497-8080-94db7575fc70"), None);
        assert_eq!(project_note(""), None);
    }

    use super::*;

    /// The contract's own example (seam v1.23 §3), verbatim in shape.
    const CONTRACT: &str = r#"{
      "status": "ok", "project_id": "project:b5cb944650f21b76", "agent_user_id": "user_067",
      "connections": [
        {"slug": "engram", "built_in": true, "allowed_tools": null},
        {"slug": "github", "connection_id": "c1", "url": "https://api.githubcopilot.com/mcp/",
         "binding_id": "b1", "binding_level": "project", "acts_as": "agent",
         "allowed_tools": ["create_issue", "get_file_contents"]}
      ],
      "unbound": [
        {"slug": "jira", "reason": "not_bound", "required_by": [{"chain_id": "x", "name": "buzz-coder"}]}
      ],
      "resolved_at": "2026-12-10T12:00:00Z"
    }"#;

    #[test]
    fn the_contract_example_yields_github_and_one_unbound() {
        assert_eq!(
            interpret(CONTRACT).unwrap(),
            ConnectionSet::Ok {
                registered: vec!["github".into()],
                unbound: vec![Unbound {
                    slug: "jira".into(),
                    reason: "not_bound".into(),
                    required_by: vec!["buzz-coder".into()],
                }],
            }
        );
    }

    #[test]
    fn engram_is_never_added_twice_even_if_not_marked_built_in() {
        let text = r#"{"status":"ok","connections":[{"slug":"engram"},{"slug":"tavily"},{"slug":"tavily"}]}"#;
        assert_eq!(
            interpret(text).unwrap(),
            ConnectionSet::Ok {
                registered: vec!["tavily".into()],
                unbound: vec![]
            }
        );
    }

    #[test]
    fn disabled_means_the_static_configuration() {
        assert_eq!(
            interpret(r#"{"status":"connections_disabled"}"#).unwrap(),
            ConnectionSet::Disabled
        );
    }

    #[test]
    fn a_slug_that_could_change_the_url_path_is_dropped() {
        let text = r#"{"status":"ok","connections":[{"slug":"../rest/engram"},{"slug":"A"},{"slug":"github-acme"}]}"#;
        assert_eq!(
            interpret(text).unwrap(),
            ConnectionSet::Ok {
                registered: vec!["github-acme".into()],
                unbound: vec![]
            }
        );
    }

    fn unbound(slug: &str) -> Unbound {
        Unbound {
            slug: slug.into(),
            reason: "not_bound".into(),
            required_by: vec!["buzz-coder".into()],
        }
    }

    #[test]
    fn a_room_is_told_once_per_change_and_on_recovery() {
        let set = vec![unbound("github")];
        let body = decide_notice(&set, None).expect("first time: tell the room");
        assert!(
            body.contains("`github`") && body.contains("not bound") && body.contains("buzz-coder")
        );
        assert_eq!(
            decide_notice(&set, Some(&signature(&set))),
            None,
            "same set: silence"
        );
        assert!(
            decide_notice(&[unbound("tavily")], Some(&signature(&set))).is_some(),
            "a different set is news"
        );
        let rec = decide_notice(&[], Some(&signature(&set)))
            .expect("cleared after telling: close the loop");
        assert!(rec.contains("no longer applies"));
        // Good news must not wear the warning sign (DEV, 2026-12-13).
        assert!(!rec.starts_with("⚠️"), "{rec}");
        assert_eq!(
            decide_notice(&[], None),
            None,
            "healthy and never told: nothing"
        );
    }

    #[test]
    fn the_model_is_told_only_when_something_is_missing() {
        assert_eq!(model_note(&[]), None);
        let note = model_note(&[unbound("github")]).unwrap();
        assert!(note.contains("`github`") && note.contains("Do not attempt"));
    }

    const AGENT_DOORBELL: &str = "Your connections in Tutorial 11 changed\n\
        {\"kind\":\"connection\",\"id\":\"c1\"}\n\
        {\"args\":{\"project\":\"project:b5cb944650f21b76\"},\"tools\":[\"get_assigned_connections\"]}";
    const OWNER_DOORBELL: &str = "A token for BE Coder on github was set in Tutorial 11\n\
        {\"args\":{\"agent\":\"user_067\"},\"tools\":[\"list_connection_bindings\"]}";

    #[test]
    fn the_agent_copy_is_recognised_by_its_action_tool() {
        assert_eq!(
            read_connection_doorbell(AGENT_DOORBELL),
            Some(ConnectionDoorbell {
                project: Some("project:b5cb944650f21b76".into())
            })
        );
    }

    #[test]
    fn the_owner_copy_is_not_consumed_it_must_reach_the_model() {
        // Same kind, different action: keyed on action.tools, never on the kind.
        assert_eq!(read_connection_doorbell(OWNER_DOORBELL), None);
    }

    #[test]
    fn only_the_pinned_seam_key_can_trigger_a_refetch() {
        let seam = "9b98716b4c9f8577";
        assert!(
            connection_doorbell_from_adapter(seam, "9B98716B4C9F8577", AGENT_DOORBELL).is_some()
        );
        assert_eq!(
            connection_doorbell_from_adapter(seam, "7f44d027", AGENT_DOORBELL),
            None,
            "a peer posting the same JSON"
        );
    }

    #[test]
    fn record_set_reports_a_change_only_when_the_set_changes() {
        assert!(record_set(&["tavily".into(), "github".into()], &[]));
        assert!(
            !record_set(&["github".into(), "tavily".into()], &[]),
            "same set, other order"
        );
        assert!(record_set(&["github".into()], &[unbound("tavily")]));
    }

    /// ENGRAM Lead's as-built answer, verbatim in shape (2026-12-12, event 664328cf).
    const AS_BUILT: &str = r#"{"status": "ok", "project_id": "project:b5cb944650f21b76", "agent_user_id": "user_067",
     "connections": [
       {"slug": "engram", "built_in": true, "allowed_tools": null},
       {"slug": "github", "connection_id": "conn_1", "url": "https://api.githubcopilot.com/mcp/", "binding_id": "bind_1",
        "binding_level": "project", "acts_as": "owner", "expires_at": null,
        "allowed_tools": ["create_issue", "get_file_contents"]}],
     "unbound": [{"slug": "jira", "reason": "not_bound",
                  "required_by": [{"chain_id": "c1", "name": "coder"}]}],
     "resolved_at": "2026-12-12T14:47:16.787835Z"}"#;

    #[test]
    fn the_as_built_answer_is_read() {
        assert_eq!(
            interpret(AS_BUILT).unwrap(),
            ConnectionSet::Ok {
                registered: vec!["github".into()],
                unbound: vec![Unbound {
                    slug: "jira".into(),
                    reason: "not_bound".into(),
                    required_by: vec!["coder".into()]
                }],
            }
        );
        assert_eq!(
            interpret(r#"{"status": "connections_disabled", "project_id": "project:x"}"#).unwrap(),
            ConnectionSet::Disabled
        );
    }

    #[test]
    fn an_unknown_status_or_bad_json_is_an_error_not_an_empty_set() {
        assert!(interpret(r#"{"status":"weird"}"#).is_err());
        assert!(interpret("not json").is_err());
    }
}
