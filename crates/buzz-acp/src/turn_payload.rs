//! Build ENGRAM's turn record (`POST /api/agent-turns`) from one turn.
//!
//! Buzz v1.4.0 Track D1b. Input: what [`crate::turn_record`] captured, the
//! turn's [`TurnUsage`], and the context only the caller knows. Output: the
//! JSON body, **serialised once** into [`TurnRecordBytes`].
//!
//! ⚠️ **Serialise once, then never rebuild.** ENGRAM keys a turn on
//! `(principal, harness, session_id, turn_seq, trigger_event_id)` and stores a
//! digest of the first body. A retry with the same key and different bytes is
//! `409 [turn_key_conflict]`, terminal. So the sender (D1d) retries the bytes
//! made here, and nothing downstream may re-run [`build_record`] for a turn
//! (API note `03f40ec8`, "Idempotency").
//!
//! Contract: API note KB `03f40ec8`; design *Agent Skills Phase 1 —
//! Observation* KB `195da706` §3.

use crate::turn_record::TurnObservation;
use crate::usage::TurnUsage;

/// The harness name ENGRAM keys on. Part of the idempotency key, so it is a
/// constant, never configuration.
pub(crate) const HARNESS: &str = "buzz-acp";

/// ENGRAM's limit on `harness_version`.
const HARNESS_VERSION_MAX: usize = 64;

/// The harness's own turn status, **not task success** (design §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnOutcome {
    Answered,
    Refused,
    Degraded,
    Error,
    /// Seam v1.22 §3 [v3]: a control signal (a rejected steer, an interrupt)
    /// cancelled the turn and its events were requeued into a retry, so the
    /// work goes on in the next turn. Sent only while ENGRAM's `seam_accepts`
    /// lists `turn_outcome_superseded`: an older ENGRAM refuses the value with
    /// a 422, and a 422 is not retried, so the whole record would be lost.
    Superseded,
}

/// Why a turn ended in a cancel, as only the pool knows it (seam v1.22 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CancelCause {
    /// Not cancelled, or cancelled in a way that keeps today's mapping
    /// (an explicit stop that discards the batch).
    None,
    /// A control signal cancelled it and the batch was requeued.
    Superseded,
    /// An idle timeout or the turn cap cancelled it.
    Timeout,
}

impl TurnOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Answered => "answered",
            Self::Refused => "refused",
            Self::Degraded => "degraded",
            Self::Error => "error",
            Self::Superseded => "superseded",
        }
    }
}

/// ENGRAM's mapping (API note `03f40ec8`), in precedence order:
///
/// 1. `failed` (the turn ended in a protocol or process failure) → `error`;
/// 2. ACP `refusal` → `refused`;
/// 3. the skill is degraded (`unreadable_parts`, or no skill), or the stop is
///    `max_tokens` / `max_turn_requests` → `degraded`;
/// 4. anything else, `end_turn`, `cancelled` and unknown values included →
///    `answered`.
///
/// Our own `require_assigned_skill` refusal makes NO record: it drops the
/// event before a turn exists (`lib.rs`, item 5). Agreed with ENGRAM as
/// option (a), and written into API note `03f40ec8`.
pub(crate) fn turn_outcome(
    stop_raw: Option<&str>,
    failed: bool,
    skill_degraded: bool,
) -> TurnOutcome {
    if failed {
        return TurnOutcome::Error;
    }
    match stop_raw {
        Some("refusal") => TurnOutcome::Refused,
        Some("max_tokens" | "max_turn_requests") => TurnOutcome::Degraded,
        _ if skill_degraded => TurnOutcome::Degraded,
        _ => TurnOutcome::Answered,
    }
}

/// What only the caller knows about a turn.
#[derive(Debug, Clone)]
pub(crate) struct TurnContext {
    /// From [`harness_version`]; never a literal.
    pub harness_version: String,
    pub acp_protocol_version: Option<u64>,
    pub session_id: String,
    /// The harness's own per-session counter: exists even when usage is null.
    pub turn_seq: u64,
    pub project_id: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub ended_at: chrono::DateTime<chrono::Utc>,
    pub episode_ref: Option<String>,
    pub trigger_event_id: Option<String>,
    pub channel_id: Option<String>,
    pub outcome: TurnOutcome,
    /// `raw.trigger_text`: the trigger message's text as received, present
    /// only when the agent's switch is on and the turn had a trigger.
    pub trigger_text: Option<String>,
    /// Seam v1.22 §3: from the batch (a requeued retry's new arrivals).
    pub merged_event_ids: Vec<String>,
}

/// A turn record serialised once. The sender holds these bytes until
/// acknowledged and never rebuilds them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TurnRecordBytes(Vec<u8>);

impl TurnRecordBytes {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

/// `<goose version>+buzz.<build>`, at most 64 characters (API note,
/// `harness_version`). An unknown half is written `unknown` rather than
/// omitted, so the string still says which half is missing. A leading `v`
/// before a digit is dropped from either half: CI's `BUZZ_BUILD` is the git
/// tag (`v1.4.0`), and the note's form is `1.57.0+buzz.1.3.1`.
pub(crate) fn harness_version(goose: Option<&str>, build: Option<&str>) -> String {
    let clean = |v: Option<&str>| {
        v.map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| match v.strip_prefix('v') {
                Some(rest) if rest.starts_with(|c: char| c.is_ascii_digit()) => rest,
                _ => v,
            })
            .unwrap_or("unknown")
            .to_string()
    };
    let mut s = format!("{}+buzz.{}", clean(goose), clean(build));
    if s.len() > HARNESS_VERSION_MAX {
        let mut cut = HARNESS_VERSION_MAX;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
    }
    s
}

fn rfc3339(t: chrono::DateTime<chrono::Utc>) -> String {
    t.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
}

/// Build the record body. Pure: the same inputs give the same value.
///
/// - **Tokens** come from `usage` only when `delta_reliable`, and only when it
///   is the same session's; otherwise null (API note, `usage`). Never the
///   `session/prompt` response's `usage`, which is the last model call.
/// - **Cost** is the tracker's per-turn delta as is. It is null on a
///   session's first turn because Goose's first `usage_update` has no cost.
/// - **`stop_reason`** is the raw value from the recorder, verbatim.
/// - **`delivered`** from the accepted sends, see [`delivered`].
/// - **`skill`** (D2) is the installed skill as the turn began, present only
///   when one was installed with its ids; absent otherwise, never null.
/// - **`self_assessment`** (D3) only on a turn that delivered, and only when
///   the final message ends with a block in exactly the agreed shape; absent
///   otherwise, never null and never guessed. See [`self_assessment`].
/// - **`raw.channel_text`** has every assessment block stripped, so the blob
///   does not hold the model's account a second time.
pub(crate) fn build_record(
    ctx: &TurnContext,
    obs: &TurnObservation,
    usage: Option<&TurnUsage>,
) -> serde_json::Value {
    use serde_json::{json, Value};

    // The usage tracker knows the AGENT's session id (Goose's); since seam
    // v1.22 §1 `ctx.session_id` is buzz-acp's own UUIDv7, so match on the
    // agent id when there is one, or every record would lose its tokens.
    let usage = usage.filter(|u| match obs.agent_session_id.as_deref() {
        Some(agent_sid) => u.session_id == agent_sid,
        None => u.session_id == ctx.session_id,
    });
    let reliable = usage.filter(|u| u.delta_reliable);
    let usage_obj = json!({
        "input_tokens": reliable.and_then(|u| u.turn_input_tokens),
        "output_tokens": reliable.and_then(|u| u.turn_output_tokens),
        "cost_usd": usage.and_then(|u| u.turn_cost_usd),
    });

    let tools: Vec<Value> = obs
        .tools()
        .into_iter()
        .map(|t| json!({"extension": t.extension, "name": t.name, "calls": t.calls, "errors": t.errors}))
        .collect();
    let tool_calls: Vec<Value> = obs
        .tool_calls
        .iter()
        .map(|c| {
            let mut entry = json!({"extension": c.extension, "name": c.name, "status": c.status});
            // Seam v1.22 erratum (`turn_tool_exit`): the developer shell only,
            // never another tool, and only while ENGRAM accepts the fields, so
            // a record for an older ENGRAM is byte-identical to before.
            if obs.send_tool_exit && is_developer_shell(c) {
                entry["exit_code"] = json!(c.exit_code);
                entry["stderr_bytes"] = json!(c.stderr_bytes);
            }
            entry
        })
        .collect();

    let model = obs
        .model
        .clone()
        .or_else(|| usage.and_then(|u| u.model.clone()));

    let mut record = json!({
        "harness": HARNESS,
        "harness_version": ctx.harness_version,
        "acp_protocol_version": ctx.acp_protocol_version,
        "session_id": ctx.session_id,
        "turn_seq": ctx.turn_seq,
        "project_id": ctx.project_id,
        "started_at": rfc3339(ctx.started_at),
        "ended_at": rfc3339(ctx.ended_at),
        "episode_ref": ctx.episode_ref,
        "trigger_event_id": ctx.trigger_event_id,
        "channel_id": ctx.channel_id,
        "model": model,
        "provider": obs.provider,
        "loaded": obs.loaded,
        "tools": tools,
        "tool_calls": tool_calls,
        "usage": usage_obj,
        "outcome": ctx.outcome.as_str(),
        "stop_reason": obs.stop_reason,
        "raw": {
            "channel_text": crate::self_assessment::strip(&obs.channel_text),
            "reasoning": obs.reasoning,
            "tool_results": obs.tool_results,
        },
    });
    if let Some(text) = &ctx.trigger_text {
        record["raw"]["trigger_text"] = serde_json::Value::String(text.clone());
    }
    // Seam v1.21 §1: present (possibly `[]`) on every record from this
    // sender, absent only when the fetch never ran.
    if let Some(posted) = &obs.posted {
        record["raw"]["posted"] = Value::Array(posted.iter().map(|p| p.to_json()).collect());
    }
    if let Some(skill) = &obs.skill {
        record["skill"] = skill.to_json();
    }
    // Seam v1.22 §1: `session_id` above is buzz-acp's own UUIDv7; the agent's
    // id for the same session rides beside it, never as a key.
    if let Some(agent_sid) = &obs.agent_session_id {
        record["agent_session_id"] = Value::String(agent_sid.clone());
    }
    // §2: everything this session has loaded so far, absent from an older
    // sender, `[]` when nothing yet.
    if let Some(loaded) = &obs.session_loaded {
        record["session_loaded"] = Value::Array(loaded.iter().map(|l| l.to_json()).collect());
    }
    // §3: a requeued batch's new arrivals, then events an accepted steer took
    // into this turn; absent when there are none.
    let merged: Vec<Value> = ctx
        .merged_event_ids
        .iter()
        .chain(obs.steered_event_ids.iter())
        .map(|id| Value::String(id.clone()))
        .collect();
    if !merged.is_empty() {
        record["merged_event_ids"] = Value::Array(merged);
    }
    if let Some(delivered) = delivered(ctx, obs) {
        record["delivered"] = delivered;
        if let Some(assessment) = self_assessment(obs) {
            record["self_assessment"] = assessment.to_json();
        }
    }
    record
}

/// The model's own account (D3), read from the END of the turn's final
/// message. `None` on a turn that did not deliver, whatever the text says:
/// the API note sends it only on a delivering turn.
pub(crate) fn self_assessment(
    obs: &TurnObservation,
) -> Option<crate::self_assessment::SelfAssessment> {
    if obs.sends.is_empty() {
        return None;
    }
    crate::self_assessment::extract(&obs.final_text)
}

/// `delivered` (API note `03f40ec8`): present when at least one send was
/// accepted, anywhere. `event_id` is the LAST accepted send in the turn's own
/// channel, null if none went there. A send elsewhere is a hand-off, not the
/// reply. `delivered.sends` is planned and NOT accepted yet, so it is not
/// sent; `artifact_ids` is not sent either, since the harness cannot see
/// which artifacts a turn produced.
fn delivered(ctx: &TurnContext, obs: &TurnObservation) -> Option<serde_json::Value> {
    if obs.sends.is_empty() {
        return None;
    }
    let own = ctx.channel_id.as_deref().map(str::to_ascii_lowercase);
    let event_id = obs
        .sends
        .iter()
        .rev()
        .find(|s| own.is_some() && s.channel_id == own)
        .map(|s| s.event_id.clone());
    Some(serde_json::json!({ "event_id": event_id }))
}

/// Serialise a record once. This is the only constructor of
/// [`TurnRecordBytes`], so held bytes always came from one build.
pub(crate) fn serialize_record(record: &serde_json::Value) -> TurnRecordBytes {
    // A `Value` always serialises; the expect documents that, not a risk.
    TurnRecordBytes(serde_json::to_vec(record).expect("a serde_json::Value always serialises"))
}

/// What the record needs from the batch, read before the batch is consumed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TurnFacts {
    pub trigger_event_id: Option<String>,
    pub episode_ref: Option<String>,
    pub channel_id: Option<String>,
    /// The `content` of the event `trigger_event_id` names, verbatim. Always
    /// captured; whether it is SENT is the agent's switch.
    pub trigger_text: Option<String>,
    /// Seam v1.22 §3: the new arrivals of a batch that carries a cancelled
    /// turn's events, in arrival order. Empty on every other batch.
    pub merged_event_ids: Vec<String>,
}

/// What the harness knows about itself for this record.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HarnessFacts<'a> {
    pub project: &'a str,
    pub build: Option<&'a str>,
    pub acp_protocol_version: Option<u64>,
    /// Goose's `agentInfo.version` from `initialize`.
    pub agent_version: Option<&'a str>,
    /// Whether `raw.trigger_text` may be sent (ENGRAM v1.22.1 or later).
    pub send_trigger_text: bool,
}

/// One turn's record, serialised once. The single call site is the pool's
/// end-of-turn helper; the bytes go straight to the sender.
pub(crate) fn record_for_turn(
    harness: &HarnessFacts<'_>,
    facts: &TurnFacts,
    obs: &TurnObservation,
    usage: Option<&TurnUsage>,
    outcome: TurnOutcome,
    ended_at: chrono::DateTime<chrono::Utc>,
) -> TurnRecordBytes {
    let ctx = TurnContext {
        harness_version: harness_version(harness.agent_version, harness.build),
        acp_protocol_version: harness.acp_protocol_version,
        session_id: obs.session_id.clone(),
        turn_seq: obs.turn_seq,
        project_id: harness.project.to_string(),
        started_at: obs.started_at.unwrap_or(ended_at),
        ended_at,
        episode_ref: facts.episode_ref.clone(),
        trigger_event_id: facts.trigger_event_id.clone(),
        channel_id: facts.channel_id.clone(),
        outcome,
        trigger_text: harness
            .send_trigger_text
            .then(|| facts.trigger_text.clone())
            .flatten(),
        merged_event_ids: facts.merged_event_ids.clone(),
    };
    serialize_record(&build_record(&ctx, obs, usage))
}

/// The developer extension's `shell` tool, as Goose names it over ACP.
fn is_developer_shell(c: &crate::turn_record::ToolCall) -> bool {
    c.extension.as_deref() == Some("developer") && c.name.as_deref() == Some("shell")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::turn_record::TurnRecorder;
    use serde_json::json;

    #[test]
    fn record_for_turn_takes_session_seq_and_start_from_the_observation() {
        let mut r = TurnRecorder::default();
        r.begin_turn("20261117_1");
        r.begin_turn("20261117_1");
        r.record_stop_reason("end_turn");
        let obs = r.take().unwrap();
        let ended = chrono::Utc::now();
        let facts = TurnFacts {
            trigger_event_id: Some("cd".repeat(32)),
            episode_ref: Some("ef".repeat(32)),
            channel_id: Some("7dfc1946-10d3-4497-8080-94db7575fc70".into()),
            trigger_text: Some("@BE Coder please fix the date".into()),
            merged_event_ids: Vec::new(),
        };
        let harness = HarnessFacts {
            project: "project:b5cb944650f21b76",
            build: Some("1.4.0"),
            acp_protocol_version: Some(1),
            agent_version: Some("1.57.0"),
            send_trigger_text: false,
        };
        let bytes = record_for_turn(&harness, &facts, &obs, None, TurnOutcome::Answered, ended);
        let v: serde_json::Value = serde_json::from_slice(bytes.as_bytes()).unwrap();
        assert_eq!(v["agent_session_id"], "20261117_1");
        let sid = uuid::Uuid::parse_str(v["session_id"].as_str().unwrap()).unwrap();
        assert_eq!(sid.get_version_num(), 7);
        assert_eq!(v["turn_seq"], 2);
        assert_eq!(v["harness_version"], "1.57.0+buzz.1.4.0");
        assert_eq!(v["project_id"], "project:b5cb944650f21b76");
        assert_eq!(v["trigger_event_id"], "cd".repeat(32));
        assert_eq!(v["episode_ref"], "ef".repeat(32));
        assert_eq!(v["outcome"], "answered");
        assert_eq!(v["stop_reason"], "end_turn");
        let started =
            chrono::DateTime::parse_from_rfc3339(v["started_at"].as_str().unwrap()).unwrap();
        let ended_s =
            chrono::DateTime::parse_from_rfc3339(v["ended_at"].as_str().unwrap()).unwrap();
        assert!(started <= ended_s);
        // Null tokens, not zero, with no usage at all.
        assert!(v["usage"]["input_tokens"].is_null());
    }

    #[test]
    fn outcome_follows_engrams_mapping_in_precedence_order() {
        use TurnOutcome::*;
        let cases: &[(Option<&str>, bool, bool, TurnOutcome)] = &[
            (Some("end_turn"), false, false, Answered),
            (Some("cancelled"), false, false, Answered),
            (Some("something_new"), false, false, Answered),
            (None, false, false, Answered),
            (Some("refusal"), false, false, Refused),
            (Some("refusal"), false, true, Refused),
            (Some("max_tokens"), false, false, Degraded),
            (Some("max_turn_requests"), false, false, Degraded),
            (Some("end_turn"), false, true, Degraded),
            (Some("end_turn"), true, false, Error),
            (Some("refusal"), true, true, Error),
            (None, true, false, Error),
        ];
        for (stop, failed, degraded, want) in cases {
            assert_eq!(
                turn_outcome(*stop, *failed, *degraded),
                *want,
                "{stop:?} {failed} {degraded}"
            );
        }
    }

    fn ctx() -> TurnContext {
        let t = |s: &str| {
            chrono::DateTime::parse_from_rfc3339(s)
                .unwrap()
                .with_timezone(&chrono::Utc)
        };
        TurnContext {
            harness_version: harness_version(Some("1.57.0"), Some("1.4.0")),
            acp_protocol_version: Some(1),
            session_id: "20261117_1".into(),
            turn_seq: 3,
            project_id: "project:b5cb944650f21b76".into(),
            started_at: t("2026-11-17T20:00:00Z"),
            ended_at: t("2026-11-17T20:00:41.250Z"),
            episode_ref: None,
            trigger_event_id: Some("ab".repeat(32)),
            channel_id: Some("7dfc1946-10d3-4497-8080-94db7575fc70".into()),
            outcome: TurnOutcome::Answered,
            trigger_text: None,
            merged_event_ids: Vec::new(),
        }
    }

    fn usage(session: &str, reliable: bool) -> TurnUsage {
        TurnUsage {
            session_id: session.into(),
            turn_seq: 9,
            delta_reliable: reliable,
            turn_input_tokens: Some(464_872),
            turn_output_tokens: Some(1_528),
            turn_total_tokens: None,
            turn_cost_usd: Some(0.42),
            turn_cache_read_tokens: None,
            turn_cache_write_tokens: None,
            cumulative_input_tokens: None,
            cumulative_output_tokens: None,
            cumulative_total_tokens: None,
            cumulative_cost_usd: None,
            cumulative_cache_read_tokens: None,
            cumulative_cache_write_tokens: None,
            model: Some("from-usage".into()),
            pricing_identity: None,
        }
    }

    fn observed() -> TurnObservation {
        let mut r = TurnRecorder::default();
        r.begin_turn("20261117_1");
        let up = |u: serde_json::Value| json!({"method":"session/update","params":{"sessionId":"20261117_1","update":u}});
        r.observe(&up(
            json!({"sessionUpdate":"tool_call","toolCallId":"a","rawInput":{"name":"buzz-coder"},
            "_meta":{"goose":{"toolCall":{"toolName":"load_skill"}}}}),
        ));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"a","status":"completed"}),
        ));
        r.observe(&up(json!({"sessionUpdate":"tool_call","toolCallId":"b",
            "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"}}}})));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"b","status":"in_progress"}),
        ));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"b","status":"failed"}),
        ));
        r.observe(&up(json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"done"},
            "_meta":{"goose":{"inference":{"provider":"anthropic","requestedModel":"claude-sonnet-5"}}}})));
        r.record_stop_reason("end_turn");
        r.take().unwrap()
    }

    fn send(id: char, channel: Option<&str>) -> crate::turn_record::AcceptedSend {
        crate::turn_record::AcceptedSend {
            event_id: id.to_string().repeat(64),
            channel_id: channel.map(str::to_string),
        }
    }

    #[test]
    fn delivered_is_the_last_accepted_send_in_the_turns_own_channel() {
        let own = "7dfc1946-10d3-4497-8080-94db7575fc70";
        let other = "1d98c187-8686-4bd6-b88c-ffc4d410471e";
        let mut obs = observed();
        obs.sends = vec![
            send('1', Some(own)),
            send('2', Some(own)),
            send('3', Some(other)),
            send('4', None),
        ];
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(v["delivered"], json!({"event_id": "2".repeat(64)}));
        assert!(
            v["delivered"].get("sends").is_none(),
            "not accepted by ENGRAM yet"
        );
    }

    #[test]
    fn a_turn_that_only_handed_off_delivered_with_a_null_event_id() {
        let mut obs = observed();
        obs.sends = vec![send('3', Some("1d98c187-8686-4bd6-b88c-ffc4d410471e"))];
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(v["delivered"], json!({"event_id": null}));
    }

    #[test]
    fn an_installed_skill_is_sent_in_the_api_note_shape() {
        let mut obs = observed();
        obs.skill = Some(crate::engram_skill::SkillRef {
            chain_id: "1bdeab6e-2088-4e54-bced-b76b98fdb600".into(),
            version_id: "9ca46238-1750-4348-9226-0034fad966f2".into(),
            fetched_at: "2026-11-08T21:07:52.033087+00:00".into(),
            digest: format!("sha256:{}", "0".repeat(64)),
            parts: Vec::new(),
        });
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(
            v["skill"],
            json!({
                "chain_id": "1bdeab6e-2088-4e54-bced-b76b98fdb600",
                "version_id": "9ca46238-1750-4348-9226-0034fad966f2",
                "fetched_at": "2026-11-08T21:07:52.033087+00:00",
                "digest": format!("sha256:{}", "0".repeat(64)),
                "parts": [],
            })
        );
    }

    // ── seam v1.22 ──────────────────────────────────────────────────────

    #[test]
    fn v1_22_fields_are_sent_and_absent_when_empty() {
        let mut obs = observed();
        obs.agent_session_id = Some("20261204_1".into());
        obs.session_loaded = Some(vec![crate::turn_record::LoadedEntry {
            name: "buzz-coder".into(),
            turn_seq: 1,
            via: "load_skill",
        }]);
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(v["agent_session_id"], "20261204_1");
        assert_eq!(
            v["session_loaded"],
            json!([{"name": "buzz-coder", "turn_seq": 1, "via": "load_skill"}])
        );
        assert!(
            v.get("merged_event_ids").is_none(),
            "absent on a turn with nothing merged"
        );

        obs.session_loaded = Some(Vec::new());
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(v["session_loaded"], json!([]), "[] = nothing loaded yet");
    }

    #[test]
    fn merged_event_ids_list_requeued_arrivals_then_accepted_steers() {
        let mut obs = observed();
        obs.steered_event_ids = vec!["s".repeat(64)];
        let mut c = ctx();
        c.merged_event_ids = vec!["r".repeat(64)];
        let v = build_record(&c, &obs, None);
        assert_eq!(
            v["merged_event_ids"],
            json!(["r".repeat(64), "s".repeat(64)])
        );
    }

    #[test]
    fn usage_is_matched_on_the_agent_session_id() {
        let mut obs = observed();
        obs.session_id = "0193-uuid".into();
        obs.agent_session_id = Some("20261117_1".into());
        let mut c = ctx();
        c.session_id = "0193-uuid".into();
        let v = build_record(&c, &obs, Some(&usage("20261117_1", true)));
        assert!(
            !v["usage"]["input_tokens"].is_null(),
            "tokens survive the new session_id"
        );
    }

    #[test]
    fn superseded_is_a_new_outcome_value() {
        assert_eq!(TurnOutcome::Superseded.as_str(), "superseded");
    }

    // ── seam v1.21: raw.posted and skill.parts ─────────────────────────

    #[test]
    fn posted_is_absent_until_fetched_then_always_present() {
        let mut obs = observed();
        obs.posted = None;
        let v = build_record(&ctx(), &obs, None);
        assert!(
            v["raw"].get("posted").is_none(),
            "absent: the fetch never ran"
        );

        obs.posted = Some(Vec::new());
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(
            v["raw"]["posted"],
            json!([]),
            "a turn that sent nothing says so"
        );
    }

    #[test]
    fn posted_entries_are_sent_in_the_v1_21_shape() {
        let mut obs = observed();
        obs.posted = Some(vec![
            crate::turn_record::PostedMessage {
                event_id: "a".repeat(64),
                channel_id: Some(OWN.into()),
                created_at: Some(1796343402),
                content: Some("posted `text`".into()),
            },
            crate::turn_record::PostedMessage {
                event_id: "b".repeat(64),
                channel_id: None,
                created_at: None,
                content: None,
            },
        ]);
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(
            v["raw"]["posted"],
            json!([
                {"event_id": "a".repeat(64), "channel_id": OWN, "created_at": 1796343402, "content": "posted `text`"},
                {"event_id": "b".repeat(64), "channel_id": null, "created_at": null, "content": null},
            ])
        );
        assert!(
            v["raw"].get("channel_text").is_some(),
            "channel_text keeps its place"
        );
    }

    #[test]
    fn skill_parts_are_sent_in_composed_order() {
        let mut obs = observed();
        obs.skill = Some(crate::engram_skill::SkillRef {
            chain_id: "root-c".into(),
            version_id: "root-v".into(),
            fetched_at: "t".into(),
            digest: "sha256:x".into(),
            parts: vec![
                crate::engram_skill::PartRef {
                    skill_id: "s1".into(),
                    chain_id: "c1".into(),
                    version_id: "v1".into(),
                },
                crate::engram_skill::PartRef {
                    skill_id: "s2".into(),
                    chain_id: "c2".into(),
                    version_id: "v2".into(),
                },
            ],
        });
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(
            v["skill"]["parts"],
            json!([
                {"skill_id": "s1", "chain_id": "c1", "version_id": "v1"},
                {"skill_id": "s2", "chain_id": "c2", "version_id": "v2"},
            ])
        );
    }

    // ── D3: self_assessment ─────────────────────────────────────────────

    const OWN: &str = "7dfc1946-10d3-4497-8080-94db7575fc70";
    const BLOCK: &str = "<self_assessment>{\"quality\": 3, \"obstacles\": [\"no runner\"], \"suggestions\": []}</self_assessment>";

    fn with_final(text: &str, delivered: bool) -> TurnObservation {
        let mut obs = observed();
        obs.channel_text = format!("Sent it.\n\n{text}");
        obs.final_text = format!("Sent it.\n\n{text}");
        if delivered {
            obs.sends = vec![send('1', Some(OWN))];
        }
        obs
    }

    #[test]
    fn a_delivering_turn_carries_the_assessment_and_the_blob_does_not() {
        let v = build_record(&ctx(), &with_final(BLOCK, true), None);
        assert_eq!(
            v["self_assessment"],
            json!({"quality": 3, "obstacles": ["no runner"], "suggestions": []})
        );
        assert_eq!(
            v["raw"]["channel_text"], "Sent it.",
            "the block is stripped from the raw text, which keeps the rest"
        );
    }

    /// The API note sends it only on a delivering turn, so a block on a turn
    /// that sent nothing is dropped -- and still stripped from the blob.
    #[test]
    fn a_turn_that_delivered_nothing_has_no_assessment_whatever_its_text_says() {
        let v = build_record(&ctx(), &with_final(BLOCK, false), None);
        assert!(v.get("self_assessment").is_none());
        assert!(v.get("delivered").is_none());
        assert_eq!(v["raw"]["channel_text"], "Sent it.");
    }

    /// A hand-off is a delivery by the API note's rule (at least one accepted
    /// send, anywhere), so it carries the assessment too.
    #[test]
    fn a_hand_off_counts_as_delivering() {
        let mut obs = with_final(BLOCK, false);
        obs.sends = vec![send('9', Some("1d98c187-8686-4bd6-b88c-ffc4d410471e"))];
        let v = build_record(&ctx(), &obs, None);
        assert!(v["delivered"]["event_id"].is_null());
        assert_eq!(v["self_assessment"]["quality"], 3);
    }

    #[test]
    fn a_malformed_block_is_omitted_absent_not_null() {
        let bad = "<self_assessment>{\"quality\": 9, \"obstacles\": [], \"suggestions\": []}</self_assessment>";
        let v = build_record(&ctx(), &with_final(bad, true), None);
        assert!(
            v.get("self_assessment").is_none(),
            "out of range means omitted, never clamped and never null"
        );
        assert!(
            v.get("delivered").is_some(),
            "the turn itself is unaffected"
        );
    }

    /// Read from the FINAL message only: a block written before a later tool
    /// call was not the end of the turn.
    #[test]
    fn a_block_before_the_last_tool_call_does_not_count() {
        let mut obs = with_final(BLOCK, true);
        obs.final_text = "And then one more thing.".into();
        let v = build_record(&ctx(), &obs, None);
        assert!(v.get("self_assessment").is_none());
    }

    // ── raw.trigger_text ────────────────────────────────────────────────

    fn facts(text: Option<&str>) -> TurnFacts {
        TurnFacts {
            trigger_event_id: Some("cd".repeat(32)),
            episode_ref: None,
            channel_id: Some(OWN.into()),
            trigger_text: text.map(str::to_string),
            merged_event_ids: Vec::new(),
        }
    }

    fn harness(send: bool) -> HarnessFacts<'static> {
        HarnessFacts {
            project: "project:b5cb944650f21b76",
            build: Some("1.4.2"),
            acp_protocol_version: Some(1),
            agent_version: Some("1.57.0"),
            send_trigger_text: send,
        }
    }

    fn sent(h: &HarnessFacts<'_>, f: &TurnFacts) -> serde_json::Value {
        let bytes = record_for_turn(
            h,
            f,
            &observed(),
            None,
            TurnOutcome::Answered,
            chrono::Utc::now(),
        );
        serde_json::from_slice(bytes.as_bytes()).unwrap()
    }

    /// Sent verbatim, in `raw` (the blob) and nowhere else in the record.
    #[test]
    fn trigger_text_goes_to_raw_verbatim_when_the_switch_is_on() {
        let text = "@BE Coder no -- the date is 2026-11-19, not 11-18.\nPlease fix it.";
        let v = sent(&harness(true), &facts(Some(text)));
        assert_eq!(v["raw"]["trigger_text"], text);
        let top: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert!(!top.iter().any(|k| k.contains("trigger_text")), "{top:?}");
        assert_eq!(
            v["raw"]["channel_text"], "done",
            "the other raw fields are untouched"
        );
    }

    /// The negative control: OFF is the default and sends nothing, so an
    /// ENGRAM older than v1.22.1 never silently drops a field we think we sent.
    #[test]
    fn trigger_text_is_absent_when_the_switch_is_off() {
        let v = sent(&harness(false), &facts(Some("please fix it")));
        assert!(v["raw"].get("trigger_text").is_none());
    }

    /// No trigger (a heartbeat turn) means no field, never a guessed "".
    /// An empty message is a real message and is sent as received.
    #[test]
    fn no_trigger_means_no_field_and_an_empty_message_is_sent_as_received() {
        assert!(sent(&harness(true), &facts(None))["raw"]
            .get("trigger_text")
            .is_none());
        assert_eq!(
            sent(&harness(true), &facts(Some("")))["raw"]["trigger_text"],
            ""
        );
    }

    #[test]
    fn no_installed_skill_means_no_skill_field_not_null() {
        let v = build_record(&ctx(), &observed(), None);
        assert!(v.get("skill").is_none());
    }

    #[test]
    fn a_turn_with_no_accepted_send_has_no_delivered() {
        let v = build_record(&ctx(), &observed(), None);
        assert!(v.get("delivered").is_none());
    }

    #[test]
    fn the_record_matches_the_api_note_shape() {
        let v = build_record(&ctx(), &observed(), Some(&usage("20261117_1", true)));
        assert_eq!(v["harness"], "buzz-acp");
        assert_eq!(v["harness_version"], "1.57.0+buzz.1.4.0");
        assert_eq!(v["acp_protocol_version"], 1);
        assert_eq!(v["turn_seq"], 3, "the harness's own counter, not usage's");
        assert_eq!(v["started_at"], "2026-11-17T20:00:00.000Z");
        assert_eq!(v["ended_at"], "2026-11-17T20:00:41.250Z");
        assert_eq!(v["outcome"], "answered");
        assert_eq!(v["stop_reason"], "end_turn");
        assert_eq!(
            v["model"], "claude-sonnet-5",
            "the stream's model beats usage's"
        );
        assert_eq!(v["provider"], "anthropic");
        assert_eq!(v["loaded"], json!(["buzz-coder"]));
        assert_eq!(
            v["tool_calls"],
            json!([{"extension":null,"name":"load_skill","status":"completed"},
                   {"extension":"developer","name":"shell","status":"failed"}])
        );
        assert_eq!(
            v["tools"],
            json!([{"extension":null,"name":"load_skill","calls":1,"errors":0},
                   {"extension":"developer","name":"shell","calls":1,"errors":1}])
        );
        assert_eq!(
            v["usage"],
            json!({"input_tokens":464872,"output_tokens":1528,"cost_usd":0.42})
        );
        assert_eq!(v["raw"]["channel_text"], "done");
        for absent in ["skill", "self_assessment", "delivered", "user_id"] {
            assert!(
                v.get(absent).is_none(),
                "{absent} must be absent when not observed"
            );
        }
    }

    #[test]
    fn unreliable_usage_gives_null_tokens_never_a_guess() {
        let v = build_record(&ctx(), &observed(), Some(&usage("20261117_1", false)));
        assert_eq!(v["usage"]["input_tokens"], serde_json::Value::Null);
        assert_eq!(v["usage"]["output_tokens"], serde_json::Value::Null);
    }

    #[test]
    fn another_sessions_usage_is_not_attached() {
        let v = build_record(&ctx(), &observed(), Some(&usage("other-session", true)));
        assert_eq!(
            v["usage"],
            json!({"input_tokens":null,"output_tokens":null,"cost_usd":null})
        );
    }

    #[test]
    fn no_usage_still_makes_a_record() {
        let v = build_record(&ctx(), &observed(), None);
        assert_eq!(
            v["usage"],
            json!({"input_tokens":null,"output_tokens":null,"cost_usd":null})
        );
        assert_eq!(v["model"], "claude-sonnet-5");
    }

    #[test]
    fn harness_version_is_derived_and_bounded() {
        assert_eq!(
            harness_version(Some("1.57.0"), Some("1.4.0")),
            "1.57.0+buzz.1.4.0"
        );
        assert_eq!(harness_version(None, Some("1.4.0")), "unknown+buzz.1.4.0");
        assert_eq!(harness_version(Some(" "), None), "unknown+buzz.unknown");
        // D1f: CI's BUZZ_BUILD is the tag.
        assert_eq!(
            harness_version(Some("v1.57.0"), Some("v1.4.0")),
            "1.57.0+buzz.1.4.0"
        );
        assert_eq!(
            harness_version(Some("1.57.0"), Some("dev")),
            "1.57.0+buzz.dev"
        );
        assert_eq!(
            harness_version(Some("1.57.0"), Some("vnext")),
            "1.57.0+buzz.vnext"
        );
        let long = harness_version(Some(&"9".repeat(80)), Some("1.4.0"));
        assert_eq!(long.len(), 64);
    }

    #[test]
    fn serialising_once_is_stable_for_the_same_value() {
        let v = build_record(&ctx(), &observed(), None);
        assert_eq!(serialize_record(&v), serialize_record(&v));
        let parsed: serde_json::Value =
            serde_json::from_slice(serialize_record(&v).as_bytes()).unwrap();
        assert_eq!(parsed, v);
    }

    // ── Seam v1.22 erratum (2026-12-10): `turn_tool_exit` ───────────────

    /// One turn with three shell calls and one non-shell call, each ending
    /// the way Goose v1.61.1 ends it: `rawOutput` = its `ShellOutput`.
    fn shell_turn() -> TurnObservation {
        let mut r = TurnRecorder::default();
        r.begin_turn("20261210_1");
        let up = |u: serde_json::Value| json!({"method":"session/update","params":{"sessionId":"20261210_1","update":u}});
        let shell = |id: &str| {
            json!({"sessionUpdate":"tool_call","toolCallId":id,
            "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"}}}})
        };
        // s1: succeeded while complaining -- P#2's shape (a failed backtick
        // substitution in an unquoted heredoc; `cat` still exits 0).
        r.observe(&up(shell("s1")));
        r.observe(&up(json!({"sessionUpdate":"tool_call_update","toolCallId":"s1","status":"completed",
            "rawOutput":{"stdout":"","stderr":"sh: 1: foo: not found\n","exit_code":0,"timed_out":false}})));
        // s2: a non-zero exit, which Goose already reports as `failed`.
        r.observe(&up(shell("s2")));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"s2","status":"failed",
            "rawOutput":{"stdout":"","stderr":"","exit_code":2,"timed_out":false}}),
        ));
        // s3: timed out -- no exit code; and a result-less shell call cannot
        // be told apart from it by exit_code alone, so stderr_bytes says which.
        r.observe(&up(shell("s3")));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"s3","status":"failed",
            "rawOutput":{"stdout":"","stderr":"ü","exit_code":null,"timed_out":true}}),
        ));
        r.observe(&up(shell("s4")));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"s4","status":"failed"}),
        ));
        // n1: not the shell, even though its result object has an exit_code.
        r.observe(&up(json!({"sessionUpdate":"tool_call","toolCallId":"n1",
            "_meta":{"goose":{"toolCall":{"toolName":"recall","extensionName":"engram"}}}})));
        r.observe(&up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":"n1","status":"completed",
            "rawOutput":{"exit_code":0,"stderr":"x"}}),
        ));
        r.record_stop_reason("end_turn");
        r.take().unwrap()
    }

    #[test]
    fn tool_exit_fields_on_shell_entries_only_when_accepted() {
        let mut obs = shell_turn();
        obs.send_tool_exit = true;
        let v = build_record(&ctx(), &obs, None);
        assert_eq!(
            v["tool_calls"],
            json!([
                {"extension":"developer","name":"shell","status":"completed","exit_code":0,"stderr_bytes":22},
                {"extension":"developer","name":"shell","status":"failed","exit_code":2,"stderr_bytes":0},
                {"extension":"developer","name":"shell","status":"failed","exit_code":null,"stderr_bytes":2},
                {"extension":"developer","name":"shell","status":"failed","exit_code":null,"stderr_bytes":null},
                {"extension":"engram","name":"recall","status":"completed"}
            ]),
            "shell entries carry both fields (null when Goose reported none); stderr_bytes counts \
             UTF-8 bytes, not chars (ü is 2); any other tool carries neither"
        );
    }

    #[test]
    fn tool_exit_fields_absent_until_accepted_so_the_record_is_unchanged() {
        let obs = shell_turn();
        assert!(!obs.send_tool_exit, "default is off");
        let v = build_record(&ctx(), &obs, None);
        for e in v["tool_calls"].as_array().unwrap() {
            assert!(
                e.get("exit_code").is_none() && e.get("stderr_bytes").is_none(),
                "{e}"
            );
            assert_eq!(
                e.as_object().unwrap().len(),
                3,
                "exactly today's three keys: {e}"
            );
        }
        // and the existing golden shape is byte-for-byte what it was
        let v = build_record(&ctx(), &observed(), None);
        assert_eq!(
            v["tool_calls"],
            json!([{"extension":null,"name":"load_skill","status":"completed"},
                   {"extension":"developer","name":"shell","status":"failed"}])
        );
    }
}
