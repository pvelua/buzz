//! Per-turn capture for ENGRAM's turn record (`POST /api/agent-turns`).
//!
//! Buzz v1.4.0 Track D1a. This module only **records**: it watches the ACP
//! `session/update` stream for one turn and keeps what the record needs.
//! Building the JSON body and sending it are later tasks (D1b, D1d).
//!
//! The contract is ENGRAM's API note `POST /api/agent-turns` (KB `ac3acaef`,
//! version 3). Three of its rules come from our own DEV capture, and each is
//! a place where the obvious reader is wrong:
//!
//! - **A tool is the pair `(extension, name)`.** `name` is Goose's bare
//!   `_meta.goose.toolCall.toolName` (`shell`, never `developer__shell`), and
//!   `extension` is `extensionName`, which is **absent for a builtin** such as
//!   `load_skill`. ACP's own `name` field wins when an agent sends it. The
//!   display `title` is never a key.
//! - **A call's status is its LAST TERMINAL update.** The first
//!   `tool_call_update` is `in_progress`, so a reader that takes the first
//!   match records no errors at all — a silent zero-error rate.
//! - **`tool_calls` is in order of FIRST SIGHT of each `toolCallId`, whichever
//!   variant arrives first.** ACP v2 drops `tool_call` and makes
//!   `tool_call_update` an upsert, so either may be the first we see.

use std::collections::HashMap;

/// A status after which a tool call cannot change again.
fn is_terminal(status: &str) -> bool {
    matches!(status, "completed" | "failed")
}

/// Upper bound on each captured raw text field, in bytes. ENGRAM caps the
/// compressed blob at 2 MiB and marks a larger one truncated; this bound only
/// keeps a runaway turn from holding unbounded memory in the harness.
const RAW_FIELD_CAP: usize = 8 * 1024 * 1024;

/// One tool call, keyed by `toolCallId`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolCall {
    pub extension: Option<String>,
    /// `None` only if no update for this call ever named the tool.
    pub name: Option<String>,
    /// The last terminal status if one arrived, else the last status seen.
    pub status: Option<String>,
    terminal: bool,
    /// Seam v1.22 erratum (2026-12-10, `turn_tool_exit`): the command's exit
    /// status from Goose's `rawOutput.exit_code` (its `ShellOutput`). `None`
    /// when no result object arrived or it carried no code (a kill, a
    /// timeout, a call that failed before a process ran).
    pub exit_code: Option<i64>,
    /// UTF-8 byte length of `rawOutput.stderr` as Goose returned it (after its
    /// own truncation). A COUNT, never the text. `None` when no result object
    /// arrived. Only `> 0` vs `0` is meant to be read.
    pub stderr_bytes: Option<u64>,
}

/// One `(extension, name)` row of the record's `tools` aggregate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolAggregate {
    pub extension: Option<String>,
    pub name: Option<String>,
    pub calls: u64,
    pub errors: u64,
}

/// What one turn produced, drained by [`TurnRecorder::take`].
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct TurnObservation {
    pub session_id: String,
    /// The harness's own per-session counter, from 1. Exists even when Goose
    /// reports no usage, so it is not the usage tracker's `turn_seq`.
    pub turn_seq: u64,
    /// When `session/prompt` was about to be sent.
    pub started_at: Option<chrono::DateTime<chrono::Utc>>,
    /// In order of first sight of each `toolCallId`.
    pub tool_calls: Vec<ToolCall>,
    /// What `load_skill` was asked for, verbatim and de-duplicated, in order.
    pub loaded: Vec<String>,
    /// The raw ACP `stopReason`, verbatim. `None` if no response arrived.
    pub stop_reason: Option<String>,
    /// `_meta.goose.inference.requestedModel` from the last message chunk.
    pub model: Option<String>,
    /// `_meta.goose.inference.provider` from the last message chunk.
    pub provider: Option<String>,
    pub channel_text: String,
    pub reasoning: String,
    pub tool_results: Vec<String>,
    /// True if any raw field hit [`RAW_FIELD_CAP`] in the harness.
    pub raw_capped: bool,
    /// Every `buzz messages send` the relay accepted, in completion order
    /// (D1h). The record's `delivered` is derived from this.
    pub sends: Vec<AcceptedSend>,
    /// The installed skill as it stood when the turn BEGAN (D2). Snapshotted
    /// then, not at the end, so a refetch that lands while this turn runs in
    /// another channel is reported by the next turn rather than this one.
    pub skill: Option<crate::engram_skill::SkillRef>,
    /// The turn's FINAL message: the text since the last new tool call (D3).
    /// The self-assessment is asked for at its end, and this is where it is
    /// read from; `channel_text` holds the whole turn's text.
    pub final_text: String,
    /// An accepted send's command carried the self-assessment tag, so the
    /// assessment reached a channel (D3). The record is still built; the
    /// turn logs one WARN.
    pub assessment_leaked: bool,
    /// `raw.posted` (seam v1.21 §1): the messages this turn's accepted sends
    /// put on the relay, as FETCHED BACK from it. `None` until the end-of-turn
    /// fetch has run, and then always `Some` (`[]` for a turn that sent
    /// nothing), so a new sender is told from an old one by presence.
    pub posted: Option<Vec<PostedMessage>>,
    /// Seam v1.22 §1: the agent's own id for this session (Goose's
    /// `YYYYMMDD_N`). `session_id` above is buzz-acp's UUIDv7 for it.
    pub agent_session_id: Option<String>,
    /// Seam v1.22 §2: what this session has loaded up to and including this
    /// turn. `None` until the turn is taken.
    pub session_loaded: Option<Vec<LoadedEntry>>,
    /// Seam v1.22 §3 [v3]: events an accepted steer took into this turn, in
    /// arrival order.
    pub steered_event_ids: Vec<String>,
    /// Seam v1.22 erratum (2026-12-10): emit `exit_code` / `stderr_bytes` on
    /// shell `tool_calls` entries. Set by the pool from ENGRAM's
    /// `seam_accepts` (`turn_tool_exit`); false means today's record exactly.
    pub send_tool_exit: bool,
}

/// One `session_loaded` entry (seam v1.22 §2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoadedEntry {
    pub name: String,
    pub turn_seq: u64,
    /// `load_skill`, or `get_assigned_skill` (whose result is the whole
    /// composed skill, so it counts as loading every part; Igor 2026-12-04).
    pub via: &'static str,
}

impl LoadedEntry {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"name": self.name, "turn_seq": self.turn_seq, "via": self.via})
    }
}

/// A fresh, time-ordered session id (seam v1.22 §1: unique across agents,
/// hosts, deploys and customers; ENGRAM never parses it).
pub(crate) fn mint_session_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

/// One `raw.posted` entry (seam v1.21 §1). Everything but `event_id` comes
/// from the STORED event, never from the command that sent it: a shell can
/// change the text on the way (it ate an orchestrator's backticks during the
/// Fernhill calibration). All three are `None` when the fetch failed; the
/// entry is still sent, so a missing text is visible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PostedMessage {
    pub event_id: String,
    /// The stored event's `h` tag.
    pub channel_id: Option<String>,
    /// The stored event's `created_at`, integer seconds.
    pub created_at: Option<u64>,
    pub content: Option<String>,
}

impl PostedMessage {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "event_id": self.event_id,
            "channel_id": self.channel_id,
            "created_at": self.created_at,
            "content": self.content,
        })
    }
}

/// The message kind `raw.posted` lists. A reaction or any other event the
/// CLI published in the same shell call prints the same `accepted` line, so
/// the kind of the fetched event is what decides (seam v1.21 §1).
const MESSAGE_KIND: u64 = 9;

/// Build `raw.posted` from the turn's accepted sends, in send order, and the
/// events the relay returned for them (`None`: the fetch failed as a whole).
/// A fetched event that is not a message is dropped; a send with no fetched
/// event is listed with nulls; a send listed twice is listed once.
pub(crate) fn posted_from(
    sends: &[AcceptedSend],
    fetched: Option<&[serde_json::Value]>,
) -> Vec<PostedMessage> {
    let by_id: HashMap<&str, &serde_json::Value> = fetched
        .unwrap_or_default()
        .iter()
        .filter_map(|e| e.get("id").and_then(|i| i.as_str()).map(|i| (i, e)))
        .collect();
    let mut seen = std::collections::HashSet::new();
    sends
        .iter()
        .filter(|s| seen.insert(s.event_id.as_str()))
        .filter_map(|s| match by_id.get(s.event_id.as_str()) {
            None => Some(PostedMessage {
                event_id: s.event_id.clone(),
                channel_id: None,
                created_at: None,
                content: None,
            }),
            Some(e) if e.get("kind").and_then(|k| k.as_u64()) != Some(MESSAGE_KIND) => None,
            Some(e) => Some(PostedMessage {
                event_id: s.event_id.clone(),
                channel_id: e.get("tags").and_then(|t| t.as_array()).and_then(|tags| {
                    tags.iter().find_map(|t| {
                        let t = t.as_array()?;
                        (t.first()?.as_str()? == "h")
                            .then(|| t.get(1)?.as_str().map(str::to_string))
                            .flatten()
                    })
                }),
                created_at: e.get("created_at").and_then(|c| c.as_u64()),
                content: e
                    .get("content")
                    .and_then(|c| c.as_str())
                    .map(str::to_string),
            }),
        })
        .collect()
}

/// How long the end-of-turn fetch may take in all. Past it, every entry is
/// listed with nulls: a slow relay delays the record, never the turn, and
/// never drops it (seam v1.21 §1, "the fetch is bounded").
pub(crate) const POSTED_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Fetch the turn's accepted sends back from the relay, one query for all of
/// them, and build `raw.posted`. Never fails: an error is logged and listed.
pub(crate) async fn fetch_posted(
    rest: &crate::relay::RestClient,
    sends: &[AcceptedSend],
) -> Vec<PostedMessage> {
    if sends.is_empty() {
        return Vec::new();
    }
    let ids: Vec<nostr::EventId> = sends
        .iter()
        .filter_map(|s| nostr::EventId::from_hex(&s.event_id).ok())
        .collect();
    let filter = nostr::Filter::new().ids(ids.clone()).limit(ids.len());
    let fetched = match tokio::time::timeout(POSTED_FETCH_TIMEOUT, rest.query(&[filter])).await {
        Ok(Ok(serde_json::Value::Array(events))) => Some(events),
        Ok(Ok(other)) => {
            tracing::warn!(response = %other, "raw.posted: the relay's answer was not a list; entries sent with nulls");
            None
        }
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "raw.posted: fetch failed; entries sent with nulls");
            None
        }
        Err(_) => {
            tracing::warn!(
                timeout_s = POSTED_FETCH_TIMEOUT.as_secs(),
                "raw.posted: fetch timed out; entries sent with nulls"
            );
            None
        }
    };
    posted_from(sends, fetched.as_deref())
}

/// One accepted `buzz messages send`, read from the shell call's own command
/// and output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AcceptedSend {
    pub event_id: String,
    /// The `--channel` the command named, lowercased. `None` when it cannot be
    /// attributed (no `--channel`, or several sends in one call that do not
    /// pair up): such a send still counts as delivered, never as the reply.
    pub channel_id: Option<String>,
}

impl TurnObservation {
    /// The `tools` aggregate: one row per `(extension, name)`, in order of
    /// first sight. A call counts as an error when its status is `failed`.
    pub fn tools(&self) -> Vec<ToolAggregate> {
        let mut rows: Vec<ToolAggregate> = Vec::new();
        for call in &self.tool_calls {
            let errored = call.status.as_deref() == Some("failed");
            match rows
                .iter_mut()
                .find(|r| r.extension == call.extension && r.name == call.name)
            {
                Some(row) => {
                    row.calls += 1;
                    row.errors += u64::from(errored);
                }
                None => rows.push(ToolAggregate {
                    extension: call.extension.clone(),
                    name: call.name.clone(),
                    calls: 1,
                    errors: u64::from(errored),
                }),
            }
        }
        rows
    }
}

/// Accumulates one turn at a time. Same lifecycle as the usage trackers:
/// `begin_turn` before `session/prompt` is sent, `observe` for each update,
/// `take` when the turn ends.
#[derive(Debug, Default)]
pub(crate) struct TurnRecorder {
    current: Option<InFlight>,
    /// Last `turn_seq` handed out, per session id. A process restart starts
    /// again at 1; ENGRAM's key carries `trigger_event_id` for that reason.
    seqs: HashMap<String, u64>,
    /// Seam v1.22 §1: agent session id -> buzz-acp's UUIDv7 for it, minted
    /// the first time the session takes a turn.
    harness_ids: HashMap<String, String>,
    /// Seam v1.22 §2: agent session id -> what that session has loaded.
    session_loaded: HashMap<String, Vec<LoadedEntry>>,
    /// The installed skill's name, for a `get_assigned_skill` entry. A hook
    /// so tests need not touch the process-wide installed-skill slot.
    root_skill_name: Option<fn() -> Option<String>>,
}

#[derive(Debug, Default)]
struct InFlight {
    obs: TurnObservation,
    index: HashMap<String, usize>,
    /// A shell call's `rawInput.command`, when it contains a send.
    send_commands: HashMap<usize, String>,
}

fn str_at<'a>(v: &'a serde_json::Value, pointer: &str) -> Option<&'a str> {
    v.pointer(pointer).and_then(serde_json::Value::as_str)
}

fn push_capped(buf: &mut String, text: &str, capped: &mut bool) {
    let room = RAW_FIELD_CAP.saturating_sub(buf.len());
    if text.len() <= room {
        buf.push_str(text);
    } else {
        // Cut on a char boundary at or below `room`.
        let mut cut = room;
        while cut > 0 && !text.is_char_boundary(cut) {
            cut -= 1;
        }
        buf.push_str(&text[..cut]);
        *capped = true;
    }
}

/// The final message is read only for its end, so keep the LAST
/// [`FINAL_TEXT_CAP`] bytes: a long message loses its start, never the
/// assessment that closes it.
const FINAL_TEXT_CAP: usize = 64 * 1024;

fn push_tail(buf: &mut String, text: &str) {
    buf.push_str(text);
    if buf.len() > FINAL_TEXT_CAP {
        let mut cut = buf.len() - FINAL_TEXT_CAP;
        while !buf.is_char_boundary(cut) {
            cut += 1;
        }
        buf.drain(..cut);
    }
}

impl TurnRecorder {
    /// Start a turn. Discards anything left from a turn never taken.
    pub fn begin_turn(&mut self, session_id: &str) {
        let seq = self.seqs.entry(session_id.to_string()).or_insert(0);
        *seq += 1;
        let turn_seq = *seq;
        let harness_id = self
            .harness_ids
            .entry(session_id.to_string())
            .or_insert_with(mint_session_id)
            .clone();
        self.current = Some(InFlight {
            obs: TurnObservation {
                session_id: harness_id,
                agent_session_id: Some(session_id.to_string()),
                turn_seq,
                started_at: Some(chrono::Utc::now()),
                ..TurnObservation::default()
            },
            index: HashMap::new(),
            send_commands: HashMap::new(),
        });
    }

    /// Attach the skill in effect at the start of the current turn (D2). A
    /// no-op outside a turn.
    pub fn set_skill(&mut self, skill: Option<crate::engram_skill::SkillRef>) {
        if let Some(cur) = self.current.as_mut() {
            cur.obs.skill = skill;
        }
    }

    /// Record the raw `stopReason` of the turn's `session/prompt` response.
    pub fn record_stop_reason(&mut self, raw: &str) {
        if let Some(cur) = self.current.as_mut() {
            cur.obs.stop_reason = Some(raw.to_string());
        }
    }

    /// Observe one `session/update` notification (the whole message). Updates
    /// for another session, or outside a turn, are ignored.
    pub fn observe(&mut self, msg: &serde_json::Value) {
        let Some(cur) = self.current.as_mut() else {
            return;
        };
        if let Some(sid) = str_at(msg, "/params/sessionId") {
            if Some(sid) != cur.obs.agent_session_id.as_deref() {
                return;
            }
        }
        let update = &msg["params"]["update"];
        // The model is on message chunks AND on tool calls (design §3,
        // `usage` row), so a turn that only called tools still names it.
        let inference = update
            .pointer("/_meta/goose/inference")
            .or_else(|| update.pointer("/content/_meta/goose/inference"));
        if let Some(inference) = inference {
            if let Some(m) = str_at(inference, "/requestedModel") {
                cur.obs.model = Some(m.to_string());
            }
            if let Some(p) = str_at(inference, "/provider") {
                cur.obs.provider = Some(p.to_string());
            }
        }
        match str_at(update, "/sessionUpdate").unwrap_or("") {
            "agent_message_chunk" => {
                if let Some(text) = str_at(update, "/content/text") {
                    push_capped(&mut cur.obs.channel_text, text, &mut cur.obs.raw_capped);
                    push_tail(&mut cur.obs.final_text, text);
                }
            }
            "agent_thought_chunk" => {
                if let Some(text) = str_at(update, "/content/text") {
                    push_capped(&mut cur.obs.reasoning, text, &mut cur.obs.raw_capped);
                }
            }
            "tool_call" | "tool_call_update" => {
                let Some(id) = str_at(update, "/toolCallId") else {
                    return;
                };
                let idx = match cur.index.get(id) {
                    Some(&i) => i,
                    None => {
                        // A new tool call: the text before it was not the
                        // final message.
                        cur.obs.final_text.clear();
                        cur.obs.tool_calls.push(ToolCall {
                            extension: None,
                            name: None,
                            status: None,
                            terminal: false,
                            exit_code: None,
                            stderr_bytes: None,
                        });
                        let i = cur.obs.tool_calls.len() - 1;
                        cur.index.insert(id.to_string(), i);
                        i
                    }
                };
                let call = &mut cur.obs.tool_calls[idx];

                // Naming: ACP's `name` beats Goose's `toolName`; first value
                // seen sticks, so a later update cannot rename a call.
                let acp_name = str_at(update, "/name");
                let goose_name = str_at(update, "/_meta/goose/toolCall/toolName");
                if let Some(n) = acp_name {
                    call.name = Some(n.to_string());
                } else if call.name.is_none() {
                    call.name = goose_name.map(str::to_string);
                }
                if call.extension.is_none() {
                    call.extension =
                        str_at(update, "/_meta/goose/toolCall/extensionName").map(str::to_string);
                }

                let mut became_terminal = false;
                if let Some(status) = str_at(update, "/status") {
                    became_terminal = is_terminal(status) && !call.terminal;
                    if is_terminal(status) {
                        call.status = Some(status.to_string());
                        call.terminal = true;
                    } else if !call.terminal {
                        call.status = Some(status.to_string());
                    }
                    if is_terminal(status) {
                        if let Some(result) = tool_result_text(update) {
                            if cur.obs.tool_results.len() < 10_000 {
                                cur.obs.tool_results.push(result);
                            } else {
                                cur.obs.raw_capped = true;
                            }
                        }
                    }
                }

                // Seam v1.22 erratum (`turn_tool_exit`): Goose's ACP server
                // copies a tool result's `structured_content` into `rawOutput`
                // (acp/server/tool_calls/conversion.rs), and for the developer
                // shell that is `ShellOutput {stdout, stderr, exit_code, ...}`.
                // Captured for every call; the record emits it for the shell
                // only, and only while ENGRAM lists the capability.
                if let Some(raw) = update.get("rawOutput").filter(|v| v.is_object()) {
                    call.exit_code = raw.get("exit_code").and_then(|v| v.as_i64());
                    call.stderr_bytes = raw
                        .get("stderr")
                        .and_then(|v| v.as_str())
                        .map(|s| s.len() as u64);
                }

                // `loaded`: what `load_skill` was asked to load, verbatim.
                let is_load_skill =
                    call.extension.is_none() && call.name.as_deref() == Some("load_skill");
                if is_load_skill {
                    if let Some(what) = str_at(update, "/rawInput/name") {
                        if !cur.obs.loaded.iter().any(|l| l == what) {
                            cur.obs.loaded.push(what.to_string());
                        }
                    }
                }

                // D1h: our agents reply by running `buzz messages send` in a
                // shell, so the reply's event id is in that call's output.
                if let Some(command) = str_at(update, "/rawInput/command") {
                    if command.contains(SEND_VERB) {
                        cur.send_commands
                            .entry(idx)
                            .or_insert_with(|| command.to_string());
                    }
                }
                if became_terminal {
                    if let Some(command) = cur.send_commands.get(&idx) {
                        let output = tool_output_text(update).unwrap_or_default();
                        let accepted = accepted_sends(command, &output);
                        if !accepted.is_empty() && crate::self_assessment::mentions_tag(command) {
                            cur.obs.assessment_leaked = true;
                        }
                        cur.obs.sends.extend(accepted);
                    }
                }
            }
            _ => {}
        }
    }

    /// End the turn and return what it produced. `None` outside a turn.
    pub fn take(&mut self) -> Option<TurnObservation> {
        let mut obs = self.current.take()?.obs;
        let fetched_whole_skill = obs.tool_calls.iter().any(|c| {
            c.name.as_deref() == Some("get_assigned_skill")
                && c.status.as_deref() == Some("completed")
        });
        let root = if fetched_whole_skill {
            (self.root_skill_name.unwrap_or(installed_root_name))()
        } else {
            None
        };
        let book = self
            .session_loaded
            .entry(obs.agent_session_id.clone().unwrap_or_default())
            .or_default();
        let turn_seq = obs.turn_seq;
        let mut add = |name: &str, via: &'static str| {
            if !book.iter().any(|e| e.name == name && e.via == via) {
                book.push(LoadedEntry {
                    name: name.to_string(),
                    turn_seq,
                    via,
                });
            }
        };
        for name in &obs.loaded {
            add(name, "load_skill");
        }
        if let Some(root) = root {
            add(&root, "get_assigned_skill");
        }
        obs.session_loaded = Some(book.clone());
        Some(obs)
    }

    /// Seam v1.22 §3 [v3]: an accepted steer took these events into the
    /// current turn. A no-op outside a turn.
    pub fn add_steered(&mut self, event_ids: &[String]) {
        if let Some(cur) = self.current.as_mut() {
            for id in event_ids {
                if !cur.obs.steered_event_ids.contains(id) {
                    cur.obs.steered_event_ids.push(id.clone());
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn with_root_skill_name(mut self, f: fn() -> Option<String>) -> Self {
        self.root_skill_name = Some(f);
        self
    }
}

/// The installed skill's directory name, which is the name `load_skill` and
/// the skill's root carry.
fn installed_root_name() -> Option<String> {
    crate::engram_skill::installed_skill().map(|s| s.directory)
}

/// The CLI verb a reply is sent with.
const SEND_VERB: &str = "buzz messages send";

/// What the shell printed: `rawOutput.stdout` (Goose 1.57.0's shell result is
/// `{stdout, stderr, exit_code}`), else the joined text content.
fn tool_output_text(update: &serde_json::Value) -> Option<String> {
    if let Some(stdout) = update.pointer("/rawOutput/stdout").and_then(|v| v.as_str()) {
        return Some(stdout.to_string());
    }
    if let Some(raw) = update.get("rawOutput").and_then(|v| v.as_str()) {
        return Some(raw.to_string());
    }
    let parts: Vec<&str> = update
        .get("content")?
        .as_array()?
        .iter()
        .filter_map(|c| {
            c.pointer("/content/text")
                .or_else(|| c.pointer("/text"))
                .and_then(serde_json::Value::as_str)
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

/// The `--channel` of each send in a command, in order. Accepts
/// `--channel X`, `--channel=X` and a quoted value; anything that is not a
/// UUID is `None`, never a guess.
pub(crate) fn send_channels(command: &str) -> Vec<Option<String>> {
    let starts: Vec<usize> = command.match_indices(SEND_VERB).map(|(i, _)| i).collect();
    starts
        .iter()
        .enumerate()
        .map(|(n, &start)| {
            let end = starts.get(n + 1).copied().unwrap_or(command.len());
            let segment = &command[start..end];
            let at = segment.find("--channel")? + "--channel".len();
            let rest = segment[at..].trim_start_matches([' ', '=', '\t']);
            let rest = rest.trim_start_matches(['"', '\'']);
            let candidate = rest.get(..36)?;
            uuid::Uuid::parse_str(candidate).ok().map(|u| u.to_string())
        })
        .collect()
}

/// The event id of each `{"accepted":true,"event_id":…}` line, in order. A
/// refused send (`accepted: false`) or a malformed id is not a send.
pub(crate) fn accepted_event_ids(output: &str) -> Vec<String> {
    output
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with('{'))
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v.get("accepted").and_then(|a| a.as_bool()) == Some(true))
        .filter_map(|v| {
            v.get("event_id")
                .and_then(|e| e.as_str())
                .map(str::to_string)
        })
        .filter(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(|id| id.to_ascii_lowercase())
        .collect()
}

/// Pair a call's sends with its accepted ids. One-to-one when the counts
/// match; one channel for all when every send named the same one; otherwise
/// unattributed, because pairing by position would be a guess.
fn accepted_sends(command: &str, output: &str) -> Vec<AcceptedSend> {
    let channels = send_channels(command);
    let ids = accepted_event_ids(output);
    let shared = channels
        .first()
        .cloned()
        .flatten()
        .filter(|c| channels.iter().all(|x| x.as_deref() == Some(c.as_str())));
    let paired = channels.len() == ids.len();
    ids.into_iter()
        .enumerate()
        .map(|(i, event_id)| AcceptedSend {
            event_id,
            channel_id: if paired {
                channels[i].clone()
            } else {
                shared.clone()
            },
        })
        .collect()
}

/// The text of a terminal tool update: `rawOutput` if present (it carries
/// `exit_code` for a shell call), else the joined text content.
fn tool_result_text(update: &serde_json::Value) -> Option<String> {
    if let Some(raw) = update.get("rawOutput").filter(|v| !v.is_null()) {
        return Some(raw.to_string());
    }
    let parts: Vec<&str> = update
        .get("content")?
        .as_array()?
        .iter()
        .filter_map(|c| {
            c.pointer("/content/text")
                .or_else(|| c.pointer("/text"))
                .and_then(serde_json::Value::as_str)
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ── seam v1.22 §1 + §2 ──────────────────────────────────────────────

    #[test]
    fn one_minted_id_per_agent_session_and_a_new_one_for_a_new_session() {
        let mut r = TurnRecorder::default();
        r.begin_turn("20261204_1");
        let a = r.take().unwrap();
        r.begin_turn("20261204_1");
        let b = r.take().unwrap();
        r.begin_turn("20261204_2");
        let c = r.take().unwrap();
        assert_eq!(a.session_id, b.session_id, "stable within a session");
        assert_ne!(a.session_id, c.session_id, "new for a new session");
        assert_eq!(a.agent_session_id.as_deref(), Some("20261204_1"));
        assert_eq!(
            uuid::Uuid::parse_str(&a.session_id)
                .unwrap()
                .get_version_num(),
            7
        );
        assert_eq!((a.turn_seq, b.turn_seq, c.turn_seq), (1, 2, 1));
    }

    #[test]
    fn session_loaded_accumulates_first_loads_and_counts_get_assigned_skill() {
        let mut r = TurnRecorder::default().with_root_skill_name(|| Some("buzz-coder".into()));
        r.begin_turn("s");
        let t1 = r.take().unwrap();
        assert_eq!(t1.session_loaded, Some(Vec::new()), "[] before any load");

        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"l1","title":"Load skill",
                   "rawInput":{"name":"buzz-coder"},
                   "_meta":{"goose":{"toolCall":{"toolName":"load_skill"}}}}),
        ));
        r.observe(&update("s", status("l1", "completed")));
        let t2 = r.take().unwrap();
        assert_eq!(
            t2.loaded,
            vec!["buzz-coder".to_string()],
            "fixture is a real load_skill"
        );

        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"g1","title":"get_assigned_skill",
                   "rawInput":{"project":"p"},
                   "_meta":{"goose":{"toolCall":{"toolName":"get_assigned_skill","extensionName":"engram"}}}}),
        ));
        r.observe(&update("s", status("g1", "completed")));
        let t3 = r.take().unwrap();

        r.begin_turn("s");
        let t4 = r.take().unwrap();

        let rows = |o: &TurnObservation| -> Vec<(String, u64, &'static str)> {
            o.session_loaded
                .clone()
                .unwrap()
                .into_iter()
                .map(|e| (e.name, e.turn_seq, e.via))
                .collect()
        };
        assert_eq!(rows(&t2), vec![("buzz-coder".to_string(), 2, "load_skill")]);
        assert_eq!(
            rows(&t3),
            vec![
                ("buzz-coder".to_string(), 2, "load_skill"),
                ("buzz-coder".to_string(), 3, "get_assigned_skill"),
            ]
        );
        assert_eq!(
            rows(&t4),
            rows(&t3),
            "a later turn carries what the session holds"
        );
        assert!(t4.loaded.is_empty(), "loaded keeps its per-turn meaning");
    }

    #[test]
    fn a_failed_get_assigned_skill_loads_nothing() {
        let mut r = TurnRecorder::default().with_root_skill_name(|| Some("buzz-coder".into()));
        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"g1","title":"get_assigned_skill",
                   "_meta":{"goose":{"toolCall":{"toolName":"get_assigned_skill","extensionName":"engram"}}}}),
        ));
        r.observe(&update("s", status("g1", "failed")));
        assert_eq!(r.take().unwrap().session_loaded, Some(Vec::new()));
    }

    #[test]
    fn an_accepted_steer_is_recorded_on_the_running_turn_only() {
        let mut r = TurnRecorder::default();
        r.add_steered(&["x".into()]);
        r.begin_turn("s");
        r.add_steered(&["a".into(), "b".into()]);
        r.add_steered(&["a".into()]);
        let t = r.take().unwrap();
        assert_eq!(t.steered_event_ids, vec!["a".to_string(), "b".to_string()]);
    }

    // ── seam v1.21 §1: raw.posted ─────────────────────────────────────

    fn send(id: char) -> AcceptedSend {
        AcceptedSend {
            event_id: id.to_string().repeat(64),
            channel_id: None,
        }
    }

    fn stored(id: char, kind: u64, channel: &str, content: &str) -> serde_json::Value {
        json!({
            "id": id.to_string().repeat(64), "kind": kind, "created_at": 1796343402u64,
            "content": content, "tags": [["p", "x"], ["h", channel]],
        })
    }

    #[test]
    fn posted_takes_the_stored_text_in_send_order() {
        let fetched = [
            stored('b', 9, "chan-b", "second"),
            stored('a', 9, "chan-a", "first `kept`"),
        ];
        let p = posted_from(&[send('a'), send('b')], Some(&fetched));
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].event_id, "a".repeat(64), "send order, not fetch order");
        assert_eq!(p[0].content.as_deref(), Some("first `kept`"));
        assert_eq!(p[0].channel_id.as_deref(), Some("chan-a"), "from the h tag");
        assert_eq!(p[0].created_at, Some(1796343402));
        assert_eq!(p[1].content.as_deref(), Some("second"));
    }

    #[test]
    fn posted_lists_only_messages() {
        // A reaction chained in the same shell call prints the same accepted
        // line; its fetched kind is what drops it.
        let fetched = [stored('a', 9, "c", "msg"), stored('r', 7, "c", "📘")];
        let p = posted_from(&[send('a'), send('r')], Some(&fetched));
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].event_id, "a".repeat(64));
    }

    #[test]
    fn a_send_with_no_fetched_event_is_listed_with_nulls() {
        let fetched = [stored('a', 9, "c", "msg")];
        let p = posted_from(&[send('a'), send('m')], Some(&fetched));
        assert_eq!(p.len(), 2, "a missing text is visible, never dropped");
        assert_eq!(
            p[1],
            PostedMessage {
                event_id: "m".repeat(64),
                channel_id: None,
                created_at: None,
                content: None
            }
        );
    }

    #[test]
    fn a_failed_fetch_lists_every_send_with_nulls() {
        let p = posted_from(&[send('a'), send('b')], None);
        assert_eq!(p.len(), 2);
        assert!(p
            .iter()
            .all(|e| e.content.is_none() && e.channel_id.is_none() && e.created_at.is_none()));
    }

    #[test]
    fn no_sends_is_an_empty_list() {
        assert!(posted_from(&[], None).is_empty());
    }

    #[test]
    fn a_send_seen_twice_is_listed_once() {
        let fetched = [stored('a', 9, "c", "msg")];
        assert_eq!(
            posted_from(&[send('a'), send('a')], Some(&fetched)).len(),
            1
        );
    }

    // ── D1h: accepted sends ──────────────────────────────────────────────

    const OWN: &str = "7dfc1946-10d3-4497-8080-94db7575fc70";
    const OTHER: &str = "1d98c187-8686-4bd6-b88c-ffc4d410471e";

    fn hex(c: char) -> String {
        c.to_string().repeat(64)
    }

    /// A `shell` call as Goose 1.57.0 sends it: `tool_call` with `rawInput`,
    /// an `in_progress` update, then `completed` with
    /// `rawOutput {stdout, stderr, exit_code}` (v8 review §1.4).
    fn run_shell(r: &mut TurnRecorder, id: &str, command: &str, stdout: &str) {
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":id,
            "title":"Run","kind":"execute","status":"pending","rawInput":{"command":command},
            "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"}}}}),
        ));
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call_update","toolCallId":id,
            "status":"in_progress"}),
        ));
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call_update","toolCallId":id,
            "status":"completed","rawOutput":{"stdout":stdout,"stderr":"","exit_code":0}}),
        ));
    }

    fn accepted(id: &str) -> String {
        format!(r#"{{"accepted":true,"event_id":"{id}","mention_pubkeys":[],"message":""}}"#)
    }

    #[test]
    fn a_turn_with_several_sends_records_each_with_its_channel_in_order() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        // The measured shape (DEV coder, event 6313597d…): a thread reply.
        run_shell(
            &mut r,
            "a",
            &format!(
                "buzz messages send --channel {OWN} --reply-to {} --content \"first\"",
                hex('c')
            ),
            &accepted(&hex('1')),
        );
        run_shell(
            &mut r,
            "b",
            &format!("buzz messages send --channel={OTHER} --content 'hand-off'"),
            &accepted(&hex('2')),
        );
        run_shell(
            &mut r,
            "c",
            &format!("cd /tmp && buzz messages send --channel \"{OWN}\" --content x"),
            &accepted(&hex('3')),
        );
        // Refused by the relay: not a send.
        run_shell(
            &mut r,
            "d",
            &format!("buzz messages send --channel {OWN} --content y"),
            r#"{"accepted":false,"event_id":null,"message":"rate limited"}"#,
        );
        // Not a send at all, though its output looks like one.
        run_shell(&mut r, "e", "cat /tmp/last-send.json", &accepted(&hex('4')));
        let obs = r.take().unwrap();
        let got: Vec<(String, Option<String>)> = obs
            .sends
            .iter()
            .map(|s| (s.event_id.clone(), s.channel_id.clone()))
            .collect();
        assert_eq!(
            got,
            vec![
                (hex('1'), Some(OWN.into())),
                (hex('2'), Some(OTHER.into())),
                (hex('3'), Some(OWN.into())),
            ]
        );
    }

    #[test]
    fn a_repeated_terminal_update_does_not_count_a_send_twice() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        let cmd = format!("buzz messages send --channel {OWN} --content x");
        run_shell(&mut r, "a", &cmd, &accepted(&hex('1')));
        r.observe(&update("s", json!({"sessionUpdate":"tool_call_update","toolCallId":"a",
            "status":"completed","rawOutput":{"stdout":accepted(&hex('1')),"stderr":"","exit_code":0}})));
        assert_eq!(r.take().unwrap().sends.len(), 1);
    }

    #[test]
    fn two_sends_in_one_call_pair_by_position_only_when_the_counts_match() {
        let two = format!(
            "buzz messages send --channel {OWN} --content a && buzz messages send --channel {OTHER} --content b");
        let out = format!("{}\n{}\n", accepted(&hex('1')), accepted(&hex('2')));
        let s = accepted_sends(&two, &out);
        assert_eq!(s[0].channel_id.as_deref(), Some(OWN));
        assert_eq!(s[1].channel_id.as_deref(), Some(OTHER));
        // One of the two was refused: positions no longer line up, and the
        // channels differ, so neither is attributed rather than guessed.
        let s = accepted_sends(&two, &accepted(&hex('2')));
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].channel_id, None);
        // Same count mismatch, but both named one channel: that one.
        let same = format!(
            "buzz messages send --channel {OWN} --content a; buzz messages send --channel {OWN} --content b");
        assert_eq!(
            accepted_sends(&same, &accepted(&hex('2')))[0]
                .channel_id
                .as_deref(),
            Some(OWN)
        );
    }

    #[test]
    fn send_channels_refuses_anything_that_is_not_a_uuid() {
        assert_eq!(send_channels("buzz messages send --content x"), vec![None]);
        assert_eq!(
            send_channels("buzz messages send --channel $CHANNEL --content x"),
            vec![None]
        );
        assert_eq!(
            send_channels(&format!(
                "buzz messages send --channel {}",
                OWN.to_uppercase()
            )),
            vec![Some(OWN.to_string())],
            "lowercased, so it compares with the turn's channel"
        );
        assert!(send_channels("echo hi").is_empty());
    }

    #[test]
    fn turn_seq_counts_per_session_and_survives_an_untaken_turn() {
        let mut r = TurnRecorder::default();
        r.begin_turn("a");
        assert_eq!(r.take().unwrap().turn_seq, 1);
        r.begin_turn("a");
        // Never taken: the next begin discards it, but the number is spent,
        // so a seq is never reused for two different turns.
        r.begin_turn("a");
        let third = r.take().unwrap();
        assert_eq!(third.turn_seq, 3);
        assert!(third.started_at.is_some());
        r.begin_turn("b");
        assert_eq!(
            r.take().unwrap().turn_seq,
            1,
            "another session counts on its own"
        );
    }

    fn update(session: &str, update: serde_json::Value) -> serde_json::Value {
        json!({"jsonrpc":"2.0","method":"session/update",
               "params":{"sessionId": session, "update": update}})
    }

    /// The shapes measured on DEV at Goose 1.57.0 (v8 review §1.2–§1.4).
    fn shell_call(id: &str) -> serde_json::Value {
        json!({"sessionUpdate":"tool_call","toolCallId":id,"title":"Run ls","kind":"execute",
               "status":"pending",
               "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"}}}})
    }
    fn status(id: &str, s: &str) -> serde_json::Value {
        json!({"sessionUpdate":"tool_call_update","toolCallId":id,"status":s})
    }

    #[test]
    fn last_terminal_status_wins_not_the_first_update() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update("s", shell_call("t1")));
        r.observe(&update("s", status("t1", "in_progress")));
        r.observe(&update("s", status("t1", "failed")));
        let obs = r.take().unwrap();
        assert_eq!(obs.tool_calls[0].status.as_deref(), Some("failed"));
        assert_eq!(
            obs.tools()[0].errors,
            1,
            "the in_progress update must not hide the error"
        );
    }

    #[test]
    fn a_non_terminal_update_after_a_terminal_one_does_not_overwrite_it() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update("s", shell_call("t1")));
        r.observe(&update("s", status("t1", "completed")));
        r.observe(&update("s", status("t1", "in_progress")));
        assert_eq!(
            r.take().unwrap().tool_calls[0].status.as_deref(),
            Some("completed")
        );
    }

    #[test]
    fn a_tool_is_the_pair_and_a_builtin_has_no_extension() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"t0","title":"Load skill",
                   "rawInput":{"name":"channel-discipline"},
                   "_meta":{"goose":{"toolCall":{"toolName":"load_skill"}}}}),
        ));
        r.observe(&update("s", status("t0", "completed")));
        r.observe(&update("s", shell_call("t1")));
        r.observe(&update("s", status("t1", "completed")));
        let obs = r.take().unwrap();
        let tools = obs.tools();
        assert_eq!(tools[0].extension, None);
        assert_eq!(tools[0].name.as_deref(), Some("load_skill"));
        assert_eq!(tools[1].extension.as_deref(), Some("developer"));
        assert_eq!(
            tools[1].name.as_deref(),
            Some("shell"),
            "bare, never developer__shell"
        );
        assert_eq!(obs.loaded, vec!["channel-discipline".to_string()]);
    }

    #[test]
    fn order_is_first_sight_whichever_variant_arrives_first() {
        // ACP v2: no `tool_call`, the update is an upsert.
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update("s", status("b", "in_progress")));
        r.observe(&update("s", shell_call("a")));
        r.observe(&update("s", status("b", "completed")));
        r.observe(&update("s", status("a", "completed")));
        let obs = r.take().unwrap();
        assert_eq!(obs.tool_calls.len(), 2);
        assert_eq!(obs.tool_calls[0].status.as_deref(), Some("completed"));
        assert_eq!(obs.tool_calls[0].name, None, "call b was never named");
        assert_eq!(obs.tool_calls[1].name.as_deref(), Some("shell"));
    }

    #[test]
    fn acp_name_beats_goose_tool_name_and_title_is_never_a_key() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"t","title":"Some title",
                   "name":"acp_name",
                   "_meta":{"goose":{"toolCall":{"toolName":"goose_name"}}}}),
        ));
        assert_eq!(
            r.take().unwrap().tool_calls[0].name.as_deref(),
            Some("acp_name")
        );
    }

    #[test]
    fn repeated_loads_are_listed_once_in_first_order() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        for (id, what) in [
            ("1", "buzz-coder"),
            ("2", "buzz-coder/references/a.md"),
            ("3", "buzz-coder"),
        ] {
            r.observe(&update(
                "s",
                json!({"sessionUpdate":"tool_call","toolCallId":id,"rawInput":{"name":what},
                       "_meta":{"goose":{"toolCall":{"toolName":"load_skill"}}}}),
            ));
        }
        assert_eq!(
            r.take().unwrap().loaded,
            vec![
                "buzz-coder".to_string(),
                "buzz-coder/references/a.md".to_string()
            ]
        );
    }

    #[test]
    fn an_extension_tool_named_load_skill_is_not_a_skill_load() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"t","rawInput":{"name":"x"},
                   "_meta":{"goose":{"toolCall":{"toolName":"load_skill","extensionName":"other"}}}}),
        ));
        assert!(r.take().unwrap().loaded.is_empty());
    }

    #[test]
    fn text_model_provider_and_stop_reason_are_kept() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        for t in ["Hel", "lo"] {
            r.observe(&update(
                "s",
                json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":t},
                       "_meta":{"goose":{"inference":{"provider":"anthropic",
                                                      "requestedModel":"claude-sonnet-5"}}}}),
            ));
        }
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"agent_thought_chunk","content":{"type":"text","text":"hmm"}}),
        ));
        r.record_stop_reason("END_TURN");
        let obs = r.take().unwrap();
        assert_eq!(obs.channel_text, "Hello");
        assert_eq!(obs.reasoning, "hmm");
        assert_eq!(obs.model.as_deref(), Some("claude-sonnet-5"));
        assert_eq!(obs.provider.as_deref(), Some("anthropic"));
        assert_eq!(
            obs.stop_reason.as_deref(),
            Some("END_TURN"),
            "verbatim, not case-folded"
        );
    }

    #[test]
    fn the_model_is_read_from_a_tool_call_too() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call","toolCallId":"t",
                   "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"},
                                     "inference":{"provider":"google",
                                                  "requestedModel":"gemini-3.8-flash"}}}}),
        ));
        let obs = r.take().unwrap();
        assert_eq!(obs.model.as_deref(), Some("gemini-3.8-flash"));
        assert_eq!(obs.provider.as_deref(), Some("google"));
    }

    #[test]
    fn tool_results_prefer_raw_output() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s");
        r.observe(&update("s", shell_call("t")));
        r.observe(&update(
            "s",
            json!({"sessionUpdate":"tool_call_update","toolCallId":"t","status":"completed",
                   "content":[{"type":"content","content":{"type":"text","text":"out"}}],
                   "rawOutput":{"stdout":"out","stderr":"","exit_code":0}}),
        ));
        let obs = r.take().unwrap();
        assert_eq!(obs.tool_results.len(), 1);
        assert!(obs.tool_results[0].contains("\"exit_code\":0"));
    }

    #[test]
    fn other_sessions_and_updates_outside_a_turn_are_ignored() {
        let mut r = TurnRecorder::default();
        r.observe(&update("s", shell_call("before")));
        r.begin_turn("s");
        r.observe(&update("other", shell_call("x")));
        r.observe(&update("s", shell_call("t")));
        let obs = r.take().unwrap();
        assert_eq!(obs.tool_calls.len(), 1);
        assert!(r.take().is_none(), "take drains");
    }

    #[test]
    fn raw_text_is_capped_on_a_char_boundary() {
        let mut buf = "a".repeat(RAW_FIELD_CAP - 1);
        let mut capped = false;
        push_capped(&mut buf, "é", &mut capped); // two bytes, one of room
        assert!(capped);
        assert_eq!(buf.len(), RAW_FIELD_CAP - 1);
    }

    #[test]
    fn the_skill_is_per_turn_and_set_only_inside_one() {
        let skill = crate::engram_skill::SkillRef {
            chain_id: "c".into(),
            version_id: "v1".into(),
            fetched_at: "t".into(),
            digest: "sha256:x".into(),
            parts: Vec::new(),
        };
        let mut rec = TurnRecorder::default();
        // Outside a turn: a no-op, not a value carried into the next one.
        rec.set_skill(Some(skill.clone()));
        rec.begin_turn("s");
        assert_eq!(rec.take().unwrap().skill, None);

        rec.begin_turn("s");
        rec.set_skill(Some(skill.clone()));
        assert_eq!(rec.take().unwrap().skill, Some(skill));

        // A new turn starts clean: the snapshot is retaken, never inherited.
        rec.begin_turn("s");
        assert_eq!(rec.take().unwrap().skill, None);
    }
}

#[cfg(test)]
mod self_assessment_capture_tests {
    use super::*;
    use serde_json::json;

    fn up(u: serde_json::Value) -> serde_json::Value {
        json!({"method":"session/update","params":{"sessionId":"s1","update":u}})
    }
    fn text(t: &str) -> serde_json::Value {
        up(json!({"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":t}}))
    }
    fn shell(id: &str, command: &str) -> serde_json::Value {
        up(
            json!({"sessionUpdate":"tool_call","toolCallId":id,"status":"pending",
            "rawInput":{"command":command},
            "_meta":{"goose":{"toolCall":{"toolName":"shell","extensionName":"developer"}}}}),
        )
    }
    fn done(id: &str, stdout: &str) -> serde_json::Value {
        up(
            json!({"sessionUpdate":"tool_call_update","toolCallId":id,"status":"completed",
            "rawOutput":{"stdout":stdout,"stderr":"","exit_code":0}}),
        )
    }
    const OK: &str = r#"{"accepted":true,"event_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","mention_pubkeys":[],"message":""}"#;

    #[test]
    fn the_final_message_is_the_text_after_the_last_new_tool_call() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s1");
        r.observe(&text("Let me reply. "));
        r.observe(&shell(
            "t1",
            "buzz messages send --channel c --content \"hi\"",
        ));
        r.observe(&done("t1", OK));
        r.observe(&text("Replied. "));
        r.observe(&text("<self_assessment>{}</self_assessment>"));
        let obs = r.take().unwrap();
        assert_eq!(
            obs.final_text,
            "Replied. <self_assessment>{}</self_assessment>"
        );
        assert_eq!(
            obs.channel_text, "Let me reply. Replied. <self_assessment>{}</self_assessment>",
            "channel_text still holds the whole turn"
        );
        assert!(
            !obs.assessment_leaked,
            "the block was in the final text, not a send"
        );
    }

    #[test]
    fn a_completion_after_the_text_does_not_clear_it_only_a_new_call_does() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s1");
        r.observe(&shell("t1", "ls"));
        r.observe(&text("final"));
        r.observe(&done("t1", "x")); // a late update for a call already seen
        assert_eq!(r.take().unwrap().final_text, "final");

        r.begin_turn("s1");
        r.observe(&text("not final"));
        r.observe(&shell("t2", "ls"));
        assert_eq!(r.take().unwrap().final_text, "");
    }

    #[test]
    fn the_tag_in_an_accepted_send_is_a_leak_and_in_a_refused_one_is_not() {
        let leaking =
            "buzz messages send --channel c --content \"ok <self_assessment>{}</self_assessment>\"";
        let mut r = TurnRecorder::default();
        r.begin_turn("s1");
        r.observe(&shell("t1", leaking));
        r.observe(&done("t1", OK));
        assert!(r.take().unwrap().assessment_leaked);

        // Negative control: the same command, not accepted, posted nothing.
        r.begin_turn("s1");
        r.observe(&shell("t1", leaking));
        r.observe(&done("t1", "error: relay refused"));
        assert!(!r.take().unwrap().assessment_leaked);
    }

    #[test]
    fn the_final_text_keeps_its_end_when_it_is_over_the_cap() {
        let mut r = TurnRecorder::default();
        r.begin_turn("s1");
        r.observe(&text(&"é".repeat(FINAL_TEXT_CAP)));
        r.observe(&text("<self_assessment>END</self_assessment>"));
        let t = r.take().unwrap().final_text;
        assert!(t.len() <= FINAL_TEXT_CAP);
        assert!(t.ends_with("<self_assessment>END</self_assessment>"));
    }
}
