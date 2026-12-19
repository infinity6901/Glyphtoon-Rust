//! Text translation through Gemini or any OpenAI-compatible server, with pacing, retries and cancel.

use crate::config::{load_app_settings, Cfg, Settings};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use rand::Rng;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const SYSTEM_INSTRUCTION: &str = "You are a comic localisation assistant. Translate Korean manhwa speech-bubble text into natural, short English suitable for comic lettering. Keep bubble-length phrasing, preserve tone and onomatopoeia, and output STRICT JSON only. Do not add explanations. Each bubble is numbered by id; translate enabled bubbles and return one entry per id. The sfx_cat field is optional: classify sound effects as dialogue | impact | slash | motion | soft | mech | horror when obvious, otherwise omit it.";

#[derive(Debug)]
pub enum TError {
    Cancelled,
    Msg(String),
}

impl std::fmt::Display for TError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TError::Cancelled => write!(f, "Translation stopped."),
            TError::Msg(m) => write!(f, "{m}"),
        }
    }
}

static CANCEL: Lazy<Mutex<HashMap<String, Arc<AtomicBool>>>> = Lazy::new(|| Mutex::new(HashMap::new()));
static LAST_REQ: Lazy<Mutex<HashMap<String, f64>>> = Lazy::new(|| Mutex::new(HashMap::new()));

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub fn begin_translation(pid: &str) -> Arc<AtomicBool> {
    let ev = Arc::new(AtomicBool::new(false));
    let mut m = CANCEL.lock();
    if let Some(old) = m.insert(pid.to_string(), ev.clone()) {
        old.store(true, Ordering::SeqCst);
    }
    ev
}

pub fn end_translation(pid: &str, ev: &Arc<AtomicBool>) {
    let mut m = CANCEL.lock();
    if m.get(pid).map(|e| Arc::ptr_eq(e, ev)).unwrap_or(false) {
        m.remove(pid);
    }
}

pub fn cancel_translations(pid: Option<&str>) -> usize {
    let m = CANCEL.lock();
    let mut n = 0;
    for (k, e) in m.iter() {
        if pid.map(|p| p == k).unwrap_or(true) {
            e.store(true, Ordering::SeqCst);
            n += 1;
        }
    }
    n
}

fn sleep(secs: f64, cancel: &AtomicBool) -> Result<(), TError> {
    let end = Instant::now() + Duration::from_secs_f64(secs.max(0.0));
    while Instant::now() < end {
        if cancel.load(Ordering::SeqCst) {
            return Err(TError::Cancelled);
        }
        std::thread::sleep(Duration::from_millis(100).min(end.saturating_duration_since(Instant::now())));
    }
    if cancel.load(Ordering::SeqCst) { Err(TError::Cancelled) } else { Ok(()) }
}

pub fn api_key_for(cfg: &Settings) -> (String, bool) {
    let provider = cfg.s("translate_provider").to_lowercase();
    let var = if provider == "gemini" || provider.is_empty() { "GEMINI_API_KEY" } else { "GLYPHT_TRANSLATE_API_KEY" };
    if let Ok(k) = std::env::var(var) {
        if !k.trim().is_empty() {
            return (k.trim().to_string(), true);
        }
    }
    let stored = cfg.s("translate_api_key").trim().to_string();
    let has = !stored.is_empty();
    (stored, has)
}

pub fn build_prompt(blocks: &[Value], prev: &[(String, String)], glossary: &str, src: &str, dst: &str, style: &str) -> String {
    let mut l = vec![format!("Translate from {src} to {dst}. Style: {style}.")];
    if !glossary.trim().is_empty() {
        l.push("Glossary (Korean = English):".into());
        for g in glossary.lines().map(str::trim).filter(|s| !s.is_empty()) {
            l.push(format!("  - {g}"));
        }
    }
    if !prev.is_empty() {
        l.push("Recent context (KO -> EN) from the previous page:".into());
        for (ko, en) in prev {
            l.push(format!("  {ko} -> {en}"));
        }
    }
    l.push("Bubbles (translate each, keep the id):".into());
    for b in blocks {
        l.push(format!("  id {}: {}", b["id"].as_i64().unwrap_or(0), b["text"].as_str().unwrap_or("")));
    }
    l.push("Output: {\"translations\": [{\"id\": <number>, \"text\": \"<English>\", \"sfx_cat\": \"<optional>\"}]}".into());
    l.join("\n")
}

pub fn normalise_blocks(blocks: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    for b in blocks.as_array().into_iter().flatten() {
        let Some(obj) = b.as_object() else { continue };
        let id = obj.get("id").and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())));
        let Some(id) = id else { continue };
        let mut o = obj.clone();
        o.insert("id".into(), json!(id));
        o.insert("text".into(), json!(obj.get("text").and_then(|v| v.as_str()).unwrap_or("")));
        out.push(Value::Object(o));
    }
    out
}

pub fn normalise_context(ctx: &Value, limit: usize) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for item in ctx.as_array().into_iter().flatten() {
        let (ko, en) = if item.is_object() {
            (
                item.get("src").or_else(|| item.get("ko")).and_then(|v| v.as_str()).unwrap_or("").to_string(),
                item.get("dst").or_else(|| item.get("en")).and_then(|v| v.as_str()).unwrap_or("").to_string(),
            )
        } else if let Some(a) = item.as_array() {
            if a.len() < 2 {
                continue;
            }
            (a[0].as_str().unwrap_or("").to_string(), a[1].as_str().unwrap_or("").to_string())
        } else {
            continue;
        };
        if !ko.trim().is_empty() && !en.trim().is_empty() {
            pairs.push((ko, en));
        }
    }
    let skip = pairs.len().saturating_sub(limit);
    pairs.split_off(skip)
}

/// A bubble split across a page boundary appears on both pages with one seam_key: send it once.
pub fn dedupe_seams(blocks: Vec<Value>) -> (Vec<Value>, HashMap<i64, i64>) {
    let mut first: HashMap<String, i64> = HashMap::new();
    let (mut to_send, mut aliases) = (Vec::new(), HashMap::new());
    for b in blocks {
        let id = b["id"].as_i64().unwrap_or(0);
        let key = b.get("seam_key").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !key.is_empty() {
            if let Some(f) = first.get(&key) {
                aliases.insert(id, *f);
                continue;
            }
            first.insert(key, id);
        }
        to_send.push(b);
    }
    (to_send, aliases)
}

pub fn parse_model_reply(raw: &str) -> Result<Value, String> {
    let t = raw.trim();
    let (a, b) = (t.find('{'), t.rfind('}'));
    match (a, b) {
        (Some(a), Some(b)) if b > a => serde_json::from_str(&t[a..=b]).map_err(|e| e.to_string()),
        _ => Err("The model did not return JSON.".into()),
    }
}

pub struct Reply {
    pub translations: Vec<Value>,
    pub usage: Value,
}

enum CallErr {
    Http(u16, String, Option<f64>),
    Other(String),
}

fn call(req: ureq::Request, payload: &Value) -> Result<Value, CallErr> {
    match req.send_json(payload.clone()) {
        Ok(r) => r.into_json::<Value>().map_err(|e| CallErr::Other(e.to_string())),
        Err(ureq::Error::Status(code, resp)) => {
            let ra = resp.header("Retry-After").and_then(|s| s.parse::<f64>().ok());
            Err(CallErr::Http(code, resp.into_string().unwrap_or_default(), ra))
        }
        Err(e) => Err(CallErr::Other(e.to_string())),
    }
}

fn agent(timeout: u64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout(Duration::from_secs(timeout)).user_agent("GlyphToon/1.0").build()
}

fn once(provider: &str, base_url: &str, model: &str, key: &str, prompt: &str, timeout: u64) -> Result<Reply, CallErr> {
    if provider == "gemini" || provider.is_empty() {
        let url = format!("https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent");
        let payload = json!({
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": {
                "type": "OBJECT",
                "properties": {"translations": {"type": "ARRAY", "items": {"type": "OBJECT",
                    "properties": {"id": {"type": "INTEGER"}, "text": {"type": "STRING"}, "sfx_cat": {"type": "STRING"}},
                    "required": ["id", "text"]}}},
                "required": ["translations"]}}
        });
        let data = call(agent(timeout).post(&url).set("x-goog-api-key", key), &payload)?;
        let text: String = data["candidates"][0]["content"]["parts"].as_array().into_iter().flatten().filter_map(|p| p["text"].as_str()).collect();
        let parsed: Value = serde_json::from_str(&text).map_err(|e| CallErr::Other(e.to_string()))?;
        let u = &data["usageMetadata"];
        Ok(Reply {
            translations: parsed["translations"].as_array().cloned().unwrap_or_default(),
            usage: json!({"input_tokens": u["promptTokenCount"].as_i64().unwrap_or(0), "output_tokens": u["candidatesTokenCount"].as_i64().unwrap_or(0), "total_tokens": u["totalTokenCount"].as_i64().unwrap_or(0)}),
        })
    } else {
        let data = chat(base_url, model, &[json!({"role": "system", "content": SYSTEM_INSTRUCTION}), json!({"role": "user", "content": prompt})], key, timeout)?;
        let content = data["choices"][0]["message"]["content"].as_str().unwrap_or("");
        let parsed = parse_model_reply(content).map_err(CallErr::Other)?;
        let u = &data["usage"];
        Ok(Reply {
            translations: parsed["translations"].as_array().cloned().unwrap_or_default(),
            usage: json!({"input_tokens": u["prompt_tokens"].as_i64().unwrap_or(0), "output_tokens": u["completion_tokens"].as_i64().unwrap_or(0), "total_tokens": u["total_tokens"].as_i64().unwrap_or(0)}),
        })
    }
}

fn chat(base_url: &str, model: &str, messages: &[Value], key: &str, timeout: u64) -> Result<Value, CallErr> {
    let base = if base_url.trim().is_empty() { "http://127.0.0.1:11434/v1" } else { base_url.trim() }.trim_end_matches('/');
    let payload = json!({"model": model, "messages": messages, "temperature": 0.0, "response_format": {"type": "json_object"}});
    let mut req = agent(timeout).post(&format!("{base}/chat/completions"));
    if !key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {key}"));
    }
    call(req, &payload)
}

fn retry_delay_from_body(body: &str) -> Option<f64> {
    let v: Value = serde_json::from_str(body).ok()?;
    v["error"]["details"].as_array()?.iter().find_map(|d| d["retryDelay"].as_str()).and_then(|s| s.trim_end_matches('s').parse().ok())
}

fn is_daily_quota(body: &str) -> bool {
    let low = body.to_lowercase();
    if low.contains("insufficient_quota") {
        return true;
    }
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        for d in v["error"]["details"].as_array().into_iter().flatten() {
            for viol in d["violations"].as_array().into_iter().flatten() {
                let q = format!("{} {}", viol["quotaId"].as_str().unwrap_or(""), viol["quotaMetric"].as_str().unwrap_or("")).to_lowercase().replace(['_', ' '], "");
                if q.contains("perday") {
                    return true;
                }
            }
        }
    }
    low.contains("per day") || low.replace(['_', ' '], "").contains("perday")
}

pub fn translate_with_retry(provider: &str, base_url: &str, model: &str, key: &str, prompt: &str, timeout: u64, cancel: &AtomicBool) -> Result<Reply, TError> {
    let rpm = {
        let c = load_app_settings();
        match c.get("translate_rpm_limit") {
            Some(Value::Null) | None => 10,
            _ => c.i("translate_rpm_limit"),
        }
    };
    let provider = provider.to_lowercase();
    let mut last: Option<String> = None;
    for attempt in 0..4 {
        if cancel.load(Ordering::SeqCst) {
            return Err(TError::Cancelled);
        }
        if rpm > 0 {
            let gap = 60.0 / rpm as f64;
            let key = format!("{provider}|{base_url}");
            let (n, slot) = {
                let mut m = LAST_REQ.lock();
                let n = now();
                let slot = n.max(m.get(&key).copied().unwrap_or(0.0) + gap);
                m.insert(key, slot);
                (n, slot)
            };
            sleep(slot - n, cancel)?;
        }
        match once(&provider, base_url, model, key, prompt, timeout) {
            Ok(r) => return Ok(r),
            Err(CallErr::Http(code, body, ra)) => {
                let snippet: String = body.chars().take(200).collect();
                if code == 401 || code == 403 {
                    return Err(TError::Msg(format!("Authentication failed ({code}). Check your API key and provider.")));
                }
                if code == 429 && is_daily_quota(&body) {
                    return Err(TError::Msg(format!("API quota exhausted ({code}): {snippet}")));
                }
                if code == 429 || matches!(code, 500 | 502 | 503 | 504) {
                    let what = if code == 429 { "Rate limited" } else { "Provider unavailable" };
                    if attempt >= 3 {
                        return Err(TError::Msg(format!("{what} ({code}) after {} attempts: {snippet}", attempt + 1)));
                    }
                    let wait = ra.or_else(|| retry_delay_from_body(&body)).unwrap_or([5.0, 15.0, 35.0][attempt.min(2)]);
                    sleep(wait.min(90.0) * rand::thread_rng().gen_range(1.0..1.2), cancel)?;
                    last = Some(format!("{what} ({code}): {snippet}"));
                    continue;
                }
                return Err(TError::Msg(match code {
                    404 => format!("Model or endpoint not found (404). Check the model name in Settings > Translate. {snippet}"),
                    400 => format!("The provider rejected the request (400). {snippet}"),
                    _ => format!("Translation request failed ({code}): {snippet}"),
                }));
            }
            Err(CallErr::Other(e)) => {
                last = Some(e);
                if attempt >= 3 {
                    break;
                }
                sleep([5.0, 15.0, 35.0][attempt.min(2)] * rand::thread_rng().gen_range(0.8..1.2), cancel)?;
            }
        }
    }
    Err(TError::Msg(last.unwrap_or_else(|| "Translation failed".into())))
}

pub fn test_connection(provider: &str, base_url: &str, model: &str, key: &str) -> Value {
    let t0 = Instant::now();
    let provider = provider.to_lowercase();
    let r = if provider == "gemini" || provider.is_empty() {
        let url = format!("https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent");
        let payload = json!({"contents": [{"role": "user", "parts": [{"text": "Reply with JSON: {\"ok\":true}"}]}], "generationConfig": {"responseMimeType": "application/json"}});
        call(agent(30).post(&url).set("x-goog-api-key", key), &payload).map(|_| ())
    } else {
        chat(base_url, model, &[json!({"role": "user", "content": "Reply with JSON: {\"ok\":true}"})], key, 30).map(|_| ())
    };
    match r {
        Ok(()) => json!({"ok": true, "model": model, "latency_ms": t0.elapsed().as_millis() as u64}),
        Err(CallErr::Http(c, b, _)) => json!({"ok": false, "error": format!("HTTP {c}: {}", b.chars().take(200).collect::<String>())}),
        Err(CallErr::Other(e)) => json!({"ok": false, "error": e}),
    }
}
