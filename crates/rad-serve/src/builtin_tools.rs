use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use serde_json::{json, Value};
use crate::types::AppState;

pub(crate) fn builtin_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current date, local time, day of week, timezone, and UTC timestamp. Optionally pass an IANA timezone like America/New_York, America/Denver, America/Los_Angeles, Europe/London, or Asia/Tokyo.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "timezone": {
                            "type": "string",
                            "description": "Optional IANA timezone name (defaults to local system timezone)"
                        }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get live current weather conditions, temperature, humidity, wind, and today's high/low forecast for a city or location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City, state, or country name (leave empty to auto-detect current location)"
                        }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a mathematical expression accurately. Supports +, -, *, /, %, ^, parentheses, sqrt, abs, sin, cos, tan, ln, log10, exp, floor, ceil, round, min, max, pi, e.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "Mathematical expression to evaluate, e.g. '(1337 * 42) + sqrt(144)'"
                        }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_system_status",
                "description": "Get live hardware telemetry, GPU VRAM usage, loaded models, and LAN fleet node status for this RAD server.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for current facts, definitions, or quick answers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query string"
                        }
                    },
                    "required": ["query"]
                }
            }
        }),
    ]
}

pub(crate) fn realtime_tool_definitions() -> Vec<Value> {
    builtin_tool_definitions()
        .into_iter()
        .map(|t| {
            let f = t.get("function").cloned().unwrap_or(Value::Null);
            json!({
                "type": "function",
                "name": f.get("name").cloned().unwrap_or(Value::Null),
                "description": f.get("description").cloned().unwrap_or(Value::Null),
                "parameters": f.get("parameters").cloned().unwrap_or_else(|| json!({"type":"object","properties":{}}))
            })
        })
        .collect()
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn curl_get(url: &str, timeout_secs: u32) -> Result<String, String> {
    let timeout_s = timeout_secs.clamp(2, 12).to_string();
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            &timeout_s,
            "-A",
            "RAD/1.0",
            url,
        ])
        .output()
        .map_err(|e| format!("curl launch failed: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if err.is_empty() {
            format!("HTTP request failed (exit {:?})", out.status.code())
        } else {
            err
        });
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn sanitize_tz(tz: &str) -> Option<String> {
    let t = tz.trim();
    if t.is_empty() || t.len() > 64 {
        return None;
    }
    if t.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'-' | b'+' | b':')) {
        Some(t.to_string())
    } else {
        None
    }
}

fn run_current_time(tz_arg: Option<&str>) -> Value {
    let unix_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let clean_tz = tz_arg.and_then(sanitize_tz);

    #[cfg(not(target_os = "windows"))]
    {
        let mut cmd = Command::new("date");
        if let Some(ref tz) = clean_tz {
            cmd.env("TZ", tz);
        }
        cmd.arg("+%A, %B %d, %Y|%I:%M:%S %p|%H:%M:%S|%Z|%z|%Y-%m-%d");
        let utc_str = Command::new("date")
            .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let parts: Vec<&str> = raw.split('|').collect();
                if parts.len() >= 6 {
                    return json!({
                        "date": parts[0],
                        "time_12h": parts[1],
                        "time_24h": parts[2],
                        "timezone": clean_tz.as_deref().unwrap_or(parts[3]),
                        "tz_abbr": parts[3],
                        "utc_offset": parts[4],
                        "iso_date": parts[5],
                        "utc": utc_str,
                        "unix_timestamp": unix_ts
                    });
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let ps_cmd = "Get-Date -Format 'dddd, MMMM dd, yyyy|hh:mm:ss tt|HH:mm:ss|zzz|yyyy-MM-dd'";
        let utc_cmd = "(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')";
        let utc_str = Command::new("powershell")
            .args(["-NoProfile", "-Command", utc_cmd])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        if let Ok(out) = Command::new("powershell")
            .args(["-NoProfile", "-Command", ps_cmd])
            .output()
        {
            if out.status.success() {
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let parts: Vec<&str> = raw.split('|').collect();
                if parts.len() >= 5 {
                    return json!({
                        "date": parts[0],
                        "time_12h": parts[1],
                        "time_24h": parts[2],
                        "timezone": clean_tz.as_deref().unwrap_or("Local"),
                        "utc_offset": parts[3],
                        "iso_date": parts[4],
                        "utc": utc_str,
                        "unix_timestamp": unix_ts
                    });
                }
            }
        }
    }

    json!({
        "unix_timestamp": unix_ts,
        "timezone": clean_tz.unwrap_or_else(|| "UTC".to_string())
    })
}

fn run_weather(location: Option<&str>) -> Value {
    let loc_trim = location.map(|s| s.trim()).unwrap_or("");
    let encoded = if loc_trim.is_empty() {
        String::new()
    } else {
        url_encode(loc_trim)
    };
    let url = format!("https://wttr.in/{encoded}?format=j1");
    if let Ok(body) = curl_get(&url, 6) {
        if let Ok(v) = serde_json::from_str::<Value>(&body) {
            let cur = v.get("current_condition").and_then(|a| a.get(0));
            let area = v.get("nearest_area").and_then(|a| a.get(0));
            let today = v.get("weather").and_then(|a| a.get(0));
            if let Some(c) = cur {
                let city = area
                    .and_then(|a| a.get("areaName"))
                    .and_then(|a| a.get(0))
                    .and_then(|o| o.get("value"))
                    .and_then(|x| x.as_str())
                    .unwrap_or(if loc_trim.is_empty() { "Local Area" } else { loc_trim });
                let region = area
                    .and_then(|a| a.get("region"))
                    .and_then(|a| a.get(0))
                    .and_then(|o| o.get("value"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                let country = area
                    .and_then(|a| a.get("country"))
                    .and_then(|a| a.get(0))
                    .and_then(|o| o.get("value"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                let place = if !region.is_empty() {
                    format!("{city}, {region}")
                } else if !country.is_empty() {
                    format!("{city}, {country}")
                } else {
                    city.to_string()
                };
                let cond = c
                    .get("weatherDesc")
                    .and_then(|a| a.get(0))
                    .and_then(|o| o.get("value"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("Unknown");
                let temp_f = c.get("temp_F").and_then(|x| x.as_str()).unwrap_or("");
                let temp_c = c.get("temp_C").and_then(|x| x.as_str()).unwrap_or("");
                let feels_f = c.get("FeelsLikeF").and_then(|x| x.as_str()).unwrap_or("");
                let feels_c = c.get("FeelsLikeC").and_then(|x| x.as_str()).unwrap_or("");
                let humidity = c.get("humidity").and_then(|x| x.as_str()).unwrap_or("");
                let wind_mph = c.get("windspeedMiles").and_then(|x| x.as_str()).unwrap_or("");
                let wind_dir = c.get("winddir16Point").and_then(|x| x.as_str()).unwrap_or("");
                let high_f = today.and_then(|t| t.get("maxtempF")).and_then(|x| x.as_str()).unwrap_or("");
                let low_f = today.and_then(|t| t.get("mintempF")).and_then(|x| x.as_str()).unwrap_or("");
                let high_c = today.and_then(|t| t.get("maxtempC")).and_then(|x| x.as_str()).unwrap_or("");
                let low_c = today.and_then(|t| t.get("mintempC")).and_then(|x| x.as_str()).unwrap_or("");
                return json!({
                    "location": place,
                    "condition": cond,
                    "temp_f": temp_f,
                    "temp_c": temp_c,
                    "feels_like_f": feels_f,
                    "feels_like_c": feels_c,
                    "humidity_pct": humidity,
                    "wind_mph": wind_mph,
                    "wind_dir": wind_dir,
                    "today_high_f": high_f,
                    "today_low_f": low_f,
                    "today_high_c": high_c,
                    "today_low_c": low_c
                });
            }
        }
    }
    let fallback_url = format!("https://wttr.in/{encoded}?format=%l:+%C+%t+feels+%f+humidity+%h+wind+%w");
    match curl_get(&fallback_url, 6) {
        Ok(line) if !line.trim().is_empty() => json!({
            "location": if loc_trim.is_empty() { "Local" } else { loc_trim },
            "summary": line.trim()
        }),
        Ok(_) => json!({ "error": "weather service returned empty response" }),
        Err(e) => json!({ "error": format!("weather lookup failed: {e}") }),
    }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(c) = self.peek() {
            if c == b'+' {
                self.pos += 1;
                lhs += self.parse_term()?;
            } else if c == b'-' {
                self.pos += 1;
                lhs -= self.parse_term()?;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_power()?;
        while let Some(c) = self.peek() {
            if c == b'*' {
                self.pos += 1;
                lhs *= self.parse_power()?;
            } else if c == b'/' {
                self.pos += 1;
                let rhs = self.parse_power()?;
                if rhs == 0.0 {
                    return Err("division by zero".to_string());
                }
                lhs /= rhs;
            } else if c == b'%' {
                self.pos += 1;
                let rhs = self.parse_power()?;
                if rhs == 0.0 {
                    return Err("modulo by zero".to_string());
                }
                lhs %= rhs;
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_power()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        self.skip_ws();
        let Some(&c) = self.bytes.get(self.pos) else {
            return Err("unexpected end of expression".to_string());
        };
        if c == b'(' {
            self.pos += 1;
            let v = self.parse_expr()?;
            if self.peek() != Some(b')') {
                return Err("missing closing parenthesis".to_string());
            }
            self.pos += 1;
            return Ok(v);
        }
        if c.is_ascii_digit() || c == b'.' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
            {
                self.pos += 1;
            }
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
                self.pos += 1;
                if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                    self.pos += 1;
                }
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid number".to_string())?;
            return s.parse::<f64>().map_err(|_| format!("invalid number '{s}'"));
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = self.pos;
            while self.pos < self.bytes.len()
                && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
            {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.bytes[start..self.pos])
                .unwrap_or("")
                .to_ascii_lowercase();
            if self.peek() == Some(b'(') {
                self.pos += 1;
                let mut args = Vec::new();
                if self.peek() != Some(b')') {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.peek() == Some(b',') {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                if self.peek() != Some(b')') {
                    return Err(format!("missing ')' for {ident}"));
                }
                self.pos += 1;
                return match (ident.as_str(), args.as_slice()) {
                    ("sqrt", [x]) => Ok(x.sqrt()),
                    ("abs", [x]) => Ok(x.abs()),
                    ("sin", [x]) => Ok(x.sin()),
                    ("cos", [x]) => Ok(x.cos()),
                    ("tan", [x]) => Ok(x.tan()),
                    ("ln", [x]) => Ok(x.ln()),
                    ("log" | "log10", [x]) => Ok(x.log10()),
                    ("log2", [x]) => Ok(x.log2()),
                    ("exp", [x]) => Ok(x.exp()),
                    ("floor", [x]) => Ok(x.floor()),
                    ("ceil", [x]) => Ok(x.ceil()),
                    ("round", [x]) => Ok(x.round()),
                    ("min", [a, b]) => Ok(a.min(*b)),
                    ("max", [a, b]) => Ok(a.max(*b)),
                    ("pow", [a, b]) => Ok(a.powf(*b)),
                    _ => Err(format!("unsupported function '{ident}'")),
                };
            }
            return match ident.as_str() {
                "pi" => Ok(std::f64::consts::PI),
                "e" => Ok(std::f64::consts::E),
                "tau" => Ok(std::f64::consts::TAU),
                _ => Err(format!("unknown identifier '{ident}'")),
            };
        }
        Err(format!("unexpected character '{}'", c as char))
    }
}

fn run_calculate(expression: &str) -> Value {
    let clean = expression
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-")
        .replace(',', "");
    let mut p = ExprParser::new(&clean);
    match p.parse_expr() {
        Ok(val) => {
            p.skip_ws();
            if p.pos != p.bytes.len() {
                return json!({ "expression": expression, "error": "unexpected trailing characters" });
            }
            if !val.is_finite() {
                return json!({ "expression": expression, "error": "non-finite result" });
            }
            let formatted = if (val - val.round()).abs() < 1e-11 && val.abs() < 1e15 {
                format!("{}", val.round() as i64)
            } else {
                format!("{:.6}", val)
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string()
            };
            json!({
                "expression": expression,
                "result": val,
                "formatted": formatted
            })
        }
        Err(e) => json!({ "expression": expression, "error": e }),
    }
}

fn run_system_status(state: &AppState) -> Value {
    let hw = state.ui.collect_hardware();
    let llm = state.get_llm();
    let gpus: Vec<Value> = hw
        .gpus
        .iter()
        .map(|g| {
            json!({
                "name": g.name,
                "vram_used_gb": ((g.vram_used_bytes as f64 / 1073741824.0) * 100.0).round() / 100.0,
                "vram_total_gb": ((g.vram_total_bytes as f64 / 1073741824.0) * 100.0).round() / 100.0,
                "gpu_util_pct": g.gpu_util_pct,
                "temp_c": g.temp_c,
                "power_w": g.power_w
            })
        })
        .collect();
    let mut local_models = Vec::new();
    if !llm.workers.is_empty() {
        local_models.push(llm.model_name.clone());
    }
    if let Some(w) = state.get_audio_worker() {
        local_models.push(w.model_id);
    }
    if let Some(w) = state.get_image_worker() {
        local_models.push(w.model_id.clone());
    }
    if let Some(w) = state.get_video_worker() {
        local_models.push(w.model_id);
    }
    if let Some(w) = state.get_mesh3d_worker() {
        local_models.push(w.model_id);
    }
    let fleet_snap = state.fleet.snapshot_json();
    let peers = fleet_snap
        .get("peers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let fleet_online = peers
        .iter()
        .filter(|p| p.get("online").and_then(|v| v.as_bool()).unwrap_or(false))
        .count()
        + 1;
    let fleet_total = peers.len() + 1;
    let peer_names: Vec<String> = peers
        .iter()
        .filter(|p| p.get("online").and_then(|v| v.as_bool()).unwrap_or(false))
        .map(|p| {
            let nm = p.get("name").and_then(|v| v.as_str()).unwrap_or("peer");
            let gpu = p.get("gpu_name").and_then(|v| v.as_str()).unwrap_or("");
            if gpu.is_empty() { nm.to_string() } else { format!("{nm} ({gpu})") }
        })
        .collect();
    json!({
        "engine": "RAD",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": hw.backend,
        "gpus": gpus,
        "llm_model": if llm.workers.is_empty() { Value::Null } else { json!(llm.model_name) },
        "llm_resident": state.ui.is_llm_resident(),
        "audio_model": state.get_audio_worker().map(|w| w.model_id),
        "audio_resident": state.ui.is_audio_resident(),
        "image_model": state.get_image_worker().map(|w| w.model_id.clone()),
        "video_model": state.get_video_worker().map(|w| w.model_id),
        "mesh3d_model": state.get_mesh3d_worker().map(|w| w.model_id),
        "loaded_models": local_models,
        "fleet_online": fleet_online,
        "fleet_total": fleet_total,
        "fleet_peers_online": peer_names
    })
}

fn run_web_search(query: &str) -> Value {
    let q = query.trim();
    if q.is_empty() {
        return json!({ "error": "empty query" });
    }
    let enc = url_encode(q);
    let mut results: Vec<Value> = Vec::new();
    let mut summary = String::new();
    let ddg_url = format!(
        "https://api.duckduckgo.com/?q={enc}&format=json&no_html=1&skip_disambig=1"
    );
    if let Ok(body) = curl_get(&ddg_url, 6) {
        if let Ok(v) = serde_json::from_str::<Value>(&body) {
            if let Some(abs) = v.get("AbstractText").and_then(|x| x.as_str()) {
                if !abs.trim().is_empty() {
                    summary = abs.trim().to_string();
                }
            }
            if summary.is_empty() {
                if let Some(ans) = v.get("Answer").and_then(|x| x.as_str()) {
                    if !ans.trim().is_empty() {
                        summary = ans.trim().to_string();
                    }
                }
            }
            if let Some(arr) = v.get("RelatedTopics").and_then(|x| x.as_array()) {
                for item in arr.iter().take(6) {
                    if let Some(txt) = item.get("Text").and_then(|x| x.as_str()) {
                        let url = item.get("FirstURL").and_then(|x| x.as_str()).unwrap_or("");
                        if !txt.trim().is_empty() {
                            results.push(json!({ "snippet": txt.trim(), "url": url }));
                        }
                    } else if let Some(topics) = item.get("Topics").and_then(|x| x.as_array()) {
                        for sub in topics.iter().take(2) {
                            if let Some(txt) = sub.get("Text").and_then(|x| x.as_str()) {
                                let url = sub.get("FirstURL").and_then(|x| x.as_str()).unwrap_or("");
                                if !txt.trim().is_empty() {
                                    results.push(json!({ "snippet": txt.trim(), "url": url }));
                                }
                            }
                        }
                    }
                    if results.len() >= 5 {
                        break;
                    }
                }
            }
        }
    }
    if summary.is_empty() && results.is_empty() {
        let wiki_url = format!(
            "https://en.wikipedia.org/w/api.php?action=opensearch&search={enc}&limit=4&namespace=0&format=json"
        );
        if let Ok(body) = curl_get(&wiki_url, 6) {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&body) {
                if arr.len() >= 4 {
                    let titles = arr[1].as_array();
                    let descs = arr[2].as_array();
                    let urls = arr[3].as_array();
                    if let Some(ts) = titles {
                        for i in 0..ts.len().min(4) {
                            let title = ts[i].as_str().unwrap_or("");
                            let desc = descs.and_then(|d| d.get(i)).and_then(|x| x.as_str()).unwrap_or("");
                            let url = urls.and_then(|u| u.get(i)).and_then(|x| x.as_str()).unwrap_or("");
                            if !title.is_empty() {
                                results.push(json!({
                                    "title": title,
                                    "snippet": if desc.is_empty() { title } else { desc },
                                    "url": url
                                }));
                            }
                        }
                    }
                }
            }
        }
    }
    json!({
        "query": q,
        "summary": summary,
        "results": results
    })
}

pub(crate) async fn execute_builtin_tool(
    state: Arc<AppState>,
    name: String,
    arguments: Value,
) -> Value {
    tokio::task::spawn_blocking(move || {
        let args_obj = match arguments {
            Value::String(ref s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
            other => other,
        };
        match name.trim() {
            "get_current_time" => {
                let tz = args_obj.get("timezone").and_then(|v| v.as_str());
                run_current_time(tz)
            }
            "get_weather" => {
                let loc = args_obj
                    .get("location")
                    .or_else(|| args_obj.get("city"))
                    .and_then(|v| v.as_str());
                run_weather(loc)
            }
            "calculate" => {
                let expr = args_obj
                    .get("expression")
                    .or_else(|| args_obj.get("expr"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                run_calculate(expr)
            }
            "get_system_status" => run_system_status(&state),
            "web_search" => {
                let q = args_obj
                    .get("query")
                    .or_else(|| args_obj.get("q"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                run_web_search(q)
            }
            other => json!({ "error": format!("unknown tool '{other}'") }),
        }
    })
    .await
    .unwrap_or_else(|e| json!({ "error": format!("tool task failed: {e}") }))
}
