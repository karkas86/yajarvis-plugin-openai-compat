use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

#[derive(Clone, Debug)]
struct Config {
    base_url: String,
    api_key: String,
    model: String,
    temperature: f64,
    max_tokens: u64,
    timeout_sec: u64,
    system_prompt: String,
}

impl Config {
    fn from_settings(s: &Map<String, Value>) -> Self {
        let base_url = s
            .get("base_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_string();
        let api_key = s
            .get("api_key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let model = s
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let temperature = s
            .get("temperature")
            .and_then(Value::as_f64)
            .unwrap_or(0.7)
            .clamp(0.0, 2.0);
        let max_tokens = s
            .get("max_tokens")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
            .unwrap_or(1024)
            .clamp(64, 8192);
        let timeout_sec = s
            .get("timeout_sec")
            .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)))
            .unwrap_or(25)
            .clamp(5, 28);
        let system_prompt = s
            .get("system_prompt")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        Self {
            base_url,
            api_key,
            model,
            temperature,
            max_tokens,
            timeout_sec,
            system_prompt,
        }
    }

    fn chat_url(&self) -> String {
        if self.base_url.ends_with("/chat/completions") {
            self.base_url.clone()
        } else {
            format!("{}/chat/completions", self.base_url)
        }
    }

    fn models_url(&self) -> String {
        let base = self
            .base_url
            .strip_suffix("/chat/completions")
            .unwrap_or(&self.base_url);
        format!("{base}/models")
    }
}

struct OpenAiCompatPlugin {
    cfg: Arc<RwLock<Config>>,
    selected_model: Arc<RwLock<String>>,
    data_dir: PathBuf,
    client: reqwest::Client,
}

impl OpenAiCompatPlugin {
    fn new(settings: &Map<String, Value>) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(28))
            .user_agent("yajarvis-openai-compat/1.1.2")
            .build()
            .map_err(|e| format!("HTTP client init failed: {e}"))?;
        let data_dir = PathBuf::from("data");
        let _ = std::fs::create_dir_all(&data_dir);
        let saved_model = std::fs::read_to_string(data_dir.join("selected_model.txt"))
            .unwrap_or_default()
            .trim()
            .to_string();
        Ok(Self {
            cfg: Arc::new(RwLock::new(Config::from_settings(settings))),
            selected_model: Arc::new(RwLock::new(saved_model)),
            data_dir,
            client,
        })
    }

    fn read_cfg(&self) -> Config {
        self.cfg
            .read()
            .map(|c| c.clone())
            .unwrap_or_else(|_| Config::from_settings(&Map::new()))
    }

    fn read_selected_model(&self) -> String {
        self.selected_model
            .read()
            .map(|s| s.clone())
            .unwrap_or_default()
    }
}

fn save_models_cache(data_dir: &PathBuf, models: &[String]) {
    let _ = std::fs::create_dir_all(data_dir);
    if let Ok(raw) = serde_json::to_string_pretty(models) {
        let _ = std::fs::write(data_dir.join("models.json"), raw);
    }
}

fn save_selected_model(data_dir: &PathBuf, model: &str) {
    let _ = std::fs::create_dir_all(data_dir);
    let _ = std::fs::write(data_dir.join("selected_model.txt"), model.trim());
}

fn normalize_tools(tools: Option<&Value>) -> Vec<Value> {
    let Some(arr) = tools.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            if let Some(f) = t.get("function").filter(|v| v.is_object()) {
                return Some(json!({ "type": "function", "function": f }));
            }
            let name = t.get("name").and_then(Value::as_str)?;
            let description = t.get("description").and_then(Value::as_str).unwrap_or("");
            let parameters = t
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters
                }
            }))
        })
        .collect()
}

fn normalize_messages(raw: Option<&Value>, system_prompt: &str) -> Vec<Value> {
    let mut out = Vec::new();
    if !system_prompt.is_empty() {
        out.push(json!({ "role": "system", "content": system_prompt }));
    }
    let Some(arr) = raw.and_then(Value::as_array) else {
        return out;
    };
    for m in arr {
        if m.is_object() {
            out.push(m.clone());
        }
    }
    out
}

fn extract_response(body: &Value) -> Result<Value, String> {
    if let Some(err) = body.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Err(format!("API error: {msg}"));
    }
    let msg = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .ok_or_else(|| "API returned empty choices".to_string())?;

    let text = match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };

    let tool_calls: Vec<Value> = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .enumerate()
                .filter_map(|(i, tc)| {
                    let func = tc.get("function")?;
                    let name = func.get("name").and_then(Value::as_str)?.trim();
                    if name.is_empty() {
                        return None;
                    }
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{i}"));
                    // Ядро YaJarvis ждёт СТРОКУ с JSON-объектом, а не объект.
                    let arguments = match func.get("arguments") {
                        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
                        Some(v @ Value::Object(_)) => v.to_string(),
                        _ => "{}".to_string(),
                    };
                    Some(json!({ "id": id, "name": name, "arguments": arguments }))
                })
                .collect()
        })
        .unwrap_or_default();

    let mut out = json!({ "text": text });
    if !tool_calls.is_empty() {
        out["tool_calls"] = Value::Array(tool_calls);
        // DeepSeek в режиме рассуждений требует вернуть это поле на следующем шаге.
        if let Some(r) = msg.get("reasoning_content").and_then(Value::as_str) {
            out["reasoning_content"] = json!(r);
        }
    }
    Ok(out)
}

async fn fetch_models(
    client: &reqwest::Client,
    cfg: &Config,
    data_dir: &PathBuf,
) -> Result<Vec<String>, String> {
    if cfg.base_url.is_empty() {
        return Err("Не задан Base URL в настройках плагина.".into());
    }
    let mut req = client
        .get(cfg.models_url())
        .timeout(Duration::from_secs(cfg.timeout_sec.min(18)));
    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Ошибка сети: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Ошибка чтения ответа: {e}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(240).collect();
        return Err(format!("HTTP {status}: {snippet}"));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Некорректный JSON от /models: {e}"))?;
    let mut models: Vec<String> = body
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(Value::as_str).map(str::to_string))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    models.sort();
    models.dedup();
    if !models.is_empty() {
        save_models_cache(data_dir, &models);
    }
    Ok(models)
}

async fn handle_chat(
    client: &reqwest::Client,
    cfg: &Config,
    selected_model: &str,
    params: &Value,
) -> Result<Value, String> {
    if cfg.base_url.is_empty() {
        return Err("Не задан Base URL в настройках плагина openai-compat.".into());
    }
    let model = params
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let s = selected_model.trim();
            if s.is_empty() { None } else { Some(s) }
        })
        .unwrap_or(cfg.model.as_str());
    if model.is_empty() {
        return Err(
            "Не выбрана модель. Укажите её в настройках или в профиле ассистента."
                .into(),
        );
    }

    let messages = normalize_messages(params.get("messages"), &cfg.system_prompt);
    let mut payload = json!({
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "stream": false
    });

    if cfg.base_url.contains("api.deepseek.com") {
        payload["thinking"] = json!({ "type": "disabled" });
    }

    let tools = normalize_tools(params.get("tools"));
    if !tools.is_empty() {
        payload["tools"] = Value::Array(tools);
        payload["tool_choice"] = json!("auto");
    }

    let mut req = client
        .post(cfg.chat_url())
        .timeout(Duration::from_secs(cfg.timeout_sec))
        .json(&payload);
    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Ошибка запроса к LLM: {e}"))?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("Ошибка чтения ответа LLM: {e}"))?;
    if !status.is_success() {
        let snippet: String = text.chars().take(300).collect();
        return Err(format!("HTTP {status} от LLM: {snippet}"));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Некорректный JSON от LLM: {e}"))?;
    extract_response(&body)
}

impl Plugin for OpenAiCompatPlugin {
    fn configure(&self, settings: Map<String, Value>) {
        if let Ok(mut guard) = self.cfg.write() {
            *guard = Config::from_settings(&settings);
        }
    }

    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_owned();
        let cfg = self.read_cfg();
        let selected_arc = self.selected_model.clone();
        let selected = self.read_selected_model();
        let data_dir = self.data_dir.clone();
        let client = self.client.clone();

        Box::pin(async move {
            match method.as_str() {
                "llm.chat" => handle_chat(&client, &cfg, &selected, &params).await,
                "panel.action" => {
                    let action = params.get("action").and_then(Value::as_str).unwrap_or("");
                    let step = params.get("step").and_then(Value::as_str).unwrap_or("");
                    let value = params.get("value").and_then(Value::as_str).unwrap_or("").trim();
                    match action {
                        "check-connection" => match fetch_models(&client, &cfg, &data_dir).await {
                            Ok(models) => {
                                let active = if !selected.is_empty() {
                                    selected.as_str()
                                } else {
                                    cfg.model.as_str()
                                };
                                let preview = if models.is_empty() {
                                    "список моделей пуст".to_string()
                                } else {
                                    let sample: Vec<&str> =
                                        models.iter().take(5).map(String::as_str).collect();
                                    format!("{} шт. ({})", models.len(), sample.join(", "))
                                };
                                Ok(json!({
                                    "message": format!("Подключение успешно! Активная модель: {}. Доступно: {preview}", if active.is_empty() { "не выбрана" } else { active })
                                }))
                            }
                            Err(e) => Err(e),
                        },
                        "refresh-models" => {
                            if step == "pick_model" && !value.is_empty() {
                                if let Ok(mut guard) = selected_arc.write() {
                                    *guard = value.to_string();
                                }
                                save_selected_model(&data_dir, value);
                                return Ok(json!({
                                    "message": format!("Модель сохранена и выбрана: {value}")
                                }));
                            }
                            match fetch_models(&client, &cfg, &data_dir).await {
                                Ok(models) if models.is_empty() => {
                                    Ok(json!({ "message": "Сервер не вернул ни одной модели." }))
                                }
                                Ok(models) => Ok(json!({
                                    "prompt": {
                                        "step": "pick_model",
                                        "type": "select",
                                        "label": format!("Выберите модель (доступно: {} шт.)", models.len()),
                                        "options": models
                                    }
                                })),
                                Err(e) => Err(e),
                            }
                        }
                        "list-models" => match fetch_models(&client, &cfg, &data_dir).await {
                            Ok(models) => {
                                if models.is_empty() {
                                    Ok(json!({ "message": "Сервер не вернул список моделей." }))
                                } else {
                                    let shown: Vec<&str> =
                                        models.iter().take(25).map(String::as_str).collect();
                                    let suffix = if models.len() > 25 {
                                        format!(" … и ещё {}", models.len() - 25)
                                    } else {
                                        String::new()
                                    };
                                    Ok(json!({
                                        "message": format!("Доступные модели ({}): {}{}", models.len(), shown.join(", "), suffix)
                                    }))
                                }
                            }
                            Err(e) => Err(e),
                        },
                        _ => Err(format!("Неизвестное действие: {action}")),
                    }
                }
                _ => Ok(Value::Null),
            }
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> std::io::Result<()> {
    process::serve(|init| Ok(Box::new(OpenAiCompatPlugin::new(&init.settings)?))).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_arguments_are_a_json_object_string() {
        for raw in [json!("{\"query\":\"Noize MC\"}"), json!({"query":"Noize MC"}), json!(""), Value::Null] {
            let body = json!({"choices":[{"message":{"content":null,"tool_calls":[
                {"id":"a","type":"function","function":{"name":"play_music","arguments":raw}}]}}]});
            let out = extract_response(&body).unwrap();
            let args = out["tool_calls"][0]["arguments"].as_str().expect("must be a string");
            assert!(serde_json::from_str::<Value>(args).unwrap().is_object());
        }
    }
}
