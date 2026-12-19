//! Paths, settings.json, model specs and the SHA-256 checked model downloader.

use once_cell::sync::Lazy;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const APP_VERSION: &str = "1.4";
pub const IMG_EXT: [&str; 5] = [".png", ".jpg", ".jpeg", ".webp", ".bmp"];
pub const MAX_CBZ_ENTRIES: usize = 3000;
pub const MAX_CBZ_ENTRY_BYTES: u64 = 150 * 1024 * 1024;
pub const MAX_UPLOAD_BYTES: usize = 60 * 1024 * 1024;
pub const MAX_CBZ_BYTES: usize = 250 * 1024 * 1024;
pub const MAX_PAGES: usize = 5000;
pub const MAX_CBZ_TOTAL_BYTES: u64 = 1024 * 1024 * 1024;
/// Decoded pages (plus their flat-fill copies) kept in RAM.
pub const DECODED_CACHE_BYTES: usize = 768 * 1024 * 1024;
pub const DECODED_MIN_PAGES: usize = 4;

/// Settings that change what a scan produces (existing scans are thrown away).
pub const SCAN_KEYS: [&str; 13] = [
    "ocr_detector", "ocr_recognizer", "ocr_word_refine", "ocr_clean_text", "ocr_autocorrect",
    "ocr_min_score", "ysgyolo_path", "vlm_base_url", "vlm_model", "stitch_seams",
    "det_conf_thresh", "inpaint_flat_thresh", "det_include_sfx",
];
/// Settings that change which models are loaded (sessions are released).
pub const MODEL_KEYS: [&str; 5] = ["ocr_detector", "ocr_recognizer", "ocr_device", "ysgyolo_path", "inpaint_engine"];

pub struct Paths {
    pub app_dir: PathBuf,
    pub out_dir: PathBuf,
    pub font_dir: PathBuf,
    pub models_dir: PathBuf,
    pub settings_path: PathBuf,
}

pub static PATHS: Lazy<Paths> = Lazy::new(|| {
    let app_dir = match std::env::var_os("GLYPHTOON_HOME") {
        Some(p) => PathBuf::from(p),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    Paths {
        out_dir: app_dir.join("output"),
        font_dir: app_dir.join("fonts"),
        models_dir: app_dir.join("models"),
        settings_path: app_dir.join("settings.json"),
        app_dir,
    }
});

pub type Settings = Map<String, Value>;

pub fn default_settings() -> Settings {
    let v = json!({
        "ocr_detector": "rapidocr",
        "ocr_recognizer": "rapidocr_v4",
        "ocr_device": "auto",
        "ocr_word_refine": true,
        "ocr_clean_text": true,
        "ocr_autocorrect": false,
        "ocr_min_score": 0.45,
        "ysgyolo_path": "",
        "vlm_base_url": "http://127.0.0.1:11434/v1",
        "vlm_model": "qwen2.5vl:7b",
        "vlm_api_key": "",
        "default_fmt": "png",
        "stitch_seams": true,
        "translate_provider": "gemini",
        "translate_base_url": "http://127.0.0.1:11434/v1",
        "translate_model": "",
        "translate_api_key": "",
        "translate_source_lang": "ko",
        "translate_target_lang": "en",
        "translate_style": "all_caps_comic",
        "translate_glossary": "",
        "translate_context_lines": 6,
        "translate_rpm_limit": 10,
        "inpaint_engine": "auto_hybrid",
        "inpaint_clean_mode": "auto",
        "inpaint_mask_dilate": 5,
        "inpaint_feather": 3,
        "inpaint_crop_pad": 64,
        "inpaint_size": 512,
        "inpaint_strength": 1.0,
        "inpaint_flat_thresh": 0.85,
        "det_conf_thresh": 0.25,
        "det_mask_thresh": 0.25,
        "det_include_sfx": false
    });
    match v {
        Value::Object(m) => m,
        _ => unreachable!(),
    }
}

static SETTINGS: Lazy<Mutex<Option<Settings>>> = Lazy::new(|| Mutex::new(None));

pub fn load_app_settings() -> Settings {
    let mut guard = SETTINGS.lock();
    if guard.is_none() {
        let mut cfg = default_settings();
        if let Ok(text) = fs::read_to_string(&PATHS.settings_path) {
            if let Ok(Value::Object(saved)) = serde_json::from_str::<Value>(&text) {
                for k in default_settings().keys() {
                    if let Some(v) = saved.get(k) {
                        cfg.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        *guard = Some(cfg);
    }
    guard.clone().unwrap()
}

/// Typed readers so call sites stay short.
pub trait Cfg {
    fn s(&self, k: &str) -> String;
    fn f(&self, k: &str) -> f64;
    fn i(&self, k: &str) -> i64;
    fn b(&self, k: &str) -> bool;
}
impl Cfg for Settings {
    fn s(&self, k: &str) -> String {
        match self.get(k) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(v) => v.to_string(),
        }
    }
    fn f(&self, k: &str) -> f64 {
        match self.get(k) {
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
            Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
            _ => 0.0,
        }
    }
    fn i(&self, k: &str) -> i64 {
        self.f(k).round() as i64
    }
    fn b(&self, k: &str) -> bool {
        match self.get(k) {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
            _ => false,
        }
    }
}

/// Settings safe for the browser: raw API keys are never echoed.
pub fn public_settings(cfg: &Settings) -> Value {
    let mut out = cfg.clone();
    let provider = {
        let p = cfg.s("translate_provider").to_lowercase();
        if p.is_empty() { "gemini".to_string() } else { p }
    };
    for key in ["vlm_api_key", "translate_api_key"] {
        let saved = cfg.s(key).trim().to_string();
        let env_var = if key == "vlm_api_key" {
            "GLYPHT_VLM_API_KEY"
        } else if provider == "gemini" {
            "GEMINI_API_KEY"
        } else {
            "GLYPHT_TRANSLATE_API_KEY"
        };
        let env_set = std::env::var(env_var).map(|v| !v.trim().is_empty()).unwrap_or(false);
        out.insert(key.to_string(), json!(""));
        out.insert(format!("{key}_set"), json!(!saved.is_empty()));
        out.insert(format!("{key}_env"), json!(env_set));
    }
    Value::Object(out)
}

fn clamp_f(v: &Value, lo: f64, hi: f64) -> Option<f64> {
    let x = match v {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse().ok()?,
        _ => return None,
    };
    Some(x.max(lo).min(hi))
}

/// Apply a settings update from the browser. Returns the new settings.
pub fn save_app_settings(updates: &Value) -> Settings {
    let _ = load_app_settings();
    let mut guard = SETTINGS.lock();
    let mut cur = guard.clone().unwrap_or_else(default_settings);
    let defaults = default_settings();
    let upd = updates.as_object().cloned().unwrap_or_default();
    if upd.get("vlm_api_key_clear").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false) {
        cur.insert("vlm_api_key".into(), json!(""));
    }
    if upd.get("translate_api_key_clear").map(|v| v.as_bool().unwrap_or(false)).unwrap_or(false) {
        cur.insert("translate_api_key".into(), json!(""));
    }
    for (k, v) in &upd {
        if !defaults.contains_key(k) {
            continue;
        }
        match k.as_str() {
            "vlm_api_key" | "translate_api_key" => {
                let val = match v {
                    Value::String(s) => s.trim().to_string(),
                    other => other.to_string(),
                };
                if !val.is_empty() {
                    cur.insert(k.clone(), json!(val));
                }
            }
            "ocr_word_refine" | "ocr_clean_text" | "ocr_autocorrect" | "stitch_seams" | "det_include_sfx" => {
                let b = match v {
                    Value::String(s) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
                    Value::Bool(b) => *b,
                    Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
                    _ => false,
                };
                cur.insert(k.clone(), json!(b));
            }
            "ocr_min_score" | "det_conf_thresh" | "det_mask_thresh" => {
                if let Some(x) = clamp_f(v, 0.05, 0.95) {
                    cur.insert(k.clone(), json!(x));
                }
            }
            "inpaint_strength" => {
                if let Some(x) = clamp_f(v, 0.0, 1.0) {
                    cur.insert(k.clone(), json!(x));
                }
            }
            "inpaint_flat_thresh" => {
                if let Some(x) = clamp_f(v, 0.1, 1.0) {
                    cur.insert(k.clone(), json!(x));
                }
            }
            "inpaint_mask_dilate" | "inpaint_feather" => {
                if let Some(x) = clamp_f(v, 0.0, 32.0) {
                    cur.insert(k.clone(), json!(x as i64));
                }
            }
            "inpaint_crop_pad" => {
                if let Some(x) = clamp_f(v, 0.0, 256.0) {
                    cur.insert(k.clone(), json!(x as i64));
                }
            }
            "inpaint_size" => {
                if let Some(x) = clamp_f(v, 128.0, 1024.0) {
                    cur.insert(k.clone(), json!(x as i64));
                }
            }
            "translate_context_lines" => {
                if let Some(x) = clamp_f(v, 0.0, 50.0) {
                    cur.insert(k.clone(), json!(x as i64));
                }
            }
            "translate_rpm_limit" => {
                if let Some(x) = clamp_f(v, 0.0, 120.0) {
                    cur.insert(k.clone(), json!(x as i64));
                }
            }
            "default_fmt" => {
                let s = match v {
                    Value::String(s) => s.trim().to_lowercase(),
                    _ => String::new(),
                };
                if matches!(s.as_str(), "png" | "jpg" | "webp") {
                    cur.insert(k.clone(), json!(s));
                }
            }
            _ => {
                let s = match v {
                    Value::String(s) => s.trim().to_string(),
                    other => other.to_string(),
                };
                cur.insert(k.clone(), json!(s));
            }
        }
    }
    if let Some(dir) = PATHS.settings_path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    if let Ok(text) = serde_json::to_string_pretty(&Value::Object(cur.clone())) {
        let _ = fs::write(&PATHS.settings_path, text);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&PATHS.settings_path, fs::Permissions::from_mode(0o600));
        }
    }
    *guard = Some(cur.clone());
    cur
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

pub struct ModelSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub size_hint: &'static str,
    /// (file name, url, sha256 or "")
    pub files: &'static [(&'static str, &'static str, &'static str)],
    /// When set, the files are pulled out of this wheel (a zip) instead of downloaded one by one.
    pub wheel: Option<WheelSpec>,
}

pub struct WheelSpec {
    pub url: &'static str,
    pub sha256: &'static str,
    /// (path inside the wheel, file name to write)
    pub members: &'static [(&'static str, &'static str)],
}

pub const MODEL_SPECS: &[ModelSpec] = &[
    ModelSpec {
        key: "rapidocr",
        label: "RapidOCR PP-OCRv3 (detector + recognizer + angle classifier, ONNX)",
        size_hint: "~14 MB",
        files: &[],
        wheel: Some(WheelSpec {
            url: "https://files.pythonhosted.org/packages/6d/e7/60c67d9ab8113865a33a09fc05beed13177fbaf1116c734d64afa1dd3e39/rapidocr_onnxruntime-1.2.6-py3-none-any.whl",
            sha256: "",
            members: &[
                ("rapidocr_onnxruntime/models/ch_PP-OCRv3_det_infer.onnx", "det.onnx"),
                ("rapidocr_onnxruntime/models/ch_PP-OCRv3_rec_infer.onnx", "rec.onnx"),
                ("rapidocr_onnxruntime/models/ch_ppocr_mobile_v2.0_cls_infer.onnx", "cls.onnx"),
            ],
        }),
    },
    ModelSpec {
        key: "ppocr_v5_en",
        label: "English PP-OCRv5 (ONNX)",
        size_hint: "~8 MB",
        files: &[
            ("rec.onnx", "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx",
             "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"),
            ("dict.txt", "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt",
             "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"),
        ],
        wheel: None,
    },
    ModelSpec {
        key: "ppocr_v5_ko",
        label: "Korean PP-OCRv5 (ONNX)",
        size_hint: "~13 MB",
        files: &[
            ("rec.onnx", "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/rec.onnx",
             "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa"),
            ("dict.txt", "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/korean/dict.txt",
             "a88071c68c01707489baa79ebe0405b7beb5cca229f4fc94cc3ef992328802d7"),
        ],
        wheel: None,
    },
    ModelSpec {
        key: "ctd",
        label: "Comic-Text-Detector (ONNX)",
        size_hint: "~90 MB",
        files: &[(
            "comictextdetector.pt.onnx",
            "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
            "1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f",
        )],
        wheel: None,
    },
    ModelSpec {
        key: "lama_onnx",
        label: "LaMa ONNX neural inpainter",
        size_hint: "~208 MB",
        files: &[(
            "lama_fp32.onnx",
            "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
            "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        )],
        wheel: None,
    },
    ModelSpec {
        key: "migan_onnx",
        label: "MI-GAN ONNX fast inpainter",
        size_hint: "~28 MB",
        files: &[(
            "migan_pipeline_v2.onnx",
            "https://huggingface.co/andraniksargsyan/migan/resolve/main/migan_pipeline_v2.onnx",
            "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
        )],
        wheel: None,
    },
];

pub fn model_spec(key: &str) -> Option<&'static ModelSpec> {
    MODEL_SPECS.iter().find(|s| s.key == key)
}

pub fn model_file_path(key: &str, file: &str) -> PathBuf {
    PATHS.models_dir.join(key).join(file)
}

fn spec_file_names(spec: &ModelSpec) -> Vec<&'static str> {
    match &spec.wheel {
        Some(w) => w.members.iter().map(|m| m.1).collect(),
        None => spec.files.iter().map(|f| f.0).collect(),
    }
}

pub fn is_model_ready(key: &str) -> bool {
    let Some(spec) = model_spec(key) else { return false };
    spec_file_names(spec).iter().all(|f| {
        fs::metadata(model_file_path(key, f)).map(|m| m.len() > 0).unwrap_or(false)
    })
}

pub fn find_ysgyolo_model(cfg: &Settings) -> Option<PathBuf> {
    let p = cfg.s("ysgyolo_path");
    let p = p.trim();
    if !p.is_empty() && Path::new(p).is_file() {
        return Some(PathBuf::from(p));
    }
    let d = PATHS.models_dir.join("ysgyolo");
    let mut names: Vec<_> = fs::read_dir(&d).ok()?.flatten().map(|e| e.path()).collect();
    names.sort();
    names.into_iter().find(|p| p.extension().map(|e| e.eq_ignore_ascii_case("onnx")).unwrap_or(false))
}

pub fn get_models_status(cfg: &Settings) -> Value {
    let mut out = Map::new();
    for spec in MODEL_SPECS {
        let ready = is_model_ready(spec.key);
        let total: u64 = if ready {
            spec_file_names(spec)
                .iter()
                .map(|f| fs::metadata(model_file_path(spec.key, f)).map(|m| m.len()).unwrap_or(0))
                .sum()
        } else {
            0
        };
        out.insert(
            spec.key.to_string(),
            json!({
                "label": spec.label,
                "ready": ready,
                "size_mb": if ready { json!(((total as f64 / 1048576.0) * 10.0).round() / 10.0) } else { Value::Null },
                "size_hint": spec.size_hint,
                "downloadable": true,
            }),
        );
    }
    let ysg = find_ysgyolo_model(cfg);
    out.insert(
        "ysgyolo".into(),
        json!({
            "label": "YSGYolo Bubble Detector (ONNX)",
            "ready": ysg.is_some(),
            "path": ysg.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
            "downloadable": false,
        }),
    );
    out.insert(
        "manga_ocr".into(),
        json!({"label": "Manga-OCR (Japanese)", "ready": false, "downloadable": false}),
    );
    // The browser keys the default recognizer by this name; it is ready when RapidOCR's models are.
    let rapid = out.get("rapidocr").cloned().unwrap_or(Value::Null);
    out.insert("rapidocr_v4".into(), rapid);
    Value::Object(out)
}

pub fn file_sha256(path: &Path) -> std::io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn download_to(url: &str, dst: &Path, expected: &str) -> Result<(), String> {
    let tmp = dst.with_extension("part");
    let agent = ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(300)).build();
    let resp = agent.get(url).set("User-Agent", "GlyphToon/1.0").call().map_err(|e| format!("Download failed: {e}"))?;
    let mut reader = resp.into_reader();
    let mut h = Sha256::new();
    let result = (|| -> Result<(), String> {
        let mut f = fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
            f.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        }
        let digest = hex(&h.clone().finalize());
        if !expected.is_empty() && digest != expected.to_lowercase() {
            return Err(format!(
                "Checksum mismatch for {} (expected {}…, got {}…). Download rejected.",
                dst.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
                &expected[..12.min(expected.len())],
                &digest[..12]
            ));
        }
        fs::rename(&tmp, dst).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub fn download_model(key: &str, cfg: &Settings) -> Result<Value, String> {
    let spec = model_spec(key).ok_or_else(|| format!("Unknown downloadable model: {key}"))?;
    let dir = PATHS.models_dir.join(key);
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if let Some(w) = &spec.wheel {
        if !is_model_ready(key) {
            let wheel_path = dir.join("download.whl");
            download_to(w.url, &wheel_path, w.sha256)?;
            let file = fs::File::open(&wheel_path).map_err(|e| e.to_string())?;
            let mut zf = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
            for (member, name) in w.members {
                let mut entry = zf.by_name(member).map_err(|e| format!("{member}: {e}"))?;
                let mut data = Vec::new();
                entry.read_to_end(&mut data).map_err(|e| e.to_string())?;
                fs::write(dir.join(name), data).map_err(|e| e.to_string())?;
            }
            let _ = fs::remove_file(&wheel_path);
        }
    } else {
        for (name, url, sha) in spec.files {
            let dst = dir.join(name);
            if let Ok(m) = fs::metadata(&dst) {
                if m.len() > 0 && (sha.is_empty() || file_sha256(&dst).map(|d| d == sha.to_lowercase()).unwrap_or(false)) {
                    continue;
                }
            }
            download_to(url, &dst, sha)?;
        }
    }
    Ok(get_models_status(cfg))
}
