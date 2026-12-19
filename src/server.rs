//! HTTP API compatible with the Python GlyphToon server, so the bundled web UI works unchanged.

use crate::config::*;
use crate::maskedit;
use crate::model::{Block, Page};
use crate::ocr;
use crate::render::{self, list_fonts};
use crate::sfx;
use crate::translate as tr;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Router;
use image::{imageops, RgbImage};
use once_cell::sync::Lazy;
use parking_lot::Mutex;
use percent_encoding::percent_decode_str;
use rand::Rng;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Cursor, Write};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

static INDEX_HTML: &[u8] = include_bytes!("../web/index.html");
static STYLE_CSS: &[u8] = include_bytes!("../web/style.css");
static APP_JS: &[u8] = include_bytes!("../web/app.js");

pub struct Book {
    name: String,
    comicinfo: Option<Vec<u8>>,
}

pub struct App {
    pub port: u16,
    pages: Mutex<HashMap<String, Arc<Page>>>,
    books: Mutex<HashMap<String, Book>>,
    thumbs: Mutex<HashMap<(String, u32), Arc<Vec<u8>>>>,
}

impl App {
    pub fn new(port: u16) -> Arc<App> {
        Arc::new(App { port, pages: Mutex::new(HashMap::new()), books: Mutex::new(HashMap::new()), thumbs: Mutex::new(HashMap::new()) })
    }
    fn page(&self, id: &str) -> Option<Arc<Page>> {
        self.pages.lock().get(id).cloned()
    }
}

// ---------------------------------------------------------------------------------------------
// Request / response plumbing
// ---------------------------------------------------------------------------------------------

pub struct Out {
    code: u16,
    ctype: String,
    body: Vec<u8>,
    headers: Vec<(String, String)>,
}

impl IntoResponse for Out {
    fn into_response(self) -> Response {
        let mut r = Response::new(axum::body::Body::from(self.body));
        *r.status_mut() = StatusCode::from_u16(self.code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let h = r.headers_mut();
        if let Ok(v) = self.ctype.parse() {
            h.insert("Content-Type", v);
        }
        if !self.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("cache-control")) {
            h.insert("Cache-Control", "no-store".parse().unwrap());
        }
        for (k, v) in self.headers {
            if let (Ok(k), Ok(v)) = (axum::http::HeaderName::from_bytes(k.as_bytes()), v.parse()) {
                h.insert(k, v);
            }
        }
        r
    }
}

fn json_out(v: Value) -> Out {
    Out { code: 200, ctype: "application/json".into(), body: v.to_string().into_bytes(), headers: vec![] }
}
fn bytes_out(code: u16, body: Vec<u8>, ctype: &str, headers: Vec<(String, String)>) -> Out {
    Out { code, ctype: ctype.into(), body, headers }
}
fn fail(code: u16, msg: impl ToString) -> Out {
    Out { code, ctype: "application/json".into(), body: json!({"error": msg.to_string()}).to_string().into_bytes(), headers: vec![] }
}
fn bad(msg: impl ToString) -> Out {
    fail(400, msg)
}

type R = Result<Out, Out>;

struct Req {
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
}

impl Req {
    fn parts(&self) -> Vec<String> {
        self.uri.path().split('/').filter(|p| !p.is_empty()).map(|s| s.to_string()).collect()
    }
    fn query(&self, key: &str) -> Option<String> {
        self.uri.query()?.split('&').find_map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (k == key).then(|| percent_decode_str(&v.replace('+', " ")).decode_utf8_lossy().to_string())
        })
    }
    fn header(&self, k: &str) -> String {
        self.headers.get(k).and_then(|v| v.to_str().ok()).unwrap_or("").trim().to_string()
    }
    fn json(&self) -> Result<Value, Out> {
        if self.body.is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_slice(&self.body).map_err(|e| bad(format!("Bad JSON: {e}")))
    }
    fn limited(&self, limit: usize) -> Result<&Bytes, Out> {
        if self.body.len() > limit {
            return Err(bad(format!("That file is too large (max {} MB).", limit / (1024 * 1024))));
        }
        Ok(&self.body)
    }
}

/// Block DNS-rebinding and cross-site requests from other web pages.
fn is_local_request(req: &Req, port: u16, mutating: bool) -> bool {
    let allowed = |h: &str| matches!(h.to_lowercase().as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]");
    let host_of = |u: &str| -> Option<(String, Option<u16>)> {
        let rest = u.split("://").nth(1).unwrap_or(u);
        let auth = rest.split('/').next().unwrap_or("");
        if let Some(r) = auth.strip_prefix('[') {
            let (h, tail) = r.split_once(']')?;
            return Some((format!("[{h}]"), tail.strip_prefix(':').and_then(|p| p.parse().ok())));
        }
        match auth.rsplit_once(':') {
            Some((h, p)) => Some((h.to_string(), p.parse().ok())),
            None => Some((auth.to_string(), None)),
        }
    };
    let host = req.header("host");
    if host.is_empty() || !host_of(&host).map(|(h, _)| allowed(&h)).unwrap_or(false) {
        return false;
    }
    let sfs = req.header("sec-fetch-site").to_lowercase();
    if !sfs.is_empty() && sfs != "same-origin" && sfs != "none" {
        if mutating || req.uri.path().starts_with("/api/") {
            return false;
        }
        if req.header("sec-fetch-mode").to_lowercase() != "navigate" {
            return false;
        }
    }
    let default_port = |u: &str| if u.starts_with("https") { 443 } else { 80 };
    let origin = req.header("origin");
    if !origin.is_empty() {
        if origin.eq_ignore_ascii_case("null") || !(origin.starts_with("http://") || origin.starts_with("https://")) {
            return false;
        }
        match host_of(&origin) {
            Some((h, p)) if allowed(&h) && p.unwrap_or(default_port(&origin)) == port => {}
            _ => return false,
        }
    } else if mutating {
        let r = req.header("referer");
        if !r.is_empty() {
            if !(r.starts_with("http://") || r.starts_with("https://")) {
                return false;
            }
            match host_of(&r) {
                Some((h, p)) if allowed(&h) && p.unwrap_or(default_port(&r)) == port => {}
                _ => return false,
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

fn safe_stem(name: &str) -> String {
    let base = Path::new(name).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let stem = Path::new(&base).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let s: String = stem.chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | ' ') { c } else { '_' }).take(100).collect();
    if s.is_empty() { "page".into() } else { s }
}

fn safe_title(t: &str) -> String {
    let s: String = t.chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | ' ') { c } else { '_' }).take(100).collect();
    let s = s.trim_matches(|c| c == ' ' || c == '.').to_string();
    if s.is_empty() { "pages".into() } else { s }
}

fn content_disposition(filename: &str) -> String {
    let ascii: String = filename.chars().map(|c| if (' '..='~').contains(&c) && c != '"' && c != '\\' { c } else { '_' }).collect();
    format!("attachment; filename=\"{ascii}\"; filename*=UTF-8''{}", percent_encoding::utf8_percent_encode(filename, percent_encoding::NON_ALPHANUMERIC))
}

fn unique_path(path: &Path) -> std::path::PathBuf {
    if !path.exists() {
        return path.to_path_buf();
    }
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let ext = path.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    for i in 2..10000 {
        let cand = path.with_file_name(format!("{stem}_{i}{ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    path.to_path_buf()
}

fn natural_key(s: &str) -> Vec<(u64, String)> {
    let mut out = Vec::new();
    let (mut num, mut txt) = (String::new(), String::new());
    let flush = |num: &mut String, txt: &mut String, out: &mut Vec<(u64, String)>| {
        if !num.is_empty() {
            out.push((num.parse().unwrap_or(0), String::new()));
            num.clear();
        }
        if !txt.is_empty() {
            out.push((0, txt.to_lowercase()));
            txt.clear();
        }
    };
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !txt.is_empty() {
                flush(&mut num, &mut txt, &mut out);
            }
            num.push(c);
        } else {
            if !num.is_empty() {
                flush(&mut num, &mut txt, &mut out);
            }
            txt.push(c);
        }
    }
    flush(&mut num, &mut txt, &mut out);
    out
}

fn rand_id(n: usize) -> String {
    let mut r = rand::thread_rng();
    (0..n).map(|_| format!("{:x}", r.gen_range(0..16))).collect()
}

fn mime_for(name: &str) -> &'static str {
    match Path::new(name).extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("bmp") => "image/bmp",
        _ => "image/png",
    }
}

fn decode(data: &[u8]) -> Option<RgbImage> {
    image::load_from_memory(data).ok().map(|d| d.to_rgb8())
}

fn encode(img: &RgbImage, fmt: &str, save: bool) -> Result<(Vec<u8>, &'static str, &'static str), Out> {
    let mut buf = Vec::new();
    let e = |e: image::ImageError| fail(500, format!("Could not encode the image: {e}"));
    match fmt {
        "png" => {
            image::DynamicImage::ImageRgb8(img.clone()).write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png).map_err(e)?;
            Ok((buf, "image/png", "png"))
        }
        "webp" => {
            image::DynamicImage::ImageRgb8(img.clone()).write_to(&mut Cursor::new(&mut buf), image::ImageFormat::WebP).map_err(e)?;
            Ok((buf, "image/webp", "webp"))
        }
        _ => {
            let q = if save { 95 } else { 85 };
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, q).encode_image(img).map_err(e)?;
            Ok((buf, "image/jpeg", "jpg"))
        }
    }
}

fn block_json(b: &Block) -> Value {
    let mut cat = if b.sfx_cat.is_empty() { sfx::classify_sfx(&b.text, None) } else { b.sfx_cat.clone() };
    if !sfx::SFX_ROLES.contains(&cat.as_str()) && cat != sfx::DEFAULT_SFX_CAT {
        cat = sfx::classify_sfx(&b.text, None);
    }
    json!({"id": b.id, "box": [b.bbox.0, b.bbox.1, b.bbox.2, b.bbox.3], "text": b.text, "flat": b.flat, "auto": b.auto,
           "bg": b.bg, "color": b.color, "seam": b.seam, "seam_key": b.seam_key, "strokes": b.strokes.len(),
           "mask_editable": maskedit::can_edit(b), "clean_mode": b.clean_mode, "sfx_cat": cat,
           "sfx_style": if b.sfx_style.is_empty() { "auto" } else { b.sfx_style.as_str() },
           "sfx_tilt": b.sfx_tilt, "sfx_outline": b.sfx_outline, "sfx_shadow": b.sfx_shadow})
}

type Parsed = (Value, Vec<Value>, Vec<i32>);

fn parse_edits(req: &Value) -> Result<Parsed, Out> {
    let mut edits = serde_json::Map::new();
    for e in req.get("blocks").and_then(|v| v.as_array()).into_iter().flatten() {
        let id = e.get("id").and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).ok_or_else(|| bad("A bubble edit was missing its number."))?;
        edits.insert(id.to_string(), e.clone());
    }
    let extra = match req.get("extra_blocks") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(a)) => a.clone(),
        _ => return Err(bad("Drawn bubbles were in the wrong format.")),
    };
    let mut deleted = Vec::new();
    for d in req.get("deleted").and_then(|v| v.as_array()).into_iter().flatten() {
        deleted.push(d.as_i64().or_else(|| d.as_str().and_then(|s| s.trim().parse().ok())).ok_or_else(|| bad("A removed bubble was missing its number."))? as i32);
    }
    Ok((Value::Object(edits), extra, deleted))
}

fn render_settings_from(req: &Value) -> Result<Value, Out> {
    let fid = req.get("font_id").and_then(|v| v.as_u64());
    let font = list_fonts(false).into_iter().find(|f| Some(f.id) == fid).ok_or_else(|| bad("Pick a font first."))?;
    let mut s = req.get("settings").and_then(|v| v.as_object()).cloned().unwrap_or_default();
    s.insert("font_path".into(), json!(font.path));
    Ok(Value::Object(s))
}

fn device_status(cfg: &Settings) -> Value {
    let pref = cfg.s("ocr_device").to_lowercase();
    json!({"pref": if pref.is_empty() { "auto".into() } else { pref }, "gpu_available": false, "gpu_provider": "", "gpu_label": "", "active": "CPU", "active_short": "CPU"})
}

fn invalidate_scans(app: &App) {
    ocr::clear_seam_cache();
    for p in app.pages.lock().values() {
        let mut st = p.state.lock();
        st.blocks = None;
        st.det_boxes = None;
        st.bubble_hulls = None;
        st.seam_neighbors = None;
        st.manual.clear();
        st.erase_cache = None;
    }
}

fn neighbours(app: &App, req: &Value) -> (Option<Arc<Page>>, Option<Arc<Page>>) {
    let get = |k: &str| req.get(k).and_then(|v| v.as_str()).and_then(|id| app.page(id));
    (get("prev_id"), get("next_id"))
}

// ---------------------------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------------------------

pub fn router(app: Arc<App>) -> Router {
    Router::new().fallback(dispatch).layer(DefaultBodyLimit::max(MAX_CBZ_BYTES + 1024 * 1024)).with_state(app)
}

async fn dispatch(State(app): State<Arc<App>>, method: Method, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let req = Req { method, uri, headers, body };
    match tokio::task::spawn_blocking(move || match route(&app, &req) {
        Ok(o) | Err(o) => o,
    })
    .await
    {
        Ok(o) => o.into_response(),
        Err(e) => fail(500, format!("Internal error: {e}")).into_response(),
    }
}

fn route(app: &Arc<App>, req: &Req) -> R {
    let mutating = req.method != Method::GET;
    if !is_local_request(req, app.port, mutating) {
        return Err(fail(403, "Forbidden: cross-site or non-local request blocked."));
    }
    let parts = req.parts();
    let p: Vec<&str> = parts.iter().map(|s| s.as_str()).collect();
    if req.method == Method::GET {
        return match p.as_slice() {
            [] => Ok(web(INDEX_HTML, "text/html; charset=utf-8")),
            ["index.html"] => Ok(web(INDEX_HTML, "text/html; charset=utf-8")),
            ["style.css"] => Ok(web(STYLE_CSS, "text/css")),
            ["app.js"] => Ok(web(APP_JS, "application/javascript")),
            ["api", "fonts"] => {
                let refresh = req.query("refresh").as_deref() == Some("1");
                Ok(json_out(Value::Array(list_fonts(refresh).iter().map(|f| json!({"id": f.id, "name": f.name, "style": f.style, "mine": f.mine})).collect())))
            }
            ["api", "settings"] => {
                let cfg = load_app_settings();
                Ok(json_out(json!({"settings": public_settings(&cfg), "models": get_models_status(&cfg), "device": device_status(&cfg),
                    "scan_keys": SCAN_KEYS, "paths": {"output": PATHS.out_dir, "fonts": PATHS.font_dir, "models": PATHS.models_dir, "settings": PATHS.settings_path}})))
            }
            ["api", "mask", pid, bid] => api_mask(app, pid, bid, req, false),
            ["api", "thumb", pid] => api_thumb(app, pid, req),
            ["api", "original", pid] => {
                let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
                Ok(bytes_out(200, page.raw.clone(), &page.mime, vec![("Cache-Control".into(), "private, max-age=86400, immutable".into())]))
            }
            ["api", "fontfile", fid] => {
                let fid: u64 = fid.parse().map_err(|_| fail(404, "unknown font"))?;
                let font = list_fonts(false).into_iter().find(|f| f.id == fid).ok_or_else(|| fail(404, "unknown font"))?;
                let data = std::fs::read(&font.path).map_err(|_| fail(404, "unknown font"))?;
                let mime = if font.path.to_lowercase().ends_with(".otf") { "font/otf" } else { "font/ttf" };
                Ok(bytes_out(200, data, mime, vec![("Cache-Control".into(), "private, max-age=86400".into())]))
            }
            _ => Err(fail(404, "not found")),
        };
    }
    if req.method != Method::POST {
        return Err(fail(405, "method not allowed"));
    }
    match p.as_slice() {
        ["api", "open"] => api_open(app, req),
        ["api", "open_cbz"] => api_open_cbz(app, req),
        ["api", "save_cbz"] => api_save_cbz(app, req),
        ["api", "upload_font"] => api_upload_font(req),
        ["api", "settings"] => api_save_settings(app, req),
        ["api", "models", "download"] => {
            let r = req.json()?;
            let key = r.get("model").and_then(|v| v.as_str()).unwrap_or("");
            if model_spec(key).is_none() {
                return Err(bad(format!("Unknown model: {key}")));
            }
            let m = download_model(key, &load_app_settings()).map_err(bad)?;
            Ok(json_out(json!({"models": m})))
        }
        ["api", "clear_pages"] => {
            let n = {
                let mut pages = app.pages.lock();
                let n = pages.len();
                pages.clear();
                n
            };
            app.books.lock().clear();
            app.thumbs.lock().clear();
            ocr::clear_seam_cache();
            tr::cancel_translations(None);
            crate::inpaint::clear_inpaint_cache();
            Ok(json_out(json!({"closed": n})))
        }
        ["api", "close_page"] => {
            let r = req.json()?;
            let pid = r.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let page = app.pages.lock().remove(&pid);
            app.thumbs.lock().retain(|k, _| k.0 != pid);
            ocr::drop_seams_of(&pid);
            tr::cancel_translations(Some(&pid));
            crate::inpaint::clear_inpaint_cache();
            if let Some(b) = page.as_ref().and_then(|p| p.book.clone()) {
                if !app.pages.lock().values().any(|p| p.book.as_deref() == Some(b.as_str())) {
                    app.books.lock().remove(&b);
                }
            }
            Ok(json_out(json!({"closed": page.is_some()})))
        }
        ["api", "open_folder"] => {
            let _ = std::fs::create_dir_all(&PATHS.out_dir);
            let opener = if cfg!(target_os = "windows") { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
            std::process::Command::new(opener).arg(&PATHS.out_dir).spawn().map_err(|e| bad(format!("Could not open the folder: {e}")))?;
            Ok(json_out(json!({"path": PATHS.out_dir})))
        }
        ["api", "translate", "test"] => api_translate_test(req),
        ["api", "translate", "cancel"] => Ok(json_out(json!({"cancelled": tr::cancel_translations(None)}))),
        ["api", "translate", pid] => api_translate(app, pid, req),
        ["api", "scan", pid] => {
            let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
            let r = req.json()?;
            let (prev, next) = neighbours(app, &r);
            let force = r.get("force").and_then(|v| v.as_bool()).unwrap_or(true);
            ocr::scan_page(&page, force, prev.as_ref(), next.as_ref(), &load_app_settings()).map_err(|e| fail(500, e))?;
            let blocks: Vec<Value> = page.state.lock().blocks.iter().flatten().map(block_json).collect();
            Ok(json_out(json!({"blocks": blocks})))
        }
        ["api", "detect", pid] => {
            let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
            let r = req.json()?;
            let force = r.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
            let boxes = ocr::detect_page(&page, force, &load_app_settings()).map_err(|e| fail(500, e))?;
            let scanned = page.state.lock().blocks.is_some();
            Ok(json_out(json!({"boxes": boxes.iter().map(|b| json!([b.0, b.1, b.2, b.3])).collect::<Vec<_>>(),
                               "kinds": boxes.iter().map(|b| b.4.clone()).collect::<Vec<_>>(), "scanned": scanned})))
        }
        ["api", "ocr_box", pid] => {
            let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
            let r = req.json()?;
            let bx = r.get("box").and_then(|v| v.as_array()).filter(|a| a.len() == 4).ok_or_else(|| bad("Invalid box: expected [x0, y0, x1, y1]."))?;
            let n: Vec<i32> = bx.iter().map(|v| v.as_f64().map(|f| f.round() as i32).ok_or_else(|| bad("Invalid box coordinates."))).collect::<Result<_, _>>()?;
            let (text, score) = ocr::ocr_region(&page.img(), (n[0], n[1], n[2], n[3]), &load_app_settings()).map_err(|e| fail(500, e))?;
            let cat = sfx::classify_sfx(&text, None);
            Ok(json_out(json!({"text": text, "score": (score * 10000.0).round() / 10000.0, "sfx_cat": cat})))
        }
        ["api", "inspect", pid] => {
            let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
            let r = req.json()?;
            let settings = render_settings_from(&r)?;
            let (edits, extra, deleted) = parse_edits(&r)?;
            let out = render::inspect_page(&page, &settings, &edits, &extra, &deleted).map_err(|e| fail(500, e))?;
            Ok(json_out(json!({"blocks": out})))
        }
        ["api", "render", pid] => api_render(app, pid, &req.query("fmt").unwrap_or_else(|| "jpg".into()), false, &req.query("stage").unwrap_or_default(), req),
        ["api", "save", pid] => api_render(app, pid, &req.query("fmt").unwrap_or_else(|| "png".into()), true, "", req),
        ["api", "preview_clean", pid] => api_preview_clean(app, pid, req),
        ["api", "mask", pid, bid] => api_mask(app, pid, bid, req, true),
        _ => Err(fail(404, "not found")),
    }
}

fn web(data: &'static [u8], ctype: &str) -> Out {
    bytes_out(200, data.to_vec(), ctype, vec![])
}

// ---------------------------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------------------------

fn api_open(app: &Arc<App>, req: &Req) -> R {
    if app.pages.lock().len() >= MAX_PAGES {
        return Err(bad("Too many pages are open. Close some pages first."));
    }
    let data = req.limited(MAX_UPLOAD_BYTES)?;
    if data.is_empty() {
        return Err(bad("That file was empty."));
    }
    let name = percent_decode_str(&{
        let h = req.header("x-filename");
        if h.is_empty() { "page.png".to_string() } else { h }
    })
    .decode_utf8_lossy()
    .to_string();
    let img = decode(data).ok_or_else(|| bad("Could not read that image."))?;
    let (w, h) = (img.width(), img.height());
    let pid = rand_id(10);
    let page = Page::new(pid.clone(), name.clone(), data.to_vec(), mime_for(&name).into(), img, None, None);
    app.pages.lock().insert(pid.clone(), page);
    Ok(json_out(json!({"id": pid, "name": name, "w": w, "h": h})))
}

fn api_open_cbz(app: &Arc<App>, req: &Req) -> R {
    let data = req.limited(MAX_CBZ_BYTES)?;
    if data.is_empty() {
        return Err(bad("That file was empty."));
    }
    let hdr = req.header("x-filename");
    let name = Path::new(&*percent_decode_str(if hdr.is_empty() { "book.cbz" } else { &hdr }).decode_utf8_lossy()).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "book.cbz".into());
    let mut zf = zip::ZipArchive::new(Cursor::new(data.to_vec())).map_err(|_| bad("That doesn't look like a valid .cbz / .zip file."))?;
    let mut infos: Vec<(usize, String, u64)> = Vec::new();
    let mut comicinfo_idx = None;
    for i in 0..zf.len() {
        let Ok(f) = zf.by_index(i) else { continue };
        let n = f.name().to_string();
        let lower = n.to_lowercase();
        let base = Path::new(&n.replace('\\', "/")).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        if base.to_lowercase() == "comicinfo.xml" && f.size() < 2_000_000 && comicinfo_idx.is_none() {
            comicinfo_idx = Some(i);
        }
        if f.is_dir() || !IMG_EXT.iter().any(|e| lower.ends_with(e)) || n.contains("__MACOSX") || base.starts_with("._") {
            continue;
        }
        infos.push((i, n, f.size()));
    }
    if infos.len() > MAX_CBZ_ENTRIES {
        return Err(bad(format!("Too many images in that archive (max {MAX_CBZ_ENTRIES}).")));
    }
    if app.pages.lock().len() + infos.len() > MAX_PAGES {
        return Err(bad("Too many pages are open. Close some pages first."));
    }
    if infos.iter().filter(|i| i.2 <= MAX_CBZ_ENTRY_BYTES).map(|i| i.2).sum::<u64>() > MAX_CBZ_TOTAL_BYTES {
        return Err(bad(format!("That archive unpacks to more than {} MB. Split it into smaller files.", MAX_CBZ_TOTAL_BYTES / (1024 * 1024))));
    }
    infos.sort_by_key(|i| natural_key(&i.1));
    let comicinfo = comicinfo_idx.and_then(|i| {
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut zf.by_index(i).ok()?, &mut buf).ok()?;
        Some(buf)
    });
    let book = rand_id(8);
    let book_name = Path::new(&name).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    app.books.lock().insert(book.clone(), Book { name: book_name.clone(), comicinfo });
    let (mut out, mut skipped) = (Vec::new(), 0);
    for (i, label, size) in infos {
        if size > MAX_CBZ_ENTRY_BYTES {
            skipped += 1;
            continue;
        }
        let mut raw = Vec::with_capacity(size as usize);
        let ok = zf.by_index(i).ok().map(|f| std::io::Read::read_to_end(&mut std::io::Read::take(f, MAX_CBZ_ENTRY_BYTES + 1), &mut raw).is_ok()).unwrap_or(false);
        let Some(img) = (if ok { decode(&raw) } else { None }) else {
            skipped += 1;
            continue;
        };
        let (w, h) = (img.width(), img.height());
        let label = label.replace('\\', "/");
        let pid = rand_id(10);
        let page = Page::new(pid.clone(), label.clone(), raw, mime_for(&label).into(), img, Some(book.clone()), Some(label.clone()));
        app.pages.lock().insert(pid.clone(), page);
        out.push(json!({"id": pid, "name": label, "w": w, "h": h, "book": book}));
    }
    Ok(json_out(json!({"book": book, "name": book_name, "pages": out, "skipped": skipped})))
}

fn api_save_cbz(app: &Arc<App>, req: &Req) -> R {
    let r = req.json()?;
    let settings = render_settings_from(&r)?;
    let fmt = match r.get("fmt").and_then(|v| v.as_str()).unwrap_or("png") {
        "psd" => "png",
        f => f,
    }
    .to_string();
    let items = r.get("pages").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    if items.is_empty() {
        return Err(bad("Open some pages first."));
    }
    let id_of = |i: usize| items.get(i).and_then(|it| it.get("id")).and_then(|v| v.as_str()).map(|s| s.to_string());
    let first_book = items.iter().filter_map(|it| it.get("id").and_then(|v| v.as_str())).filter_map(|id| app.page(id)).find_map(|p| p.book.clone());
    let (title, comicinfo) = match first_book.as_ref().and_then(|b| app.books.lock().get(b).map(|b| (b.name.clone(), b.comicinfo.clone()))) {
        Some((n, c)) => (n, c),
        None => ("GlyphToon pages".to_string(), None),
    };
    let _ = std::fs::create_dir_all(&PATHS.out_dir);
    let out_path = unique_path(&PATHS.out_dir.join(format!("{}_retyped.cbz", safe_title(&title))));
    let width = items.len().to_string().len();
    let mut written = 0;
    let file = std::fs::File::create(&out_path).map_err(|e| fail(500, e))?;
    let mut zw = zip::ZipWriter::new(file);
    let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (idx, it) in items.iter().enumerate() {
        let Some(page) = id_of(idx).and_then(|id| app.page(&id)) else { continue };
        let prev = if idx > 0 { id_of(idx - 1).and_then(|id| app.page(&id)) } else { None };
        let next = id_of(idx + 1).and_then(|id| app.page(&id));
        written += 1;
        let (edits, extra, deleted) = parse_edits(it)?;
        let rendered = render::render_page(&page, &settings, &edits, &extra, &deleted, prev.as_ref(), next.as_ref()).map_err(|e| fail(500, e))?;
        let (buf, _, ext) = encode(&rendered.image, &fmt, true)?;
        zw.start_file(format!("{:0width$}_{}.{ext}", idx + 1, safe_stem(&page.name), width = width), opts).map_err(|e| fail(500, e))?;
        zw.write_all(&buf).map_err(|e| fail(500, e))?;
    }
    if let Some(ci) = comicinfo {
        zw.start_file("ComicInfo.xml", opts).map_err(|e| fail(500, e))?;
        zw.write_all(&ci).map_err(|e| fail(500, e))?;
    }
    zw.finish().map_err(|e| fail(500, e))?;
    if req.uri.query().map(|q| q.contains("download=1")).unwrap_or(false) {
        let data = std::fs::read(&out_path).map_err(|e| fail(500, e))?;
        return Ok(bytes_out(200, data, "application/zip", vec![("Content-Disposition".into(), content_disposition(&format!("{}_retyped.cbz", safe_title(&title))))]));
    }
    Ok(json_out(json!({"path": out_path, "pages": written})))
}

fn api_upload_font(req: &Req) -> R {
    let data = req.limited(25 * 1024 * 1024)?;
    let hdr = req.header("x-filename");
    let name = Path::new(&*percent_decode_str(if hdr.is_empty() { "font.ttf" } else { &hdr }).decode_utf8_lossy()).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "font.ttf".into());
    let lower = name.to_lowercase();
    if !(lower.ends_with(".zip") || lower.ends_with(".ttf") || lower.ends_with(".otf")) {
        return Err(bad("Please choose a .ttf/.otf font file, or a .zip font pack."));
    }
    let _ = std::fs::create_dir_all(&PATHS.font_dir);
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() || matches!(c, '_' | '.' | '-' | ' ') { c } else { '_' }).collect();
    let path = PATHS.font_dir.join(&safe);
    let tmp = PATHS.font_dir.join(format!("{safe}.upload"));
    std::fs::write(&tmp, data).map_err(|e| fail(500, e))?;
    let result = (|| -> R {
        if lower.ends_with(".zip") {
            let stem = Path::new(&safe).file_stem().map(|s| s.to_string_lossy().trim().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "fontpack".into());
            let extracted = render::extract_font_zip(&tmp, Some(&PATHS.font_dir.join(stem)));
            if extracted.is_empty() {
                return Err(bad("That zip didn't contain any usable .ttf/.otf fonts."));
            }
            std::fs::rename(&tmp, &path).map_err(|e| fail(500, e))?;
            let fonts = list_fonts(true);
            let ex: Vec<String> = extracted.iter().map(|p| p.to_string_lossy().to_string()).collect();
            let fid = fonts.iter().find(|f| ex.contains(&f.path)).map(|f| f.id).or_else(|| {
                let bases: Vec<String> = extracted.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase())).collect();
                fonts.iter().find(|f| Path::new(&f.path).file_name().map(|n| bases.contains(&n.to_string_lossy().to_lowercase())).unwrap_or(false)).map(|f| f.id)
            });
            return Ok(json_out(json!({"id": fid})));
        }
        if crate::text::font_names(data).is_none() {
            return Err(bad("That file isn't a usable font."));
        }
        std::fs::rename(&tmp, &path).map_err(|e| fail(500, e))?;
        let fonts = list_fonts(true);
        let ps = path.to_string_lossy().to_string();
        Ok(json_out(json!({"id": fonts.iter().find(|f| f.path == ps).map(|f| f.id)})))
    })();
    let _ = std::fs::remove_file(&tmp);
    result
}

fn api_save_settings(app: &Arc<App>, req: &Req) -> R {
    let r = req.json()?;
    let before = load_app_settings();
    let cfg = save_app_settings(&r);
    let rescan = SCAN_KEYS.iter().any(|k| before.get(*k) != cfg.get(*k));
    if rescan {
        invalidate_scans(app);
    }
    if MODEL_KEYS.iter().any(|k| before.get(*k) != cfg.get(*k)) {
        crate::rapid::clear_cache();
        crate::inpaint::clear_inpaint_cache();
    }
    Ok(json_out(json!({"settings": public_settings(&cfg), "models": get_models_status(&cfg), "device": device_status(&cfg), "ocr_changed": rescan})))
}

fn api_thumb(app: &Arc<App>, pid: &str, req: &Req) -> R {
    let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
    let w = req.query("w").and_then(|s| s.parse::<i64>().ok()).unwrap_or(96).clamp(48, 320) as u32;
    let key = (pid.to_string(), w);
    let cached = app.thumbs.lock().get(&key).cloned();
    let data = match cached {
        Some(d) => d,
        None => {
            let img = page.img();
            let nh = ((img.height() as f64 * w as f64 / img.width().max(1) as f64).round() as u32).max(1);
            let small = imageops::resize(&*img, w, nh, imageops::FilterType::Triangle);
            let (buf, _, _) = encode(&small, "jpg", false)?;
            let arc = Arc::new(buf);
            let mut t = app.thumbs.lock();
            if t.len() > 600 {
                t.clear();
            }
            t.insert(key, arc.clone());
            arc
        }
    };
    Ok(bytes_out(200, (*data).clone(), "image/jpeg", vec![("Cache-Control".into(), "private, max-age=3600".into())]))
}

fn api_mask(app: &Arc<App>, pid: &str, bid: &str, req: &Req, write: bool) -> R {
    let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
    let bid: i32 = bid.parse().map_err(|_| bad("bubble id must be a number"))?;
    let mut st = page.state.lock();
    if st.blocks.is_none() {
        return Err(fail(409, "Scan this page first."));
    }
    let (w, h) = (page.width as i32, page.height as i32);
    let editing = if write { Some(req.json()?) } else { None };
    let block = st.blocks.as_mut().unwrap().iter_mut().find(|b| b.id == bid).ok_or_else(|| fail(404, "bubble not found on this page"))?;
    if !maskedit::can_edit(block) {
        return Err(bad("This bubble has no editable mask (split bubbles and drawn boxes can't be brushed)."));
    }
    if let Some(r) = editing {
        let op = r.get("op").and_then(|v| v.as_str()).unwrap_or("stroke").to_string();
        maskedit::apply_op(block, &op, &r, w, h).map_err(bad)?;
        let ov = maskedit::overlay(block);
        st.erase_cache = None;
        return Ok(json_out(ov));
    }
    Ok(json_out(maskedit::overlay(block)))
}

fn api_translate(app: &Arc<App>, pid: &str, req: &Req) -> R {
    let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
    let r = req.json()?;
    let blocks = tr::normalise_blocks(r.get("blocks").unwrap_or(&Value::Null));
    let prev = tr::normalise_context(r.get("prev_context").unwrap_or(&Value::Null), 12);
    if blocks.is_empty() {
        return Err(bad("Nothing to translate: no bubbles were sent for this page."));
    }
    let (to_send, aliases) = tr::dedupe_seams(blocks.clone());
    let cfg = load_app_settings();
    let glossary = r.get("glossary").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| cfg.s("translate_glossary"));
    let (provider, base_url, model) = (cfg.s("translate_provider"), cfg.s("translate_base_url"), cfg.s("translate_model"));
    let (key, _) = tr::api_key_for(&cfg);
    let prompt = tr::build_prompt(&to_send, &prev, &glossary, &cfg.s("translate_source_lang"), &cfg.s("translate_target_lang"), &cfg.s("translate_style"));
    let cancel = tr::begin_translation(pid);
    let res = tr::translate_with_retry(&provider, &base_url, &model, &key, &prompt, 120, &cancel);
    let was_cancelled = cancel.load(Ordering::SeqCst);
    tr::end_translation(pid, &cancel);
    let reply = match res {
        Err(tr::TError::Cancelled) => return Err(fail(409, "Translation stopped.")),
        Err(e) => return Err(fail(500, e)),
        Ok(_) if was_cancelled => return Err(fail(409, "Translation stopped.")),
        Ok(r) => r,
    };
    let (mut out, mut tags) = (serde_json::Map::new(), serde_json::Map::new());
    for t in &reply.translations {
        let Some(id) = t.get("id").and_then(|v| v.as_i64()) else { continue };
        out.insert(id.to_string(), json!(t.get("text").and_then(|v| v.as_str()).unwrap_or("")));
        if let Some(sc) = t.get("sfx_cat").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            tags.insert(id.to_string(), json!(sc));
        }
    }
    for (dup, kept) in &aliases {
        if let Some(v) = out.get(&kept.to_string()).cloned() {
            out.insert(dup.to_string(), v);
        }
        if let Some(v) = tags.get(&kept.to_string()).cloned() {
            tags.insert(dup.to_string(), v);
        }
    }
    for b in page.state.lock().blocks.iter_mut().flatten() {
        if let Some(t) = tags.get(&b.id.to_string()).and_then(|v| v.as_str()) {
            b.sfx_cat = t.to_string();
        }
    }
    let mut missing: Vec<i64> = blocks
        .iter()
        .filter(|b| !b["text"].as_str().unwrap_or("").trim().is_empty())
        .filter_map(|b| b["id"].as_i64())
        .filter(|id| !out.contains_key(&id.to_string()))
        .collect();
    missing.sort();
    Ok(json_out(json!({"translations": out, "sfx_tags": tags, "missing": missing, "usage": reply.usage})))
}

fn api_translate_test(req: &Req) -> R {
    let r = req.json()?;
    let cfg = load_app_settings();
    let pick = |k: &str, ck: &str| r.get(k).and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| cfg.s(ck));
    let (provider, base_url, model) = (pick("provider", "translate_provider"), pick("base_url", "translate_base_url"), pick("model", "translate_model"));
    let mut key = r.get("api_key").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    if key.is_empty() {
        let mut c = cfg.clone();
        c.insert("translate_provider".into(), json!(provider));
        key = tr::api_key_for(&c).0;
    }
    let res = tr::test_connection(&provider, &base_url, &model, &key);
    let code = if res["ok"].as_bool().unwrap_or(false) { 200 } else { 400 };
    let mut o = json_out(res);
    o.code = code;
    Ok(o)
}

fn api_render(app: &Arc<App>, pid: &str, fmt: &str, save: bool, stage: &str, req: &Req) -> R {
    let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
    let r = req.json()?;
    let (prev, next) = neighbours(app, &r);
    let settings = render_settings_from(&r)?;
    let (edits, extra, deleted) = parse_edits(&r)?;
    let rendered = render::render_page(&page, &settings, &edits, &extra, &deleted, prev.as_ref(), next.as_ref()).map_err(|e| {
        if e.starts_with("Pick a font") { bad(e) } else { fail(500, e) }
    })?;
    let save_to = |ext: &str, data: &[u8]| -> R {
        let _ = std::fs::create_dir_all(&PATHS.out_dir);
        let out = unique_path(&PATHS.out_dir.join(format!("{}_retyped.{ext}", safe_stem(&page.name))));
        std::fs::write(&out, data).map_err(|e| fail(500, e))?;
        Ok(json_out(json!({"path": out})))
    };
    if fmt == "psd" {
        let data = crate::psd::build_psd(&page.img(), &rendered.clean, &rendered.layer, &rendered.image).map_err(bad)?;
        return if save { save_to("psd", &data) } else { Ok(bytes_out(200, data, "image/vnd.adobe.photoshop", vec![])) };
    }
    let img = if stage == "clean" { &rendered.clean } else { &rendered.image };
    let fmt = if matches!(fmt, "png" | "jpg" | "webp") { fmt } else { "jpg" };
    let (buf, ctype, ext) = encode(img, fmt, save)?;
    if save {
        return save_to(ext, &buf);
    }
    Ok(bytes_out(200, buf, ctype, vec![]))
}

fn api_preview_clean(app: &Arc<App>, pid: &str, req: &Req) -> R {
    let page = app.page(pid).ok_or_else(|| fail(404, "unknown page"))?;
    let r = req.json()?;
    let bid = r.get("block_id").filter(|v| !v.is_null()).ok_or_else(|| bad("block_id is required"))?;
    let bid = bid.as_i64().or_else(|| bid.as_str().and_then(|s| s.parse().ok())).ok_or_else(|| bad("block_id must be a number"))? as i32;
    let cfg = load_app_settings();
    ocr::scan_page(&page, false, None, None, &cfg).map_err(|e| fail(500, e))?;
    let block = page.state.lock().blocks.iter().flatten().find(|b| b.id == bid).cloned().ok_or_else(|| fail(404, "bubble not found on this page"))?;
    if block.mask.is_none() {
        return Err(bad("that bubble has no cleaning mask"));
    }
    let src = page.img();
    let mut c_flat = cfg.clone();
    c_flat.insert("inpaint_engine".into(), json!("opencv"));
    let flat = crate::inpaint::clean_bubble(&src, &block, Some("flat"), &c_flat).image;
    let mut c_neural = cfg.clone();
    c_neural.insert("inpaint_engine".into(), json!("auto_hybrid"));
    let neural = crate::inpaint::clean_bubble(&src, &block, Some("neural"), &c_neural).image;
    let pad = 24;
    let (x0, y0, x1, y1) = block.bbox;
    let (w, h) = (src.width() as i32, src.height() as i32);
    let (cx0, cy0, cx1, cy1) = ((x0 - pad).max(0), (y0 - pad).max(0), (x1 + pad).min(w), (y1 + pad).min(h));
    let fc = crate::imgops::crop_rgb(&flat, cx0, cy0, cx1, cy1);
    let nc = crate::imgops::crop_rgb(&neural, cx0, cy0, cx1, cy1);
    let (gap, label_h, pxy) = (26u32, 30u32, 10u32);
    let total_w = fc.width() + gap + nc.width() + 2 * pxy;
    let total_h = label_h + fc.height().max(nc.height()) + 2 * pxy;
    let mut canvas = RgbImage::from_pixel(total_w, total_h, image::Rgb([248, 248, 248]));
    imageops::replace(&mut canvas, &fc, pxy as i64, (label_h + pxy) as i64);
    imageops::replace(&mut canvas, &nc, (pxy + fc.width() + gap) as i64, (label_h + pxy) as i64);
    if let Some(f) = list_fonts(false).first() {
        if let Ok(font) = crate::text::load_font(&f.path) {
            let mut layer = crate::text::transparent(total_w, total_h);
            crate::text::draw_line(&mut layer, &font, 16.0, "FLAT FILL", pxy as f32 + fc.width() as f32 / 2.0, label_h as f32 / 2.0, [40, 40, 60], 0, [0, 0, 0]);
            crate::text::draw_line(&mut layer, &font, 16.0, "NEURAL INPAINTING", (pxy + fc.width() + gap) as f32 + nc.width() as f32 / 2.0, label_h as f32 / 2.0, [40, 40, 60], 0, [0, 0, 0]);
            canvas = render::composite(&canvas, &layer);
        }
    }
    let (buf, ctype, _) = encode(&canvas, "png", true)?;
    Ok(bytes_out(200, buf, ctype, vec![]))
}

// ---------------------------------------------------------------------------------------------

#[allow(dead_code)]
static _KEEP: Lazy<()> = Lazy::new(|| ());
