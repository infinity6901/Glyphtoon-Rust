//! Data model: text lines, bubbles (blocks) and pages, plus the decoded-pixel cache.

use crate::config::{DECODED_CACHE_BYTES, DECODED_MIN_PAGES};
use crate::imgops::BBox;
use image::{GrayImage, RgbImage};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Weak};

#[derive(Clone, Debug)]
pub struct Line {
    pub bbox: BBox,
    pub text: String,
    pub score: f64,
    pub is_sfx: bool,
    pub bubble_box: Option<BBox>,
}

#[derive(Clone, Debug)]
pub struct Stroke {
    pub erase: bool,
    pub r: i32,
    pub pts: Vec<(i32, i32)>,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub id: i32,
    pub bbox: BBox,
    pub text: String,
    pub line_h: f64,
    pub lines: Vec<Line>,
    pub flat: bool,
    pub auto: bool,
    pub bg: [u8; 3],
    pub color: [u8; 3],
    pub avail: BBox,
    pub roi: BBox,
    pub mask: Option<GrayImage>,
    pub seam: String,
    pub seam_key: String,
    pub clean_mode: String,
    pub sfx_cat: String,
    pub sfx_style: String,
    pub sfx_tilt: Option<f64>,
    pub sfx_outline: Option<f64>,
    pub sfx_shadow: Option<bool>,
    pub strokes: Vec<Stroke>,
    pub base_mask: Option<GrayImage>,
    pub base_roi: Option<BBox>,
    pub keep: Option<GrayImage>,
    pub bubble_box: Option<BBox>,
}

impl Block {
    pub fn new(id: i32, bbox: BBox, text: String, line_h: f64, lines: Vec<Line>) -> Self {
        Block {
            id,
            bbox,
            text,
            line_h,
            lines,
            flat: true,
            auto: true,
            bg: [255, 255, 255],
            color: [0, 0, 0],
            avail: (0, 0, 0, 0),
            roi: (0, 0, 0, 0),
            mask: None,
            seam: String::new(),
            seam_key: String::new(),
            clean_mode: "auto".into(),
            sfx_cat: "dialogue".into(),
            sfx_style: "auto".into(),
            sfx_tilt: None,
            sfx_outline: None,
            sfx_shadow: None,
            strokes: Vec::new(),
            base_mask: None,
            base_roi: None,
            keep: None,
            bubble_box: None,
        }
    }
}

/// A box found by the Detect stage: (x0, y0, x1, y1, kind) with kind "line" | "bubble" | "sfx".
pub type DetBox = (i32, i32, i32, i32, String);

#[derive(Default)]
pub struct PageState {
    pub blocks: Option<Vec<Block>>,
    pub det_boxes: Option<Vec<DetBox>>,
    pub bubble_hulls: Option<Vec<BBox>>,
    pub manual: HashMap<BBox, Block>,
    pub seam_neighbors: Option<(Option<String>, Option<String>)>,
    /// Flat-fill copy of the page, keyed by the enabled bubble ids.
    pub erase_cache: Option<(Vec<i32>, Vec<(i32, BBox)>, Arc<RgbImage>)>,
}

pub struct Page {
    pub id: String,
    pub name: String,
    pub raw: Vec<u8>,
    pub mime: String,
    pub book: Option<String>,
    pub entry: Option<String>,
    pub width: u32,
    pub height: u32,
    pixels: Mutex<Option<Arc<RgbImage>>>,
    pub state: Mutex<PageState>,
}

impl Page {
    pub fn new(
        id: String,
        name: String,
        raw: Vec<u8>,
        mime: String,
        img: RgbImage,
        book: Option<String>,
        entry: Option<String>,
    ) -> Arc<Page> {
        let (width, height) = (img.width(), img.height());
        let page = Arc::new(Page {
            id,
            name,
            raw,
            mime,
            book,
            entry,
            width,
            height,
            pixels: Mutex::new(Some(Arc::new(img))),
            state: Mutex::new(PageState::default()),
        });
        remember_decoded(&page);
        page
    }

    /// The decoded page. Old pages are evicted from RAM and decoded again from the upload on demand.
    pub fn img(self: &Arc<Self>) -> Arc<RgbImage> {
        let cached = self.pixels.lock().clone();
        let img = match cached {
            Some(i) => i,
            None => {
                let decoded = image::load_from_memory(&self.raw)
                    .map(|d| d.to_rgb8())
                    .unwrap_or_else(|_| RgbImage::new(self.width.max(1), self.height.max(1)));
                let arc = Arc::new(decoded);
                *self.pixels.lock() = Some(arc.clone());
                arc
            }
        };
        remember_decoded(self);
        img
    }

    fn drop_pixels(&self) {
        *self.pixels.lock() = None;
        if let Some(mut st) = self.state.try_lock() {
            st.erase_cache = None;
        }
    }
}

static DECODED: Mutex<VecDeque<(Weak<Page>, usize)>> = Mutex::new(VecDeque::new());

fn remember_decoded(page: &Arc<Page>) {
    let bytes = 2 * (page.width as usize) * (page.height as usize) * 3; // x2: room for the erase copy
    let mut q = DECODED.lock();
    q.retain(|(w, _)| match w.upgrade() {
        Some(p) => !Arc::ptr_eq(&p, page),
        None => false,
    });
    q.push_back((Arc::downgrade(page), bytes));
    let mut total: usize = q.iter().map(|(_, n)| *n).sum();
    while total > DECODED_CACHE_BYTES && q.len() > DECODED_MIN_PAGES {
        if let Some((w, n)) = q.pop_front() {
            total -= n;
            if let Some(p) = w.upgrade() {
                p.drop_pixels();
            }
        }
    }
}
