//! Telea fast-marching inpainting (A. Telea, "An Image Inpainting Technique Based on the
//! Fast Marching Method", 2004): the same family of method as OpenCV's INPAINT_TELEA.

use crate::imgops::distance_inside;
use image::{GrayImage, RgbImage};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const KNOWN: u8 = 0;
const BAND: u8 = 1;
const INSIDE: u8 = 2;

#[derive(PartialEq)]
struct Item(f32, usize);
impl Eq for Item {}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        // min-heap on distance
        o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal).then(o.1.cmp(&self.1))
    }
}

struct Field {
    w: usize, // padded width
    f: Vec<u8>,
    t: Vec<f32>,
}

impl Field {
    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        i * self.w + j
    }
    fn solve(&self, i1: usize, j1: usize, i2: usize, j2: usize) -> f32 {
        let (p1, p2) = (self.idx(i1, j1), self.idx(i2, j2));
        let (a11, a22) = (self.t[p1] as f64, self.t[p2] as f64);
        let m12 = a11.min(a22);
        let sol = if self.f[p1] != INSIDE {
            if self.f[p2] != INSIDE {
                if (a11 - a22).abs() >= 1.0 {
                    1.0 + m12
                } else {
                    (a11 + a22 + (2.0 - (a11 - a22) * (a11 - a22)).sqrt()) * 0.5
                }
            } else {
                1.0 + a11
            }
        } else if self.f[p2] != INSIDE {
            1.0 + a22
        } else {
            1.0 + m12
        };
        sol as f32
    }
}

/// Fill every pixel where `mask > 0` from its surroundings. `radius` is the neighbourhood size (OpenCV default 3).
pub fn inpaint_telea(src: &RgbImage, mask: &GrayImage, radius: i32) -> RgbImage {
    let (w, h) = (src.width() as usize, src.height() as usize);
    if w == 0 || h == 0 || mask.as_raw().iter().all(|&m| m == 0) {
        return src.clone();
    }
    let range = radius.clamp(1, 100);
    let pw = w + 2;
    let ph = h + 2;
    // padded colour planes (border replicated) as f32 per channel
    let mut out = vec![[0f32; 3]; pw * ph];
    for y in 0..ph {
        for x in 0..pw {
            let sx = (x as i32 - 1).clamp(0, w as i32 - 1) as u32;
            let sy = (y as i32 - 1).clamp(0, h as i32 - 1) as u32;
            let p = src.get_pixel(sx, sy).0;
            out[y * pw + x] = [p[0] as f32, p[1] as f32, p[2] as f32];
        }
    }
    let mut fld = Field { w: pw, f: vec![KNOWN; pw * ph], t: vec![0.0; pw * ph] };
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x as u32, y as u32).0[0] > 0 {
                let p = (y + 1) * pw + x + 1;
                fld.f[p] = INSIDE;
                fld.t[p] = 1.0e6;
            }
        }
    }
    // distance of known pixels to the hole, stored negated (OpenCV does the same) for the level weight
    let inv = GrayImage::from_fn(w as u32, h as u32, |x, y| image::Luma([if mask.get_pixel(x, y).0[0] > 0 { 0 } else { 255 }]));
    let dist = distance_inside(&inv);
    for y in 0..h {
        for x in 0..w {
            let p = (y + 1) * pw + x + 1;
            if fld.f[p] == KNOWN {
                let d = dist[y * w + x];
                if d <= (range + 1) as f32 {
                    fld.t[p] = -d;
                }
            }
        }
    }
    // narrow band: known pixels touching the hole
    let mut heap = BinaryHeap::new();
    for y in 1..=h {
        for x in 1..=w {
            let p = y * pw + x;
            if fld.f[p] == INSIDE {
                for (dy, dx) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let q = ((y as i32 + dy) as usize) * pw + (x as i32 + dx) as usize;
                    if fld.f[q] == KNOWN && fld.t[q] != 0.0 {
                        // keep the (negative) distance for weighting; the band starts the front at 0
                    }
                    if fld.f[q] == KNOWN {
                        fld.f[q] = BAND;
                        fld.t[q] = 0.0;
                        heap.push(Item(0.0, q));
                    }
                }
            }
        }
    }
    let rows = ph;
    let cols = pw;
    while let Some(Item(_, p)) = heap.pop() {
        fld.f[p] = KNOWN;
        let (ii, jj) = (p / pw, p % pw);
        for (di, dj) in [(-1i32, 0i32), (0, -1), (1, 0), (0, 1)] {
            let i = (ii as i32 + di) as usize;
            let j = (jj as i32 + dj) as usize;
            if i <= 1 || j <= 1 || i > rows - 2 || j > cols - 2 {
                // the one-pixel pad is never inpainted
                if !(i >= 1 && j >= 1 && i <= rows - 2 && j <= cols - 2) {
                    continue;
                }
            }
            if fld.f[i * pw + j] != INSIDE {
                continue;
            }
            let dist = fld
                .solve(i - 1, j, i, j - 1)
                .min(fld.solve(i + 1, j, i, j - 1))
                .min(fld.solve(i - 1, j, i, j + 1))
                .min(fld.solve(i + 1, j, i, j + 1));
            let pi = i * pw + j;
            fld.t[pi] = dist;
            // gradient of the distance field at (i, j)
            let fl = |a: usize, b: usize| fld.f[a * pw + b];
            let tv = |a: usize, b: usize| fld.t[a * pw + b];
            let grad_tx = if fl(i, j + 1) != INSIDE {
                if fl(i, j - 1) != INSIDE { (tv(i, j + 1) - tv(i, j - 1)) * 0.5 } else { tv(i, j + 1) - tv(i, j) }
            } else if fl(i, j - 1) != INSIDE {
                tv(i, j) - tv(i, j - 1)
            } else {
                0.0
            };
            let grad_ty = if fl(i + 1, j) != INSIDE {
                if fl(i - 1, j) != INSIDE { (tv(i + 1, j) - tv(i - 1, j)) * 0.5 } else { tv(i + 1, j) - tv(i, j) }
            } else if fl(i - 1, j) != INSIDE {
                tv(i, j) - tv(i - 1, j)
            } else {
                0.0
            };
            let mut res = [0f32; 3];
            for (color, slot) in res.iter_mut().enumerate() {
                let (mut ia, mut jx, mut jy, mut s) = (0f32, 0f32, 0f32, 1.0e-20f32);
                for k in (i as i32 - range)..=(i as i32 + range) {
                    for l in (j as i32 - range)..=(j as i32 + range) {
                        if k <= 0 || l <= 0 || k >= rows as i32 - 1 || l >= cols as i32 - 1 {
                            continue;
                        }
                        let (ku, lu) = (k as usize, l as usize);
                        if fl(ku, lu) == INSIDE {
                            continue;
                        }
                        let (dy, dx) = ((i as i32 - k) as f32, (j as i32 - l) as f32);
                        if (dx * dx + dy * dy) as i32 > range * range {
                            continue;
                        }
                        let len = (dx * dx + dy * dy).sqrt();
                        let dst = 1.0 / (len * len.sqrt());
                        let lev = 1.0 / (1.0 + (tv(ku, lu) - tv(i, j)).abs());
                        let mut dir = dx * grad_tx + dy * grad_ty;
                        if dir.abs() <= 0.01 {
                            dir = 0.000001;
                        }
                        let wgt = (dst * lev * dir).abs();
                        let px = |a: usize, b: usize| out[a * pw + b][color];
                        let grad_ix = if fl(ku, lu + 1) != INSIDE {
                            if fl(ku, lu - 1) != INSIDE { (px(ku, lu + 1) - px(ku, lu - 1)) * 2.0 } else { px(ku, lu + 1) - px(ku, lu) }
                        } else if fl(ku, lu - 1) != INSIDE {
                            px(ku, lu) - px(ku, lu - 1)
                        } else {
                            0.0
                        };
                        let grad_iy = if fl(ku + 1, lu) != INSIDE {
                            if fl(ku - 1, lu) != INSIDE { (px(ku + 1, lu) - px(ku - 1, lu)) * 2.0 } else { px(ku + 1, lu) - px(ku, lu) }
                        } else if fl(ku - 1, lu) != INSIDE {
                            px(ku, lu) - px(ku - 1, lu)
                        } else {
                            0.0
                        };
                        ia += wgt * px(ku, lu);
                        jx -= wgt * (grad_ix * dx);
                        jy -= wgt * (grad_iy * dy);
                        s += wgt;
                    }
                }
                let sat = ia / s + (jx + jy) / ((jx * jx + jy * jy).sqrt() + 1.0e-20) + 0.5;
                *slot = sat.clamp(0.0, 255.0);
            }
            out[pi] = res;
            fld.f[pi] = BAND;
            heap.push(Item(dist, pi));
        }
    }
    let mut result = src.clone();
    for y in 0..h {
        for x in 0..w {
            if mask.get_pixel(x as u32, y as u32).0[0] > 0 {
                let v = out[(y + 1) * pw + x + 1];
                result.put_pixel(x as u32, y as u32, image::Rgb([v[0] as u8, v[1] as u8, v[2] as u8]));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn fills_a_hole_in_a_flat_background() {
        let mut img = RgbImage::from_pixel(40, 40, Rgb([200, 190, 180]));
        let mut mask = GrayImage::new(40, 40);
        for y in 15..25 {
            for x in 12..28 {
                img.put_pixel(x, y, Rgb([0, 0, 0]));
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let out = inpaint_telea(&img, &mask, 3);
        for y in 15..25 {
            for x in 12..28 {
                let p = out.get_pixel(x, y).0;
                assert!((p[0] as i32 - 200).abs() <= 3 && (p[1] as i32 - 190).abs() <= 3 && (p[2] as i32 - 180).abs() <= 3, "pixel {x},{y} = {p:?}");
            }
        }
        assert_eq!(out.get_pixel(0, 0).0, [200, 190, 180]);
    }

    #[test]
    fn continues_a_gradient() {
        let mut img = RgbImage::new(50, 30);
        for y in 0..30 {
            for x in 0..50 {
                img.put_pixel(x, y, Rgb([(x * 5) as u8, 100, 100]));
            }
        }
        let mut mask = GrayImage::new(50, 30);
        for y in 10..20 {
            for x in 20..30 {
                mask.put_pixel(x, y, image::Luma([255]));
            }
        }
        let out = inpaint_telea(&img, &mask, 3);
        let p = out.get_pixel(25, 15).0[0] as i32;
        assert!((p - 125).abs() < 25, "got {p}");
    }
}
