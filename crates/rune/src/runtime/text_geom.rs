//! Read-only text geometry queries on mounted rich text elements: hit-testing a window
//! point to `(byte, affinity)`, computing local or window caret rectangles, line boxes
//! for a byte range, and visual-line movement/edges.
use super::*;
use super::key_index::{self, KeyIndex};

/// Which side of a byte boundary a caret sits on at a soft line wrap or bidi boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAffinity {
    Upstream,
    #[default]
    Downstream,
}

impl TextAffinity {
    pub(crate) fn to_parley(self) -> Affinity {
        match self {
            TextAffinity::Upstream => Affinity::Upstream,
            TextAffinity::Downstream => Affinity::Downstream,
        }
    }

    pub(crate) fn from_parley(a: Affinity) -> Self {
        match a {
            Affinity::Upstream => TextAffinity::Upstream,
            Affinity::Downstream => TextAffinity::Downstream,
        }
    }
}

/// A byte offset and affinity returned by hit-testing or line-edge lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextHit {
    pub byte: usize,
    pub affinity: TextAffinity,
}

/// The destination of a visual-line move (`TextGeom::move_line`), with the horizontal
/// goal `x` in window points to preserve across consecutive Up/Down steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextLineMove {
    pub byte: usize,
    pub affinity: TextAffinity,
    pub x: f32,
}

/// Read-only view of mounted text layouts for the current frame.
pub struct TextGeom<'a> {
    core: &'a RuntimeCore,
}

/// Internal layout-read key prefix for `Cx::text_caret`, distinct from any element key.
const CARET_PREFIX: &str = "\u{1}tcaret:";

pub(crate) fn caret_key(key: &str, byte: usize, affinity: TextAffinity) -> String {
    let side = match affinity {
        TextAffinity::Upstream => 'u',
        TextAffinity::Downstream => 'd',
    };
    format!("{CARET_PREFIX}{byte}:{side}:{key}")
}

pub(crate) fn parse_caret_key(raw: &str) -> Option<(&str, usize, TextAffinity)> {
    let rest = raw.strip_prefix(CARET_PREFIX)?;
    let (byte_s, rest) = rest.split_once(':')?;
    let (side_s, key) = rest.split_once(':')?;
    let byte = byte_s.parse().ok()?;
    let aff = match side_s {
        "u" => TextAffinity::Upstream,
        "d" => TextAffinity::Downstream,
        _ => return None,
    };
    Some((key, byte, aff))
}

fn line_index_for_y(layout: &Layout<Ink>, y: f32) -> Option<usize> {
    let count = layout.len();
    if count == 0 {
        return None;
    }
    let mut best = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, line) in layout.lines().enumerate() {
        let m = line.metrics();
        if m.block_min_coord <= y && y < m.block_max_coord {
            return Some(i);
        }
        let mid = (m.block_min_coord + m.block_max_coord) * 0.5;
        let d = (y - mid).abs();
        if d < best_dist {
            best_dist = d;
            best = i;
        }
    }
    Some(best)
}

fn clamp_boundary(s: &str, byte: usize) -> usize {
    s.floor_char_boundary(byte.min(s.len()))
}

fn layout_caret_px(
    spec: &TextSpec,
    flow: TextFlow<'_>,
    elided: Option<Elision>,
    byte: usize,
    affinity: TextAffinity,
    scale: f32,
) -> (f32, f32, f32) {
    let at = clamp_boundary(&spec.content, byte);
    let drawn = elided.map_or(at, |e| e.drawn(at, false));
    let bb = flow.caret(drawn, affinity.to_parley(), 1.5 * scale);
    let h = if bb.y1 > bb.y0 {
        (bb.y1 - bb.y0) as f32 / scale
    } else {
        spec.style.line_px()
    };
    (bb.x0 as f32 / scale, bb.y0 as f32 / scale, h)
}

impl<'a> TextGeom<'a> {
    pub(crate) fn new(core: &'a RuntimeCore) -> Self {
        Self { core }
    }

    fn resolve(&self, key: &str) -> Option<(usize, &'a Node, &'a TextSpec, TextFlow<'a>)> {
        let i = self.core.tree.selects_index(key)?;
        if self.core.subtree_exiting(i) {
            return None;
        }
        let n = &self.core.tree.nodes[i];
        let (spec, laid) = (n.text.as_deref()?, n.text_layout.as_ref()?);
        Some((i, n, spec, laid.view()))
    }

    /// Mounted element's laid-out rect `[x, y, w, h]` in window points (after scrolling).
    pub fn rect(&self, key: &str) -> Option<[f32; 4]> {
        let i = self.core.tree.selects_index(key)?;
        if self.core.subtree_exiting(i) {
            return None;
        }
        Some(self.core.laid_out(&self.core.tree.nodes, i))
    }

    /// Hit-tests window point `(x, y)` inside text element `key` to content byte and affinity.
    pub fn hit_test(&self, key: &str, x: f32, y: f32) -> Option<TextHit> {
        let (i, n, spec, flow) = self.resolve(key)?;
        if spec.content.is_empty() {
            return Some(TextHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let [rx, ry, rw, rh] = self.core.laid_out(&self.core.tree.nodes, i);
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(n, spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let hit = flow.hit((x - ox) * s, (y - oy) * s);
        let byte = n.elided.map_or(hit.index, |e| e.content(hit.index)).min(spec.content.len());
        Some(TextHit {
            byte: clamp_boundary(&spec.content, byte),
            affinity: TextAffinity::from_parley(hit.side),
        })
    }

    /// Hits the first (`first_line`) or last (`!first_line`) visual line of `key` at window `x`.
    pub fn hit_line_x(&self, key: &str, first_line: bool, x: f32) -> Option<TextHit> {
        let (i, n, spec, flow) = self.resolve(key)?;
        if spec.content.is_empty() {
            return Some(TextHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let [rx, ry, rw, rh] = self.core.laid_out(&self.core.tree.nodes, i);
        let s = self.core.env.scale;
        let [ox, _] = links::origin(n, spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let lx = (x - ox) * s;
        let hit = match flow {
            TextFlow::Single(layout) => {
                let count = layout.len();
                if count == 0 {
                    return Some(TextHit { byte: 0, affinity: TextAffinity::Downstream });
                }
                let line = layout.get(if first_line { 0 } else { count - 1 })?;
                let m = line.metrics();
                let cur = crate::text::cursor_from_point(layout, lx, (m.block_min_coord + m.block_max_coord) * 0.5);
                let byte = n.elided.map_or(cur.index(), |e| e.content(cur.index()));
                TextHit {
                    byte: clamp_boundary(&spec.content, byte),
                    affinity: TextAffinity::from_parley(cur.affinity()),
                }
            }
            TextFlow::Paragraphs(pl) => {
                let k = if first_line { 0 } else { pl.paragraphs.len().checked_sub(1)? };
                let piece = flow.pieces().nth(k)?;
                if piece.is_blank() || piece.layout.len() == 0 {
                    return Some(TextHit { byte: piece.start, affinity: TextAffinity::Downstream });
                }
                let line = piece.layout.get(if first_line { 0 } else { piece.layout.len() - 1 })?;
                let m = line.metrics();
                let cur = crate::text::cursor_from_point(
                    piece.layout,
                    lx,
                    (m.block_min_coord + m.block_max_coord) * 0.5,
                );
                TextHit {
                    byte: clamp_boundary(&spec.content, piece.content(cur.index())),
                    affinity: TextAffinity::from_parley(cur.affinity()),
                }
            }
        };
        Some(hit)
    }

    /// Caret rectangle `[x, y, w, h]` in window points (after scrolling).
    pub fn caret_rect(&self, key: &str, byte: usize, affinity: TextAffinity) -> Option<[f32; 4]> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let [rx, ry, rw, rh] = self.core.laid_out(&self.core.tree.nodes, i);
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(n, spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let (cx, cy, h) = layout_caret_px(spec, flow, n.elided, byte, affinity, s);
        Some([ox + cx, oy + cy, 1.5, h])
    }

    /// Caret rectangle `[x, y, w, h]` in points relative to `key`'s border box top-left.
    pub fn caret_rect_local(&self, key: &str, byte: usize, affinity: TextAffinity) -> Option<[f32; 4]> {
        let (_, n, spec, flow) = self.resolve(key)?;
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(n, spec, flow, [0.0, 0.0, n.local.w, n.local.h], s, 1.0);
        let (cx, cy, h) = layout_caret_px(spec, flow, n.elided, byte, affinity, s);
        Some([ox + cx, oy + cy, 1.5, h])
    }

    /// Line boxes `[x, y, w, h]` in window points covering content bytes `start..end`.
    pub fn range_rects(&self, key: &str, start: usize, end: usize) -> Vec<[f32; 4]> {
        let Some((i, n, spec, flow)) = self.resolve(key) else {
            return Vec::new();
        };
        let a = clamp_boundary(&spec.content, start);
        let b = clamp_boundary(&spec.content, end);
        if a >= b {
            return Vec::new();
        }
        let (a, b) = n.elided.map_or((a, b), |e| e.range(a, b));
        let [rx, ry, rw, rh] = self.core.laid_out(&self.core.tree.nodes, i);
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(n, spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        flow.range_boxes(a, b, true)
            .into_iter()
            .map(|(bb, _)| {
                [
                    ox + bb.x0 as f32 / s,
                    oy + bb.y0 as f32 / s,
                    (bb.x1 - bb.x0) as f32 / s,
                    (bb.y1 - bb.y0) as f32 / s,
                ]
            })
            .collect()
    }

    /// Moves one visual line up (`!down`) or down (`down`) inside `key`, preserving
    /// `preferred_x` (window points). Returns `None` when already on the first visual line
    /// moving up or the last visual line moving down so callers can cross to an adjacent block.
    pub fn move_line(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        down: bool,
        preferred_x: Option<f32>,
    ) -> Option<TextLineMove> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let [rx, ry, rw, rh] = self.core.laid_out(&self.core.tree.nodes, i);
        let s = self.core.env.scale;
        let [ox, _] = links::origin(n, spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let at = clamp_boundary(&spec.content, byte);
        let drawn = n.elided.map_or(at, |e| e.drawn(at, false));
        let cur_bb = flow.caret(drawn, affinity.to_parley(), 0.0);
        let cur_win_x = ox + cur_bb.x0 as f32 / s;
        let goal_win_x = preferred_x.unwrap_or(cur_win_x);
        let goal_lx = (goal_win_x - ox) * s;

        match flow {
            TextFlow::Single(layout) => {
                let count = layout.len();
                if count == 0 {
                    return None;
                }
                let mid_y = ((cur_bb.y0 + cur_bb.y1) * 0.5) as f32;
                let idx = line_index_for_y(layout, mid_y)?;
                let target = if down {
                    if idx + 1 >= count { return None; }
                    idx + 1
                } else {
                    if idx == 0 { return None; }
                    idx - 1
                };
                let line = layout.get(target)?;
                let m = line.metrics();
                let hit = crate::text::cursor_from_point(
                    layout,
                    goal_lx,
                    (m.block_min_coord + m.block_max_coord) * 0.5,
                );
                let byte = n.elided.map_or(hit.index(), |e| e.content(hit.index()));
                Some(TextLineMove {
                    byte: clamp_boundary(&spec.content, byte),
                    affinity: TextAffinity::from_parley(hit.affinity()),
                    x: goal_win_x,
                })
            }
            TextFlow::Paragraphs(pl) => {
                let p = flow.piece_at(drawn);
                let lines = p.layout.len().max(1);
                let line_idx = if p.is_blank() || p.layout.len() == 0 {
                    0
                } else {
                    let mid_y = ((cur_bb.y0 + cur_bb.y1) * 0.5) as f32 - p.y;
                    line_index_for_y(p.layout, mid_y).unwrap_or(0)
                };
                let (k, target_line) = if down {
                    if line_idx + 1 < lines {
                        (p.index, line_idx + 1)
                    } else if p.index + 1 < pl.paragraphs.len() {
                        (p.index + 1, 0)
                    } else {
                        return None;
                    }
                } else if line_idx > 0 {
                    (p.index, line_idx - 1)
                } else if p.index > 0 {
                    let prev_lines = pl.paragraphs[p.index - 1].layout.len().max(1);
                    (p.index - 1, prev_lines - 1)
                } else {
                    return None;
                };
                let t = flow.pieces().nth(k)?;
                if t.is_blank() || t.layout.len() == 0 {
                    return Some(TextLineMove {
                        byte: clamp_boundary(&spec.content, t.start),
                        affinity: TextAffinity::Downstream,
                        x: goal_win_x,
                    });
                }
                let line = t.layout.get(target_line)?;
                let m = line.metrics();
                let hit = crate::text::cursor_from_point(
                    t.layout,
                    goal_lx,
                    (m.block_min_coord + m.block_max_coord) * 0.5,
                );
                Some(TextLineMove {
                    byte: clamp_boundary(&spec.content, t.content(hit.index())),
                    affinity: TextAffinity::from_parley(hit.affinity()),
                    x: goal_win_x,
                })
            }
        }
    }

    /// Start (`!end`) or end (`end`) of the visual line containing `(byte, affinity)`.
    pub fn line_edge(&self, key: &str, byte: usize, affinity: TextAffinity, end: bool) -> Option<TextHit> {
        let (_, n, spec, flow) = self.resolve(key)?;
        if spec.content.is_empty() {
            return Some(TextHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let s = self.core.env.scale;
        let at = clamp_boundary(&spec.content, byte);
        let drawn = n.elided.map_or(at, |e| e.drawn(at, false));
        let cur_bb = flow.caret(drawn, affinity.to_parley(), 0.0);
        let mid_y = ((cur_bb.y0 + cur_bb.y1) * 0.5) as f32;

        let piece_edge = |layout: &Layout<Ink>, y: f32| -> Option<(usize, TextAffinity)> {
            let idx = line_index_for_y(layout, y)?;
            let line = layout.get(idx)?;
            let r = line.text_range();
            if !end {
                return Some((r.start, TextAffinity::Downstream));
            }
            if line.break_reason() == parley::BreakReason::Explicit && r.end > r.start {
                let b = parley::Cluster::from_byte_index(layout, r.end - 1)
                    .map_or(r.end - 1, |c| c.text_range().start);
                Some((b, TextAffinity::Downstream))
            } else {
                Some((r.end, TextAffinity::Upstream))
            }
        };

        let _ = s;
        match flow {
            TextFlow::Single(layout) => {
                let (b, aff) = piece_edge(layout, mid_y)?;
                let b = n.elided.map_or(b, |e| e.content(b));
                Some(TextHit { byte: clamp_boundary(&spec.content, b), affinity: aff })
            }
            TextFlow::Paragraphs(_) => {
                let p = flow.piece_at(drawn);
                if p.is_blank() {
                    return Some(TextHit { byte: p.start, affinity: TextAffinity::Downstream });
                }
                let (b, aff) = piece_edge(p.layout, mid_y - p.y)?;
                Some(TextHit { byte: clamp_boundary(&spec.content, p.content(b)), affinity: aff })
            }
        }
    }
}

impl RuntimeCore {
    pub fn text_geom(&self) -> TextGeom<'_> {
        TextGeom::new(self)
    }

    pub(super) fn text_caret_local_in(
        &self,
        nodes: &[Node],
        index: Option<&KeyIndex>,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
    ) -> Option<[f32; 4]> {
        let i = match index {
            Some(index) => index.first(nodes, key),
            None => key_index::scan_first(nodes, key),
        }?;
        let n = &nodes[i];
        let (spec, laid) = (n.text.as_deref()?, n.text_layout.as_ref()?);
        let flow = laid.view();
        let s = self.env.scale;
        let [ox, oy] = links::origin(n, spec, flow, [0.0, 0.0, n.local.w, n.local.h], s, 1.0);
        let (cx, cy, h) = layout_caret_px(spec, flow, n.elided, byte, affinity, s);
        Some([ox + cx, oy + cy, 1.5, h])
    }
}
