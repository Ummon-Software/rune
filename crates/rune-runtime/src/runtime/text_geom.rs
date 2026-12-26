//! Read-only text geometry queries on mounted rich text elements: hit-testing a window
//! point to `(byte, affinity)`, computing window caret rectangles, and visual-line
//! movement/edges.

use std::cell::{Cell, OnceCell};

use rune_el::runtime::{TextAffinity, TextGeom, TextGeomBackend, TextGeomHit, TextLineMove};

use super::key_index::{self, KeyIndex};
use super::*;

fn to_affinity(a: TextAffinity) -> Affinity {
    match a {
        TextAffinity::Upstream => Affinity::Upstream,
        TextAffinity::Downstream => Affinity::Downstream,
    }
}

fn from_affinity(a: Affinity) -> TextAffinity {
    match a {
        Affinity::Upstream => TextAffinity::Upstream,
        Affinity::Downstream => TextAffinity::Downstream,
    }
}

fn clamp_boundary(s: &str, byte: usize) -> usize {
    s.floor_char_boundary(byte.min(s.len()))
}

fn unelide(elided: Option<Elision>, byte: usize) -> usize {
    elided.map_or(byte, |e| e.content(byte))
}

fn layout_caret_px(
    spec: &TextSpec,
    flow: TextFlow<'_>,
    elided: Option<Elision>,
    byte: usize,
    affinity: TextAffinity,
    scale: f32,
) -> (f32, f32, f32) {
    let at = clamp_boundary(spec.content_str(), byte);
    let drawn = elided.map_or(at, |e| e.drawn(at, false));
    let bb = flow.caret(drawn, to_affinity(affinity), 1.5 * scale);
    let h = if bb.y1 > bb.y0 {
        (bb.y1 - bb.y0) / scale
    } else {
        spec.style.line_px()
    };
    (bb.x0 / scale, bb.y0 / scale, h)
}

pub(super) struct RuntimeTextGeom<'a> {
    core: &'a RuntimeCore,
    index: Option<&'a KeyIndex>,
    lookups: Cell<usize>,
    local_index: OnceCell<KeyIndex>,
}

impl<'a> RuntimeTextGeom<'a> {
    pub(super) fn new(core: &'a RuntimeCore) -> Self {
        let index = core.key_index();
        Self {
            core,
            index,
            lookups: Cell::new(0),
            local_index: OnceCell::new(),
        }
    }

    fn resolve_node(&self, key: &str) -> Option<usize> {
        let idx = if let Some(idx) = self.index {
            Some(idx)
        } else {
            let count = self.lookups.get().saturating_add(1);
            self.lookups.set(count);
            if count > key_index::SCAN_READS {
                Some(self.local_index.get_or_init(|| KeyIndex::of_tree(&self.core.tree)))
            } else {
                None
            }
        };
        self.core.resolve_live_node_in_tree(idx, key, true)
    }

    fn resolve(&self, key: &str) -> Option<(usize, &'a Node, &'a TextSpec, TextFlow<'a>)> {
        let i = self.resolve_node(key)?;
        let n = self.core.tree.node(i);
        let (spec, laid) = (&**n.text()?, n.text_layout()?);
        Some((i, n, spec, laid.view()))
    }
}

impl TextGeomBackend for RuntimeTextGeom<'_> {
    fn rect(&self, key: &str) -> Option<[f32; 4]> {
        let i = self.resolve_node(key)?;
        Some(self.core.laid_out_tree(i))
    }

    fn scroll_y(&self, key: &str) -> Option<(f32, f32)> {
        let i = self.resolve_node(key)?;
        let st = self.core.scroll.scrolls.get(&self.core.tree.node(i).id)?;
        Some((st.offset as f32, st.max as f32))
    }

    fn hit_test(&self, key: &str, x: f32, y: f32) -> Option<TextGeomHit> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let content = spec.content_str();
        if content.is_empty() {
            return Some(TextGeomHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let [rx, ry, rw, rh] = self.core.laid_out_tree(i);
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(self.core.node_inset(n), spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let hit = flow.hit((x - ox) * s, (y - oy) * s);
        let byte = unelide(n.elided, hit.index).min(content.len());
        Some(TextGeomHit {
            byte: clamp_boundary(content, byte),
            affinity: from_affinity(hit.side),
        })
    }

    fn hit_line_x(&self, key: &str, first_line: bool, x: f32) -> Option<TextGeomHit> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let content = spec.content_str();
        if content.is_empty() {
            return Some(TextGeomHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let [rx, ry, rw, rh] = self.core.laid_out_tree(i);
        let s = self.core.env.scale;
        let [ox, _] = links::origin(self.core.node_inset(n), spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let lx = (x - ox) * s;
        let (at, aff) = flow.edge_line_hit(lx, first_line);
        let byte = unelide(n.elided, at).min(content.len());
        Some(TextGeomHit {
            byte: clamp_boundary(content, byte),
            affinity: from_affinity(aff),
        })
    }

    fn caret_rect(&self, key: &str, byte: usize, affinity: TextAffinity) -> Option<[f32; 4]> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let [rx, ry, rw, rh] = self.core.laid_out_tree(i);
        let s = self.core.env.scale;
        let [ox, oy] = links::origin(self.core.node_inset(n), spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let (cx, cy, h) = layout_caret_px(spec, flow, n.elided, byte, affinity, s);
        Some([ox + cx, oy + cy, 1.5, h])
    }

    fn move_line(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        down: bool,
        preferred_x: Option<f32>,
    ) -> Option<TextLineMove> {
        let (i, n, spec, flow) = self.resolve(key)?;
        let content = spec.content_str();
        let [rx, ry, rw, rh] = self.core.laid_out_tree(i);
        let s = self.core.env.scale;
        let [ox, _] = links::origin(self.core.node_inset(n), spec, flow, [rx, ry, rx + rw, ry + rh], s, 1.0);
        let at = clamp_boundary(content, byte);
        let drawn = n.elided.map_or(at, |e| e.drawn(at, false));
        let cur_bb = flow.caret(drawn, to_affinity(affinity), 0.0);
        let cur_win_x = ox + cur_bb.x0 / s;
        let goal_win_x = preferred_x.unwrap_or(cur_win_x);
        let goal_lx = (goal_win_x - ox) * s;
        let (hit_byte, hit_aff, _) =
            flow.move_line_strict(drawn, to_affinity(affinity), down, Some(goal_lx))?;
        let byte = unelide(n.elided, hit_byte).min(content.len());
        Some(TextLineMove {
            byte: clamp_boundary(content, byte),
            affinity: from_affinity(hit_aff),
            x: goal_win_x,
        })
    }

    fn line_edge(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        end: bool,
    ) -> Option<TextGeomHit> {
        let (_, n, spec, flow) = self.resolve(key)?;
        let content = spec.content_str();
        if content.is_empty() {
            return Some(TextGeomHit { byte: 0, affinity: TextAffinity::Downstream });
        }
        let at = clamp_boundary(content, byte);
        let drawn = n.elided.map_or(at, |e| e.drawn(at, false));
        let (b, aff) = flow.line_edge_with_affinity(drawn, to_affinity(affinity), end);
        let b = unelide(n.elided, b).min(content.len());
        Some(TextGeomHit {
            byte: clamp_boundary(content, b),
            affinity: from_affinity(aff),
        })
    }
}

impl RuntimeCore {
    pub(super) fn resolve_live_node_in_tree(
        &self,
        index: Option<&KeyIndex>,
        key: &str,
        check_exiting: bool,
    ) -> Option<usize> {
        let pred = |i: usize| {
            if check_exiting {
                !self.subtree_exiting(i) && !self.subtree_unmounted(i)
            } else {
                self.tree.is_present(i)
            }
        };
        match index {
            Some(idx) => idx.first_where_tree(&self.tree, key, pred),
            None => key_index::scan_first_where_tree(&self.tree, key, pred),
        }
    }

    pub(super) fn text_caret_local_in_tree(
        &self,
        index: Option<&KeyIndex>,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        check_exiting: bool,
    ) -> Option<[f32; 4]> {
        let i = self.resolve_live_node_in_tree(index, key, check_exiting)?;
        let n = self.tree.node(i);
        let (spec, laid) = (&**n.text()?, n.text_layout()?);
        let flow = laid.view();
        let s = self.env.scale;
        let (w, h) = self.node_size(n);
        let [ox, oy] = links::origin(self.node_inset(n), spec, flow, [0.0, 0.0, w, h], s, 1.0);
        let (cx, cy, ch) = layout_caret_px(spec, flow, n.elided, byte, affinity, s);
        Some([ox + cx, oy + cy, 1.5, ch])
    }

    /// Resolves deferred [`Tx::text_geometry`] reads against the current laid-out tree.
    /// Called only after the frame's layout commit so reads never trigger re-entrant view
    /// rebuilds mid-dispatch. Any follow-up read queued inside a callback defers to next frame.
    #[cold]
    #[inline(never)]
    #[doc(hidden)]
    pub fn run_text_geom_reads(&mut self, app: &mut dyn AppDriver, tx: &mut Tx) -> bool {
        let reads = tx.take_cold(|cold| &mut cold.text_geom_reads);
        if reads.is_empty() {
            return false;
        }
        if !self.tree.is_empty() {
            self.tree.prepare_key_index(self.commit.commit_gen(), reads.len());
        }
        let mut ran = false;
        let mut ran_shared = false;
        for read in reads {
            let Some(f) = read.take() else { continue };
            let outer = (
                tx.live_only,
                tx.local_only,
                tx.commit,
                tx.asked_motion,
                tx.motion,
                tx.follow_edge,
                tx.color_motion,
            );
            tx.live_only = false;
            tx.local_only = false;
            let ok = self.run_guarded_handler(app, tx, |this, app, out| {
                let backend = RuntimeTextGeom::new(this);
                let geom = TextGeom::from_backend(&backend);
                f(app.states(), &geom, out);
            });
            let (cb_live, stayed_local) = (tx.live_only, tx.stays_local());
            (tx.live_only, tx.local_only) = (outer.0, outer.1);
            if !ok {
                self.commit.dirty = true;
                self.commit.note_state_mutated();
                ran_shared = true;
                ran = true;
                break;
            }
            if cb_live {
                (tx.commit, tx.asked_motion, tx.motion, tx.follow_edge, tx.color_motion) =
                    (outer.2, outer.3, outer.4, outer.5, outer.6);
            } else {
                self.commit.dirty = true;
                self.commit.note_state_mutated();
            }
            if !stayed_local {
                ran_shared = true;
            }
            ran = true;
        }
        if ran_shared {
            app.notify_state_changed();
        }
        let again = tx.take_cold(|cold| &mut cold.text_geom_reads);
        if !again.is_empty() {
            self.frame.pending.cold_mut().text_geom_reads.extend(again);
        }
        ran
    }
}
