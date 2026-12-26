//! Read-only text geometry query types (`TextAffinity`, `TextGeomHit`, `TextLineMove`,
//! `TextGeom`) and the deferred post-layout read entry queued on [`Tx`](crate::Tx).

use std::cell::Cell;
use std::rc::Rc;

use crate::Tx;

/// Which side of a byte boundary a caret sits on at a soft line wrap or bidi boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextAffinity {
    Upstream,
    #[default]
    Downstream,
}

/// A byte offset and affinity returned by hit-testing or line-edge lookup on [`TextGeom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextGeomHit {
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

/// Runtime-side query implementation behind [`TextGeom`].
#[doc(hidden)]
pub trait TextGeomBackend {
    fn rect(&self, key: &str) -> Option<[f32; 4]>;
    fn scroll_y(&self, key: &str) -> Option<(f32, f32)>;
    fn hit_test(&self, key: &str, x: f32, y: f32) -> Option<TextGeomHit>;
    fn hit_line_x(&self, key: &str, first_line: bool, x: f32) -> Option<TextGeomHit>;
    fn caret_rect(&self, key: &str, byte: usize, affinity: TextAffinity) -> Option<[f32; 4]>;
    fn move_line(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        down: bool,
        preferred_x: Option<f32>,
    ) -> Option<TextLineMove>;
    fn line_edge(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        end: bool,
    ) -> Option<TextGeomHit>;
}

/// Read-only view of mounted text layouts for the current frame.
pub struct TextGeom<'a>(&'a dyn TextGeomBackend);

impl<'a> TextGeom<'a> {
    #[inline]
    #[doc(hidden)]
    pub fn from_backend(backend: &'a dyn TextGeomBackend) -> Self {
        Self(backend)
    }

    /// Mounted element's laid-out rect `[x, y, w, h]` in window points (after scrolling).
    #[inline]
    pub fn rect(&self, key: &str) -> Option<[f32; 4]> {
        self.0.rect(key)
    }

    /// Scroll viewport's current vertical offset and max offset `(offset_y, max_y)`.
    #[inline]
    pub fn scroll_y(&self, key: &str) -> Option<(f32, f32)> {
        self.0.scroll_y(key)
    }

    /// Hit-tests window point `(x, y)` inside text element `key` to content byte and affinity.
    #[inline]
    pub fn hit_test(&self, key: &str, x: f32, y: f32) -> Option<TextGeomHit> {
        self.0.hit_test(key, x, y)
    }

    /// Hits the first (`first_line`) or last (`!first_line`) visual line of `key` at window `x`.
    #[inline]
    pub fn hit_line_x(&self, key: &str, first_line: bool, x: f32) -> Option<TextGeomHit> {
        self.0.hit_line_x(key, first_line, x)
    }

    /// Caret rectangle `[x, y, w, h]` in window points (after scrolling).
    #[inline]
    pub fn caret_rect(&self, key: &str, byte: usize, affinity: TextAffinity) -> Option<[f32; 4]> {
        self.0.caret_rect(key, byte, affinity)
    }

    /// Moves one visual line up (`!down`) or down (`down`) inside `key`, preserving
    /// `preferred_x` (window points). Returns `None` when already on the first visual line
    /// moving up or the last visual line moving down so callers can cross to an adjacent block.
    #[inline]
    pub fn move_line(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        down: bool,
        preferred_x: Option<f32>,
    ) -> Option<TextLineMove> {
        self.0.move_line(key, byte, affinity, down, preferred_x)
    }

    /// Start (`!end`) or end (`end`) of the visual line containing `(byte, affinity)`.
    #[inline]
    pub fn line_edge(
        &self,
        key: &str,
        byte: usize,
        affinity: TextAffinity,
        end: bool,
    ) -> Option<TextGeomHit> {
        self.0.line_edge(key, byte, affinity, end)
    }
}

#[doc(hidden)]
pub type TextGeomFn = Box<dyn FnOnce(crate::states::States<'_>, &TextGeom<'_>, &mut Tx)>;

#[derive(Clone)]
#[doc(hidden)]
pub struct TextGeomRead {
    f: Rc<Cell<Option<TextGeomFn>>>,
}

impl TextGeomRead {
    #[inline]
    #[doc(hidden)]
    pub fn new(f: TextGeomFn) -> Self {
        Self { f: Rc::new(Cell::new(Some(f))) }
    }

    #[inline]
    #[doc(hidden)]
    pub fn take(&self) -> Option<TextGeomFn> {
        self.f.take()
    }
}

impl std::fmt::Debug for TextGeomRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TextGeomRead")
    }
}
