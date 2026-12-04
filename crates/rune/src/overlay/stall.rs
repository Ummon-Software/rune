//! A shown Wayland layer overlay whose compositor stops answering its `wl_surface.frame`
//! callbacks, or stops giving back its buffers so every drawable times out. The last frame it
//! presented stays on screen and every change waits, so the overlay looks frozen however its
//! state moves. Once a frame to draw has waited `limit`, the overlay makes its layer surface
//! again, as a new display does. A remade surface that still gets no answer (its output asleep)
//! waits twice as long the next time, up to `MAX`; an answered callback starts the wait over.

use std::time::Duration;

use crate::machine::Effects;
use crate::time::Instant;

/// The first wait. A compositor answers a painted surface within a refresh.
pub(super) const BASE: Duration = Duration::from_secs(2);
pub(super) const MAX: Duration = Duration::from_secs(32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// The surface hasn't presented since it was made.
    Fresh,
    /// It presented, and no frame waits on that frame's callback.
    Sent,
    /// A frame to draw waits; past `due` the surface is remade. `on_callback`: it waits on the
    /// last frame's callback, which answering ends. A timed-out drawable waits for a present.
    Waiting { due: Instant, on_callback: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stall {
    phase: Phase,
    /// How long the next frame may wait.
    limit: Duration,
}

impl Default for Stall {
    fn default() -> Self { Stall { phase: Phase::Fresh, limit: BASE } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StallEvent {
    /// A new surface was made.
    Made,
    /// A frame presented. Only a callback answered since the last can let a surface's second.
    Presented,
    /// A frame turn found no callback outstanding.
    Answered,
    /// A frame to draw waits on the last frame's callback at `now`: one that came, or the next
    /// frame of motion just presented, which sleeps until the callback answers.
    Blocked { now: Instant },
    /// A frame to draw got no drawable in time at `now`.
    #[cfg_attr(not(all(unix, not(target_os = "macos"), not(target_os = "ios"), not(target_os = "android"))), allow(dead_code))]
    TimedOut { now: Instant },
    /// The overlay woke at `now`.
    Lapsed { now: Instant },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StallEffect {
    /// Destroy the layer surface and make it again: a frame waited `waited` unanswered.
    Remake { waited: Duration },
}

impl Stall {
    pub(super) fn step(&mut self, event: StallEvent) -> Effects<StallEffect> {
        match (self.phase, event) {
            (_, StallEvent::Made) => self.phase = Phase::Fresh,
            (Phase::Fresh, StallEvent::Presented) => self.phase = Phase::Sent,
            (Phase::Sent | Phase::Waiting { .. }, StallEvent::Presented)
            | (Phase::Sent | Phase::Waiting { on_callback: true, .. }, StallEvent::Answered) => {
                self.phase = Phase::Sent;
                self.limit = BASE;
            }
            (Phase::Sent, StallEvent::Blocked { now }) => self.phase = Phase::Waiting { due: now + self.limit, on_callback: true },
            (Phase::Fresh | Phase::Sent, StallEvent::TimedOut { now }) => {
                self.phase = Phase::Waiting { due: now + self.limit, on_callback: false };
            }
            (Phase::Waiting { due, .. }, StallEvent::Lapsed { now }) if due <= now => {
                let waited = self.limit;
                self.phase = Phase::Fresh;
                self.limit = (self.limit * 2).min(MAX);
                return Effects::one(StallEffect::Remake { waited });
            }
            _ => {}
        }
        Effects::none()
    }

    /// When a waiting frame's surface is remade.
    pub(super) fn deadline(&self) -> Option<Instant> {
        match self.phase {
            Phase::Waiting { due, .. } => Some(due),
            Phase::Fresh | Phase::Sent => None,
        }
    }
}
