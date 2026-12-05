//! Sound for a clip on Linux: a `cpal` output stream on PipeWire/PulseAudio (with ALSA
//! fallback), fed by the FFmpeg decoder and timed by the player's clock. Each audio callback
//! writes the samples for the moment they'll be heard, padding with silence or skipping ahead
//! when the clock moves, so picture and sound stay in sync without blocking either thread.

use super::machine::Anchor;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, FromSample, Host, HostId, SampleFormat, SizedSample, Stream, StreamConfig,
    SupportedBufferSize,
};
use rune_core::time::Instant;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Sound decoded ahead of what's heard; the decoder waits beyond it.
const AHEAD: f64 = 2.0;
/// How far video-clocked sound may drift before jumping back in line.
const SLOP: f64 = 0.08;
/// Fallback output latency when the audio host doesn't report playback timestamps.
const DEFAULT_LATENCY: Duration = Duration::from_millis(20);
/// Maximum plausible host latency before clamping.
const MAX_LATENCY: Duration = Duration::from_secs(2);
/// Contiguous chunk boundary snap tolerance in output frames (avoids 1-sample clicks).
const CONTIGUOUS_FRAMES: f64 = 1.5;

/// Negotiated device audio format for FFmpeg's resampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OutputSpec {
    pub channels: u16,
    pub rate: u32,
}

#[derive(Default)]
struct ClockState {
    /// Playhead anchor set by the state machine (none while paused, stalled or ended).
    anchor: Option<Anchor>,
    /// Heard-time anchor reported by the audio callback for audio-driven playback.
    heard: Option<Anchor>,
    /// Monotonic floor within the active playback generation so latency rises never regress time.
    max_heard: f64,
    /// Generation bumped on every `set()`, fencing stale callback `set_heard()` writes.
    generation: u64,
    /// True while an audio-driven output stream is live and will report `heard`.
    audio_driven: bool,
}

/// The playback clock the UI sets and sound follows: none while paused, stalled or ended.
#[derive(Default)]
pub(super) struct Clock {
    state: Mutex<ClockState>,
    gen_atomic: AtomicU64,
    changed: Condvar,
}

impl Clock {
    pub(super) fn set(&self, anchor: Option<Anchor>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.anchor = anchor;
        s.heard = None;
        s.max_heard = anchor.map_or(0.0, |a| a.pos);
        s.generation = s.generation.wrapping_add(1);
        self.gen_atomic.store(s.generation, Ordering::Release);
        drop(s);
        self.changed.notify_all();
    }

    pub(super) fn get(&self) -> Option<Anchor> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).anchor
    }

    fn snapshot(&self) -> (Option<Anchor>, u64) {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (s.anchor, s.generation)
    }

    fn is_gen(&self, generation: u64) -> bool {
        self.gen_atomic.load(Ordering::Acquire) == generation
    }

    fn set_audio_driven(&self, active: bool) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).audio_driven = active;
    }

    fn set_heard(&self, generation: u64, now: Instant, anchor: Anchor) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.generation == generation && s.anchor.is_some() {
            if let Some(prev) = s.heard {
                s.max_heard = s.max_heard.max(prev.position(now));
            }
            s.heard = Some(anchor);
        }
    }

    /// When the heard clock will reach `end`. For audio-driven output whose first callback hasn't
    /// reported a heard anchor yet, defers briefly instead of firing prematurely on the wall clock.
    pub(super) fn end_at(&self, end: f64, now: Instant) -> Option<Instant> {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let base = s.anchor?;
        if let Some(h) = s.heard {
            return Some(h.when(end));
        }
        if s.audio_driven && (base.rate - 1.0).abs() < 1e-6 {
            return Some(now + Duration::from_millis(20));
        }
        Some(base.when(end))
    }

    /// Media seconds heard at `now`, monotonically non-decreasing within a playback generation.
    pub(super) fn heard_position(&self, now: Instant) -> Option<f64> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let base = s.anchor?;
        if let Some(h) = s.heard {
            let pos = h.position(now).max(s.max_heard);
            s.max_heard = pos;
            return Some(pos);
        }
        if s.audio_driven && (base.rate - 1.0).abs() < 1e-6 {
            Some(s.max_heard)
        } else {
            let pos = base.position(now).max(s.max_heard);
            s.max_heard = pos;
            Some(pos)
        }
    }

    fn wait_change(&self, expected_running: bool, patience: Duration) {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let running = guard.anchor.is_some_and(|a| (a.rate - 1.0).abs() < 1e-6);
        if running == expected_running {
            self.changed.wait_timeout(guard, patience).ok();
        }
    }
}

struct Chunk {
    pts: f64,
    samples: Vec<f32>,
}

#[derive(Default)]
struct Feed {
    chunks: VecDeque<Chunk>,
    /// Interleaved samples buffered.
    samples: usize,
    gain: f32,
    stop: bool,
    eof: bool,
    /// `(clock_generation, media_seconds)` of the next sample the device gets.
    /// Automatically invalidated whenever `Clock::set` bumps the generation.
    cursor: Option<(u64, f64)>,
}

/// A clip's sound output; dropping it stops the stream.
pub(super) struct Output {
    feed: Arc<Mutex<Feed>>,
    clock: Arc<Clock>,
    spec: OutputSpec,
}

impl Output {
    pub(super) fn open(clock: Arc<Clock>, audio_driven: bool) -> Result<Self, String> {
        let feed = Arc::new(Mutex::new(Feed { gain: 1.0, ..Feed::default() }));
        let (thread_feed, thread_clock) = (feed.clone(), clock.clone());
        let (ready, started) = std::sync::mpsc::sync_channel::<Result<OutputSpec, String>>(1);
        std::thread::Builder::new()
            .name("rune-video-sound".into())
            .spawn(move || {
                match open_stream(thread_feed.clone(), thread_clock.clone(), audio_driven) {
                    Ok((stream, spec)) => {
                        ready.send(Ok(spec)).ok();
                        drive_stream(stream, &thread_feed, &thread_clock);
                    }
                    Err(e) => {
                        ready.send(Err(e)).ok();
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let spec = started.recv().map_err(|_| "the sound thread stopped".to_string())??;
        if audio_driven {
            clock.set_audio_driven(true);
        }
        Ok(Self { feed, clock, spec })
    }

    pub(super) fn spec(&self) -> OutputSpec {
        self.spec
    }

    /// Queues interleaved float samples at `pts` seconds; sound before `skip_before` is dropped.
    pub(super) fn push(&self, samples: Vec<f32>, pts: f64, skip_before: f64) {
        let channels = usize::from(self.spec.channels).max(1);
        let rate = f64::from(self.spec.rate);
        let end = pts + (samples.len() / channels) as f64 / rate;
        if samples.is_empty() || end <= skip_before {
            return;
        }
        let mut feed = self.feed.lock().unwrap_or_else(|e| e.into_inner());
        feed.samples += samples.len();
        feed.chunks.push_back(Chunk { pts, samples });
    }

    /// Forgets queued sound (a seek).
    pub(super) fn flush(&self) {
        let mut feed = self.feed.lock().unwrap_or_else(|e| e.into_inner());
        feed.chunks.clear();
        feed.samples = 0;
        feed.cursor = None;
        feed.eof = false;
    }

    pub(super) fn set_eof(&self, eof: bool) {
        self.feed.lock().unwrap_or_else(|e| e.into_inner()).eof = eof;
    }

    pub(super) fn set_gain(&self, gain: f32) {
        self.feed.lock().unwrap_or_else(|e| e.into_inner()).gain = gain.clamp(0.0, 1.0);
    }

    /// Seconds of decoded audio currently buffered for output.
    pub(super) fn buffered_seconds(&self) -> f64 {
        let per_second = f64::from(self.spec.rate) * f64::from(self.spec.channels).max(1.0);
        self.feed.lock().unwrap_or_else(|e| e.into_inner()).samples as f64 / per_second
    }

    /// Enough is queued; the decoder may wait.
    pub(super) fn full(&self) -> bool {
        self.buffered_seconds() >= AHEAD
    }

    /// Nothing plays: paused, stalled or ended.
    pub(super) fn idle(&self) -> bool {
        self.clock.get().is_none()
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.clock.set_audio_driven(false);
        self.feed.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
        self.clock.changed.notify_all();
    }
}

fn open_stream(
    feed: Arc<Mutex<Feed>>,
    clock: Arc<Clock>,
    audio_driven: bool,
) -> Result<(Stream, OutputSpec), String> {
    let mut last_err = None;
    for id in [HostId::PulseAudio, HostId::Alsa] {
        match cpal::host_from_id(id)
            .map_err(|e| e.to_string())
            .and_then(|host| open_stream_on(&host, feed.clone(), clock.clone(), audio_driven))
        {
            Ok(opened) => return Ok(opened),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| "no sound output device".into()))
}

fn open_stream_on(
    host: &Host,
    feed: Arc<Mutex<Feed>>,
    clock: Arc<Clock>,
    audio_driven: bool,
) -> Result<(Stream, OutputSpec), String> {
    let device = host.default_output_device().ok_or("no sound output device")?;
    let supported = device
        .default_output_config()
        .map_err(|e| format!("no default sound output config: {e}"))?;
    let sample_format = supported.sample_format();
    let buffer_range = *supported.buffer_size();
    let base_config: StreamConfig = supported.into();
    let spec = OutputSpec {
        channels: base_config.channels.clamp(1, 8),
        rate: base_config.sample_rate,
    };
    let desired_frames = (spec.rate / 50).clamp(256, 2048);
    let preferred_buf = match buffer_range {
        SupportedBufferSize::Range { min, max } => {
            Some(BufferSize::Fixed(desired_frames.clamp(min, max)))
        }
        SupportedBufferSize::Unknown => None,
    };
    let build = |buf_size| {
        let config = StreamConfig { channels: spec.channels, buffer_size: buf_size, ..base_config };
        match sample_format {
            SampleFormat::F32 => {
                build_typed_stream::<f32>(&device, config, spec, feed.clone(), clock.clone(), audio_driven)
            }
            SampleFormat::I16 => {
                build_typed_stream::<i16>(&device, config, spec, feed.clone(), clock.clone(), audio_driven)
            }
            SampleFormat::U16 => {
                build_typed_stream::<u16>(&device, config, spec, feed.clone(), clock.clone(), audio_driven)
            }
            SampleFormat::I32 => {
                build_typed_stream::<i32>(&device, config, spec, feed.clone(), clock.clone(), audio_driven)
            }
            other => Err(format!("unsupported audio output sample format: {other:?}")),
        }
    };
    let stream = match preferred_buf {
        Some(fixed) => build(fixed).or_else(|_| build(BufferSize::Default))?,
        None => build(BufferSize::Default)?,
    };
    stream.pause().ok();
    Ok((stream, spec))
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    spec: OutputSpec,
    feed: Arc<Mutex<Feed>>,
    clock: Arc<Clock>,
    audio_driven: bool,
) -> Result<Stream, String>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(spec.channels);
    let rate = f64::from(spec.rate);
    let mut scratch = Vec::<f32>::new();
    device
        .build_output_stream(
            config,
            move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
                let (anchor, clock_gen) = clock.snapshot();
                let Some(anchor) = anchor.filter(|a| (a.rate - 1.0).abs() < 1e-6) else {
                    out.fill(T::EQUILIBRIUM);
                    return;
                };
                let raw = info.timestamp().playback.duration_since(info.timestamp().callback);
                let latency = if raw > Duration::ZERO {
                    raw.min(MAX_LATENCY)
                } else {
                    DEFAULT_LATENCY
                };
                let now = rune_core::time::now();
                scratch.resize(out.len(), 0.0);
                let heard_start = {
                    let mut guard = feed.lock().unwrap_or_else(|e| e.into_inner());
                    if !clock.is_gen(clock_gen) {
                        out.fill(T::EQUILIBRIUM);
                        return;
                    }
                    let res = if audio_driven {
                        fill_continuous(
                            &mut guard,
                            &mut scratch,
                            channels,
                            rate,
                            clock_gen,
                            anchor.pos,
                        )
                    } else {
                        fill_synced(
                            &mut guard,
                            &mut scratch,
                            channels,
                            rate,
                            clock_gen,
                            anchor.position(now + latency),
                        );
                        None
                    };
                    if !clock.is_gen(clock_gen) {
                        guard.cursor = None;
                        out.fill(T::EQUILIBRIUM);
                        return;
                    }
                    res
                };
                if let Some(pos) = heard_start {
                    clock.set_heard(clock_gen, now, Anchor { at: now + latency, pos, rate: 1.0 });
                }
                for (dst, &src) in out.iter_mut().zip(&scratch) {
                    *dst = T::from_sample(src.clamp(-1.0, 1.0));
                }
            },
            |err| eprintln!("rune: audio output error: {err}"),
            None,
        )
        .map_err(|e| format!("open sound output stream: {e}"))
}

fn drive_stream(stream: Stream, feed: &Mutex<Feed>, clock: &Clock) {
    let mut playing = false;
    loop {
        if feed.lock().unwrap_or_else(|e| e.into_inner()).stop {
            break;
        }
        let want_play = clock.get().is_some_and(|a| (a.rate - 1.0).abs() < 1e-6);
        if want_play && !playing {
            if stream.play().is_ok() {
                playing = true;
            }
        } else if !want_play && playing {
            stream.pause().ok();
            playing = false;
            feed.lock().unwrap_or_else(|e| e.into_inner()).cursor = None;
        }
        clock.wait_change(playing, Duration::from_millis(250));
    }
    stream.pause().ok();
}

/// Copies up to `out.len() / channels` frames from `feed.chunks` starting at `cursor`.
/// Returns `(written_frames, underran)`.
fn drain_chunks(
    feed: &mut Feed,
    out: &mut [f32],
    channels: usize,
    rate: f64,
    cursor: &mut f64,
    advance_on_empty: bool,
) -> (usize, bool) {
    let frames = out.len() / channels;
    let mut written = 0;
    while written < frames {
        while let Some(c) = feed.chunks.front() {
            let end = c.pts + (c.samples.len() / channels) as f64 / rate;
            if end > *cursor + 0.5 / rate {
                break;
            }
            feed.samples -= c.samples.len();
            feed.chunks.pop_front();
        }
        let Some(chunk) = feed.chunks.front() else {
            out[written * channels..].fill(0.0);
            if advance_on_empty {
                *cursor += (frames - written) as f64 / rate;
            }
            return (written, !advance_on_empty);
        };
        let delta_frames = (*cursor - chunk.pts) * rate;
        let start = if delta_frames.abs() <= CONTIGUOUS_FRAMES {
            0i64
        } else {
            delta_frames.round() as i64
        };
        let n = if start < 0 {
            let n = ((-start) as usize).min(frames - written);
            out[written * channels..(written + n) * channels].fill(0.0);
            n
        } else {
            let start = start as usize;
            let available = (chunk.samples.len() / channels).saturating_sub(start);
            if available == 0 {
                if let Some(c) = feed.chunks.pop_front() {
                    feed.samples -= c.samples.len();
                }
                continue;
            }
            let n = available.min(frames - written);
            let gain = feed.gain;
            for (o, s) in out[written * channels..(written + n) * channels]
                .iter_mut()
                .zip(&chunk.samples[start * channels..])
            {
                *o = s * gain;
            }
            n
        };
        written += n;
        *cursor += n as f64 / rate;
    }
    (written, false)
}

/// Audio-driven playback: streams decoded samples continuously from `start_pos` without clock
/// resets, returning the media time of `out[0]` when audio (or post-EOF drain) advanced.
fn fill_continuous(
    feed: &mut Feed,
    out: &mut [f32],
    channels: usize,
    rate: f64,
    clock_gen: u64,
    start_pos: f64,
) -> Option<f64> {
    let mut cursor = match feed.cursor.filter(|&(g, _)| g == clock_gen).map(|(_, c)| c) {
        Some(c) => c,
        None => match feed.chunks.front() {
            Some(c) if c.pts > start_pos && c.pts - start_pos <= 0.15 => c.pts,
            _ => start_pos,
        },
    };
    let start_cursor = cursor;
    let (written, underran) = drain_chunks(feed, out, channels, rate, &mut cursor, feed.eof);
    feed.cursor = Some((clock_gen, cursor));
    if written > 0 || feed.eof || !underran { Some(start_cursor) } else { None }
}

/// Video-synced playback: writes `out` with sound from media time `want` on, in line with the
/// video clock without jumping backwards into already-popped chunks.
fn fill_synced(
    feed: &mut Feed,
    out: &mut [f32],
    channels: usize,
    rate: f64,
    clock_gen: u64,
    want: f64,
) {
    let mut cursor = match feed.cursor.filter(|&(g, _)| g == clock_gen).map(|(_, c)| c) {
        Some(c) if (c - want).abs() < SLOP => c,
        Some(c) if want < c => match feed.chunks.front() {
            Some(front) if want < front.pts && c >= front.pts => c,
            _ => want,
        },
        _ => want,
    };
    drain_chunks(feed, out, channels, rate, &mut cursor, true);
    feed.cursor = Some((clock_gen, cursor));
}
