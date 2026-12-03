//! The winit event loop. Owns the frame source and face provider. On `resumed` it builds the
//! window, Vulkan device (Aspire's `runtime`), swapchain, and compositor renderer (with the MSDF atlases). Each
//! `RedrawRequested` grabs a frame, detects faces, and tracks them (coast/smooth). It turns each track
//! into a per-face mask instance with a time-based ring phase, then composites. Esc/Space or the
//! window close button exits.

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::error::{Context as _, Error};
use ash::vk;
use runtime::{DeviceDesc, Gpu, Instance, InstanceDesc, Probe, Swapchain, Validation};
use tracing_subscriber::filter::LevelFilter;
use triomphe::ThinArc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::capture::{Frame, FrameSource};
use crate::detect::smooth::MIN_DT;
use crate::detect::track::{TrackOutput, Tracker, TrackerParams};
use crate::detect::{Detection, FaceProvider};
use crate::gpu::exit::{ExitReason, exit_report};
use crate::gpu::renderer::{DrawOutcome, Renderer};
use crate::logo;
use core_utils::num::{float_to_int, u32_to_f32, u32_to_usize};
use crate::silhouette;
use crate::overlay::{
    DEFAULT_COVER_SCALE, FaceInstance, LOGO_FACE, LOGO_INK, composite_pixel, face_instance, pack_faces_padded,
};

/// One frame handed to the background detector.
struct DetectionInput {
    rgb: ThinArc<(), u8>,
    width: u32,
    height: u32,
    elapsed: f32,
}

/// Runs `provider` on a background thread, so detection cadence is independent of the render rate. It
/// takes the latest frame off `in_rx` (capacity 1, so stale frames are simply skipped) and posts
/// detections to `out_tx`. Returns the submit/receive ends for the render loop.
fn spawn_detector(
    mut provider: Box<dyn FaceProvider>,
) -> (SyncSender<DetectionInput>, Receiver<Vec<Detection>>, JoinHandle<()>) {
    let (in_tx, in_rx) = sync_channel::<DetectionInput>(1);
    let (out_tx, out_rx) = sync_channel::<Vec<Detection>>(1);
    let handle: JoinHandle<()> = std::thread::spawn(move || {
        while let Ok(input) = in_rx.recv() {
            match provider.detect_frame(&input.rgb.slice, input.width, input.height, input.elapsed) {
                Ok(dets) => {
                    let _ = out_tx.try_send(dets);
                }
                Err(e) => eprintln!("detection failed: {e:#}"),
            }
        }
    });
    (in_tx, out_rx, handle)
}

// The Vulkan application name and window-title prefix.
const APP_NAME: &str = "LaughingMan";
const FPS_REPORT_INTERVAL: Duration = Duration::from_millis(500);
// Procedural MSDF atlas size and distance range (the synthetic logo stand-in).
const MSDF_SIZE: u32 = 256;
const MSDF_RANGE: f32 = 16.0;
const RING_TEETH: u32 = 12;
/// Ring spin rate (radians/second). Negative = counter-clockwise. The magnitude ≈ 0.1 rev/s (a slow spin).
pub const DEFAULT_RING_OMEGA: f32 = -0.6;

/// The live render state, built once the window exists. Field order is the drop order: renderer
/// → swapchain → gpu → window. The renderer and swapchain hand their objects back to the gpu, and the
/// gpu's instance destroys the surface before it lets go of its own handle to the window.
struct State {
    renderer: Renderer,
    swapchain: Swapchain,
    gpu: Gpu,
    window: Arc<Window>,
    needs_recreate: bool,
    frames: u32,
    last_report: Instant,
    presented: u32,
    start: Instant,
    last_frame: Instant,
    // The MSDF atlas side length and baked range (loaded or procedural), for the per-face AA range.
    msdf_size: u32,
    msdf_range: f32,
    // CPU copies of the composited atlases (static with its 3-level alpha, text) + the ring pivot,
    // kept so the `S` key can composite a screenshot on the CPU via `overlay::composite_pixel`.
    static_atlas: Vec<u8>,
    text_atlas: Vec<u8>,
    ring_pivot: (f32, f32),
    is_screenshot_requested: bool,
}

/// The winit application: frame source, background detector channels, tracker, and render state.
struct App {
    source: Box<dyn FrameSource>,
    detect_in: SyncSender<DetectionInput>,
    detect_out: Receiver<Vec<Detection>>,
    _detector: JoinHandle<()>,
    tracker: Tracker,
    ring_omega: f32,
    title_index: u32,
    app_name: CString,
    max_frames: Option<u32>,
    // Baked MTSDF atlas PNGs. When both are set, the app composites the real logo, else a placeholder.
    logo_static: Option<PathBuf>,
    logo_text: Option<PathBuf>,
    logo_front: Option<PathBuf>,
    state: Option<State>,
    launched: Instant,
    exit_reason: Option<ExitReason>,
}

/// The baked atlas PNG of each logo layer. If a layer is not set, the app uses the placeholder.
pub struct LogoPaths {
    pub static_layer: Option<PathBuf>,
    pub text: Option<PathBuf>,
    pub front: Option<PathBuf>,
}

/// Opens a window and runs the capture → detect → track → composite pipeline until the user quits
/// (or `max_frames` frames are presented). `faces` supplies detections (real detector or demo).
pub fn present_window(
    source: Box<dyn FrameSource>,
    faces: Box<dyn FaceProvider>,
    title_index: u32,
    ring_omega: f32,
    logos: LogoPaths,
    max_frames: Option<u32>,
) -> crate::error::Result<()> {
    if cfg!(debug_assertions) {
        // The validation layer's warnings and errors reach `tracing` through runtime. Print them to stderr.
        let subscriber = tracing_subscriber::fmt().with_writer(std::io::stderr).with_max_level(LevelFilter::WARN);
        if subscriber.try_init().is_err() {
            eprintln!("a tracing subscriber is already set; validation messages go to it");
        }
    }
    let event_loop: EventLoop<()> = EventLoop::new().context("creating the winit event loop")?;
    // Poll, not Wait: a live video feed must redraw every frame, not only on input events.
    event_loop.set_control_flow(ControlFlow::Poll);
    let (detect_in, detect_out, detector) = spawn_detector(faces);
    let mut app: App = App {
        source,
        detect_in,
        detect_out,
        _detector: detector,
        tracker: Tracker::new(TrackerParams::default()),
        ring_omega,
        title_index,
        app_name: CString::new(APP_NAME).context("app name")?,
        max_frames,
        logo_static: logos.static_layer,
        logo_text: logos.text,
        logo_front: logos.front,
        state: None,
        launched: Instant::now(),
        exit_reason: None,
    };
    let ran: Result<(), winit::error::EventLoopError> = event_loop.run_app(&mut app);
    let presented: u32 = app.state.as_ref().map_or(0, |state| state.presented);
    println!("{}", exit_report(app.exit_reason, presented, app.launched.elapsed()));
    ran.context("running the event loop")?;
    Ok(())
}

impl Drop for State {
    fn drop(&mut self) {
        // Reclaim the last frame before the fields drop, so the device does not leak its fence.
        if let Err(e) = self.renderer.finish(&self.gpu) {
            eprintln!("final frame wait failed: {e:#}");
        }
    }
}

// The Vulkan device for `window`: its surface extensions, the validation layer in debug builds when it
// is installed, and a graphics queue that can present to the window.
fn open_gpu(window: &Arc<Window>, app_name: &CStr) -> crate::error::Result<Gpu> {
    let extensions: Vec<&CStr> = runtime::window_extensions(window.as_ref()).context("querying the surface extensions")?;
    let validation: Validation = if cfg!(debug_assertions) { Validation::IfInstalled } else { Validation::Off };
    let desc: InstanceDesc<'_> = InstanceDesc { app_name: Some(app_name), extensions: &extensions, validation };
    let mut instance: Instance = ready(Instance::probe_with(&desc).context("creating the Vulkan instance")?)?;
    instance.attach_window(Arc::clone(window)).context("creating the window surface")?;
    let device: DeviceDesc<'_> = DeviceDesc { queue_flags: vk::QueueFlags::GRAPHICS, ..DeviceDesc::default() };
    ready(Gpu::open(instance, &device).context("opening the Vulkan device")?)
}

// The probed value, or an error that names why Vulkan is not usable here.
fn ready<T>(probe: Probe<T>) -> crate::error::Result<T> {
    match probe {
        Probe::Ready(value) => Ok(value),
        Probe::Absent(reason) => Err(Error::msg(format!("no usable Vulkan device with a graphics+present queue: {reason}"))),
    }
}

/// The static + text atlases to composite: texels, side length, and the MSDF range they carry.
struct Atlases {
    static_rgba: Vec<u8>,
    text_rgba: Vec<u8>,
    size: u32,
    range: f32,
}

// A baked atlas's range. Atlases baked before the range was recorded get the bake default.
fn baked_range(atlas: &logo::Atlas, path: &Path) -> f32 {
    atlas.range.unwrap_or_else(|| {
        eprintln!(
            "{} records no MSDF range; assuming the bake default {}. Re-bake it with `laughing-bake` to record it.",
            path.display(),
            logo::DEFAULT_ATLAS_RANGE
        );
        logo::DEFAULT_ATLAS_RANGE
    })
}

// Resolves the two MSDF atlases: the baked PNGs when both paths are given (the real logo), else the
// procedural placeholder.
fn resolve_atlases(logo_static: Option<&Path>, logo_text: Option<&Path>) -> crate::error::Result<Atlases> {
    match (logo_static, logo_text) {
        (Some(s), Some(t)) => {
            let static_atlas: logo::Atlas = logo::load_atlas(s)?;
            let text_atlas: logo::Atlas = logo::load_atlas(t)?;
            let (ss, ts) = (static_atlas.size, text_atlas.size);
            if ss != ts {
                return Err(Error::msg(format!("static atlas is {ss}px but text atlas is {ts}px; bake both at one --size")));
            }
            let (sr, tr) = (baked_range(&static_atlas, s), baked_range(&text_atlas, t));
            if sr.to_bits() != tr.to_bits() {
                return Err(Error::msg(format!("static atlas has range {sr} but text atlas has {tr}; bake both at one --range")));
            }
            Ok(Atlases { static_rgba: static_atlas.rgba, text_rgba: text_atlas.rgba, size: ss, range: sr })
        }
        // A single combined logo atlas (e.g. the whole laugh.svg): static-only, with a blank ring layer.
        (Some(s), None) => {
            let static_atlas: logo::Atlas = logo::load_atlas(s)?;
            let range: f32 = baked_range(&static_atlas, s);
            let size: u32 = static_atlas.size;
            Ok(Atlases { static_rgba: static_atlas.rgba, text_rgba: logo::blank_atlas(size), size, range })
        }
        _ => {
            eprintln!(
                "no --logo-static supplied: using a PROCEDURAL placeholder, not the real Laughing \
                 Man art. Bake the logo SVG with `laughing-bake` and pass it via --logo-static."
            );
            Ok(Atlases {
                static_rgba: logo::synthetic_static(MSDF_SIZE, MSDF_RANGE),
                text_rgba: logo::synthetic_text(MSDF_SIZE, MSDF_RANGE, RING_TEETH),
                size: MSDF_SIZE,
                range: MSDF_RANGE,
            })
        }
    }
}

// The mask instances for this frame's tracks, AA-scaled for a `size`-texel atlas baked at `range`.
fn face_instances(tracks: &[TrackOutput], size: u32, range: f32, ring_phase: f32) -> Vec<FaceInstance> {
    let atlas: f32 = u32_to_f32(size);
    tracks
        .iter()
        .map(|t| {
            let det: Detection = Detection { bbox: t.bbox, score: 1.0, landmarks: t.landmarks };
            face_instance(&det, DEFAULT_COVER_SCALE, atlas, range, ring_phase, t.fade)
        })
        .collect()
}

// Composites the mask over `frame` on the CPU into an RGBA image. It reuses `overlay::composite_pixel`,
// the verified mirror of the compositor shader. It captures the full-resolution video frame *with* the
// overlay (unlike a window grab, no letterbox bars). Nearest atlas samples make the MSDF edges
// marginally harder than the GPU's, but the composite matches.
fn composite_frame(
    frame: &Frame,
    faces: &[FaceInstance],
    static_atlas: &[u8],
    text_atlas: &[u8],
    size: u32,
    pivot: (f32, f32),
) -> image::RgbaImage {
    let s: f32 = u32_to_f32(size);
    let texel = |u: f32, v: f32| -> usize {
        let x: u32 = float_to_int(u.clamp(0.0, 1.0) * (s - 1.0));
        let y: u32 = float_to_int(v.clamp(0.0, 1.0) * (s - 1.0));
        u32_to_usize((y * size + x) * 4)
    };
    let sample_static = |u: f32, v: f32| -> [f32; 4] {
        let i: usize = texel(u, v);
        [
            f32::from(static_atlas[i]) / 255.0,
            f32::from(static_atlas[i + 1]) / 255.0,
            f32::from(static_atlas[i + 2]) / 255.0,
            f32::from(static_atlas[i + 3]) / 255.0,
        ]
    };
    let sample_text = |u: f32, v: f32| -> [f32; 3] {
        let i: usize = texel(u, v);
        [f32::from(text_atlas[i]) / 255.0, f32::from(text_atlas[i + 1]) / 255.0, f32::from(text_atlas[i + 2]) / 255.0]
    };

    let (w, h) = (frame.width, frame.height);
    let mut img: image::RgbaImage = image::RgbaImage::new(w, h);
    for py in 0..h {
        for px in 0..w {
            let vi: usize = u32_to_usize((py * w + px) * 3);
            let video: [f32; 3] = [
                f32::from(frame.rgb[vi]) / 255.0,
                f32::from(frame.rgb[vi + 1]) / 255.0,
                f32::from(frame.rgb[vi + 2]) / 255.0,
            ];
            let out: [f32; 3] = composite_pixel(video, faces, (u32_to_f32(px), u32_to_f32(py)), (LOGO_FACE, LOGO_INK), pivot, sample_static, sample_text);
            let q = |c: f32| float_to_int::<u8>(c.clamp(0.0, 1.0) * 255.0);
            img.put_pixel(px, py, image::Rgba([q(out[0]), q(out[1]), q(out[2]), 255]));
        }
    }
    img
}

// Composites the frame with the overlay and saves it as a `laugh_<timestamp>.png` under `dir`.
fn save_screenshot(
    frame: &Frame,
    faces: &[FaceInstance],
    static_atlas: &[u8],
    text_atlas: &[u8],
    size: u32,
    pivot: (f32, f32),
    dir: &std::path::Path,
) -> crate::error::Result<std::path::PathBuf> {
    let img: image::RgbaImage = composite_frame(frame, faces, static_atlas, text_atlas, size, pivot);
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let stamp: u128 = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let path: PathBuf = dir.join(format!("laugh_{stamp}.png"));
    img.save(&path).with_context(|| format!("saving {}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod screenshot_tests {
    use super::{composite_frame, save_screenshot};
    use crate::capture::Frame;
    use crate::detect::{Bbox, Detection};
    use core_utils::num::{u32_to_f32, u32_to_usize};
    use crate::overlay::{FaceInstance, face_instance};

    const SZ: u32 = 40;
    const ATLAS: u32 = 64;
    const GRAY: u8 = 100;

    // A 40x40 solid-gray frame, the silhouette-stamped synthetic atlases, and one face that fills the
    // frame (box 4..36 → centre 20,20). The face centre samples the white mask.
    fn scene() -> (Frame, [FaceInstance; 1], Vec<u8>, Vec<u8>) {
        let frame: Frame = Frame { width: SZ, height: SZ, rgb: vec![GRAY; u32_to_usize(SZ * SZ * 3)] };
        let mut static_atlas: Vec<u8> = crate::logo::synthetic_static(ATLAS, 8.0);
        crate::silhouette::stamp_silhouette(&mut static_atlas, ATLAS); // alpha := band-level face disc
        let text_atlas: Vec<u8> = crate::logo::blank_atlas(ATLAS);
        let det: Detection = Detection {
            bbox: Bbox { x1: 4.0, y1: 4.0, x2: 36.0, y2: 36.0 },
            score: 1.0,
            landmarks: [(14.0, 16.0), (26.0, 16.0), (20.0, 22.0), (16.0, 28.0), (24.0, 28.0)],
        };
        let faces: [FaceInstance; 1] = [face_instance(&det, 1.0, u32_to_f32(ATLAS), 8.0, 0.0, 1.0)];
        (frame, faces, static_atlas, text_atlas)
    }

    #[test]
    fn composite_frame_draws_the_overlay_over_the_video() {
        let (frame, faces, static_atlas, text_atlas) = scene();
        let img: image::RgbaImage = composite_frame(&frame, &faces, &static_atlas, &text_atlas, ATLAS, (0.5, 0.5));
        let center: &image::Rgba<u8> = img.get_pixel(SZ / 2, SZ / 2);
        let corner: &image::Rgba<u8> = img.get_pixel(0, 0);
        assert!(center[0] > 200 && center[1] > 200, "face centre shows the white mask: {center:?}");
        assert_eq!([corner[0], corner[1], corner[2]], [GRAY, GRAY, GRAY], "corner stays untouched video");
    }

    #[test]
    fn save_screenshot_writes_a_loadable_png_with_the_overlay() -> crate::error::Result<()> {
        use crate::error::Context as _;
        let (frame, faces, static_atlas, text_atlas) = scene();
        let dir: std::path::PathBuf = std::env::temp_dir().join("laughingman_screenshot_test");
        let path: std::path::PathBuf = save_screenshot(&frame, &faces, &static_atlas, &text_atlas, ATLAS, (0.5, 0.5), &dir).context("save screenshot")?;
        assert!(path.exists(), "the PNG was written");
        // Round-trip: it's a valid PNG at full frame resolution, with the overlay composited in.
        let loaded: image::RgbaImage = image::open(&path).context("open png")?.to_rgba8();
        assert_eq!(loaded.dimensions(), (SZ, SZ), "full frame resolution");
        let center: &image::Rgba<u8> = loaded.get_pixel(SZ / 2, SZ / 2);
        assert!(center[0] > 200 && center[1] > 200, "saved png has the mask: {center:?}");
        std::fs::remove_dir_all(&dir).ok();
        Ok(())
    }
}

impl App {
    // Records the first exit reason and asks the event loop to stop.
    fn exit(&mut self, event_loop: &ActiveEventLoop, reason: ExitReason) {
        self.exit_reason.get_or_insert(reason);
        event_loop.exit();
    }

    // Builds the window + Vulkan state + compositor renderer (with the procedural MSDF atlases).
    fn build_state(&mut self, event_loop: &ActiveEventLoop) -> crate::error::Result<State> {
        let attributes: winit::window::WindowAttributes = Window::default_attributes().with_title(APP_NAME);
        let window: Arc<Window> = Arc::new(event_loop.create_window(attributes).context("creating the window")?);

        let (cap_width, cap_height) = self.source.dimensions();
        let gpu: Gpu = open_gpu(&window, &self.app_name)?;
        let size: winit::dpi::PhysicalSize<u32> = window.inner_size();
        let extent: vk::Extent2D = vk::Extent2D { width: size.width, height: size.height };
        let swapchain: Swapchain = Swapchain::new(&gpu, extent)
            .context("creating the swapchain")?
            .context("surface extent is zero (minimized)")?;

        let Atlases { mut static_rgba, text_rgba, size: msdf_size, range: msdf_range } =
            resolve_atlases(self.logo_static.as_deref(), self.logo_text.as_deref())?;
        // Derive the white face silhouette into the static atlas's alpha. The returned circle centre
        // is the pivot the text ring spins around (offset from the atlas centre by the cap brim).
        let ring_pivot: (f32, f32) = silhouette::stamp_silhouette(&mut static_rgba, msdf_size);
        // If a front layer is supplied, mark where it occludes the ring (downgrades the face alpha to
        // the occluder level there). The app reads it only for its alpha and does not upload it to the GPU.
        if let Some(front_path) = &self.logo_front {
            let front: logo::Atlas = logo::load_atlas(front_path)?;
            if front.size != msdf_size {
                return Err(Error::msg(format!("front atlas is {}px but static/text are {msdf_size}px", front.size)));
            }
            silhouette::apply_occluder(&mut static_rgba, &front.rgba, msdf_size);
        }
        let renderer: Renderer = Renderer::new(
            &gpu,
            swapchain.format(),
            cap_width,
            cap_height,
            &crate::gpu::renderer::LogoAtlases {
                static_rgba: &static_rgba,
                text_rgba: &text_rgba,
                size: msdf_size,
                ring_pivot,
            },
        )?;

        let now: Instant = Instant::now();
        Ok(State {
            renderer,
            swapchain,
            gpu,
            window,
            needs_recreate: false,
            frames: 0,
            last_report: now,
            presented: 0,
            start: now,
            last_frame: now,
            msdf_size,
            msdf_range,
            static_atlas: static_rgba,
            text_atlas: text_rgba,
            ring_pivot,
            is_screenshot_requested: false,
        })
    }

    // One frame: capture → (async) detect → track → composite. The render rate is independent of
    // detection. Each frame submits the latest frame to the detector and applies the detections that
    // are ready. The tracker predicts (coasts) every frame. Returns `true` at `max_frames`.
    fn is_done_after_render(
        source: &mut dyn FrameSource,
        (detect_in, detect_out): (&SyncSender<DetectionInput>, &Receiver<Vec<Detection>>),
        tracker: &mut Tracker,
        ring_omega: f32,
        state: &mut State,
        title_index: u32,
        max_frames: Option<u32>,
    ) -> bool {
        if state.needs_recreate {
            let size: winit::dpi::PhysicalSize<u32> = state.window.inner_size();
            if size.width == 0 || size.height == 0 {
                return false;
            }
            let extent: vk::Extent2D = vk::Extent2D { width: size.width, height: size.height };
            match state.swapchain.recreate(&state.gpu, extent) {
                Ok(true) => state.needs_recreate = false,
                // A zero-area surface keeps the old swapchain. Try again next frame.
                Ok(false) => return false,
                Err(e) => {
                    eprintln!("swapchain recreate failed: {e:#}");
                    return false;
                }
            }
        }

        let frame: &Frame = match source.next_frame() {
            Ok(frame) => frame,
            Err(e) => {
                eprintln!("frame capture failed: {e:#}");
                return false;
            }
        };

        // `elapsed` drives the ring/demo, and `dt` drives the tracker.
        let now: Instant = Instant::now();
        let elapsed: f32 = state.start.elapsed().as_secs_f32();
        let dt: f32 = (now - state.last_frame).as_secs_f32().max(MIN_DT);
        state.last_frame = now;

        // Hand the latest frame to the background detector (skipped if it's still busy), and apply
        // any completed detection. On frames without a new result, `tracker.update(&[])` coasts.
        let _ = detect_in.try_send(DetectionInput {
            rgb: ThinArc::from_header_and_slice((), frame.rgb.as_slice()),
            width: frame.width,
            height: frame.height,
            elapsed,
        });
        let detections: Vec<Detection> = detect_out.try_recv().unwrap_or_default();
        let tracks: Vec<TrackOutput> = tracker.update(&detections, dt);

        let instances: Vec<FaceInstance> = face_instances(&tracks, state.msdf_size, state.msdf_range, ring_omega * elapsed);
        let packed: [[f32; 9]; 8] = pack_faces_padded(&instances);

        match state.renderer.draw(&state.gpu, &state.swapchain, &frame.rgb, frame.width, frame.height, &packed) {
            Ok(DrawOutcome::Presented) => state.presented += 1,
            Ok(DrawOutcome::NeedRecreate) => state.needs_recreate = true,
            Err(e) => eprintln!("draw failed: {e:#}"),
        }

        if state.is_screenshot_requested {
            state.is_screenshot_requested = false;
            let dir: &Path = std::path::Path::new("screenshots");
            match save_screenshot(frame, &instances, &state.static_atlas, &state.text_atlas, state.msdf_size, state.ring_pivot, dir) {
                Ok(path) => println!("saved screenshot {}", path.display()),
                Err(e) => eprintln!("screenshot failed: {e:#}"),
            }
        }

        state.frames += 1;
        let report_elapsed: Duration = state.last_report.elapsed();
        if report_elapsed >= FPS_REPORT_INTERVAL {
            let fps: f64 = f64::from(state.frames) / report_elapsed.as_secs_f64();
            state.window.set_title(&format!(
                "{APP_NAME} (cam {title_index}) — {}x{} @ {fps:.0} fps, {} face(s)",
                frame.width,
                frame.height,
                tracks.len()
            ));
            state.frames = 0;
            state.last_report = Instant::now();
        }

        max_frames.is_some_and(|max| state.presented >= max)
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match self.build_state(event_loop) {
            Ok(state) => {
                state.window.request_redraw();
                self.state = Some(state);
            }
            Err(e) => {
                eprintln!("presenter init failed: {e:#}");
                self.exit(event_loop, ExitReason::InitFailed);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => self.exit(event_loop, ExitReason::CloseButton),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code @ (KeyCode::Escape | KeyCode::Space)),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => self.exit(event_loop, ExitReason::Key(code)),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::KeyS),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if let Some(state) = self.state.as_mut() {
                    state.is_screenshot_requested = true; // captured on the next rendered frame
                }
            }
            WindowEvent::Resized(_) => {
                if let Some(state) = self.state.as_mut() {
                    state.needs_recreate = true;
                }
            }
            WindowEvent::RedrawRequested => {
                let Some(state) = self.state.as_mut() else { return };
                let done: bool = Self::is_done_after_render(
                    self.source.as_mut(),
                    (&self.detect_in, &self.detect_out),
                    &mut self.tracker,
                    self.ring_omega,
                    state,
                    self.title_index,
                    self.max_frames,
                );
                if done {
                    let presented: u32 = state.presented;
                    self.exit(event_loop, ExitReason::FrameLimit(presented));
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // Drive the next frame ourselves: under ControlFlow::Poll nothing else requests redraws.
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

#[cfg(test)]
mod atlas_tests {
    use super::{MSDF_RANGE, MSDF_SIZE, face_instances, resolve_atlases};
    use crate::detect::Bbox;
    use crate::detect::track::TrackOutput;
    use crate::error::{Context as _, Result};
    use crate::logo::{DEFAULT_ATLAS_RANGE, save_atlas};
    use std::path::PathBuf;

    const SIZE: u32 = 16;

    // Writes a SIZE² atlas to the temp dir: `range` in its tEXt chunk, or a plain PNG for `None`.
    fn atlas(name: &str, range: Option<f64>) -> Result<PathBuf> {
        let path: PathBuf = std::env::temp_dir().join(format!("laughing_present_{name}.png"));
        let img: image::RgbaImage = image::RgbaImage::from_pixel(SIZE, SIZE, image::Rgba([0, 0, 0, 255]));
        match range {
            Some(r) => save_atlas(&img, r, &path)?,
            None => img.save(&path).context("saving the plain atlas")?,
        }
        Ok(path)
    }

    // One 80 px face (box ±40) at full fade.
    fn track() -> TrackOutput {
        TrackOutput { id: 0, bbox: Bbox { x1: -40.0, y1: -40.0, x2: 40.0, y2: 40.0 }, landmarks: [(0.0, 0.0); 5], fade: 1.0 }
    }

    #[test]
    fn baked_atlases_scale_aa_by_their_own_range() -> Result<()> {
        let atlases: super::Atlases = resolve_atlases(Some(&atlas("s6", Some(6.0))?), Some(&atlas("t6", Some(6.0))?))?;
        assert_eq!(atlases.range.to_bits(), 6.0f32.to_bits(), "the recorded range, not the procedural {MSDF_RANGE}");
        let baked: f32 = face_instances(&[track()], atlases.size, atlases.range, 0.0)[0].screen_px_range;
        let fixed: f32 = face_instances(&[track()], atlases.size, MSDF_RANGE, 0.0)[0].screen_px_range;
        // screen_px_range = 2·half_size / size · range, with half_size = 40 · 1.6 cover scale = 64.
        let expected: f32 = 2.0 * 64.0 / 16.0 * 6.0;
        assert!((baked - expected).abs() < 1e-3, "AA range follows the baked range: {baked} vs {expected}");
        assert!((fixed - baked).abs() > 1.0, "the old fixed range gives another AA width: {fixed} vs {baked}");
        Ok(())
    }

    #[test]
    fn an_unrecorded_range_falls_back_to_the_bake_default() -> Result<()> {
        let atlases: super::Atlases = resolve_atlases(Some(&atlas("plain", None)?), None)?;
        assert_eq!(atlases.range.to_bits(), DEFAULT_ATLAS_RANGE.to_bits(), "older bakes used the bake default");
        assert_ne!(atlases.range.to_bits(), MSDF_RANGE.to_bits(), "not the procedural placeholder's range");
        Ok(())
    }

    #[test]
    fn static_and_text_ranges_must_agree() -> Result<()> {
        let err: Option<String> = resolve_atlases(Some(&atlas("s6m", Some(6.0))?), Some(&atlas("t8m", Some(8.0))?)).err().map(|e| e.to_string());
        assert!(err.as_deref().is_some_and(|e| e.contains("bake both at one --range")), "mismatch is an error: {err:?}");
        Ok(())
    }

    #[test]
    fn the_procedural_placeholder_keeps_its_own_range() -> Result<()> {
        let atlases: super::Atlases = resolve_atlases(None, None)?;
        assert_eq!((atlases.size, atlases.range.to_bits()), (MSDF_SIZE, MSDF_RANGE.to_bits()), "placeholder size and range");
        Ok(())
    }
}
