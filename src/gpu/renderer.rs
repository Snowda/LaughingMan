//! The per-frame compositor renderer. It owns the compositor pipeline, the video texture, and the two
//! MSDF atlases, which it uploads once. It also owns the per-frame faces storage buffer, the binding
//! set for all five, and per-frame sync. `draw` uploads the RGB frame and the packed face instances.
//! Then it records the compositor pass into the acquired swapchain image. Every Vulkan call goes
//! through Aspire's `runtime`, so this file has no `unsafe`.

use crate::error::Context as _;
use ash::vk;
use runtime::{
    Acquired, Binding, BindingSet, ColorAttachment, Commands, Draw, FrameSync, Gpu, ImageIndex, ImageUse, MappedBuffer,
    PendingSubmit, Presented, RenderPipeline, RunError, Semaphore, Swapchain, Texture, TextureSampler,
};

use core_utils::num::{u32_to_f32, u32_to_usize};
use crate::overlay::{FACE_FLOATS, LOGO_FACE, LOGO_INK, MAX_FACES, PackedFaces};
use crate::shaders::COMPOSITOR;

const FULLSCREEN_TRIANGLE_VERTICES: u32 = 3;
const RGBA_BYTES: u64 = 4;
const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;
const CLEAR_BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
// The faces storage buffer: MAX_FACES packed `FaceInstance`s.
const FACE_BYTES: usize = MAX_FACES * FACE_FLOATS * size_of::<f32>();
const _: () = assert!(size_of::<PackedFaces>() == FACE_BYTES, "the storage buffer holds exactly one PackedFaces");
// f32 words in the compositor's `View` push block (letterbox 3, video size 2, pivot 2, ink 3, face 3).
const VIEW_WORDS: usize = 13;

/// What `draw` reports back to the event loop.
pub enum DrawOutcome {
    Presented,
    NeedRecreate,
}

/// The baked logo the renderer uploads once: the static + text MTSDF atlases (RGBA8), their shared
/// square side length, and the ring pivot in atlas UV.
pub struct LogoAtlases<'a> {
    pub static_rgba: &'a [u8],
    pub text_rgba: &'a [u8],
    pub size: u32,
    pub ring_pivot: (f32, f32),
}

/// The compositor renderer for one swapchain color format, capture resolution, and MSDF atlas size.
/// Its GPU objects go back to the `Gpu` when it drops, so it must drop before the `Gpu`.
pub struct Renderer {
    pipeline: RenderPipeline,
    set: BindingSet,
    video: Texture,
    video_staging: MappedBuffer,
    faces: MappedBuffer,
    // The binding set holds descriptors of these, so they live as long as it does.
    _sampler: TextureSampler,
    _static_msdf: Texture,
    _text_msdf: Texture,
    image_available: Semaphore,
    render_finished: Semaphore,
    // The last frame's submission, waited on before the next frame reuses its buffers and semaphores.
    pending: Option<PendingSubmit>,
    // Reused RGB→RGBA scratch.
    rgba: Vec<u8>,
    cap_width: u32,
    cap_height: u32,
    // Atlas-UV centre the text ring spins around (the logo's circle centre, offset by the cap brim).
    ring_pivot: (f32, f32),
}

impl Renderer {
    /// Builds the renderer with the compositor pipeline, the video texture and its host buffer, and
    /// the two `msdf_size`² MSDF atlases. It uploads the atlases once from `static_rgba`/`text_rgba`.
    /// It also builds the faces storage buffer, the binding set with five bindings, and per-frame sync.
    pub fn new(
        gpu: &Gpu,
        color_format: vk::Format,
        cap_width: u32,
        cap_height: u32,
        atlases: &LogoAtlases,
    ) -> crate::error::Result<Self> {
        let msdf_size: u32 = atlases.size;
        let pipeline: RenderPipeline =
            RenderPipeline::new(gpu, COMPOSITOR.spv, &[color_format]).context("compositor pipeline")?;
        let sampler: TextureSampler = TextureSampler::linear_clamp(gpu).context("sampler")?;

        let sampled: vk::ImageUsageFlags = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let video: Texture = Texture::new(gpu, cap_width, cap_height, RGBA8, sampled).context("video texture")?;
        let video_staging: MappedBuffer = MappedBuffer::new(
            gpu,
            u64::from(cap_width) * u64::from(cap_height) * RGBA_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )
        .context("video staging buffer")?;
        let static_msdf: Texture = Texture::new(gpu, msdf_size, msdf_size, RGBA8, sampled).context("static atlas")?;
        let text_msdf: Texture = Texture::new(gpu, msdf_size, msdf_size, RGBA8, sampled).context("text atlas")?;
        let face_bytes: u64 = u64::try_from(FACE_BYTES).context("face buffer size exceeds u64")?;
        let faces: MappedBuffer =
            MappedBuffer::new(gpu, face_bytes, vk::BufferUsageFlags::STORAGE_BUFFER).context("faces buffer")?;

        upload_msdf_atlases(gpu, [(&static_msdf, atlases.static_rgba), (&text_msdf, atlases.text_rgba)])?;

        let writes: [Binding<'_>; 5] = [
            Binding::SampledImage { binding: 0, texture: &video },
            Binding::Sampler { binding: 1, sampler: &sampler },
            Binding::SampledImage { binding: 2, texture: &static_msdf },
            Binding::SampledImage { binding: 3, texture: &text_msdf },
            Binding::StorageBuffer { binding: 4, buffer: &faces },
        ];
        let set: BindingSet = BindingSet::new(gpu, &pipeline, 0, &writes).context("compositor binding set")?;

        Ok(Self {
            pipeline,
            set,
            video,
            video_staging,
            faces,
            _sampler: sampler,
            _static_msdf: static_msdf,
            _text_msdf: text_msdf,
            image_available: Semaphore::new(gpu).context("semaphore")?,
            render_finished: Semaphore::new(gpu).context("semaphore")?,
            pending: None,
            rgba: Vec::with_capacity(u32_to_usize(cap_width * cap_height * 4)),
            cap_width,
            cap_height,
            ring_pivot: atlases.ring_pivot,
        })
    }

    /// Uploads the `width`×`height` RGB frame and the packed face instances, then draws the composite
    /// into the swapchain. `NeedRecreate` on a stale swapchain. Frames whose size differs from the texture are skipped.
    pub fn draw(
        &mut self,
        gpu: &Gpu,
        swapchain: &Swapchain,
        rgb: &[u8],
        width: u32,
        height: u32,
        faces: &PackedFaces,
    ) -> crate::error::Result<DrawOutcome> {
        if width != self.cap_width || height != self.cap_height {
            return Ok(DrawOutcome::Presented);
        }
        // Wait for the previous frame, so its host-visible buffers and semaphores are free to reuse.
        self.finish(gpu)?;

        self.stage_frame(gpu, rgb, faces)?;

        let index: ImageIndex = match swapchain.acquire(gpu, self.image_available.raw()).context("acquiring an image")? {
            Acquired::Image(index) => index,
            Acquired::OutOfDate => return Ok(DrawOutcome::NeedRecreate),
        };
        let image: vk::Image = swapchain.image(ImageIndex(index.0)).context("the acquired image")?;
        let target: ColorAttachment = ColorAttachment {
            view: swapchain.view(ImageIndex(index.0)).context("the acquired image's view")?,
            extent: swapchain.extent(),
            clear: CLEAR_BLACK,
        };
        let push: [[u8; 4]; VIEW_WORDS] = view_push(swapchain.extent(), (self.cap_width, self.cap_height), self.ring_pivot);
        let sync: FrameSync<'_> = FrameSync {
            wait: Some((&self.image_available, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)),
            signal: Some(&self.render_finished),
        };
        let pending: PendingSubmit =
            gpu.submit_frame(sync, |commands| self.record_frame(commands, image, target, &push)).context("submitting the frame")?;
        self.pending = Some(pending);

        match swapchain.present(gpu, index, self.render_finished.raw()).context("presenting")? {
            Presented::Ok => Ok(DrawOutcome::Presented),
            Presented::Stale => Ok(DrawOutcome::NeedRecreate),
        }
    }

    /// Waits for the last submitted frame and frees its fence and command buffer. Call it before the `Gpu` drops.
    pub fn finish(&mut self, gpu: &Gpu) -> crate::error::Result<()> {
        match self.pending.take() {
            Some(previous) => gpu.wait_submit(previous).context("waiting for the previous frame"),
            None => Ok(()),
        }
    }

    fn stage_frame(&mut self, gpu: &Gpu, rgb: &[u8], faces: &PackedFaces) -> crate::error::Result<()> {
        self.expand_to_rgba(rgb);
        self.video_staging.write(gpu, &self.rgba).context("writing the video frame")?;
        let bytes: [[[u8; 4]; 9]; 8] = faces.map(|face| face.map(f32::to_le_bytes));
        self.faces.write(gpu, bytes.as_flattened().as_flattened()).context("writing the faces")
    }

    // The frame's commands: video upload, then the compositor pass into the swapchain image.
    fn record_frame(
        &self,
        commands: &mut Commands<'_>,
        swap_image: vk::Image,
        target: ColorAttachment,
        push: &[[u8; 4]; VIEW_WORDS],
    ) -> Result<(), RunError> {
        commands.image_barrier(self.video.raw(), ImageUse::UNDEFINED, ImageUse::TRANSFER_DST);
        commands.copy_buffer_to_texture(&self.video_staging, &self.video)?;
        commands.image_barrier(self.video.raw(), ImageUse::TRANSFER_DST, ImageUse::FRAGMENT_SAMPLED);
        commands.image_barrier(swap_image, ImageUse::UNDEFINED, ImageUse::COLOR_ATTACHMENT);
        let draw: Draw<'_> = Draw {
            pipeline: &self.pipeline,
            sets: &[&self.set],
            push_constants: push.as_flattened(),
            vertices: FULLSCREEN_TRIANGLE_VERTICES,
        };
        commands.render(target, &[draw])?;
        commands.image_barrier(swap_image, ImageUse::COLOR_ATTACHMENT, ImageUse::PRESENT);
        Ok(())
    }

    fn expand_to_rgba(&mut self, rgb: &[u8]) {
        self.rgba.clear();
        for &[r, g, b] in rgb.as_chunks::<3>().0 {
            self.rgba.extend_from_slice(&[r, g, b, 255]);
        }
    }
}

// The compositor's `View` push constant, in the shader's field order. First the letterbox that keeps
// the aspect (window fragment → video pixel), then the ring pivot, then the logo ink and face colours.
fn view_push(extent: vk::Extent2D, (cap_width, cap_height): (u32, u32), (px, py): (f32, f32)) -> [[u8; 4]; VIEW_WORDS] {
    let (sw, sh) = (u32_to_f32(extent.width), u32_to_f32(extent.height));
    let (vw, vh) = (u32_to_f32(cap_width), u32_to_f32(cap_height));
    let fit: f32 = (sw / vw).min(sh / vh);
    let [ir, ig, ib] = LOGO_INK;
    let [fr, fg, fb] = LOGO_FACE;
    [1.0 / fit, (sw - vw * fit) * 0.5, (sh - vh * fit) * 0.5, vw, vh, px, py, ir, ig, ib, fr, fg, fb].map(f32::to_le_bytes)
}

// Uploads each MSDF atlas into its texture in one submission, waits for it, and frees the staging buffers.
fn upload_msdf_atlases(gpu: &Gpu, atlases: [(&Texture, &[u8]); 2]) -> crate::error::Result<()> {
    let staged: Vec<(&Texture, MappedBuffer)> = atlases
        .into_iter()
        .map(|(texture, rgba)| {
            let size: u64 = u64::try_from(rgba.len()).context("atlas size exceeds u64")?;
            let mut staging: MappedBuffer =
                MappedBuffer::new(gpu, size, vk::BufferUsageFlags::TRANSFER_SRC).context("atlas staging buffer")?;
            staging.write(gpu, rgba).context("writing an atlas")?;
            Ok((texture, staging))
        })
        .collect::<crate::error::Result<_>>()?;
    gpu.run_commands(|commands| {
        staged.iter().try_for_each(|(texture, staging)| {
            commands.image_barrier(texture.raw(), ImageUse::UNDEFINED, ImageUse::TRANSFER_DST);
            commands.copy_buffer_to_texture(staging, texture)?;
            commands.image_barrier(texture.raw(), ImageUse::TRANSFER_DST, ImageUse::FRAGMENT_SAMPLED);
            Ok(())
        })
    })
    .context("uploading the MSDF atlases")?;
    drop(staged);
    gpu.wait_idle().context("freeing the atlas staging buffers")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::view_push;
    use core_utils::num::u32_to_usize;
    use crate::overlay::{LOGO_FACE, LOGO_INK};
    use crate::shaders::COMPOSITOR;
    use ash::vk;
    use spirv_reader::ReadError;

    fn is_close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn view_push_fills_the_shaders_whole_push_block() -> Result<(), ReadError> {
        let push: [[u8; 4]; 13] = view_push(vk::Extent2D { width: 1920, height: 1080 }, (1280, 720), (0.5, 0.5));
        let ranges: Vec<spirv_reader::PushConstantRange> = spirv_reader::read(COMPOSITOR.spv)?.push_constant_ranges();
        assert!(
            ranges.iter().map(|r| (r.offset, u32_to_usize(r.size))).eq([(0, push.as_flattened().len())]),
            "one push block, exactly the packed `View` size: {ranges:?}"
        );
        Ok(())
    }

    #[test]
    fn view_push_letterboxes_and_carries_pivot_then_palette() {
        // 640x480 video in a 1920x1080 window: height limits, fit = 2.25, side bars of (1920-1440)/2 = 240.
        let v: [f32; 13] = view_push(vk::Extent2D { width: 1920, height: 1080 }, (640, 480), (0.4, 0.6)).map(f32::from_le_bytes);
        assert!(is_close(v[0], 1.0 / 2.25) && is_close(v[1], 240.0) && is_close(v[2], 0.0), "letterbox: {:?}", &v[..3]);
        assert!(is_close(v[3], 640.0) && is_close(v[4], 480.0), "video size: {:?}", &v[3..5]);
        assert!(is_close(v[5], 0.4) && is_close(v[6], 0.6), "ring pivot: {:?}", &v[5..7]);
        assert!(v[7..10].iter().map(|f| f.to_bits()).eq(LOGO_INK.map(f32::to_bits)), "ink: {:?}", &v[7..10]);
        assert!(v[10..13].iter().map(|f| f.to_bits()).eq(LOGO_FACE.map(f32::to_bits)), "face: {:?}", &v[10..13]);
    }
}
