use bevy::{
    asset::RenderAssetUsages,
    camera::{
        CameraOutputMode, ClearColorConfig, ImageRenderTarget, RenderTarget,
        visibility::RenderLayers,
    },
    ecs::{entity::EntityHashMap, schedule::ScheduleLabel},
    math::URect,
    prelude::*,
    render::{
        ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::CameraRenderGraph,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_asset::RenderAssets,
        render_resource::{
            Buffer as WgpuBuffer, BufferInitDescriptor, BufferUsages, Extent3d, Origin3d,
            TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureFormat,
            TextureUsages,
        },
        renderer::{RenderContext, RenderDevice, ViewQuery},
        storage::{GpuShaderBuffer, ShaderBuffer},
        texture::GpuImage,
        view::Msaa,
    },
};

use crate::{compute::KernelDispatch, graphics::Queued};

pub struct ComputeCameraPlugin;

impl Plugin for ComputeCameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ComputeCameras>()
            .init_resource::<OpenWrites>()
            .add_plugins(ExtractComponentPlugin::<QueuedCompute>::default())
            .add_systems(First, clear_unclaimed)
            .add_systems(Last, (stage_open_writes, rendered).chain());
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<crate::compute::UpdateUploads>()
                .add_schedule(Schedule::new(ComputeGraph))
                .add_systems(ExtractSchedule, crate::compute::extract_uploads)
                .add_systems(
                    Render,
                    crate::compute::write_uploads
                        .in_set(RenderSystems::PrepareResources)
                        .after(RenderSystems::PrepareAssets),
                )
                .add_systems(ComputeGraph, run_compute);
        }
    }
}

/// The schedule of a camera that runs GPU work other than drawing.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ComputeGraph;

#[derive(Clone)]
pub(crate) enum ComputeWork {
    Kernel(Box<KernelDispatch>),
    /// A CPU write whose data is staged when the update starts.
    Open,
    CopyBuffer {
        staging: WgpuBuffer,
        target: Handle<ShaderBuffer>,
        /// Staging offset, buffer offset, size.
        copies: Vec<(u64, u64, u64)>,
    },
    CopyTexture {
        staging: WgpuBuffer,
        bytes_per_row: u32,
        target: Handle<bevy::image::Image>,
        rect: URect,
    },
    /// A sampling copy between images, which may differ in size and format.
    Blit {
        source: Handle<bevy::image::Image>,
        target: Handle<bevy::image::Image>,
    },
    ImageFilter {
        target: Handle<bevy::image::Image>,
        pass: Box<crate::render::filter::FilterPass>,
    },
}

/// The work a compute camera runs, in the order it was issued.
#[derive(Component, Clone, Default, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct QueuedCompute(Vec<ComputeWork>);

#[derive(Resource, Default)]
struct ComputeCameras {
    pool: Vec<Entity>,
    used: usize,
    /// The camera taking work, and the queue order it was given.
    open: Option<(Entity, isize)>,
    target: Option<Handle<Image>>,
}

fn target(world: &mut World) -> Handle<Image> {
    if let Some(target) = &world.resource::<ComputeCameras>().target {
        return target.clone();
    }
    let mut image = Image::new_target_texture(1, 1, TextureFormat::Rgba8Unorm, None);
    image.asset_usage = RenderAssetUsages::RENDER_WORLD;
    image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT;
    let handle = world.resource_mut::<Assets<Image>>().add(image);
    world.resource_mut::<ComputeCameras>().target = Some(handle.clone());
    handle
}

/// The compute camera that runs after everything queued so far.
fn camera(world: &mut World) -> Entity {
    let order = world.resource::<crate::graphics::QueueOrder>().current();
    if let Some((camera, opened)) = world.resource::<ComputeCameras>().open
        && opened == order
    {
        return camera;
    }
    let target = target(world);
    let cameras = world.resource::<ComputeCameras>();
    let camera = match cameras.pool.get(cameras.used) {
        Some(&camera) => camera,
        None => {
            let camera = world
                .spawn((
                    Camera {
                        clear_color: ClearColorConfig::None,
                        output_mode: CameraOutputMode::Skip,
                        ..default()
                    },
                    CameraRenderGraph::new(ComputeGraph),
                    RenderTarget::Image(ImageRenderTarget::from(target)),
                    RenderLayers::none(),
                    Msaa::Off,
                ))
                .id();
            world.resource_mut::<ComputeCameras>().pool.push(camera);
            camera
        }
    };
    let order = world
        .resource_mut::<crate::graphics::QueueOrder>()
        .advance();
    if let Some(mut camera) = world.get_mut::<Camera>(camera) {
        camera.order = order;
    }
    world
        .entity_mut(camera)
        .insert((QueuedCompute::default(), Queued));
    let mut cameras = world.resource_mut::<ComputeCameras>();
    cameras.used += 1;
    cameras.open = Some((camera, order));
    camera
}

fn queue(world: &mut World, work: ComputeWork, access: &crate::access::Access) {
    let camera = camera(world);
    if let Some(mut queued) = world.get_mut::<QueuedCompute>(camera) {
        queued.0.push(work);
    }
    world
        .resource_mut::<crate::access::QueuedAccess>()
        .record(access);
}

/// Runs `work`, which reads and writes `access`, after everything queued so far.
pub(crate) fn queue_work(app: &mut App, work: ComputeWork, access: &crate::access::Access) {
    queue(app.world_mut(), work, access);
}

/// Runs the dispatch `kernel` of `shader` after everything queued so far, in the next update.
pub fn queue_kernel(app: &mut App, shader: Entity, kernel: KernelDispatch) {
    let access = crate::access::kernel(app.world(), shader);
    queue(
        app.world_mut(),
        ComputeWork::Kernel(Box::new(kernel)),
        &access,
    );
}

fn staging(world: &World, contents: &[u8]) -> WgpuBuffer {
    world
        .resource::<RenderDevice>()
        .create_buffer_with_data(&BufferInitDescriptor {
            label: Some("compute_camera_staging"),
            contents,
            usage: BufferUsages::COPY_SRC,
        })
}

enum OpenWrite {
    /// Bytes of the buffer's CPU copy.
    Mirrored {
        target: Handle<ShaderBuffer>,
        start: u64,
        end: u64,
    },
    /// Writes to a buffer whose CPU copy is stale.
    Chunks {
        target: Handle<ShaderBuffer>,
        chunks: Vec<(u64, Vec<u8>)>,
    },
    /// A rect of the image's CPU copy.
    Image {
        target: Handle<bevy::image::Image>,
        rect: URect,
    },
}

/// Open CPU writes by target, with the camera and work index holding them.
#[derive(Resource, Default)]
struct OpenWrites(EntityHashMap<(Entity, usize, OpenWrite)>);

/// Whether a write to `entity` can join its open write: nothing has been queued after it.
fn joinable(world: &World, entity: Entity) -> bool {
    let Some(&(camera, index, _)) = world.resource::<OpenWrites>().0.get(&entity) else {
        return false;
    };
    let order = world.resource::<crate::graphics::QueueOrder>().current();
    world.resource::<ComputeCameras>().open == Some((camera, order))
        && world
            .get::<QueuedCompute>(camera)
            .is_some_and(|queued| queued.0.len() == index + 1)
}

/// Call before the CPU copy of `entity` changes; stages an open write the change can't join.
pub fn seal(app: &mut App, entity: Entity) {
    let world = app.world_mut();
    if joinable(world, entity) {
        return;
    }
    if let Some(&(camera, index, _)) = world.resource::<OpenWrites>().0.get(&entity) {
        stage(world, camera, index, entity);
    }
}

fn open_write(world: &mut World, entity: Entity, write: OpenWrite) {
    if let Some(&(camera, index, _)) = world.resource::<OpenWrites>().0.get(&entity) {
        stage(world, camera, index, entity);
    }
    let camera = camera(world);
    let index = world
        .get::<QueuedCompute>(camera)
        .map_or(0, |queued| queued.0.len());
    let mut access = crate::access::Access::default();
    access.write(world, entity);
    if let Some(mut queued) = world.get_mut::<QueuedCompute>(camera) {
        queued.0.push(ComputeWork::Open);
    }
    world
        .resource_mut::<crate::access::QueuedAccess>()
        .record_copy(&access);
    world
        .resource_mut::<OpenWrites>()
        .0
        .insert(entity, (camera, index, write));
}

/// Writes `data` at `offset` of buffer `entity` after queued work; `mirrored` if the CPU copy holds it.
pub fn queue_buffer_write(
    app: &mut App,
    entity: Entity,
    target: Handle<ShaderBuffer>,
    offset: u64,
    data: Vec<u8>,
    mirrored: bool,
) {
    let world = app.world_mut();
    let end = offset + data.len() as u64;
    if joinable(world, entity) {
        let mut writes = world.resource_mut::<OpenWrites>();
        let joined = match writes.0.get_mut(&entity) {
            Some((
                _,
                _,
                OpenWrite::Mirrored {
                    start: s, end: e, ..
                },
            )) if mirrored => {
                *s = (*s).min(offset);
                *e = (*e).max(end);
                true
            }
            Some((_, _, OpenWrite::Chunks { chunks, .. })) if !mirrored => {
                chunks.push((offset, data.clone()));
                true
            }
            _ => false,
        };
        if joined {
            return;
        }
    }
    let write = if mirrored {
        OpenWrite::Mirrored {
            target,
            start: offset,
            end,
        }
    } else {
        OpenWrite::Chunks {
            target,
            chunks: vec![(offset, data)],
        }
    };
    open_write(world, entity, write);
}

/// Writes `rect` of image `entity`'s CPU copy to its texture after everything queued so far.
pub fn queue_image_write(
    app: &mut App,
    entity: Entity,
    target: Handle<bevy::image::Image>,
    rect: URect,
) {
    let world = app.world_mut();
    if joinable(world, entity)
        && let Some((_, _, OpenWrite::Image { rect: open, .. })) =
            world.resource_mut::<OpenWrites>().0.get_mut(&entity)
    {
        *open = open.union(rect);
        return;
    }
    open_write(world, entity, OpenWrite::Image { target, rect });
}

/// Turns the open write of `entity` into a copy from what it wrote.
fn stage(world: &mut World, camera: Entity, index: usize, entity: Entity) {
    let Some((_, _, write)) = world.resource_mut::<OpenWrites>().0.remove(&entity) else {
        return;
    };
    let work = match staged(world, write) {
        Ok(work) => work,
        Err(error) => {
            warn!("CPU write dropped: {error}");
            return;
        }
    };
    if let Some(mut queued) = world.get_mut::<QueuedCompute>(camera)
        && let Some(slot) = queued.0.get_mut(index)
    {
        *slot = work;
    }
}

fn staged(world: &World, write: OpenWrite) -> processing_core::error::Result<ComputeWork> {
    use processing_core::error::ProcessingError;
    Ok(match write {
        OpenWrite::Mirrored { target, start, end } => {
            let asset = world
                .resource::<Assets<ShaderBuffer>>()
                .get(&target)
                .ok_or(ProcessingError::BufferNotFound)?;
            let bytes = crate::compute::shader_buffer_bytes(asset)
                .ok_or(ProcessingError::BufferNotFound)?;
            ComputeWork::CopyBuffer {
                staging: staging(world, &bytes[start as usize..end as usize]),
                target,
                copies: vec![(0, start, end - start)],
            }
        }
        OpenWrite::Chunks { target, chunks } => {
            let mut contents = Vec::new();
            let mut copies = Vec::with_capacity(chunks.len());
            for (offset, data) in chunks {
                copies.push((contents.len() as u64, offset, data.len() as u64));
                contents.extend_from_slice(&data);
            }
            ComputeWork::CopyBuffer {
                staging: staging(world, &contents),
                target,
                copies,
            }
        }
        OpenWrite::Image { target, rect } => {
            let image = world
                .resource::<Assets<bevy::image::Image>>()
                .get(&target)
                .ok_or(ProcessingError::ImageNotFound)?;
            let data = image
                .data
                .as_deref()
                .ok_or(ProcessingError::ImageNotFound)?;
            let px_size = crate::image::pixel_size(image.texture_descriptor.format)?;
            let stride = image.texture_descriptor.size.width as usize * px_size;
            let row = rect.width() as usize * px_size;
            let bytes_per_row = RenderDevice::align_copy_bytes_per_row(row);
            let mut contents = vec![0u8; bytes_per_row * rect.height() as usize];
            for y in 0..rect.height() as usize {
                let src = (rect.min.y as usize + y) * stride + rect.min.x as usize * px_size;
                contents[y * bytes_per_row..y * bytes_per_row + row]
                    .copy_from_slice(&data[src..src + row]);
            }
            ComputeWork::CopyTexture {
                staging: staging(world, &contents),
                bytes_per_row: bytes_per_row as u32,
                target,
                rect,
            }
        }
    })
}

/// Stages every open write.
fn stage_open_writes(world: &mut World) {
    let open: Vec<(Entity, Entity, usize)> = world
        .resource::<OpenWrites>()
        .0
        .iter()
        .map(|(&entity, &(camera, index, _))| (entity, camera, index))
        .collect();
    for (entity, camera, index) in open {
        stage(world, camera, index, entity);
    }
}

/// The work queued so far renders in this update, so later work claims cameras afresh.
fn rendered(mut cameras: ResMut<ComputeCameras>) {
    cameras.used = 0;
    cameras.open = None;
}

/// Drops the work of cameras the last update ran and nothing has claimed since.
fn clear_unclaimed(cameras: Res<ComputeCameras>, mut queued: Query<&mut QueuedCompute>) {
    for &camera in &cameras.pool[cameras.used..] {
        if let Ok(mut work) = queued.get_mut(camera) {
            work.0.clear();
        }
    }
}

fn run_compute(
    view: ViewQuery<&QueuedCompute>,
    params: crate::compute::KernelParams,
    image_pass: crate::render::filter::ImagePass,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    render_device: Res<RenderDevice>,
    mut blitter: ResMut<crate::image::BlitterCache>,
    mut render_context: RenderContext,
) {
    let QueuedCompute(work) = view.into_inner();
    if work.is_empty() {
        return;
    }
    let encoder = render_context.command_encoder();
    for work in work {
        match work {
            ComputeWork::Kernel(kernel) => {
                if let Err(error) = params.encode(kernel, encoder) {
                    warn!("compute kernel failed: {error}");
                }
            }
            ComputeWork::Open => warn!("CPU write dropped: it was never staged"),
            ComputeWork::CopyBuffer {
                staging,
                target,
                copies,
            } => {
                let Some(gpu_buffer) = gpu_buffers.get(target) else {
                    warn!("buffer write dropped: the buffer is not on the GPU");
                    continue;
                };
                for &(from, to, size) in copies {
                    encoder.copy_buffer_to_buffer(staging, from, &gpu_buffer.buffer, to, size);
                }
            }
            ComputeWork::CopyTexture {
                staging,
                bytes_per_row,
                target,
                rect,
            } => {
                let Some(gpu_image) = gpu_images.get(target) else {
                    warn!("image write dropped: the image is not on the GPU");
                    continue;
                };
                encoder.copy_buffer_to_texture(
                    TexelCopyBufferInfo {
                        buffer: staging,
                        layout: TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(*bytes_per_row),
                            rows_per_image: None,
                        },
                    },
                    TexelCopyTextureInfo {
                        texture: &gpu_image.texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: rect.min.x,
                            y: rect.min.y,
                            z: 0,
                        },
                        aspect: Default::default(),
                    },
                    Extent3d {
                        width: rect.width(),
                        height: rect.height(),
                        depth_or_array_layers: 1,
                    },
                );
            }
            ComputeWork::Blit { source, target } => {
                let (Some(source), Some(target)) = (gpu_images.get(source), gpu_images.get(target))
                else {
                    warn!("image copy dropped: an image is not on the GPU");
                    continue;
                };
                let format = target.texture_descriptor.format;
                blitter.copy(
                    render_device.wgpu_device(),
                    encoder,
                    &source.texture_view,
                    &target.texture_view,
                    format,
                    crate::image::sample_filter(&render_device, format),
                    false,
                );
            }
            ComputeWork::ImageFilter { target, pass } => {
                let Some(target) = gpu_images.get(target) else {
                    warn!("image filter dropped: the image is not on the GPU");
                    continue;
                };
                if let Err(error) = image_pass.encode(&target.texture, (**pass).clone(), encoder) {
                    warn!("image filter failed: {error}");
                }
            }
        }
    }
}
