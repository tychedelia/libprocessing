use bevy::{
    asset::RenderAssetUsages,
    camera::{
        CameraOutputMode, ClearColorConfig, ImageRenderTarget, RenderTarget,
        visibility::RenderLayers,
    },
    ecs::{entity::EntityHashSet, schedule::ScheduleLabel},
    prelude::*,
    render::{
        RenderApp,
        camera::CameraRenderGraph,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_resource::{TextureFormat, TextureUsages},
        renderer::{RenderContext, ViewQuery},
        view::Msaa,
    },
};
use processing_core::error::Result;

use crate::{compute::KernelDispatch, graphics::Queued};

pub struct ComputeCameraPlugin;

impl Plugin for ComputeCameraPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ComputeCameras>()
            .init_resource::<PendingCompute>()
            .add_plugins(ExtractComponentPlugin::<QueuedCompute>::default());
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_schedule(Schedule::new(ComputeGraph))
                .add_systems(ComputeGraph, run_compute);
        }
    }
}

/// The schedule of a camera that runs GPU work other than drawing.
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct ComputeGraph;

#[derive(Clone)]
pub enum ComputeWork {
    Kernel(KernelDispatch),
}

/// The work a compute camera runs, in the order it was issued.
#[derive(Component, Clone, Default, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct QueuedCompute(Vec<ComputeWork>);

/// What queued compute work reads or writes.
#[derive(Resource, Default)]
pub struct PendingCompute(EntityHashSet);

impl PendingCompute {
    pub fn contains(&self, entity: Entity) -> bool {
        self.0.contains(&entity)
    }
}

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

/// Runs `kernel` after everything queued so far, in the next update.
pub fn queue_kernel(app: &mut App, kernel: KernelDispatch, touches: &[Entity]) -> Result<()> {
    let world = app.world_mut();
    let camera = camera(world);
    if let Some(mut queued) = world.get_mut::<QueuedCompute>(camera) {
        queued.0.push(ComputeWork::Kernel(kernel));
    }
    world
        .resource_mut::<PendingCompute>()
        .0
        .extend(touches.iter().copied());
    Ok(())
}

/// Renders queued compute work that uses `entity`, so the CPU can read what it wrote.
pub fn settle(app: &mut App, entity: Entity) {
    if app.world().resource::<PendingCompute>().contains(entity) {
        crate::graphics::pump(app);
    }
}

/// Every compute camera has run.
pub(crate) fn rendered(world: &mut World) {
    world.resource_mut::<PendingCompute>().0.clear();
    let mut cameras = world.resource_mut::<ComputeCameras>();
    cameras.used = 0;
    cameras.open = None;
}

fn run_compute(
    view: ViewQuery<&QueuedCompute>,
    params: crate::compute::KernelParams,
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
        }
    }
}
