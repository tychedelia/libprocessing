use bevy::{
    asset::UntypedAssetId,
    ecs::{lifecycle::HookContext, world::DeferredWorld},
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::storage::ShaderBuffer,
};
use bevy_naga_reflect::{dynamic_shader::DynamicShader, reflect::ParameterCategory};
use processing_core::error::Result;

use crate::{
    compute::{Buffer, Compute},
    geometry::Geometry,
    image::Image,
    material::custom::CustomMaterial,
    particles::{Particles, grid::Grid},
    render::{filter::Filter, material::UntypedMaterial},
    shader_value::ShaderValue,
    uses::MaterialBindings,
};

/// What queued or recorded work tracks: a physical resource where there is one, else the entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Id {
    Entity(Entity),
    Image(AssetId<bevy::image::Image>),
    Buffer(AssetId<ShaderBuffer>),
    Mesh(AssetId<Mesh>),
    Material(UntypedAssetId),
}

/// The image or buffer entity that owns each asset.
#[derive(Resource, Default)]
pub struct AssetOwners(HashMap<Id, Entity>);

impl AssetOwners {
    pub fn get(&self, id: &Id) -> Option<Entity> {
        self.0.get(id).copied()
    }
}

pub(crate) fn own_image(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Image>(context.entity).map(|i| i.handle.id()) else {
        return;
    };
    own(&mut world, Id::Image(id), context.entity);
}

pub(crate) fn disown_image(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Image>(context.entity).map(|i| i.handle.id()) else {
        return;
    };
    disown(&mut world, Id::Image(id), context.entity);
}

pub(crate) fn own_buffer(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Buffer>(context.entity).map(|b| b.handle.id()) else {
        return;
    };
    own(&mut world, Id::Buffer(id), context.entity);
}

pub(crate) fn disown_buffer(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Buffer>(context.entity).map(|b| b.handle.id()) else {
        return;
    };
    disown(&mut world, Id::Buffer(id), context.entity);
}

fn own(world: &mut DeferredWorld, id: Id, entity: Entity) {
    if let Some(mut owners) = world.get_resource_mut::<AssetOwners>() {
        owners.0.insert(id, entity);
    }
}

fn disown(world: &mut DeferredWorld, id: Id, entity: Entity) {
    if let Some(mut owners) = world.get_resource_mut::<AssetOwners>()
        && owners.0.get(&id) == Some(&entity)
    {
        owners.0.remove(&id);
    }
}

/// `entity`, or the members it stands for, each with its identity.
fn identity(world: &World, entity: Entity, f: &mut impl FnMut(Entity, Id)) {
    if let Some(image) = world.get::<Image>(entity) {
        f(entity, Id::Image(image.handle.id()));
    } else if let Some(buffer) = world.get::<Buffer>(entity) {
        f(entity, Id::Buffer(buffer.handle.id()));
    } else if let Some(geometry) = world.get::<Geometry>(entity) {
        f(entity, Id::Mesh(geometry.handle.id()));
    } else if let Some(material) = world.get::<UntypedMaterial>(entity) {
        f(entity, Id::Material(material.0.id()));
    } else if let Some(grid) = world.get::<Grid>(entity) {
        for buffer in [grid.offsets, grid.cursor, grid.sorted] {
            identity(world, buffer, f);
        }
    } else if let Some(particles) = world.get::<Particles>(entity) {
        for &buffer in particles.buffers.values() {
            identity(world, buffer, f);
        }
        if let Some(connectivity) = particles.connectivity {
            identity(world, connectivity.index_buffer, f);
            identity(world, connectivity.indirect_buffer, f);
        }
        if let Some(lists) = particles.neighbor_lists {
            identity(world, lists.neighbors, f);
            identity(world, lists.count, f);
        }
    } else {
        f(entity, Id::Entity(entity));
    }
}

/// The identities `entity` stands for.
pub fn resolve(world: &World, entity: Entity, f: &mut impl FnMut(Id)) {
    identity(world, entity, &mut |_, id| f(id));
}

/// Something a use reads or writes; `entity` is `None` for a texture only a material asset holds.
#[derive(Clone, Copy, Debug)]
pub struct Dep {
    pub entity: Option<Entity>,
    pub id: Id,
    pub writes: bool,
}

/// Everything a use of `entity` reads and writes.
pub fn uses(world: &World, entity: Entity, f: &mut impl FnMut(Dep)) {
    let members = |entity: Entity, writes: bool, f: &mut dyn FnMut(Dep)| {
        identity(world, entity, &mut |entity, id| {
            f(Dep {
                entity: Some(entity),
                id,
                writes,
            })
        });
    };
    members(entity, false, f);
    if let Some(bindings) = world.get::<MaterialBindings>(entity) {
        for (bound, writes) in bindings.iter() {
            for &bound in bound {
                members(bound, writes, f);
            }
        }
    }
    if let Some(base) = standard_base(world, entity) {
        for texture in [
            &base.base_color_texture,
            &base.emissive_texture,
            &base.metallic_roughness_texture,
            &base.normal_map_texture,
            &base.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            f(Dep {
                entity: None,
                id: Id::Image(texture.id()),
                writes: false,
            });
        }
    }
    if let Some(compute) = world.get::<Compute>(entity) {
        for binding in compute.mesh_bindings.values() {
            let (crate::compute::MeshBindingRef::Attribute { geom, .. }
            | crate::compute::MeshBindingRef::Index { geom }) = *binding;
            members(geom, false, f);
        }
    }
}

fn standard_base(world: &World, entity: Entity) -> Option<&StandardMaterial> {
    use crate::{
        particles::material::ParticlesMaterial, render::material::ProcessingExtendedMaterial,
    };
    let id = world.get::<UntypedMaterial>(entity)?.0.id();
    if let Ok(id) = id.try_typed::<ProcessingExtendedMaterial>() {
        return world
            .resource::<Assets<ProcessingExtendedMaterial>>()
            .get(id)
            .map(|material| &material.base);
    }
    let id = id.try_typed::<ParticlesMaterial>().ok()?;
    world
        .resource::<Assets<ParticlesMaterial>>()
        .get(id)
        .map(|material| &material.base)
}

/// The entities the style `graphics` carries uses at render, though no command names them.
pub fn carried(world: &World, graphics: Entity, mut f: impl FnMut(Entity)) {
    let Some(state) = world.get::<crate::render::RenderState>(graphics) else {
        return;
    };
    for style in state.style.all() {
        if let crate::render::material::MaterialKey::Custom { entity, .. } = style.material_key {
            f(entity);
        }
        if let crate::render::style::Fill::Buffer(entity) = style.fill {
            f(entity);
        }
        if let Some(entity) = style.texture {
            f(entity);
        }
    }
}

/// Everything the commands `graphics` has recorded use when they render.
pub fn recorded_uses(
    world: &World,
    graphics: Entity,
    buffer: &crate::render::command::CommandBuffer,
    f: &mut impl FnMut(Dep),
) {
    for &referenced in buffer.references.keys() {
        uses(world, referenced, f);
    }
    carried(world, graphics, |entity| uses(world, entity, f));
}

/// What a piece of work reads and writes.
#[derive(Default, Debug)]
pub struct Access {
    pub reads: Vec<Id>,
    pub writes: Vec<Id>,
}

impl Access {
    pub fn read(&mut self, world: &World, entity: Entity) {
        resolve(world, entity, &mut |id| self.reads.push(id));
    }

    pub fn write(&mut self, world: &World, entity: Entity) {
        resolve(world, entity, &mut |id| self.writes.push(id));
    }

    /// What a draw or pass that names `entity` reads and writes.
    pub fn use_entity(&mut self, world: &World, entity: Entity) {
        uses(world, entity, &mut |dep| {
            self.reads.push(dep.id);
            if dep.writes {
                self.writes.push(dep.id);
            }
        });
    }

    /// The output of the graphics `graphics`, if it has one.
    pub fn output(&mut self, world: &World, graphics: Entity) {
        if let Some(surface) = world.get::<crate::graphics::GraphicsSurface>(graphics) {
            self.write(world, surface.0);
        }
    }
}

/// Call before changing material `entity`: queued work keeps the material as it is now.
pub fn edit_material(app: &mut App, entity: Entity) -> Result<()> {
    if conflicts(app, &[], &[entity])?.any() {
        crate::material::snapshot(app.world_mut(), entity)?;
        crate::uses::dependencies_changed(app.world_mut());
    }
    Ok(())
}

/// Call before changing the mesh of geometry `entity`: queued work keeps the mesh as it is now.
pub fn edit_mesh(app: &mut App, entity: Entity) -> Result<()> {
    if !conflicts(app, &[], &[entity])?.any() {
        return Ok(());
    }
    let world = app.world_mut();
    let handle = world
        .get::<Geometry>(entity)
        .ok_or(processing_core::error::ProcessingError::GeometryNotFound)?
        .handle
        .clone();
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let Some(mesh) = meshes.get(&handle).cloned() else {
        return Ok(());
    };
    let copy = meshes.add(mesh);
    if let Some(mut geometry) = world.get_mut::<Geometry>(entity) {
        geometry.handle = copy;
    }
    crate::uses::dependencies_changed(world);
    Ok(())
}

/// Where a write to GPU data goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritePlan {
    /// Nothing queued touches it: write now.
    Now,
    /// Queued work touches it: write after that work, in the next update. `after_gpu_writes` when
    /// queued work may also write it, so its CPU copy can't stand in for the parts not written.
    Ordered { after_gpu_writes: bool },
    /// Queued work touches it and the write can't be ordered: render that work first.
    Pump,
}

/// Call before writing `entity` on the GPU; `orderable` if the write can run as ordered work.
pub fn write(app: &mut App, entity: Entity, orderable: bool) -> Result<WritePlan> {
    work(app, &[], &[entity], orderable)
}

/// Call before GPU work that reads `reads` and writes `writes`; `orderable` if it can run as
/// ordered work.
pub fn work(
    app: &mut App,
    reads: &[Entity],
    writes: &[Entity],
    orderable: bool,
) -> Result<WritePlan> {
    let conflicts = conflicts(app, reads, writes)?;
    let world = app.world();
    let mut access = Access::default();
    for &entity in writes {
        access.write(world, entity);
    }
    let queued = world.resource::<QueuedAccess>();
    let after_gpu_writes = access
        .writes
        .iter()
        .any(|id| queued.gpu_writes.contains(id));
    Ok(plan(conflicts, orderable, after_gpu_writes))
}

fn plan(conflicts: Conflicts, orderable: bool, after_gpu_writes: bool) -> WritePlan {
    if !conflicts.any() {
        WritePlan::Now
    } else if orderable {
        WritePlan::Ordered { after_gpu_writes }
    } else {
        WritePlan::Pump
    }
}

/// Call before reading `entity` back to the CPU: true if queued work has to render first. Queued
/// GPU writes always do; copies of CPU data only when `current` says the CPU copy isn't current.
pub fn read(app: &mut App, entity: Entity, current: impl FnOnce(&World) -> bool) -> Result<bool> {
    let conflicts = conflicts(app, &[entity], &[])?;
    if !conflicts.writers {
        return Ok(false);
    }
    let world = app.world();
    let mut access = Access::default();
    access.read(world, entity);
    let queued = world.resource::<QueuedAccess>();
    let computed = access.reads.iter().any(|id| queued.gpu_writes.contains(id));
    Ok(computed || !current(world))
}

/// Call before recording an instanced draw of `particles`: their instances are packed before any
/// camera runs, so queued work writing them renders first.
pub fn prepared_read(app: &mut App, particles: Entity) -> Result<()> {
    crate::uses::close_writers(app, particles)?;
    let world = app.world();
    let mut access = Access::default();
    access.read(world, particles);
    if overlap(world.resource::<QueuedAccess>(), &access).writers {
        crate::graphics::pump(app);
    }
    Ok(())
}

/// The entities a use of `owner` touches besides `owner`, and those it writes.
pub fn touched(world: &World, owner: Entity) -> (Vec<Entity>, Vec<Entity>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    uses(world, owner, &mut |dep| {
        if let Some(entity) = dep.entity.filter(|&entity| entity != owner) {
            reads.push(entity);
            if dep.writes {
                writes.push(entity);
            }
        }
    });
    reads.sort();
    reads.dedup();
    writes.sort();
    writes.dedup();
    (reads, writes)
}

/// Where a dispatch of the kernel `shader` runs.
pub fn dispatch(app: &mut App, shader: Entity) -> Result<WritePlan> {
    let (touches, _) = touched(app.world(), shader);
    for &entity in &touches {
        crate::uses::close_writers_and_users(app, entity)?;
    }
    crate::graphics::publish_read(app, None, &touches)?;
    let world = app.world();
    // a kernel binding a canvas still drawing waits for it to render
    let drawing = touches.iter().any(|&entity| {
        world
            .get::<crate::graphics::SurfaceOwner>(entity)
            .is_some_and(|owner| {
                world
                    .get::<crate::graphics::Queued>(owner.graphics())
                    .is_some()
            })
    });
    if drawing {
        return Ok(WritePlan::Pump);
    }
    let conflicts = overlap(world.resource::<QueuedAccess>(), &kernel(world, shader));
    Ok(plan(conflicts, true, conflicts.writers))
}

/// Call before changing what queued work binds of `entity` (its size, sampler, or buffers): work that
/// uses it renders first.
pub fn structural(app: &mut App, entity: Entity) -> Result<()> {
    if conflicts(app, &[], &[entity])?.any() {
        crate::graphics::pump(app);
    }
    // the change that follows can alter what `entity` stands for
    crate::uses::dependencies_changed(app.world_mut());
    Ok(())
}

/// Call before moving `entity`: a graphics' view is read when its pass closes, anything else's when
/// draws of it close.
pub fn moved(app: &mut App, entity: Entity) -> Result<()> {
    if app
        .world()
        .get::<crate::graphics::Graphics>(entity)
        .is_some()
    {
        crate::graphics::close(app, entity)
    } else {
        close_users(app, entity)
    }
}

/// Call before changing what recorded draws of `entity` read when their pass closes.
pub fn close_users(app: &mut App, entity: Entity) -> Result<()> {
    crate::uses::close_writers_and_users(app, entity)
}

/// What a dispatch of the kernel `shader` reads and writes.
pub fn kernel(world: &World, shader: Entity) -> Access {
    let mut access = Access::default();
    access.use_entity(world, shader);
    access
}

/// What the passes waiting for the next update read and write.
#[derive(Resource, Default)]
pub struct QueuedAccess {
    reads: HashSet<Id>,
    writes: HashSet<Id>,
    /// Writes the GPU computes, rather than copies from a CPU copy.
    gpu_writes: HashSet<Id>,
}

impl QueuedAccess {
    pub fn record(&mut self, access: &Access) {
        self.record_copy(access);
        self.gpu_writes.extend(access.writes.iter().copied());
    }

    /// Records work that copies CPU data, which leaves CPU copies current.
    pub fn record_copy(&mut self, access: &Access) {
        self.reads.extend(access.reads.iter().copied());
        self.writes.extend(access.writes.iter().copied());
    }

    /// Clears what an update rendered, returning what its work computed on the GPU.
    pub fn take_gpu_writes(&mut self) -> HashSet<Id> {
        self.reads.clear();
        self.writes.clear();
        std::mem::take(&mut self.gpu_writes)
    }

    fn uses(&self, id: &Id) -> bool {
        self.reads.contains(id) || self.writes.contains(id)
    }
}

/// How queued work overlaps a piece of work about to happen.
#[derive(Debug, Clone, Copy, Default)]
pub struct Conflicts {
    /// Queued work reads something it writes.
    pub readers: bool,
    /// Queued work writes something it reads or writes.
    pub writers: bool,
}

impl Conflicts {
    pub fn any(self) -> bool {
        self.readers || self.writers
    }
}

/// Closes recorded work that touches `reads` or `writes`, then reports how queued work overlaps.
pub fn conflicts(app: &mut App, reads: &[Entity], writes: &[Entity]) -> Result<Conflicts> {
    for &entity in reads.iter().chain(writes) {
        crate::uses::close_writers_and_users(app, entity)?;
    }
    let world = app.world();
    let mut access = Access::default();
    for &entity in reads {
        access.read(world, entity);
    }
    for &entity in writes {
        access.write(world, entity);
    }
    Ok(overlap(world.resource::<QueuedAccess>(), &access))
}

fn overlap(queued: &QueuedAccess, access: &Access) -> Conflicts {
    Conflicts {
        readers: access.writes.iter().any(|id| queued.reads.contains(id)),
        writers: access
            .reads
            .iter()
            .chain(&access.writes)
            .any(|id| queued.writes.contains(id)),
    }
}

/// Whether binding `value` as `name` on `owner` lets its shader write it.
pub fn binding_writes(world: &World, owner: Entity, name: &str, value: &ShaderValue) -> bool {
    let Some(shader) = shader_of(world, owner) else {
        return false;
    };
    match value {
        ShaderValue::Grid(_) => ["offsets", "sorted"]
            .iter()
            .any(|suffix| parameter_writes(shader, &format!("{name}_{suffix}"))),
        _ => parameter_writes(shader, name),
    }
}

fn shader_of(world: &World, owner: Entity) -> Option<&DynamicShader> {
    if let Some(compute) = world.get::<Compute>(owner) {
        return Some(&compute.shader);
    }
    if let Some(filter) = world.get::<Filter>(owner) {
        return Some(&filter.shader);
    }
    let handle = world
        .get::<UntypedMaterial>(owner)?
        .0
        .clone()
        .try_typed::<CustomMaterial>()
        .ok()?;
    world
        .resource::<Assets<CustomMaterial>>()
        .get(&handle)
        .map(|material| &material.shader)
}

fn parameter_writes(shader: &DynamicShader, name: &str) -> bool {
    shader
        .reflection()
        .parameter(name)
        .is_some_and(|parameter| match parameter.category() {
            ParameterCategory::Storage { read_only }
            | ParameterCategory::StorageTexture { read_only } => !read_only,
            _ => false,
        })
}

/// Whether recorded or queued work still uses `entity` or what it owns, so destroying it waits.
pub fn in_use(world: &mut World, entity: Entity) -> bool {
    let mut owned = vec![entity];
    identity(world, entity, &mut |member, _| {
        if member != entity {
            owned.push(member);
        }
    });
    if let Some(surface) = world.get::<crate::graphics::GraphicsSurface>(entity) {
        owned.push(surface.0);
    }
    let owner = world
        .get::<crate::graphics::SurfaceOwner>(entity)
        .map(crate::graphics::SurfaceOwner::graphics);
    owned.extend(owner);
    // a graphics still drawing renders into what it owns
    let drawing = owned.iter().any(|&entity| {
        world.get::<crate::graphics::Queued>(entity).is_some()
            || world
                .get::<crate::render::command::CommandBuffer>(entity)
                .is_some_and(|buffer| !buffer.commands.is_empty())
    });
    if drawing {
        return true;
    }
    let mut access = Access::default();
    for &entity in &owned {
        access.read(world, entity);
    }
    let queued = world.resource::<QueuedAccess>();
    if access.reads.iter().any(|id| queued.uses(id)) {
        return true;
    }
    owned
        .into_iter()
        .any(|entity| crate::uses::recorded(world, entity))
}
