use bevy::{ecs::entity::EntityHashSet, platform::collections::HashMap, prelude::*};
use processing_core::error::Result;

use crate::{
    render::command::{CommandBuffer, Read},
    shader_value::ShaderValue,
};

/// Everything a closed pass still waiting to render will read.
#[derive(Resource, Default)]
pub struct QueuedUses(EntityHashSet);

impl QueuedUses {
    pub fn contains(&self, entity: Entity) -> bool {
        self.0.contains(&entity)
    }

    pub fn iter(&self) -> impl Iterator<Item = Entity> + '_ {
        self.0.iter().copied()
    }
}

/// `entity` and the buffers it stands for when bound.
pub(crate) fn expand(world: &World, entity: Entity, mut f: impl FnMut(Entity)) {
    f(entity);
    if let Some(grid) = world.get::<crate::particles::grid::Grid>(entity) {
        f(grid.offsets);
        f(grid.cursor);
        f(grid.sorted);
    }
}

/// Whether `entity` is bound where it can be written.
fn writable(world: &World, entity: Entity) -> bool {
    world
        .get::<crate::compute::Buffer>(entity)
        .is_some_and(|buffer| buffer.bound_rw)
        || world
            .get::<crate::image::Image>(entity)
            .is_some_and(|image| image.bound_rw)
}

/// Whether queued work may write `entity`.
pub(crate) fn written_by_queued(world: &World, entity: Entity) -> bool {
    world
        .resource::<crate::compute_camera::PendingCompute>()
        .contains(entity)
        || (world.resource::<QueuedUses>().contains(entity) && writable(world, entity))
}

/// Closes recorded draws using `entity` and says whether queued work may write it.
pub fn queued_write(app: &mut App, entity: Entity) -> Result<bool> {
    queued_use(app, entity)?;
    Ok(written_by_queued(app.world(), entity))
}

/// The entities a material reads besides its own asset, by uniform name, and whether its shader can
/// write them.
#[derive(Component, Default)]
pub struct MaterialBindings(HashMap<String, (Vec<Entity>, bool)>);

impl MaterialBindings {
    const SHADER: &'static str = "";

    pub fn with_shader(shader: Entity) -> Self {
        let mut bindings = Self::default();
        bindings
            .0
            .insert(Self::SHADER.into(), (vec![shader], false));
        bindings
    }

    pub fn bind(&mut self, name: &str, value: &ShaderValue, writes: bool) {
        let mut entities = Vec::new();
        value.entities(|entity| entities.push(entity));
        if entities.is_empty() {
            self.0.remove(name);
        } else {
            self.0.insert(name.into(), (entities, writes));
        }
    }

    pub fn bind_entity(&mut self, name: &str, entity: Option<Entity>) {
        match entity {
            Some(entity) => {
                self.0.insert(name.into(), (vec![entity], false));
            }
            None => {
                self.0.remove(name);
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[Entity], bool)> + '_ {
        self.0
            .values()
            .map(|(entities, writes)| (entities.as_slice(), *writes))
    }

    fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.0
            .values()
            .flat_map(|(entities, _)| entities.iter().copied())
    }
}

/// The entities a draw referring to `entity` reads besides `entity` itself.
fn read_through(world: &World, entity: Entity, mut f: impl FnMut(Entity)) {
    if let Some(bindings) = world.get::<MaterialBindings>(entity) {
        for bound in bindings.entities() {
            expand(world, bound, &mut f);
        }
    }
    if let Some(particles) = world.get::<crate::particles::Particles>(entity) {
        particles.buffers.values().copied().for_each(&mut f);
        if let Some(connectivity) = particles.connectivity {
            f(connectivity.index_buffer);
            f(connectivity.indirect_buffer);
        }
        if let Some(lists) = particles.neighbor_lists {
            f(lists.neighbors);
            f(lists.count);
        }
    }
}

/// What the style `graphics` carries reads at render, though no command names it.
pub(crate) fn state_reads(world: &World, graphics: Entity, mut f: impl FnMut(Entity)) {
    let Some(state) = world.get::<crate::render::RenderState>(graphics) else {
        return;
    };
    for style in state.style.all() {
        if let crate::render::material::MaterialKey::Custom { entity, .. } = style.material_key {
            f(entity);
            read_through(world, entity, &mut f);
        }
        if let crate::render::style::Fill::Buffer(entity) = style.fill {
            f(entity);
        }
        if let Some(entity) = style.texture {
            f(entity);
        }
    }
}

/// Whether the commands `graphics` has recorded read `entity` at render.
fn refers_to(world: &World, graphics: Entity, buffer: &CommandBuffer, entity: Entity) -> bool {
    if buffer.commands.is_empty() {
        return false;
    }
    let mut found = buffer.references.contains_key(&entity);
    for &referenced in buffer.references.keys() {
        read_through(world, referenced, |read| found |= read == entity);
    }
    state_reads(world, graphics, |read| found |= read == entity);
    found
}

/// Adds what `graphics`' closed commands and their starting style `carried` read to the queued uses.
pub(crate) fn queue(world: &mut World, graphics: Entity, carried: Vec<Entity>, presents: bool) {
    let Some(buffer) = world.get::<CommandBuffer>(graphics) else {
        return;
    };
    let mut access = crate::access::Access::default();
    for &entity in &carried {
        access.use_entity(world, entity);
    }
    for (&entity, &read) in &buffer.references {
        if read == Read::AtRender {
            access.use_entity(world, entity);
        }
    }
    access.writes.push(crate::access::Id::Entity(graphics));
    if presents {
        access.output(world, graphics);
    }
    world
        .resource_mut::<crate::access::QueuedAccess>()
        .record(&access);
    let Some(buffer) = world.get::<CommandBuffer>(graphics) else {
        return;
    };
    let mut reads = carried;
    for (&entity, &read) in &buffer.references {
        if read == Read::AtRender {
            reads.push(entity);
            read_through(world, entity, |read| reads.push(read));
        }
    }
    let drained = buffer.commands.is_empty();
    for &entity in &reads {
        if world.get::<crate::material::Unshared>(entity).is_some() {
            world
                .entity_mut(entity)
                .remove::<crate::material::Unshared>();
        }
    }
    world.resource_mut::<QueuedUses>().0.extend(reads);
    if drained && let Some(mut buffer) = world.get_mut::<CommandBuffer>(graphics) {
        buffer.references.clear();
    }
}

/// Adds what a queued filter pass of `shader` over `graphics` uses to the queued uses.
pub(crate) fn queue_bindings(world: &mut World, shader: Entity, graphics: Entity) {
    let mut access = crate::access::Access::default();
    access.bindings(world, shader);
    access.reads.push(crate::access::Id::Entity(graphics));
    access.writes.push(crate::access::Id::Entity(graphics));
    world
        .resource_mut::<crate::access::QueuedAccess>()
        .record(&access);
    let mut reads = Vec::new();
    if let Some(bindings) = world.get::<MaterialBindings>(shader) {
        for bound in bindings.entities() {
            expand(world, bound, |entity| reads.push(entity));
        }
    }
    world.resource_mut::<QueuedUses>().0.extend(reads);
}

/// Every queued pass has rendered.
pub(crate) fn rendered(world: &mut World) {
    world.resource_mut::<QueuedUses>().0.clear();
    world.resource_mut::<crate::access::QueuedAccess>().clear();
}

/// Whether any recorded or queued work still uses `entity` or what it owns.
pub fn in_use(world: &mut World, entity: Entity) -> bool {
    let mut buffers = world.query::<(Entity, &CommandBuffer)>();
    let mut canvases = world.query::<(
        &crate::graphics::GraphicsSurface,
        Has<crate::graphics::Queued>,
    )>();
    let world: &World = world;
    let mut owned = vec![entity];
    if let Some(surface) = world.get::<crate::graphics::GraphicsSurface>(entity) {
        owned.push(surface.0);
    }
    if world.get::<crate::particles::Particles>(entity).is_some() {
        read_through(world, entity, |buffer| owned.push(buffer));
    }
    let queued = world.resource::<QueuedUses>();
    let pending = world.resource::<crate::compute_camera::PendingCompute>();
    owned.iter().any(|&entity| {
        queued.contains(entity)
            || pending.contains(entity)
            || world.get::<crate::graphics::Queued>(entity).is_some()
            || canvases
                .iter(world)
                .any(|(surface, queued)| queued && surface.0 == entity)
            || buffers
                .iter(world)
                .any(|(graphics, buffer)| refers_to(world, graphics, buffer, entity))
    })
}

/// Closes the recorded commands of every graphics but `except` that refer to `entity`.
pub fn close_users(app: &mut App, entity: Entity, except: Option<Entity>) -> Result<()> {
    let mut buffers = app.world_mut().query::<(Entity, &CommandBuffer)>();
    let world = app.world();
    let users: Vec<Entity> = buffers
        .iter(world)
        .filter(|&(graphics, buffer)| {
            Some(graphics) != except && refers_to(world, graphics, buffer, entity)
        })
        .map(|(graphics, _)| graphics)
        .collect();
    for graphics in users {
        crate::graphics::close(app, graphics)?;
    }
    Ok(())
}

/// Whether a queued pass draws `graphics` as an image.
pub fn graphics_read_by_queued(world: &World, graphics: Entity) -> bool {
    let queued = world.resource::<QueuedUses>();
    queued.contains(graphics)
        || world
            .get::<crate::graphics::GraphicsSurface>(graphics)
            .is_some_and(|surface| queued.contains(surface.0))
}

/// Closes the recorded commands of every other graphics that draw `graphics` as an image.
pub fn close_graphics_users(app: &mut App, graphics: Entity) -> Result<()> {
    close_users(app, graphics, Some(graphics))?;
    if let Some(surface) = app
        .world()
        .get::<crate::graphics::GraphicsSurface>(graphics)
    {
        close_users(app, surface.0, Some(graphics))?;
    }
    Ok(())
}

/// Call before changing `entity` on the CPU: draws issued so far keep what it is now.
pub fn touch(app: &mut App, entity: Entity) -> Result<()> {
    if queued_use(app, entity)? {
        crate::graphics::pump(app);
    }
    Ok(())
}

/// The graphics that renders into the surface `entity`.
fn canvas_owner(world: &mut World, entity: Entity) -> Option<Entity> {
    world
        .query::<(Entity, &crate::graphics::GraphicsSurface)>()
        .iter(world)
        .find(|(_, surface)| surface.0 == entity)
        .map(|(graphics, _)| graphics)
}

/// Closes what is recorded to use or render into `entity`.
pub(crate) fn close_writers_and_users(app: &mut App, entity: Entity) -> Result<()> {
    if let Some(owner) = canvas_owner(app.world_mut(), entity) {
        crate::graphics::close(app, owner)?;
    }
    close_users(app, entity, None)
}

/// Closes the recorded commands that use `entity` and says whether queued work still uses it.
pub fn queued_use(app: &mut App, entity: Entity) -> Result<bool> {
    let used = queued_use_old(app, entity)?;
    crate::access::check_against(app, entity, used, "use");
    Ok(used)
}

fn queued_use_old(app: &mut App, entity: Entity) -> Result<bool> {
    close_writers_and_users(app, entity)?;
    if let Some(owner) = canvas_owner(app.world_mut(), entity)
        && app.world().get::<crate::graphics::Queued>(owner).is_some()
    {
        return Ok(true);
    }
    let surface = app
        .world()
        .get::<crate::graphics::GraphicsSurface>(entity)
        .map(|surface| surface.0);
    if let Some(surface) = surface {
        close_users(app, surface, None)?;
    }
    let world = app.world();
    let queued = world.resource::<QueuedUses>();
    let pending = world.resource::<crate::compute_camera::PendingCompute>();
    let used = |entity: Entity| queued.contains(entity) || pending.contains(entity);
    Ok(used(entity) || surface.is_some_and(used))
}

/// Where a kernel dispatched now has to run.
pub struct KernelPlacement {
    /// Something it binds is a graphics with queued commands, which have to render first.
    pub pump: bool,
    /// Something queued uses what it binds, so it runs after that in the next update.
    pub queue: bool,
    pub touches: Vec<Entity>,
}

/// Closes the recorded commands that use what `shader` binds and decides where its dispatch runs.
pub fn kernel_placement(app: &mut App, shader: Entity) -> Result<KernelPlacement> {
    let world = app.world();
    let mut touches = Vec::new();
    if let Some(bindings) = world.get::<MaterialBindings>(shader) {
        for bound in bindings.entities() {
            expand(world, bound, |entity| touches.push(entity));
        }
    }
    if let Some(compute) = world.get::<crate::compute::Compute>(shader) {
        touches.extend(compute.mesh_bindings.values().map(|binding| match binding {
            crate::compute::MeshBindingRef::Attribute { geom, .. }
            | crate::compute::MeshBindingRef::Index { geom } => *geom,
        }));
    }
    for &entity in &touches {
        close_writers_and_users(app, entity)?;
    }
    crate::graphics::publish_read(app, None, &touches)?;
    let mut canvases = app.world_mut().query::<(
        &crate::graphics::GraphicsSurface,
        Has<crate::graphics::Queued>,
    )>();
    let world = app.world();
    let pump = touches.iter().any(|&entity| {
        canvases
            .iter(world)
            .any(|(surface, canvas_queued)| canvas_queued && surface.0 == entity)
    });
    let queued = world.resource::<QueuedUses>();
    let pending = world.resource::<crate::compute_camera::PendingCompute>();
    let queue = !pump
        && touches
            .iter()
            .any(|&entity| queued.contains(entity) || pending.contains(entity));
    Ok(KernelPlacement {
        pump,
        queue,
        touches,
    })
}

/// Call before moving `entity`; a graphics' view is read at close, anything else's at draw.
pub fn touch_transform(app: &mut App, entity: Entity) -> Result<()> {
    if app
        .world()
        .get::<crate::graphics::Graphics>(entity)
        .is_some()
    {
        crate::graphics::close(app, entity)
    } else {
        touch(app, entity)
    }
}
