use bevy::{ecs::entity::EntityHashSet, platform::collections::HashMap, prelude::*};
use processing_core::error::Result;

use crate::{
    render::command::{CommandBuffer, Read},
    shader_value::ShaderValue,
};

/// `entity` and the buffers it stands for when bound.
pub(crate) fn expand(world: &World, entity: Entity, mut f: impl FnMut(Entity)) {
    f(entity);
    if let Some(grid) = world.get::<crate::particles::grid::Grid>(entity) {
        f(grid.offsets);
        f(grid.cursor);
        f(grid.sorted);
    }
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
pub(crate) fn read_through(world: &World, entity: Entity, mut f: impl FnMut(Entity)) {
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
    let mut targets = Vec::new();
    crate::access::resolve(world, entity, &mut |id| targets.push(id));
    let mut found = false;
    let mut check = |read: Entity| {
        if !found {
            let mut test = |id| found |= targets.contains(&id);
            crate::access::resolve(world, read, &mut test);
            crate::access::material_textures(world, read, &mut test);
        }
    };
    for &referenced in buffer.references.keys() {
        check(referenced);
        read_through(world, referenced, &mut check);
    }
    state_reads(world, graphics, &mut check);
    found
}

/// Records what `graphics`' closed commands and their starting style `carried` read and write.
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
    if let Some(mut buffer) = world.get_mut::<CommandBuffer>(graphics)
        && buffer.commands.is_empty()
    {
        buffer.references.clear();
    }
}

/// Records what a queued filter pass of `shader` over `graphics` reads and writes.
pub(crate) fn queue_bindings(world: &mut World, shader: Entity, graphics: Entity) {
    let mut access = crate::access::Access::default();
    access.bindings(world, shader);
    access.reads.push(crate::access::Id::Entity(graphics));
    access.writes.push(crate::access::Id::Entity(graphics));
    world
        .resource_mut::<crate::access::QueuedAccess>()
        .record(&access);
}

/// Every graphics' recorded commands, kept across calls.
#[derive(Resource)]
pub(crate) struct CommandBuffers(QueryState<(Entity, &'static CommandBuffer)>);

impl FromWorld for CommandBuffers {
    fn from_world(world: &mut World) -> Self {
        Self(world.query())
    }
}

/// The graphics but `except` whose recorded commands refer to `entity`.
fn users(world: &mut World, entity: Entity, except: Option<Entity>) -> Vec<Entity> {
    world.resource_scope(|world, mut buffers: Mut<CommandBuffers>| {
        buffers.0.update_archetypes(world);
        let world: &World = world;
        buffers
            .0
            .iter_manual(world)
            .filter(|&(graphics, buffer)| {
                Some(graphics) != except && refers_to(world, graphics, buffer, entity)
            })
            .map(|(graphics, _)| graphics)
            .collect()
    })
}

/// Whether the commands `graphics` has recorded bind `entity` writable, through a material.
fn writes_to(world: &World, graphics: Entity, buffer: &CommandBuffer, entity: Entity) -> bool {
    if buffer.commands.is_empty() {
        return false;
    }
    let mut targets = Vec::new();
    crate::access::resolve(world, entity, &mut |id| targets.push(id));
    let mut found = false;
    let mut check = |owner: Entity| {
        let Some(bindings) = world.get::<MaterialBindings>(owner) else {
            return;
        };
        for (entities, written) in bindings.iter() {
            if !written {
                continue;
            }
            for &bound in entities {
                expand(world, bound, |written| {
                    crate::access::resolve(world, written, &mut |id| {
                        found |= targets.contains(&id);
                    });
                });
            }
        }
    };
    for &referenced in buffer.references.keys() {
        check(referenced);
    }
    state_reads(world, graphics, &mut check);
    found
}

/// Closes the recorded commands of every graphics that write `entity` through a material.
pub(crate) fn close_writers(app: &mut App, entity: Entity) -> Result<()> {
    let writers: Vec<Entity> =
        app.world_mut()
            .resource_scope(|world, mut buffers: Mut<CommandBuffers>| {
                buffers.0.update_archetypes(world);
                let world: &World = world;
                buffers
                    .0
                    .iter_manual(world)
                    .filter(|&(graphics, buffer)| writes_to(world, graphics, buffer, entity))
                    .map(|(graphics, _)| graphics)
                    .collect()
            });
    for graphics in writers {
        crate::graphics::close(app, graphics)?;
    }
    Ok(())
}

/// Whether recorded commands of any graphics refer to `entity`.
pub(crate) fn recorded(world: &mut World, entity: Entity) -> bool {
    !users(world, entity, None).is_empty()
}

/// Closes the recorded commands of every graphics but `except` that refer to `entity`.
pub fn close_users(app: &mut App, entity: Entity, except: Option<Entity>) -> Result<()> {
    for graphics in users(app.world_mut(), entity, except) {
        crate::graphics::close(app, graphics)?;
    }
    Ok(())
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

/// Entities whose recorded users and writers are closed, until recorded dependencies change.
#[derive(Resource, Default)]
pub(crate) struct ClosedUsers(EntityHashSet);

impl ClosedUsers {
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Call when what recorded commands depend on may have changed.
pub(crate) fn dependencies_changed(world: &mut World) {
    world.resource_mut::<ClosedUsers>().0.clear();
}

/// The graphics that renders into the surface `entity`.
fn canvas_owner(world: &World, entity: Entity) -> Option<Entity> {
    world
        .get::<crate::graphics::SurfaceOwner>(entity)
        .map(crate::graphics::SurfaceOwner::graphics)
}

/// Closes recorded draws of other graphics that sample `graphics` or its output, once until
/// recorded dependencies change.
pub(crate) fn close_readers(app: &mut App, graphics: Entity) -> Result<()> {
    let surface = app
        .world()
        .get::<crate::graphics::GraphicsSurface>(graphics)
        .map(|surface| surface.0);
    for entity in std::iter::once(graphics).chain(surface) {
        if app.world().resource::<ClosedUsers>().0.contains(&entity) {
            continue;
        }
        close_users(app, entity, Some(graphics))?;
        app.world_mut()
            .resource_mut::<ClosedUsers>()
            .0
            .insert(entity);
    }
    Ok(())
}

/// Closes what is recorded to use or render into `entity`.
pub(crate) fn close_writers_and_users(app: &mut App, entity: Entity) -> Result<()> {
    if app.world().resource::<ClosedUsers>().0.contains(&entity) {
        return Ok(());
    }
    if let Some(owner) = canvas_owner(app.world(), entity) {
        crate::graphics::close(app, owner)?;
    }
    close_users(app, entity, None)?;
    app.world_mut()
        .resource_mut::<ClosedUsers>()
        .0
        .insert(entity);
    Ok(())
}
