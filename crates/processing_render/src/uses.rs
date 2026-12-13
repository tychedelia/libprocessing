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
}

/// The entities a material reads besides its own asset, by uniform name.
#[derive(Component, Default)]
pub struct MaterialBindings(HashMap<String, Vec<Entity>>);

impl MaterialBindings {
    const SHADER: &'static str = "";

    pub fn with_shader(shader: Entity) -> Self {
        let mut bindings = Self::default();
        bindings.0.insert(Self::SHADER.into(), vec![shader]);
        bindings
    }

    pub fn bind(&mut self, name: &str, value: &ShaderValue) {
        let mut entities = Vec::new();
        value.entities(|entity| entities.push(entity));
        if entities.is_empty() {
            self.0.remove(name);
        } else {
            self.0.insert(name.into(), entities);
        }
    }

    fn contains(&self, entity: Entity) -> bool {
        self.0.values().flatten().any(|&bound| bound == entity)
    }

    fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        self.0.values().flatten().copied()
    }
}

fn refers_to(world: &World, buffer: &CommandBuffer, entity: Entity) -> bool {
    buffer.references.contains_key(&entity)
        || buffer.references.keys().any(|&referenced| {
            world
                .get::<MaterialBindings>(referenced)
                .is_some_and(|bindings| bindings.contains(entity))
        })
}

/// Adds what `graphics`' closed commands read at render to the queued uses.
pub(crate) fn queue(world: &mut World, graphics: Entity) {
    let Some(buffer) = world.get::<CommandBuffer>(graphics) else {
        return;
    };
    let mut reads = Vec::new();
    for (&entity, &read) in &buffer.references {
        if read == Read::AtRender {
            reads.push(entity);
            if let Some(bindings) = world.get::<MaterialBindings>(entity) {
                reads.extend(bindings.entities());
            }
        }
    }
    let drained = buffer.commands.is_empty();
    world.resource_mut::<QueuedUses>().0.extend(reads);
    if drained && let Some(mut buffer) = world.get_mut::<CommandBuffer>(graphics) {
        buffer.references.clear();
    }
}

/// Every queued pass has rendered.
pub(crate) fn rendered(world: &mut World) {
    world.resource_mut::<QueuedUses>().0.clear();
}

/// Whether any recorded or queued draw still refers to `entity`.
pub fn in_use(world: &mut World, entity: Entity) -> bool {
    let mut buffers = world.query::<&CommandBuffer>();
    let world: &World = world;
    world.resource::<QueuedUses>().contains(entity)
        || buffers
            .iter(world)
            .any(|buffer| refers_to(world, buffer, entity))
}

/// Closes the recorded commands of every graphics but `except` that refer to `entity`, so they
/// keep what `entity` is now.
pub fn close_users(app: &mut App, entity: Entity, except: Option<Entity>) -> Result<()> {
    let mut buffers = app.world_mut().query::<(Entity, &CommandBuffer)>();
    let world = app.world();
    let users: Vec<Entity> = buffers
        .iter(world)
        .filter(|&(graphics, buffer)| {
            Some(graphics) != except
                && !buffer.commands.is_empty()
                && refers_to(world, buffer, entity)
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
    close_users(app, entity, None)?;
    let surface = app
        .world()
        .get::<crate::graphics::GraphicsSurface>(entity)
        .map(|surface| surface.0);
    if let Some(surface) = surface {
        close_users(app, surface, None)?;
    }
    let queued = app.world().resource::<QueuedUses>();
    if queued.contains(entity) || surface.is_some_and(|surface| queued.contains(surface)) {
        crate::graphics::pump(app);
    }
    Ok(())
}

/// Call before moving `entity`: a graphics' view is read when its pass renders, anything else's
/// when draws of it are.
pub fn touch_transform(app: &mut App, entity: Entity) -> Result<()> {
    if app
        .world()
        .get::<crate::graphics::Graphics>(entity)
        .is_some()
    {
        crate::graphics::flush(app, entity)
    } else {
        touch(app, entity)
    }
}
