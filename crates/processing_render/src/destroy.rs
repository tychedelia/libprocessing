use bevy::prelude::*;
use processing_core::error::Result;

/// What a destroy tears down.
#[derive(Clone, Copy, Debug)]
pub enum DestroyKind {
    Surface,
    Graphics,
    Image,
    Light,
    Geometry,
    Material,
    Buffer,
    Particles,
}

/// A destroy waiting for the work that uses its entity to render.
#[derive(Component)]
pub struct PendingDestroy(DestroyKind);

fn run(world: &mut World, entity: Entity, kind: DestroyKind) -> Result<()> {
    match kind {
        DestroyKind::Surface => world.run_system_cached_with(crate::surface::destroy, entity),
        DestroyKind::Graphics => world.run_system_cached_with(crate::graphics::destroy, entity),
        DestroyKind::Image => world.run_system_cached_with(crate::image::destroy, entity),
        DestroyKind::Light => world.run_system_cached_with(crate::light::destroy, entity),
        DestroyKind::Geometry => world.run_system_cached_with(crate::geometry::destroy, entity),
        DestroyKind::Material => world.run_system_cached_with(crate::material::destroy, entity),
        DestroyKind::Buffer => world.run_system_cached_with(crate::compute::destroy_buffer, entity),
        DestroyKind::Particles => world.run_system_cached_with(crate::particles::destroy, entity),
    }
    .unwrap()
}

/// Destroys `entity` now, or once no recorded or queued work uses it.
pub fn request(world: &mut World, entity: Entity, kind: DestroyKind) -> Result<()> {
    if crate::access::in_use(world, entity) {
        let mut entity = world.entity_mut(entity);
        if !entity.contains::<PendingDestroy>() {
            entity.insert(PendingDestroy(kind));
        }
        Ok(())
    } else {
        run(world, entity, kind)
    }
}

/// Runs the waiting destroys whose entity nothing uses anymore.
pub fn run_pending(world: &mut World) {
    let pending: Vec<(Entity, DestroyKind)> = world
        .query::<(Entity, &PendingDestroy)>()
        .iter(world)
        .map(|(entity, pending)| (entity, pending.0))
        .collect();
    for (entity, kind) in pending {
        // an earlier destroy in this pass can despawn what it owned
        if world.get::<PendingDestroy>(entity).is_none() || crate::access::in_use(world, entity) {
            continue;
        }
        world.entity_mut(entity).remove::<PendingDestroy>();
        if let Err(error) = run(world, entity, kind) {
            debug!("deferred destroy failed: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        access::QueuedAccess,
        render::command::{CommandBuffer, DrawCommand},
    };

    #[derive(Component)]
    struct Thing;

    fn world() -> World {
        let mut world = World::new();
        world.init_resource::<QueuedAccess>();
        world.init_resource::<crate::access::CommandBuffers>();
        world.init_resource::<crate::access::ClosedUsers>();
        world
    }

    #[test]
    fn nothing_uses_an_entity_no_command_refers_to() {
        let mut world = world();
        world.spawn(CommandBuffer::new());
        let thing = world.spawn(Thing).id();
        assert!(!crate::access::in_use(&mut world, thing));
    }

    #[test]
    fn recorded_commands_use_what_they_refer_to() {
        let mut world = world();
        let thing = world.spawn(Thing).id();
        let mut buffer = CommandBuffer::new();
        buffer.push(DrawCommand::Geometry(thing));
        let graphics = world.spawn(buffer).id();
        assert!(crate::access::in_use(&mut world, thing));

        world.get_mut::<CommandBuffer>(graphics).unwrap().clear();
        assert!(!crate::access::in_use(&mut world, thing));
    }

    #[test]
    fn a_pending_destroy_waits_then_runs() {
        let mut world = world();
        let thing = world.spawn(Thing).id();
        let mut buffer = CommandBuffer::new();
        buffer.push(DrawCommand::Geometry(thing));
        let graphics = world.spawn(buffer).id();

        request(&mut world, thing, DestroyKind::Buffer).unwrap();
        run_pending(&mut world);
        assert!(world.get_entity(thing).is_ok());

        world.get_mut::<CommandBuffer>(graphics).unwrap().clear();
        run_pending(&mut world);
        assert!(world.get_entity(thing).is_err());
    }

    #[test]
    fn unrelated_commands_do_not_use_an_entity() {
        let mut world = world();
        let other = world.spawn(Thing).id();
        let mut buffer = CommandBuffer::new();
        buffer.push(DrawCommand::Geometry(other));
        world.spawn(buffer);
        let thing = world.spawn(Thing).id();
        assert!(!crate::access::in_use(&mut world, thing));
    }
}
