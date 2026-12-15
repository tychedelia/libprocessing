//! Deferred destroy: a destroy waits until no recorded or queued draw refers to the entity.

use bevy::prelude::*;
use processing_core::error::Result;

type Destroy = Box<dyn FnOnce(&mut World) -> Result<()> + Send + Sync>;

/// Destroys waiting for the draws that refer to their entity to render.
#[derive(Resource, Default)]
pub struct PendingDestroys(Vec<(Entity, Destroy)>);

/// Runs `destroy` now, or once no draw refers to `entity`.
pub fn request(
    world: &mut World,
    entity: Entity,
    destroy: impl FnOnce(&mut World) -> Result<()> + Send + Sync + 'static,
) -> Result<()> {
    if crate::uses::in_use(world, entity) {
        world
            .get_resource_or_insert_with(PendingDestroys::default)
            .0
            .push((entity, Box::new(destroy)));
        Ok(())
    } else {
        destroy(world)
    }
}

/// Runs the waiting destroys whose entity no draw refers to anymore.
pub fn run_pending(world: &mut World) {
    let Some(mut pending) = world.get_resource_mut::<PendingDestroys>() else {
        return;
    };
    let waiting = std::mem::take(&mut pending.0);
    let mut still_waiting = Vec::new();
    for (entity, destroy) in waiting {
        if crate::uses::in_use(world, entity) {
            still_waiting.push((entity, destroy));
        } else if let Err(error) = destroy(world) {
            debug!("deferred destroy failed: {error}");
        }
    }
    world
        .resource_mut::<PendingDestroys>()
        .0
        .extend(still_waiting);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compute_camera::PendingCompute,
        render::command::{CommandBuffer, DrawCommand},
        uses::QueuedUses,
    };

    #[derive(Component)]
    struct Thing;

    fn despawn(entity: Entity) -> impl FnOnce(&mut World) -> Result<()> + Send + Sync {
        move |world| {
            world.despawn(entity);
            Ok(())
        }
    }

    fn world() -> World {
        let mut world = World::new();
        world.init_resource::<QueuedUses>();
        world.init_resource::<PendingCompute>();
        world
    }

    #[test]
    fn a_destroy_runs_at_once_when_nothing_refers_to_it() {
        let mut world = world();
        world.spawn(CommandBuffer::new());
        let thing = world.spawn(Thing).id();
        request(&mut world, thing, despawn(thing)).unwrap();
        assert!(world.get_entity(thing).is_err());
    }

    #[test]
    fn a_destroy_waits_for_commands_that_refer_to_it() {
        let mut world = world();
        let thing = world.spawn(Thing).id();
        let mut buffer = CommandBuffer::new();
        buffer.push(DrawCommand::Geometry(thing));
        let graphics = world.spawn(buffer).id();

        request(&mut world, thing, despawn(thing)).unwrap();
        run_pending(&mut world);
        assert!(
            world.get_entity(thing).is_ok(),
            "still referenced by recorded commands"
        );

        world.get_mut::<CommandBuffer>(graphics).unwrap().clear();
        run_pending(&mut world);
        assert!(world.get_entity(thing).is_err());
    }

    #[test]
    fn unrelated_commands_do_not_hold_a_destroy() {
        let mut world = world();
        let other = world.spawn(Thing).id();
        let mut buffer = CommandBuffer::new();
        buffer.push(DrawCommand::Geometry(other));
        world.spawn(buffer);
        let thing = world.spawn(Thing).id();

        request(&mut world, thing, despawn(thing)).unwrap();
        assert!(world.get_entity(thing).is_err());
    }
}
