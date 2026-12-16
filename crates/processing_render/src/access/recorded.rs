use bevy::{platform::collections::HashSet, prelude::*};
use processing_core::error::Result;

use super::{AccessSet, ResourceId, carried, uses};
use crate::{graphics::SurfaceOwner, render::command::CommandBuffer};

/// Every graphics' recorded commands, kept across calls.
#[derive(Resource)]
pub(crate) struct CommandBuffers(QueryState<(Entity, &'static CommandBuffer)>);

impl FromWorld for CommandBuffers {
    fn from_world(world: &mut World) -> Self {
        Self(world.query())
    }
}

/// Ids whose recorded users and writers are closed, until recorded dependencies change.
#[derive(Resource, Default)]
pub(crate) struct ClosedUsers(HashSet<ResourceId>);

impl ClosedUsers {
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
}

/// Call when what recorded commands depend on may have changed.
pub(crate) fn dependencies_changed(world: &mut World) {
    world.resource_mut::<ClosedUsers>().clear();
}

pub(crate) fn forget_closed_users(mut closed: ResMut<ClosedUsers>) {
    closed.clear();
}

/// Graphics other than `except` whose recorded commands use, or with `writes_only` write, any of `targets`.
fn users(
    world: &mut World,
    targets: &HashSet<ResourceId>,
    except: Option<Entity>,
    writes_only: bool,
) -> Vec<Entity> {
    if targets.is_empty() {
        return Vec::new();
    }
    world.resource_scope(|world, mut buffers: Mut<CommandBuffers>| {
        buffers.0.update_archetypes(world);
        let world: &World = world;
        buffers
            .0
            .iter_manual(world)
            .filter(|&(graphics, buffer)| {
                Some(graphics) != except
                    && !buffer.commands.is_empty()
                    && uses_any(world, graphics, buffer, targets, writes_only)
            })
            .map(|(graphics, _)| graphics)
            .collect()
    })
}

fn uses_any(
    world: &World,
    graphics: Entity,
    buffer: &CommandBuffer,
    targets: &HashSet<ResourceId>,
    writes_only: bool,
) -> bool {
    let mut found = false;
    let mut check = |entity| {
        uses(world, entity, &mut |dep| {
            found |= (dep.writes || !writes_only) && targets.contains(&dep.id);
        })
    };
    for &referenced in buffer.references.keys() {
        check(referenced);
    }
    carried(world, graphics, check);
    found
}

fn close_all(app: &mut App, graphics: Vec<Entity>) -> Result<()> {
    for graphics in graphics {
        crate::graphics::close(app, graphics)?;
    }
    Ok(())
}

/// Closes what is recorded to use or render into anything in `set`.
pub fn close_dependencies(app: &mut App, set: &AccessSet) -> Result<()> {
    let world = app.world();
    let closed = &world.resource::<ClosedUsers>().0;
    let pending: HashSet<ResourceId> = set.ids().filter(|id| !closed.contains(id)).collect();
    if pending.is_empty() {
        return Ok(());
    }
    let owners: Vec<Entity> = set
        .iter()
        .filter(|dep| pending.contains(&dep.id))
        .filter_map(|dep| world.get::<SurfaceOwner>(dep.entity?))
        .map(SurfaceOwner::graphics)
        .collect();
    close_all(app, owners)?;
    let users = users(app.world_mut(), &pending, None, false);
    close_all(app, users)?;
    app.world_mut()
        .resource_mut::<ClosedUsers>()
        .0
        .extend(pending);
    Ok(())
}

/// Closes the recorded commands of every graphics that write anything in `set` through a material.
pub(crate) fn close_writers(app: &mut App, set: &AccessSet) -> Result<()> {
    let targets = set.ids().collect();
    let writers = users(app.world_mut(), &targets, None, true);
    close_all(app, writers)
}

/// Whether recorded commands of any graphics refer to anything in `set`.
pub(crate) fn recorded(world: &mut World, set: &AccessSet) -> bool {
    let targets = set.ids().collect();
    !users(world, &targets, None, false).is_empty()
}

/// `graphics` and its output.
fn graphics_ids(world: &World, graphics: Entity) -> Vec<ResourceId> {
    let mut set = AccessSet::default();
    set.canvas(graphics);
    set.output(world, graphics);
    set.ids().collect()
}

/// Closes the recorded commands of every other graphics that draw `graphics` as an image.
pub fn close_graphics_users(app: &mut App, graphics: Entity) -> Result<()> {
    let targets = graphics_ids(app.world(), graphics).into_iter().collect();
    let users = users(app.world_mut(), &targets, Some(graphics), false);
    close_all(app, users)
}

/// Closes recorded draws of other graphics that sample `graphics` or its output.
pub(crate) fn close_readers(app: &mut App, graphics: Entity) -> Result<()> {
    let closed = &app.world().resource::<ClosedUsers>().0;
    let pending: HashSet<ResourceId> = graphics_ids(app.world(), graphics)
        .into_iter()
        .filter(|id| !closed.contains(id))
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    let users = users(app.world_mut(), &pending, Some(graphics), false);
    close_all(app, users)?;
    app.world_mut()
        .resource_mut::<ClosedUsers>()
        .0
        .extend(pending);
    Ok(())
}
