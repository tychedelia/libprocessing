use bevy::prelude::*;
use processing_core::error::{ProcessingError, Result};

use super::{
    Dependency, QueuedAccess, ResourceId, close_dependencies, close_writers,
    identity::{identity, members, uses},
    recorded::{dependencies_changed, recorded},
};
use crate::geometry::Geometry;

/// What a piece of work reads and writes, resolved to physical resources.
#[derive(Default, Debug, Clone)]
pub struct AccessSet(Vec<Dependency>);

impl AccessSet {
    pub fn reading(world: &World, entity: Entity) -> Self {
        let mut set = Self::default();
        set.read(world, entity);
        set
    }

    pub fn writing(world: &World, entity: Entity) -> Self {
        let mut set = Self::default();
        set.write(world, entity);
        set
    }

    pub fn using(world: &World, entity: Entity) -> Self {
        let mut set = Self::default();
        set.uses(world, entity);
        set
    }

    pub fn read(&mut self, world: &World, entity: Entity) {
        members(world, entity, false, &mut |dep| self.0.push(dep));
    }

    pub fn write(&mut self, world: &World, entity: Entity) {
        members(world, entity, true, &mut |dep| self.0.push(dep));
    }

    /// What a draw or pass that names `entity` reads and writes.
    pub fn uses(&mut self, world: &World, entity: Entity) {
        uses(world, entity, &mut |dep| self.0.push(dep));
    }

    /// The texture `graphics` draws into.
    pub fn canvas(&mut self, graphics: Entity) {
        self.0.push(Dependency {
            entity: Some(graphics),
            id: ResourceId::Entity(graphics),
            writes: true,
        });
    }

    /// The output of `graphics`, if it has one.
    pub fn output(&mut self, world: &World, graphics: Entity) {
        if let Some(surface) = world.get::<crate::graphics::GraphicsSurface>(graphics) {
            self.write(world, surface.0);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Dependency> {
        self.0.iter()
    }

    pub fn ids(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.0.iter().map(|dep| dep.id)
    }

    pub fn written(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.0.iter().filter(|dep| dep.writes).map(|dep| dep.id)
    }

    /// The entities in the set, once each.
    pub fn entities(&self) -> Vec<Entity> {
        let mut entities: Vec<Entity> = self.0.iter().filter_map(|dep| dep.entity).collect();
        entities.sort();
        entities.dedup();
        entities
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

/// How queued work overlaps `set`.
pub fn conflicts(world: &World, set: &AccessSet) -> Conflicts {
    let queued = world.resource::<QueuedAccess>();
    let mut conflicts = Conflicts::default();
    for dep in set.iter() {
        conflicts.readers |= dep.writes && queued.reads(&dep.id);
        conflicts.writers |= queued.writes(&dep.id);
    }
    conflicts
}

/// Whether queued work computes anything in `set` on the GPU.
pub fn computed(world: &World, set: &AccessSet) -> bool {
    let queued = world.resource::<QueuedAccess>();
    set.ids().any(|id| queued.computes(&id))
}

/// Closes recorded work touching `set`, then reports how queued work overlaps it.
pub fn check(app: &mut App, set: &AccessSet) -> Result<Conflicts> {
    close_dependencies(app, set)?;
    Ok(conflicts(app.world(), set))
}

/// When work on GPU data runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    /// Nothing queued touches it: run now.
    Now,
    /// Queued after the work touching it.
    Ordered,
    /// The work touching it renders first.
    Pump,
}

fn decide(conflicts: Conflicts, orderable: bool) -> Plan {
    if !conflicts.any() {
        Plan::Now
    } else if orderable {
        Plan::Ordered
    } else {
        Plan::Pump
    }
}

/// Plans work that reads and writes `set`.
pub fn plan(app: &mut App, set: &AccessSet, orderable: bool) -> Result<Plan> {
    Ok(decide(check(app, set)?, orderable))
}

/// Plans a GPU write to `entity`.
pub fn write(app: &mut App, entity: Entity, orderable: bool) -> Result<Plan> {
    let set = AccessSet::writing(app.world(), entity);
    plan(app, &set, orderable)
}

/// Snapshots material `entity` if queued work uses it.
pub fn edit_material(app: &mut App, entity: Entity) -> Result<()> {
    if write(app, entity, false)? != Plan::Now {
        crate::material::snapshot(app.world_mut(), entity)?;
        dependencies_changed(app.world_mut());
    }
    Ok(())
}

/// Snapshots the mesh of geometry `entity` if queued work uses it.
pub fn edit_mesh(app: &mut App, entity: Entity) -> Result<()> {
    if write(app, entity, false)? == Plan::Now {
        return Ok(());
    }
    let world = app.world_mut();
    let handle = world
        .get::<Geometry>(entity)
        .ok_or(ProcessingError::GeometryNotFound)?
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
    dependencies_changed(world);
    Ok(())
}

/// Whether queued work must render before `entity` is read back.
pub fn read(app: &mut App, entity: Entity, current: impl FnOnce(&World) -> bool) -> Result<bool> {
    let set = AccessSet::reading(app.world(), entity);
    if !check(app, &set)?.writers {
        return Ok(false);
    }
    let world = app.world();
    Ok(computed(world, &set) || !current(world))
}

/// Renders queued writers of `particles` before an instanced draw, since packing precedes cameras.
pub fn prepared_read(app: &mut App, particles: Entity) -> Result<()> {
    let set = AccessSet::reading(app.world(), particles);
    close_writers(app, &set)?;
    if conflicts(app.world(), &set).writers {
        crate::graphics::pump(app);
    }
    Ok(())
}

/// Plans a dispatch of the kernel `shader`, returning what it reads and writes.
pub fn dispatch(app: &mut App, shader: Entity) -> Result<(Plan, AccessSet)> {
    let set = AccessSet::using(app.world(), shader);
    close_dependencies(app, &set)?;
    crate::graphics::publish_read(app, None, &set)?;
    let world = app.world();
    // a kernel binding a canvas still drawing waits for it to render
    let drawing = set.entities().into_iter().any(|entity| {
        world
            .get::<crate::graphics::SurfaceOwner>(entity)
            .is_some_and(|owner| {
                world
                    .get::<crate::graphics::PassCounts>(owner.graphics())
                    .is_some()
            })
    });
    if drawing {
        return Ok((Plan::Pump, set));
    }
    Ok((decide(conflicts(world, &set), true), set))
}

/// Renders queued work using `entity` before its size, sampler or buffers change.
pub fn structural(app: &mut App, entity: Entity) -> Result<()> {
    if write(app, entity, false)? != Plan::Now {
        crate::graphics::pump(app);
    }
    // the change that follows can alter what `entity` stands for
    dependencies_changed(app.world_mut());
    Ok(())
}

/// Closes recorded draws that read the transform of `entity`.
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

/// Closes recorded draws of `entity`.
pub fn close_users(app: &mut App, entity: Entity) -> Result<()> {
    let set = AccessSet::reading(app.world(), entity);
    close_dependencies(app, &set)
}

/// Whether recorded or queued work still uses `entity` or what it owns, so destroying it waits.
pub fn in_use(world: &mut World, entity: Entity) -> bool {
    let mut owned = vec![entity];
    identity(world, entity, &mut |member, _| owned.push(member));
    if let Some(surface) = world.get::<crate::graphics::GraphicsSurface>(entity) {
        owned.push(surface.0);
    }
    if let Some(owner) = world.get::<crate::graphics::SurfaceOwner>(entity) {
        owned.push(owner.graphics());
    }
    owned.sort();
    owned.dedup();
    if owned
        .iter()
        .any(|&entity| crate::graphics::is_closing(world, entity))
    {
        return true;
    }
    // a graphics still drawing renders into what it owns
    let drawing = owned.iter().any(|&entity| {
        world.get::<crate::graphics::PassCounts>(entity).is_some()
            || world
                .get::<crate::render::command::CommandBuffer>(entity)
                .is_some_and(|buffer| !buffer.commands.is_empty())
    });
    if drawing {
        return true;
    }
    let mut set = AccessSet::default();
    for &entity in &owned {
        set.read(world, entity);
    }
    let queued = world.resource::<QueuedAccess>();
    set.ids().any(|id| queued.reads(&id) || queued.writes(&id)) || recorded(world, &set)
}
