use bevy::{
    asset::UntypedAssetId,
    ecs::{lifecycle::HookContext, world::DeferredWorld},
    platform::collections::HashMap,
    prelude::*,
    render::storage::ShaderBuffer,
};

use super::{MaterialBindings, MaterialShader};
use crate::{
    compute::{Buffer, Compute, MeshBindingRef},
    geometry::Geometry,
    image::Image,
    particles::{Particles, grid::Grid},
    render::material::UntypedMaterial,
};

/// What queued or recorded work tracks: a physical resource where there is one, else the entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ResourceId {
    Entity(Entity),
    Image(AssetId<bevy::image::Image>),
    Buffer(AssetId<ShaderBuffer>),
    Mesh(AssetId<Mesh>),
    Material(UntypedAssetId),
}

/// The image or buffer entity that owns each asset.
#[derive(Resource, Default)]
pub struct AssetOwners(HashMap<ResourceId, Entity>);

impl AssetOwners {
    pub fn get(&self, id: &ResourceId) -> Option<Entity> {
        self.0.get(id).copied()
    }
}

pub(crate) fn own_image(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Image>(context.entity).map(|i| i.handle.id()) else {
        return;
    };
    own(&mut world, ResourceId::Image(id), context.entity);
}

pub(crate) fn disown_image(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Image>(context.entity).map(|i| i.handle.id()) else {
        return;
    };
    disown(&mut world, ResourceId::Image(id), context.entity);
}

pub(crate) fn own_buffer(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Buffer>(context.entity).map(|b| b.handle.id()) else {
        return;
    };
    own(&mut world, ResourceId::Buffer(id), context.entity);
}

pub(crate) fn disown_buffer(mut world: DeferredWorld, context: HookContext) {
    let Some(id) = world.get::<Buffer>(context.entity).map(|b| b.handle.id()) else {
        return;
    };
    disown(&mut world, ResourceId::Buffer(id), context.entity);
}

fn own(world: &mut DeferredWorld, id: ResourceId, entity: Entity) {
    if let Some(mut owners) = world.get_resource_mut::<AssetOwners>() {
        owners.0.insert(id, entity);
    }
}

fn disown(world: &mut DeferredWorld, id: ResourceId, entity: Entity) {
    if let Some(mut owners) = world.get_resource_mut::<AssetOwners>()
        && owners.0.get(&id) == Some(&entity)
    {
        owners.0.remove(&id);
    }
}

/// `entity`, or the members it stands for, each with its identity.
pub(super) fn identity(world: &World, entity: Entity, f: &mut impl FnMut(Entity, ResourceId)) {
    if let Some(image) = world.get::<Image>(entity) {
        f(entity, ResourceId::Image(image.handle.id()));
    } else if let Some(buffer) = world.get::<Buffer>(entity) {
        f(entity, ResourceId::Buffer(buffer.handle.id()));
    } else if let Some(geometry) = world.get::<Geometry>(entity) {
        f(entity, ResourceId::Mesh(geometry.handle.id()));
    } else if let Some(material) = world.get::<UntypedMaterial>(entity) {
        f(entity, ResourceId::Material(material.0.id()));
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
        f(entity, ResourceId::Entity(entity));
    }
}

/// Something a use reads or writes; `entity` is `None` for a texture no image wraps.
#[derive(Clone, Copy, Debug)]
pub struct Dependency {
    pub entity: Option<Entity>,
    pub id: ResourceId,
    pub writes: bool,
}

/// `entity` itself, without what it binds.
pub(super) fn members(world: &World, entity: Entity, writes: bool, f: &mut impl FnMut(Dependency)) {
    identity(world, entity, &mut |entity, id| {
        f(Dependency {
            entity: Some(entity),
            id,
            writes,
        })
    });
}

/// Everything a use of `entity` reads and writes.
pub fn uses(world: &World, entity: Entity, f: &mut impl FnMut(Dependency)) {
    members(world, entity, false, f);
    if let Some(shader) = world.get::<MaterialShader>(entity) {
        members(world, shader.0, false, f);
    }
    if let Some(bindings) = world.get::<MaterialBindings>(entity) {
        for (bound, writes) in bindings.iter() {
            for &bound in bound {
                members(world, bound, writes, f);
            }
        }
    }
    if let Some(base) = standard_base(world, entity) {
        let owners = world.resource::<AssetOwners>();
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
            let id = ResourceId::Image(texture.id());
            f(Dependency {
                entity: owners.get(&id),
                id,
                writes: false,
            });
        }
    }
    if let Some(compute) = world.get::<Compute>(entity) {
        for binding in compute.mesh_bindings.values() {
            let (MeshBindingRef::Attribute { geom, .. } | MeshBindingRef::Index { geom }) =
                *binding;
            members(world, geom, false, f);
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

/// Resources held by the style stack of `graphics`.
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
