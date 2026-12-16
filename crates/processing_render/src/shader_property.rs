use std::collections::{HashMap, HashSet};

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::reflect::PartialReflect;
use bevy::render::storage::ShaderBuffer;
use bevy_naga_reflect::dynamic_shader::DynamicShader;
use bevy_naga_reflect::reflect::ParameterCategory;

use crate::compute::{Buffer, Compute, MeshBindingRef};
use crate::geometry::{Attribute, Geometry};
use crate::image::Image as PImage;
use crate::material::custom::{
    FieldPath, checked_value, field_at, field_path, shader_value_to_reflect,
};
use crate::particles::grid::Grid;
use crate::render::filter::Filter;
use crate::shader_value::ShaderValue;
use processing_core::error::{ProcessingError, Result as ProcessingResult};

/// What owns the shader being set, which decides what it can bind.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Target {
    Compute,
    Filter,
    Material,
}

enum Resource {
    Buffer(Handle<ShaderBuffer>),
    Image(Handle<bevy::image::Image>),
    Mesh(MeshBindingRef),
}

/// What an assignment looks values up in.
#[derive(SystemParam)]
pub struct Bindable<'w, 's> {
    buffers: Query<'w, 's, &'static Buffer>,
    images: Query<'w, 's, &'static PImage>,
    grids: Query<'w, 's, &'static Grid>,
    geometries: Query<'w, 's, &'static Geometry>,
    attributes: Query<'w, 's, &'static Attribute>,
    meshes: Res<'w, Assets<Mesh>>,
}

impl Bindable<'_, '_> {
    fn mesh(&self, geometry: Entity) -> ProcessingResult<&Mesh> {
        let geometry = self
            .geometries
            .get(geometry)
            .map_err(|_| ProcessingError::GeometryNotFound)?;
        self.meshes
            .get(&geometry.handle)
            .ok_or(ProcessingError::GeometryNotFound)
    }
}

/// What each binding name tracks afterwards: its entities, and whether the shader writes them.
pub type Tracking = Vec<(String, Vec<Entity>, bool)>;

/// A checked change to what a shader binds, applied whole or not at all.
pub(crate) struct Assignment {
    resources: Vec<(String, Resource)>,
    fields: Vec<(FieldPath, Box<dyn PartialReflect>)>,
    tracking: Tracking,
}

impl Assignment {
    pub(crate) fn resolve(
        shader: &mut DynamicShader,
        target: Target,
        name: &str,
        value: &ShaderValue,
        bindable: &Bindable,
    ) -> ProcessingResult<Self> {
        let mut assignment = Self {
            resources: Vec::new(),
            fields: Vec::new(),
            tracking: Vec::new(),
        };
        match value {
            ShaderValue::Buffer(entity) => {
                assignment.buffer(shader, name, *entity, bindable)?;
            }
            ShaderValue::Texture(entity) => {
                if target == Target::Material {
                    return Err(unsupported(name, "a texture"));
                }
                let category = category(shader, name)?;
                if !matches!(
                    category,
                    ParameterCategory::Texture
                        | ParameterCategory::StorageTexture { .. }
                        | ParameterCategory::Sampler
                ) {
                    return Err(ProcessingError::InvalidArgument(format!(
                        "property `{name}` expects {category:?}, got Texture",
                    )));
                }
                let image = bindable
                    .images
                    .get(*entity)
                    .map_err(|_| ProcessingError::ImageNotFound)?;
                assignment
                    .resources
                    .push((name.to_string(), Resource::Image(image.handle.clone())));
                let writes = matches!(
                    category,
                    ParameterCategory::StorageTexture { read_only: false }
                );
                assignment
                    .tracking
                    .push((name.to_string(), vec![*entity], writes));
            }
            ShaderValue::MeshAttribute(geom, attribute) => {
                if target != Target::Compute {
                    return Err(unsupported(name, "a mesh attribute"));
                }
                require_read_only_storage(shader, name, "mesh attribute")?;
                let attribute_data = bindable
                    .attributes
                    .get(*attribute)
                    .map_err(|_| ProcessingError::InvalidEntity)?;
                if !bindable
                    .mesh(*geom)?
                    .contains_attribute(attribute_data.inner.id)
                {
                    return Err(ProcessingError::InvalidArgument(format!(
                        "the geometry bound to `{name}` has no `{}` attribute",
                        attribute_data.name
                    )));
                }
                assignment.mesh(
                    name,
                    MeshBindingRef::Attribute {
                        geom: *geom,
                        attribute: *attribute,
                    },
                    *geom,
                );
            }
            ShaderValue::MeshIndex(geom) => {
                if target != Target::Compute {
                    return Err(unsupported(name, "a mesh index"));
                }
                require_read_only_storage(shader, name, "mesh index")?;
                if bindable.mesh(*geom)?.indices().is_none() {
                    return Err(ProcessingError::InvalidArgument(format!(
                        "the geometry bound to `{name}` has no indices"
                    )));
                }
                assignment.mesh(name, MeshBindingRef::Index { geom: *geom }, *geom);
            }
            ShaderValue::Grid(entity) => {
                if target == Target::Material {
                    return Err(unsupported(name, "a grid"));
                }
                let grid = bindable
                    .grids
                    .get(*entity)
                    .map_err(|_| ProcessingError::GridNotFound)?;
                assignment.buffer(shader, &format!("{name}_offsets"), grid.offsets, bindable)?;
                assignment.buffer(shader, &format!("{name}_sorted"), grid.sorted, bindable)?;
                for (field, value) in [
                    ("origin", ShaderValue::Float3(grid.params.min)),
                    ("cell_size", ShaderValue::Float(grid.params.cell_size)),
                    ("dims", ShaderValue::UInt3(grid.params.dims)),
                ] {
                    let path = field_path(shader, &format!("{name}.{field}")).map_err(|_| {
                        ProcessingError::InvalidArgument(format!(
                            "`{name}` must be a `particles::Grid` uniform"
                        ))
                    })?;
                    assignment.field(shader, path, &value)?;
                }
            }
            value => {
                let path = field_path(shader, name)?;
                assignment.field(shader, path, value)?;
            }
        }
        Ok(assignment)
    }

    fn field(
        &mut self,
        shader: &mut DynamicShader,
        path: FieldPath,
        value: &ShaderValue,
    ) -> ProcessingResult<()> {
        let category = category(shader, path.param())?;
        if category != ParameterCategory::Uniform {
            return Err(ProcessingError::InvalidArgument(format!(
                "property `{}` expects {category:?}, got a value",
                path.param()
            )));
        }
        let value = checked_value(shader, &path, &*shader_value_to_reflect(value)?)?;
        self.fields.push((path, value));
        Ok(())
    }

    fn mesh(&mut self, name: &str, mesh: MeshBindingRef, geometry: Entity) {
        self.resources
            .push((name.to_string(), Resource::Mesh(mesh)));
        self.tracking
            .push((name.to_string(), vec![geometry], false));
    }

    fn buffer(
        &mut self,
        shader: &DynamicShader,
        name: &str,
        entity: Entity,
        bindable: &Bindable,
    ) -> ProcessingResult<()> {
        let category = category(shader, name)?;
        if !matches!(category, ParameterCategory::Storage { .. }) {
            return Err(ProcessingError::InvalidArgument(format!(
                "property `{name}` expects {category:?}, got Buffer",
            )));
        }
        let buffer = bindable
            .buffers
            .get(entity)
            .map_err(|_| ProcessingError::BufferNotFound)?;
        self.resources
            .push((name.to_string(), Resource::Buffer(buffer.handle.clone())));
        let writes = matches!(category, ParameterCategory::Storage { read_only: false });
        self.tracking.push((name.to_string(), vec![entity], writes));
        Ok(())
    }

    /// Each name ends up bound to exactly what this assignment gives it.
    fn commit(
        self,
        shader: &mut DynamicShader,
        mut meshes: Option<&mut HashMap<String, MeshBindingRef>>,
        mut columns: Option<&mut HashSet<String>>,
    ) -> Tracking {
        for (name, resource) in self.resources {
            if let Some(meshes) = meshes.as_deref_mut() {
                meshes.remove(&name);
            }
            if let Some(columns) = columns.as_deref_mut() {
                columns.remove(&name);
            }
            shader.unbind(&name);
            match resource {
                Resource::Buffer(handle) => shader.insert(&name, handle),
                Resource::Image(handle) => shader.insert(&name, handle),
                Resource::Mesh(mesh) => {
                    if let Some(meshes) = meshes.as_deref_mut() {
                        meshes.insert(name, mesh);
                    }
                }
            }
        }
        for (path, value) in self.fields {
            if let Some(field) = field_at(shader, &path) {
                field.apply(&*value);
            }
        }
        self.tracking
    }

    pub(crate) fn commit_to_compute(self, compute: &mut Compute) -> Tracking {
        let Compute {
            shader,
            mesh_bindings,
            column_bindings,
            ..
        } = compute;
        self.commit(shader, Some(mesh_bindings), Some(column_bindings))
    }

    pub(crate) fn commit_to_shader(self, shader: &mut DynamicShader) -> Tracking {
        self.commit(shader, None, None)
    }
}

fn category(shader: &DynamicShader, name: &str) -> ProcessingResult<ParameterCategory> {
    shader
        .reflection()
        .parameter(name)
        .map(|p| p.category())
        .ok_or_else(|| ProcessingError::UnknownShaderProperty(name.to_string()))
}

fn unsupported(name: &str, kind: &str) -> ProcessingError {
    ProcessingError::InvalidArgument(format!("property `{name}` can't be bound to {kind} here"))
}

fn require_read_only_storage(
    shader: &DynamicShader,
    name: &str,
    kind: &str,
) -> ProcessingResult<()> {
    let category = category(shader, name)?;
    let ParameterCategory::Storage { read_only } = category else {
        return Err(ProcessingError::InvalidArgument(format!(
            "property `{name}` expects {category:?}, got {kind}",
        )));
    };
    if !read_only {
        return Err(ProcessingError::InvalidArgument(format!(
            "property `{name}` is read-write; {kind} buffers can only bind as read-only",
        )));
    }
    Ok(())
}

pub fn set_property(
    In((entity, name, value)): In<(Entity, String, ShaderValue)>,
    mut computes: Query<&mut Compute>,
    mut filters: Query<&mut Filter>,
    bindable: Bindable,
) -> ProcessingResult<Option<Tracking>> {
    if let Ok(mut compute) = computes.get_mut(entity) {
        let assignment = Assignment::resolve(
            &mut compute.bypass_change_detection().shader,
            Target::Compute,
            &name,
            &value,
            &bindable,
        )?;
        return Ok(Some(assignment.commit_to_compute(&mut compute)));
    }
    if let Ok(mut filter) = filters.get_mut(entity) {
        let assignment = Assignment::resolve(
            &mut filter.bypass_change_detection().shader,
            Target::Filter,
            &name,
            &value,
            &bindable,
        )?;
        return Ok(Some(assignment.commit_to_shader(&mut filter.shader)));
    }
    Ok(None)
}
