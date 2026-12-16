use std::collections::{HashMap, HashSet};

use bevy::prelude::*;
use bevy::reflect::PartialReflect;
use bevy::render::storage::ShaderBuffer;
use bevy_naga_reflect::dynamic_shader::DynamicShader;
use bevy_naga_reflect::reflect::ParameterCategory;

use crate::compute::{Buffer, Compute, MeshBindingRef};
use crate::image::Image as PImage;
use crate::material::custom::{
    FieldPath, checked_value, field_at, field_path, shader_value_to_reflect,
};
use crate::particles::grid::Grid;
use crate::render::filter::Filter;
use crate::shader_value::ShaderValue;
use processing_core::error::{ProcessingError, Result};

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

/// A checked change to what a shader binds, applied whole or not at all.
pub(crate) struct Assignment {
    resources: Vec<(String, Resource)>,
    fields: Vec<(FieldPath, Box<dyn PartialReflect>)>,
}

impl Assignment {
    pub(crate) fn resolve(
        shader: &mut DynamicShader,
        target: Target,
        name: &str,
        value: &ShaderValue,
        buffers: &Query<&Buffer>,
        images: &Query<&PImage>,
        grids: &Query<&Grid>,
    ) -> Result<Self> {
        let mut assignment = Self {
            resources: Vec::new(),
            fields: Vec::new(),
        };
        match value {
            ShaderValue::Buffer(entity) => {
                assignment.buffer(shader, name, *entity, buffers)?;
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
                let image = images
                    .get(*entity)
                    .map_err(|_| ProcessingError::ImageNotFound)?;
                assignment
                    .resources
                    .push((name.to_string(), Resource::Image(image.handle.clone())));
            }
            ShaderValue::MeshAttribute(geom, attribute) => {
                if target != Target::Compute {
                    return Err(unsupported(name, "a mesh attribute"));
                }
                require_read_only_storage(shader, name, "mesh attribute")?;
                assignment.resources.push((
                    name.to_string(),
                    Resource::Mesh(MeshBindingRef::Attribute {
                        geom: *geom,
                        attribute: *attribute,
                    }),
                ));
            }
            ShaderValue::MeshIndex(geom) => {
                if target != Target::Compute {
                    return Err(unsupported(name, "a mesh index"));
                }
                require_read_only_storage(shader, name, "mesh index")?;
                assignment.resources.push((
                    name.to_string(),
                    Resource::Mesh(MeshBindingRef::Index { geom: *geom }),
                ));
            }
            ShaderValue::Grid(entity) => {
                if target == Target::Material {
                    return Err(unsupported(name, "a grid"));
                }
                let grid = grids
                    .get(*entity)
                    .map_err(|_| ProcessingError::GridNotFound)?;
                assignment.buffer(shader, &format!("{name}_offsets"), grid.offsets, buffers)?;
                assignment.buffer(shader, &format!("{name}_sorted"), grid.sorted, buffers)?;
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
                    let value = checked_value(shader, &path, &*shader_value_to_reflect(&value)?)?;
                    assignment.fields.push((path, value));
                }
            }
            value => {
                let path = field_path(shader, name)?;
                let value = checked_value(shader, &path, &*shader_value_to_reflect(value)?)?;
                assignment.fields.push((path, value));
            }
        }
        Ok(assignment)
    }

    fn buffer(
        &mut self,
        shader: &DynamicShader,
        name: &str,
        entity: Entity,
        buffers: &Query<&Buffer>,
    ) -> Result<()> {
        let category = category(shader, name)?;
        if !matches!(category, ParameterCategory::Storage { .. }) {
            return Err(ProcessingError::InvalidArgument(format!(
                "property `{name}` expects {category:?}, got Buffer",
            )));
        }
        let buffer = buffers
            .get(entity)
            .map_err(|_| ProcessingError::BufferNotFound)?;
        self.resources
            .push((name.to_string(), Resource::Buffer(buffer.handle.clone())));
        Ok(())
    }

    /// Each name ends up bound to exactly what this assignment gives it.
    fn commit(
        self,
        shader: &mut DynamicShader,
        mut meshes: Option<&mut HashMap<String, MeshBindingRef>>,
        mut columns: Option<&mut HashSet<String>>,
    ) {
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
    }

    pub(crate) fn commit_to_compute(self, compute: &mut Compute) {
        let Compute {
            shader,
            mesh_bindings,
            column_bindings,
            ..
        } = compute;
        self.commit(shader, Some(mesh_bindings), Some(column_bindings));
    }

    pub(crate) fn commit_to_shader(self, shader: &mut DynamicShader) {
        self.commit(shader, None, None);
    }
}

fn category(shader: &DynamicShader, name: &str) -> Result<ParameterCategory> {
    shader
        .reflection()
        .parameter(name)
        .map(|p| p.category())
        .ok_or_else(|| ProcessingError::UnknownShaderProperty(name.to_string()))
}

fn unsupported(name: &str, kind: &str) -> ProcessingError {
    ProcessingError::InvalidArgument(format!("property `{name}` can't be bound to {kind} here"))
}

fn require_read_only_storage(shader: &DynamicShader, name: &str, kind: &str) -> Result<()> {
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
    buffers: Query<&Buffer>,
    images: Query<&PImage>,
    grids: Query<&Grid>,
) -> Result<bool> {
    if let Ok(mut compute) = computes.get_mut(entity) {
        let assignment = Assignment::resolve(
            &mut compute.bypass_change_detection().shader,
            Target::Compute,
            &name,
            &value,
            &buffers,
            &images,
            &grids,
        )?;
        assignment.commit_to_compute(&mut compute);
        return Ok(true);
    }
    if let Ok(mut filter) = filters.get_mut(entity) {
        let assignment = Assignment::resolve(
            &mut filter.bypass_change_detection().shader,
            Target::Filter,
            &name,
            &value,
            &buffers,
            &images,
            &grids,
        )?;
        assignment.commit_to_shader(&mut filter.shader);
        return Ok(true);
    }
    Ok(false)
}
