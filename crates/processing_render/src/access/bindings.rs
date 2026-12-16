use bevy::{platform::collections::HashMap, prelude::*};

/// Entities bound to a shader by binding name, and whether it writes them.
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

    pub(crate) fn track(&mut self, tracking: crate::shader_property::Tracking) {
        for (name, entities, writes) in tracking {
            if entities.is_empty() {
                self.0.remove(&name);
            } else {
                self.0.insert(name, (entities, writes));
            }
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
}
