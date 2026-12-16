use bevy::{platform::collections::HashMap, prelude::*};

/// The shader a custom material draws with.
#[derive(Component)]
pub struct MaterialShader(pub Entity);

/// Entities bound to a shader's parameters by name, and whether it writes them.
#[derive(Component, Default)]
pub struct MaterialBindings {
    bound: HashMap<String, (Vec<Entity>, bool)>,
}

impl MaterialBindings {
    pub(crate) fn track(&mut self, tracking: crate::shader_property::Tracking) {
        for (name, entities, writes) in tracking {
            if entities.is_empty() {
                self.bound.remove(&name);
            } else {
                self.bound.insert(name, (entities, writes));
            }
        }
    }

    pub fn bind_entity(&mut self, name: &str, entity: Option<Entity>) {
        match entity {
            Some(entity) => {
                self.bound.insert(name.into(), (vec![entity], false));
            }
            None => {
                self.bound.remove(name);
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[Entity], bool)> + '_ {
        self.bound
            .values()
            .map(|(entities, writes)| (entities.as_slice(), *writes))
    }
}
