use std::collections::VecDeque;
use std::path::PathBuf;

use bevy::input::keyboard::{KeyCode, NativeKeyCode};
use bevy::input::mouse::MouseButton;
use bevy::prelude::*;
use serde::Deserialize;

use processing_core::app_mut;
use processing_core::error::{ProcessingError, Result};

use crate::keys;

const SCRIPT_ENV: &str = "PROCESSING_CI_INPUT";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Event {
    Enter,
    Leave,
    Focus(bool),
    Move(Vec2),
    Press(MouseButton),
    Release(MouseButton),
    Scroll(Vec2),
    KeyDown(KeyCode),
    KeyUp(KeyCode),
    Char(char),
}

type Timeline = Vec<(u32, Event)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptFile {
    input: Vec<Step>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Points {
    One([f32; 2]),
    Many(Vec<[f32; 2]>),
}

impl Points {
    fn to_vec(&self) -> Vec<Vec2> {
        match self {
            Points::One(p) => vec![Vec2::from(*p)],
            Points::Many(ps) => ps.iter().map(|p| Vec2::from(*p)).collect(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    frame: u32,
    #[serde(rename = "move")]
    move_along: Option<Points>,
    drag: Option<Points>,
    over: Option<u32>,
    button: Option<String>,
    click: Option<[f32; 2]>,
    press: Option<String>,
    release: Option<String>,
    scroll: Option<[f32; 2]>,
    key: Option<String>,
    key_down: Option<String>,
    key_up: Option<String>,
    #[serde(rename = "char")]
    character: Option<char>,
    #[serde(rename = "type")]
    text: Option<String>,
    cursor: Option<String>,
    focus: Option<bool>,
}

fn invalid(frame: u32, msg: impl std::fmt::Display) -> ProcessingError {
    ProcessingError::InvalidArgument(format!("input at frame {frame}: {msg}"))
}

fn button_from_name(name: &str) -> Option<MouseButton> {
    match name {
        "left" => Some(MouseButton::Left),
        "right" => Some(MouseButton::Right),
        "middle" => Some(MouseButton::Middle),
        _ => None,
    }
}

const CHARACTER_KEYS: &[(KeyCode, char)] = &[
    (KeyCode::Space, ' '),
    (KeyCode::Quote, '\''),
    (KeyCode::Comma, ','),
    (KeyCode::Minus, '-'),
    (KeyCode::Period, '.'),
    (KeyCode::Slash, '/'),
    (KeyCode::Semicolon, ';'),
    (KeyCode::Equal, '='),
    (KeyCode::BracketLeft, '['),
    (KeyCode::Backslash, '\\'),
    (KeyCode::BracketRight, ']'),
    (KeyCode::Backquote, '`'),
];

/// The character a key types without modifiers, as GLFW reports it.
fn key_char(key: KeyCode) -> Option<char> {
    let name = keys::key_code_name(key)?;
    let mut chars = name.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) if c.is_ascii_alphanumeric() => Some(c),
        _ => CHARACTER_KEYS
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, c)| *c),
    }
}

/// The key that types a character, if one does without modifiers.
fn char_key(c: char) -> Option<KeyCode> {
    if c.is_ascii_alphanumeric() {
        return keys::key_code_from_name(&c.to_ascii_lowercase().to_string());
    }
    CHARACTER_KEYS
        .iter()
        .find(|(_, ch)| *ch == c)
        .map(|(k, _)| *k)
}

/// Points along a polyline: one per frame, or `over` frames of travel at constant speed.
fn sample(points: &[Vec2], over: Option<u32>) -> Vec<Vec2> {
    let Some(frames) = over else {
        return points.to_vec();
    };
    let lengths: Vec<f32> = points.windows(2).map(|w| w[0].distance(w[1])).collect();
    let total: f32 = lengths.iter().sum();
    (0..=frames)
        .map(|i| {
            let mut distance = total * i as f32 / frames as f32;
            for (segment, length) in points.windows(2).zip(&lengths) {
                if distance <= *length && *length > 0.0 {
                    return segment[0].lerp(segment[1], distance / length);
                }
                distance -= length;
            }
            *points.last().expect("checked non-empty")
        })
        .collect()
}

impl Step {
    fn verbs(&self) -> usize {
        [
            self.move_along.is_some(),
            self.drag.is_some(),
            self.click.is_some(),
            self.press.is_some(),
            self.release.is_some(),
            self.scroll.is_some(),
            self.key.is_some(),
            self.key_down.is_some(),
            self.key_up.is_some(),
            self.character.is_some(),
            self.text.is_some(),
            self.cursor.is_some(),
            self.focus.is_some(),
        ]
        .into_iter()
        .filter(|v| *v)
        .count()
    }

    fn expand(&self, out: &mut Timeline) -> Result<()> {
        let frame = self.frame;
        if frame == 0 {
            return Err(invalid(frame, "frames start at 1"));
        }
        if self.verbs() != 1 {
            return Err(invalid(frame, "each entry needs exactly one action"));
        }
        if self.over.is_some() && self.move_along.is_none() && self.drag.is_none() {
            return Err(invalid(frame, "`over` only applies to `move` and `drag`"));
        }
        if self.over == Some(0) {
            return Err(invalid(frame, "`over` must be at least 1"));
        }
        if self.button.is_some() && self.drag.is_none() && self.click.is_none() {
            return Err(invalid(
                frame,
                "`button` only applies to `drag` and `click`",
            ));
        }
        let button = |name: Option<&String>| -> Result<MouseButton> {
            let name = name.map(String::as_str).unwrap_or("left");
            button_from_name(name).ok_or_else(|| invalid(frame, format!("unknown button {name:?}")))
        };
        let key = |name: &str| -> Result<KeyCode> {
            keys::key_code_from_name(name)
                .ok_or_else(|| invalid(frame, format!("unknown key {name:?}")))
        };

        if let Some(points) = self.move_along.as_ref().or(self.drag.as_ref()) {
            let points = points.to_vec();
            if points.is_empty() {
                return Err(invalid(frame, "a path needs at least one point"));
            }
            let samples = sample(&points, self.over);
            for (i, p) in samples.iter().enumerate() {
                out.push((frame + i as u32, Event::Move(*p)));
            }
            if self.drag.is_some() {
                let b = button(self.button.as_ref())?;
                out.push((frame, Event::Press(b)));
                out.push((frame + samples.len() as u32, Event::Release(b)));
            }
        } else if let Some(p) = self.click {
            let b = button(self.button.as_ref())?;
            out.push((frame, Event::Move(Vec2::from(p))));
            out.push((frame, Event::Press(b)));
            out.push((frame + 1, Event::Release(b)));
        } else if let Some(name) = &self.press {
            out.push((frame, Event::Press(button(Some(name))?)));
        } else if let Some(name) = &self.release {
            out.push((frame, Event::Release(button(Some(name))?)));
        } else if let Some(s) = self.scroll {
            out.push((frame, Event::Scroll(Vec2::from(s))));
        } else if let Some(name) = &self.key {
            let k = key(name)?;
            out.push((frame, Event::KeyDown(k)));
            if let Some(c) = key_char(k) {
                out.push((frame, Event::Char(c)));
            }
            out.push((frame + 1, Event::KeyUp(k)));
        } else if let Some(name) = &self.key_down {
            out.push((frame, Event::KeyDown(key(name)?)));
        } else if let Some(name) = &self.key_up {
            out.push((frame, Event::KeyUp(key(name)?)));
        } else if let Some(c) = self.character {
            out.push((frame, Event::Char(c)));
        } else if let Some(text) = &self.text {
            for (i, c) in text.chars().enumerate() {
                let f = frame + 2 * i as u32;
                let k = char_key(c);
                if let Some(k) = k {
                    out.push((f, Event::KeyDown(k)));
                }
                out.push((f, Event::Char(c)));
                if let Some(k) = k {
                    out.push((f + 1, Event::KeyUp(k)));
                }
            }
        } else if let Some(cursor) = &self.cursor {
            out.push((
                frame,
                match cursor.as_str() {
                    "enter" => Event::Enter,
                    "leave" => Event::Leave,
                    _ => return Err(invalid(frame, "`cursor` is \"enter\" or \"leave\"")),
                },
            ));
        } else if let Some(focused) = self.focus {
            out.push((frame, Event::Focus(focused)));
        }
        Ok(())
    }
}

/// The events a script sends, in frame order; a frame's events keep the order they were written in.
fn parse(source: &str) -> Result<Timeline> {
    let file: ScriptFile = toml::from_str(source)
        .map_err(|e| ProcessingError::InvalidArgument(format!("input script: {e}")))?;
    let mut events = Vec::new();
    for step in &file.input {
        step.expand(&mut events)?;
    }
    events.sort_by_key(|(frame, _)| *frame);
    Ok(events)
}

#[derive(Resource)]
pub(crate) struct Replay {
    pending: VecDeque<(u32, Event)>,
}

#[derive(Resource, Default)]
pub(crate) struct Tick(u32);

pub(crate) fn setup(app: &mut App) -> Result<()> {
    app.init_resource::<Tick>();
    if let Some(path) = std::env::var_os(SCRIPT_ENV).filter(|p| !p.is_empty()) {
        let path = PathBuf::from(path);
        let source = std::fs::read_to_string(&path).map_err(|e| {
            ProcessingError::InvalidArgument(format!("read {}: {e}", path.display()))
        })?;
        app.insert_resource(Replay {
            pending: parse(&source)?.into(),
        });
    }
    Ok(())
}

/// Starts the next frame of input on `surface`: sends the scripted events due in it.
pub fn input_tick(surface: Entity) -> Result<()> {
    let due = app_mut(|app| {
        let world = app.world_mut();
        world.resource_mut::<Tick>().0 += 1;
        let tick = world.resource::<Tick>().0;
        let Some(mut replay) = world.get_resource_mut::<Replay>() else {
            return Ok(Vec::new());
        };
        let mut due = Vec::new();
        while replay.pending.front().is_some_and(|(f, _)| *f <= tick) {
            due.extend(replay.pending.pop_front().map(|(_, e)| e));
        }
        Ok(due)
    })?;
    for event in due {
        send(surface, event)?;
    }
    Ok(())
}

fn send(surface: Entity, event: Event) -> Result<()> {
    match event {
        Event::Enter => crate::input_set_cursor_enter(surface),
        Event::Leave => crate::input_set_cursor_leave(surface),
        Event::Focus(focused) => crate::input_set_focus(surface, focused),
        Event::Move(p) => crate::input_set_mouse_move(surface, p.x, p.y),
        Event::Press(b) => crate::input_set_mouse_button(surface, b, true),
        Event::Release(b) => crate::input_set_mouse_button(surface, b, false),
        Event::Scroll(s) => crate::input_set_scroll(surface, s.x, s.y),
        Event::KeyDown(k) => crate::input_set_key(surface, k, true),
        Event::KeyUp(k) => crate::input_set_key(surface, k, false),
        Event::Char(c) => crate::input_set_char(
            surface,
            KeyCode::Unidentified(NativeKeyCode::Unidentified),
            c,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(source: &str) -> Timeline {
        parse(&format!("input = [{source}]")).unwrap()
    }

    fn mv(x: f32, y: f32) -> Event {
        Event::Move(Vec2::new(x, y))
    }

    #[test]
    fn drag_over_frames_moves_once_per_frame_with_the_button_held() {
        assert_eq!(
            events("{ frame = 5, drag = [[0, 0], [30, 0]], over = 3 }"),
            vec![
                (5, mv(0.0, 0.0)),
                (5, Event::Press(MouseButton::Left)),
                (6, mv(10.0, 0.0)),
                (7, mv(20.0, 0.0)),
                (8, mv(30.0, 0.0)),
                (9, Event::Release(MouseButton::Left)),
            ]
        );
    }

    #[test]
    fn paths_keep_constant_speed_across_segments() {
        assert_eq!(
            events("{ frame = 1, move = [[0, 0], [10, 0], [10, 10]], over = 4 }"),
            vec![
                (1, mv(0.0, 0.0)),
                (2, mv(5.0, 0.0)),
                (3, mv(10.0, 0.0)),
                (4, mv(10.0, 5.0)),
                (5, mv(10.0, 10.0)),
            ]
        );
    }

    #[test]
    fn key_taps_type_their_character() {
        assert_eq!(
            events("{ frame = 2, key = \"a\" }, { frame = 4, key = \"enter\" }"),
            vec![
                (2, Event::KeyDown(KeyCode::KeyA)),
                (2, Event::Char('a')),
                (3, Event::KeyUp(KeyCode::KeyA)),
                (4, Event::KeyDown(KeyCode::Enter)),
                (5, Event::KeyUp(KeyCode::Enter)),
            ]
        );
    }

    #[test]
    fn typing_takes_two_frames_a_character() {
        assert_eq!(
            events("{ frame = 1, type = \"hi\" }"),
            vec![
                (1, Event::KeyDown(KeyCode::KeyH)),
                (1, Event::Char('h')),
                (2, Event::KeyUp(KeyCode::KeyH)),
                (3, Event::KeyDown(KeyCode::KeyI)),
                (3, Event::Char('i')),
                (4, Event::KeyUp(KeyCode::KeyI)),
            ]
        );
    }

    #[test]
    fn entries_need_exactly_one_action_and_known_names() {
        assert!(parse("input = [{ frame = 1, move = [1, 1], key = \"a\" }]").is_err());
        assert!(parse("input = [{ frame = 1 }]").is_err());
        assert!(parse("input = [{ frame = 0, key = \"a\" }]").is_err());
        assert!(parse("input = [{ frame = 1, key = \"hyper\" }]").is_err());
        assert!(parse("input = [{ frame = 1, press = \"thumb\" }]").is_err());
        assert!(parse("input = [{ frame = 1, key = \"a\", over = 3 }]").is_err());
        assert!(parse("input = [{ frame = 1, mvoe = [1, 1] }]").is_err());
    }

    #[test]
    fn a_frame_sends_its_events_in_the_order_they_were_written() {
        assert_eq!(
            events(
                "{ frame = 3, key_down = \"shift\" }, { frame = 1, click = [5, 5] }, { frame = 3, move = [9, 9] }"
            ),
            vec![
                (1, mv(5.0, 5.0)),
                (1, Event::Press(MouseButton::Left)),
                (2, Event::Release(MouseButton::Left)),
                (3, Event::KeyDown(KeyCode::ShiftLeft)),
                (3, mv(9.0, 9.0)),
            ]
        );
    }
}
