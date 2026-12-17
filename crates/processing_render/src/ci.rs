//! Deterministic screenshot capture for visual regression CI.
use std::path::PathBuf;
use std::time::Duration;

use bevy::{
    camera::RenderTarget, platform::time::Instant, prelude::*,
    render::render_resource::TextureFormat, time::TimeUpdateStrategy,
};
use processing_core::app_mut;
use processing_core::error::{ProcessingError, Result};

pub const SCREENSHOT_ENV: &str = "PROCESSING_CI_SCREENSHOT";
pub const FRAME_ENV: &str = "PROCESSING_CI_FRAME";
pub const FRAME_PLACEHOLDER: &str = "{frame}";
pub const DEFAULT_FRAME: u32 = 10;
pub const FIXED_TIMESTEP: Duration = Duration::from_micros(16_667);

/// Screenshots taken on the tick clock: a tick is one pass of the event loop,
/// whether or not the sketch draws in it.
#[derive(Resource, Debug)]
pub struct CiCapture {
    path: String,
    pending: Vec<u32>,
    epoch: Instant,
    target: Option<Entity>,
    ticks: u32,
}

pub fn enabled() -> bool {
    std::env::var_os(SCREENSHOT_ENV).is_some_and(|p| !p.is_empty())
}

fn parse_frames(s: &str) -> Result<Vec<u32>> {
    let mut frames = s
        .split(',')
        .map(|f| f.trim().parse::<u32>().ok().filter(|n| *n > 0))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            ProcessingError::InvalidArgument(format!(
                "{FRAME_ENV} must be a comma-separated list of positive integers, got {s:?}"
            ))
        })?;
    frames.sort_unstable();
    frames.dedup();
    Ok(frames)
}

impl CiCapture {
    fn from_env() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os(SCREENSHOT_ENV).filter(|p| !p.is_empty()) else {
            return Ok(None);
        };
        let path = path.into_string().map_err(|p| {
            ProcessingError::InvalidArgument(format!("{SCREENSHOT_ENV} is not unicode: {p:?}"))
        })?;
        let pending = match std::env::var(FRAME_ENV) {
            Ok(s) => parse_frames(&s)?,
            Err(_) => vec![DEFAULT_FRAME],
        };
        if pending.len() > 1 && !path.contains(FRAME_PLACEHOLDER) {
            return Err(ProcessingError::InvalidArgument(format!(
                "{SCREENSHOT_ENV} must contain {FRAME_PLACEHOLDER} to capture several frames"
            )));
        }
        Ok(Some(Self {
            path,
            pending,
            epoch: Instant::now(),
            target: None,
            ticks: 0,
        }))
    }

    fn path_for(&self, frame: u32) -> PathBuf {
        self.path
            .replace(FRAME_PLACEHOLDER, &frame.to_string())
            .into()
    }
}

pub struct CiPlugin;

impl Plugin for CiPlugin {
    fn build(&self, app: &mut App) {
        match CiCapture::from_env() {
            Ok(Some(capture)) => {
                info!(
                    "CI capture enabled: frames {:?} -> {}",
                    capture.pending, capture.path
                );
                let epoch = capture.epoch;
                app.insert_resource(capture)
                    .insert_resource(TimeUpdateStrategy::ManualInstant(epoch));
            }
            Ok(None) => {}
            Err(e) => panic!("{e}"),
        }
    }
}

/// The first window graphics to finish a draw is the one captured.
pub(crate) fn after_end_draw(app: &mut App, entity: Entity) -> Result<()> {
    let world = app.world_mut();
    let Some(capture) = world.get_resource::<CiCapture>() else {
        return Ok(());
    };
    if capture.target.is_some() {
        return Ok(());
    }
    if matches!(
        world.get::<RenderTarget>(entity),
        Some(RenderTarget::Window(_))
    ) {
        world.resource_mut::<CiCapture>().target = Some(entity);
    }
    Ok(())
}

/// Starts the next tick: writes the screenshots due after the tick that just ended,
/// then moves the clock forward.
pub fn tick() -> Result<()> {
    app_mut(|app| {
        let Some(capture) = app.world().get_resource::<CiCapture>() else {
            return Ok(());
        };
        let ticks = capture.ticks;
        let due = capture.pending.iter().take_while(|f| **f <= ticks).count();
        if due > 0
            && let Some(target) = capture.target
        {
            let (width, height, rgba) = readback_srgba8(app, target)?;
            let mut capture = app.world_mut().resource_mut::<CiCapture>();
            let frames: Vec<u32> = capture.pending.drain(..due).collect();
            for frame in frames {
                let path = capture.path_for(frame);
                write_png(&path, width, height, &rgba)?;
                info!("CI capture written to {}", path.display());
            }
        }

        let world = app.world_mut();
        let mut capture = world.resource_mut::<CiCapture>();
        let now = capture.epoch + FIXED_TIMESTEP * capture.ticks;
        capture.ticks += 1;
        world.insert_resource(TimeUpdateStrategy::ManualInstant(now));
        Ok(())
    })
}

pub fn done() -> bool {
    app_mut(|app| {
        Ok(app
            .world()
            .get_resource::<CiCapture>()
            .is_some_and(|c| c.pending.is_empty()))
    })
    .unwrap_or(false)
}

pub(crate) fn readback_srgba8(app: &mut App, entity: Entity) -> Result<(u32, u32, Vec<u8>)> {
    let raw = crate::graphics::read_pixels(app, entity)?;
    let rgba = match raw.format {
        TextureFormat::Rgba8UnormSrgb => raw.bytes,
        format => {
            let px_size = crate::image::pixel_size(format)?;
            crate::image::bytes_to_pixels(
                &raw.bytes,
                format,
                raw.width,
                raw.height,
                raw.width as usize * px_size,
            )?
            .iter()
            .flat_map(|pixel| Srgba::from(*pixel).to_u8_array())
            .collect()
        }
    };
    Ok((raw.width, raw.height, rgba))
}

pub(crate) fn write_png(
    path: &std::path::Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<()> {
    let io_err = |e: std::io::Error| {
        ProcessingError::InvalidArgument(format!("write {}: {e}", path.display()))
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(io_err)?;
    }
    let file = std::fs::File::create(path).map_err(io_err)?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let png_err =
        |e: png::EncodingError| ProcessingError::InvalidArgument(format!("PNG encode: {e}"));
    encoder
        .write_header()
        .map_err(png_err)?
        .write_image_data(rgba)
        .map_err(png_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_sorted_and_deduplicated() {
        assert_eq!(parse_frames("60, 20,20").unwrap(), vec![20, 60]);
        assert_eq!(parse_frames("30").unwrap(), vec![30]);
    }

    #[test]
    fn frames_must_be_positive_integers() {
        assert!(parse_frames("0").is_err());
        assert!(parse_frames("10,").is_err());
        assert!(parse_frames("ten").is_err());
    }
}
