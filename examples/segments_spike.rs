use std::time::{Duration, Instant};

use bevy::app::AppExit;
use bevy::camera::visibility::RenderLayers;
use bevy::camera::{
    Camera3dDepthLoadOp, CameraOutputMode, MsaaWriteback, RenderTarget, ScalingMode,
};
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::RenderPlugin;
use bevy::render::gpu_readback::{Readback, ReadbackComplete};
use bevy::render::render_resource::{PollType, TextureFormat, TextureUsages};
use bevy::render::renderer::RenderDevice;

const SIZE: u32 = 256;

#[derive(Resource, Default)]
struct Captured(Option<Vec<u8>>);

#[derive(Resource)]
struct Target(Handle<Image>);

fn app() -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .build()
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: bevy::window::ExitCondition::DontExit,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>()
            .disable::<bevy::log::LogPlugin>()
            .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
            .disable::<bevy::audio::AudioPlugin>(),
    );
    app.init_resource::<Captured>();
    app.finish();
    app.cleanup();
    app.update();

    let mut image = Image::new_target_texture(SIZE, SIZE, TextureFormat::Rgba8Unorm, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let handle = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    app.insert_resource(Target(handle));
    app
}

struct Segment {
    order: isize,
    clear: Option<Color>,
    load_depth: bool,
    eye_z: f32,
    last: bool,
}

fn spawn_segment(app: &mut App, segment: Segment) -> Entity {
    let target = app.world().resource::<Target>().0.clone();
    app.world_mut()
        .spawn((
            Camera3d {
                depth_load_op: if segment.load_depth {
                    Camera3dDepthLoadOp::Load
                } else {
                    Camera3dDepthLoadOp::Clear(0.0)
                },
                ..default()
            },
            Camera {
                order: segment.order,
                clear_color: segment
                    .clear
                    .map_or(ClearColorConfig::None, ClearColorConfig::Custom),
                msaa_writeback: MsaaWriteback::Auto,
                output_mode: if segment.last {
                    CameraOutputMode::Write {
                        blend_state: None,
                        clear_color: ClearColorConfig::None,
                    }
                } else {
                    CameraOutputMode::Skip
                },
                ..default()
            },
            RenderTarget::Image(target.into()),
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::Fixed {
                    width: 2.0,
                    height: 2.0,
                },
                far: 100.0,
                ..OrthographicProjection::default_3d()
            }),
            Transform::from_xyz(0.0, 0.0, segment.eye_z).looking_at(Vec3::ZERO, Vec3::Y),
            Tonemapping::None,
            DebandDither::Disabled,
            RenderLayers::from_layers(&[segment.order as usize + 1]),
        ))
        .id()
}

fn spawn_quad(app: &mut App, layer: usize, color: Color, center: Vec3, size: Vec2) {
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Rectangle::new(size.x, size.y));
    let material = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: color,
            unlit: true,
            ..default()
        });
    app.world_mut().spawn((
        Mesh3d(mesh),
        MeshMaterial3d(material),
        Transform::from_translation(center),
        RenderLayers::from_layers(&[layer]),
    ));
}

fn capture(app: &mut App) -> Vec<u8> {
    let target = app.world().resource::<Target>().0.clone();
    app.world_mut().resource_mut::<Captured>().0 = None;
    let readback = app
        .world_mut()
        .spawn(Readback::texture(target))
        .observe(
            |event: On<ReadbackComplete>, mut captured: ResMut<Captured>| {
                captured.0 = Some(event.data.clone());
            },
        )
        .id();
    for _ in 0..10 {
        app.update();
        if app.world().resource::<Captured>().0.is_some() {
            break;
        }
    }
    app.world_mut().despawn(readback);
    app.world_mut()
        .resource_mut::<Captured>()
        .0
        .take()
        .expect("readback never completed")
}

fn pixel(data: &[u8], x: u32, y: u32) -> [u8; 4] {
    let i = ((y * SIZE + x) * 4) as usize;
    [data[i], data[i + 1], data[i + 2], data[i + 3]]
}

fn check(name: &str, data: &[u8], x: u32, y: u32, expected: [u8; 3]) -> bool {
    let [r, g, b, _] = pixel(data, x, y);
    let ok = [r, g, b] == expected;
    println!(
        "  {} {name}: ({x},{y}) = {:?}, expected {:?}",
        if ok { "ok  " } else { "FAIL" },
        [r, g, b],
        expected
    );
    ok
}

const RED: [u8; 3] = [255, 0, 0];
const GREEN: [u8; 3] = [0, 255, 0];
const BLUE: [u8; 3] = [0, 0, 255];
const WHITE: [u8; 3] = [255, 255, 255];
const BLACK: [u8; 3] = [0, 0, 0];

fn mid_frame_background() -> bool {
    println!("A: box, background(), box in one update");
    let mut app = app();
    spawn_segment(
        &mut app,
        Segment {
            order: 0,
            clear: Some(Color::srgb(1.0, 0.0, 0.0)),
            load_depth: false,
            eye_z: 10.0,
            last: false,
        },
    );
    spawn_segment(
        &mut app,
        Segment {
            order: 1,
            clear: Some(Color::srgb(0.0, 0.0, 1.0)),
            load_depth: false,
            eye_z: 10.0,
            last: true,
        },
    );
    spawn_quad(
        &mut app,
        1,
        Color::srgb(0.0, 1.0, 0.0),
        Vec3::new(-0.5, 0.0, 0.0),
        Vec2::new(1.0, 2.0),
    );
    spawn_quad(
        &mut app,
        2,
        Color::WHITE,
        Vec3::new(0.5, 0.0, 0.0),
        Vec2::new(1.0, 2.0),
    );
    let data = capture(&mut app);
    let a = check("first box wiped by background", &data, 64, 128, BLUE);
    let b = check("second box drawn", &data, 192, 128, WHITE);
    a && b
}

fn depth_across_segments(load_depth: bool) -> bool {
    println!(
        "B{}: segment 2 moves the camera and {} depth",
        if load_depth { "" } else { " (control)" },
        if load_depth { "loads" } else { "clears" }
    );
    let mut app = app();
    spawn_segment(
        &mut app,
        Segment {
            order: 0,
            clear: Some(Color::BLACK),
            load_depth: false,
            eye_z: 10.0,
            last: false,
        },
    );
    spawn_segment(
        &mut app,
        Segment {
            order: 1,
            clear: None,
            load_depth,
            eye_z: 12.0,
            last: true,
        },
    );
    spawn_quad(
        &mut app,
        1,
        Color::srgb(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec2::splat(1.0),
    );
    spawn_quad(
        &mut app,
        2,
        Color::srgb(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec2::splat(1.5),
    );
    let data = capture(&mut app);
    let center = if load_depth { GREEN } else { RED };
    let a = check("overlap", &data, 128, 128, center);
    let b = check("farther square outside overlap", &data, 208, 128, RED);
    let c = check("first segment's clear kept", &data, 4, 4, BLACK);
    a && b && c
}

fn wait_gpu(app: &App) {
    let _ = app
        .sub_app(RenderApp)
        .world()
        .resource::<RenderDevice>()
        .poll(PollType::wait_indefinitely());
}

fn scaling_app(n: usize, msaa: bool) -> (App, Vec<Entity>) {
    let mut app = app();
    let cameras = (0..n)
        .map(|i| {
            spawn_segment(
                &mut app,
                Segment {
                    order: i as isize,
                    clear: (i == 0).then_some(Color::BLACK),
                    load_depth: i != 0,
                    eye_z: 10.0,
                    last: i + 1 == n,
                },
            )
        })
        .collect::<Vec<_>>();
    if !msaa {
        for &camera in &cameras {
            app.world_mut().entity_mut(camera).insert(Msaa::Off);
        }
    }
    for i in 0..n {
        let x = -0.9 + 1.8 * (i as f32 + 0.5) / n as f32;
        spawn_quad(
            &mut app,
            i + 1,
            Color::WHITE,
            Vec3::new(x, 0.0, 0.0),
            Vec2::new(1.6 / n as f32, 1.0),
        );
    }
    (app, cameras)
}

fn time_frames(frames: usize, mut frame: impl FnMut()) -> Duration {
    for _ in 0..10 {
        frame();
    }
    let start = Instant::now();
    for _ in 0..frames {
        frame();
    }
    start.elapsed() / frames as u32
}

struct Measured {
    total: Duration,
    cpu: Duration,
    drawn: usize,
}

fn segments_in_one_update(n: usize, msaa: bool) -> Measured {
    let (mut app, _) = scaling_app(n, msaa);
    let mut cpu = Duration::ZERO;
    let mut timed = 0;
    let total = time_frames(60, || {
        let start = Instant::now();
        app.update();
        if timed >= 10 {
            cpu += start.elapsed();
        }
        timed += 1;
        wait_gpu(&app);
    });
    let data = capture(&mut app);
    let drawn = (0..n)
        .filter(|&i| {
            let x = ((i as f32 + 0.5) / n as f32 * 0.9 + 0.05) * SIZE as f32;
            pixel(&data, x as u32, SIZE / 2)[0] > 0
        })
        .count();
    Measured {
        total,
        cpu: cpu / (timed - 10),
        drawn,
    }
}

fn one_update_per_segment(n: usize) -> Duration {
    let (mut app, cameras) = scaling_app(n, true);
    time_frames(60, || {
        for active in 0..n {
            for (i, &camera) in cameras.iter().enumerate() {
                app.world_mut().get_mut::<Camera>(camera).unwrap().is_active = i == active;
            }
            app.update();
        }
        wait_gpu(&app);
    })
}

fn main() -> AppExit {
    let mut ok = mid_frame_background();
    ok &= depth_across_segments(true);
    ok &= depth_across_segments(false);

    println!("C: frame time, N segments in one update vs one update per segment");
    println!(
        "  {:>4}  {:>10}  {:>10}  {:>7}  {:>14}  {:>10}",
        "N", "1 update", "of it CPU", "drawn", "1 update/no AA", "N updates"
    );
    let sizes: Vec<usize> = std::env::var("SPIKE_N").map_or_else(
        |_| vec![1, 2, 4, 8, 16, 32, 64, 120],
        |n| vec![n.parse().unwrap()],
    );
    for n in sizes {
        let single = segments_in_one_update(n, true);
        let single_no_msaa = segments_in_one_update(n, false);
        let many = one_update_per_segment(n);
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        println!(
            "  {n:>4}  {:>7.2} ms  {:>7.2} ms  {:>3}/{n:<3}  {:>11.2} ms  {:>7.2} ms",
            ms(single.total),
            ms(single.cpu),
            single.drawn,
            ms(single_no_msaa.total),
            ms(many)
        );
        ok &= single.drawn == n && single_no_msaa.drawn == n;
    }

    if ok {
        AppExit::Success
    } else {
        AppExit::error()
    }
}
