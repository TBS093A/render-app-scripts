//! gltf-preview: headless turntable renders of glTF/GLB models with wgpu.
//!
//! Writes `view_0001.png` … into `--output-dir` and prints `view N/M` per
//! finished image, which the xgpu agent turns into job progress.

mod args;
mod camera;
mod render;
mod scene;

use std::io::Write;
use std::process::ExitCode;

use args::{Options, USAGE};
use camera::Turntable;
use render::Renderer;
use scene::Scene;

fn main() -> ExitCode {
    let opts = match Options::parse(std::env::args().skip(1)) {
        Ok(opts) => opts,
        Err(msg) if msg.is_empty() => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(msg) => {
            eprintln!("gltf-preview: {msg}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("gltf-preview: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(opts: &Options) -> Result<(), String> {
    let scene = Scene::load(&opts.input)?;
    let triangles: usize = scene.meshes.iter().map(|m| m.indices.len() / 3).sum();
    println!(
        "loaded {}: {} meshes, {triangles} triangles, {} textures",
        opts.input.display(),
        scene.meshes.len(),
        scene.textures.len()
    );

    let renderer = Renderer::new(&scene, opts.width, opts.height, opts.background.clone())?;
    println!("adapter: {}", renderer.adapter);
    std::fs::create_dir_all(&opts.output_dir)
        .map_err(|e| format!("cannot create {}: {e}", opts.output_dir.display()))?;

    let aspect = opts.width as f32 / opts.height as f32;
    let turntable = Turntable::new(&scene.bounds, opts.elevation, opts.fov, aspect);
    for i in 0..opts.views {
        let image = renderer.render(&turntable.view(i, opts.views))?;
        let path = opts.output_dir.join(format!("view_{:04}.png", i + 1));
        image::save_buffer(
            &path,
            &image.rgba,
            image.width,
            image.height,
            image::ColorType::Rgba8,
        )
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        println!("view {}/{}", i + 1, opts.views);
        let _ = std::io::stdout().flush();
    }
    Ok(())
}
