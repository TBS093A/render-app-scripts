//! Command line options. Parsed by hand: the surface is small and a static
//! binary without a CLI framework keeps the image lean.

use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub enum Background {
    Transparent,
    /// sRGB colour, 0..=1 per channel.
    Color([f32; 3]),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub input: PathBuf,
    pub output_dir: PathBuf,
    pub views: u32,
    pub width: u32,
    pub height: u32,
    pub background: Background,
    /// Camera elevation above the model's equator, in degrees.
    pub elevation: f32,
    /// Vertical field of view, in degrees.
    pub fov: f32,
}

pub const USAGE: &str = "\
usage: gltf-preview --input MODEL.glb --output-dir DIR [options]

  --views N         turntable views around the model (default 8)
  --width PX        image width (default 1024)
  --height PX       image height (default 1024)
  --background C    #rrggbb or 'transparent' (default #ffffff)
  --elevation DEG   camera elevation in degrees (default 20)
  --fov DEG         vertical field of view in degrees (default 35)
";

impl Options {
    pub fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Options, String> {
        let mut input = None;
        let mut output_dir = None;
        let mut opts = Options {
            input: PathBuf::new(),
            output_dir: PathBuf::new(),
            views: 8,
            width: 1024,
            height: 1024,
            background: Background::Color([1.0, 1.0, 1.0]),
            elevation: 20.0,
            fov: 35.0,
        };
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let (name, inline) = match flag.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (flag.clone(), None),
            };
            if name == "-h" || name == "--help" {
                return Err(String::new());
            }
            let value = match inline.or_else(|| args.next()) {
                Some(v) => v,
                None => return Err(format!("{name} needs a value")),
            };
            match name.as_str() {
                "--input" => input = Some(PathBuf::from(value)),
                "--output-dir" => output_dir = Some(PathBuf::from(value)),
                "--views" => opts.views = number(&name, &value, 1, 360)?,
                "--width" => opts.width = number(&name, &value, 16, 8192)?,
                "--height" => opts.height = number(&name, &value, 16, 8192)?,
                "--background" => opts.background = background(&value)?,
                "--elevation" => opts.elevation = angle(&name, &value, -89.0, 89.0)?,
                "--fov" => opts.fov = angle(&name, &value, 5.0, 120.0)?,
                _ => return Err(format!("unknown option {name}")),
            }
        }
        opts.input = input.ok_or("--input is required")?;
        opts.output_dir = output_dir.ok_or("--output-dir is required")?;
        Ok(opts)
    }
}

fn number(name: &str, value: &str, min: u32, max: u32) -> Result<u32, String> {
    match value.parse::<u32>() {
        Ok(n) if (min..=max).contains(&n) => Ok(n),
        _ => Err(format!("{name} must be an integer in {min}..={max}")),
    }
}

fn angle(name: &str, value: &str, min: f32, max: f32) -> Result<f32, String> {
    match value.parse::<f32>() {
        Ok(n) if (min..=max).contains(&n) => Ok(n),
        _ => Err(format!("{name} must be a number in {min}..={max}")),
    }
}

fn background(value: &str) -> Result<Background, String> {
    if value.eq_ignore_ascii_case("transparent") {
        return Ok(Background::Transparent);
    }
    let hex = value.strip_prefix('#').unwrap_or(value);
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err("--background must be #rrggbb or 'transparent'".into());
    }
    let channel = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).unwrap() as f32 / 255.0;
    Ok(Background::Color([channel(0), channel(2), channel(4)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options, String> {
        Options::parse(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn defaults_and_required() {
        let opts = parse(&["--input", "a.glb", "--output-dir", "out"]).unwrap();
        assert_eq!(opts.views, 8);
        assert_eq!(opts.background, Background::Color([1.0, 1.0, 1.0]));
        assert!(parse(&["--input", "a.glb"]).is_err());
    }

    #[test]
    fn values_and_inline_form() {
        let opts = parse(&[
            "--input=a.glb",
            "--output-dir",
            "o",
            "--views",
            "4",
            "--width=640",
            "--background",
            "#ff0000",
            "--elevation",
            "-10",
        ])
        .unwrap();
        assert_eq!(opts.views, 4);
        assert_eq!(opts.width, 640);
        assert_eq!(opts.background, Background::Color([1.0, 0.0, 0.0]));
        assert_eq!(opts.elevation, -10.0);
        let t = parse(&[
            "--input",
            "a",
            "--output-dir",
            "o",
            "--background",
            "transparent",
        ]);
        assert_eq!(t.unwrap().background, Background::Transparent);
    }

    #[test]
    fn rejects_bad_values() {
        for bad in [
            &["--input", "a", "--output-dir", "o", "--views", "0"][..],
            &["--input", "a", "--output-dir", "o", "--width", "big"],
            &["--input", "a", "--output-dir", "o", "--background", "red"],
            &["--input", "a", "--output-dir", "o", "--bogus", "1"],
            &["--input"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
