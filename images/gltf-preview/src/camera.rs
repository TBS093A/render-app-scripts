//! Turntable camera: orbits the model's bounding box around the world Y axis
//! at one distance, the closest at which the box fits every view.

use std::f32::consts::TAU;

use glam::{Mat4, Vec3};

use crate::scene::Bounds;

/// Empty space left around the model, as a fraction of the fitted distance.
const MARGIN: f32 = 1.06;
/// Azimuths sampled when fitting the distance (views in between differ by
/// a fraction of a percent).
const FIT_SAMPLES: u32 = 72;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub view_proj: Mat4,
}

pub struct Turntable {
    pub target: Vec3,
    pub distance: f32,
    pub radius: f32,
    pub elevation: f32,
    pub fov: f32,
    pub aspect: f32,
}

impl Turntable {
    pub fn new(bounds: &Bounds, elevation_deg: f32, fov_deg: f32, aspect: f32) -> Turntable {
        let mut turntable = Turntable {
            target: bounds.center(),
            distance: 0.0,
            radius: bounds.radius(),
            elevation: elevation_deg.to_radians(),
            fov: fov_deg.to_radians(),
            aspect,
        };
        let fit = (0..FIT_SAMPLES)
            .map(|i| turntable.fit(bounds, TAU * i as f32 / FIT_SAMPLES as f32))
            .fold(0.0, f32::max);
        // Never inside the bounding sphere, so the near plane stays in front.
        turntable.distance = (fit * MARGIN).max(turntable.radius * 1.01);
        turntable
    }

    fn direction(&self, azimuth: f32) -> Vec3 {
        Vec3::new(
            self.elevation.cos() * azimuth.sin(),
            self.elevation.sin(),
            self.elevation.cos() * azimuth.cos(),
        )
    }

    /// Smallest distance from the target at which every corner of `bounds`
    /// is inside the frustum when looking from `azimuth`.
    fn fit(&self, bounds: &Bounds, azimuth: f32) -> f32 {
        let back = self.direction(azimuth); // from the target towards the camera
        let right = Vec3::Y.cross(back).normalize_or(Vec3::X);
        let up = back.cross(right);
        let tan_v = (self.fov / 2.0).tan();
        let tan_h = tan_v * self.aspect;
        corners(bounds)
            .map(|c| {
                let p = c - self.target;
                let depth = p.dot(back); // how much closer to the camera than the target
                depth + (p.dot(right).abs() / tan_h).max(p.dot(up).abs() / tan_v)
            })
            .fold(0.0, f32::max)
    }

    /// Camera for view `index` of `count`, starting in front (+Z).
    pub fn view(&self, index: u32, count: u32) -> Camera {
        let azimuth = TAU * index as f32 / count.max(1) as f32;
        let eye = self.target + self.direction(azimuth) * self.distance;
        let near = (self.distance - self.radius * 1.01).max(self.distance * 1e-3);
        let far = self.distance + self.radius * 1.01;
        let view = glam::camera::rh::view::look_at_mat4(eye, self.target, Vec3::Y);
        // WebGPU clip space matches DirectX: y up, depth in 0..1.
        let proj = glam::camera::rh::proj::directx::perspective(self.fov, self.aspect, near, far);
        Camera {
            eye,
            target: self.target,
            view_proj: proj * view,
        }
    }
}

fn corners(b: &Bounds) -> impl Iterator<Item = Vec3> + '_ {
    (0..8).map(move |i| {
        Vec3::new(
            if i & 1 == 0 { b.min.x } else { b.max.x },
            if i & 2 == 0 { b.min.y } else { b.max.y },
            if i & 4 == 0 { b.min.z } else { b.max.z },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit() -> Bounds {
        Bounds {
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
        }
    }

    #[test]
    fn first_view_looks_from_front_and_keeps_distance() {
        let t = Turntable::new(&unit(), 0.0, 40.0, 1.0);
        let c = t.view(0, 4);
        assert!(c.eye.x.abs() < 1e-5 && c.eye.z > 0.0);
        let quarter = t.view(1, 4);
        assert!((quarter.eye.length() - c.eye.length()).abs() < 1e-4);
        assert!(quarter.eye.x > 0.0 && quarter.eye.z.abs() < 1e-4);
    }

    /// Every corner is in the frustum in every view, and the fit is tight:
    /// some corner reaches close to the frame edge.
    #[test]
    fn bounds_fit_tightly_in_every_view() {
        let flat = Bounds {
            min: Vec3::new(-2.0, 0.0, -2.0),
            max: Vec3::new(2.0, 1.1, 2.0),
        };
        for (bounds, elevation, aspect, views) in [
            (unit(), 30.0, 16.0 / 9.0, 8),
            (flat, 20.0, 4.0 / 3.0, 7),
            (flat, -45.0, 0.5, 5),
        ] {
            let t = Turntable::new(&bounds, elevation, 35.0, aspect);
            let mut widest: f32 = 0.0;
            for i in 0..views {
                let c = t.view(i, views);
                for corner in corners(&bounds) {
                    let p = c.view_proj.project_point3(corner);
                    assert!(p.x.abs() <= 1.0 && p.y.abs() <= 1.0, "{p:?}");
                    assert!((0.0..=1.0).contains(&p.z), "{p:?}");
                    widest = widest.max(p.x.abs()).max(p.y.abs());
                }
            }
            assert!(widest > 0.85, "loose framing: {widest}");
        }
    }
}
