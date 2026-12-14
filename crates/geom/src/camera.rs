//! Camera model: view/projection state, lens presets, depth-of-field circle of confusion, the
//! orbit/pan/dolly tools (`Rig`) and cursor picking. Ported from the FrameBot Effects 3D renderer
//! (MIT/Apache-2.0, see NOTICE) with its layer/composition coupling removed.
//!
//! Conventions: world space is comp space (x right, y down, z into the screen). Camera space has
//! x right, y down and z forward (depth). The perspective projection maps camera space to comp
//! pixels as `x' = zoom·x/z + w/2`; orthographic views use `x' = zoom·x + w/2`.

use serde::{Deserialize, Serialize};

use crate::{Mat4, Vec2, Vec3, camera_matrix, default_camera_zoom, vec3};

fn vec2(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}

/// Closest a perspective camera renders (camera-space z, pixels).
pub const NEAR: f64 = 1.0;
/// Depth of field settings of a camera.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dof {
    /// Distance from the eye to the plane in focus (pixels).
    pub focus: f64,
    /// Aperture diameter (pixels).
    pub aperture: f64,
    /// Blur Level (1.0 = 100%).
    pub blur_level: f64,
}

impl Dof {
    /// Circle-of-confusion diameter (comp pixels) for a point at camera depth `z`.
    pub fn coc(&self, z: f64) -> f64 {
        // No defocus can be measured against a non-finite focus or depth, so it counts as in focus.
        if !z.is_finite() || z <= NEAR || !self.focus.is_finite() || self.focus <= 0.0 {
            return 0.0;
        }
        self.aperture * (z - self.focus).abs() / z * self.blur_level
    }
}

/// An evaluated camera.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    /// World → camera space (rigid).
    pub view: Mat4,
    /// Eye position in world space.
    pub eye: Vec3,
    /// Perspective: distance from the eye to the image plane (pixels). Orthographic: pixels per
    /// world unit.
    pub zoom: f64,
    pub ortho: bool,
    pub dof: Option<Dof>,
}

impl CameraState {
    /// World → comp pixels (homogeneous: divide by `w` for perspective cameras).
    pub fn projection(&self, comp_w: f64, comp_h: f64) -> Mat4 {
        if self.ortho {
            let z = self.zoom;
            Mat4([[z, 0.0, 0.0, comp_w * 0.5], [0.0, z, 0.0, comp_h * 0.5], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]) * self.view
        } else {
            camera_matrix(comp_w, comp_h, self.eye, self.view, self.zoom)
        }
    }
    /// Camera-space depth of a world point.
    pub fn depth(&self, p: Vec3) -> f64 {
        self.view.apply(p).z
    }
    /// Unit view direction (world).
    pub fn forward(&self) -> Vec3 {
        let m = &self.view.0;
        vec3(m[2][0], m[2][1], m[2][2])
    }
    pub fn right(&self) -> Vec3 {
        let m = &self.view.0;
        vec3(m[0][0], m[0][1], m[0][2])
    }
    pub fn down(&self) -> Vec3 {
        let m = &self.view.0;
        vec3(m[1][0], m[1][1], m[1][2])
    }
    /// Project a world point to comp pixels; None when behind a perspective camera.
    pub fn project(&self, comp_w: f64, comp_h: f64, p: Vec3) -> Option<Vec2> {
        let c = self.view.apply(p);
        if self.ortho {
            return Some(vec2(self.zoom * c.x + comp_w * 0.5, self.zoom * c.y + comp_h * 0.5));
        }
        if c.z < NEAR {
            return None;
        }
        Some(vec2(self.zoom * c.x / c.z + comp_w * 0.5, self.zoom * c.y / c.z + comp_h * 0.5))
    }
    /// Direction from a shaded point towards the viewer.
    pub fn to_viewer(&self, p: Vec3) -> Vec3 {
        if self.ortho { -self.forward() } else { (self.eye - p).normalize() }
    }
}

/// View matrix from an eye, a forward direction and a screen-down hint.
pub fn basis_view(eye: Vec3, forward: Vec3, down_hint: Vec3) -> Mat4 {
    let f = forward.normalize();
    let f = if f.length() == 0.0 { vec3(0.0, 0.0, 1.0) } else { f };
    let mut d = down_hint - f * down_hint.dot(f);
    if d.length() < 1e-9 {
        d = if f.y.abs() < 0.99 { vec3(0.0, 1.0, 0.0) } else { vec3(0.0, 0.0, -1.0) };
        d = d - f * d.dot(f);
    }
    let d = d.normalize();
    let r = d.cross(f).normalize();
    Mat4([[r.x, r.y, r.z, 0.0], [d.x, d.y, d.z, 0.0], [f.x, f.y, f.z, 0.0], [0.0, 0.0, 0.0, 1.0]]) * Mat4::translate(-eye)
}

/// Orientation angles (degrees, [`Mat4::orientation`]'s order) that point +z along `dir` with
/// the layer's x axis kept level (no roll): the pitch about x, then the turn about the world's
/// vertical axis, written as Orientation.
pub fn orientation_for(dir: Vec3) -> [f64; 3] {
    let d = dir.normalize();
    let pitch = (-d.y).clamp(-1.0, 1.0).asin().to_degrees();
    let yaw = d.x.atan2(d.z).to_degrees();
    let o = (Mat4::rotate_y(yaw) * Mat4::rotate_x(pitch)).orientation_angles();
    [norm360(o.x), norm360(o.y), norm360(o.z)]
}

fn norm360(a: f64) -> f64 {
    let r = a.rem_euclid(360.0);
    if (r - 360.0).abs() < 1e-9 { 0.0 } else { r }
}

/// Camera presets (35 mm film width 36 mm): (name, focal length mm).
pub const PRESETS: [(&str, f64); 9] =
    [("15mm", 15.0), ("20mm", 20.0), ("24mm", 24.0), ("28mm", 28.0), ("35mm", 35.0), ("50mm", 50.0), ("80mm", 80.0), ("135mm", 135.0), ("200mm", 200.0)];

/// Film width the presets assume (mm, measured horizontally).
pub const FILM_SIZE_MM: f64 = 36.0;

/// Zoom (pixels) for a focal length on a comp `comp_w` pixels wide.
pub fn zoom_for_focal(comp_w: f64, focal_mm: f64) -> f64 {
    comp_w * focal_mm / FILM_SIZE_MM
}

/// Focal length (mm) of a zoom value.
pub fn focal_for_zoom(comp_w: f64, zoom: f64) -> f64 {
    zoom * FILM_SIZE_MM / comp_w.max(1.0)
}

/// Horizontal angle of view (degrees) of a zoom value.
pub fn angle_of_view(comp_w: f64, zoom: f64) -> f64 {
    2.0 * (comp_w * 0.5 / zoom.max(1e-9)).atan().to_degrees()
}

/// Default aperture (pixels) of the presets: 25.3 mm at a 1920-pixel-wide comp, proportional.
pub fn default_aperture(comp_w: f64) -> f64 {
    25.3 * comp_w / 1920.0
}

/// The comp camera used when there is no camera layer: the 50 mm preset at (w/2, h/2, −zoom)
/// looking at the comp centre, which shows the z = 0 plane at 100%.
pub fn default_camera(comp_w: f64, comp_h: f64) -> CameraState {
    let zoom = default_camera_zoom(comp_w);
    let eye = vec3(comp_w / 2.0, comp_h / 2.0, -zoom);
    CameraState { view: basis_view(eye, vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0)), eye, zoom, ortho: false, dof: None }
}

/// The viewer's 3D views (View ▸ Switch 3D View).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum View3D {
    #[default]
    ActiveCamera,
    Front,
    Left,
    Top,
    Back,
    Right,
    Bottom,
    Custom1,
    Custom2,
    Custom3,
    /// The comp's default camera (50 mm, looking at the comp centre), ignoring camera layers;
    /// orbitable like the custom views.
    Default,
}

impl View3D {
    pub const ALL: [View3D; 11] = [
        View3D::ActiveCamera,
        View3D::Default,
        View3D::Front,
        View3D::Left,
        View3D::Top,
        View3D::Back,
        View3D::Right,
        View3D::Bottom,
        View3D::Custom1,
        View3D::Custom2,
        View3D::Custom3,
    ];
    pub fn label(self) -> &'static str {
        match self {
            View3D::ActiveCamera => "Active Camera",
            View3D::Front => "Front",
            View3D::Left => "Left",
            View3D::Top => "Top",
            View3D::Back => "Back",
            View3D::Right => "Right",
            View3D::Bottom => "Bottom",
            View3D::Custom1 => "Custom View 1",
            View3D::Custom2 => "Custom View 2",
            View3D::Custom3 => "Custom View 3",
            View3D::Default => "Default",
        }
    }
    /// Stable id used by commands (`activeCamera`, `front`, `custom1`…).
    pub fn id(self) -> &'static str {
        match self {
            View3D::ActiveCamera => "activeCamera",
            View3D::Front => "front",
            View3D::Left => "left",
            View3D::Top => "top",
            View3D::Back => "back",
            View3D::Right => "right",
            View3D::Bottom => "bottom",
            View3D::Custom1 => "custom1",
            View3D::Custom2 => "custom2",
            View3D::Custom3 => "custom3",
            View3D::Default => "default",
        }
    }
    pub fn from_id(s: &str) -> Option<View3D> {
        let k: String = s.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
        View3D::ALL.into_iter().find(|v| v.id().eq_ignore_ascii_case(&k) || v.label().replace(' ', "").eq_ignore_ascii_case(&k))
    }
}

/// A view camera: eye, point of interest, screen-down hint, zoom (perspective) or scale (ortho).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewCam {
    pub eye: [f64; 3],
    pub poi: [f64; 3],
    pub down: [f64; 3],
    pub zoom: f64,
    pub ortho: bool,
}

impl ViewCam {
    pub fn state(&self) -> CameraState {
        let eye = Vec3::from(self.eye);
        let poi = Vec3::from(self.poi);
        CameraState { view: basis_view(eye, poi - eye, Vec3::from(self.down)), eye, zoom: self.zoom, ortho: self.ortho, dof: None }
    }
}

/// Default camera of a view for a `w`×`h` comp.
pub fn default_view_cam(v: View3D, w: f64, h: f64) -> ViewCam {
    let c = vec3(w / 2.0, h / 2.0, 0.0);
    let zoom = default_camera_zoom(w);
    let far = 10_000.0;
    let ortho = |fwd: Vec3, down: Vec3| ViewCam { eye: arr(c - fwd * far), poi: arr(c), down: arr(down), zoom: 0.5, ortho: true };
    let custom = |yaw: f64, pitch: f64| {
        // Orbit the default camera around the comp centre (yaw about y, then pitch).
        let off = Mat4::rotate_y(yaw).apply_vec(Mat4::rotate_x(pitch).apply_vec(vec3(0.0, 0.0, -zoom * 1.6)));
        ViewCam { eye: arr(c + off), poi: arr(c), down: [0.0, 1.0, 0.0], zoom, ortho: false }
    };
    match v {
        View3D::ActiveCamera | View3D::Front => ortho(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0)),
        View3D::Back => ortho(vec3(0.0, 0.0, -1.0), vec3(0.0, 1.0, 0.0)),
        View3D::Left => ortho(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)),
        View3D::Right => ortho(vec3(-1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0)),
        View3D::Top => ortho(vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, -1.0)),
        View3D::Bottom => ortho(vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0)),
        // Custom views look down at the comp from above-left, above and above-right.
        View3D::Custom1 => custom(30.0, -20.0),
        View3D::Custom2 => custom(0.0, -35.0),
        View3D::Custom3 => custom(-30.0, -20.0),
        View3D::Default => ViewCam { eye: arr(vec3(w / 2.0, h / 2.0, -zoom)), poi: arr(c), down: [0.0, 1.0, 0.0], zoom, ortho: false },
    }
}

pub fn arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// A camera as edited by the tools: position, point of interest, zoom (two-node form).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rig {
    pub eye: Vec3,
    pub poi: Vec3,
    pub zoom: f64,
    pub ortho: bool,
}

impl Rig {
    pub fn from_view(v: &ViewCam) -> Rig {
        Rig { eye: Vec3::from(v.eye), poi: Vec3::from(v.poi), zoom: v.zoom, ortho: v.ortho }
    }
    /// The camera this rig looks through (screen-down hint world Y, as the tools use).
    pub fn state(&self) -> CameraState {
        CameraState { view: basis_view(self.eye, self.poi - self.eye, vec3(0.0, 1.0, 0.0)), eye: self.eye, zoom: self.zoom, ortho: self.ortho, dof: None }
    }
    /// Returns the camera's forward, right and down unit vectors.
    fn frame(&self) -> (Vec3, Vec3, Vec3) {
        let s = self.state();
        (s.forward(), s.right(), s.down())
    }
    /// Every coordinate and the zoom are finite numbers (a tool step that would leave NaN or
    /// infinity behind is dropped instead of written into the camera).
    pub fn is_finite(&self) -> bool {
        [self.eye, self.poi].iter().all(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite()) && self.zoom.is_finite()
    }
    /// Orbit the eye around the point of interest: `yaw` about world Y, `pitch` about the
    /// camera's right axis (degrees). Pitch is limited short of straight up/down.
    pub fn orbit(&mut self, yaw: f64, pitch: f64) {
        if self.ortho {
            return;
        }
        let off = self.eye - self.poi;
        let dist = off.length().max(1e-6);
        let cur_pitch = (off.y / dist).clamp(-1.0, 1.0).asin().to_degrees();
        let new_pitch = (cur_pitch + pitch).clamp(-89.0, 89.0);
        let horiz = vec3(off.x, 0.0, off.z);
        let hl = horiz.length();
        let az = if hl > 1e-9 { off.x.atan2(-off.z).to_degrees() } else { 0.0 } + yaw;
        let (sp, cp) = new_pitch.to_radians().sin_cos();
        let (sa, ca) = az.to_radians().sin_cos();
        self.eye = self.poi + vec3(sa * cp, sp, -ca * cp) * dist;
    }
    /// Pan in the image plane by (`dx`, `dy`) comp pixels (as seen at the point of interest).
    pub fn pan(&mut self, dx: f64, dy: f64) {
        let (_, r, d) = self.frame();
        let k = if self.ortho { 1.0 / self.zoom.max(1e-9) } else { (self.poi - self.eye).length() / self.zoom.max(1e-9) };
        let delta = r * (-dx * k) + d * (-dy * k);
        self.eye += delta;
        self.poi += delta;
    }
    /// Dolly along the view direction by `amount` pixels (positive = towards the POI). With
    /// `with_poi` the point of interest travels too (camera layers: Track Z); otherwise the
    /// eye stops short of the POI. Orthographic views scale instead.
    pub fn dolly(&mut self, amount: f64, with_poi: bool) {
        if self.ortho {
            self.zoom = (self.zoom * (amount / 500.0).exp()).clamp(0.01, 100.0);
            return;
        }
        let (f, _, _) = self.frame();
        if with_poi {
            self.eye += f * amount;
            self.poi += f * amount;
        } else {
            let dist = (self.poi - self.eye).length();
            let d = amount.min((dist - 1.0).max(0.0));
            self.eye += f * d;
        }
    }
    /// Orbit Around Cursor / Orbit Around Scene: turn the whole camera (eye and point of
    /// interest together) about `pivot`: `yaw` about world Y, `pitch` about the camera's
    /// horizontal right axis (degrees, same senses as [`Rig::orbit`]). The pivot keeps its place
    /// on screen and both distances to it; the view is limited short of straight up/down.
    pub fn orbit_about(&mut self, pivot: Vec3, yaw: f64, pitch: f64) {
        if self.ortho || !(pivot.x.is_finite() && pivot.y.is_finite() && pivot.z.is_finite()) {
            return;
        }
        let off = self.eye - self.poi;
        let dist = off.length();
        if !(dist.is_finite() && dist > 1e-9) {
            return;
        }
        let cur = (off.y / dist).clamp(-1.0, 1.0).asin().to_degrees();
        let pitch = (cur + pitch).clamp(-89.0, 89.0) - cur;
        let up = vec3(0.0, 1.0, 0.0);
        let horiz = vec3(off.x, 0.0, off.z);
        // Rotating about (horizontal offset × up) raises the eye's offset, as `orbit` does.
        let axis = if horiz.length() > 1e-9 { horiz.normalize().cross(up).normalize() } else { self.frame().1 };
        let turn = |v: Vec3| rotate_about(rotate_about(v, axis, pitch), up, -yaw);
        self.eye = pivot + turn(self.eye - pivot);
        self.poi = pivot + turn(self.poi - pivot);
    }
    /// Pan Under Cursor: move the camera in its image plane so the world point `at` (the point
    /// under the cursor) follows the drag of (`dx`, `dy`) comp pixels. Falls back to [`Rig::pan`]
    /// (the point of interest's depth) when `at` is not in front of the camera.
    pub fn pan_at(&mut self, dx: f64, dy: f64, at: Vec3) {
        let (f, r, d) = self.frame();
        let depth = (at - self.eye).dot(f);
        if self.ortho || !(depth.is_finite() && depth > 1e-6) {
            self.pan(dx, dy);
            return;
        }
        let k = depth / self.zoom.max(1e-9);
        let delta = r * (-dx * k) + d * (-dy * k);
        self.eye += delta;
        self.poi += delta;
    }
    /// Dolly Towards Cursor (`stop_short` false) / Dolly to Cursor (`stop_short` true): move the
    /// camera (eye and point of interest together, so its aim is kept) by `amount` pixels along
    /// the line from the eye through `target`, the point under the cursor, which therefore keeps
    /// its place on screen. Dolly to Cursor stops 1 px short of the target instead of passing it.
    /// Orthographic views scale, as [`Rig::dolly`].
    pub fn dolly_towards(&mut self, amount: f64, target: Vec3, stop_short: bool) {
        if self.ortho {
            self.dolly(amount, false);
            return;
        }
        let to = target - self.eye;
        let dist = to.length();
        if !(dist.is_finite() && dist > 1e-9) {
            // The eye sits on the target: nothing to approach (Towards Cursor goes straight on).
            if !stop_short {
                self.dolly(amount, true);
            }
            return;
        }
        // Once Dolly Towards Cursor has passed the point, the line through it still runs the same
        // way: keep moving along the view, never back towards the point.
        let dir = to / dist;
        let dir = if !stop_short && dir.dot(self.frame().0) < 0.0 { -dir } else { dir };
        let d = if stop_short { amount.min((dist - 1.0).max(0.0)) } else { amount };
        self.eye += dir * d;
        self.poi += dir * d;
    }
}

/// `v` turned by `deg` degrees about the unit `axis` (right-handed, Rodrigues).
fn rotate_about(v: Vec3, axis: Vec3, deg: f64) -> Vec3 {
    let (s, c) = deg.to_radians().sin_cos();
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}

/// The ray through comp pixel `px` of a `w`×`h` comp seen by `cam`: origin and direction. The
/// direction's component along the view axis is 1, so `origin + dir * z` is the ray's point at
/// view depth `z` (perspective and orthographic alike).
pub fn pixel_ray(cam: &CameraState, w: f64, h: f64, px: [f64; 2]) -> (Vec3, Vec3) {
    let zoom = if cam.zoom.is_finite() && cam.zoom.abs() > 1e-9 { cam.zoom } else { 1e-9 };
    let (x, y) = ((px[0] - w * 0.5) / zoom, (px[1] - h * 0.5) / zoom);
    let (f, r, d) = (cam.forward(), cam.right(), cam.down());
    if cam.ortho { (cam.eye + r * x + d * y, f) } else { (cam.eye, r * x + d * y + f) }
}

/// The world point under comp pixel `px`: the nearest place the ray hits one of `quads` (planar
/// layer rectangles, four corners in order), else the ray's point at the view depth of
/// `fallback` (the point of interest), else `fallback` itself.
pub fn point_under(cam: &CameraState, w: f64, h: f64, px: [f64; 2], quads: &[[Vec3; 4]], fallback: Vec3) -> Vec3 {
    let (o, dir) = pixel_ray(cam, w, h, px);
    let finite = |v: Vec3| v.x.is_finite() && v.y.is_finite() && v.z.is_finite();
    let mut best: Option<f64> = None;
    for q in quads {
        let n = (q[1] - q[0]).cross(q[3] - q[0]);
        let den = n.dot(dir);
        if !(den.is_finite() && den.abs() > 1e-12) {
            continue;
        }
        let t = n.dot(q[0] - o) / den;
        if !(t.is_finite() && t > 1e-6) || best.is_some_and(|b| b <= t) {
            continue;
        }
        // (a perspective camera sees nothing nearer than its near plane: such a layer is not under
        // the cursor; `t` is the view depth, as the direction's part along the view is 1)
        if !cam.ortho && t < NEAR {
            continue;
        }
        let hit = o + dir * t;
        let side = |i: usize| {
            let (a, b) = (q[i % 4], q[(i + 1) % 4]);
            (b - a).cross(hit - a).dot(n)
        };
        let s = [side(0), side(1), side(2), side(3)];
        if s.iter().all(|v| *v >= -1e-9) || s.iter().all(|v| *v <= 1e-9) {
            best = Some(t);
        }
    }
    let at_depth = || {
        let z = (fallback - o).dot(cam.forward());
        (z.is_finite() && z > 1e-6).then(|| o + dir * z)
    };
    best.map(|t| o + dir * t).or_else(at_depth).filter(|p| finite(*p)).unwrap_or(fallback)
}

/// The centre of the box around `points` (Orbit Around Scene's pivot); None without points.
pub fn bounds_center(points: &[Vec3]) -> Option<Vec3> {
    let first = *points.first()?;
    let (lo, hi) = points
        .iter()
        .fold((first, first), |(lo, hi), q| (vec3(lo.x.min(q.x), lo.y.min(q.y), lo.z.min(q.z)), vec3(hi.x.max(q.x), hi.y.max(q.y), hi.z.max(q.z))));
    let c = (lo + hi) * 0.5;
    (c.x.is_finite() && c.y.is_finite() && c.z.is_finite()).then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_math_matches_camera_state() {
        let cam = default_camera(1920.0, 1080.0);
        let pr = cam.projection(1920.0, 1080.0);
        let p = pr.apply(vec3(100.0, 200.0, 0.0));
        assert!((p.x - 100.0).abs() < 1e-6 && (p.y - 200.0).abs() < 1e-6);
        // A point at depth 2·zoom maps halfway to the centre.
        let q = cam.project(1920.0, 1080.0, vec3(0.0, 0.0, cam.zoom)).unwrap();
        assert!((q.x - 480.0).abs() < 1e-6 && (q.y - 270.0).abs() < 1e-6, "{q:?}");
        assert!(cam.project(1920.0, 1080.0, vec3(960.0, 540.0, -cam.zoom - 10.0)).is_none());
    }

    #[test]
    fn orientation_for_round_trips() {
        for d in [vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), vec3(-0.3, 0.4, 0.8), vec3(0.2, -0.9, -0.1)] {
            let o = orientation_for(d);
            let f = Mat4::orientation(Vec3::from(o)).apply_vec(vec3(0.0, 0.0, 1.0));
            assert!((f - d.normalize()).length() < 1e-9, "{d:?} → {o:?} → {f:?}");
        }
    }

    #[test]
    fn view_ids_round_trip() {
        for v in View3D::ALL {
            assert_eq!(View3D::from_id(v.id()), Some(v));
            assert_eq!(View3D::from_id(v.label()), Some(v));
        }
    }

    #[test]
    fn rig_orbit_keeps_distance_and_pan_moves_both() {
        let vc = default_view_cam(View3D::Custom1, 1920.0, 1080.0);
        let mut r = Rig::from_view(&vc);
        let d0 = (r.eye - r.poi).length();
        r.orbit(37.0, -15.0);
        assert!(((r.eye - r.poi).length() - d0).abs() < 1e-6);
        let (e, p) = (r.eye, r.poi);
        r.pan(10.0, 0.0);
        assert!(((r.eye - e) - (r.poi - p)).length() < 1e-9);
        r.dolly(100.0, false);
        assert!(((r.eye - r.poi).length() - (d0 - 100.0)).abs() < 1e-6);
        // Pitch is clamped short of the poles.
        r.orbit(0.0, 500.0);
        let off = r.eye - r.poi;
        assert!(off.y.abs() / off.length() < 0.9999);
    }

    /// `Dof::coc` treats a non-finite focus or depth as in focus.
    #[test]
    fn dof_coc_is_zero_for_non_finite_inputs() {
        let d = |focus: f64| Dof { focus, aperture: 50.0, blur_level: 1.0 };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(d(bad).coc(500.0), 0.0, "focus {bad}");
            assert_eq!(d(400.0).coc(bad), 0.0, "depth {bad}");
        }
        assert!(d(400.0).coc(500.0) > 0.0);
    }

    // ---- the eight camera tools (#2586): pivots of the Cursor / Scene / Camera POI variants

    const CW: f64 = 1920.0;
    const CH: f64 = 1080.0;

    /// Returns the rig of the default Custom View 1 camera in a comp of size `CW` by `CH`.
    fn custom_rig() -> Rig {
        Rig::from_view(&default_view_cam(View3D::Custom1, CW, CH))
    }

    /// Projects the world point `p` through the rig's camera to comp pixels; panics when the point is behind the camera.
    fn screen(r: &Rig, p: Vec3) -> Vec2 {
        r.state().project(CW, CH, p).expect("in front of the camera")
    }

    /// Checks that orbiting about the point of interest equals the plain orbit step.
    #[test]
    fn orbit_around_camera_poi_is_orbit_about_the_poi() {
        let (mut a, mut b) = (custom_rig(), custom_rig());
        a.orbit(25.0, -10.0);
        b.orbit_about(b.poi, 25.0, -10.0);
        assert!((a.eye - b.eye).length() < 1e-6, "{:?} vs {:?}", a.eye, b.eye);
        assert!((a.poi - b.poi).length() < 1e-9);
    }

    /// Checks that orbiting about a pivot keeps the pivot's distance and screen position while the point of interest turns too, and that a NaN pivot is ignored.
    #[test]
    fn orbit_around_a_pivot_keeps_it_on_screen_and_turns_the_whole_camera() {
        let mut r = custom_rig();
        // A pivot well off the point of interest (the cursor over a layer, or the scene's centre).
        let pivot = r.poi + vec3(300.0, -120.0, 400.0);
        let (s0, de, dp, poi0) = (screen(&r, pivot), (r.eye - pivot).length(), (r.poi - pivot).length(), r.poi);
        r.orbit_about(pivot, 30.0, -12.0);
        let s1 = screen(&r, pivot);
        assert!((s1.x - s0.x).abs() < 1e-6 && (s1.y - s0.y).abs() < 1e-6, "{s0:?} → {s1:?}");
        assert!(((r.eye - pivot).length() - de).abs() < 1e-6);
        assert!(((r.poi - pivot).length() - dp).abs() < 1e-6);
        // Unlike Orbit Around Camera POI, the point of interest goes round too.
        assert!((r.poi - poi0).length() > 10.0);
        // Pitch stops short of the poles; a pivot that is not a number leaves the camera alone.
        r.orbit_about(pivot, 0.0, 500.0);
        let off = r.eye - r.poi;
        assert!(off.y.abs() / off.length() < 0.9999);
        let before = r;
        r.orbit_about(vec3(f64::NAN, 0.0, 0.0), 10.0, 10.0);
        assert_eq!(r, before);
    }

    /// Checks that Pan Under Cursor, unlike Pan Camera POI, falls back to the POI depth behind the camera.
    #[test]
    fn pan_under_cursor_keeps_the_aim_and_scales_by_depth() {
        // A point nearer than the point of interest: Pan Camera POI moves it by less than the drag.
        let r0 = custom_rig();
        let at = r0.eye + (r0.poi - r0.eye) * 0.3 + vec3(40.0, 25.0, 0.0);
        let s0 = screen(&r0, at);
        let mut r = r0;
        r.pan_at(30.0, -12.0, at);
        assert!(((r.eye - r.poi) - (r0.eye - r0.poi)).length() < 1e-9, "the aim is kept");
        let mut target = r0;
        target.pan(30.0, -12.0);
        let st = screen(&target, at);
        assert!((st.x - s0.x - 30.0).abs() > 1.0, "Pan Camera POI scales by the POI depth");
        // A point behind the camera falls back to the point of interest's depth.
        let mut back = r0;
        back.pan_at(30.0, -12.0, r0.eye - (r0.poi - r0.eye));
        assert!((back.eye - target.eye).length() < 1e-9);
    }

    /// Checks that both cursor dollies keep the point under the cursor fixed and that Dolly to Cursor stops short of it.
    #[test]
    fn dolly_towards_and_to_cursor_move_along_the_cursor_ray() {
        let r0 = custom_rig();
        let target = r0.poi + vec3(-200.0, 90.0, 150.0);
        let (s0, d0) = (screen(&r0, target), (r0.eye - target).length());
        let mut r = r0;
        r.dolly_towards(150.0, target, false);
        let s1 = screen(&r, target);
        assert!((s1.x - s0.x).abs() < 1e-6 && (s1.y - s0.y).abs() < 1e-6, "the point under the cursor stays put");
        assert!(((r.eye - target).length() - (d0 - 150.0)).abs() < 1e-6);
        assert!(((r.eye - r.poi) - (r0.eye - r0.poi)).length() < 1e-9, "the aim is kept");
        // Dolly Towards Cursor goes on past the point; Dolly to Cursor stops just short of it.
        let mut past = r0;
        past.dolly_towards(d0 + 500.0, target, false);
        assert!(((past.eye - target).length() - 500.0).abs() < 1e-6);
        let mut to = r0;
        to.dolly_towards(d0 + 500.0, target, true);
        assert!(((to.eye - target).length() - 1.0).abs() < 1e-6);
        to.dolly_towards(50.0, target, true);
        assert!(((to.eye - target).length() - 1.0).abs() < 1e-6, "no further");
        // Backwards is not limited.
        to.dolly_towards(-100.0, target, true);
        assert!(((to.eye - target).length() - 101.0).abs() < 1e-6);
    }

    /// A Dolly Towards Cursor drag is many small steps towards one point: past the point it keeps
    /// going forward instead of turning back towards it.
    #[test]
    fn dolly_towards_cursor_keeps_going_past_the_point() {
        let r0 = custom_rig();
        let target = r0.poi + vec3(-200.0, 90.0, 150.0);
        let f = (r0.poi - r0.eye).normalize();
        let d0 = (r0.eye - target).length();
        let mut r = r0;
        let mut last = r.eye.dot(f);
        let steps = (d0 / 50.0) as usize + 40;
        for _ in 0..steps {
            r.dolly_towards(50.0, target, false);
            let now = r.eye.dot(f);
            assert!(now > last + 1.0, "the drag turned back at {:?}", r.eye);
            last = now;
        }
        assert!((r.eye - target).length() > 1000.0, "well past the point");
    }

    /// Checks that Dolly to Camera POI leaves the camera in place when it is already within a pixel of the point.
    #[test]
    fn dolly_to_camera_poi_never_backs_off_when_closer_than_a_pixel() {
        let mut r = custom_rig();
        let f = (r.poi - r.eye).normalize();
        r.eye = r.poi - f * 0.5;
        let eye = r.eye;
        r.dolly(10.0, false);
        assert!((r.eye - eye).length() < 1e-12, "{:?}", r.eye);
    }

    /// Checks that every camera tool keeps the rig finite for degenerate cameras, pivots and targets.
    #[test]
    fn camera_tools_never_produce_nan_cameras() {
        let nan_free = |r: &Rig| assert!(r.is_finite(), "{r:?}");
        // Eye on the point of interest, zero zoom, and pivots / targets on the eye.
        let mut r = Rig { eye: vec3(10.0, 20.0, 30.0), poi: vec3(10.0, 20.0, 30.0), zoom: 0.0, ortho: false };
        r.orbit(10.0, 10.0);
        nan_free(&r);
        r.orbit_about(r.eye, 10.0, 10.0);
        nan_free(&r);
        r.pan_at(5.0, 5.0, r.eye);
        nan_free(&r);
        r.dolly_towards(10.0, r.eye, false);
        nan_free(&r);
        r.dolly_towards(10.0, r.eye, true);
        nan_free(&r);
        r.dolly(10.0, false);
        nan_free(&r);
        // Looking straight down: orbiting about a pivot still has an axis to pitch about.
        let mut down = Rig { eye: vec3(0.0, -500.0, 0.0), poi: Vec3::ZERO, zoom: 800.0, ortho: false };
        down.orbit_about(vec3(50.0, 0.0, 50.0), 20.0, -30.0);
        nan_free(&down);
        let cam = down.state();
        nan_free(&Rig { eye: point_under(&cam, CW, CH, [10.0, 10.0], &[], down.poi), ..down });
    }

    /// #3259 review: a layer between the eye and the near plane is not on screen, so it is not under
    /// the cursor; the layer behind it is. An orthographic camera has no such cut.
    #[test]
    fn a_layer_nearer_than_the_near_plane_is_not_under_the_cursor() {
        let r = Rig::from_view(&default_view_cam(View3D::Default, CW, CH));
        let cam = r.state();
        let quad = [vec3(0.0, 0.0, 0.0), vec3(CW, 0.0, 0.0), vec3(CW, CH, 0.0), vec3(0.0, CH, 0.0)];
        // A big plane 0.5 in front of the eye (the near plane is 1).
        let (f, rt, dn) = (cam.forward(), cam.right(), cam.down());
        let c = cam.eye + f * 0.5;
        let inside = [c - rt * 1e5 - dn * 1e5, c + rt * 1e5 - dn * 1e5, c + rt * 1e5 + dn * 1e5, c - rt * 1e5 + dn * 1e5];
        let p = point_under(&cam, CW, CH, [960.0, 540.0], &[quad, inside], r.poi);
        assert!(cam.depth(p) > 1.0 && (p - vec3(960.0, 540.0, 0.0)).length() < 1e-6, "the layer behind it is picked: {p:?}");
    }

    /// Checks that the point under the cursor lies on the nearest layer it hits, else at the POI depth.
    #[test]
    fn the_point_under_the_cursor_is_on_the_layer_it_hits() {
        let r = Rig::from_view(&default_view_cam(View3D::Default, CW, CH));
        let cam = r.state();
        // A comp-sized layer at z = 0 maps 1:1 to the default camera's pixels.
        let quad = [vec3(0.0, 0.0, 0.0), vec3(CW, 0.0, 0.0), vec3(CW, CH, 0.0), vec3(0.0, CH, 0.0)];
        let p = point_under(&cam, CW, CH, [100.0, 200.0], &[quad], r.poi);
        assert!((p - vec3(100.0, 200.0, 0.0)).length() < 1e-6, "{p:?}");
        // The nearer of two layers wins.
        let near: [Vec3; 4] = quad.map(|c| c + vec3(0.0, 0.0, -300.0));
        let p = point_under(&cam, CW, CH, [960.0, 540.0], &[quad, near], r.poi);
        assert!((p.z + 300.0).abs() < 1e-6, "{p:?}");
        // Off every layer: the cursor's point at the depth of the point of interest.
        let small = [vec3(0.0, 0.0, 0.0), vec3(10.0, 0.0, 0.0), vec3(10.0, 10.0, 0.0), vec3(0.0, 10.0, 0.0)];
        let off = r.poi + vec3(0.0, 0.0, 200.0);
        let p = point_under(&cam, CW, CH, [1500.0, 700.0], &[small], off);
        assert!((cam.depth(p) - cam.depth(off)).abs() < 1e-6);
        let s = cam.project(CW, CH, p).unwrap();
        assert!((s.x - 1500.0).abs() < 1e-6 && (s.y - 700.0).abs() < 1e-6, "{s:?}");
        // The scene's centre is the middle of the box around the points.
        let c = bounds_center(&[vec3(0.0, 0.0, 0.0), vec3(100.0, 50.0, -40.0), vec3(20.0, 10.0, 60.0)]).unwrap();
        assert!((c - vec3(50.0, 25.0, 10.0)).length() < 1e-12);
        assert!(bounds_center(&[]).is_none());
    }

}
