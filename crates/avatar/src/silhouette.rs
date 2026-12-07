//! The avatar seen flat from one direction: drawn behind the pattern in the
//! 2D view, at true size, to draft a garment round the body (as CLO's
//! avatar silhouette).

use glam::{Vec2, Vec3};

use crate::model::BodyMesh;

/// The body's outline from one direction, in metres: x across the view
/// (to the viewer's right), y up from the floor.
#[derive(Debug, Clone, Default)]
pub struct Silhouette {
    /// The inside as triangles (corners, three per triangle).
    pub fill: Vec<Vec2>,
    /// The outline as line segments.
    pub outline: Vec<[Vec2; 2]>,
    /// Lower-left and upper-right corners.
    pub bounds: (Vec2, Vec2),
    grid: Grid,
}

#[derive(Debug, Clone, Default)]
struct Grid {
    origin: Vec2,
    cell: f32,
    width: usize,
    height: usize,
    inside: Vec<bool>,
}

impl Grid {
    fn at(&self, i: usize, j: usize) -> bool {
        i < self.width && j < self.height && self.inside[j * self.width + i]
    }

    fn centre(&self, i: usize, j: usize) -> Vec2 {
        self.origin + Vec2::new(i as f32, j as f32) * self.cell
    }
}

/// Across the view, for a viewer standing `yaw_degrees` round the body
/// from its front (at 90° the viewer is on the body's +x side).
pub fn view_right(yaw_degrees: f32) -> Vec3 {
    let yaw = yaw_degrees.to_radians();
    Vec3::new(yaw.cos(), 0.0, -yaw.sin())
}

impl Silhouette {
    /// The body seen from `yaw_degrees` round it (0 from the front, 180
    /// from behind), sampled on a grid of `cell` metres.
    pub fn new(body: &BodyMesh, yaw_degrees: f32, cell: f32) -> Self {
        let cell = cell.max(0.001);
        let right = view_right(yaw_degrees);
        let flat: Vec<Vec2> = body
            .positions
            .iter()
            .map(|p| Vec2::new(p.dot(right), p.y))
            .collect();
        let skin = body.skin();
        let used = skin.iter().flatten().map(|&v| flat[v as usize]);
        let (low, high) = used.fold(
            (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        );
        if low.x > high.x {
            return Self::default();
        }
        // A cell of margin all round, so every outline closes.
        let origin = low - Vec2::splat(cell);
        let width = ((high.x - origin.x) / cell).ceil() as usize + 2;
        let height = ((high.y - origin.y) / cell).ceil() as usize + 2;
        let mut grid = Grid {
            origin,
            cell,
            width,
            height,
            inside: vec![false; width * height],
        };
        for triangle in skin {
            let [a, b, c] = triangle.map(|v| flat[v as usize]);
            fill_triangle(&mut grid, a, b, c);
        }
        close_pinholes(&mut grid);
        let (fill, outline) = contour(&grid);
        Self {
            fill,
            outline,
            bounds: (low, high),
            grid,
        }
    }

    /// Whether `point` (metres, in the view) is on the body.
    pub fn contains(&self, point: Vec2) -> bool {
        let g = &self.grid;
        if g.cell <= 0.0 {
            return false;
        }
        let at = (point - g.origin) / g.cell + Vec2::splat(0.5);
        at.x >= 0.0 && at.y >= 0.0 && g.at(at.x as usize, at.y as usize)
    }
}

/// Marks the cells whose centres lie in the triangle.
fn fill_triangle(grid: &mut Grid, a: Vec2, b: Vec2, c: Vec2) {
    let area = (b - a).perp_dot(c - a);
    if area.abs() < 1e-12 {
        return;
    }
    let to_cell = |v: f32, o: f32| (v - o) / grid.cell;
    let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
    let i0 = to_cell(lo.x, grid.origin.x).ceil().max(0.0) as usize;
    let i1 = (to_cell(hi.x, grid.origin.x).floor() as usize).min(grid.width - 1);
    let j0 = to_cell(lo.y, grid.origin.y).ceil().max(0.0) as usize;
    let j1 = (to_cell(hi.y, grid.origin.y).floor() as usize).min(grid.height - 1);
    for j in j0..=j1 {
        for i in i0..=i1 {
            let p = grid.centre(i, j);
            let w0 = (b - p).perp_dot(c - p) / area;
            let w1 = (c - p).perp_dot(a - p) / area;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                grid.inside[j * grid.width + i] = true;
            }
        }
    }
}

/// Fills single cells missed between triangles that pass between centres.
fn close_pinholes(grid: &mut Grid) {
    let mut fixed = Vec::new();
    for j in 1..grid.height.saturating_sub(1) {
        for i in 1..grid.width.saturating_sub(1) {
            if grid.at(i, j) {
                continue;
            }
            let around = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
                .iter()
                .filter(|&&(x, y)| grid.at(x, y))
                .count();
            if around >= 3 {
                fixed.push(j * grid.width + i);
            }
        }
    }
    for k in fixed {
        grid.inside[k] = true;
    }
}

/// Marching squares over the cell centres: the inside as triangles (runs
/// of whole squares merged) and the outline, cut at the middle of each
/// square's side.
fn contour(grid: &Grid) -> (Vec<Vec2>, Vec<[Vec2; 2]>) {
    let mut fill = Vec::new();
    let mut outline = Vec::new();
    let quad = |fill: &mut Vec<Vec2>, lo: Vec2, hi: Vec2| {
        let (a, b, c, d) = (lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y));
        fill.extend([a, b, c, a, c, d]);
    };
    for j in 0..grid.height.saturating_sub(1) {
        // A run of whole squares along the row, drawn as one.
        let mut run: Option<usize> = None;
        for i in 0..grid.width.saturating_sub(1) {
            let corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let inside = corners.map(|(x, y)| grid.at(x, y));
            if inside.iter().all(|&v| v) {
                run.get_or_insert(i);
                continue;
            }
            if let Some(start) = run.take() {
                quad(&mut fill, grid.centre(start, j), grid.centre(i, j + 1));
            }
            if !inside.iter().any(|&v| v) {
                continue;
            }
            // The inside part of the square, round its corners.
            let at = corners.map(|(x, y)| grid.centre(x, y));
            let mut polygon: Vec<(Vec2, bool)> = Vec::with_capacity(6);
            for k in 0..4 {
                let next = (k + 1) % 4;
                if inside[k] {
                    polygon.push((at[k], false));
                }
                if inside[k] != inside[next] {
                    polygon.push(((at[k] + at[next]) * 0.5, true));
                }
            }
            for k in 1..polygon.len().saturating_sub(1) {
                fill.extend([polygon[0].0, polygon[k].0, polygon[k + 1].0]);
            }
            for k in 0..polygon.len() {
                let (p, q) = (polygon[k], polygon[(k + 1) % polygon.len()]);
                if p.1 && q.1 {
                    outline.push([p.0, q.0]);
                }
            }
        }
        if let Some(start) = run.take() {
            let end = grid.width - 1;
            quad(&mut fill, grid.centre(start, j), grid.centre(end, j + 1));
        }
    }
    (fill, outline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_turns_with_the_viewer() {
        // From the front the body's +x is on the right; from behind, on the left.
        assert!(view_right(0.0).abs_diff_eq(Vec3::X, 1e-6));
        assert!(view_right(180.0).abs_diff_eq(-Vec3::X, 1e-6));
        assert!(view_right(90.0).abs_diff_eq(-Vec3::Z, 1e-6));
    }

    #[test]
    fn a_square_is_filled_and_outlined() {
        let mut grid = Grid {
            origin: Vec2::ZERO,
            cell: 1.0,
            width: 6,
            height: 6,
            inside: vec![false; 36],
        };
        for j in 1..5 {
            for i in 1..5 {
                grid.inside[j * 6 + i] = true;
            }
        }
        let (fill, outline) = contour(&grid);
        let area: f32 = fill
            .chunks_exact(3)
            .map(|t| 0.5 * (t[1] - t[0]).perp_dot(t[2] - t[0]).abs())
            .sum();
        // Centres 1..4 inside, cut half-way to the outside ones (0.5 to
        // 4.5): 4 a side, less the four corners cut off diagonally.
        assert!((area - (4.0 * 4.0 - 4.0 * 0.125)).abs() < 1e-4, "area {area}");
        let length: f32 = outline.iter().map(|[a, b]| a.distance(*b)).sum();
        // Four sides of 3 and four corners cut at 45°.
        assert!((length - (12.0 + 4.0 * 0.5f32.sqrt())).abs() < 1e-4, "outline {length}");
    }
}
