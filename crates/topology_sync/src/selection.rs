//! The move tool's soft selection: which cloth goes along with the grabbed
//! point, and how much of the move each vertex gets. Shared by the solver
//! (which pulls it) and the editor (which shows it).

use cad_core::glam::Vec3;

use crate::mesh::GarmentMesh;
use crate::solver::{Grab, GrabReach};

/// Every vertex's neighbours along the fabric: the edges of its triangles,
/// with their length as cut (metres), and the vertices it is stitched to
/// (length zero).
pub fn fabric_graph(mesh: &GarmentMesh) -> Vec<Vec<(u32, f32)>> {
    let mut graph: Vec<Vec<(u32, f32)>> = vec![Vec::new(); mesh.vertex_count()];
    let mut link = |a: u32, b: u32, length: f32| {
        if let Some(list) = graph.get_mut(a as usize)
            && !list.iter().any(|&(n, _)| n == b)
        {
            list.push((b, length));
        }
    };
    for triangle in mesh.indices.chunks_exact(3) {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (triangle[a], triangle[b]);
            let length = mesh.pattern_positions[a as usize]
                .distance(mesh.pattern_positions[b as usize])
                * 1e-3;
            link(a, b, length);
            link(b, a, length);
        }
    }
    for stitch in &mesh.stitches {
        link(stitch.a, stitch.b, 0.0);
        link(stitch.b, stitch.a, 0.0);
    }
    graph
}

/// The cloth within `radius` of the seeds (vertex, distance it starts
/// at) along the fabric, not through the air: a layer behind, or the
/// other side of a fold, is only reached the way round the cloth goes.
/// Returns every vertex reached and its distance.
pub fn fabric_distances(
    graph: &[Vec<(u32, f32)>],
    seeds: &[(u32, f32)],
    radius: f32,
) -> Vec<(u32, f32)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut distance = vec![f32::INFINITY; graph.len()];
    let mut queue = BinaryHeap::new();
    for &(vertex, start) in seeds {
        if (vertex as usize) < graph.len() && start < radius && start < distance[vertex as usize] {
            distance[vertex as usize] = start;
            // Distances in micrometres, as integers, for the heap.
            queue.push(Reverse(((start * 1e6) as u64, vertex)));
        }
    }
    while let Some(Reverse((d, v))) = queue.pop() {
        let d = d as f32 * 1e-6;
        if d > distance[v as usize] + 1e-6 {
            continue;
        }
        for &(n, length) in &graph[v as usize] {
            let next = d + length;
            if next < radius && next < distance[n as usize] {
                distance[n as usize] = next;
                queue.push(Reverse(((next * 1e6) as u64, n)));
            }
        }
    }
    distance
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_finite())
        .map(|(i, &d)| (i as u32, d))
        .collect()
}

/// Cloth taking less of the move than this is left out of the selection.
const MIN_WEIGHT: f32 = 1e-3;

/// The cloth `grab` takes along with the vertices' current `positions`:
/// each vertex and its share of the move, 0–1.
pub fn soft_selection(
    graph: &[Vec<(u32, f32)>],
    positions: &[Vec3],
    grab: &Grab,
) -> Vec<(u32, f32)> {
    let falloff = grab.settings.falloff.max(1e-3);
    let distances: Vec<(u32, f32)> = match grab.settings.reach {
        GrabReach::Surface => {
            let seeds: Vec<(u32, f32)> = grab
                .triangle
                .iter()
                .filter_map(|&v| Some((v, positions.get(v as usize)?.distance(grab.point))))
                .collect();
            fabric_distances(graph, &seeds, falloff)
        }
        GrabReach::Straight => positions
            .iter()
            .enumerate()
            .map(|(i, p)| (i as u32, p.distance(grab.point)))
            .filter(|&(_, d)| d < falloff)
            .collect(),
    };
    distances
        .into_iter()
        .map(|(i, d)| (i, grab.settings.weight(d)))
        .filter(|&(_, w)| w > MIN_WEIGHT)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grab_takes_the_connected_cloth_not_what_is_near_in_space() {
        // Two strips of 30 vertices 1 cm apart along the fabric; the second
        // strip lies right behind the first but is not connected to it.
        let mut graph: Vec<Vec<(u32, f32)>> = vec![Vec::new(); 60];
        for strip in [0u32, 30] {
            for i in 0..29 {
                graph[(strip + i) as usize].push((strip + i + 1, 0.01));
                graph[(strip + i + 1) as usize].push((strip + i, 0.01));
            }
        }
        let reached = fabric_distances(&graph, &[(0, 0.0)], 0.2);
        assert!(
            reached.iter().all(|&(v, _)| v < 30),
            "the other strip stays put"
        );
        let distance = |v: u32| reached.iter().find(|p| p.0 == v).map(|p| p.1);
        assert!((distance(5).unwrap() - 0.05).abs() < 1e-4);
        assert_eq!(distance(25), None, "beyond the reach");
    }
}
