//! End-to-end checks of the solver on the demo garment.

use cad_core::PatternDocument;
use cad_core::glam::{Quat, Vec3};
use physics_xpbd::XpbdSolver;
use physics_xpbd::model::{INVALID, ROW_ACTIVE, ROW_SEAM};
use topology_sync::{
    ClothSolver, Collider, GarmentTopology, SolverBackend, SolverContext, SolverSettings,
    TopologySync,
};

const DT: f32 = 1.0 / 30.0;

/// The torso of the application's mannequin, for the top to hang on.
fn torso() -> Vec<Collider> {
    let part = |center: [f32; 3], radii: [f32; 3]| Collider {
        center: center.into(),
        radii: radii.into(),
        rotation: Quat::IDENTITY,
    };
    vec![
        part([0.0, 1.47, 0.0], [0.050, 0.075, 0.050]),
        part([0.0, 1.27, 0.0], [0.170, 0.185, 0.115]),
        part([0.0, 1.07, 0.0], [0.145, 0.150, 0.105]),
        part([0.0, 0.93, 0.0], [0.168, 0.130, 0.118]),
        part([-0.19, 1.345, 0.0], [0.066, 0.055, 0.060]),
        part([0.19, 1.345, 0.0], [0.066, 0.055, 0.060]),
    ]
}

fn setup() -> (PatternDocument, GarmentTopology) {
    let document = PatternDocument::demo_top();
    let mut topology = GarmentTopology::default();
    topology.rebuild(&document);
    (document, topology)
}

fn simulate(
    solver: &mut XpbdSolver,
    topology: &mut GarmentTopology,
    document: &PatternDocument,
    settings: &SolverSettings,
    colliders: &[Collider],
    steps: u32,
) {
    let ctx = SolverContext {
        document,
        settings,
        colliders,
        body: None,
        body_mesh: None,
        ground: 0.0,
        dt: DT,
    };
    for _ in 0..steps {
        assert!(solver.step(topology.mesh_mut(), &ctx));
    }
}

/// Mean stretch along the warp over all triangles.
fn mean_warp_strain(solver: &XpbdSolver) -> f32 {
    let positions = &solver.state().positions;
    let (mut sum, mut count) = (0.0f32, 0u32);
    for element in &solver.model().elements {
        let row = &element.rows[1]; // weft, warp, bias, bias
        if element.particles[3] != INVALID
            || row.flags & ROW_ACTIVE == 0
            || row.flags & ROW_SEAM != 0
        {
            continue;
        }
        let stretched = (0..3).fold(cad_core::glam::Vec3A::ZERO, |acc, k| {
            acc + positions[element.particles[k] as usize] * row.weights[k]
        });
        sum += stretched.length() - 1.0;
        count += 1;
    }
    sum / count.max(1) as f32
}

#[test]
fn free_fall_matches_gravity_and_keeps_the_cloth_rigid() {
    // A single unsewn square with no drag and nothing to hit.
    let mut document = PatternDocument::new();
    let fabric = document.add_fabric("Test", [0.5; 3]);
    let corners = [[0.0, 0.0], [300.0, 0.0], [300.0, 300.0], [0.0, 300.0]];
    document.add_piece(
        "Square",
        cad_core::Outline::polygon(corners.map(cad_core::glam::Vec2::from)),
        fabric,
    );
    let mut topology = GarmentTopology::default();
    topology.rebuild(&document);

    let settings = SolverSettings {
        damping: 0.0,
        seam_closure_time: 0.0,
        ..SolverSettings::default()
    };
    let start: Vec<Vec3> = topology.mesh().positions.clone();
    let ctx = SolverContext {
        document: &document,
        settings: &settings,
        colliders: &[],
        body: None,
        body_mesh: None,
        ground: -100.0,
        dt: DT,
    };
    let mut solver = XpbdSolver::new();
    solver.rebind(topology.mesh(), &ctx);
    for _ in 0..15 {
        assert!(solver.step(topology.mesh_mut(), &ctx));
    }

    // Symplectic Euler over n sub-steps of h falls g·h²·n(n+1)/2, which is
    // within a centimetre of the analytic ½·g·t² here.
    let n = (15 * settings.substeps) as f32;
    let h = DT / settings.substeps as f32;
    let expected = 9.81 * h * h * n * (n + 1.0) / 2.0;
    assert!((expected - 0.5 * 9.81 * (15.0 * DT).powi(2)).abs() < 0.01);
    for (now, before) in topology.mesh().positions.iter().zip(&start) {
        let fallen = before.y - now.y;
        assert!(
            (fallen - expected).abs() < 2e-3,
            "fell {fallen}, expected {expected}"
        );
        assert!((now.x - before.x).abs() < 1e-3 && (now.z - before.z).abs() < 1e-3);
    }
    let (strain, _, _) = solver.diagnostics();
    assert!(strain < 1e-3, "free fall strained the cloth by {strain}");
}

#[test]
fn the_top_is_sewn_and_hangs_on_the_torso() {
    let (document, mut topology) = setup();
    let settings = SolverSettings::default();
    let colliders = torso();
    let mut solver = XpbdSolver::new();
    solver.rebind(
        topology.mesh(),
        &SolverContext {
            document: &document,
            settings: &settings,
            colliders: &colliders,
            body: None,
            body_mesh: None,
            ground: 0.0,
            dt: DT,
        },
    );
    assert_eq!(solver.stats().seam_gap, 1.0);

    simulate(
        &mut solver,
        &mut topology,
        &document,
        &settings,
        &colliders,
        90,
    ); // 3 s
    let mesh = topology.mesh();
    assert!(
        mesh.positions.iter().all(|p| p.is_finite()),
        "the simulation blew up"
    );

    // Seams are closed.
    assert_eq!(solver.stats().seam_gap, 0.0);
    let widest = mesh
        .stitches
        .iter()
        .map(|s| mesh.positions[s.a as usize].distance(mesh.positions[s.b as usize]))
        .fold(0.0, f32::max);
    assert!(widest < 1e-3, "widest stitch gap is {widest} m");

    // The garment stayed on the body: shoulders up, hem above the hips.
    let top = mesh.positions.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let bottom = mesh.positions.iter().map(|p| p.y).fold(f32::MAX, f32::min);
    assert!(
        (1.40..1.50).contains(&top),
        "top of the garment is at {top}"
    );
    assert!((0.70..0.85).contains(&bottom), "hem is at {bottom}");

    // Nothing is inside the torso (margin minus a small solver tolerance).
    for p in &mesh.positions {
        for c in &colliders {
            let q = (*p - c.center) / (c.radii + Vec3::splat(settings.collision_margin - 1.5e-3));
            assert!(
                q.length() >= 1.0,
                "{p} penetrates the collider at {}",
                c.center
            );
        }
    }
    // It was not stretched out of shape: only the few triangles that carry
    // the garment on the shoulders are visibly strained.
    let (_, over_ten_percent, _) = solver.diagnostics();
    assert!(
        over_ten_percent < 0.02,
        "{:.1} % of the fabric is strained beyond 10 %",
        over_ten_percent * 100.0
    );
}

#[test]
fn a_stiffer_warp_sags_less_under_its_own_weight() {
    let run = |stiffness: f32| {
        let (mut document, mut topology) = setup();
        for id in document.fabrics().iter().map(|f| f.id).collect::<Vec<_>>() {
            let physics = &mut document.fabric_mut(id).unwrap().physics;
            (physics.stretch_weft, physics.stretch_warp, physics.shear) =
                (stiffness, stiffness, stiffness);
        }
        let settings = SolverSettings::default();
        let colliders = torso();
        let mut solver = XpbdSolver::new();
        solver.rebind(
            topology.mesh(),
            &SolverContext {
                document: &document,
                settings: &settings,
                colliders: &colliders,
                body: None,
                body_mesh: None,
                ground: 0.0,
                dt: DT,
            },
        );
        simulate(
            &mut solver,
            &mut topology,
            &document,
            &settings,
            &colliders,
            90,
        );
        mean_warp_strain(&solver)
    };
    let (soft, stiff) = (run(0.0), run(1.0));
    assert!(
        soft > 0.0 && stiff < 0.7 * soft,
        "stiff {stiff} should sag clearly less than soft {soft}"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_and_cpu_backends_agree() {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::PRIMARY;
    let instance = wgpu::Instance::new(descriptor);
    let Ok(adapter) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
    else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let request = wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits::downlevel_defaults(),
        ..Default::default()
    };
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&request)) else {
        eprintln!("skipped: adapter cannot run compute");
        return;
    };

    let colliders = torso();
    let (document, mut on_cpu) = setup();
    let (_, mut on_gpu) = setup();
    let cpu_settings = SolverSettings {
        backend: SolverBackend::Cpu,
        ..SolverSettings::default()
    };
    let gpu_settings = SolverSettings {
        backend: SolverBackend::Gpu,
        ..cpu_settings
    };
    let cpu_ctx = SolverContext {
        document: &document,
        settings: &cpu_settings,
        colliders: &colliders,
        body: None,
        body_mesh: None,
        ground: 0.0,
        dt: DT,
    };
    let gpu_ctx = SolverContext {
        document: &document,
        settings: &gpu_settings,
        colliders: &colliders,
        body: None,
        body_mesh: None,
        ground: 0.0,
        dt: DT,
    };
    let mut cpu = XpbdSolver::new();
    let mut gpu = XpbdSolver::with_gpu(device, queue);
    cpu.rebind(on_cpu.mesh(), &cpu_ctx);
    gpu.rebind(on_gpu.mesh(), &gpu_ctx);

    // Same algorithm and the same order of operations per particle; only
    // float rounding differs. Cloth in contact is chaotic, so rounding
    // differences grow over time: compare while they are still small, and
    // across the moment the panels first touch the body.
    let mut worst = 0.0f32;
    for step in 0..12 {
        assert!(cpu.step(on_cpu.mesh_mut(), &cpu_ctx));
        assert!(gpu.step(on_gpu.mesh_mut(), &gpu_ctx));
        let difference = on_cpu
            .mesh()
            .positions
            .iter()
            .zip(&on_gpu.mesh().positions)
            .map(|(a, b)| a.distance(*b))
            .fold(0.0, f32::max);
        println!("step {step}: backends differ by {difference:e} m");
        worst = worst.max(difference);
    }
    assert_eq!(cpu.stats().backend, "CPU (rayon)");
    assert_eq!(gpu.stats().backend, "GPU compute");
    assert!(
        worst < 1e-3,
        "backends diverged by {worst} m within 12 steps"
    );

    // Switching backends mid-flight carries the motion over.
    assert!(gpu.step(on_gpu.mesh_mut(), &cpu_ctx));
    assert_eq!(gpu.stats().backend, "CPU (rayon)");
    assert!(cpu.step(on_cpu.mesh_mut(), &cpu_ctx));
    let difference = on_cpu
        .mesh()
        .positions
        .iter()
        .zip(&on_gpu.mesh().positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0, f32::max);
    assert!(
        difference < 2e-3,
        "state was lost when switching backends: {difference} m"
    );
}

/// A square of cloth 30 cm across, flat at 1 m above a far-away floor.
fn square() -> (PatternDocument, GarmentTopology) {
    let mut document = PatternDocument::new();
    let fabric = document.add_fabric("Test", [0.5; 3]);
    let corners = [[0.0, 0.0], [300.0, 0.0], [300.0, 300.0], [0.0, 300.0]];
    document.add_piece(
        "Square",
        cad_core::Outline::polygon(corners.map(cad_core::glam::Vec2::from)),
        fabric,
    );
    let mut topology = GarmentTopology::default();
    topology.rebuild(&document);
    (document, topology)
}

#[test]
fn settling_does_not_hold_back_a_falling_garment() {
    // While a garment is sewn and settles, extra damping calms the
    // panels' swinging; cloth falling into place as a whole still falls
    // as fast as the air lets it (damped as a whole it sank at a metre a
    // second at most).
    let (document, mut topology) = square();
    let settings = SolverSettings {
        backend: SolverBackend::Cpu,
        ..SolverSettings::default()
    };
    let ctx = SolverContext {
        document: &document,
        settings: &settings,
        colliders: &[],
        body: None,
        body_mesh: None,
        ground: -100.0,
        dt: DT,
    };
    let mut solver = XpbdSolver::new();
    solver.rebind(topology.mesh(), &ctx);
    let height = |topology: &GarmentTopology| {
        let p = &topology.mesh().positions;
        p.iter().map(|p| p.y).sum::<f32>() / p.len() as f32
    };
    // Gravity is fully on from 1.25 closure times, 1 s; the settling
    // damping is strongest then.
    for _ in 0..29 {
        solver.step(topology.mesh_mut(), &ctx);
    }
    let before = height(&topology);
    solver.step(topology.mesh_mut(), &ctx);
    let start = height(&topology);
    let speed = (before - start) / DT;
    for _ in 0..15 {
        solver.step(topology.mesh_mut(), &ctx);
    }
    let fallen = start - height(&topology);
    // Falling through air alone, from that speed.
    let (c, t, g) = (settings.damping, 15.0 * DT, 9.81);
    let fade = 1.0 - (-c * t).exp();
    let expected = speed * fade / c + g / c * (t - fade / c);
    assert!(
        (fallen - expected).abs() < 0.05 * expected,
        "fell {fallen} m in 0.5 s, through air alone {expected} m"
    );
}

#[test]
fn the_move_tool_takes_a_patch_along_with_less_and_less_towards_its_edge() {
    for backend in [SolverBackend::Cpu, SolverBackend::Contact, SolverBackend::Global] {
        let (document, mut topology) = square();
        let settings = SolverSettings {
            backend,
            seam_closure_time: 0.0,
            gravity: Vec3::ZERO,
            ..SolverSettings::default()
        };
        let ctx = SolverContext {
            document: &document,
            settings: &settings,
            colliders: &[],
            body: None,
            body_mesh: None,
            ground: -100.0,
            dt: DT,
        };
        let mut solver = XpbdSolver::new();
        solver.rebind(topology.mesh(), &ctx);
        let start: Vec<Vec3> = topology.mesh().positions.clone();
        let centre = start.iter().copied().sum::<Vec3>() / start.len() as f32;
        // The triangle nearest the middle of the square.
        let mesh = topology.mesh();
        let triangle = (0..mesh.indices.len() / 3)
            .map(|t| mesh.triangle(t as u32))
            .min_by(|a, b| {
                let d = |t: &[u32; 3]| {
                    t.iter()
                        .map(|&v| start[v as usize].distance(centre))
                        .sum::<f32>()
                };
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        let point = triangle
            .iter()
            .map(|&v| start[v as usize])
            .sum::<Vec3>()
            / 3.0;
        let settings_grab = topology_sync::GrabSettings {
            falloff: 0.1,
            ..Default::default()
        };
        solver.begin_grab(&topology_sync::Grab {
            triangle,
            point,
            settings: settings_grab,
        });
        // A pull out of the cloth's plane by 4 cm.
        let normal = topology.mesh().normals[triangle[0] as usize].normalize();
        let lift = normal * 0.04;
        solver.move_grab(point + lift);
        for _ in 0..30 {
            solver.step(topology.mesh_mut(), &ctx);
        }
        let positions = &topology.mesh().positions;
        let moved = |i: usize| (positions[i] - start[i]).dot(normal);
        let near = (0..start.len())
            .min_by(|&a, &b| start[a].distance(point).total_cmp(&start[b].distance(point)))
            .unwrap();
        let ring = (0..start.len())
            .min_by(|&a, &b| {
                (start[a].distance(point) - 0.07)
                    .abs()
                    .total_cmp(&(start[b].distance(point) - 0.07).abs())
            })
            .unwrap();
        assert!(
            moved(near) > 0.03,
            "{backend:?}: the middle goes with the hand ({} m)",
            moved(near)
        );
        assert!(
            moved(ring) > 0.003 && moved(ring) < moved(near),
            "{backend:?}: the edge of the selection goes a bit ({} m of {} m)",
            moved(ring),
            moved(near)
        );
        let moving = (0..start.len()).filter(|&i| moved(i) > 0.005).count();
        assert!(
            moving > 20,
            "{backend:?}: a patch of cloth moves, not a point ({moving} vertices)"
        );
        // Let go: nothing holds it any more.
        solver.clear_grab();
        let held = topology.mesh().positions.clone();
        let settings = SolverSettings {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            ..settings
        };
        let ctx = SolverContext {
            settings: &settings,
            ..ctx
        };
        for _ in 0..5 {
            solver.step(topology.mesh_mut(), &ctx);
        }
        let dropped = topology.mesh().positions[near].y < held[near].y - 0.01;
        assert!(dropped, "{backend:?}: let go, the cloth falls");
    }
}
