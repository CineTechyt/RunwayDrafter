//! Fabrics to start from: real cloths with their weave, yarn colours,
//! surface and how they hang.
//!
//! Each is an ordinary [`Fabric`], so everything about it stays editable.
//! Woven ones carry their draft ([`Weave`]); corduroy's ribs of pile are no
//! draft but a surface of their own ([`FabricPattern::Corduroy`]).

use crate::ids::FabricId;
use crate::material::{Fabric, FabricPattern, FabricPhysics, MeasuredFabric};
use crate::weave::{Weave, Yarn};

/// How a cloth hangs, from what it measures: weight (g/m²), thickness
/// (mm), tensile stiffness across and along (N/m), shear stiffness (N/m)
/// and bending rigidity (N·m).
///
/// Approximate values for cloths of the kind, in the range of published
/// fabric measurements (KES-style tensile, shear and bending tests).
/// Woven cloth hardly stretches: thousands of N/m, more along the warp
/// than across. Knits and stretch wovens give across. Before, the woven
/// presets stretched at 100–200 N/m, like a knit: garments came out wavy,
/// hung low and wobbled while draping.
pub fn measured(
    weight: f32,
    thickness: f32,
    [weft, warp]: [f32; 2],
    shear: f32,
    bending: f32,
) -> FabricPhysics {
    FabricPhysics::from_measured(MeasuredFabric {
        weight,
        thickness,
        weft,
        warp,
        shear,
        bending,
    })
}

/// How a cloth hangs, by kind, for the simple surfaces (no weave).
pub fn physics_for(pattern: FabricPattern) -> FabricPhysics {
    match pattern {
        // A 12 oz denim.
        FabricPattern::Denim => measured(410.0, 0.85, [2_500.0, 7_000.0], 120.0, 8e-5),
        FabricPattern::Leather => measured(850.0, 1.2, [3_000.0, 3_000.0], 400.0, 3e-4),
        FabricPattern::Corduroy => measured(330.0, 1.0, [1_500.0, 4_000.0], 60.0, 6e-5),
        // Suiting to light coating.
        FabricPattern::Wool => measured(300.0, 0.9, [1_200.0, 2_000.0], 30.0, 4e-5),
        // Single jersey: gives a lot across, less along.
        FabricPattern::Knit => measured(180.0, 0.6, [40.0, 150.0], 10.0, 5e-6),
        FabricPattern::Satin => measured(120.0, 0.25, [900.0, 1_600.0], 10.0, 2e-6),
        // A shirting-weight plain weave.
        FabricPattern::Plain => measured(150.0, 0.3, [1_500.0, 2_500.0], 30.0, 6e-6),
    }
}

/// Every preset, under its name (the fabric's id is a placeholder).
pub fn presets() -> Vec<Fabric> {
    let yarn = |name: &str, color: [f32; 3]| Yarn {
        name: name.into(),
        color,
    };
    let library = Weave::library();
    let draft = |name: &str| {
        library
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, w)| w.clone())
            .expect("a weave of the library")
    };
    // A woven fabric from a draft and its yarns.
    #[allow(clippy::too_many_arguments)]
    let woven = |name: &str,
                 mut weave: Weave,
                 yarns: Vec<Yarn>,
                 warp_order: Vec<u8>,
                 weft_order: Vec<u8>,
                 density: [f32; 2],
                 look: [f32; 5],
                 roughness: f32,
                 hang: FabricPhysics| {
        weave.yarns = yarns;
        weave.warp_order = warp_order;
        weave.weft_order = weft_order;
        [weave.ends_per_cm, weave.picks_per_cm] = density;
        [
            weave.irregularity,
            weave.slubs,
            weave.warp_cover,
            weave.weft_cover,
            weave.fuzz,
        ] = look;
        let mut fabric = Fabric::new(FabricId(0), name, weave.yarns[0].color);
        fabric.weave = Some(weave);
        fabric.roughness = roughness;
        fabric.relief = 1.0;
        fabric.physics = hang;
        fabric
    };
    let denim = |name: &str, warp: [f32; 3], weft: [f32; 3], wear: f32, hang: FabricPhysics| {
        let mut weave = Weave::denim(warp, weft);
        weave.irregularity = (weave.irregularity + 0.25 * wear).min(1.0);
        weave.slubs = (weave.slubs + 0.3 * wear).min(1.0);
        weave.fuzz = (weave.fuzz + 0.2 * wear).min(1.0);
        let mut fabric = Fabric::new(FabricId(0), name, warp);
        fabric.weave = Some(weave);
        fabric.wear = 0.3 + 0.6 * wear;
        fabric.roughness = 0.88;
        fabric.relief = 1.2;
        fabric.physics = hang;
        fabric
    };
    let corduroy = |name: &str,
                    ribs_scale: f32,
                    relief: f32,
                    color: [f32; 3],
                    hang: FabricPhysics| {
        let mut fabric = Fabric::new(FabricId(0), name, color);
        fabric.pattern = FabricPattern::Corduroy;
        fabric.pattern_scale = ribs_scale;
        fabric.relief = relief;
        fabric.weave_strength = 1.0;
        fabric.roughness = 0.9;
        fabric.physics = hang;
        fabric
    };
    let white = [0.74, 0.73, 0.69];
    // Denim hardly gives along the warp (down the leg) and less across;
    // its twill resists shear. Rigid (raw) denim is the stiffest; washing
    // softens it, mostly in bending.
    let rigid_denim = measured(460.0, 0.9, [2_500.0, 8_000.0], 150.0, 1.2e-4);
    let washed_denim = measured(440.0, 0.85, [2_200.0, 7_000.0], 110.0, 6e-5);
    let worn_denim = measured(400.0, 0.8, [2_000.0, 6_000.0], 90.0, 4e-5);
    let shirting = measured(120.0, 0.3, [1_500.0, 2_500.0], 30.0, 5e-6);

    vec![
        denim(
            "Raw denim",
            [0.016, 0.032, 0.115],
            [0.60, 0.58, 0.51],
            0.0,
            rigid_denim,
        ),
        denim(
            "Washed denim",
            [0.045, 0.095, 0.27],
            [0.66, 0.65, 0.60],
            0.6,
            washed_denim,
        ),
        denim(
            "Light wash denim",
            [0.13, 0.24, 0.48],
            [0.72, 0.72, 0.68],
            1.0,
            worn_denim,
        ),
        denim(
            "Black denim",
            [0.014, 0.014, 0.018],
            [0.20, 0.20, 0.20],
            0.3,
            washed_denim,
        ),
        // 2 % elastane in the weft: gives across, not down the leg.
        denim(
            "Stretch denim",
            [0.03, 0.07, 0.20],
            [0.64, 0.63, 0.58],
            0.4,
            measured(370.0, 0.75, [250.0, 5_000.0], 80.0, 4e-5),
        ),
        woven(
            "Chambray",
            draft("Plain"),
            vec![yarn("Blue", [0.07, 0.17, 0.42]), yarn("White", white)],
            vec![0],
            vec![1],
            [34.0, 30.0],
            [0.6, 0.35, 0.95, 0.9, 0.4],
            0.8,
            shirting,
        ),
        woven(
            "Oxford shirting",
            draft("2/2 basket"),
            vec![yarn("Sky", [0.30, 0.47, 0.78]), yarn("White", white)],
            vec![0],
            vec![1],
            [36.0, 22.0],
            [0.4, 0.2, 0.92, 1.0, 0.3],
            0.8,
            measured(140.0, 0.35, [1_800.0, 2_500.0], 40.0, 7e-6),
        ),
        woven(
            "Poplin",
            draft("Plain"),
            vec![yarn("White", [0.80, 0.80, 0.78])],
            vec![0],
            vec![0],
            [50.0, 28.0],
            [0.15, 0.0, 1.0, 0.85, 0.1],
            0.7,
            measured(110.0, 0.22, [1_500.0, 2_500.0], 25.0, 3e-6),
        ),
        woven(
            "Chino twill",
            draft("2/1 twill"),
            vec![
                yarn("Khaki", [0.40, 0.31, 0.18]),
                yarn("Shade", [0.33, 0.25, 0.14]),
            ],
            vec![0],
            vec![1],
            [40.0, 24.0],
            [0.3, 0.1, 1.05, 0.85, 0.25],
            0.82,
            measured(260.0, 0.55, [2_500.0, 5_000.0], 80.0, 2.5e-5),
        ),
        woven(
            "Gingham shirting",
            draft("Gingham"),
            vec![yarn("Red", [0.55, 0.05, 0.05]), yarn("White", white)],
            [vec![0u8; 8], vec![1u8; 8]].concat(),
            [vec![0u8; 8], vec![1u8; 8]].concat(),
            [32.0, 30.0],
            [0.3, 0.1, 0.92, 0.92, 0.25],
            0.8,
            shirting,
        ),
        woven(
            "Flannel check",
            draft("2/2 twill"),
            vec![
                yarn("Red", [0.40, 0.03, 0.03]),
                yarn("Black", [0.02, 0.02, 0.025]),
            ],
            [vec![0u8; 24], vec![1u8; 24]].concat(),
            [vec![0u8; 24], vec![1u8; 24]].concat(),
            [18.0, 17.0],
            [0.8, 0.4, 1.0, 1.0, 0.95],
            0.95,
            measured(200.0, 0.8, [800.0, 1_500.0], 20.0, 1e-5),
        ),
        woven(
            "Herringbone tweed",
            draft("Herringbone"),
            vec![
                yarn("Grey", [0.20, 0.19, 0.17]),
                yarn("Charcoal", [0.05, 0.05, 0.05]),
            ],
            vec![0, 1],
            vec![1, 0],
            [12.0, 12.0],
            [1.0, 0.7, 1.05, 1.05, 0.85],
            0.95,
            measured(380.0, 1.3, [1_200.0, 2_000.0], 40.0, 6e-5),
        ),
        woven(
            "Silk satin",
            draft("8-end satin"),
            vec![yarn("Champagne", [0.62, 0.50, 0.34])],
            vec![0],
            vec![0],
            [90.0, 45.0],
            [0.1, 0.0, 1.1, 0.8, 0.0],
            0.3,
            measured(90.0, 0.2, [800.0, 1_500.0], 8.0, 1.5e-6),
        ),
        corduroy(
            "Corduroy",
            1.6,
            1.0,
            [0.30, 0.11, 0.04],
            measured(330.0, 1.0, [1_500.0, 4_000.0], 60.0, 6e-5),
        ),
        corduroy(
            "Wide wale corduroy",
            0.85,
            1.4,
            [0.16, 0.12, 0.06],
            measured(380.0, 1.4, [1_500.0, 4_000.0], 60.0, 9e-5),
        ),
        corduroy(
            "Needlecord",
            3.2,
            0.7,
            [0.07, 0.10, 0.06],
            measured(250.0, 0.7, [1_200.0, 3_500.0], 50.0, 3e-5),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fabrics_given_in_real_units_come_back_in_them() {
        let hang = measured(460.0, 0.9, [2_500.0, 8_000.0], 150.0, 1.2e-4);
        let close = |a: f32, b: f32| (a / b - 1.0).abs() < 1e-3;
        assert!(close(hang.weft_stiffness(), 2_500.0));
        assert!(close(hang.warp_stiffness(), 8_000.0));
        assert!(close(hang.shear_stiffness(), 150.0));
        assert!(close(hang.bending_rigidity(), 1.2e-4));
        assert!((hang.ounces() - 13.6).abs() < 0.1);
    }

    #[test]
    fn woven_presets_hardly_stretch_and_knits_do() {
        for fabric in presets() {
            let p = fabric.physics;
            // Every weave of the library holds within a few per cent down
            // the garment (a knit gives tens of per cent).
            assert!(p.warp_stiffness() > 1_000.0, "{} warp {}", fabric.name, p.warp_stiffness());
            assert!(p.warp_stiffness() >= p.weft_stiffness(), "{}", fabric.name);
            assert!(p.density > 50.0 && p.density < 600.0, "{}", fabric.name);
        }
        let knit = physics_for(FabricPattern::Knit);
        assert!(knit.weft_stiffness() < 100.0);
        let denim = physics_for(FabricPattern::Denim);
        assert!(denim.warp_stiffness() > 10.0 * knit.warp_stiffness());
    }

    #[test]
    fn every_woven_preset_has_its_yarns_and_a_texture() {
        let presets = presets();
        assert!(presets.len() >= 10);
        for fabric in &presets {
            if let Some(weave) = &fabric.weave {
                for &i in weave.warp_order.iter().chain(&weave.weft_order) {
                    assert!((i as usize) < weave.yarns.len(), "{}", fabric.name);
                }
                let t = weave.texture(8);
                assert_eq!(
                    t.albedo.len(),
                    (t.width * t.height) as usize,
                    "{}",
                    fabric.name
                );
            }
        }
    }

    #[test]
    fn denim_shows_little_of_its_white_weft() {
        let fabric = presets()
            .into_iter()
            .find(|f| f.name == "Raw denim")
            .unwrap();
        let t = fabric.weave.unwrap().texture(8);
        let weft = t.albedo.iter().filter(|p| p[3] == 0).count();
        assert!(
            (weft as f32) < 0.2 * t.albedo.len() as f32,
            "weft on top in {:.0} % of the face",
            100.0 * weft as f32 / t.albedo.len() as f32
        );
    }
}
