//! Maps the document's fabric parameters to SI quantities.
//!
//! `cad_core::FabricPhysics` stores stiffnesses as normalised 0..=1 sliders
//! (what a pattern maker sees); the solver needs physical units. The
//! sliders span typical apparel textiles on a logarithmic scale, see
//! `cad_core::material::ranges`.

use cad_core::FabricPhysics;

/// Physical fabric properties as the solver uses them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FabricSi {
    /// Areal density in kg/m².
    pub density: f32,
    /// Tensile stiffness along the weft in N/m (force per unit width at
    /// unit strain).
    pub weft: f32,
    /// Tensile stiffness along the warp in N/m.
    pub warp: f32,
    /// Stiffness against stretch along the 45° bias, i.e. shear, in N/m.
    pub bias: f32,
    /// Bending rigidity in N·m.
    pub bending: f32,
}

impl FabricSi {
    pub fn from_physics(physics: &FabricPhysics) -> Self {
        Self {
            // g/m² → kg/m², with a floor so no particle becomes massless.
            density: physics.density.max(1.0) * 1e-3,
            // The slider ranges live with the sliders, in `cad_core`.
            weft: physics.weft_stiffness(),
            warp: physics.warp_stiffness(),
            bias: physics.shear_stiffness(),
            bending: physics.bending_rigidity(),
        }
    }
}
