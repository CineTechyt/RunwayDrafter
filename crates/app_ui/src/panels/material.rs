//! Fabric appearance (PBR) and physical properties.

use cad_core::DocumentChange;

use super::{Panel, PanelContext, property_grid};

#[derive(Debug, Default)]
pub struct MaterialPanel {
    weave: super::weave_editor::WeaveEditorState,
    /// Why the last image maps could not be opened.
    maps_error: Option<String>,
}

impl Panel for MaterialPanel {
    fn title(&self) -> &'static str {
        "Materials"
    }

    fn ui(&mut self, ui: &mut egui::Ui, cx: &mut PanelContext<'_>) {
        ui.heading("Fabrics");
        let selected = &mut cx.editor.selected_fabric;
        if selected.is_none_or(|id| cx.document.fabric(id).is_none()) {
            *selected = cx.document.fabrics().first().map(|f| f.id);
        }
        for fabric in cx.document.fabrics() {
            ui.horizontal(|ui| {
                let [r, g, b] = fabric
                    .base_color
                    .map(|c| (c.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8);
                let (swatch, _) =
                    ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
                ui.painter()
                    .rect_filled(swatch, 3.0, egui::Color32::from_rgb(r, g, b));
                ui.selectable_value(selected, Some(fabric.id), &fabric.name);
            });
        }
        if ui.button("➕ New fabric").clicked() {
            let id = cx.document.add_fabric("New fabric", [0.5, 0.5, 0.5]);
            *selected = Some(id);
            cx.output.changes.push(DocumentChange::Fabric(id));
        }
        ui.separator();

        let Some(id) = *selected else { return };
        let Some(fabric) = cx.document.fabric_mut(id) else {
            return;
        };
        let mut changed = false;
        // Edits of the look only, which need no new drape.
        let mut look = false;

        ui.strong("Appearance");
        ui.horizontal(|ui| {
            ui.label("Preset");
            egui::ComboBox::from_id_salt("fabric-preset")
                .selected_text("Choose a fabric…")
                .height(480.0)
                .show_ui(ui, |ui| {
                    // Real cloths: woven from their drafts, or corduroy.
                    ui.weak("Woven and pile fabrics");
                    for preset in cad_core::fabric_library::presets() {
                        if ui
                            .selectable_label(fabric.name == preset.name, &preset.name)
                            .clicked()
                        {
                            *fabric = cad_core::Fabric {
                                id: fabric.id,
                                ..preset
                            };
                            changed = true;
                        }
                    }
                    ui.separator();
                    ui.weak("Simple surfaces");
                    for pattern in cad_core::FabricPattern::ALL {
                        if ui
                            .selectable_label(
                                fabric.weave.is_none() && fabric.name == pattern.label(),
                                pattern.label(),
                            )
                            .clicked()
                        {
                            *fabric = preset(fabric.id, pattern);
                            changed = true;
                        }
                    }
                });
        });
        property_grid(ui, "fabric appearance", |ui| {
            ui.label("Name");
            changed |= ui.text_edit_singleline(&mut fabric.name).changed();
            ui.end_row();
            let woven = fabric.weave.is_some();
            if !woven {
                ui.label("Base colour");
                changed |= ui.color_edit_button_rgb(&mut fabric.base_color).changed();
                ui.end_row();
            }
            ui.label("Roughness");
            changed |= ui
                .add(egui::Slider::new(&mut fabric.roughness, 0.05..=1.0))
                .changed();
            ui.end_row();
            ui.label("Metallic");
            changed |= ui
                .add(egui::Slider::new(&mut fabric.metallic, 0.0..=1.0))
                .changed();
            ui.end_row();
            // A woven fabric's look comes from its draft (below).
            if !woven {
                ui.label("Weave");
                changed |= ui
                    .add(egui::Slider::new(&mut fabric.weave_strength, 0.0..=1.0))
                    .changed();
                ui.end_row();
                ui.label("Wash / variation");
                changed |= ui
                    .add(egui::Slider::new(&mut fabric.wash, 0.0..=1.0))
                    .changed();
                ui.end_row();
                ui.label("Pattern scale");
                changed |= ui
                    .add(egui::Slider::new(&mut fabric.pattern_scale, 0.25..=4.0))
                    .changed();
                ui.end_row();
            }
            ui.label("Surface relief");
            changed |= ui
                .add(egui::Slider::new(&mut fabric.relief, 0.0..=2.0))
                .changed();
            ui.end_row();
            ui.label("Wear");
            look |= ui
                .add(egui::Slider::new(&mut fabric.wear, 0.0..=1.0))
                .on_hover_text(
                    "Fading along seams, hems and the ridges of folds, darker creases, pilling",
                )
                .changed();
            ui.end_row();
        });

        // --- woven from a draft ------------------------------------------------------------
        ui.add_space(8.0);
        let mut woven = fabric.weave.is_some();
        if ui
            .checkbox(&mut woven, "Woven from a draft")
            .on_hover_text("Build the fabric's look from its weave: the interlacing, the yarns and their colours")
            .changed()
        {
            fabric.weave = woven.then(|| {
                // Start plain, in the fabric's own colour.
                let mut weave = cad_core::Weave::library().remove(0).1;
                weave.yarns[0].color = fabric.base_color;
                weave.yarns[1].color = fabric.base_color.map(|c| c * 0.75);
                weave.yarns[1].name = "Shade".into();
                weave
            });
            cx.document.touch();
            return;
        }
        let mut look_changed = look;
        if let Some(weave) = &mut fabric.weave {
            egui::CollapsingHeader::new("Weave")
                .default_open(true)
                .show(ui, |ui| {
                    look_changed |= super::weave_editor::show(ui, weave, &mut self.weave);
                });
        }
        // --- image maps -----------------------------------------------------------------------
        ui.add_space(8.0);
        egui::CollapsingHeader::new("Image maps")
            .default_open(fabric.maps.is_some())
            .show(ui, |ui| {
                ui.weak(
                    "A scanned or downloaded fabric: colour, normal, roughness and height maps \
                     (ambientCG, Poly Haven, ShareTextures…) or a U3M material.",
                );
                let mut picked = None;
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Open maps or U3M…").clicked() {
                        picked = rfd::FileDialog::new()
                            .add_filter(
                                "Fabric maps",
                                &["png", "jpg", "jpeg", "u3m", "u3ma", "zip"],
                            )
                            .pick_file();
                    }
                    if ui.button("Open folder…").clicked() {
                        picked = rfd::FileDialog::new().pick_folder();
                    }
                    if fabric.maps.is_some() && ui.button("Remove maps").clicked() {
                        fabric.maps = None;
                        look_changed = true;
                    }
                });
                if let Some(path) = picked {
                    match io_cad::fabric_maps::open(&path) {
                        Ok(maps) => {
                            fabric.maps = Some(maps);
                            self.maps_error = None;
                            look_changed = true;
                        }
                        Err(error) => self.maps_error = Some(error.to_string()),
                    }
                }
                if let Some(error) = &self.maps_error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                if let Some(maps) = &mut fabric.maps {
                    let name = |p: &Option<std::path::PathBuf>| {
                        p.as_ref()
                            .and_then(|p| p.file_name())
                            .map_or("–".to_owned(), |n| n.to_string_lossy().into_owned())
                    };
                    super::property_grid(ui, "fabric maps", |ui| {
                        for (label, file) in [
                            ("Colour", Some(maps.color.clone())),
                            ("Normal", maps.normal.clone()),
                            ("Roughness", maps.roughness.clone()),
                            ("Height", maps.height.clone()),
                        ] {
                            ui.label(label);
                            ui.weak(name(&file));
                            ui.end_row();
                        }
                        ui.label("Swatch size");
                        ui.horizontal(|ui| {
                            let mut cm = maps.size_mm.map(|v| v / 10.0);
                            let mut edited = false;
                            for (k, c) in cm.iter_mut().enumerate() {
                                edited |= ui
                                    .add(
                                        egui::DragValue::new(c)
                                            .range(0.5..=500.0)
                                            .speed(0.2)
                                            .suffix(" cm"),
                                    )
                                    .on_hover_text("How much cloth one repeat of the images shows")
                                    .changed();
                                if k == 0 {
                                    ui.label("×");
                                }
                            }
                            if edited {
                                maps.size_mm = cm.map(|v| v * 10.0);
                                look_changed = true;
                            }
                        });
                        ui.end_row();
                        ui.label("Repeats");
                        look_changed |= ui
                            .checkbox(&mut maps.break_up_repeats, "break up")
                            .on_hover_text(
                                "Take each patch of cloth from another place of the images so \
                                 no repeat shows. Untick for checks, stripes and prints.",
                            )
                            .changed();
                        ui.end_row();
                        ui.label("Normal map");
                        look_changed |= ui
                            .checkbox(&mut maps.normal_y_up, "green up (OpenGL)")
                            .on_hover_text("Untick for DirectX normal maps (green down)")
                            .changed();
                        ui.end_row();
                    });
                }
            });

        ui.add_space(8.0);
        ui.strong("Physical properties");
        // How the cloth hangs, from a real one, keeping its look.
        ui.horizontal(|ui| {
            ui.label("Behaves like");
            egui::ComboBox::from_id_salt("fabric-physics-preset")
                .selected_text("Choose a cloth…")
                .height(480.0)
                .show_ui(ui, |ui| {
                    let mut choices: Vec<(String, cad_core::FabricPhysics)> =
                        cad_core::fabric_library::presets()
                            .into_iter()
                            .map(|f| (f.name, f.physics))
                            .collect();
                    choices.extend(cad_core::FabricPattern::ALL.into_iter().map(|p| {
                        (
                            format!("{} (generic)", p.label()),
                            cad_core::fabric_library::physics_for(p),
                        )
                    }));
                    for (name, hang) in choices {
                        let label = format!(
                            "{name} — {:.0} g/m² ({:.1} oz)",
                            hang.density,
                            hang.ounces()
                        );
                        if ui
                            .selectable_label(fabric.physics == hang, label)
                            .clicked()
                        {
                            fabric.physics = hang;
                            changed = true;
                        }
                    }
                });
        });
        let physics = &mut fabric.physics;
        property_grid(ui, "fabric physics", |ui| {
            ui.label("Density");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut physics.density)
                        .range(10.0..=2000.0)
                        .suffix(" g/m²"),
                )
                .on_hover_text("Weight of a square metre of the cloth. Denim is sold in ounces per square yard: 1 oz/yd² ≈ 34 g/m².")
                .changed();
            ui.weak(format!("{:.1} oz/yd²", physics.ounces()));
            ui.end_row();
            ui.label("Thickness");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut physics.thickness)
                        .range(0.05..=20.0)
                        .speed(0.01)
                        .suffix(" mm"),
                )
                .changed();
            ui.end_row();
            // What each slider means in real units, next to it.
            let readout = |physics: &cad_core::FabricPhysics, row: usize| match row {
                0 => stiffness(physics.weft_stiffness()),
                1 => stiffness(physics.warp_stiffness()),
                2 => format!("{:.0} N/m", physics.shear_stiffness()),
                _ => format!("{:.1e} N·m", physics.bending_rigidity()),
            };
            let hints = [
                "How hard the cloth resists being pulled across (weft). Knits and stretch wovens give here; woven cotton hardly does.",
                "How hard it resists being pulled along the grain (warp, down the garment). Woven cloth is stiffest here.",
                "How hard it resists skewing out of square. Woven cloth shears far more easily than it stretches; this lets it shape round the body.",
                "How hard it is to bend: silk folds in fine ripples, heavy denim in broad tubes. Thicker cloth bends harder.",
            ];
            let rows = [
                ("Stretch (weft)", physics.stretch_weft),
                ("Stretch (warp)", physics.stretch_warp),
                ("Shear", physics.shear),
                ("Bending", physics.bending),
            ];
            for (row, ((label, mut value), hint)) in rows.into_iter().zip(hints).enumerate() {
                ui.label(label).on_hover_text(hint);
                ui.horizontal(|ui| {
                    if ui
                        .add(egui::Slider::new(&mut value, 0.0..=1.0).show_value(false))
                        .on_hover_text(hint)
                        .changed()
                    {
                        changed = true;
                        match row {
                            0 => physics.stretch_weft = value,
                            1 => physics.stretch_warp = value,
                            2 => physics.shear = value,
                            _ => physics.bending = value,
                        }
                    }
                    ui.weak(readout(physics, row));
                });
                ui.end_row();
            }
        });

        if changed {
            cx.document.touch();
            cx.output.changes.push(DocumentChange::Fabric(id));
        } else if look_changed {
            // The weave is the look only: the drape is not disturbed.
            cx.document.touch();
        }
    }
}

fn preset(id: cad_core::FabricId, pattern: cad_core::FabricPattern) -> cad_core::Fabric {
    let mut fabric = cad_core::Fabric::new(
        id,
        pattern.label(),
        match pattern {
            cad_core::FabricPattern::Denim => [0.035, 0.10, 0.28],
            cad_core::FabricPattern::Leather => [0.16, 0.045, 0.025],
            cad_core::FabricPattern::Corduroy => [0.33, 0.12, 0.045],
            cad_core::FabricPattern::Wool => [0.28, 0.30, 0.34],
            cad_core::FabricPattern::Knit => [0.55, 0.12, 0.10],
            cad_core::FabricPattern::Satin => [0.40, 0.08, 0.18],
            cad_core::FabricPattern::Plain => [0.5; 3],
        },
    );
    fabric.pattern = pattern;
    fabric.weave_strength = if pattern == cad_core::FabricPattern::Leather {
        0.65
    } else {
        0.5
    };
    fabric.wash = if pattern == cad_core::FabricPattern::Denim {
        0.25
    } else {
        0.0
    };
    fabric.pattern_scale = match pattern {
        cad_core::FabricPattern::Denim => 1.0,
        cad_core::FabricPattern::Corduroy => 1.0,
        _ => 1.0,
    };
    fabric.relief = match pattern {
        cad_core::FabricPattern::Corduroy => 1.0,
        cad_core::FabricPattern::Denim => 0.35,
        _ => 0.0,
    };
    fabric.roughness = match pattern {
        cad_core::FabricPattern::Leather => 0.48,
        cad_core::FabricPattern::Satin => 0.24,
        _ => 0.82,
    };
    fabric.physics = cad_core::fabric_library::physics_for(pattern);
    fabric
}

/// A tensile stiffness, with how far 10 N pulling on a 10 cm wide strip
/// (a firm tug) stretches it.
fn stiffness(n_per_m: f32) -> String {
    let strain = 100.0 / n_per_m.max(1e-3) * 100.0;
    let force = if n_per_m >= 1_000.0 {
        format!("{:.1} kN/m", n_per_m / 1_000.0)
    } else {
        format!("{:.0} N/m", n_per_m)
    };
    format!("{force} · tug: {strain:.1} %")
}
