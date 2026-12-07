//! The pattern document: pieces, fabrics and the seams that sew them together.

use glam::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::drawing::Drawing;
use crate::geometry;
use crate::ids::{EdgeRef, FabricId, HandleRef, PieceId, SeamId};
use crate::lines::EdgeSpan;
use crate::material::Fabric;
use crate::params::{self, ApplyReport, Axis, FormulaError, Guide, Measured, Parameters, Stretch};
use crate::pattern::{
    Button, Buttonhole, ButtonholeRef, ControlPoint, Notch, NotchKind, Outline, PatternPiece,
    Segment,
};

/// Sews one run of edges to another: `a_count` edges starting at `a` to
/// `b_count` edges starting at `b`. Usually each side is one *line* of its
/// piece (see [`crate::lines`]), which may consist of several segments.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Seam {
    pub id: SeamId,
    /// First edge of side A.
    pub a: EdgeRef,
    /// First edge of side B.
    pub b: EdgeRef,
    /// When `true`, the start of side A meets the *end* of side B.
    pub reversed: bool,
    #[serde(default = "Seam::one")]
    pub a_count: u32,
    #[serde(default = "Seam::one")]
    pub b_count: u32,
    /// How it is sewn: the stitch and what of it shows.
    #[serde(default)]
    pub stitching: crate::stitch::Stitching,
    /// A zipper rather than a seam.
    #[serde(default)]
    pub zipper: Option<crate::stitch::Zipper>,
}

impl Seam {
    const fn one() -> u32 {
        1
    }

    pub fn a_span(&self) -> EdgeSpan {
        EdgeSpan {
            first: self.a.edge,
            count: self.a_count.max(1),
        }
    }

    pub fn b_span(&self) -> EdgeSpan {
        EdgeSpan {
            first: self.b.edge,
            count: self.b_count.max(1),
        }
    }

    /// Whether the seam sews `edge`, given the edge count of its piece.
    pub fn covers(&self, edge: EdgeRef, edge_count: u32) -> bool {
        (self.a.piece == edge.piece && self.a_span().contains(edge.edge, edge_count))
            || (self.b.piece == edge.piece && self.b_span().contains(edge.edge, edge_count))
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct PatternDocument {
    pieces: Vec<PatternPiece>,
    fabrics: Vec<Fabric>,
    seams: Vec<Seam>,
    next_id: u32,
    /// Bumped on every mutation; lets consumers detect staleness cheaply.
    revision: u64,
    /// Variables, guide lines and lengths held to formulas.
    #[serde(default, skip_serializing_if = "Parameters::is_empty")]
    parameters: Parameters,
    /// Lines drawn on the avatar, and the piece lines flattened from them.
    #[serde(default, skip_serializing_if = "Drawing::is_empty")]
    drawing: Drawing,
}

impl PatternDocument {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Marks the document as changed. Call after mutating through
    /// [`Self::piece_mut`] or [`Self::fabric_mut`].
    pub fn touch(&mut self) {
        self.revision += 1;
    }

    // --- drawing on the avatar ----------------------------------------------

    pub fn drawing(&self) -> &Drawing {
        &self.drawing
    }

    pub fn drawing_mut(&mut self) -> &mut Drawing {
        self.touch();
        &mut self.drawing
    }

    // --- parameters --------------------------------------------------------

    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }

    /// Call [`Self::apply_parameters`] after changing formulas.
    pub fn parameters_mut(&mut self) -> &mut Parameters {
        self.touch();
        &mut self.parameters
    }

    /// Puts every guide where its formula says, stretching the pieces they
    /// cross along, then gives every held line its length. `measurements`
    /// are the avatar's, in mm.
    pub fn apply_parameters(&mut self, measurements: &[Measured]) -> ApplyReport {
        let params = params::resolve(&self.parameters, measurements);
        let mut report = ApplyReport::default();
        for param in &params {
            if let Err(error) = &param.value {
                report.errors.push((param.name.clone(), error.clone()));
            }
        }
        let positions = params::guide_positions(&self.parameters, &params);
        let old = self.parameters.guides.clone();
        let new_at = |g: &Guide| match positions.get(&g.id) {
            Some(Ok(at)) => *at,
            _ => g.at,
        };
        for guide in &old {
            if let Some(Err(error)) = positions.get(&guide.id) {
                report
                    .errors
                    .push((format!("guide {}", guide.name), error.clone()));
            }
        }
        // The stretch along one axis for something reaching over
        // `[low, high]` the other way.
        let stretch = |axis: Axis, low: f32, high: f32| {
            Stretch::new(
                old.iter()
                    .filter(|g| g.axis == axis && g.reaches(low, high))
                    .map(|g| (g.at, new_at(g)))
                    .collect(),
            )
        };
        if old.iter().any(|g| (new_at(g) - g.at).abs() > 1e-3) {
            for piece in &mut self.pieces {
                let (low, high) = piece.outline.bounds();
                let ys = stretch(Axis::Horizontal, low.x, high.x);
                let xs = stretch(Axis::Vertical, low.y, high.y);
                if !ys.moves() && !xs.moves() {
                    continue;
                }
                let map = |p: Vec2| Vec2::new(xs.map(p.x), ys.map(p.y));
                piece.outline.map_points(map);
                piece.map_details(map);
                piece.grainline.origin = map(piece.grainline.origin);
                piece.uv.origin = map(piece.uv.origin);
                report.pieces.push(piece.id);
            }
            for guide in &mut self.parameters.guides {
                // A guide's ends follow the guides across it.
                let across = stretch(guide.axis.other(), guide.at, guide.at);
                guide.start = across.map(guide.start);
                guide.end = across.map(guide.end);
                guide.at = new_at(guide);
            }
            report.guides_moved = true;
        }
        let names = params::lookup(&params);
        for rule in &self.parameters.lengths {
            let Some(piece) = self.pieces.iter_mut().find(|p| p.id == rule.piece) else {
                continue;
            };
            if rule.edge >= piece.outline.edge_count() {
                continue;
            }
            match params::evaluate(&rule.formula, &names) {
                Ok(length) if length >= 1.0 => {
                    let span = piece.outline.line_span(rule.edge);
                    if (piece.outline.span_length(span) - length).abs() > 0.05
                        && piece.outline.set_span_length(span, length)
                        && !report.pieces.contains(&piece.id)
                    {
                        report.pieces.push(piece.id);
                    }
                }
                Ok(length) => report.errors.push((
                    format!("length of a line of {}", piece.name),
                    FormulaError(format!("{length:.1} mm is too short")),
                )),
                Err(error) => report
                    .errors
                    .push((format!("length of a line of {}", piece.name), error)),
            }
        }
        if report.changed() {
            self.touch();
        }
        report
    }

    // --- fabrics -----------------------------------------------------------

    pub fn add_fabric(&mut self, name: impl Into<String>, base_color: [f32; 3]) -> FabricId {
        let id = FabricId(self.alloc_id());
        self.fabrics.push(Fabric::new(id, name, base_color));
        self.touch();
        id
    }

    pub fn fabrics(&self) -> &[Fabric] {
        &self.fabrics
    }

    pub fn fabric(&self, id: FabricId) -> Option<&Fabric> {
        self.fabrics.iter().find(|f| f.id == id)
    }

    pub fn fabric_mut(&mut self, id: FabricId) -> Option<&mut Fabric> {
        self.fabrics.iter_mut().find(|f| f.id == id)
    }

    // --- pieces ------------------------------------------------------------

    pub fn add_piece(
        &mut self,
        name: impl Into<String>,
        outline: Outline,
        fabric: FabricId,
    ) -> PieceId {
        let id = PieceId(self.alloc_id());
        self.pieces
            .push(PatternPiece::new(id, name, outline, fabric));
        self.touch();
        id
    }

    /// Duplicates a piece beside its source, optionally mirrored left ↔
    /// right: the matching piece for the other side of the body, which is
    /// also placed on the other side of the body in 3D.
    pub fn duplicate_piece(&mut self, source_id: PieceId, mirrored: bool) -> Option<PieceId> {
        let mut copy = self.piece(source_id)?.clone();
        let new_id = PieceId(self.alloc_id());
        let (min, max) = copy.outline.bounds();
        let offset = Vec2::new((max.x - min.x).max(100.0) + 30.0, 0.0);
        if mirrored {
            copy.apply_transform(crate::transform::PieceTransform::FlipHorizontal);
            copy.placement.angle = -copy.placement.angle;
            copy.placement.part = copy.placement.part.mirrored();
        }
        copy.id = new_id;
        copy.mirrored_clone = None;
        copy.moves_independently = false;
        copy.name = if mirrored {
            format!("{} mirrored", copy.name)
        } else {
            format!("{} copy", copy.name)
        };
        copy.outline.translate(offset);
        copy.map_details(|p| p + offset);
        copy.grainline.origin += offset;
        copy.uv.origin += offset;
        copy.arrangement.anchor += offset;
        self.pieces.push(copy);
        self.touch();
        Some(new_id)
    }

    /// Creates a linked mirrored clone of `source_id`: changes made to either piece
    /// are automatically mirrored to the other.
    pub fn clone_piece_mirrored(&mut self, source_id: PieceId) -> Option<PieceId> {
        let source = self.piece(source_id)?.clone();
        let new_id = PieceId(self.alloc_id());
        let (min, max) = source.outline.bounds();
        let offset = Vec2::new((max.x - min.x).max(100.0) + 30.0, 0.0);

        let mut clone = source.clone();
        clone.id = new_id;
        clone.name = format!("{} (mirrored clone)", source.name);
        clone.mirrored_clone = Some(source_id);
        clone.moves_independently = false;
        clone.apply_transform(crate::transform::PieceTransform::FlipHorizontal);
        clone.placement = self.mirrored_placement(&source.placement);

        clone.outline.translate(offset);
        clone.map_details(|p| p + offset);
        clone.grainline.origin += offset;
        clone.uv.origin += offset;
        clone.arrangement.anchor += offset;

        // Set the clone link on the source piece as well.
        if let Some(src) = self.piece_mut(source_id) {
            src.mirrored_clone = Some(new_id);
            src.moves_independently = false;
        }

        self.pieces.push(clone);
        self.touch();
        Some(new_id)
    }

    /// Breaks the mirrored clone link on `id` (and on its partner piece, if present).
    pub fn unlink_mirrored_clone(&mut self, id: PieceId) -> bool {
        let Some(other_id) = self.piece(id).and_then(|p| p.mirrored_clone) else {
            return false;
        };
        for piece in [id, other_id] {
            if let Some(p) = self.piece_mut(piece) {
                p.mirrored_clone = None;
                p.moves_independently = false;
            }
        }
        self.touch();
        true
    }

    /// Whether `id` and its mirrored clone are placed on the body as each
    /// other's mirror image.
    pub fn mirrored_moves_linked(&self, id: PieceId) -> bool {
        self.piece(id)
            .is_some_and(|p| p.mirrored_clone.is_some() && !p.moves_independently)
    }

    /// Links or unlinks how `id` and its mirrored clone move on the body;
    /// their shapes stay linked either way. Linking again puts the partner
    /// opposite `id`.
    pub fn set_mirrored_moves_linked(&mut self, id: PieceId, linked: bool) -> bool {
        let Some(other_id) = self.piece(id).and_then(|p| p.mirrored_clone) else {
            return false;
        };
        if self.mirrored_moves_linked(id) == linked {
            return false;
        }
        for piece in [id, other_id] {
            if let Some(p) = self.piece_mut(piece) {
                p.moves_independently = !linked;
            }
        }
        if linked {
            self.sync_mirrored_placement(id);
        }
        self.touch();
        true
    }

    /// The placement of a mirrored clone on the other side of the body. A
    /// piece lying under another (a pocket bag under its front) lies under
    /// that piece's own mirrored clone, if it has one.
    fn mirrored_placement(&self, placement: &crate::pattern::Placement) -> crate::pattern::Placement {
        let mut mirrored = *placement;
        mirrored.angle = -placement.angle;
        mirrored.part = placement.part.mirrored();
        mirrored.under = placement
            .under
            .map(|host| self.piece(host).and_then(|p| p.mirrored_clone).unwrap_or(host));
        mirrored
    }

    /// If `source_id`'s mirrored clone moves with it, places the clone on
    /// the body as the mirror image of `source_id` (across the body's
    /// centre plane, x = 0). Its 2D layout position stays.
    pub fn sync_mirrored_placement(&mut self, source_id: PieceId) -> Option<PieceId> {
        if !self.mirrored_moves_linked(source_id) {
            return None;
        }
        let source = self.piece(source_id)?;
        let clone_id = source.mirrored_clone?;
        let placement = self.mirrored_placement(&source.placement);
        let (translation, rotation, curvature) = mirrored_arrangement(&source.arrangement);
        let clone = self.piece_mut(clone_id)?;
        clone.placement = placement;
        clone.arrangement.translation = translation;
        clone.arrangement.rotation = rotation;
        clone.arrangement.curvature = curvature;
        self.touch();
        Some(clone_id)
    }

    /// If `source_id` has a linked mirrored clone, updates the clone's geometry,
    /// outline, notches, seam allowance, etc. to be the horizontal mirror of `source_id`,
    /// keeping the clone at its current position in the 2D layout.
    pub fn sync_mirrored_clone(&mut self, source_id: PieceId) -> Option<PieceId> {
        let source = self.piece(source_id)?.clone();
        let clone_id = source.mirrored_clone?;
        let clone_idx = self.pieces.iter().position(|p| p.id == clone_id)?;
        let clone = &self.pieces[clone_idx];

        // Bounds centers
        let (src_lo, src_hi) = source.outline.bounds();
        let src_centre = (src_lo + src_hi) * 0.5;
        let (cln_lo, cln_hi) = clone.outline.bounds();
        let cln_centre = (cln_lo + cln_hi) * 0.5;

        // Create mirrored copy of source
        let mut mirrored = source.clone();
        mirrored.id = clone_id;
        mirrored.name = clone.name.clone();
        mirrored.mirrored_clone = Some(source_id);
        mirrored.moves_independently = source.moves_independently;
        mirrored.placement = self.mirrored_placement(&source.placement);
        mirrored.layer = source.layer;
        mirrored.fabric = source.fabric;

        // Flip horizontally about src_centre
        mirrored.apply_transform(crate::transform::PieceTransform::FlipHorizontal);

        // Translate from src_centre to cln_centre so it stays in its 2D position
        let delta = cln_centre - src_centre;
        mirrored.outline.translate(delta);
        mirrored.map_details(|p| p + delta);
        mirrored.grainline.origin += delta;
        mirrored.uv.origin += delta;
        mirrored.arrangement.anchor += delta;
        let (translation, rotation, curvature) = mirrored_arrangement(&source.arrangement);
        mirrored.arrangement.translation = translation;
        mirrored.arrangement.rotation = rotation;
        mirrored.arrangement.curvature = curvature;
        if source.moves_independently {
            // Only the shape follows: the clone stays where it was put on
            // the body.
            let clone = &self.pieces[clone_idx];
            mirrored.placement = clone.placement;
            mirrored.arrangement = clone.arrangement;
        }

        self.pieces[clone_idx] = mirrored;
        self.touch();
        Some(clone_id)
    }

    /// Checks if any piece with a mirrored clone changed compared to `before`,
    /// and synchronizes its partner.
    pub fn sync_all_mirrored_clones_against(&mut self, before: &PatternDocument) {
        let mut to_sync = Vec::new();
        for piece in &self.pieces {
            if let Some(partner_id) = piece.mirrored_clone {
                if let Some(before_piece) = before.piece(piece.id) {
                    if before_piece != piece {
                        to_sync.push((piece.id, partner_id));
                    }
                }
            }
        }
        for (src, _partner) in to_sync {
            self.sync_mirrored_clone(src);
        }
    }

    /// Moves a piece in the 2D layout; its 3D placement stays.
    pub fn move_piece(&mut self, id: PieceId, delta: Vec2) -> bool {
        let Some(piece) = self.piece_mut(id) else {
            return false;
        };
        piece.outline.translate(delta);
        piece.map_details(|p| p + delta);
        piece.grainline.origin += delta;
        piece.uv.origin += delta;
        piece.arrangement.anchor += delta;
        self.touch();
        true
    }

    /// Lays the pieces out in rows without overlaps, `gap` mm apart, in
    /// their order around the body (right back, right front, left front,
    /// left back), so that matching pieces end up next to each other.
    pub fn tidy_layout(&mut self, gap: f32) {
        let mut order: Vec<(f32, usize)> = self
            .pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.placement.angle, i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let boxes: Vec<(Vec2, Vec2)> = self.pieces.iter().map(|p| p.outline.bounds()).collect();
        let area: f32 = boxes
            .iter()
            .map(|(lo, hi)| (hi.x - lo.x + gap) * (hi.y - lo.y + gap))
            .sum();
        let widest = boxes.iter().map(|(lo, hi)| hi.x - lo.x).fold(0.0, f32::max);
        // Rows about twice as wide as the layout is tall.
        let row_width = (area * 2.0).sqrt().max(widest);
        let (mut x, mut top, mut row_height) = (0.0f32, 0.0f32, 0.0f32);
        let mut moves = Vec::new();
        for &(_, index) in &order {
            let (lo, hi) = boxes[index];
            let size = hi - lo;
            if x > 0.0 && x + size.x > row_width {
                x = 0.0;
                top -= row_height + gap;
                row_height = 0.0;
            }
            // Top-left corner of the piece's bounds goes to (x, top).
            moves.push((self.pieces[index].id, Vec2::new(x - lo.x, top - hi.y)));
            x += size.x + gap;
            row_height = row_height.max(size.y);
        }
        for (id, delta) in moves {
            self.move_piece(id, delta);
        }
    }

    /// Removes a piece and every seam attached to it.
    pub fn remove_piece(&mut self, id: PieceId) -> Option<PatternPiece> {
        let index = self.pieces.iter().position(|p| p.id == id)?;
        self.seams.retain(|s| s.a.piece != id && s.b.piece != id);
        self.parameters.lengths.retain(|rule| rule.piece != id);
        self.drawing.flat_edges.retain(|e| e.piece != id);
        for button in self.pieces.iter_mut().flat_map(|p| &mut p.buttons) {
            if button.fastened_to.is_some_and(|hole| hole.piece == id) {
                button.fastened_to = None;
            }
        }
        for p in &mut self.pieces {
            if p.mirrored_clone == Some(id) {
                p.mirrored_clone = None;
            }
        }
        self.touch();
        Some(self.pieces.remove(index))
    }

    // --- buttons -----------------------------------------------------------

    /// The buttonhole `hole` points at, if it still exists.
    pub fn buttonhole(&self, hole: ButtonholeRef) -> Option<&Buttonhole> {
        self.piece(hole.piece)?.buttonholes.get(hole.index as usize)
    }

    /// Removes a buttonhole. Buttons done up through it come undone, and
    /// references to the piece's later buttonholes move down by one.
    pub fn remove_buttonhole(&mut self, piece: PieceId, index: usize) -> Option<Buttonhole> {
        let hole = {
            let holes = &mut self.piece_mut(piece)?.buttonholes;
            (index < holes.len()).then(|| holes.remove(index))?
        };
        for button in self.pieces.iter_mut().flat_map(|p| &mut p.buttons) {
            match &mut button.fastened_to {
                Some(r) if r.piece == piece && r.index as usize == index => {
                    button.fastened_to = None
                }
                Some(r) if r.piece == piece && r.index as usize > index => r.index -= 1,
                _ => {}
            }
        }
        self.touch();
        Some(hole)
    }

    /// Every button that is done up, with its buttonhole:
    /// `(button piece, button, hole piece, hole)`.
    pub fn fastenings(
        &self,
    ) -> impl Iterator<Item = (PieceId, &Button, PieceId, &Buttonhole)> + '_ {
        self.pieces.iter().flat_map(move |piece| {
            piece.buttons.iter().filter_map(move |button| {
                let target = button.fastened_to?;
                Some((piece.id, button, target.piece, self.buttonhole(target)?))
            })
        })
    }

    /// Does up the open buttons, judged by where the pieces sit around the
    /// avatar. Each piece's open buttons go to the one other piece whose
    /// free buttonholes lie closest to them (at most `reach` metres away
    /// on average), and are paired with its holes in order along the
    /// button row, top button to top hole: nearest-first pairing would
    /// cross pairs or reach for a hole on the wrong side as soon as two
    /// rows are a little offset. Returns how many buttons were fastened.
    pub fn fasten_buttons(&mut self, reach: f32) -> usize {
        let mut taken: Vec<ButtonholeRef> = self
            .pieces
            .iter()
            .flat_map(|p| &p.buttons)
            .filter_map(|b| b.fastened_to)
            .collect();
        let mut fastened = 0;
        for piece_index in 0..self.pieces.len() {
            let piece = &self.pieces[piece_index];
            let open: Vec<(usize, Vec3)> = piece
                .buttons
                .iter()
                .enumerate()
                .filter(|(_, b)| !b.fastened_to.is_some_and(|r| self.buttonhole(r).is_some()))
                .map(|(i, b)| (i, piece.arrangement.place(b.position)))
                .collect();
            if open.is_empty() {
                continue;
            }
            // Free holes per other piece.
            let mut best: Option<(f32, Vec<(usize, ButtonholeRef)>)> = None;
            for other in self.pieces.iter().filter(|o| o.id != piece.id) {
                let holes: Vec<(ButtonholeRef, Vec3)> = other
                    .buttonholes
                    .iter()
                    .enumerate()
                    .map(|(index, hole)| {
                        (
                            ButtonholeRef {
                                piece: other.id,
                                index: index as u32,
                            },
                            other.arrangement.place(hole.position),
                        )
                    })
                    .filter(|(r, _)| !taken.contains(r))
                    .collect();
                if holes.is_empty() {
                    continue;
                }
                let pairs = pair_along_rows(&open, &holes);
                let mean = pairs
                    .iter()
                    .map(|&(b, h)| open[b].1.distance(holes[h].1))
                    .sum::<f32>()
                    / pairs.len().max(1) as f32;
                if mean <= reach && best.as_ref().is_none_or(|(d, _)| mean < *d) {
                    best = Some((
                        mean,
                        pairs
                            .into_iter()
                            .map(|(b, h)| (open[b].0, holes[h].0))
                            .collect(),
                    ));
                }
            }
            if let Some((_, pairs)) = best {
                for (button, hole) in pairs {
                    self.pieces[piece_index].buttons[button].fastened_to = Some(hole);
                    taken.push(hole);
                    fastened += 1;
                }
            }
        }
        if fastened > 0 {
            self.touch();
        }
        fastened
    }

    /// Undoes every button. Returns how many were done up.
    pub fn unfasten_buttons(&mut self) -> usize {
        let mut count = 0;
        for button in self.pieces.iter_mut().flat_map(|p| &mut p.buttons) {
            count += usize::from(button.fastened_to.take().is_some());
        }
        if count > 0 {
            self.touch();
        }
        count
    }

    pub fn pieces(&self) -> &[PatternPiece] {
        &self.pieces
    }

    pub fn piece(&self, id: PieceId) -> Option<&PatternPiece> {
        self.pieces.iter().find(|p| p.id == id)
    }

    /// Unfolds a piece cut "on the fold": mirrors it about its straight
    /// line through `edge`, so the half becomes the whole piece. Seams,
    /// seam allowances and notches stay on the kept half; the mirrored half
    /// gets the same allowances and notches. Seams on the fold go.
    pub fn unfold_piece(&mut self, piece: PieceId, edge: u32) -> bool {
        let Some(p) = self.piece_mut(piece) else {
            return false;
        };
        let n = p.outline.edge_count();
        let fold = p.outline.line_span(edge);
        let Some(whole) = p.outline.unfolded(fold) else {
            return false;
        };
        let k = n - fold.count;
        // Old edge → its number in the kept half, if kept.
        let kept = |e: u32| {
            let i = (e + n - (fold.first + fold.count) % n) % n;
            (i < k).then_some(i)
        };
        let mirrored = |i: u32| 2 * k - 1 - i;
        let widths = std::mem::take(&mut p.seam_allowance.per_edge);
        for (e, width) in widths {
            if let Some(i) = kept(e) {
                p.seam_allowance.per_edge.insert(i, width);
                p.seam_allowance.per_edge.insert(mirrored(i), width);
            }
        }
        let notches = std::mem::take(&mut p.notches);
        for notch in notches {
            if let Some(i) = kept(notch.edge) {
                p.notches.push(Notch { edge: i, ..notch });
                p.notches.push(Notch {
                    edge: mirrored(i),
                    t: 1.0 - notch.t,
                    ..notch
                });
            }
        }
        p.outline = whole;
        let (lo, hi) = p.outline.bounds();
        p.grainline.origin = (lo + hi) * 0.5;
        // Its lines are new: lengths held before do not apply.
        self.parameters.lengths.retain(|rule| rule.piece != piece);
        self.drawing.flat_edges.retain(|e| e.piece != piece);
        self.seams.retain_mut(|seam| {
            for (side, count) in [
                (&mut seam.a, &mut seam.a_count),
                (&mut seam.b, &mut seam.b_count),
            ] {
                if side.piece != piece {
                    continue;
                }
                match kept(side.edge) {
                    Some(i) if i + (*count).max(1) <= k => side.edge = i,
                    _ => return false,
                }
            }
            true
        });
        self.touch();
        true
    }

    /// Adds a turn point on `edge` of `piece` at curve parameter `t`,
    /// splitting the line there into two. Seams, seam allowances and
    /// notches keep pointing at the same places. Returns the new anchor.
    pub fn insert_point(&mut self, piece: PieceId, edge: u32, t: f32) -> Option<u32> {
        let p = self.piece_mut(piece)?;
        let n = p.outline.edge_count();
        if edge >= n {
            return None;
        }
        // On an existing point: make it a turn point.
        if !(0.001..=0.999).contains(&t) {
            let anchor = if t < 0.5 { edge } else { (edge + 1) % n };
            if !p
                .outline
                .set_point_kind(anchor, crate::pattern::PointKind::Corner)
            {
                return None;
            }
            self.touch();
            return Some(anchor);
        }
        if !p.outline.split_edge(edge, t) {
            return None;
        }
        // Edges after the split move up by one; the split edge's halves
        // keep its settings.
        let shift = |e: u32| if e > edge { e + 1 } else { e };
        let widths = std::mem::take(&mut p.seam_allowance.per_edge);
        for (e, width) in widths {
            p.seam_allowance.per_edge.insert(shift(e), width);
            if e == edge {
                p.seam_allowance.per_edge.insert(edge + 1, width);
            }
        }
        for notch in &mut p.notches {
            if notch.edge == edge {
                if notch.t < t {
                    notch.t /= t;
                } else {
                    notch.edge = edge + 1;
                    notch.t = (notch.t - t) / (1.0 - t);
                }
            } else {
                notch.edge = shift(notch.edge);
            }
        }
        for seam in &mut self.seams {
            for (side, count) in [
                (&mut seam.a, &mut seam.a_count),
                (&mut seam.b, &mut seam.b_count),
            ] {
                if side.piece != piece {
                    continue;
                }
                let span = EdgeSpan {
                    first: side.edge,
                    count: (*count).max(1),
                };
                if span.contains(edge, n) {
                    *count = (*count).max(1) + 1;
                }
                side.edge = shift(side.edge);
            }
        }
        if let Some(p) = self.piece_mut(piece) {
            for stitched in &mut p.edge_stitches {
                if stitched.span.contains(edge, n) {
                    stitched.span.count += 1;
                }
                stitched.span.first = shift(stitched.span.first);
            }
        }
        for rule in &mut self.parameters.lengths {
            if rule.piece == piece {
                rule.edge = shift(rule.edge);
            }
        }
        for flat in &mut self.drawing.flat_edges {
            if flat.piece == piece {
                flat.edge = shift(flat.edge);
            }
        }
        self.touch();
        Some(edge + 1)
    }

    /// Splits `edge` at the three fractions `ts` (ascending, along the
    /// edge): returns the anchors of the three new points.
    fn insert_three(&mut self, piece: PieceId, edge: u32, ts: [f32; 3]) -> Option<[u32; 3]> {
        let [t0, t1, t2] = ts;
        if !(0.0 < t0 && t0 < t1 && t1 < t2 && t2 < 1.0) {
            return None;
        }
        let a = self.insert_point(piece, edge, t0)?;
        // What is left of the edge now runs from t0 to 1.
        let b = self.insert_point(piece, a, (t1 - t0) / (1.0 - t0))?;
        let c = self.insert_point(piece, b, (t2 - t1) / (1.0 - t1))?;
        Some([a, b, c])
    }

    /// Where `edge` of `piece` is at fraction `t`, and the direction into
    /// the piece there.
    fn edge_frame(&self, piece: PieceId, edge: u32, t: f32) -> Option<(Vec2, Vec2, f32)> {
        use crate::geometry::Curve;
        let p = self.piece(piece)?;
        let curve = p.outline.curve(edge);
        let at = curve.eval(t);
        let tangent =
            (curve.eval((t + 0.01).min(1.0)) - curve.eval((t - 0.01).max(0.0))).normalize_or_zero();
        let inward = tangent.perp() * if p.outline.is_ccw() { 1.0 } else { -1.0 };
        Some((at, inward, curve.length(0.2)))
    }

    /// Cuts a dart into `piece` at fraction `t` of `edge`: `width` mm wide
    /// at the edge, its point `length` mm in, and sews its legs together.
    /// Returns the dart's seam.
    pub fn add_dart(
        &mut self,
        piece: PieceId,
        edge: u32,
        t: f32,
        width: f32,
        length: f32,
    ) -> Option<SeamId> {
        self.add_dart_points(piece, edge, t, width, length)
            .map(|(id, _)| id)
    }

    /// [`Self::add_dart`], also returning the dart's two ends on the line
    /// and its point.
    pub fn add_dart_points(
        &mut self,
        piece: PieceId,
        edge: u32,
        t: f32,
        width: f32,
        length: f32,
    ) -> Option<(SeamId, [Vec2; 3])> {
        let (centre, inward, edge_length) = self.edge_frame(piece, edge, t)?;
        let half = 0.5 * width / edge_length.max(1e-3);
        let [l1, apex, _l2] = self.insert_three(piece, edge, [t - half, t, t + half])?;
        let p = self.piece_mut(piece)?;
        let tip = centre + inward * length;
        p.outline
            .set_handle_position(crate::ids::HandleKind::Anchor(apex), tip);
        for e in [l1, apex] {
            p.outline.set_segment(e, Segment::Line);
        }
        // Leg one runs in to the point, leg two back out: their outer ends
        // meet, and so do their ends at the point.
        let id = self.add_seam_spans(
            (piece, EdgeSpan::single(l1)),
            (piece, EdgeSpan::single(apex)),
            true,
        );
        self.touch();
        let p = self.piece(piece)?;
        let point = |i: u32| p.outline.points()[i as usize].position;
        Some((id, [point(l1), tip, point(_l2)]))
    }

    /// The anchor of `piece` at `position` (within half a millimetre).
    pub fn anchor_at(&self, piece: PieceId, position: Vec2) -> Option<u32> {
        let p = self.piece(piece)?;
        p.outline
            .points()
            .iter()
            .position(|q| q.position.distance(position) < 0.5)
            .map(|i| i as u32)
    }

    /// The run of edges of `piece` between the anchors at `from` and `to`,
    /// the shorter way round, and whether it runs from `from` to `to`.
    pub fn span_between(&self, piece: PieceId, from: Vec2, to: Vec2) -> Option<(EdgeSpan, bool)> {
        let n = self.piece(piece)?.outline.edge_count();
        let (a, b) = (self.anchor_at(piece, from)?, self.anchor_at(piece, to)?);
        let forward = (b + n - a) % n;
        let backward = (a + n - b) % n;
        if forward == 0 {
            return None;
        }
        Some(if forward <= backward {
            (
                EdgeSpan {
                    first: a,
                    count: forward,
                },
                true,
            )
        } else {
            (
                EdgeSpan {
                    first: b,
                    count: backward,
                },
                false,
            )
        })
    }

    /// Sews the line of `a` (from its first point to its second) to the line
    /// of `b`, the first points meeting.
    pub fn sew_between(
        &mut self,
        a: (PieceId, Vec2, Vec2),
        b: (PieceId, Vec2, Vec2),
        stitching: crate::stitch::Stitching,
    ) -> Option<SeamId> {
        let (span_a, forward_a) = self.span_between(a.0, a.1, a.2)?;
        let (span_b, forward_b) = self.span_between(b.0, b.1, b.2)?;
        let id = self.add_seam_spans((a.0, span_a), (b.0, span_b), forward_a != forward_b);
        self.set_seam_stitching(id, stitching);
        Some(id)
    }

    /// Lays a knife pleat into `piece` at fraction `t` of `edge`: `intake`
    /// mm of cloth folded away, tacked at the edge, pressed along fold
    /// lines `length` mm long. Returns the tacking seam.
    pub fn add_pleat(
        &mut self,
        piece: PieceId,
        edge: u32,
        t: f32,
        intake: f32,
        length: f32,
    ) -> Option<SeamId> {
        self.add_pleat_points(piece, edge, t, intake, length)
            .map(|(id, _)| id)
    }

    /// [`Self::add_pleat`], also returning the pleat's three points on the
    /// line, in the line's order.
    pub fn add_pleat_points(
        &mut self,
        piece: PieceId,
        edge: u32,
        t: f32,
        intake: f32,
        length: f32,
    ) -> Option<(SeamId, [Vec2; 3])> {
        let (_, inward, edge_length) = self.edge_frame(piece, edge, t)?;
        let half = 0.5 * intake / edge_length.max(1e-3);
        let [a, m, b] = self.insert_three(piece, edge, [t - half, t, t + half])?;
        let p = self.piece_mut(piece)?;
        let point = |i: u32| p.outline.points()[i as usize].position;
        let (pa, pm, pb) = (point(a), point(m), point(b));
        for e in [a, m] {
            p.outline.set_segment(e, Segment::Line);
        }
        // The cloth from a to b is folded in half (at m) and laid under:
        // turned under at a, and back at m.
        for (start, angle) in [(pa, 140.0), (pm, -140.0)] {
            p.folds.push(crate::pattern::FoldLine {
                a: start,
                b: start + inward * length,
                angle,
            });
        }
        // Tacked at the edge: a's side of the pleat sewn to b's.
        let id = self.add_seam_spans(
            (piece, EdgeSpan::single(a)),
            (piece, EdgeSpan::single(m)),
            true,
        );
        self.touch();
        Some((id, [pa, pm, pb]))
    }

    pub fn piece_mut(&mut self, id: PieceId) -> Option<&mut PatternPiece> {
        self.pieces.iter_mut().find(|p| p.id == id)
    }

    // --- seams -------------------------------------------------------------

    pub fn add_seam(&mut self, a: EdgeRef, b: EdgeRef, reversed: bool) -> SeamId {
        let id = SeamId(self.alloc_id());
        self.seams.push(Seam {
            id,
            a,
            b,
            reversed,
            a_count: 1,
            b_count: 1,
            stitching: Default::default(),
            zipper: None,
        });
        self.touch();
        id
    }

    pub(crate) fn seams_mut(&mut self) -> &mut [Seam] {
        &mut self.seams
    }

    pub fn seams(&self) -> &[Seam] {
        &self.seams
    }

    /// Sews a run of edges on one piece to a run on another (or the same)
    /// piece.
    pub fn add_seam_spans(
        &mut self,
        a: (PieceId, EdgeSpan),
        b: (PieceId, EdgeSpan),
        reversed: bool,
    ) -> SeamId {
        let id = SeamId(self.alloc_id());
        self.seams.push(Seam {
            id,
            a: EdgeRef::new(a.0, a.1.first),
            b: EdgeRef::new(b.0, b.1.first),
            reversed,
            a_count: a.1.count.max(1),
            b_count: b.1.count.max(1),
            stitching: Default::default(),
            zipper: None,
        });
        self.touch();
        id
    }

    /// Sews the seam with another stitch.
    pub fn set_seam_stitching(&mut self, id: SeamId, stitching: crate::stitch::Stitching) -> bool {
        let Some(seam) = self.seams.iter_mut().find(|s| s.id == id) else {
            return false;
        };
        seam.stitching = stitching;
        self.touch();
        true
    }

    /// Makes a seam a zipper (or a plain seam again with `None`).
    pub fn set_seam_zipper(&mut self, id: SeamId, zipper: Option<crate::stitch::Zipper>) -> bool {
        let Some(seam) = self.seams.iter_mut().find(|s| s.id == id) else {
            return false;
        };
        seam.zipper = zipper;
        self.touch();
        true
    }

    /// Stitches a free edge of a piece on its own (`None`: unpicks it).
    pub fn set_edge_stitching(
        &mut self,
        piece: PieceId,
        span: EdgeSpan,
        stitching: Option<crate::stitch::Stitching>,
    ) -> bool {
        let Some(p) = self.piece_mut(piece) else {
            return false;
        };
        p.edge_stitches.retain(|e| e.span.first != span.first);
        if let Some(stitching) = stitching.filter(crate::stitch::Stitching::visible) {
            p.edge_stitches
                .push(crate::stitch::EdgeStitching { span, stitching });
        }
        self.touch();
        true
    }

    pub fn remove_seam(&mut self, id: SeamId) -> Option<Seam> {
        let index = self.seams.iter().position(|s| s.id == id)?;
        self.touch();
        Some(self.seams.remove(index))
    }

    /// Turns a seam around: the start of side A then meets the other end
    /// of side B.
    pub fn flip_seam(&mut self, id: SeamId) -> bool {
        let Some(seam) = self.seams.iter_mut().find(|s| s.id == id) else {
            return false;
        };
        seam.reversed = !seam.reversed;
        self.touch();
        true
    }

    /// The seam an edge takes part in, if any.
    pub fn seam_of(&self, edge: EdgeRef) -> Option<&Seam> {
        let count = self.piece(edge.piece)?.outline.edge_count();
        self.seams.iter().find(|s| s.covers(edge, count))
    }

    // --- layers ------------------------------------------------------------

    /// The highest garment layer in use (0 for an empty document).
    pub fn top_layer(&self) -> u32 {
        self.pieces.iter().map(|p| p.layer).max().unwrap_or(0)
    }

    /// Copies every piece of the top layer, with its seams, into a new
    /// layer above it: a garment worn over the first. The copies are
    /// scaled by `ease` about their centres (an outer garment needs room)
    /// and moved `offset` millimetres on the 2D canvas. Returns the new
    /// pieces.
    pub fn add_layer_copy(&mut self, ease: f32, offset: Vec2) -> Vec<PieceId> {
        let layer = self.top_layer();
        let sources: Vec<PatternPiece> = self
            .pieces
            .iter()
            .filter(|p| p.layer == layer)
            .cloned()
            .collect();
        let mut copies: Vec<(PieceId, PieceId)> = Vec::new();
        for source in &sources {
            let mut piece = source.clone();
            piece.id = PieceId(self.alloc_id());
            piece.name = format!("{} (layer {})", source.name, layer + 1);
            piece.layer = layer + 1;
            let (lo, hi) = piece.outline.bounds();
            let centre = (lo + hi) * 0.5;
            piece.outline.scale_about(centre, ease);
            piece.grainline.length *= ease;
            piece.outline.translate(offset);
            piece.map_details(|p| centre + (p - centre) * ease + offset);
            piece.grainline.origin = centre + (piece.grainline.origin - centre) * ease + offset;
            piece.arrangement.anchor += offset;
            copies.push((source.id, piece.id));
            self.pieces.push(piece);
        }
        let copy_of = |id: PieceId| {
            copies
                .iter()
                .find(|(from, _)| *from == id)
                .map(|(_, to)| *to)
        };
        let seams: Vec<Seam> = self.seams.clone();
        for seam in seams {
            if let (Some(a), Some(b)) = (copy_of(seam.a.piece), copy_of(seam.b.piece)) {
                self.add_seam(
                    EdgeRef::new(a, seam.a.edge),
                    EdgeRef::new(b, seam.b.edge),
                    seam.reversed,
                );
            }
        }
        self.touch();
        copies.into_iter().map(|(_, to)| to).collect()
    }

    // --- picking -----------------------------------------------------------

    pub fn handle_position(&self, handle: HandleRef) -> Option<Vec2> {
        self.piece(handle.piece)?
            .outline
            .handle_position(handle.kind)
    }

    /// Closest handle within `radius` (mm) of `pos`. Later pieces draw on top,
    /// so they win ties.
    pub fn pick_handle(&self, pos: Vec2, radius: f32) -> Option<HandleRef> {
        let mut best: Option<(f32, HandleRef)> = None;
        for piece in &self.pieces {
            for (kind, p) in piece.outline.handles() {
                let d = p.distance(pos);
                if d <= radius && best.is_none_or(|(bd, _)| d <= bd) {
                    best = Some((
                        d,
                        HandleRef {
                            piece: piece.id,
                            kind,
                        },
                    ));
                }
            }
        }
        best.map(|(_, h)| h)
    }

    /// Closest edge within `radius` (mm) of `pos`.
    pub fn pick_edge(&self, pos: Vec2, radius: f32) -> Option<EdgeRef> {
        let mut best: Option<(f32, EdgeRef)> = None;
        for piece in &self.pieces {
            let flat = piece.outline.flatten(0.5);
            let n = flat.points.len();
            for k in 0..n {
                let d =
                    geometry::distance_to_segment(pos, flat.points[k], flat.points[(k + 1) % n]);
                if d <= radius && best.is_none_or(|(bd, _)| d < bd) {
                    best = Some((d, EdgeRef::new(piece.id, flat.edge_of[k])));
                }
            }
        }
        best.map(|(_, e)| e)
    }

    /// Topmost piece whose interior contains `pos`.
    pub fn pick_piece(&self, pos: Vec2) -> Option<PieceId> {
        self.pieces
            .iter()
            .rev()
            .find(|p| p.contains(pos))
            .map(|p| p.id)
    }

    // --- sample content ----------------------------------------------------

    /// A sleeveless top (front + back, four seams) used as start-up content.
    pub fn demo_top() -> Self {
        let mut doc = Self::new();
        let jersey = doc.add_fabric("Cotton jersey", [0.80, 0.22, 0.20]);
        let lining = doc.add_fabric("Linen", [0.78, 0.74, 0.64]);

        // Edge indices, counter-clockwise from the hem:
        // 0 hem, 1 right side, 2 right armhole, 3 right shoulder,
        // 4 neckline, 5 left shoulder, 6 left armhole, 7 left side.
        let bodice = |centre_x: f32, neck_drop: f32| -> Outline {
            let p = |x: f32, y: f32| ControlPoint::corner(centre_x + x, y);
            let v = |x: f32, y: f32| Vec2::new(centre_x + x, y);
            Outline::new(
                vec![
                    p(-250.0, 0.0),
                    p(250.0, 0.0),
                    p(250.0, 420.0),
                    p(190.0, 630.0),
                    p(90.0, 660.0),
                    p(-90.0, 660.0),
                    p(-190.0, 630.0),
                    p(-250.0, 420.0),
                ],
                vec![
                    Segment::Line,
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(185.0, 440.0),
                        ctrl2: v(170.0, 540.0),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(70.0, 660.0 - neck_drop),
                        ctrl2: v(-70.0, 660.0 - neck_drop),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(-170.0, 540.0),
                        ctrl2: v(-185.0, 440.0),
                    },
                    Segment::Line,
                ],
            )
        };

        let front = doc.add_piece("Front", bodice(-320.0, 130.0), jersey);
        let back = doc.add_piece("Back", bodice(320.0, 40.0), lining);

        // Arrange the pieces around the avatar's torso. The back is turned
        // around the vertical axis so both pieces face outwards. They start
        // a little high: sewing pulls matching edges together in straight
        // lines, and the shoulder seams must clear the top of the shoulders
        // rather than pass through them. Gravity then settles the garment.
        let chest = Vec3::new(0.0, 1.15, 0.0);
        if let Some(p) = doc.piece_mut(front) {
            p.arrangement.translation = chest + Vec3::new(0.0, 0.0, 0.22);
            p.notches.push(Notch {
                edge: 0,
                t: 0.5,
                kind: NotchKind::Slit,
                depth: 6.0,
            });
            p.notches.push(Notch {
                edge: 2,
                t: 0.5,
                kind: NotchKind::V,
                depth: 6.0,
            });
            p.notches.push(Notch {
                edge: 6,
                t: 0.5,
                kind: NotchKind::V,
                depth: 6.0,
            });
            p.seam_allowance.per_edge.insert(0, 25.0); // hem
        }
        if let Some(p) = doc.piece_mut(back) {
            p.arrangement.translation = chest + Vec3::new(0.0, 0.0, -0.22);
            p.arrangement.rotation = Quat::from_rotation_y(std::f32::consts::PI);
            p.placement.angle = 180.0;
            p.notches.push(Notch {
                edge: 0,
                t: 0.5,
                kind: NotchKind::Slit,
                depth: 6.0,
            });
            p.seam_allowance.per_edge.insert(0, 25.0);
        }

        // Turning the back around mirrors it, so its left edges meet the
        // front's right edges and run in the opposite direction.
        let e = EdgeRef::new;
        doc.add_seam(e(front, 1), e(back, 7), true); // right side
        doc.add_seam(e(front, 7), e(back, 1), true); // left side
        doc.add_seam(e(front, 3), e(back, 5), true); // right shoulder
        doc.add_seam(e(front, 5), e(back, 3), true); // left shoulder
        doc
    }

    /// A V-neck waistcoat that buttons down the centre front: two front
    /// halves, a back, five buttons done up through five buttonholes.
    pub fn demo_waistcoat() -> Self {
        use crate::pattern::{ButtonFinish, ButtonStyle};

        let mut doc = Self::new();
        let wool = doc.add_fabric("Wool suiting", [0.035, 0.045, 0.075]);
        let lining = doc.add_fabric("Satin lining", [0.30, 0.05, 0.06]);
        // A firm, fairly thick woven wool, and a thin, light, slippery lining.
        if let Some(fabric) = doc.fabric_mut(wool) {
            fabric.physics = crate::material::FabricPhysics {
                density: 290.0,
                stretch_weft: 0.72,
                stretch_warp: 0.78,
                shear: 0.45,
                bending: 0.42,
                thickness: 1.3,
            };
            fabric.roughness = 0.85;
        }
        if let Some(fabric) = doc.fabric_mut(lining) {
            fabric.physics = crate::material::FabricPhysics {
                density: 85.0,
                stretch_weft: 0.7,
                stretch_warp: 0.75,
                shear: 0.35,
                bending: 0.1,
                thickness: 0.25,
            };
            fabric.roughness = 0.3;
        }

        /// Overlap past the centre front that carries the buttons.
        const STAND: f32 = 20.0;
        // Left front (the wearer's left, world +X): centre front at x = 0
        // of its own coordinates, the side at x = 250. Edges: 0 hem, 1 side,
        // 2 armhole, 3 shoulder, 4 V-neck, 5 front edge.
        let left_front = |ox: f32| -> Outline {
            let p = |x: f32, y: f32| ControlPoint::corner(ox + x, y);
            let v = |x: f32, y: f32| Vec2::new(ox + x, y);
            Outline::new(
                vec![
                    p(-STAND, 0.0),
                    p(250.0, 0.0),
                    p(250.0, 420.0),
                    p(190.0, 630.0),
                    p(90.0, 660.0),
                    p(-STAND, 380.0),
                ],
                vec![
                    Segment::Line,
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(185.0, 440.0),
                        ctrl2: v(170.0, 540.0),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(62.0, 570.0),
                        ctrl2: v(10.0, 440.0),
                    },
                    Segment::Line,
                ],
            )
        };
        // Right front, the mirror image. Edges: 0 hem, 1 front edge,
        // 2 V-neck, 3 shoulder, 4 armhole, 5 side.
        let right_front = |ox: f32| -> Outline {
            let p = |x: f32, y: f32| ControlPoint::corner(ox + x, y);
            let v = |x: f32, y: f32| Vec2::new(ox + x, y);
            Outline::new(
                vec![
                    p(-250.0, 0.0),
                    p(STAND, 0.0),
                    p(STAND, 380.0),
                    p(-90.0, 660.0),
                    p(-190.0, 630.0),
                    p(-250.0, 420.0),
                ],
                vec![
                    Segment::Line,
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(-10.0, 440.0),
                        ctrl2: v(-62.0, 570.0),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(-170.0, 540.0),
                        ctrl2: v(-185.0, 440.0),
                    },
                    Segment::Line,
                ],
            )
        };
        let back_outline = {
            let ox = 420.0;
            let p = |x: f32, y: f32| ControlPoint::corner(ox + x, y);
            let v = |x: f32, y: f32| Vec2::new(ox + x, y);
            Outline::new(
                vec![
                    p(-250.0, 0.0),
                    p(250.0, 0.0),
                    p(250.0, 420.0),
                    p(190.0, 630.0),
                    p(90.0, 660.0),
                    p(-90.0, 660.0),
                    p(-190.0, 630.0),
                    p(-250.0, 420.0),
                ],
                vec![
                    Segment::Line,
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(185.0, 440.0),
                        ctrl2: v(170.0, 540.0),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(70.0, 620.0),
                        ctrl2: v(-70.0, 620.0),
                    },
                    Segment::Line,
                    Segment::Cubic {
                        ctrl1: v(-170.0, 540.0),
                        ctrl2: v(-185.0, 440.0),
                    },
                    Segment::Line,
                ],
            )
        };

        let (right_x, left_x) = (-680.0, -330.0);
        let right = doc.add_piece("Right front", right_front(right_x), wool);
        let left = doc.add_piece("Left front", left_front(left_x), wool);
        let back = doc.add_piece("Back", back_outline, lining);

        // Buttons down the left front's centre line, buttonholes on the
        // right front, which laps over it (women's side). The right front
        // is the outer layer where they overlap.
        let rows = [345.0, 270.0, 195.0, 120.0, 45.0];
        let diameter = 18.0;
        if let Some(piece) = doc.piece_mut(right) {
            piece.layer = 2;
            // Horizontal holes, as tailors cut them: from 3 mm past the
            // centre line (towards the edge) inwards. Pulled shut, the
            // button rests at the end by the edge, on the centre line.
            piece.buttonholes = rows
                .iter()
                .map(|&y| {
                    let hole = Buttonhole::for_button(Vec2::ZERO, diameter);
                    Buttonhole {
                        position: Vec2::new(right_x + 3.0 - 0.5 * hole.length, y),
                        ..hole
                    }
                })
                .collect();
        }
        if let Some(piece) = doc.piece_mut(left) {
            piece.buttons = rows
                .iter()
                .enumerate()
                .map(|(index, &y)| Button {
                    style: ButtonStyle::FourHole,
                    finish: ButtonFinish::Pearl,
                    color: [0.62, 0.58, 0.50],
                    thread_color: [0.02, 0.025, 0.04],
                    fastened_to: Some(ButtonholeRef {
                        piece: right,
                        index: index as u32,
                    }),
                    ..Button::new(Vec2::new(left_x, y), diameter)
                })
                .collect();
        }

        // Fronts a third of the way round each side, the back behind. The
        // arrangement wraps them around the body; the buttons then pull
        // the centre fronts onto each other.
        for (id, angle) in [(right, -36.0), (left, 36.0), (back, 180.0)] {
            if let Some(piece) = doc.piece_mut(id) {
                piece.placement.angle = angle;
                piece.seam_allowance.per_edge.insert(0, 25.0); // hem
            }
        }
        if let Some(p) = doc.piece_mut(back) {
            p.arrangement.rotation = Quat::from_rotation_y(std::f32::consts::PI);
        }

        // As in `demo_top`: the back is turned round, so its pattern-left
        // edges meet the left front.
        let e = EdgeRef::new;
        doc.add_seam(e(left, 1), e(back, 7), true); // left side
        doc.add_seam(e(left, 3), e(back, 5), true); // left shoulder
        doc.add_seam(e(right, 5), e(back, 1), true); // right side
        doc.add_seam(e(right, 3), e(back, 3), true); // right shoulder
        doc
    }
}

/// Pairs buttons with holes in order along their rows: both are sorted
/// along the direction the button row runs (vertical for a single button)
/// and matched from the same end. Returns (button, hole) index pairs, as
/// many as the shorter list.
fn pair_along_rows(
    buttons: &[(usize, Vec3)],
    holes: &[(ButtonholeRef, Vec3)],
) -> Vec<(usize, usize)> {
    let along = |points: &[Vec3]| -> Vec3 {
        let (first, last) = points.iter().fold((points[0], points[0]), |(lo, hi), &p| {
            (
                if p.y > lo.y { p } else { lo },
                if p.y < hi.y { p } else { hi },
            )
        });
        (first - last)
            .try_normalize()
            .filter(|d| d.y.abs() > 0.3)
            .unwrap_or(Vec3::Y)
    };
    let row: Vec<Vec3> = buttons.iter().map(|b| b.1).collect();
    let direction = along(&row);
    let mut b: Vec<usize> = (0..buttons.len()).collect();
    let mut h: Vec<usize> = (0..holes.len()).collect();
    b.sort_by(|&i, &j| {
        buttons[j]
            .1
            .dot(direction)
            .total_cmp(&buttons[i].1.dot(direction))
    });
    h.sort_by(|&i, &j| {
        holes[j]
            .1
            .dot(direction)
            .total_cmp(&holes[i].1.dot(direction))
    });
    b.into_iter().zip(h).collect()
}


/// Translation, rotation and curvature of a mirrored clone's arrangement:
/// the mirror image across the body's centre plane (x = 0). The clone's
/// outline is flipped left to right, so mirroring the world and flipping
/// the piece back leaves a proper rotation, `(x, -y, -z, w)`.
fn mirrored_arrangement(arrangement: &crate::pattern::Arrangement) -> (Vec3, Quat, f32) {
    let t = arrangement.translation;
    let r = arrangement.rotation;
    (
        Vec3::new(-t.x, t.y, t.z),
        Quat::from_xyzw(r.x, -r.y, -r.z, r.w),
        arrangement.curvature,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::HandleKind;

    #[test]
    fn a_point_added_on_a_sewn_line_keeps_the_seam_on_both_halves() {
        let mut doc = PatternDocument::new();
        let fabric = doc.add_fabric("Cotton", [1.0; 3]);
        let square = || {
            Outline::polygon([
                Vec2::ZERO,
                Vec2::new(100.0, 0.0),
                Vec2::new(100.0, 100.0),
                Vec2::new(0.0, 100.0),
            ])
        };
        let a = doc.add_piece("A", square(), fabric);
        let b = doc.add_piece("B", square(), fabric);
        doc.add_seam(EdgeRef::new(a, 1), EdgeRef::new(b, 3), true);
        doc.add_seam(EdgeRef::new(a, 2), EdgeRef::new(b, 0), true);
        doc.piece_mut(a)
            .unwrap()
            .seam_allowance
            .per_edge
            .insert(1, 30.0);

        assert_eq!(doc.insert_point(a, 1, 0.5), Some(2));
        let piece = doc.piece(a).unwrap();
        assert_eq!(piece.outline.edge_count(), 5);
        assert_eq!(piece.seam_allowance.width(1), 30.0);
        assert_eq!(piece.seam_allowance.width(2), 30.0);
        let seams = doc.seams();
        assert_eq!(
            (seams[0].a.edge, seams[0].a_count),
            (1, 2),
            "both halves stay sewn"
        );
        assert_eq!(seams[1].a.edge, 3, "the next line moved up");
        assert_eq!(
            (seams[0].b.edge, seams[1].b.edge),
            (3, 0),
            "the other piece is untouched"
        );
    }

    #[test]
    fn tidy_layout_removes_overlaps() {
        let mut doc = PatternDocument::demo_top();
        let id = doc.pieces()[0].id;
        doc.duplicate_piece(id, true);
        doc.duplicate_piece(id, false);
        doc.tidy_layout(30.0);
        let boxes: Vec<_> = doc.pieces().iter().map(|p| p.outline.bounds()).collect();
        for (i, a) in boxes.iter().enumerate() {
            for b in &boxes[i + 1..] {
                let apart = a.1.x + 29.0 < b.0.x
                    || b.1.x + 29.0 < a.0.x
                    || a.1.y + 29.0 < b.0.y
                    || b.1.y + 29.0 < a.0.y;
                assert!(apart, "{a:?} and {b:?} overlap");
            }
        }
    }

    #[test]
    fn buttons_are_done_up_in_order_down_the_row() {
        let mut doc = PatternDocument::new();
        let fabric = doc.add_fabric("Test", [0.5; 3]);
        let square = || {
            Outline::polygon([
                Vec2::ZERO,
                Vec2::new(200.0, 0.0),
                Vec2::new(200.0, 400.0),
                Vec2::new(0.0, 400.0),
            ])
        };
        let left = doc.add_piece("Left", square(), fabric);
        let right = doc.add_piece("Right", square(), fabric);
        // Buttons every 100 mm, added out of order; the holes sit 60 mm
        // lower. Nearest-first would give the lowest button the middle
        // hole and leave the middle button the bottom one.
        doc.piece_mut(left).unwrap().buttons = [100.0, 300.0, 200.0]
            .map(|y| Button::new(Vec2::new(190.0, y), 15.0))
            .to_vec();
        doc.piece_mut(right).unwrap().buttonholes = [240.0, 140.0, 40.0]
            .map(|y| Buttonhole::for_button(Vec2::new(10.0, y), 15.0))
            .to_vec();
        // Side by side, the right piece just past the left one's edge.
        doc.piece_mut(right).unwrap().arrangement.translation = Vec3::new(0.19, 0.0, 0.01);
        assert_eq!(doc.fasten_buttons(0.25), 3);
        let left_piece = doc.piece(left).unwrap();
        let right_piece = doc.piece(right).unwrap();
        for button in &left_piece.buttons {
            let hole = &right_piece.buttonholes[button.fastened_to.unwrap().index as usize];
            assert_eq!(
                button.position.y - hole.position.y,
                60.0,
                "button at {} done up through the hole at {}",
                button.position.y,
                hole.position.y
            );
        }
    }

    #[test]
    fn demo_document_is_consistent() {
        let doc = PatternDocument::demo_top();
        assert_eq!(doc.pieces().len(), 2);
        assert_eq!(doc.seams().len(), 4);
        for seam in doc.seams() {
            for edge in [seam.a, seam.b] {
                assert!(edge.edge < doc.piece(edge.piece).unwrap().outline.edge_count());
            }
        }
        for piece in doc.pieces() {
            assert!(doc.fabric(piece.fabric).is_some());
            assert!(piece.seam_allowance_outline(0.5).is_some());
        }
    }

    #[test]
    fn duplicate_and_mirror_preserve_piece_annotations_and_winding() {
        let mut doc = PatternDocument::demo_top();
        let source = doc.pieces()[0].clone();
        let mirrored_id = doc.duplicate_piece(source.id, true).unwrap();
        let mirrored = doc.piece(mirrored_id).unwrap();

        assert!(mirrored.name.ends_with("mirrored"));
        assert!(mirrored.outline.is_ccw());
        assert_eq!(mirrored.notches[0].edge, 7);
        assert_eq!(mirrored.seam_allowance.per_edge.get(&7), Some(&25.0));
        assert!(mirrored.outline.bounds().0.x > source.outline.bounds().1.x);

        let copy_id = doc.duplicate_piece(source.id, false).unwrap();
        let copy = doc.piece(copy_id).unwrap();
        assert!(copy.name.ends_with("copy"));
        assert_eq!(copy.outline.edge_count(), source.outline.edge_count());
        assert_eq!(copy.notches[0].edge, source.notches[0].edge);
    }

    #[test]
    fn picking_finds_the_nearest_handle() {
        let doc = PatternDocument::demo_top();
        let front = doc.pieces()[0].id;
        let hit = doc.pick_handle(Vec2::new(-568.0, 1.0), 5.0).unwrap();
        assert_eq!(
            hit,
            HandleRef {
                piece: front,
                kind: HandleKind::Anchor(0)
            }
        );
        assert!(doc.pick_handle(Vec2::new(-320.0, 300.0), 5.0).is_none());
        assert_eq!(doc.pick_piece(Vec2::new(-320.0, 300.0)), Some(front));
    }

    #[test]
    fn mirrored_clone_syncs_changes_both_ways() {
        let mut doc = PatternDocument::demo_top();
        let source_id = doc.pieces()[0].id;

        // 1. Create a mirrored clone
        let clone_id = doc.clone_piece_mirrored(source_id).expect("cloned");
        assert_eq!(doc.piece(source_id).unwrap().mirrored_clone, Some(clone_id));
        assert_eq!(doc.piece(clone_id).unwrap().mirrored_clone, Some(source_id));

        let src_width_before = {
            let (lo, hi) = doc.piece(source_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        let cln_width_before = {
            let (lo, hi) = doc.piece(clone_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        assert!((src_width_before - cln_width_before).abs() < 1e-2);

        // 2. Modify source piece: move anchor 0
        let new_pos =
            doc.piece(source_id).unwrap().outline.points()[0].position + Vec2::new(25.0, 10.0);
        doc.piece_mut(source_id)
            .unwrap()
            .outline
            .set_handle_position(crate::HandleKind::Anchor(0), new_pos);
        doc.sync_mirrored_clone(source_id);

        let src_width_after = {
            let (lo, hi) = doc.piece(source_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        let cln_width_after = {
            let (lo, hi) = doc.piece(clone_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        assert!(
            (src_width_after - cln_width_after).abs() < 1e-2,
            "clone width matches source width"
        );

        // 3. Modify clone piece: move anchor
        let cln_new_pos =
            doc.piece(clone_id).unwrap().outline.points()[0].position + Vec2::new(-30.0, -15.0);
        doc.piece_mut(clone_id)
            .unwrap()
            .outline
            .set_handle_position(crate::HandleKind::Anchor(0), cln_new_pos);
        doc.sync_mirrored_clone(clone_id);

        let src_width_after_cln_edit = {
            let (lo, hi) = doc.piece(source_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        let cln_width_after_cln_edit = {
            let (lo, hi) = doc.piece(clone_id).unwrap().outline.bounds();
            hi.x - lo.x
        };
        assert!(
            (src_width_after_cln_edit - cln_width_after_cln_edit).abs() < 1e-2,
            "source width matches clone edit"
        );

        // 4. Unlink mirrored clone
        assert!(doc.unlink_mirrored_clone(source_id));
        assert_eq!(doc.piece(source_id).unwrap().mirrored_clone, None);
        assert_eq!(doc.piece(clone_id).unwrap().mirrored_clone, None);

        // 5. Test removal unlinks partner
        let clone2_id = doc.clone_piece_mirrored(source_id).expect("cloned again");
        assert_eq!(
            doc.piece(source_id).unwrap().mirrored_clone,
            Some(clone2_id)
        );
        doc.remove_piece(clone2_id);
        assert_eq!(doc.piece(source_id).unwrap().mirrored_clone, None);
    }

    #[test]
    fn mirrored_clones_move_alone_in_2d_but_mirrored_on_the_body() {
        let mut doc = PatternDocument::demo_top();
        let source_id = doc.pieces()[0].id;
        let clone_id = doc.clone_piece_mirrored(source_id).expect("cloned");
        let clone_before = doc.piece(clone_id).unwrap().outline.bounds();

        // 2D: only the dragged piece moves.
        assert!(doc.move_piece(source_id, Vec2::new(35.0, 12.0)));
        assert_eq!(doc.piece(clone_id).unwrap().outline.bounds(), clone_before);

        // On the body: the partner follows as the mirror image.
        let source = doc.piece_mut(source_id).unwrap();
        source.placement.angle = 30.0;
        source.placement.height = 40.0;
        source.arrangement.translation = Vec3::new(0.1, 1.2, 0.2);
        source.arrangement.rotation = Quat::from_rotation_y(0.5);
        assert_eq!(doc.sync_mirrored_placement(source_id), Some(clone_id));
        let source = doc.piece(source_id).unwrap().clone();
        let clone = doc.piece(clone_id).unwrap();
        assert_eq!(clone.placement.angle, -30.0);
        assert_eq!(clone.placement.height, 40.0);
        assert!((clone.arrangement.translation - Vec3::new(-0.1, 1.2, 0.2)).length() < 1e-6);
        // Each point of the clone lands on the mirror image of its twin.
        let (lo, hi) = source.outline.bounds();
        let (clo, chi) = clone.outline.bounds();
        let p = Vec2::new(lo.x + 10.0, (lo.y + hi.y) * 0.5);
        let twin = Vec2::new(chi.x - 10.0, (clo.y + chi.y) * 0.5);
        let a = source.arrangement.place(p);
        let b = clone.arrangement.place(twin);
        assert!((b - Vec3::new(-a.x, a.y, a.z)).length() < 1e-4, "{a} vs {b}");

        // Movement unlinked: the shape follows, the placement does not.
        assert!(doc.set_mirrored_moves_linked(clone_id, false));
        assert!(!doc.mirrored_moves_linked(source_id));
        doc.piece_mut(source_id).unwrap().placement.angle = 60.0;
        assert_eq!(doc.sync_mirrored_placement(source_id), None);
        doc.sync_mirrored_clone(source_id);
        assert_eq!(doc.piece(clone_id).unwrap().placement.angle, -30.0);
        assert_eq!(doc.piece(clone_id).unwrap().mirrored_clone, Some(source_id));

        // Linked again: the partner is put opposite the piece relinked.
        assert!(doc.set_mirrored_moves_linked(source_id, true));
        assert_eq!(doc.piece(clone_id).unwrap().placement.angle, -60.0);
    }
}
