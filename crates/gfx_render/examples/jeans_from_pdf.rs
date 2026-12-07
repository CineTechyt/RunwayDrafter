//! A sewn pair of jeans from `Jeans_pattern_fullsize.pdf` (front, back,
//! yoke, waistband, pocket facing), with a
//! concealed zipper fly and front pocket openings, saved as a project for
//! a saved character:
//!
//! ```sh
//! cargo run -p gfx_render --example jeans_from_pdf -- \
//!     Jeans_pattern_fullsize.pdf CHARACTER.json out.clo360
//! ```
//!
//! The pieces are the PDF's sew lines. Each piece is drafted for the
//! avatar's right side (the front's centre front at high x, as printed);
//! the left side is its linked mirrored clone, so editing one side edits
//! both.
//!
//! The pocket: the front's scoop is the opening; the *facing* (denim)
//! shows through it, its top goes into the waistband and its side into
//! the side seam. The pocket bags are left out: sewn in, they kept the
//! drape from settling.
//!
//! Graded to the character: the PDF is drafted for a fuller waist (its
//! band is 948 mm), so the waist is taken in to the character's waist plus
//! ease, tapering to nothing at the hip line (see [`grade_waist`]).
//!
//! The fly is a concealed brass zipper with its J of topstitching on the
//! left front. The fly and fly shield pieces are left out (cut them from
//! the PDF): their only edge to sew along is the zipper's.

use cad_core::glam::Vec2;
use cad_core::pattern::{BodyPart, Button, ButtonFinish, ButtonStyle, ControlPoint, Outline, Segment};
use cad_core::{
    Curve, FabricId, PatternDocument, PieceId, PieceTransform, StitchKind, Stitching, Zipper,
    ZipperTeeth,
};

/// Room the waistband leaves round the waist, mm.
const WAIST_EASE: f32 = 30.0;
/// Heights in the front's and back's frame (mm, as printed): the hip line
/// (where grading starts) and the waist (where it is full).
const HIP_Y: f32 = 1207.0;
const WAIST_Y: f32 = 1343.0;
/// How far the yoke's frame lies below the back's: its lower edge (at
/// y ≈ 1050) is sewn to the back's top (at y ≈ 1285).
const YOKE_RAISE: f32 = 235.0;

/// Takes a piece in at the waist by the fraction `take_in`, towards the
/// vertical line `x = centre` (the fly, centre back): full at the waist,
/// tapering to nothing at the hip line, the legs below untouched. `raise`
/// lifts the piece's frame onto the front's (for the yoke). Seams keep
/// their edges: only points move.
fn grade_waist(doc: &mut PatternDocument, id: PieceId, centre: f32, raise: f32, take_in: f32) {
    let scale = |p: Vec2| {
        let t = ((p.y + raise - HIP_Y) / (WAIST_Y - HIP_Y)).clamp(0.0, 1.0);
        v(centre + (p.x - centre) * (1.0 - take_in * t), p.y)
    };
    let piece = doc.piece_mut(id).unwrap();
    let points: Vec<ControlPoint> = piece
        .outline
        .points()
        .iter()
        .map(|c| ControlPoint {
            position: scale(c.position),
            kind: c.kind,
        })
        .collect();
    let segments: Vec<Segment> = piece
        .outline
        .segments()
        .iter()
        .map(|seg| match *seg {
            Segment::Line => Segment::Line,
            Segment::Quadratic { ctrl } => Segment::Quadratic { ctrl: scale(ctrl) },
            Segment::Cubic { ctrl1, ctrl2 } => Segment::Cubic {
                ctrl1: scale(ctrl1),
                ctrl2: scale(ctrl2),
            },
        })
        .collect();
    piece.outline = Outline::new(points, segments);
    piece.map_details(scale);
    doc.touch();
}

fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

fn piece_named(doc: &PatternDocument, name: &str) -> PieceId {
    doc.pieces()
        .iter()
        .find(|p| p.name == name)
        .unwrap_or_else(|| panic!("no piece {name}"))
        .id
}

/// The piece whose bounds' lower left corner is nearest `corner`.
fn piece_at(doc: &PatternDocument, corner: Vec2) -> PieceId {
    doc.pieces()
        .iter()
        .min_by(|a, b| {
            a.outline
                .bounds()
                .0
                .distance(corner)
                .total_cmp(&b.outline.bounds().0.distance(corner))
        })
        .unwrap()
        .id
}

/// An outline from points and the segment leaving each.
fn outline(points: &[(Vec2, Segment)]) -> Outline {
    let mut o = Outline::new(
        points
            .iter()
            .map(|(p, _)| ControlPoint::corner(p.x, p.y))
            .collect(),
        points.iter().map(|(_, s)| *s).collect(),
    );
    o.ensure_ccw();
    o
}

fn cubic(c1: Vec2, c2: Vec2) -> Segment {
    Segment::Cubic { ctrl1: c1, ctrl2: c2 }
}

/// Edge and parameter of `piece`'s outline nearest `at`.
fn nearest(doc: &PatternDocument, piece: PieceId, at: Vec2) -> (u32, f32, Vec2) {
    let o = &doc.piece(piece).unwrap().outline;
    let mut best = (0, 0.0, Vec2::ZERO, f32::MAX);
    for e in 0..o.edge_count() {
        let c = o.curve(e);
        for k in 0..=400 {
            let t = k as f32 / 400.0;
            let p = c.eval(t);
            let d = p.distance(at);
            if d < best.3 {
                best = (e, t, p, d);
            }
        }
    }
    (best.0, best.1, best.2)
}

/// A point on `piece`'s outline at (or nearest) `at`, made an anchor.
fn split_at(doc: &mut PatternDocument, piece: PieceId, at: Vec2) -> Vec2 {
    let (edge, t, p) = nearest(doc, piece, at);
    if let Some(i) = doc
        .piece(piece)
        .unwrap()
        .outline
        .points()
        .iter()
        .position(|q| q.position.distance(p) < 1.0)
    {
        return doc.piece(piece).unwrap().outline.points()[i].position;
    }
    let anchor = doc.insert_point(piece, edge, t).expect("split");
    doc.piece(piece).unwrap().outline.points()[anchor as usize].position
}

/// Length of the line of `piece` between two anchors (the shorter way).
fn length(doc: &PatternDocument, piece: PieceId, from: Vec2, to: Vec2) -> f32 {
    let (span, _) = doc.span_between(piece, from, to).expect("span");
    doc.piece(piece).unwrap().outline.span_length(span)
}

/// The point `distance` mm along the line of `piece` from anchor `from`
/// towards anchor `to`, made an anchor.
fn along(doc: &mut PatternDocument, piece: PieceId, from: Vec2, to: Vec2, distance: f32) -> Vec2 {
    let (span, forward) = doc.span_between(piece, from, to).expect("span");
    let o = doc.piece(piece).unwrap().outline.clone();
    let n = o.edge_count();
    let mut edges: Vec<u32> = (0..span.count).map(|k| (span.first + k) % n).collect();
    if !forward {
        edges.reverse();
    }
    let mut walked = 0.0;
    let mut last = from;
    for e in edges {
        let c = o.curve(e);
        for k in 1..=400 {
            let t = k as f32 / 400.0;
            let p = c.eval(if forward { t } else { 1.0 - t });
            walked += p.distance(last);
            last = p;
            if walked >= distance {
                return split_at(doc, piece, p);
            }
        }
    }
    to
}

/// One piece for each side of the body: the right one as drafted, the
/// left its mirrored clone (or the other way round for `left_drafted`).
#[derive(Clone, Copy)]
struct Pair {
    source: PieceId,
    clone: PieceId,
    /// Source centre and clone centre: a source point's twin is mirrored
    /// about one and moved to the other.
    from: Vec2,
    to: Vec2,
    left_drafted: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Side {
    Right,
    Left,
}

impl Pair {
    fn new(doc: &mut PatternDocument, source: PieceId, left_drafted: bool) -> Self {
        let centre = |doc: &PatternDocument, id| {
            let (lo, hi) = doc.piece(id).unwrap().outline.bounds();
            0.5 * (lo + hi)
        };
        let from = centre(doc, source);
        let clone = doc.clone_piece_mirrored(source).expect("clone");
        let to = centre(doc, clone);
        Self {
            source,
            clone,
            from,
            to,
            left_drafted,
        }
    }

    fn on(&self, side: Side) -> PieceId {
        if (side == Side::Left) == self.left_drafted {
            self.source
        } else {
            self.clone
        }
    }

    /// Where the source's point `p` is on `side`.
    fn at(&self, side: Side, p: Vec2) -> Vec2 {
        if self.on(side) == self.source {
            p
        } else {
            v(self.to.x - (p.x - self.from.x), p.y + self.to.y - self.from.y)
        }
    }

    /// The line from `a` to `b` (source points) on `side`.
    fn line(&self, side: Side, a: Vec2, b: Vec2) -> (PieceId, Vec2, Vec2) {
        (self.on(side), self.at(side, a), self.at(side, b))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, pdf, character, out] = args.as_slice() else {
        return Err("usage: jeans_from_pdf <pattern.pdf> <character.json> <out.clo360>".into());
    };

    let character: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(character)?)?;
    // The character's waist, from its tape measurements (metres).
    let waist = character["avatar"]["targets"]
        .as_array()
        .and_then(|targets| {
            targets
                .iter()
                .find(|t| t[0] == "Waist")
                .and_then(|t| t[1].as_f64())
        })
        .ok_or("the character has no waist measurement")? as f32
        * 1e3;

    // --- import -----------------------------------------------------------------
    let pattern =
        io_cad::import_pattern_pdf(&std::fs::read(pdf)?, &io_cad::PdfOptions::default())?;
    let mut doc = pattern.to_document();
    let front = piece_named(&doc, "JEANS FRONT");
    let back = piece_named(&doc, "JEANS BACK");
    let yoke = piece_named(&doc, "JEANS BACK YOKE");
    let fly = piece_at(&doc, v(1198.6, 222.5));
    let shield = piece_at(&doc, v(1535.9, 977.3));
    // Rebuilt below: the band in two halves, the facing from its sew line
    // (the importer took its cutting line for one). The bag is left out.
    for name in ["JEANS WAISTBAND", "JEANS POCKET BAG", "JEANS POCKET FACING"] {
        doc.remove_piece(piece_named(&doc, name));
    }
    // The facing's sew line, and the three 10 cm test squares.
    for corner in [v(1213.6, 476.5), v(30.0, 15.0), v(503.7, 15.0), v(1028.6, 15.0)] {
        let id = piece_at(&doc, corner);
        assert!(id != front && id != back && id != fly && id != shield);
        doc.remove_piece(id);
    }
    assert_eq!(doc.pieces().len(), 5, "front, back, yoke, fly, fly shield");

    // --- fabrics ------------------------------------------------------------------
    let denim = doc.fabrics()[0].id;
    let preset = |name: &str| {
        cad_core::fabric_library::presets()
            .into_iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no fabric preset {name}"))
    };
    *doc.fabric_mut(denim).unwrap() = cad_core::Fabric {
        id: denim,
        ..preset("Raw denim")
    };
    let add = |doc: &mut PatternDocument, name: &str, o: Outline, fabric: FabricId, sa: f32| {
        let id = doc.add_piece(name, o, fabric);
        let p = doc.piece_mut(id).unwrap();
        p.seam_allowance.enabled = sa > 0.0;
        p.seam_allowance.default_width = sa;
        id
    };

    // --- names, sides -------------------------------------------------------------
    // Front as printed: centre front at high x, the avatar's right leg.
    // Back and yoke as printed have the centre back at high x too, which
    // makes them the left ones: flipped, they are the right ones.
    let flip = |doc: &mut PatternDocument, id| {
        let (lo, hi) = doc.piece(id).unwrap().outline.bounds();
        doc.transform_piece(id, PieceTransform::FlipHorizontal);
        let c = lo.x + hi.x;
        move |p: Vec2| v(c - p.x, p.y)
    };
    let fb = flip(&mut doc, back);
    let fy = flip(&mut doc, yoke);
    for (id, name) in [
        (front, "Front right"),
        (back, "Back right"),
        (yoke, "Yoke right"),
    ] {
        doc.piece_mut(id).unwrap().name = name.into();
    }
    // The fly and fly shield are left to the PDF: their only edge to sew
    // along is the zipper's, and a piece left out of the drape still
    // shows, frozen where it was put.
    doc.remove_piece(fly);
    doc.remove_piece(shield);

    // --- the front, as printed (sew line) ----------------------------------------
    let cf_top = v(312.8, 1337.1);
    let scoop_top = v(203.4, 1343.2);
    let scoop_side = v(52.6, 1264.6); // the scoop meets the side seam
    let front_hem_side = v(45.0, 200.0);
    let front_hem_inner = v(325.0, 200.0);
    let front_crotch = v(404.6, 1110.0);
    // Zip end mark: the zipper runs from here up to the waist.
    let zip_end = split_at(&mut doc, front, v(323.5, 1187.5));

    // --- the back and yoke (flipped: side at high x) ------------------------------
    let back_side_top = fb(v(527.5, 1286.4));
    let back_cb_top = fb(v(786.4, 1284.4));
    let back_hem_side = fb(v(518.7, 200.0));
    let back_hem_inner = fb(v(798.7, 200.0));
    let back_crotch = fb(v(929.0, 1097.3));
    let yoke_side_top = fy(v(1230.8, 1113.9));
    let yoke_side_bottom = fy(v(1218.7, 1051.5));
    let yoke_cb_bottom = fy(v(1477.6, 1049.5));
    let yoke_cb_top = fy(v(1465.3, 1150.4));
    for (id, p) in [
        (back, back_side_top),
        (back, back_cb_top),
        (back, back_hem_side),
        (back, back_crotch),
        (yoke, yoke_side_top),
        (yoke, yoke_cb_top),
    ] {
        assert!(doc.anchor_at(id, p).is_some(), "flipped point {p} not found");
    }

    // --- pocket pieces, in the front's frame --------------------------------------
    // The facing lines up with the front: its opening
    // line starts where the front's scoop does, its side runs down the
    // front's side seam (shifts measured off the printed pieces).
    let facing_shift = v(-1168.6, 738.0);
    let f = |x: f32, y: f32| v(x, y) + facing_shift;
    let facing_side_top = f(1245.0, 612.3);
    let facing_side_bottom = f(1213.6, 476.5);
    let facing_inner_top = f(1397.2, 603.8);
    let facing_top_at_scoop = v(scoop_top.x, {
        let t = (scoop_top.x - facing_side_top.x) / (facing_inner_top.x - facing_side_top.x);
        facing_side_top.y + t * (facing_inner_top.y - facing_side_top.y)
    });
    // The facing: side, serged curve, top. (No pocket bag: sewn in, the
    // bags kept the drape from settling.)
    let facing_outline = outline(&[
        (
            facing_side_top,
            cubic(f(1234.3519, 567.23425), f(1214.7621, 523.4497)),
        ),
        (
            facing_side_bottom,
            cubic(f(1270.4495, 478.24377), f(1337.5575, 512.9825)),
        ),
        (
            f(1374.4, 555.9),
            cubic(f(1386.1749, 569.615), f(1395.0903, 585.6568)),
        ),
        (facing_inner_top, Segment::Line),
        (facing_top_at_scoop, Segment::Line),
    ]);
    let facing = add(&mut doc, "Pocket facing right", facing_outline, denim, 10.0);

    // Points the seams need, before the left side is cloned from these.
    let yoke_side = length(&doc, yoke, yoke_side_top, yoke_side_bottom);
    let facing_at_yoke = along(&mut doc, facing, facing_side_top, facing_side_bottom, yoke_side);
    let facing_at_scoop = split_at(&mut doc, facing, scoop_side);
    let exposed = length(&doc, facing, facing_at_yoke, facing_at_scoop);
    let back_below_facing = along(&mut doc, back, back_side_top, back_hem_side, exposed);

    // --- waistband: two single-layer halves, 40 mm, centre front to back ------------
    // Printed: 4 × 237 mm between the marks (plus the button extension,
    // left off: the band is sewn shut at the front, with a tack button).
    let front_waist = length(&doc, front, cf_top, scoop_top);
    let facing_waist = length(&doc, facing, facing_top_at_scoop, facing_side_top);
    let quarter = 237.0;
    let at_scoop = quarter * front_waist / (front_waist + facing_waist);
    let band_height = 40.0;
    let o = v(1700.0, 200.0);
    let band_pts = [
        o,
        o + v(at_scoop, 0.0),
        o + v(quarter, 0.0),
        o + v(2.0 * quarter, 0.0),
        o + v(2.0 * quarter, band_height),
        o + v(0.0, band_height),
    ];
    let band = add(
        &mut doc,
        "Waistband left",
        outline(&band_pts.map(|p| (p, Segment::Line))),
        denim,
        15.0,
    );

    // --- on the body ----------------------------------------------------------------
    let place = |doc: &mut PatternDocument, id, part, angle: f32, height: f32| {
        let p = doc.piece_mut(id).unwrap();
        p.placement.part = part;
        p.placement.angle = angle;
        p.placement.height = height;
    };
    place(&mut doc, front, BodyPart::RightLeg, 0.0, 0.0);
    // Further out than a plain trouser front, so that the pocket inside it
    // starts clear of the hips.
    doc.piece_mut(front).unwrap().placement.depth = 60.0;
    place(&mut doc, yoke, BodyPart::RightLeg, 180.0, 0.0);
    // Below the yoke: its seam is about 80 mm under the waist.
    place(&mut doc, back, BodyPart::RightLeg, 180.0, -80.0);
    place(&mut doc, band, BodyPart::Waist, 90.0, 0.0);
    // Inside the front, the pocket's depth behind it.
    place(&mut doc, facing, BodyPart::RightLeg, 0.0, 0.0);
    {
        let p = doc.piece_mut(facing).unwrap();
        p.placement.under = Some(front);
        p.placement.depth = -8.0;
    }

    // --- the left side: linked mirrored clones ------------------------------------
    let front_p = Pair::new(&mut doc, front, false);
    let back_p = Pair::new(&mut doc, back, false);
    let yoke_p = Pair::new(&mut doc, yoke, false);
    let facing_p = Pair::new(&mut doc, facing, false);
    let band_p = Pair::new(&mut doc, band, true);
    for (pair, name) in [
        (front_p, "Front left"),
        (back_p, "Back left"),
        (yoke_p, "Yoke left"),
        (facing_p, "Pocket facing left"),
        (band_p, "Waistband right"),
    ] {
        doc.piece_mut(pair.clone).unwrap().name = name.into();
    }

    // --- sew --------------------------------------------------------------------------
    let thread = [0.78, 0.60, 0.22]; // classic orange-gold jeans thread
    let st = |kind: StitchKind| Stitching::of(kind).with_thread(thread);
    let felled = st(StitchKind::FlatFelled);
    let overlock = Stitching::of(StitchKind::Overlock).with_thread([0.05, 0.07, 0.15]);
    let plain = Stitching::default();
    let sew = |doc: &mut PatternDocument,
                   what: &str,
                   a: (PieceId, Vec2, Vec2),
                   b: (PieceId, Vec2, Vec2),
                   s: Stitching| {
        doc.sew_between(a, b, s)
            .unwrap_or_else(|| panic!("cannot sew {what}"))
    };
    for side in [Side::Right, Side::Left] {
        let (fr, bk, yk) = (front_p, back_p, yoke_p);
        // Legs: inseam felled, outseam overlocked.
        sew(&mut doc, "inseam",
            fr.line(side, front_hem_inner, front_crotch),
            bk.line(side, back_hem_inner, back_crotch), felled);
        sew(&mut doc, "side seam",
            fr.line(side, front_hem_side, scoop_side),
            bk.line(side, back_hem_side, back_below_facing), overlock);
        // Above the pocket opening the facing is the front's side.
        sew(&mut doc, "facing to back",
            facing_p.line(side, facing_at_scoop, facing_at_yoke),
            bk.line(side, back_below_facing, back_side_top), overlock);
        sew(&mut doc, "facing to yoke",
            facing_p.line(side, facing_at_yoke, facing_side_top),
            yk.line(side, yoke_side_bottom, yoke_side_top), overlock);
        // Yoke onto the back.
        sew(&mut doc, "yoke",
            yk.line(side, yoke_side_bottom, yoke_cb_bottom),
            bk.line(side, back_side_top, back_cb_top), felled);
        // Waistband: centre front to the scoop on the front, on to the
        // side on the facing, then the yoke to centre back.
        let on_band = st(StitchKind::Edgestitch);
        sew(&mut doc, "band to front",
            band_p.line(side, band_pts[0], band_pts[1]),
            fr.line(side, cf_top, scoop_top), on_band);
        sew(&mut doc, "band to facing",
            band_p.line(side, band_pts[1], band_pts[2]),
            facing_p.line(side, facing_top_at_scoop, facing_side_top), on_band);
        sew(&mut doc, "band to yoke",
            band_p.line(side, band_pts[2], band_pts[3]),
            yk.line(side, yoke_side_top, yoke_cb_top), on_band);
    }
    let (r, l) = (Side::Right, Side::Left);
    // Centre front: the zipper fly above the zip end, a double row below.
    let fly_seam = sew(&mut doc, "fly",
        front_p.line(l, cf_top, zip_end),
        front_p.line(r, cf_top, zip_end),
        st(StitchKind::FlyJ));
    doc.set_seam_zipper(
        fly_seam,
        Some(Zipper {
            teeth: ZipperTeeth::Metal,
            tape: [0.012, 0.018, 0.05],
            metal: [0.50, 0.36, 0.16],
            open: 0.0,
            concealed: true,
        }),
    );
    sew(&mut doc, "front crotch",
        front_p.line(l, zip_end, front_crotch),
        front_p.line(r, zip_end, front_crotch),
        st(StitchKind::DoubleTopstitch));
    sew(&mut doc, "back rise",
        back_p.line(l, back_crotch, back_cb_top),
        back_p.line(r, back_crotch, back_cb_top), felled);
    sew(&mut doc, "yoke centre back",
        yoke_p.line(l, yoke_cb_bottom, yoke_cb_top),
        yoke_p.line(r, yoke_cb_bottom, yoke_cb_top), felled);
    sew(&mut doc, "band centre front",
        band_p.line(l, band_pts[0], band_pts[5]),
        band_p.line(r, band_pts[0], band_pts[5]), plain);
    sew(&mut doc, "band centre back",
        band_p.line(l, band_pts[3], band_pts[4]),
        band_p.line(r, band_pts[3], band_pts[4]), plain);

    // Hems turned up and topstitched; the band's top edgestitched.
    let mut hem = st(StitchKind::Topstitch);
    hem.offset = 12.0;
    for side in [r, l] {
        for (pair, a, b) in [
            (front_p, front_hem_side, front_hem_inner),
            (back_p, back_hem_side, back_hem_inner),
        ] {
            let (id, a, b) = pair.line(side, a, b);
            let (span, _) = doc.span_between(id, a, b).unwrap();
            doc.set_edge_stitching(id, span, Some(hem));
        }
        let (id, a, b) = band_p.line(side, band_pts[4], band_pts[5]);
        let (span, _) = doc.span_between(id, a, b).unwrap();
        doc.set_edge_stitching(id, span, Some(st(StitchKind::Edgestitch)));
    }
    // --- graded to the character's waist ------------------------------------------
    // The waist edges, by index: grading moves their points.
    let spans = [
        (front, doc.span_between(front, cf_top, scoop_top).unwrap().0),
        (facing, doc.span_between(facing, facing_top_at_scoop, facing_side_top).unwrap().0),
        (yoke, doc.span_between(yoke, yoke_side_top, yoke_cb_top).unwrap().0),
    ];
    let waist_lengths = |doc: &PatternDocument| {
        spans.map(|(id, span)| doc.piece(id).unwrap().outline.span_length(span))
    };
    let jeans_waist = 2.0 * waist_lengths(&doc).iter().sum::<f32>();
    let target = waist + WAIST_EASE;
    let take_in = (1.0 - target / jeans_waist).max(0.0);
    println!(
        "waist: pattern {jeans_waist:.0} mm, character {waist:.0} mm + {WAIST_EASE:.0} mm ease: taking in {:.1} %",
        take_in * 100.0
    );
    // Taken in towards the fly and centre back, the side seams moving in.
    // The yoke sits above the back: its own y is 875 mm below the back's
    // (its lower edge lies on the back's top).
    grade_waist(&mut doc, front, cf_top.x, 0.0, take_in);
    grade_waist(&mut doc, facing, cf_top.x, 0.0, take_in);
    grade_waist(&mut doc, back, back_cb_top.x, 0.0, take_in);
    grade_waist(&mut doc, yoke, yoke_cb_top.x, YOKE_RAISE, take_in);
    // The band, to the new waist: centre front, the scoop, the side seam,
    // centre back.
    let [front_waist, facing_waist, yoke_waist] = waist_lengths(&doc);
    let xs = [0.0, front_waist, front_waist + facing_waist, front_waist + facing_waist + yoke_waist];
    let graded_band = [
        o,
        o + v(xs[1], 0.0),
        o + v(xs[2], 0.0),
        o + v(xs[3], 0.0),
        o + v(xs[3], band_height),
        o + v(0.0, band_height),
    ];
    doc.piece_mut(band).unwrap().outline = outline(&graded_band.map(|p| (p, Segment::Line)));
    println!(
        "graded waist {:.0} mm (band quarters {front_waist:.0} + {facing_waist:.0} | {yoke_waist:.0} mm)",
        2.0 * xs[3]
    );
    // The left side follows through its mirror link.
    for pair in [front_p, back_p, yoke_p, facing_p, band_p] {
        doc.sync_mirrored_clone(pair.source);
    }
    // The tack button on the left band at centre front.
    {
        let p = doc.piece_mut(band).unwrap();
        let mut button = Button::new(o + v(12.0, 0.5 * band_height), 17.0);
        button.style = ButtonStyle::Tack;
        button.finish = ButtonFinish::Metal;
        button.color = [0.50, 0.36, 0.16];
        p.buttons.push(button);
    }

    doc.tidy_layout(40.0);
    println!("{} pieces, {} seams", doc.pieces().len(), doc.seams().len());
    for seam in doc.seams() {
        let name = |id| doc.piece(id).unwrap().name.clone();
        let len = |id, span| doc.piece(id).unwrap().outline.span_length(span);
        println!(
            "  {:<24} {:>5.0} mm ↔ {:<24} {:>5.0} mm",
            name(seam.a.piece),
            len(seam.a.piece, seam.a_span()),
            name(seam.b.piece),
            len(seam.b.piece, seam.b_span()),
        );
    }

    // --- the project ------------------------------------------------------------------
    if std::env::var("JEANS_DEBUG").is_ok() {
        debug_start(&mut doc.clone(), &character["avatar"])?;
    }
    let project = serde_json::json!({
        "format": "clo360-project",
        "version": 1,
        "document": doc,
        "avatar": character["avatar"],
        "particle_distance": 20.0,
    });
    std::fs::write(out, serde_json::to_string_pretty(&project)?)?;
    println!("wrote {out}");
    Ok(())
}

/// `JEANS_DEBUG=1`: the pieces put round the character as the editor
/// does, and how far apart each seam's ends start (a seam pulled across
/// the body tears the drape apart).
fn debug_start(
    doc: &mut PatternDocument,
    avatar: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = avatar::BodyModel::load(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/avatar/body.bin"
    ))?;
    let f = |k: &str| avatar[k].as_f64().unwrap_or(0.0) as f32;
    let mut params = avatar::BodyParams::female();
    params.gender = f("gender");
    params.weight = f("weight");
    params.muscle = f("muscle");
    params.stature = f("stature");
    params.cup = f("cup");
    params.scale = f("scale");
    for (slot, m) in params.morphs.iter_mut().zip(avatar["morphs"].as_array().unwrap()) {
        *slot = m.as_f64().unwrap() as f32;
    }
    let pose = avatar::PoseParams {
        arm_angle: avatar["arm_angle"].as_f64().map(|a| a as f32),
        arm_forward: f("arm_forward"),
        elbow_bend: f("elbow_bend"),
        leg_angle: avatar["leg_angle"].as_f64().map(|a| a as f32),
        knee_bend: f("knee_bend"),
    };
    let rest = model.build(&params);
    let measurements = avatar::measure(&model, &rest);
    let body = model.pose(&rest, &pose.to_pose(&model, &rest));
    avatar::arrange_around(doc, &body, &measurements);
    // The body's girth up the hips (convex hull of a 1 cm slice, legs
    // and torso, arms left out), against the jeans' levels.
    println!(
        "  waist level {:.3}  hip level {:.3}  waist {:.0} mm  hips {:.0} mm",
        measurements.waist_level,
        measurements.hip_level,
        measurements.get(avatar::Measure::Waist) * 1e3,
        measurements.get(avatar::Measure::Hips) * 1e3
    );
    for k in 0..12 {
        let y = measurements.waist_level + 0.05 - 0.025 * k as f32;
        let mut pts: Vec<(f32, f32)> = body
            .positions
            .iter()
            .filter(|p| (p.y - y).abs() < 0.005 && p.x.abs() < 0.22)
            .map(|p| (p.x, p.z))
            .collect();
        pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cross = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
            (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
        };
        let mut hull: Vec<(f32, f32)> = Vec::new();
        for pass in 0..2 {
            let start = hull.len();
            let iter: Box<dyn Iterator<Item = &(f32, f32)>> =
                if pass == 0 { Box::new(pts.iter()) } else { Box::new(pts.iter().rev()) };
            for &p in iter {
                while hull.len() >= start + 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                    hull.pop();
                }
                hull.push(p);
            }
            hull.pop();
        }
        let perimeter: f32 = (0..hull.len())
            .map(|i| {
                let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
                ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
            })
            .sum();
        println!("  body girth at {:+.3} m from waist level: {:.0} mm", y - measurements.waist_level, perimeter * 1e3);
    }
    // How symmetric the body is around the hips: the front-most point of
    // each side in height bands.
    for band in 0..8 {
        let (lo, hi) = (0.85 + 0.04 * band as f32, 0.89 + 0.04 * band as f32);
        let reach = |left: bool| {
            body.positions
                .iter()
                .filter(|p| p.y >= lo && p.y < hi && (p.x > 0.005) == left && p.x.abs() > 0.005 && p.x.abs() < 0.12)
                .fold(f32::MIN, |m, p| m.max(p.z))
        };
        println!("  body front at y {lo:.2}..{hi:.2}: left {:.4}  right {:.4}", reach(true), reach(false));
    }
    if std::env::var("JEANS_NO_POCKETS").is_ok() {
        let ids: Vec<_> = doc.pieces().iter().filter(|p| p.name.contains("Pocket")).map(|p| p.id).collect();
        for id in ids {
            doc.piece_mut(id).unwrap().drape_enabled = false;
        }
    }
    for p in doc.pieces() {
        let pts: Vec<_> = p.outline.points().iter().map(|q| p.arrangement.place(q.position)).collect();
        let lo = pts.iter().fold(cad_core::glam::Vec3::MAX, |a, b| a.min(*b));
        let hi = pts.iter().fold(cad_core::glam::Vec3::MIN, |a, b| a.max(*b));
        println!("  {:<24} {lo:.2} .. {hi:.2}", p.name);
    }
    use topology_sync::TopologySync;
    let mut topology = topology_sync::GarmentTopology::new(topology_sync::MeshingParams {
        particle_distance: 20.0,
        ..Default::default()
    });
    topology.rebuild(doc);
    let mesh = topology.mesh();
    for span in &mesh.pieces {
        let tris = &mesh.indices[span.indices.start as usize..span.indices.end as usize];
        let mut min_area = f32::MAX;
        let mut min_edge = f32::MAX;
        for t in tris.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|k| mesh.pattern_positions[t[k] as usize]);
            min_area = min_area.min(0.5 * (b - a).perp_dot(c - a).abs());
            min_edge = min_edge.min(a.distance(b)).min(b.distance(c)).min(c.distance(a));
        }
        let stitched = mesh
            .stitches
            .iter()
            .filter(|st| span.vertices.contains(&st.a) || span.vertices.contains(&st.b))
            .count();
        let mut worst = 0.0f32;
        for t in tris.chunks(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let rest = mesh.pattern_positions[a as usize].distance(mesh.pattern_positions[b as usize]) * 1e-3;
                let now = mesh.positions[a as usize].distance(mesh.positions[b as usize]);
                worst = worst.max((now / rest - 1.0).abs());
            }
        }
        let piece = doc.piece(span.piece).unwrap();
        let mut worst_placed = 0.0f32;
        for t in tris.chunks(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (pa, pb) = (mesh.pattern_positions[a as usize], mesh.pattern_positions[b as usize]);
                let now = piece.arrangement.place(pa).distance(piece.arrangement.place(pb));
                worst_placed = worst_placed.max((now / (pa.distance(pb) * 1e-3) - 1.0).abs());
            }
        }
        println!("  start strain {:<24} mesh {:.0}%  arrangement {:.0}%  curvature {:.2}", piece.name, worst * 100.0, worst_placed * 100.0, piece.arrangement.curvature);
        println!(
            "  mesh {:<24} {} verts, {} tris, min area {min_area:.1} mm², min edge {min_edge:.2} mm, {stitched} stitches",
            doc.piece(span.piece).unwrap().name,
            span.vertices.len(),
            tris.len() / 3
        );
    }
    // A few seconds of the CPU solver: the most stretched edge per piece.
    if let Ok(steps) = std::env::var("JEANS_STEPS") {
        use topology_sync::ClothSolver;
        let steps: u32 = steps.parse().unwrap_or(30);
        let field = std::sync::Arc::new(avatar::distance_field(&body, 0.008, 0.01));
        let collider = std::sync::Arc::new(body.collider());
        let settings = topology_sync::SolverSettings {
            backend: topology_sync::SolverBackend::Cpu,
            ..Default::default()
        };
        let ctx = topology_sync::SolverContext {
            document: doc,
            settings: &settings,
            colliders: &[],
            body: Some(&field),
            body_mesh: Some(&collider),
            ground: 0.0,
            dt: 1.0 / 30.0,
        };
        let mut solver = physics_xpbd::XpbdSolver::new();
        solver.rebind(topology.mesh(), &ctx);
        for step in 0..steps {
            solver.step(topology.mesh_mut(), &ctx);
            let mesh = topology.mesh();
            let mut report = Vec::new();
            for span in &mesh.pieces {
                let tris = &mesh.indices[span.indices.start as usize..span.indices.end as usize];
                let mut worst = (0.0f32, cad_core::glam::Vec3::ZERO);
                for t in tris.chunks(3) {
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        let rest = mesh.pattern_positions[a as usize]
                            .distance(mesh.pattern_positions[b as usize])
                            * 1e-3;
                        let now = mesh.positions[a as usize].distance(mesh.positions[b as usize]);
                        let strain = if now.is_finite() { now / rest - 1.0 } else { f32::INFINITY };
                        if !(strain <= worst.0) {
                            worst = (strain, mesh.positions[a as usize]);
                        }
                    }
                }
                if worst.0 > 0.3 {
                    report.push(format!(
                        "{} {:.0}% at {:.2}",
                        doc.piece(span.piece).unwrap().name,
                        worst.0 * 100.0,
                        worst.1
                    ));
                }
            }
            println!("  step {step}: {}", report.join(", "));
        }
    }
    for seam in doc.seams() {
        let ends = |id: PieceId, span: cad_core::EdgeSpan, reversed: bool| {
            let p = doc.piece(id).unwrap();
            let pts = p.outline.span_points(span, 1.0);
            let (a, b) = (pts[0], pts[pts.len() - 1]);
            let (a, b) = if reversed { (b, a) } else { (a, b) };
            (p.arrangement.place(a), p.arrangement.place(b))
        };
        let (a0, a1) = ends(seam.a.piece, seam.a_span(), false);
        let (b0, b1) = ends(seam.b.piece, seam.b_span(), seam.reversed);
        println!(
            "  {:<24} ↔ {:<24} ends {:.0} / {:.0} mm apart",
            doc.piece(seam.a.piece).unwrap().name,
            doc.piece(seam.b.piece).unwrap().name,
            a0.distance(b0) * 1e3,
            a1.distance(b1) * 1e3
        );
    }
    Ok(())
}
