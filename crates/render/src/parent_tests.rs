//! Parenting: a clip's Motion also follows how its parent's Motion has changed since the parent's
//! first frame, through any number of parents, and not at all without or with a missing parent.

use super::*;
use filmcraft_project::{Keyframe, Label, Param, SequenceSettings, TrackKind};
use filmcraft_time::{FrameRate, TICKS_PER_SECOND, TimeRange};

const FPS: FrameRate = FrameRate::FPS_24;

fn clip(p: &mut Project) -> TrackItem {
    let adj = p.add_item("a", Label::Iris, ItemKind::AdjustmentLayer { width: 200, height: 100, rate: FPS, duration: Tick(TICKS_PER_SECOND * 10) }, None);
    let mut ti = p.make_track_item(adj, TrackKind::Video, Tick::ZERO, TimeRange::new(Tick::ZERO, Tick(TICKS_PER_SECOND * 10)), FPS).unwrap();
    for e in &mut ti.effects {
        filmcraft_project::resolve_auto_points(e, (200, 100), (200, 100));
    }
    ti
}

/// `param` of Motion runs from `from` (first frame) to `to` (last frame).
fn animate(it: &mut TrackItem, param: &str, from: ParamValue, to: ParamValue) {
    let (a, b) = (it.moving_source_time_at(it.start), it.moving_source_time_at(it.end() - Tick(1)));
    let e = it.effects.iter_mut().find(|e| e.effect == "motion").unwrap();
    e.params.insert(param.into(), Param { value: from.clone(), keyframes: vec![Keyframe::new(a, from), Keyframe::new(b, to)] });
}

fn centre(seq: &Sequence, it: &TrackItem, at: Tick) -> Vec2 {
    motion_matrix(seq, it, (200, 100), None, it.effect_time_at(at)).apply(Vec2::new(100.0, 50.0))
}

fn scene(parents: usize) -> (Project, ItemId, Vec<TrackItem>) {
    let mut p = Project::new("parent");
    let sid = p.new_sequence("s", SequenceSettings { width: 200, height: 100, ..Default::default() }, parents + 1, 0, None);
    let items = (0..=parents).map(|_| clip(&mut p)).collect();
    (p, sid, items)
}

fn put(p: &mut Project, sid: ItemId, items: Vec<TrackItem>) {
    let q = p.sequence_mut(sid).unwrap();
    for (i, it) in items.into_iter().enumerate() {
        q.video_tracks[i].items.push(it);
    }
}

#[test]
fn a_child_moves_with_its_parents_motion() {
    let (mut p, sid, mut v) = scene(1);
    animate(&mut v[1], "position", ParamValue::Vec2(Vec2::new(100.0, 50.0)), ParamValue::Vec2(Vec2::new(160.0, 70.0)));
    v[0].parent = Some(v[1].id);
    let child = v[0].clone();
    put(&mut p, sid, v);
    let seq = p.sequence(sid).unwrap();
    let end = Tick(TICKS_PER_SECOND * 10 - 1);
    let c0 = centre(seq, &child, Tick::ZERO);
    let c1 = centre(seq, &child, end);
    assert!((c0.x - 100.0).abs() < 1e-6 && (c0.y - 50.0).abs() < 1e-6, "no jump at the parent's first frame: {c0:?}");
    assert!((c1.x - 160.0).abs() < 1e-3 && (c1.y - 70.0).abs() < 1e-3, "follows the parent: {c1:?}");
}

#[test]
fn a_clip_without_a_parent_or_with_a_missing_one_is_unchanged() {
    let (mut p, sid, mut v) = scene(1);
    animate(&mut v[1], "position", ParamValue::Vec2(Vec2::new(100.0, 50.0)), ParamValue::Vec2(Vec2::new(160.0, 70.0)));
    let plain = v[0].clone();
    v[0].parent = Some(filmcraft_project::ClipId(987_654));
    let orphan = v[0].clone();
    put(&mut p, sid, v);
    let seq = p.sequence(sid).unwrap();
    let end = Tick(TICKS_PER_SECOND * 10 - 1);
    assert_eq!(centre(seq, &plain, end), centre(seq, &orphan, end));
}

#[test]
fn parents_chain_and_a_parents_rotation_swings_the_child_about_it() {
    let (mut p, sid, mut v) = scene(2);
    // the grandparent moves 30 right, the parent turns 90° about the frame centre
    animate(&mut v[2], "position", ParamValue::Vec2(Vec2::new(100.0, 50.0)), ParamValue::Vec2(Vec2::new(130.0, 50.0)));
    animate(&mut v[1], "rotation", ParamValue::Float(0.0), ParamValue::Float(90.0));
    v[1].parent = Some(v[2].id);
    v[0].parent = Some(v[1].id);
    // the child sits 40 right of the centre
    v[0].effect_mut("motion").unwrap().params.get_mut("position").unwrap().value = ParamValue::Vec2(Vec2::new(140.0, 50.0));
    let child = v[0].clone();
    put(&mut p, sid, v);
    let seq = p.sequence(sid).unwrap();
    let c0 = centre(seq, &child, Tick::ZERO);
    assert!((c0.x - 140.0).abs() < 1e-6 && (c0.y - 50.0).abs() < 1e-6, "{c0:?}");
    let c1 = centre(seq, &child, Tick(TICKS_PER_SECOND * 10 - 1));
    // turned 90° about the parent's centre (100, 50) the child is 40 below it, then 30 to the right
    assert!((c1.x - 130.0).abs() < 1e-2 && (c1.y - 90.0).abs() < 1e-2, "{c1:?}");
}
