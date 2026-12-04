//! Offline golden oracle tests cross-checked live against:
//! - NumPy 2.5.1
//! - Awkward Array 2.12.0
//! - Coffea 2026.7.0
//! - Vector 1.8.1
//!
//! All expected values below were computed directly in that Python environment and baked
//! into pure-Rust assertions so `cargo test --offline` validates numerical and semantic
//! parity deterministically in every CI environment.

use std::f64::consts::PI;

use hep_columns::analysis::{LumiMask, PackedSelection, Weights};
use hep_columns::angles::{
    delta_eta, delta_phi, delta_phi_slice, delta_phi_to_event, delta_r, delta_r2, delta_r_slice,
    delta_rapidity_phi,
};
use hep_columns::bits::{bit_and, shift_right};
use hep_columns::hist::{searchsorted_left, searchsorted_right};
use hep_columns::lists::{
    argsort_asc, argsort_desc, cartesian, children, clip_slice, combinations, concat_events,
    disjoint_pair_of_pairs, distinct_parent, has_ancestor, join, pair_count, pairs, take_indices,
    take_one, take_values, take_values_or, triplets,
};
use hep_columns::reduce::{
    argmax, argmin, max, mean, min, nan_argmax, nan_argmin, nan_max, nan_min, ptp, std, var,
};
use hep_columns::tables::{
    any_within_dr, count_within_dr, match_unique, min_dr, nearest, nearest_self, nearest_within,
    none_within_dr, ranked_farthest, ranked_nearest, Match,
};
use hep_columns::vectors::{
    cross_pair_masses, ht, mass_per_event, mht, pair_mass, pair_masses, pair_sum, sum_per_event,
    transverse_mass, transverse_mass_slice, triplet_masses, Momentum, Particles,
};

fn assert_close(got: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got:?}, expected {expected:?}, diff = {:e} (tol = {:e})",
        (got - expected).abs(),
        tol
    );
}

#[test]
fn oracle_angles_delta_phi_and_delta_r() {
    // Verified against Coffea 2026.7.0 `(a - b + pi) % (2*pi) - pi` and Vector 1.8.1 `deltaphi`.
    let next_pi = PI.next_up(); // 3.1415926535897936
    let prev_pi = PI.next_down(); // 3.1415926535897927

    assert_eq!(delta_phi(0.0, PI), -PI);
    assert_eq!(delta_phi(PI, 0.0), -PI);
    assert_eq!(delta_phi(0.0, next_pi), PI);
    assert_eq!(delta_phi(0.0, -next_pi), -PI);
    assert_eq!(delta_phi(0.5, 0.5), 0.0);
    assert_eq!(delta_phi(prev_pi, -prev_pi), 0.0);

    assert_eq!(delta_phi(3.1, -3.1), -0.08318530717958694);
    assert_eq!(delta_phi(-3.1, 3.1), 0.08318530717958605);
    assert_eq!(delta_phi(1.2, -2.5), -2.583185307179586);
    assert_eq!(delta_phi(10.0, -7.0), -1.8495559215387587);

    // Slice and broadcast kernels match scalar bit-for-bit.
    let a = [0.0, 3.1, -3.1, 10.0];
    let b = [PI, -3.1, 3.1, -7.0];
    let dp_slice = delta_phi_slice(&a, &b);
    for i in 0..a.len() {
        assert_eq!(dp_slice[i].to_bits(), delta_phi(a[i], b[i]).to_bits());
    }
    let dp_ev = delta_phi_to_event(&[0, 2, 4], &a, &[PI, 3.1]);
    assert_eq!(dp_ev.offsets, [0, 2, 4]);
    assert_eq!(dp_ev.values[0], -PI);
    assert_eq!(dp_ev.values[2], 0.08318530717958605);

    // Verified against Vector 1.8.1 `deltaR` / `deltaR2`.
    assert_close(
        delta_r(0.5, 0.1, 0.4, 0.2),
        0.14142135623730953,
        1e-15,
        "dr 1",
    );
    assert_close(
        delta_r2(0.5, 0.1, 0.4, 0.2),
        0.02000000000000001,
        1e-15,
        "dr2 1",
    );
    assert_close(
        delta_r(0.0, 3.1, 0.3, -3.1),
        0.3113194425835981,
        1e-15,
        "dr 2",
    );
    assert_close(
        delta_r2(0.0, 3.1, 0.3, -3.1),
        0.09691979533056223,
        1e-15,
        "dr2 2",
    );
    assert_close(
        delta_r(-1.5, 2.8, 1.2, -2.7),
        2.81129493745889,
        1e-15,
        "dr 3",
    );
    assert_close(
        delta_r2(-1.5, 2.8, 1.2, -2.7),
        7.9033792253819835,
        1e-15,
        "dr2 3",
    );

    assert_eq!(delta_eta(0.5, -1.25), 1.75);
    assert_close(
        delta_rapidity_phi(0.0, 3.1, 0.3, -3.1),
        0.3113194425835981,
        1e-15,
        "dy_phi",
    );

    let drs = delta_r_slice(
        &[0.5, 0.0, -1.5],
        &[0.1, 3.1, 2.8],
        &[0.4, 0.3, 1.2],
        &[0.2, -3.1, -2.7],
    );
    assert_close(drs[0], 0.14142135623730953, 1e-15, "dr_slice 0");
    assert_close(drs[1], 0.3113194425835981, 1e-15, "dr_slice 1");
    assert_close(drs[2], 2.81129493745889, 1e-15, "dr_slice 2");
}

#[test]
fn oracle_momentum_kinematics_products_boosts_and_spacelike() {
    // Verified against Vector 1.8.1:
    // p_a = vector.obj(pt=35.4, eta=1.25, phi=0.73, mass=4.18)
    // p_b = vector.obj(pt=22.7, eta=-0.85, phi=-2.41, mass=0.105658)
    // parent = p_a + p_b
    let a = Momentum::from_detector(35.4, 1.25, 0.73, 4.18);
    let b = Momentum::from_detector(22.7, -0.85, -2.41, 0.105658);
    let parent = a.plus(b);

    // Components & scalar properties of `a`
    assert_close(a.e, 66.98076098528347, 1e-12, "a.e");
    assert_close(a.px, 26.379173843008413, 1e-12, "a.px");
    assert_close(a.py, 23.607185079130904, 1e-12, "a.py");
    assert_close(a.pz, 56.70793544264922, 1e-12, "a.pz");
    assert_close(a.mass(), 4.18, 1e-11, "a.mass");
    assert_close(a.pt(), 35.4, 1e-12, "a.pt");
    assert_close(a.phi(), 0.73, 1e-12, "a.phi");
    assert_close(a.eta(), 1.25, 1e-12, "a.eta");
    assert_close(a.theta(), 0.5580607124447663, 1e-12, "a.theta");
    assert_close(a.rapidity(), 1.2441328921702512, 1e-12, "a.rapidity");
    assert_close(a.mt(), 35.64593104408973, 1e-12, "a.mt");
    assert_close(a.et(), 35.469134761195555, 1e-12, "a.et");
    assert_close(a.beta(), 0.9980508472602724, 1e-12, "a.beta");
    assert_close(a.gamma(), 16.024105498871645, 1e-11, "a.gamma");

    // Parent sum properties
    assert_close(parent.e, 98.38708996147909, 1e-12, "parent.e");
    assert_close(parent.mass(), 91.06832707023916, 1e-12, "parent.mass");
    assert_close(parent.pt(), 12.700080248438098, 1e-12, "parent.pt");
    assert_close(parent.phi(), 0.7271533038117801, 1e-12, "parent.phi");
    assert_close(parent.eta(), 1.7383980991746857, 1e-12, "parent.eta");
    assert_close(parent.theta(), 0.3480470547355394, 1e-12, "parent.theta");
    assert_close(
        parent.rapidity(),
        0.37204531702954974,
        1e-12,
        "parent.rapidity",
    );
    assert_close(parent.mt(), 91.94961790942267, 1e-12, "parent.mt");
    assert_close(parent.et(), 33.55615781313039, 1e-12, "parent.et");
    assert_close(parent.beta(), 0.3784724198510179, 1e-12, "parent.beta");
    assert_close(parent.gamma(), 1.0803656235564216, 1e-12, "parent.gamma");

    // 4D dot, 3D dot, 3D cross, 3D unit
    assert_close(a.dot(b), 4137.978315879545, 1e-10, "a.dot(b)");
    assert_close(a.dot3(b), -2034.3585012998044, 1e-10, "a.dot3(b)");
    let c3 = a.cross3(b);
    assert_close(c3[0], 347.60162778531196, 1e-11, "cross3.x");
    assert_close(c3[1], -385.3431723630731, 1e-11, "cross3.y");
    assert_close(c3[2], -1.2798240306304365, 1e-11, "cross3.z");
    let u3 = a.unit3();
    assert_close(u3[0], 0.39460123934947117, 1e-12, "unit3.x");
    assert_close(u3[1], 0.35313556615596503, 1e-12, "unit3.y");
    assert_close(u3[2], 0.8482836399575128, 1e-12, "unit3.z");

    // Lorentz boost by beta3 = (0.2, -0.15, 0.5)
    let boosted = a.boost(0.2, -0.15, 0.5);
    assert_close(boosted.e, 117.0702046196048, 1e-11, "boost.e");
    assert_close(boosted.px, 46.503312595893476, 1e-11, "boost.px");
    assert_close(boosted.py, 8.51408101446711, 1e-11, "boost.py");
    assert_close(boosted.pz, 107.01828232486187, 1e-11, "boost.pz");
    assert_close(boosted.mass(), a.mass(), 1e-10, "boost mass invariant");

    // Boost to rest frame of parent (`vector.boostCM_of`)
    let cm = a.boost_to_rest_of(parent);
    assert_close(cm.e, 45.630032411537876, 1e-11, "cm.e");
    assert_close(cm.px, 20.739673714802116, 1e-11, "cm.px");
    assert_close(cm.py, 18.589135353954862, 1e-11, "cm.py");
    assert_close(cm.pz, 35.90177487080393, 1e-11, "cm.pz");
    let b_cm = b.boost_to_rest_of(parent);
    assert_close(cm.px + b_cm.px, 0.0, 1e-11, "cm balance px");
    assert_close(cm.py + b_cm.py, 0.0, 1e-11, "cm balance py");
    assert_close(cm.pz + b_cm.pz, 0.0, 1e-11, "cm balance pz");

    // Spacelike from_detector: pt=0, mass=-3 -> E=0.0 (clamped, not NaN!), matching Vector 1.8.1.
    let space0 = Momentum::from_detector(0.0, 0.0, 0.0, -3.0);
    assert_eq!(space0.e, 0.0);
    assert_eq!(space0.px, 0.0);
    assert_eq!(space0.py, 0.0);
    assert_eq!(space0.pz, 0.0);
    assert_eq!(space0.mass(), 0.0);

    // Spacelike with p > |m|: pt=4, mass=-3 -> E = sqrt(16 - 9) = sqrt(7), mass = -3.0.
    let space4 = Momentum::from_detector(4.0, 0.0, 0.0, -3.0);
    assert_close(space4.e, 2.6457513110645907, 1e-14, "spacelike pt=4 E");
    assert_close(space4.mass(), -3.0, 1e-14, "spacelike pt=4 mass");
}

#[test]
fn oracle_two_body_transverse_mass() {
    assert_close(
        transverse_mass(40.0, 0.3, 55.0, -2.5),
        92.44337888103234,
        1e-13,
        "mt 1",
    );
    assert_close(
        transverse_mass(35.0, 1.0, 35.0, 1.0 - PI),
        70.0,
        1e-13,
        "mt back-to-back",
    );
    assert_eq!(transverse_mass(25.0, 0.5, 60.0, 0.5), 0.0);

    let sl = transverse_mass_slice(
        &[40.0_f64, 35.0, 25.0],
        &[0.3, 1.0, 0.5],
        &[55.0, 35.0, 60.0],
        &[-2.5, 1.0 - PI, 0.5],
    );
    assert_close(sl[0], 92.44337888103234, 1e-13, "mt_slice 0");
    assert_close(sl[1], 70.0, 1e-13, "mt_slice 1");
    assert_eq!(sl[2], 0.0);
}

#[test]
fn oracle_jagged_vectors_sums_pairs_triplets_cross_and_mht() {
    // 3 events: 4 jets, 0 jets, 2 jets
    let j_off = [0, 4, 4, 6];
    let j_pt = [50.0, 35.0, 28.0, 22.0, 75.0, 42.0];
    let j_eta = [0.5, -1.1, 1.8, -0.3, -0.6, 0.9];
    let j_phi = [0.2, 2.8, -1.9, -2.9, 1.1, -2.0];
    let j_mass = [6.0, 4.5, 3.2, 2.8, 8.0, 5.1];

    // 3 events: 2 leptons, 1 lepton, 1 lepton
    let l_off = [0, 2, 3, 4];
    let l_pt = [45.0, 25.0, 30.0, 52.0];
    let l_eta = [-0.4, 1.2, 0.1, -0.5];
    let l_phi = [-2.5, 0.8, 1.5, 0.9];
    let l_mass = [0.105658, 0.105658, 0.000511, 0.105658];

    // sum_per_event
    let sums: Vec<Momentum> = sum_per_event(&j_off, &j_pt, &j_eta, &j_phi, Some(&j_mass)).collect();
    assert_close(sums[0].e, 225.50627314955406, 1e-11, "sum0.e");
    assert_close(sums[0].px, -14.387640536810036, 1e-12, "sum0.px");
    assert_close(sums[0].py, -10.101835902745478, 1e-12, "sum0.py");
    assert_close(sums[0].pz, 54.988537431183076, 1e-11, "sum0.pz");
    assert_close(sums[0].mass(), 217.99148765985842, 1e-11, "sum0.mass");
    assert_eq!(sums[1], Momentum::default());
    assert_close(sums[2].e, 149.67438966400613, 1e-11, "sum2.e");
    assert_close(sums[2].mass(), 145.8988972265147, 1e-11, "sum2.mass");

    // pair_masses
    let pm = pair_masses(&j_off, &j_pt, &j_eta, &j_phi, Some(&j_mass));
    let pm_exp = [
        110.15126428299813,
        83.90732638631705,
        72.23707626994721,
        134.00139664170857,
        28.81212922360075,
        67.01119285133804,
        145.8988972265147,
    ];
    assert_eq!(pm.offsets, [0, 6, 6, 7]);
    for (i, (&got, &exp)) in pm.values.iter().zip(&pm_exp).enumerate() {
        assert_close(got, exp, 1e-11, &format!("pair_mass[{i}]"));
    }

    // triplet_masses
    let tm = triplet_masses(&j_off, &j_pt, &j_eta, &j_phi, Some(&j_mass));
    let tm_exp = [
        192.51915423243304,
        134.60143016168342,
        129.2093439991448,
        152.44239259367845,
    ];
    assert_eq!(tm.offsets, [0, 4, 4, 4]);
    for (i, (&got, &exp)) in tm.values.iter().zip(&tm_exp).enumerate() {
        assert_close(got, exp, 1e-11, &format!("triplet_mass[{i}]"));
    }

    // cross_pair_masses (jets x leptons)
    let cart = cartesian(&j_off, &l_off);
    let cm = cross_pair_masses(
        &cart,
        &j_pt,
        &j_eta,
        &j_phi,
        Some(&j_mass),
        &l_pt,
        &l_eta,
        &l_phi,
        Some(&l_mass),
    );
    let cm_exp = [
        102.87960185328653,
        33.75544810987561,
        47.377441854138766,
        97.87411271477286,
        97.19710795719483,
        54.23053088596986,
        13.80534337082335,
        59.52976034989045,
        17.339683351283178,
        116.99399971846546,
    ];
    assert_eq!(cm.offsets, [0, 8, 8, 10]);
    for (i, (&got, &exp)) in cm.values.iter().zip(&cm_exp).enumerate() {
        assert_close(got, exp, 1e-11, &format!("cross_pair_mass[{i}]"));
    }

    // Particles view matches free functions bit-for-bit
    let jets_v = Particles::new(&j_off, &j_pt, &j_eta, &j_phi, Some(&j_mass));
    let leps_v = Particles::new(&l_off, &l_pt, &l_eta, &l_phi, Some(&l_mass));
    assert_eq!(jets_v.cross_pair_masses(leps_v), cm);
    assert_eq!(jets_v.ht(), ht(&j_off, &j_pt));
    assert_eq!(jets_v.ht(), [135.0, 0.0, 117.0]);

    // mht: empty event has positive zero (0.0, 0.0) -> phi == 0.0 (not -pi from -0.0).
    let mhts = mht(&j_off, &j_pt, &j_phi);
    assert_close(mhts[0].px, 14.387640536810036, 1e-12, "mht0.px");
    assert_close(mhts[0].py, 10.101835902745478, 1e-12, "mht0.py");
    assert_close(mhts[0].pt(), 17.579854630299334, 1e-12, "mht0.pt");
    assert_close(mhts[0].phi(), 0.6121467021715241, 1e-12, "mht0.phi");
    assert_eq!(mhts[1].px, 0.0);
    assert_eq!(mhts[1].py, 0.0);
    assert_eq!(mhts[1].pt(), 0.0);
    assert_eq!(mhts[1].phi(), 0.0);
    assert_close(mhts[2].px, -16.54154197193832, 1e-12, "mht2.px");
    assert_close(mhts[2].py, -28.650060077929027, 1e-12, "mht2.py");
    assert_close(mhts[2].pt(), 33.08245083542541, 1e-12, "mht2.pt");
    assert_close(mhts[2].phi(), -2.0944061513478944, 1e-12, "mht2.phi");
}

#[test]
fn oracle_order_argsort_extrema_and_reduce_stats() {
    // Verified against Awkward 2.12.0 & NumPy 2.5.1:
    // arr = [[3.0, nan, 1.0, 3.0, -2.0], [], [nan, 5.0], [nan]]
    let off = [0, 5, 5, 7, 8];
    let vals = [3.0, f64::NAN, 1.0, 3.0, -2.0, f64::NAN, 5.0, f64::NAN];

    // argsort_asc / argsort_desc: stable, NaN first in BOTH directions (Awkward 2.12.0).
    let ord_asc = argsort_asc(&off, &vals);
    let ord_desc = argsort_desc(&off, &vals);
    assert_eq!(ord_asc.local_indices, [1, 4, 2, 0, 3, 0, 1, 0]);
    assert_eq!(ord_desc.local_indices, [1, 0, 3, 2, 4, 0, 1, 0]);

    // argmin / argmax match Awkward `ak.argmin` / `ak.argmax` (leading NaN sticky).
    assert_eq!(argmin(&off, &vals), [Some(4), None, Some(0), Some(0)]);
    assert_eq!(argmax(&off, &vals), [Some(0), None, Some(0), Some(0)]);

    // nan_argmin / nan_argmax match Awkward `ak.nanargmin` / `ak.nanargmax`.
    assert_eq!(nan_argmin(&off, &vals), [Some(4), None, Some(1), None]);
    assert_eq!(nan_argmax(&off, &vals), [Some(0), None, Some(1), None]);

    // nan_min / nan_max match Awkward `ak.nanmin` / `ak.nanmax`.
    assert_eq!(nan_min(&off, &vals), [Some(-2.0), None, Some(5.0), None]);
    assert_eq!(nan_max(&off, &vals), [Some(3.0), None, Some(5.0), None]);

    // min / max: deliberate IEEE-safe NaN propagation (matching np.min/np.max, never leaking ±inf).
    let mins = min(&off, &vals);
    let maxs = max(&off, &vals);
    assert!(mins[0].unwrap().is_nan());
    assert_eq!(mins[1], None);
    assert!(mins[2].unwrap().is_nan());
    assert!(mins[3].unwrap().is_nan());
    assert!(maxs[0].unwrap().is_nan());
    assert_eq!(maxs[1], None);
    assert!(maxs[2].unwrap().is_nan());
    assert!(maxs[3].unwrap().is_nan());

    // Descriptive statistics: [[10, 20, 30, 40], [], [5], [1e9+1, 1e9+2, 1e9+3]]
    let coff = [0, 4, 4, 5, 8];
    let cvals = [10.0, 20.0, 30.0, 40.0, 5.0, 1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0];
    assert_eq!(
        min(&coff, &cvals),
        [Some(10.0), None, Some(5.0), Some(1e9 + 1.0)]
    );
    assert_eq!(
        max(&coff, &cvals),
        [Some(40.0), None, Some(5.0), Some(1e9 + 3.0)]
    );
    assert_eq!(
        mean(&coff, &cvals),
        [Some(25.0), None, Some(5.0), Some(1e9 + 2.0)]
    );

    let v0 = var(&coff, &cvals, 0);
    assert_eq!(v0[0], Some(125.0));
    assert_eq!(v0[1], None);
    assert_eq!(v0[2], Some(0.0));
    assert_close(v0[3].unwrap(), 2.0 / 3.0, 1e-15, "var0 large offset");

    let v1 = var(&coff, &cvals, 1);
    assert_close(v1[0].unwrap(), 166.66666666666666, 1e-13, "var1[0]");
    assert_eq!(v1[1], None);
    assert_eq!(v1[2], None);
    assert_close(v1[3].unwrap(), 1.0, 1e-15, "var1[3]");

    let s0 = std(&coff, &cvals, 0);
    assert_close(s0[0].unwrap(), 11.180339887498949, 1e-14, "std0[0]");
    assert_eq!(s0[1], None);
    assert_eq!(s0[2], Some(0.0));
    assert_close(s0[3].unwrap(), 0.816496580927726, 1e-15, "std0[3]");

    let s1 = std(&coff, &cvals, 1);
    assert_close(s1[0].unwrap(), 12.909944487358056, 1e-14, "std1[0]");
    assert_eq!(s1[1], None);
    assert_eq!(s1[2], None);
    assert_close(s1[3].unwrap(), 1.0, 1e-15, "std1[3]");

    assert_eq!(ptp(&coff, &cvals), [Some(30.0), None, Some(0.0), Some(2.0)]);
}

#[test]
fn oracle_take_join_concat_combinatorics_and_genpart() {
    // take_indices / take_values / take_values_or / take_one
    let off = [0, 3, 3, 5];
    let vals = [10, 20, 30, 40, 50];
    let pos_off = [0, 3, 4, 6];
    let pos_i64 = [2_i64, -1, 5, 0, 1, 0];
    let taken = take_indices(&off, &pos_off, &pos_i64);
    assert_eq!(taken.values, [Some(2), None, None, None, Some(4), Some(3)]);
    assert_eq!(
        take_indices(&off, &pos_off, &[2_i16, -1, 5, 0, 1, 0]).values,
        taken.values
    );
    let tv = take_values(&off, &vals, &pos_off, &[2_i16, -1, 5, 0, 1, 0]);
    assert_eq!(tv.values, [Some(30), None, None, None, Some(50), Some(40)]);
    let tvor = take_values_or(&off, &vals, &pos_off, &[2_i16, -1, 5, 0, 1, 0], -99);
    assert_eq!(tvor.values, [30, -99, -99, -99, 50, 40]);
    assert_eq!(
        take_one(&off, &vals, &[Some(2), None, Some(1)]),
        [Some(30), None, Some(50)]
    );

    // join (axis=1) & concat_events (axis=0)
    let a_off = [0, 3, 3, 5];
    let a_val = [10, 20, 30, 40, 50];
    let b_off = [0, 1, 3, 3];
    let b_val = [100, 200, 300];
    let joined = join(&[(&a_off[..], &a_val[..]), (&b_off[..], &b_val[..])]).unwrap();
    assert_eq!(joined.offsets, [0, 4, 6, 8]);
    assert_eq!(joined.values, [10, 20, 30, 100, 200, 300, 40, 50]);

    let stacked = concat_events(&[(&a_off[..], &a_val[..]), (&b_off[..], &b_val[..])]);
    assert_eq!(stacked.offsets, [0, 3, 3, 5, 6, 8, 8]);
    assert_eq!(stacked.values, [10, 20, 30, 40, 50, 100, 200, 300]);

    // pairs / triplets / combinations(4) / cartesian / disjoint_pair_of_pairs
    let c_off = [0, 5, 8, 12]; // event lengths: 5, 3, 4
    let p = pairs(&c_off);
    assert_eq!(p.offsets, [0, 10, 13, 19]);
    assert_eq!(p.first.len(), pair_count(&c_off));
    assert_eq!(p.second.len(), 19);

    let t = triplets(&c_off);
    assert_eq!(t.offsets, [0, 10, 11, 15]);
    assert_eq!((t.first[10], t.second[10], t.third[10]), (5, 6, 7));

    let c4 = combinations(&c_off, 4);
    assert_eq!(c4.offsets, [0, 5, 5, 6]);
    assert_eq!(
        c4.values,
        vec![
            vec![0, 1, 2, 3],
            vec![0, 1, 2, 4],
            vec![0, 1, 3, 4],
            vec![0, 2, 3, 4],
            vec![1, 2, 3, 4],
            vec![8, 9, 10, 11],
        ]
    );

    let cart = cartesian(&[0, 2, 2, 3], &[0, 3, 4, 5]);
    assert_eq!(cart.offsets, [0, 6, 6, 7]);
    assert_eq!(cart.left, [0, 0, 0, 1, 1, 1, 2]);
    assert_eq!(cart.right, [0, 1, 2, 0, 1, 2, 4]);

    let dpp = disjoint_pair_of_pairs(&c_off);
    // 3*C(5,4)=15, 3*C(3,4)=0, 3*C(4,4)=3
    assert_eq!(dpp.offsets, [0, 15, 15, 18]);
    assert_eq!(
        &dpp[2],
        &[([8, 9], [10, 11]), ([8, 10], [9, 11]), ([8, 11], [9, 10]),]
    );

    // GenPart genealogy: distinct_parent, has_ancestor, children
    // 0: proton(2212, -1) -> 1: t(6, 0) -> 2: t(6, 1) -> 3: t(6, 2)
    // -> 4: W+(24, 3) -> 5: W+(24, 4) -> 7: mu+(-13, 5), 8: numu(14, 5)
    // and 3 -> 6: b(5, 3)
    let g_off = [0, 9];
    let pdg = [2212, 6, 6, 6, 24, 24, 5, -13, 14];
    let mom: [i16; 9] = [-1, 0, 1, 2, 3, 4, 3, 5, 5];

    let dp = distinct_parent(&g_off, &mom, &pdg);
    assert_eq!(
        dp.values,
        [
            None,
            Some(0),
            Some(0),
            Some(0),
            Some(3),
            Some(3),
            Some(3),
            Some(5),
            Some(5)
        ]
    );

    let from_top = has_ancestor(&g_off, &mom, &pdg, 6, true);
    assert_eq!(
        from_top.values,
        [false, false, true, true, true, true, true, true, true]
    );
    let from_w = has_ancestor(&g_off, &mom, &pdg, 24, false);
    assert_eq!(
        from_w.values,
        [false, false, false, false, false, true, false, true, true]
    );

    let ch = children(&g_off, &mom);
    assert_eq!(
        ch.values,
        vec![
            vec![1],
            vec![2],
            vec![3],
            vec![4, 6],
            vec![5],
            vec![7, 8],
            vec![],
            vec![],
            vec![],
        ]
    );
}

#[test]
fn oracle_tables_matching_and_overlap() {
    // Verified against Coffea 2026.7.0 `a.metric_table(b)` and `a.nearest(b, return_metric=True)`.
    let a_off = [0, 3, 3, 4];
    let a_eta = [0.0, 1.5, -2.0, 0.5];
    let a_phi = [0.0, 3.0, -1.0, 0.1];
    let b_off = [0, 3, 4, 5];
    let b_eta = [0.05, 1.52, -0.5, 0.0, 2.5];
    let b_phi = [0.02, -3.1, -1.0, 0.0, -2.5];

    let nr = nearest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi);
    assert_eq!(nr.offsets, [0, 3, 3, 4]);
    let exp_idx = [0, 1, 2, 0];
    let exp_dr = [
        0.05385164807134505,
        0.18427386349257316,
        1.5,
        3.280243893371345,
    ];
    for i in 0..4 {
        let m = nr.values[i].unwrap();
        assert_eq!(m.index, exp_idx[i]);
        assert_close(m.delta_r, exp_dr[i], 1e-14, &format!("nearest[{i}]"));
    }
    assert_eq!(
        ranked_nearest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0),
        nr
    );
    let rn1 = ranked_nearest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 1);
    assert_eq!(
        rn1.values
            .iter()
            .map(|m| m.map(|x| x.index))
            .collect::<Vec<_>>(),
        [Some(2), Some(2), Some(0), None]
    );
    let rf0 = ranked_farthest(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0);
    assert_eq!(
        rf0.values
            .iter()
            .map(|m| m.map(|x| x.index))
            .collect::<Vec<_>>(),
        [Some(1), Some(0), Some(1), Some(0)]
    );

    let nw = nearest_within(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4);
    assert!(nw.values[0].is_some());
    assert!(nw.values[1].is_some());
    assert!(nw.values[2].is_none());
    assert!(nw.values[3].is_none());

    let clean = none_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4);
    assert_eq!(clean.values, [false, false, true, true]);
    let hit = any_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 0.4);
    assert_eq!(hit.values, [true, true, false, false]);
    let cnt = count_within_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi, 1.6);
    assert_eq!(cnt.values, [2, 1, 1, 0]);
    let mdr = min_dr(&a_off, &a_eta, &a_phi, &b_off, &b_eta, &b_phi);
    for (i, (&got, &exp)) in mdr.values.iter().zip(&exp_dr).enumerate() {
        assert_close(got.unwrap(), exp, 1e-14, &format!("min_dr[{i}]"));
    }

    // nearest_self strictly excludes i == j, even when two distinct objects share (eta, phi).
    let ns = nearest_self(&[0, 4], &[0.0, 0.0, 1.0, 1.05], &[0.0, 0.0, 0.0, 0.05]);
    assert_eq!(
        ns.values[0],
        Some(Match {
            index: 1,
            delta_r: 0.0
        })
    );
    assert_eq!(
        ns.values[1],
        Some(Match {
            index: 0,
            delta_r: 0.0
        })
    );
    assert_eq!(ns.values[2].unwrap().index, 3);
    assert_close(
        ns.values[2].unwrap().delta_r,
        0.07071067811865465,
        1e-15,
        "ns[2]",
    );
    assert_eq!(ns.values[3].unwrap().index, 2);

    // match_unique resolves 1-to-1 greedily by smallest dR:
    // A0 at 0.0, A1 at 0.12; B0 at 0.10, B1 at 0.20 (threshold 0.5).
    // Closest pair is (A1, B0) with dR=0.02, then (A0, B1) with dR=0.20 (NOT B0!).
    let mu = match_unique(
        &[0, 2],
        &[0.0, 0.12],
        &[0.0, 0.0],
        &[0, 2],
        &[0.10, 0.20],
        &[0.0, 0.0],
        0.5,
    );
    assert_eq!(mu.values[1].unwrap().index, 0);
    assert_close(mu.values[1].unwrap().delta_r, 0.02, 1e-15, "mu[1]");
    assert_eq!(mu.values[0].unwrap().index, 1);
    assert_close(mu.values[0].unwrap().delta_r, 0.20, 1e-15, "mu[0]");
}

#[test]
fn oracle_hist_searchsorted_and_clip() {
    // Verified against NumPy 2.5.1 `np.searchsorted` and `np.clip`.
    let edges = [0.0, 1.0, 1.0, 2.5, 5.0];
    let q = [
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        1.0,
        1.5,
        2.5,
        5.0,
        6.0,
        f64::INFINITY,
        f64::NAN,
    ];
    assert_eq!(
        searchsorted_left(&edges, &q),
        [0, 0, 0, 1, 3, 3, 4, 5, 5, 5]
    );
    assert_eq!(
        searchsorted_right(&edges, &q),
        [0, 0, 1, 3, 3, 4, 5, 5, 5, 5]
    );

    let clip_in = [
        -5.0,
        -0.0,
        0.0,
        0.5,
        2.0,
        10.0,
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ];
    let c02 = clip_slice(&clip_in, 0.0, 2.0);
    assert_eq!(c02[0], 0.0);
    assert!(
        c02[1] == 0.0 && c02[1].is_sign_negative(),
        "np.clip preserves -0.0"
    );
    assert_eq!(c02[2], 0.0);
    assert_eq!(c02[3], 0.5);
    assert_eq!(c02[4], 2.0);
    assert_eq!(c02[5], 2.0);
    assert!(c02[6].is_nan());
    assert_eq!(c02[7], 0.0);
    assert_eq!(c02[8], 2.0);

    // Inverted bounds: np.clip(x, 2.0, 0.0) returns 0.0 for non-NaN and NaN for NaN.
    let c20 = clip_slice(&clip_in, 2.0, 0.0);
    for (i, &v) in c20.iter().enumerate() {
        if i == 6 {
            assert!(v.is_nan());
        } else {
            assert_eq!(v, 0.0);
        }
    }
}

#[test]
fn oracle_analysis_packed_selection_weights_and_lumi_mask() {
    // PackedSelection verified against Coffea 2026.7.0 `PackedSelection`.
    let mut ps = PackedSelection::new(5);
    ps.add("trig", &[true, true, true, false, true]);
    ps.add("pt", &[true, true, false, true, true]);
    ps.add("iso", &[true, false, true, true, true]);
    assert_eq!(
        ps.all(&["trig", "pt", "iso"]),
        [true, false, false, false, true]
    );
    assert_eq!(ps.any(&["trig", "pt"]), [true, true, true, true, true]);
    assert_eq!(
        ps.require(&[("trig", true), ("iso", false)]),
        [false, true, false, false, false]
    );

    let w_cf = [1.0, 2.0, 0.5, 3.0, -0.5];
    let cf = ps.cutflow(&["trig", "pt", "iso"], Some(&w_cf));
    assert_eq!(cf.iter().map(|s| s.count).collect::<Vec<_>>(), [5, 4, 3, 2]);
    let cf_sumw: Vec<f64> = cf.iter().map(|s| s.sum_weights).collect();
    assert_eq!(cf_sumw, [6.0, 3.0, 2.5, 0.5]);

    let n1 = ps.n_minus_one(&["trig", "pt", "iso"], Some(&w_cf));
    assert_eq!(n1.iter().map(|s| s.count).collect::<Vec<_>>(), [3, 3, 3]);
    let n1_sumw: Vec<f64> = n1.iter().map(|s| s.sum_weights).collect();
    assert_eq!(n1_sumw, [3.5, 1.0, 2.5]);

    // Weights verified against Coffea 2026.7.0 `Weights(4, storeIndividual=True)`.
    let mut w = Weights::new(4);
    w.add_nominal("gen", &[1.0, -2.0, 0.5, 3.0]);
    w.add(
        "pu",
        &[0.8, 1.2, 0.9, 1.1],
        &[0.9, 1.4, 1.0, 1.2],
        &[0.7, 1.0, 0.8, 1.0],
    );
    w.add_shift(
        "btag",
        &[1.0, 0.95, 1.05, 0.9],
        &[1.1, 1.05, 1.1, 1.08],
        &[0.9, 0.95, 0.9, 0.92],
    );

    let nom_exp = [0.8, -2.28, 0.47250000000000003, 2.97];
    let up_exp = [0.9, -2.66, 0.525, 3.2399999999999998];
    let down_exp = [0.7200000000000001, -2.166, 0.42524999999999996, 2.7324];
    let part_exp = [1.0, -1.9, 0.525, 2.7];

    for (i, (&g, &e)) in w.weight(None).iter().zip(&nom_exp).enumerate() {
        assert_close(g, e, 1e-14, &format!("w.nom[{i}]"));
    }
    for (i, (&g, &e)) in w.weight(Some("puUp")).iter().zip(&up_exp).enumerate() {
        assert_close(g, e, 1e-14, &format!("w.puUp[{i}]"));
    }
    for (i, (&g, &e)) in w.weight(Some("btagDown")).iter().zip(&down_exp).enumerate() {
        assert_close(g, e, 1e-14, &format!("w.btagDown[{i}]"));
    }
    for (i, (&g, &e)) in w
        .partial_weight(&["gen", "btag"], &[])
        .iter()
        .zip(&part_exp)
        .enumerate()
    {
        assert_close(g, e, 1e-14, &format!("w.inc[{i}]"));
    }
    for (i, (&g, &e)) in w
        .partial_weight(&[], &["pu"])
        .iter()
        .zip(&part_exp)
        .enumerate()
    {
        assert_close(g, e, 1e-14, &format!("w.exc[{i}]"));
    }

    // Deliberate improvement over Coffea: zero nominal weight substitutes cleanly on variation.
    let mut w0 = Weights::new(2);
    w0.add_nominal("gen", &[2.0, 3.0]);
    w0.add("pu", &[0.0, 1.5], &[0.5, 1.8], &[0.0, 1.2]);
    assert_eq!(w0.weight(None), [0.0, 4.5]);
    assert_close(w0.weight(Some("puUp"))[0], 1.0, 1e-15, "zero-nominal puUp");
    assert_close(w0.weight(Some("puUp"))[1], 5.4, 1e-14, "nonzero puUp");

    // LumiMask verified against Coffea 2026.7.0 `LumiMask`.
    let lm = LumiMask::from_ranges(&[
        (273158, 1, 100),
        (273158, 101, 200),
        (273158, 300, 350),
        (273302, 10, 20),
    ]);
    assert_eq!(
        lm.mask(
            &[273158, 273158, 273158, 273158, 273302, 273302, 999999],
            &[1, 150, 250, 350, 10, 21, 1],
        ),
        [true, true, false, true, true, false, false]
    );
}

#[test]
fn v1_0_prelude_and_stability_contract() {
    use hep_columns::prelude::*;

    // 1. Prelude re-exports: layout helpers, views, plans, kinematics, directions, analysis types.
    let offsets = counts_to_offsets(&[3_u32, 0, 2]);
    let pt = [65.0_f64, 22.0, 41.0, 120.0, 35.0];
    let eta = [0.5_f64, -1.0, 0.2, 0.8, -0.4];
    let phi = [0.3_f64, 2.0, -1.5, 0.1, -2.8];
    let mass = [2.0_f64, 1.0, 3.0, 4.0, 2.5];

    assert_eq!(events(&offsets), 3);
    assert_eq!(counts(&offsets), [3, 0, 2]);
    assert_eq!(members(&offsets, 0), 0..3);
    assert_eq!(members(&offsets, 1), 3..3);

    let view: JaggedSlice<'_, f64> = JaggedSlice::new(&offsets, &pt);
    let sel: Selection =
        hep_columns::lists::select_mask(&offsets, &[true, false, true, true, false]);
    let filtered: Jagged<f64> = view.apply(&sel);
    assert_eq!(filtered.offsets, [0, 2, 2, 3]);
    assert_eq!(filtered.values, [65.0, 41.0, 120.0]);

    let ord: Order = view.argsort_desc();
    assert_eq!(ord.local_indices, [0, 2, 1, 0, 1]);

    let particles: Particles<'_, f64> = Particles::new(&offsets, &pt, &eta, &phi, Some(&mass));
    let owned: OwnedParticles<f64> = particles.apply(&sel);
    assert_eq!(owned.len(), 3);
    let _t: Transverse = Transverse::from_pt_phi(40.0, 0.0);
    let _p_triplets: Triplets = particles.triplets();
    let _p_cart: CartesianPairs = particles.cartesian(owned.as_view());

    fn assert_traits<F: Float, I: IndexValue, B: BitInt>() {}
    assert_traits::<f32, i16, u8>();
    assert_traits::<f64, Option<usize>, i64>();

    let mut ps = PackedSelection::new(2);
    ps.add("ok", &[true, false]);
    let cf: Vec<CutflowStep> = ps.cutflow(&["ok"], None);
    assert_eq!(cf.len(), 2);
    let mut w = Weights::new(2);
    w.add_nominal("gen", &[1.0, 2.0]);
    let stats: WeightStats = w.stats(None);
    assert_eq!(stats.count, 2);
    let lumi = LumiMask::from_ranges(&[(1, 1, 10)]);
    assert!(lumi.contains(1, 5));

    // 2. #[non_exhaustive] error enums require wildcard arms downstream.
    let layout_err: LayoutError = hep_columns::validate_offsets(&[], 0).unwrap_err();
    match layout_err {
        LayoutError::EmptyOffsets => {}
        _ => unreachable!("unexpected LayoutError variant: {layout_err:?}"),
    }

    #[cfg(feature = "hist")]
    {
        let mut h = hep_hist::Histogram::zeros(
            vec![hep_hist::Axis::regular(2, 0.0, 2.0)],
            hep_hist::StorageType::Double,
        )
        .unwrap();
        let hist_err: hep_columns::hist::HistFillError =
            hep_columns::hist::fill_histogram_1d(&mut h, &[0.5, 1.5], Some(&[1.0])).unwrap_err();
        match hist_err {
            hep_columns::hist::HistFillError::LengthMismatch {
                expected: 2,
                actual: 1,
            } => {}
            _ => unreachable!("unexpected HistFillError variant: {hist_err:?}"),
        }
    }

    #[cfg(feature = "root")]
    {
        let flat_val = hep_root::Values {
            kind: hep_root::columns::Kind::F32,
            bytes: vec![0; 4],
            counts: None,
        };
        let root_err: hep_columns::root::RootColumnError =
            hep_columns::root::offsets(&flat_val).unwrap_err();
        match root_err {
            hep_columns::root::RootColumnError::ExpectedJagged => {}
            _ => unreachable!("unexpected RootColumnError variant: {root_err:?}"),
        }
    }

    // 3. bits::{bit_and, shift_right} across signed and unsigned BitInt widths.
    assert_eq!(bit_and(0b1011_u8, 0b0110_u8), 0b0010_u8);
    assert_eq!(bit_and(0b1011_u16, 0b0110_u16), 0b0010_u16);
    assert_eq!(bit_and(0b1011_u32, 0b0110_u32), 0b0010_u32);
    assert_eq!(bit_and(0b1011_u64, 0b0110_u64), 0b0010_u64);
    assert_eq!(bit_and(-1_i8, 0x0f_i8), 0x0f_i8);
    assert_eq!(bit_and(-1_i16, 0x00ff_i16), 0x00ff_i16);
    assert_eq!(bit_and(-1_i32, 0x00ff_i32), 0x00ff_i32);
    assert_eq!(bit_and(11_i64, 2_i64), 2_i64);

    assert_eq!(shift_right(0x80_u8, 7), 1_u8);
    assert_eq!(shift_right(0xff_u8, 8), 0_u8);
    assert_eq!(shift_right(0x8000_u16, 15), 1_u16);
    assert_eq!(shift_right(u32::MAX, 31), 1_u32);
    assert_eq!(shift_right(u64::MAX, 63), 1_u64);
    assert_eq!(shift_right(u64::MAX, 64), 0_u64);
    assert_eq!(shift_right(-8_i8, 1), -4_i8);
    assert_eq!(shift_right(-1_i8, 8), -1_i8);
    assert_eq!(shift_right(-8_i16, 1), -4_i16);
    assert_eq!(shift_right(-8_i32, 1), -4_i32);
    assert_eq!(shift_right(11_i64, 1), 5_i64);
    assert_eq!(shift_right(-1_i64, 70), -1_i64);

    // 4. lists::{pairs, take_indices} with typed Pairs and generic IndexValue + offsets[0] > 0.
    let p: Pairs = pairs(&offsets);
    assert_eq!(p.offsets, [0, 3, 3, 4]);
    assert_eq!(p.first, [0, 0, 1, 3]);
    assert_eq!(p.second, [1, 2, 2, 4]);
    assert_eq!(p.len(), pair_count(&offsets));

    assert_eq!(
        take_indices(&offsets, &[0, 2, 2, 3], &[2_i16, -1, 1]).values,
        [Some(2), None, Some(4)]
    );
    assert_eq!(
        take_indices(&offsets, &[0, 2, 2, 3], &[2_i32, -1, 1]).values,
        [Some(2), None, Some(4)]
    );
    assert_eq!(
        take_indices(&offsets, &[0, 2, 2, 3], &[2_i64, -1, 1]).values,
        [Some(2), None, Some(4)]
    );
    assert_eq!(
        take_indices(&offsets, &[0, 2, 2, 3], &[2_usize, 99, 1]).values,
        [Some(2), None, Some(4)]
    );
    assert_eq!(
        take_indices(&offsets, &[0, 2, 2, 3], &[Some(2), None, Some(1)]).values,
        [Some(2), None, Some(4)]
    );
    let sliced_take = take_indices(&[2, 5, 6], &[1, 3, 4], &[99_i16, 2, -1, 0]);
    assert_eq!(sliced_take.offsets, [0, 2, 3]);
    assert_eq!(sliced_take.values, [Some(4), None, Some(5)]);

    // 5. tables::{ranked_nearest, ranked_farthest} (free functions and Directions methods).
    let b_off = [0, 2, 2, 4];
    let b_eta = [0.4, -0.9, 0.7, -0.3];
    let b_phi = [0.2, 2.1, 0.0, -2.9];
    let rn0: Jagged<Option<Match>> =
        ranked_nearest(&offsets, &eta, &phi, &b_off, &b_eta, &b_phi, 0);
    let rn1: Jagged<Option<Match>> =
        ranked_nearest(&offsets, &eta, &phi, &b_off, &b_eta, &b_phi, 1);
    let rf0: Jagged<Option<Match>> =
        ranked_farthest(&offsets, &eta, &phi, &b_off, &b_eta, &b_phi, 0);
    assert_eq!(rn0.offsets, [0, 3, 3, 5]);
    assert_eq!(rn0.values[0].unwrap().index, 0);
    assert_eq!(rn1.values[0].unwrap().index, 1);
    assert_eq!(rf0.values[0].unwrap().index, 1);

    let dirs_a = Directions::new(&offsets, &eta, &phi);
    let dirs_b = Directions::new(&b_off, &b_eta, &b_phi);
    assert_eq!(dirs_a.ranked_nearest(dirs_b, 0), rn0);
    assert_eq!(dirs_a.ranked_nearest(dirs_b, 1), rn1);
    assert_eq!(dirs_a.ranked_farthest(dirs_b, 0), rf0);

    // Pair kinematics via Pairs fields match fused pair_masses bit-for-bit.
    let psums: Vec<Momentum> =
        pair_sum(&p.first, &p.second, &pt, &eta, &phi, Some(&mass)).collect();
    let pm = pair_mass(&p.first, &p.second, &pt, &eta, &phi, Some(&mass));
    let pm_fused = pair_masses(&offsets, &pt, &eta, &phi, Some(&mass));
    for i in 0..p.len() {
        assert_eq!(pm[i].to_bits(), psums[i].mass().to_bits());
        assert_eq!(pm_fused.values[i].to_bits(), pm[i].to_bits());
    }

    // 6. Pinned 0-ULP cross-platform bit constants (vendored IEEE-754 libm 0.2.16 guarantee).
    // Canonical dijet mass pinned since v0.1.4 (macOS system libm gives 0x405fa98e1ff1ceef).
    let pinned_m = mass_per_event(
        &[0, 2],
        &[40.0, 27.9],
        &[0.62, -1.89],
        &[0.3, -2.6],
        Some(&[4.1, 0.0]),
    );
    assert_eq!(pinned_m[0].to_bits(), 0x405f_a98e_1ff1_cef1);

    // Pinned delta_phi, delta_r, Momentum::from_detector (cosh/sinh/sincos),
    // mass/eta/phi/rapidity (asinh/atan2/log), and transverse_mass (cos) bits.
    assert_eq!(delta_phi(3.1, -3.1).to_bits(), 0xbfb5_4ba1_ddd8_1300);
    assert_eq!(delta_r(0.5, 0.1, 0.4, 0.2).to_bits(), 0x3fc2_1a18_51ff_630b);
    let p_a = Momentum::from_detector(35.4, 1.25, 0.73, 4.18);
    let p_b = Momentum::from_detector(22.7, -0.85, -2.41, 0.105658);
    let p_ab = p_a + p_b;
    assert_eq!(p_a.e.to_bits(), 0x4050_bec4_c9b9_3f0e);
    assert_eq!(p_a.px.to_bits(), 0x403a_6111_8977_3843);
    assert_eq!(p_a.py.to_bits(), 0x4037_9b70_7b39_7c85);
    assert_eq!(p_a.pz.to_bits(), 0x404c_5a9d_a0ea_edc9);
    assert_eq!(p_ab.mass().to_bits(), 0x4056_c45f_7881_06f6);
    assert_eq!(p_ab.eta().to_bits(), 0x3ffb_d07a_8676_2434);
    assert_eq!(p_ab.phi().to_bits(), 0x3fe7_44d7_0161_992d);
    assert_eq!(p_ab.rapidity().to_bits(), 0x3fd7_cf97_2951_6647);
    assert_eq!(
        transverse_mass(40.0, 0.3, 55.0, -2.5).to_bits(),
        0x4057_1c60_51d0_7158
    );
}
