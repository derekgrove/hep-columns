//! Realistic CMS NanoAOD columnar analysis kernels and pure-Rust
//! `hep-root` -> `hep-columns` -> `hep-hist` integration tests.
//!
//! Covers three benchmark CMS Run 2/Run 3 analysis workflows:
//! - Kernel A: CMS `Z -> mu mu` + Jets (OSSF dimuon closest to `m_Z`, jet cleaning, `H_T`, dijet).
//! - Kernel B: IRIS-HEP AGC `ttbar` semileptonic trijet (`concat`, `triplets`, `argmax`, `M_T(W)`).
//! - Kernel C: CMS SUSY / MET + `Electron_vidNestedWPBitmap` + `Muon_jetIdx` + `GenPart` + `FatJet`.

use hep_columns::analysis::{CutflowStep, PackedSelection, Weights};
use hep_columns::angles;
use hep_columns::bits;
use hep_columns::hist;
use hep_columns::lists;
use hep_columns::reduce;
use hep_columns::vectors::{self, Momentum, Particles};
use hep_columns::{events, JaggedSlice};

const M_Z: f64 = 91.1876;

struct KernelAOutput {
    n_good_mu: usize,
    n_ossf_pairs: usize,
    cutflow: Vec<CutflowStep>,
    n_clean_jets: usize,
    ht: Vec<f64>,
    mjj: Vec<Option<f64>>,
    deta_jj: Vec<Option<f64>>,
    best_z_mass: Vec<Option<f64>>,
}

#[allow(clippy::too_many_arguments)]
fn run_kernel_a_zmumu_jets(
    mu_off: &[usize],
    mu_pt: &[f32],
    mu_eta: &[f32],
    mu_phi: &[f32],
    mu_mass: &[f32],
    mu_charge: &[i32],
    mu_id: &[bool],
    mu_iso: &[f32],
    jet_off: &[usize],
    jet_pt: &[f32],
    jet_eta: &[f32],
    jet_phi: &[f32],
    jet_mass: &[f32],
    jet_id: &[i32],
    mu_pt_min: f32,
    mu_iso_max: f32,
    z_window: (f64, f64),
) -> KernelAOutput {
    let n_ev = events(mu_off);

    // 1. Muon preselection via reusable Selection plan.
    let mu_mask: Vec<bool> = (0..mu_pt.len())
        .map(|i| {
            mu_pt[i] > mu_pt_min && mu_eta[i].abs() < 2.4 && mu_id[i] && mu_iso[i] < mu_iso_max
        })
        .collect();
    let mu_sel = lists::select_mask(mu_off, &mu_mask);
    let mu_view = Particles::new(mu_off, mu_pt, mu_eta, mu_phi, Some(mu_mass));
    let good_mu = mu_view.apply(&mu_sel);
    let good_mu_q = mu_sel.apply(mu_charge);

    // 2. OSSF dimuon pairs and candidate closest to m_Z = 91.1876 GeV.
    let ossf = good_mu
        .as_view()
        .pairs()
        .filter(|a, b| good_mu_q.values[a] * good_mu_q.values[b] < 0);
    let dimu_mass = good_mu.as_view().pair_masses_of(&ossf);
    let z_dist = dimu_mass.map(|m| (m - M_Z).abs());
    let z_idx = z_dist.as_slice().argmin();
    let best_z_mass = dimu_mass.as_slice().take_one(&z_idx);

    // 3. Jet selection: tight JetID (bit 1) + dR(jet, good_mu) > 0.4 cleaning.
    let jet_view = Particles::new(jet_off, jet_pt, jet_eta, jet_phi, Some(jet_mass));
    let dr_clean = jet_view
        .directions()
        .none_within_dr(good_mu.as_view().directions(), 0.4);
    let jet_tight = bits::has_bit_slice(jet_id, 1);
    let jet_mask: Vec<bool> = (0..jet_pt.len())
        .map(|i| jet_pt[i] > 30.0 && jet_eta[i].abs() < 2.4 && jet_tight[i] && dr_clean.values[i])
        .collect();
    let clean_jets = jet_view.filter(&jet_mask);

    // 4. Event HT and leading/subleading dijet (m_jj, |delta_eta_jj|).
    let ht = clean_jets.as_view().ht();
    let sorted_jets = clean_jets.as_view().sort_by_pt_desc();
    let j0 = sorted_jets.as_view().nth_momentum(0);
    let j1 = sorted_jets.as_view().nth_momentum(1);
    let j0_eta = sorted_jets.as_view().eta().nth(0);
    let j1_eta = sorted_jets.as_view().eta().nth(1);

    let mut mjj = Vec::with_capacity(n_ev);
    let mut deta_jj = Vec::with_capacity(n_ev);
    for ev in 0..n_ev {
        match (j0[ev], j1[ev]) {
            (Some(a), Some(b)) => {
                mjj.push(Some(a.plus(b).mass()));
                deta_jj.push(Some(
                    angles::delta_eta(j0_eta[ev].unwrap() as f64, j1_eta[ev].unwrap() as f64).abs(),
                ));
            }
            _ => {
                mjj.push(None);
                deta_jj.push(None);
            }
        }
    }

    // 5. Cutflow via PackedSelection.
    let n_mu = good_mu.as_view().pt().counts();
    let n_jet = clean_jets.as_view().pt().counts();
    let mut ps = PackedSelection::new(n_ev);
    ps.add("ge2_mu", &n_mu.iter().map(|&n| n >= 2).collect::<Vec<_>>());
    ps.add(
        "has_ossf",
        &best_z_mass.iter().map(Option::is_some).collect::<Vec<_>>(),
    );
    ps.add(
        "z_window",
        &best_z_mass
            .iter()
            .map(|m| m.is_some_and(|v| v > z_window.0 && v < z_window.1))
            .collect::<Vec<_>>(),
    );
    ps.add(
        "ge2_jets",
        &n_jet.iter().map(|&n| n >= 2).collect::<Vec<_>>(),
    );
    let cutflow = ps.cutflow(&["ge2_mu", "has_ossf", "z_window", "ge2_jets"], None);

    KernelAOutput {
        n_good_mu: good_mu.len(),
        n_ossf_pairs: ossf.len(),
        cutflow,
        n_clean_jets: clean_jets.len(),
        ht,
        mjj,
        deta_jj,
        best_z_mass,
    }
}

struct KernelBOutput {
    cutflow: Vec<CutflowStep>,
    region_events: usize,
    total_trijets: usize,
    b_trijets: usize,
    m_top: Vec<f64>,
    mt_w: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_kernel_b_agc_ttbar(
    el_off: &[usize],
    el_pt: &[f32],
    el_eta: &[f32],
    el_phi: &[f32],
    el_mass: &[f32],
    el_cutbased: &[i32],
    mu_off: &[usize],
    mu_pt: &[f32],
    mu_eta: &[f32],
    mu_phi: &[f32],
    mu_mass: &[f32],
    mu_id: &[bool],
    mu_iso: &[f32],
    jet_off: &[usize],
    jet_pt: &[f32],
    jet_eta: &[f32],
    jet_phi: &[f32],
    jet_mass: &[f32],
    jet_id: &[i32],
    jet_btag: &[f32],
    met_pt: &[f32],
    met_phi: &[f32],
    lep_pt_min: f32,
    ele_wp: i32,
    mu_iso_max: f32,
    btag_wp: f32,
    require_1lep: bool,
) -> KernelBOutput {
    let n_ev = events(jet_off);

    // 1. Select electrons & muons and concatenate into unified Lepton collection.
    let el_mask: Vec<bool> = (0..el_pt.len())
        .map(|i| el_pt[i] > lep_pt_min && el_eta[i].abs() < 2.4 && el_cutbased[i] >= ele_wp)
        .collect();
    let good_el = Particles::new(el_off, el_pt, el_eta, el_phi, Some(el_mass)).filter(&el_mask);

    let mu_mask: Vec<bool> = (0..mu_pt.len())
        .map(|i| {
            mu_pt[i] > lep_pt_min && mu_eta[i].abs() < 2.4 && mu_id[i] && mu_iso[i] < mu_iso_max
        })
        .collect();
    let good_mu = Particles::new(mu_off, mu_pt, mu_eta, mu_phi, Some(mu_mass)).filter(&mu_mask);

    let leptons = good_el.as_view().concat(good_mu.as_view()).unwrap();

    // 2. Jet selection + lepton-jet dR cleaning + b-tag counting.
    let jet_view = Particles::new(jet_off, jet_pt, jet_eta, jet_phi, Some(jet_mass));
    let dr_clean = jet_view
        .directions()
        .none_within_dr(leptons.as_view().directions(), 0.4);
    let jet_tight = bits::has_bit_slice(jet_id, 1);
    let jet_mask: Vec<bool> = (0..jet_pt.len())
        .map(|i| jet_pt[i] > 30.0 && jet_eta[i].abs() < 2.4 && jet_tight[i] && dr_clean.values[i])
        .collect();
    let jet_sel = lists::select_mask(jet_off, &jet_mask);
    let sel_jets = jet_view.apply(&jet_sel);
    let sel_btag = jet_sel.apply(jet_btag);

    let n_lep = leptons.as_view().pt().counts();
    let n_jets = sel_jets.as_view().pt().counts();
    let btag_flags: Vec<bool> = sel_btag.values.iter().map(|&b| b > btag_wp).collect();
    let n_btag = reduce::count_true(&sel_btag.offsets, &btag_flags);

    // 3. Event selection via PackedSelection.
    let mut ps = PackedSelection::new(n_ev);
    ps.add(
        "eq1_lep",
        &n_lep.iter().map(|&n| n == 1).collect::<Vec<_>>(),
    );
    ps.add(
        "ge4_jets",
        &n_jets.iter().map(|&n| n >= 4).collect::<Vec<_>>(),
    );
    ps.add(
        "ge1_btag",
        &n_btag.iter().map(|&n| n >= 1).collect::<Vec<_>>(),
    );
    let cutflow = ps.cutflow(&["eq1_lep", "ge4_jets", "ge1_btag"], None);

    let region_mask = if require_1lep {
        ps.all(&["eq1_lep", "ge4_jets", "ge1_btag"])
    } else {
        ps.all(&["ge4_jets", "ge1_btag"])
    };

    // 4. Compact region jets and reconstruct hadronic top via triplets + b-tag filter + argmax(pt).
    let reg_sel = lists::select_events(&sel_jets.offsets, &region_mask);
    let reg_jets = sel_jets.as_view().apply(&reg_sel);
    let reg_btag = reg_sel.apply(&sel_btag.values);

    let all_triplets = reg_jets.as_view().triplets();
    let total_trijets = all_triplets.len();
    let b_triplets = all_triplets.filter(|a, b, c| {
        reg_btag.values[a] > btag_wp || reg_btag.values[b] > btag_wp || reg_btag.values[c] > btag_wp
    });
    let b_trijets = b_triplets.len();

    let trijet_sums = reg_jets.as_view().triplet_sums_of(&b_triplets);
    let trijet_pt = trijet_sums.map(Momentum::pt);
    let trijet_mass = trijet_sums.map(Momentum::mass);
    let best_idx = trijet_pt.as_slice().argmax();
    let m_top: Vec<f64> = trijet_mass
        .as_slice()
        .take_one(&best_idx)
        .into_iter()
        .flatten()
        .collect();

    // 5. Leptonic W transverse mass: M_T(leading lepton, MET).
    let lead_lep_pt = leptons.as_view().pt().firsts();
    let lead_lep_phi = leptons.as_view().phi().firsts();
    let mut mt_w = Vec::new();
    for ev in 0..n_ev {
        if region_mask[ev] && n_lep[ev] >= 1 {
            mt_w.push(vectors::transverse_mass(
                lead_lep_pt[ev].unwrap() as f64,
                lead_lep_phi[ev].unwrap() as f64,
                met_pt[ev] as f64,
                met_phi[ev] as f64,
            ));
        }
    }

    KernelBOutput {
        cutflow,
        region_events: reg_jets.events(),
        total_trijets,
        b_trijets,
        m_top,
        mt_w,
    }
}

struct KernelCOutput {
    cutflow: Vec<CutflowStep>,
    ht: Vec<f64>,
    mht_pt: Vec<f64>,
    min_dphi: Vec<Option<f64>>,
    n_ele_med_noiso: usize,
    n_ele_med_full: usize,
    mu_matched: usize,
    mu_matched_bjet: usize,
    mu_matched_btag_sum: f64,
    gp_hp_last: usize,
    gp_valid_mother: usize,
    gp_hp_last_gluon_mom: usize,
    gp_has_distinct_parent: usize,
    fj_selected: usize,
    fj_tau21_mean: f64,
    fj_valid_subjet1: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_kernel_c_susy_met(
    met_filters: &[bool],
    met_pt: &[f32],
    met_phi: &[f32],
    jet_off: &[usize],
    jet_pt: &[f32],
    jet_eta: &[f32],
    jet_phi: &[f32],
    jet_id: &[i32],
    jet_btag: &[f32],
    el_vid: &[i32],
    mu_off: &[usize],
    mu_jet_idx: &[i32],
    gp_off: &[usize],
    gp_pdg: &[i32],
    gp_flags: &[i32],
    gp_mom: &[i32],
    fj_off: &[usize],
    fj_pt: &[f32],
    fj_eta: &[f32],
    fj_id: &[i32],
    fj_tau1: &[f32],
    fj_tau2: &[f32],
    fj_sj1: &[i32],
    sj_off: &[usize],
    sj_btag: &[f32],
) -> KernelCOutput {
    let n_ev = met_pt.len();

    // 1. Tight-ID jets, HT, MHT, min_dphi(lead 4 jets, MET).
    let jet_tight = bits::has_bit_slice(jet_id, 1);
    let jet_mask: Vec<bool> = (0..jet_pt.len())
        .map(|i| jet_pt[i] > 30.0 && jet_eta[i].abs() < 2.4 && jet_tight[i])
        .collect();
    let jet_view = Particles::massless(jet_off, jet_pt, jet_eta, jet_phi);
    let jets = jet_view.filter(&jet_mask);
    let ht = jets.as_view().ht();
    let mht_pt: Vec<f64> = jets.as_view().mht().into_iter().map(|v| v.pt()).collect();

    let lead4 = jets.as_view().slice_prefix(4);
    let abs_dphi = lead4.as_view().delta_phi_to_event(met_phi).map(f64::abs);
    let min_dphi = abs_dphi.as_slice().min();

    // 2. Electron_vidNestedWPBitmap: 10 x 3-bit cuts; drop cut 7 (RelPFIso) for fake-rate sideband.
    let mut ele_med_noiso = vec![true; el_vid.len()];
    for cut_idx in 0..10u32 {
        if cut_idx == 7 {
            continue;
        }
        let wp = bits::extract_bits_slice(el_vid, 3 * cut_idx, 3);
        for (keep, &w) in ele_med_noiso.iter_mut().zip(&wp) {
            *keep &= w >= 3;
        }
    }
    let iso_wp = bits::extract_bits_slice(el_vid, 21, 3);
    let n_ele_med_noiso = ele_med_noiso.iter().filter(|&&b| b).count();
    let n_ele_med_full = ele_med_noiso
        .iter()
        .zip(&iso_wp)
        .filter(|&(&ok, &iso)| ok && iso >= 3)
        .count();

    // 3. Cross-collection dereference: Muon_jetIdx -> Jet_btagDeepFlavB (-1 -> -1.0).
    let jet_btag_view = JaggedSlice::new(jet_off, jet_btag);
    let mu_jidx_view = JaggedSlice::new(mu_off, mu_jet_idx);
    let mu_jet_btag = jet_btag_view.take_values_or(mu_jidx_view, -1.0_f32);
    let mu_jet_btag_opt = jet_btag_view.take_values(mu_jidx_view);
    let mu_matched = mu_jet_btag_opt
        .values
        .iter()
        .filter(|v| v.is_some())
        .count();
    let mu_matched_bjet = mu_jet_btag
        .values
        .iter()
        .zip(&mu_jet_btag_opt.values)
        .filter(|&(&b, opt)| opt.is_some() && b > 0.2783)
        .count();
    let mu_matched_btag_sum: f64 = mu_jet_btag_opt
        .values
        .iter()
        .filter_map(|&v| v.map(|x| x as f64))
        .sum();

    // 4. GenPart: has_all_bits(fromHardProcess & isLastCopy), direct mother pdgId, distinct_parent.
    let hp_last_mask: i32 = (1 << 8) | (1 << 13);
    let gp_hp_last_mask = bits::has_all_bits_slice(gp_flags, hp_last_mask);
    let gp_pdg_view = JaggedSlice::new(gp_off, gp_pdg);
    let gp_mom_view = JaggedSlice::new(gp_off, gp_mom);
    let gp_mom_pdg = gp_pdg_view.take_values_or(gp_mom_view, 0);
    let gp_distinct = lists::distinct_parent(gp_off, gp_mom, gp_pdg);

    let gp_hp_last = gp_hp_last_mask.iter().filter(|&&b| b).count();
    let gp_valid_mother = gp_mom_pdg.values.iter().filter(|&&p| p != 0).count();
    let gp_hp_last_gluon_mom = gp_hp_last_mask
        .iter()
        .zip(&gp_mom_pdg.values)
        .filter(|&(&hp, &p)| hp && p == 21)
        .count();
    let gp_has_distinct_parent = gp_distinct.values.iter().filter(|v| v.is_some()).count();

    // 5. Boosted FatJet guarded tau21 = tau2 / tau1 + FatJet_subJetIdx1 -> SubJet_btagDeepB.
    let fj_tight = bits::has_bit_slice(fj_id, 1);
    let fj_mask: Vec<bool> = (0..fj_pt.len())
        .map(|i| fj_pt[i] > 200.0 && fj_eta[i].abs() < 2.4 && fj_tight[i])
        .collect();
    let fj_sel = lists::select_mask(fj_off, &fj_mask);
    let sel_tau1 = fj_sel.apply_flat(fj_tau1);
    let sel_tau2 = fj_sel.apply_flat(fj_tau2);
    let sel_sj1 = fj_sel.apply(fj_sj1);

    let tau1_pos: Vec<bool> = sel_tau1.iter().map(|&t| t > 0.0).collect();
    let raw_ratio: Vec<f64> = sel_tau2
        .iter()
        .zip(&sel_tau1)
        .map(|(&t2, &t1)| (t2 as f64) / (t1 as f64))
        .collect();
    let nans = vec![f64::NAN; sel_tau1.len()];
    let fj_tau21 = lists::where_slice(&tau1_pos, &raw_ratio, &nans);
    let valid_tau21: Vec<f64> = fj_tau21.iter().copied().filter(|x| !x.is_nan()).collect();
    let fj_tau21_mean = if valid_tau21.is_empty() {
        f64::NAN
    } else {
        valid_tau21.iter().sum::<f64>() / valid_tau21.len() as f64
    };

    let sj_btag_view = JaggedSlice::new(sj_off, sj_btag);
    let fj_sj1_btag = sj_btag_view.take_values(sel_sj1.as_slice());
    let fj_valid_subjet1 = fj_sj1_btag.values.iter().filter(|v| v.is_some()).count();

    // 6. SUSY / MET Cutflow via PackedSelection.
    let mut ps = PackedSelection::new(n_ev);
    ps.add("met_filters", met_filters);
    ps.add(
        "ht_gt_300",
        &ht.iter().map(|&v| v > 300.0).collect::<Vec<_>>(),
    );
    ps.add(
        "met_gt_100",
        &met_pt.iter().map(|&v| v > 100.0).collect::<Vec<_>>(),
    );
    ps.add(
        "min_dphi_gt_0p4",
        &min_dphi
            .iter()
            .map(|d| d.is_some_and(|v| v > 0.4))
            .collect::<Vec<_>>(),
    );
    let cutflow = ps.cutflow(
        &["met_filters", "ht_gt_300", "met_gt_100", "min_dphi_gt_0p4"],
        None,
    );

    KernelCOutput {
        cutflow,
        ht,
        mht_pt,
        min_dphi,
        n_ele_med_noiso,
        n_ele_med_full,
        mu_matched,
        mu_matched_bjet,
        mu_matched_btag_sum,
        gp_hp_last,
        gp_valid_mother,
        gp_hp_last_gluon_mom,
        gp_has_distinct_parent,
        fj_selected: fj_sel.len(),
        fj_tau21_mean,
        fj_valid_subjet1,
    }
}

#[test]
fn cms_kernel_a_zmumu_jets_synthetic() {
    // 3 synthetic events:
    // ev 0: 3 good muons (charges +1, -1, +1) where (0,1) is back-to-back pt=45.6 (m ~= 91.2 GeV)
    //       and (1,2) is farther from m_Z; 3 jets, jet 0 overlaps muon 0 (dR=0.05) -> cleaned,
    //       jets 1 & 2 survive (pt=80, 50; eta=1.5, -1.2) -> HT=130, deta_jj=2.7.
    // ev 1: 2 same-sign muons -> passes ge2_mu, fails has_ossf; 2 clean jets.
    // ev 2: 2 OSSF muons with m ~= 40 GeV (outside 60..120 Z window); 1 jet.
    let pi = std::f32::consts::PI;
    let mu_off = [0, 3, 5, 7];
    let mu_pt: [f32; 7] = [45.6, 45.6, 25.0, 40.0, 35.0, 20.0, 20.0];
    let mu_eta: [f32; 7] = [0.0, 0.0, 1.0, 0.2, -0.3, 0.0, 0.0];
    let mu_phi: [f32; 7] = [0.0, pi, 1.5, 0.5, -2.0, 0.0, pi];
    let mu_mass: [f32; 7] = [0.105658; 7];
    let mu_q: [i32; 7] = [1, -1, 1, 1, 1, 1, -1];
    let mu_id = [true; 7];
    let mu_iso: [f32; 7] = [0.02; 7];

    let jet_off = [0, 3, 5, 6];
    let jet_pt: [f32; 6] = [46.0, 50.0, 80.0, 60.0, 40.0, 55.0];
    let jet_eta: [f32; 6] = [0.03, -1.2, 1.5, 0.8, -0.8, 0.5];
    let jet_phi: [f32; 6] = [0.04, 2.5, -0.8, -1.0, 1.2, 1.0];
    let jet_mass: [f32; 6] = [5.0, 6.0, 8.0, 5.0, 4.0, 5.0];
    let jet_id: [i32; 6] = [6, 6, 2, 2, 2, 2];

    let out = run_kernel_a_zmumu_jets(
        &mu_off,
        &mu_pt,
        &mu_eta,
        &mu_phi,
        &mu_mass,
        &mu_q,
        &mu_id,
        &mu_iso,
        &jet_off,
        &jet_pt,
        &jet_eta,
        &jet_phi,
        &jet_mass,
        &jet_id,
        15.0,
        0.15,
        (60.0, 120.0),
    );

    assert_eq!(out.n_good_mu, 7);
    assert_eq!(out.n_ossf_pairs, 3); // 2 in ev0, 0 in ev1, 1 in ev2
    assert_eq!(out.n_clean_jets, 5); // jet 0 in ev0 removed by muon overlap
    assert!((out.best_z_mass[0].unwrap() - 91.2).abs() < 0.05);
    assert_eq!(out.best_z_mass[1], None);
    assert!((out.best_z_mass[2].unwrap() - 40.0).abs() < 0.05);

    assert!((out.ht[0] - 130.0).abs() < 1e-6);
    assert!((out.ht[1] - 100.0).abs() < 1e-6);
    assert!((out.ht[2] - 55.0).abs() < 1e-6);
    assert!(out.mjj[0].unwrap() > 100.0);
    assert!((out.deta_jj[0].unwrap() - 2.7).abs() < 1e-5);
    assert_eq!(out.mjj[2], None);

    // Cutflow: [all=3, ge2_mu=3, has_ossf=2, z_window=1, ge2_jets=1]
    let counts: Vec<usize> = out.cutflow.iter().map(|s| s.count).collect();
    assert_eq!(counts, [3, 3, 2, 1, 1]);

    // Weighted histogram fill with Weights + zero-dep hist::fill_weighted_1d_regular.
    let mut w = Weights::new(3);
    w.add_nominal("gen", &[1.5, 2.0, 0.5]);
    let nom = w.weight(None);
    let mut sumw = vec![0.0; 12]; // 10 bins + underflow + overflow
    let mut sumw2 = vec![0.0; 12];
    let z_vals: Vec<f64> = out
        .best_z_mass
        .iter()
        .map(|opt| opt.unwrap_or(f64::NAN))
        .collect();
    hist::fill_weighted_1d_regular(10, 60.0, 120.0, &z_vals, &nom, &mut sumw, &mut sumw2);
    // ev0 (m ~= 91.2) falls into bin [90, 96) -> cell index 6; ev1 is NaN (ignored); ev2 (~40) underflow -> cell 0.
    assert_eq!(sumw[6], 1.5);
    assert_eq!(sumw2[6], 2.25);
    assert_eq!(sumw[0], 0.5);
}

#[test]
fn cms_kernel_b_agc_ttbar_trijet_synthetic() {
    // 2 synthetic events:
    // ev 0: 1 good electron (pt=40), 0 muons; 5 jets (1 overlaps electron -> 4 clean jets, 2 b-tagged).
    //       C(4, 3) = 4 trijets, all 4 have >= 1 b-tag, max-pT trijet gives hadronic top mass.
    // ev 1: 0 electrons, 1 good muon (pt=35); 3 clean jets -> fails ge4_jets.
    let el_off = [0, 1, 1];
    let el_pt = [40.0_f32];
    let el_eta = [0.5_f32];
    let el_phi = [0.2_f32];
    let el_mass = [0.000511_f32];
    let el_cb = [4_i32];

    let mu_off = [0, 0, 1];
    let mu_pt = [35.0_f32];
    let mu_eta = [-0.4_f32];
    let mu_phi = [1.0_f32];
    let mu_mass = [0.105658_f32];
    let mu_id = [true];
    let mu_iso = [0.05_f32];

    let jet_off = [0, 5, 8];
    let jet_pt: [f32; 8] = [41.0, 95.0, 70.0, 55.0, 35.0, 80.0, 60.0, 45.0];
    let jet_eta: [f32; 8] = [0.52, -0.3, 0.4, -0.8, 1.2, 0.1, -0.5, 0.9];
    let jet_phi: [f32; 8] = [0.21, -2.5, -1.8, -2.9, 1.1, -1.5, 2.2, 0.1];
    let jet_mass: [f32; 8] = [4.0, 12.0, 10.0, 8.0, 6.0, 9.0, 7.0, 5.0];
    let jet_id = [6_i32; 8];
    let jet_btag: [f32; 8] = [0.05, 0.92, 0.10, 0.85, 0.04, 0.90, 0.12, 0.08];

    let met_pt = [60.0_f32, 50.0];
    let met_phi = [-2.9_f32, -2.0];

    let out = run_kernel_b_agc_ttbar(
        &el_off, &el_pt, &el_eta, &el_phi, &el_mass, &el_cb, &mu_off, &mu_pt, &mu_eta, &mu_phi,
        &mu_mass, &mu_id, &mu_iso, &jet_off, &jet_pt, &jet_eta, &jet_phi, &jet_mass, &jet_id,
        &jet_btag, &met_pt, &met_phi, 25.0, 4, 0.15, 0.2783, true,
    );

    let cf_counts: Vec<usize> = out.cutflow.iter().map(|s| s.count).collect();
    assert_eq!(cf_counts, [2, 2, 1, 1]);
    assert_eq!(out.region_events, 1);
    assert_eq!(out.total_trijets, 4);
    assert_eq!(out.b_trijets, 4);
    assert_eq!(out.m_top.len(), 1);
    assert!(out.m_top[0] > 100.0 && out.m_top[0] < 300.0);
    assert_eq!(out.mt_w.len(), 1);
    // Electron (pt=40, phi=0.2) vs MET (pt=60, phi=-2.9) -> nearly back-to-back, M_T ~= sqrt(2*40*60*2) ~= 98 GeV
    assert!((out.mt_w[0] - vectors::transverse_mass(40.0, 0.2, 60.0, -2.9)).abs() < 1e-4);
}

#[test]
fn cms_kernel_c_susy_met_bitmaps_crossref_genpart_synthetic() {
    // 2 synthetic events testing all 6 CMS SUSY/MET/CrossRef/GenPart/FatJet idioms.
    let met_filters = [true, false];
    let met_pt = [150.0_f32, 200.0];
    let met_phi = [0.0_f32, 1.0];

    // Event 0: 5 jets -> lead4 checked against MET_phi=0.0; jet 4 has phi=0.05 (ignored because >4th).
    let jet_off = [0, 5, 6];
    let jet_pt: [f32; 6] = [180.0, 120.0, 90.0, 60.0, 40.0, 350.0];
    let jet_eta: [f32; 6] = [0.1, -0.5, 1.0, -1.1, 0.2, 0.0];
    let jet_phi: [f32; 6] = [2.8, -2.5, 1.2, -0.9, 0.05, 1.1];
    let jet_id = [6_i32; 6];
    let jet_btag: [f32; 6] = [0.91, 0.12, 0.55, 0.03, 0.01, 0.80];

    // Electron_vidNestedWPBitmap:
    // el 0: all 10 cuts == 3 (full Medium & Medium-noIso)
    // el 1: cuts 0..6,8..9 == 3, cut 7 (RelPFIso, bits 21..23) == 1 (passes Medium-noIso ONLY)
    // el 2: cut 2 == 2 (fails both)
    let all3: i32 = (0..10).fold(0, |acc, k| acc | (3 << (3 * k)));
    let no_iso = (all3 & !(0b111 << 21)) | (1 << 21);
    let fail_id = (all3 & !(0b111 << 6)) | (2 << 6);
    let el_vid = [all3, no_iso, fail_id];

    // Muon_jetIdx: ev0 has [0, -1, 2], ev1 has [-1]
    let mu_off = [0, 3, 4];
    let mu_jidx = [0_i32, -1, 2, -1];

    // GenPart: ev0: 0=gluon(21,-1), 1=top(6,0), 2=top(6,1), 3=W(24,2); ev1: 4=gluon(21,-1)
    let hp_last = (1 << 8) | (1 << 13);
    let gp_off = [0, 4, 5];
    let gp_pdg = [21, 6, 6, 24, 21];
    let gp_flags = [hp_last, 1 << 8, hp_last, hp_last, hp_last];
    let gp_mom = [-1, 0, 1, 2, -1];

    // FatJet + SubJet: fj0 has tau1=0.5, tau2=0.25 (tau21=0.5), sj1=0; fj1 has tau1=0.0 (guarded -> NaN), sj1=-1.
    let fj_off = [0, 2, 2];
    let fj_pt = [300.0_f32, 250.0];
    let fj_eta = [0.2_f32, -0.5];
    let fj_id = [6_i32, 6];
    let fj_tau1 = [0.5_f32, 0.0];
    let fj_tau2 = [0.25_f32, 0.1];
    let fj_sj1 = [0_i32, -1];
    let sj_off = [0, 1, 1];
    let sj_btag = [0.88_f32];

    let out = run_kernel_c_susy_met(
        &met_filters,
        &met_pt,
        &met_phi,
        &jet_off,
        &jet_pt,
        &jet_eta,
        &jet_phi,
        &jet_id,
        &jet_btag,
        &el_vid,
        &mu_off,
        &mu_jidx,
        &gp_off,
        &gp_pdg,
        &gp_flags,
        &gp_mom,
        &fj_off,
        &fj_pt,
        &fj_eta,
        &fj_id,
        &fj_tau1,
        &fj_tau2,
        &fj_sj1,
        &sj_off,
        &sj_btag,
    );

    // Cutflow: [all=2, met_filters=1, ht>300=1, met>100=1, min_dphi>0.4=1]
    assert_eq!(
        out.cutflow.iter().map(|s| s.count).collect::<Vec<_>>(),
        [2, 1, 1, 1, 1]
    );
    assert!((out.ht[0] - 490.0).abs() < 1e-6);
    assert!(out.mht_pt[0] > 0.0);
    // Lead 4 jets of ev0 have |dphi| = [2.8, 2.5, 1.2, 0.9] -> min = 0.9 (jet 4 at 0.05 excluded!).
    assert!((out.min_dphi[0].unwrap() - 0.9).abs() < 1e-5);

    assert_eq!(out.n_ele_med_noiso, 2);
    assert_eq!(out.n_ele_med_full, 1);

    assert_eq!(out.mu_matched, 2);
    assert_eq!(out.mu_matched_bjet, 2);
    assert!((out.mu_matched_btag_sum - (0.91_f32 as f64 + 0.55_f32 as f64)).abs() < 1e-6);

    assert_eq!(out.gp_hp_last, 4);
    assert_eq!(out.gp_valid_mother, 3);
    // In ev0, particle 2 (top copy) has direct mother 1 (top, pdg 6), NOT gluon; particle 3 (W) has mother 2 (top);
    // particle 1 (top) has mother 0 (gluon) but lacks isLastCopy. So 0 pass hp_last & direct gluon mother,
    // while distinct_parent resolves particle 2 -> 0 (gluon)!
    assert_eq!(out.gp_hp_last_gluon_mom, 0);
    assert_eq!(out.gp_has_distinct_parent, 3); // particles 1, 2, 3 in ev0
    let has_gluon_anc = lists::has_ancestor(&gp_off, &gp_mom, &gp_pdg, 21, true);
    assert_eq!(has_gluon_anc.values, [false, true, true, true, false]);

    assert_eq!(out.fj_selected, 2);
    assert!((out.fj_tau21_mean - 0.5).abs() < 1e-6);
    assert_eq!(out.fj_valid_subjet1, 1);
}

#[cfg(all(feature = "root", feature = "hist"))]
#[test]
fn pure_rust_root_columns_hist_json_pipeline_synthetic() {
    use hep_columns::root::{flat_bool, flat_f32, flat_f64};
    use hep_hist::{json, Axis, Histogram, StorageType};
    use hep_root::source::MemorySource;
    use hep_root::write::{Column, Directory, Options, Tree};
    use hep_root::RootFile;

    // 1. Write a synthetic NanoAOD-like flat tree in memory via `hep-root`.
    let mut dir = Directory::new();
    let tree = Tree::new(
        "Events",
        vec![
            (
                "HLT_IsoMu24".into(),
                Column::Bool(vec![true, true, false, true]),
            ),
            ("lep_pt".into(), Column::F32(vec![45.0, 38.0, 50.0, 30.0])),
            ("lep_phi".into(), Column::F32(vec![0.2, 1.0, 0.0, -1.5])),
            ("MET_pt".into(), Column::F32(vec![55.0, 42.0, 80.0, 25.0])),
            ("MET_phi".into(), Column::F32(vec![-2.8, -2.1, 3.0, 1.5])),
            ("genWeight".into(), Column::F64(vec![1.5, 0.8, 2.0, 1.2])),
        ],
    );
    dir.add_tree(tree).unwrap();
    let root_bytes = dir.to_bytes("synth.root", &Options::default()).unwrap();

    // 2. Read back with `hep-root` and decode via `hep_columns::root`.
    let rf = RootFile::open(MemorySource(root_bytes)).unwrap();
    let t = rf.tree("Events").unwrap();
    let n = t.entries;
    let hlt = flat_bool(
        &rf.read_range(t.branch("HLT_IsoMu24").unwrap(), 0, n)
            .unwrap(),
    )
    .unwrap();
    let lep_pt = flat_f32(&rf.read_range(t.branch("lep_pt").unwrap(), 0, n).unwrap()).unwrap();
    let lep_phi = flat_f32(&rf.read_range(t.branch("lep_phi").unwrap(), 0, n).unwrap()).unwrap();
    let met_pt = flat_f32(&rf.read_range(t.branch("MET_pt").unwrap(), 0, n).unwrap()).unwrap();
    let met_phi = flat_f32(&rf.read_range(t.branch("MET_phi").unwrap(), 0, n).unwrap()).unwrap();
    let gen_w = flat_f64(&rf.read_range(t.branch("genWeight").unwrap(), 0, n).unwrap()).unwrap();

    // 3. Process with `hep-columns`: M_T(lep, MET), PackedSelection, Weights.
    let mt = vectors::transverse_mass_slice(&lep_pt, &lep_phi, &met_pt, &met_phi);
    let mut ps = PackedSelection::new(n as usize);
    ps.add("hlt", &hlt);
    ps.add(
        "mt_gt_40",
        &mt.iter().map(|&v| v > 40.0).collect::<Vec<_>>(),
    );
    let pass = ps.all(&["hlt", "mt_gt_40"]);

    let mut w = Weights::new(n as usize);
    w.add_nominal("gen", &gen_w);
    let nom_w = w.weight(None);

    let sel_mt: Vec<f64> = mt
        .iter()
        .zip(&pass)
        .filter_map(|(&v, &keep)| keep.then_some(v))
        .collect();
    let sel_w: Vec<f64> = nom_w
        .iter()
        .zip(&pass)
        .filter_map(|(&v, &keep)| keep.then_some(v))
        .collect();
    assert_eq!(sel_mt.len(), 3); // events 0, 1, 3 pass HLT and have M_T > 40 GeV

    // 4. Fill a `hep_hist::Histogram` and round-trip through UHI JSON!
    let axis = Axis::regular(10, 0.0, 200.0)
        .with_metadata("name", "mt_w")
        .with_metadata("label", "M_T(W) [GeV]");
    let mut h = Histogram::zeros(vec![axis], StorageType::Weighted).unwrap();
    hist::fill_histogram_1d(&mut h, &sel_mt, Some(&sel_w)).unwrap();

    let total_sumw: f64 = h.values(true).iter().sum();
    assert!((total_sumw - (1.5 + 0.8 + 1.2)).abs() < 1e-12);
    let total_sumw2: f64 = h.variances(true).unwrap().iter().sum();
    assert!((total_sumw2 - (1.5 * 1.5 + 0.8 * 0.8 + 1.2 * 1.2)).abs() < 1e-12);

    let encoded = json::to_string(&h).unwrap();
    let decoded = json::from_str(&encoded).unwrap();
    assert_eq!(decoded, h);
}

#[cfg(all(feature = "root", feature = "hist"))]
#[test]
fn pure_rust_real_cms_nanoaod_cross_checked_against_coffea() {
    use hep_columns::root::{flat_bool, flat_f32, jagged_bool, jagged_f32, jagged_i32};
    use hep_hist::{json, Axis, Histogram, StorageType};
    use hep_root::source::LocalFile;
    use hep_root::RootFile;
    use std::path::Path;

    let path = std::env::var_os("HEP_COLUMNS_TESTDATA_DIR")
        .map(|d| Path::new(&d).join("uproot-metadata-performance.root"))
        .filter(|p| p.exists())
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| {
                    Path::new(&h)
                        .join(".local/skhepdata")
                        .join("uproot-metadata-performance.root")
                })
                .filter(|p| p.exists())
        });
    let Some(path) = path else {
        return;
    };

    let rf = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
    let t = rf.tree("Events").unwrap();
    let n = t.entries;
    assert_eq!(n, 6218);

    let read = |name: &str| rf.read_range(t.branch(name).unwrap(), 0, n).unwrap();

    // Decode all needed CMS NanoAOD branches directly into native f32 / i32 / bool columns.
    let mu_pt = jagged_f32(&read("Muon_pt")).unwrap();
    let mu_eta = jagged_f32(&read("Muon_eta")).unwrap();
    let mu_phi = jagged_f32(&read("Muon_phi")).unwrap();
    let mu_mass = jagged_f32(&read("Muon_mass")).unwrap();
    let mu_charge = jagged_i32(&read("Muon_charge")).unwrap();
    let mu_loose = jagged_bool(&read("Muon_looseId")).unwrap();
    let mu_iso = jagged_f32(&read("Muon_pfRelIso04_all")).unwrap();
    let mu_jidx = jagged_i32(&read("Muon_jetIdx")).unwrap();

    let el_pt = jagged_f32(&read("Electron_pt")).unwrap();
    let el_eta = jagged_f32(&read("Electron_eta")).unwrap();
    let el_phi = jagged_f32(&read("Electron_phi")).unwrap();
    let el_mass = jagged_f32(&read("Electron_mass")).unwrap();
    let el_cb = jagged_i32(&read("Electron_cutBased")).unwrap();
    let el_vid = jagged_i32(&read("Electron_vidNestedWPBitmap")).unwrap();

    let jet_pt = jagged_f32(&read("Jet_pt")).unwrap();
    let jet_eta = jagged_f32(&read("Jet_eta")).unwrap();
    let jet_phi = jagged_f32(&read("Jet_phi")).unwrap();
    let jet_mass = jagged_f32(&read("Jet_mass")).unwrap();
    let jet_id = jagged_i32(&read("Jet_jetId")).unwrap();
    let jet_btag = jagged_f32(&read("Jet_btagDeepFlavB")).unwrap();

    let met_pt = flat_f32(&read("MET_pt")).unwrap();
    let met_phi = flat_f32(&read("MET_phi")).unwrap();
    let gen_w: Vec<f64> = flat_f32(&read("genWeight"))
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();

    // --- Kernel A (QCD Bench profile): exact parity with Coffea 2026.7.0 ---
    let ka = run_kernel_a_zmumu_jets(
        &mu_pt.offsets,
        &mu_pt.values,
        &mu_eta.values,
        &mu_phi.values,
        &mu_mass.values,
        &mu_charge.values,
        &mu_loose.values,
        &mu_iso.values,
        &jet_pt.offsets,
        &jet_pt.values,
        &jet_eta.values,
        &jet_phi.values,
        &jet_mass.values,
        &jet_id.values,
        5.0,
        1e9,
        (0.0, 1e9),
    );
    assert_eq!(ka.n_good_mu, 828);
    assert_eq!(ka.n_ossf_pairs, 43);
    assert_eq!(
        ka.cutflow.iter().map(|s| s.count).collect::<Vec<_>>(),
        [6218, 74, 38, 38, 36]
    );
    assert_eq!(ka.n_clean_jets, 24508);
    let ht_mean_a = ka.ht.iter().sum::<f64>() / ka.ht.len() as f64;
    assert!(
        (ht_mean_a - 1072.47).abs() < 0.02,
        "HT mean A = {ht_mean_a}"
    );
    let mjj_valid: Vec<f64> = ka.mjj.iter().copied().flatten().collect();
    assert_eq!(mjj_valid.len(), 6141);
    let mjj_mean = mjj_valid.iter().sum::<f64>() / mjj_valid.len() as f64;
    assert!((mjj_mean - 1107.07).abs() < 0.05, "mjj mean = {mjj_mean}");
    let deta_valid: Vec<f64> = ka.deta_jj.iter().copied().flatten().collect();
    let deta_mean = deta_valid.iter().sum::<f64>() / deta_valid.len() as f64;
    assert!((deta_mean - 1.2075).abs() < 1e-3, "deta mean = {deta_mean}");
    let z_valid: Vec<f64> = ka.best_z_mass.iter().copied().flatten().collect();
    let z_mean = z_valid.iter().sum::<f64>() / z_valid.len() as f64;
    assert!((z_mean - 15.177).abs() < 0.02, "best_z mean = {z_mean}");

    // --- Kernel B (QCD Bench 1: 1-lep, and Bench 2: 4j1b trijet stress) ---
    let kb1 = run_kernel_b_agc_ttbar(
        &el_pt.offsets,
        &el_pt.values,
        &el_eta.values,
        &el_phi.values,
        &el_mass.values,
        &el_cb.values,
        &mu_pt.offsets,
        &mu_pt.values,
        &mu_eta.values,
        &mu_phi.values,
        &mu_mass.values,
        &mu_loose.values,
        &mu_iso.values,
        &jet_pt.offsets,
        &jet_pt.values,
        &jet_eta.values,
        &jet_phi.values,
        &jet_mass.values,
        &jet_id.values,
        &jet_btag.values,
        &met_pt,
        &met_phi,
        10.0,
        1,
        1e9,
        0.2783,
        true,
    );
    assert_eq!(
        kb1.cutflow.iter().map(|s| s.count).collect::<Vec<_>>(),
        [6218, 402, 158, 56]
    );
    assert_eq!(kb1.region_events, 56);
    assert_eq!(kb1.total_trijets, 679);
    assert_eq!(kb1.b_trijets, 425);
    assert_eq!(kb1.m_top.len(), 56);
    let mtop1_mean = kb1.m_top.iter().sum::<f64>() / kb1.m_top.len() as f64;
    assert!(
        (mtop1_mean - 626.53).abs() < 0.05,
        "m_top1 mean = {mtop1_mean}"
    );
    assert_eq!(kb1.mt_w.len(), 56);
    let mtw1_mean = kb1.mt_w.iter().sum::<f64>() / kb1.mt_w.len() as f64;
    assert!((mtw1_mean - 61.53).abs() < 0.05, "mt_w1 mean = {mtw1_mean}");

    let kb2 = run_kernel_b_agc_ttbar(
        &el_pt.offsets,
        &el_pt.values,
        &el_eta.values,
        &el_phi.values,
        &el_mass.values,
        &el_cb.values,
        &mu_pt.offsets,
        &mu_pt.values,
        &mu_eta.values,
        &mu_phi.values,
        &mu_mass.values,
        &mu_loose.values,
        &mu_iso.values,
        &jet_pt.offsets,
        &jet_pt.values,
        &jet_eta.values,
        &jet_phi.values,
        &jet_mass.values,
        &jet_id.values,
        &jet_btag.values,
        &met_pt,
        &met_phi,
        10.0,
        1,
        1e9,
        0.2783,
        false,
    );
    assert_eq!(kb2.region_events, 976);
    assert_eq!(kb2.total_trijets, 14924);
    assert_eq!(kb2.b_trijets, 8683);
    assert_eq!(kb2.m_top.len(), 976);
    let mtop2_mean = kb2.m_top.iter().sum::<f64>() / kb2.m_top.len() as f64;
    assert!(
        (mtop2_mean - 604.78).abs() < 0.05,
        "m_top2 mean = {mtop2_mean}"
    );

    // --- Kernel C (SUSY/MET + VID bitmap + Muon->Jet + GenPart + FatJet/SubJet) ---
    let f1 = flat_bool(&read("Flag_goodVertices")).unwrap();
    let f2 = flat_bool(&read("Flag_globalSuperTightHalo2016Filter")).unwrap();
    let f3 = flat_bool(&read("Flag_HBHENoiseFilter")).unwrap();
    let f4 = flat_bool(&read("Flag_HBHENoiseIsoFilter")).unwrap();
    let f5 = flat_bool(&read("Flag_EcalDeadCellTriggerPrimitiveFilter")).unwrap();
    let f6 = flat_bool(&read("Flag_BadPFMuonFilter")).unwrap();
    let met_filters: Vec<bool> = (0..n as usize)
        .map(|i| f1[i] && f2[i] && f3[i] && f4[i] && f5[i] && f6[i])
        .collect();

    let gp_pdg = jagged_i32(&read("GenPart_pdgId")).unwrap();
    let gp_flags = jagged_i32(&read("GenPart_statusFlags")).unwrap();
    let gp_mom = jagged_i32(&read("GenPart_genPartIdxMother")).unwrap();

    let fj_pt = jagged_f32(&read("FatJet_pt")).unwrap();
    let fj_eta = jagged_f32(&read("FatJet_eta")).unwrap();
    let fj_id = jagged_i32(&read("FatJet_jetId")).unwrap();
    let fj_tau1 = jagged_f32(&read("FatJet_tau1")).unwrap();
    let fj_tau2 = jagged_f32(&read("FatJet_tau2")).unwrap();
    let fj_sj1 = jagged_i32(&read("FatJet_subJetIdx1")).unwrap();
    let sj_btag = jagged_f32(&read("SubJet_btagDeepB")).unwrap();

    let kc = run_kernel_c_susy_met(
        &met_filters,
        &met_pt,
        &met_phi,
        &jet_pt.offsets,
        &jet_pt.values,
        &jet_eta.values,
        &jet_phi.values,
        &jet_id.values,
        &jet_btag.values,
        &el_vid.values,
        &mu_jidx.offsets,
        &mu_jidx.values,
        &gp_pdg.offsets,
        &gp_pdg.values,
        &gp_flags.values,
        &gp_mom.values,
        &fj_pt.offsets,
        &fj_pt.values,
        &fj_eta.values,
        &fj_id.values,
        &fj_tau1.values,
        &fj_tau2.values,
        &fj_sj1.values,
        &sj_btag.offsets,
        &sj_btag.values,
    );
    assert_eq!(
        kc.cutflow.iter().map(|s| s.count).collect::<Vec<_>>(),
        [6218, 6185, 6185, 520, 90]
    );
    let ht_mean_c = kc.ht.iter().sum::<f64>() / kc.ht.len() as f64;
    assert!(
        (ht_mean_c - 1110.36).abs() < 0.02,
        "HT mean C = {ht_mean_c}"
    );
    let mht_mean = kc.mht_pt.iter().sum::<f64>() / kc.mht_pt.len() as f64;
    assert!((mht_mean - 76.67).abs() < 0.05, "MHT mean = {mht_mean}");
    let md_valid: Vec<f64> = kc.min_dphi.iter().copied().flatten().collect();
    let md_mean = md_valid.iter().sum::<f64>() / md_valid.len() as f64;
    assert!((md_mean - 0.4757).abs() < 1e-3, "min_dphi mean = {md_mean}");

    assert_eq!(kc.n_ele_med_noiso, 118);
    assert_eq!(kc.n_ele_med_full, 32);
    assert_eq!(kc.mu_matched, 2736);
    assert_eq!(kc.mu_matched_bjet, 478);
    assert!(
        (kc.mu_matched_btag_sum - 447.242).abs() < 0.01,
        "btag sum = {}",
        kc.mu_matched_btag_sum
    );
    assert_eq!(kc.gp_hp_last, 176183);
    assert_eq!(kc.gp_valid_mother, 361347);
    assert_eq!(kc.gp_hp_last_gluon_mom, 167997);
    assert!(kc.gp_has_distinct_parent > 0);
    assert_eq!(kc.fj_selected, 13787);
    assert!(
        (kc.fj_tau21_mean - 0.6364).abs() < 1e-3,
        "tau21 mean = {}",
        kc.fj_tau21_mean
    );
    assert_eq!(kc.fj_valid_subjet1, 13761);

    // Fill weighted `hep_hist::Histogram` for HT and round-trip through UHI JSON!
    let mut h_ht = Histogram::zeros(
        vec![Axis::regular(25, 0.0, 2500.0).with_metadata("name", "ht")],
        StorageType::Weighted,
    )
    .unwrap();
    hist::fill_histogram_1d(&mut h_ht, &kc.ht, Some(&gen_w)).unwrap();
    let total_w: f64 = gen_w.iter().sum();
    let hist_w: f64 = h_ht.values(true).iter().sum();
    assert!((hist_w - total_w).abs() / total_w.abs() < 1e-12);
    let text = json::to_string(&h_ht).unwrap();
    assert_eq!(json::from_str(&text).unwrap(), h_ht);
}
