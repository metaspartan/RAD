use std::collections::HashMap;
use std::sync::Arc;
use rad_core::{
    build_digit_codec, extrapolate_numeric_sequence, logits_to_filtered_probs,
    plan_worth_hetero_k, sample_categorical, speculative_reject_step, speculative_reject_tree_step,
    AdaptiveSuffixStats, FlatHashTable, HybridArchProfile, HybridDraftKind, HybridDrafter,
    RejectOutcome, SkeletonSam, SpecCostModel, StaticNgramTable, TokSeq, VariantRow,
    HYBRID_MAX_DRAFT, VARIANT_SLOTS,
};

#[test]
fn hybrid_drafter_baker_identifier_renaming_and_variants() {
    let vocab_size = 256usize;
    let mut variants: Vec<VariantRow> = vec![[TokSeq::EMPTY; VARIANT_SLOTS]; vocab_size];
    let mut row_foo = [TokSeq::EMPTY; VARIANT_SLOTS];
    row_foo[0] = TokSeq::one(50);
    row_foo[1] = TokSeq::one(51);
    row_foo[8] = TokSeq::one(52);
    let mut row_bar = [TokSeq::EMPTY; VARIANT_SLOTS];
    row_bar[0] = TokSeq::one(60);
    row_bar[1] = TokSeq::one(61);
    row_bar[8] = TokSeq::one(62);
    variants[50] = row_foo;
    variants[51] = row_foo;
    variants[52] = row_foo;
    variants[60] = row_bar;
    variants[61] = row_bar;
    variants[62] = row_bar;

    let mut sam = SkeletonSam::with_tables(
        Arc::new(vec![-1; vocab_size]),
        Arc::new(variants),
        Arc::new(HashMap::new()),
        None,
    );
    let history = vec![
        10, 11, 50, 12, 13, 14, 15, 51, 16, 52, 17, 18,
        10, 11, 50, 12, 13, 14, 15, 51, 16, 52, 17, 18,
        10, 11, 60, 12, 13, 14, 15,
    ];
    sam.feed(&history);
    let mut out = [0i32; 32];
    let got = sam.baker_renaming_probe_into(&[], 8, &mut out);
    assert!(got >= 3, "expected baker renaming draft len >= 3, got {got}");
    assert_eq!(out[0], 61);
    assert_eq!(out[1], 16);
    assert_eq!(out[2], 62);
}

#[test]
fn hybrid_drafter_digit_codec_sequences() {
    assert_eq!(extrapolate_numeric_sequence(2, 1, None, None), Some(3));
    assert_eq!(extrapolate_numeric_sequence(30, 20, Some(10), None), Some(40));
    assert_eq!(extrapolate_numeric_sequence(10, 12, Some(14), None), Some(8));
    assert_eq!(extrapolate_numeric_sequence(16, 9, Some(4), Some(1)), Some(25));

    let mut pieces = vec![String::new(); 40];
    for d in 0..10usize {
        pieces[10 + d] = d.to_string();
    }
    pieces[20] = "-".to_string();
    pieces[21] = "item".to_string();
    pieces[22] = ":".to_string();
    pieces[23] = ",".to_string();
    pieces[24] = " ".to_string();
    let dc = Arc::new(build_digit_codec(&pieces));

    let mut enc = [0i32; 16];
    let n_pad = dc.encode_i64_into(3, true, 3, &mut enc);
    assert_eq!(&enc[..n_pad], &[10, 10, 13]);

    let n_neg = dc.encode_i64_into(-42, true, 0, &mut enc);
    assert_eq!(&enc[..n_neg], &[20, 14, 12]);

    let mut sam = SkeletonSam::with_tables(
        Arc::new(vec![-1; 40]),
        Arc::new(vec![[TokSeq::EMPTY; VARIANT_SLOTS]; 40]),
        Arc::new(HashMap::new()),
        Some(dc),
    );
    let seq = vec![
        21, 22, 24, 10, 10, 11, 23, 24,
        21, 22, 24, 10, 10, 12, 23, 24,
        21, 22, 24, 10, 10, 13, 23, 24,
        21, 22, 24,
    ];
    sam.feed(&seq);
    let mut out = [0i32; 16];
    let meta = sam.probe_into(&[], 8, 3, false, &mut out).expect("expected numeric sequence draft");
    assert!(meta.diff_verified);
    assert!(meta.len >= 5);
    assert_eq!(&out[..5], &[10, 10, 14, 23, 24]);
}

#[test]
fn hybrid_drafter_zero_alloc_flat_table_and_gap_index() {
    let mut tbl = FlatHashTable::<u32>::with_power_of_two(128);
    assert_eq!(tbl.capacity(), 128);
    *tbl.get_or_insert_default(42) = 7;
    assert_eq!(tbl.get(42).copied(), Some(7));
    tbl.reset();
    assert_eq!(tbl.get(42), None);
    *tbl.get_or_insert_default(42) = 99;
    assert_eq!(tbl.get(42).copied(), Some(99));

    let mut sam = SkeletonSam::new();
    let hist = vec![
        1, 2, 3, 900, 901, 10, 20, 21, 22, 23, 24,
        1, 2, 3, 800, 801, 10, 20, 21, 22, 23, 24,
        1, 2, 3, 700, 701, 10,
    ];
    sam.feed(&hist);
    let mut out = [0i32; 16];
    let meta = sam.probe_into(&[], 8, 4, false, &mut out).expect("expected gap index match");
    assert!(meta.diff_verified);
    assert!(meta.len >= 5);
    assert_eq!(&out[..5], &[20, 21, 22, 23, 24]);
}

#[test]
fn hybrid_drafter_static_mmap_ngram_gguf() {
    let entries = vec![
        (vec![100, 101, 102, 103], vec![200, 201, 202, 203]),
        (vec![300, 301, 302, 303], vec![400, 401, 402]),
    ];
    let bytes = StaticNgramTable::build_bytes(4, &entries);
    let tmp_path = std::env::temp_dir().join(format!("rad_test_static_ngram_{}.gguf", std::process::id()));
    std::fs::write(&tmp_path, &bytes).expect("write temp gguf");
    let tbl = Arc::new(StaticNgramTable::open(&tmp_path).expect("mmap open static ngram gguf"));
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(tbl.order(), 4);
    assert_eq!(tbl.len(), 2);

    let mut hd = HybridDrafter::with_components(
        HybridArchProfile::dense(),
        SkeletonSam::new(),
        Some(tbl),
    );
    hd.index_prompt(&[5, 6, 7, 100, 101, 102]);
    let stats = AdaptiveSuffixStats::new();
    let mut out = [0i32; HYBRID_MAX_DRAFT];
    let meta = hd
        .propose_stage0_into(103, None, &stats, 128, &mut out)
        .expect("expected static mmap ngram stage-0 hit");
    assert_eq!(meta.kind, HybridDraftKind::StaticNgram);
    assert_eq!(&out[..meta.len], &[200, 201, 202, 203]);
}

#[test]
fn hybrid_drafter_stage0_caps_moe_vs_dense() {
    let mut prompt: Vec<i32> = (100..160).collect();
    prompt.extend_from_slice(&(100..112).collect::<Vec<i32>>());
    let stats = AdaptiveSuffixStats::new();

    let mut moe_hd = HybridDrafter::with_components(HybridArchProfile::moe(), SkeletonSam::new(), None);
    moe_hd.index_prompt(&prompt);
    let mut out_moe = [0i32; HYBRID_MAX_DRAFT];
    let m_short = moe_hd
        .propose_stage0_into(111, None, &stats, 256, &mut out_moe)
        .expect("moe short hit");
    assert!(m_short.len <= 7, "moe short copy_first cap expected <= 7, got {}", m_short.len);
    moe_hd.copy_mode_active = true;
    let m_long = moe_hd
        .propose_stage0_into(111, None, &stats, 256, &mut out_moe)
        .expect("moe streak hit");
    assert!(m_long.len >= 8 && m_long.len <= 15, "moe streak copy_first cap expected 8..=15, got {}", m_long.len);

    let mut dense_hd = HybridDrafter::with_components(HybridArchProfile::dense(), SkeletonSam::new(), None);
    dense_hd.index_prompt(&prompt);
    let mut out_dense = [0i32; HYBRID_MAX_DRAFT];
    let d_hit = dense_hd
        .propose_stage0_into(111, None, &stats, 256, &mut out_dense)
        .expect("dense hit");
    assert_eq!(d_hit.len, 31, "dense copy_first cap expected 31, got {}", d_hit.len);
}

#[test]
fn worth_scheduler_moe_vs_dense_and_init_k1() {
    let moe_cost = SpecCostModel::new(true, 256, 8);
    assert!(moe_cost.expected_active_experts(32) > moe_cost.expected_active_experts(8) * 2.0);
    let probs_b8 = [0.62, 0.58, 0.55, 0.50, 0.45, 0.35, 0.25, 0.18];
    let caps_b8 = [5; 8];
    let no_copy = [0; 8];
    let no_strag = [1.0; 8];
    let moe_plan = plan_worth_hetero_k(&moe_cost, &probs_b8, &caps_b8, &no_copy, &no_strag, 1, 64);
    assert!(
        moe_plan.total_m >= 10 && moe_plan.total_m <= 18,
        "MoE B=8 neural plan expected M in [10, 18], got M={} (k={:?})",
        moe_plan.total_m,
        moe_plan.k_vec
    );
    assert_eq!(moe_plan.k_vec[7], 1, "low-acceptance user should remain at init_k=1");

    let copy_hits = [4, 4, 4, 4, 4, 4, 0, 0];
    let moe_copy_plan = plan_worth_hetero_k(&moe_cost, &probs_b8, &caps_b8, &copy_hits, &no_strag, 1, 64);
    assert!(
        moe_copy_plan.total_m > 18,
        "MoE B=8 with 0-ms Stage-0 copy hits should exceed neural M=18 cap, got {}",
        moe_copy_plan.total_m
    );

    let dense_cost = SpecCostModel::new(false, 0, 0);
    let dense_probs = [0.72, 0.70, 0.68, 0.65, 0.62, 0.60, 0.58, 0.55];
    let dense_caps = [6; 8];
    let dense_plan = plan_worth_hetero_k(&dense_cost, &dense_probs, &dense_caps, &no_copy, &no_strag, 1, 64);
    assert_eq!(
        dense_plan.total_m, 32,
        "Dense B=8 free-lunch should admit M=32, got M={} (k={:?})",
        dense_plan.total_m, dense_plan.k_vec
    );
}

#[test]
fn exact_rejection_sampling_unbiased_distribution() {
    let target_logits = [1.8f32, 0.9, 0.2, -0.4, 1.1, -0.8];
    let draft_logits = [0.5f32, 1.7, 0.8, 0.4, 0.1, -0.2];
    let p_target = logits_to_filtered_probs(&target_logits, 1.0, 0, 1.0, 0.0);
    let p_draft = logits_to_filtered_probs(&draft_logits, 1.0, 0, 1.0, 0.0);

    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let trials = 60_000usize;
    let mut counts = [0usize; 6];
    for _ in 0..trials {
        let draft_tok = sample_categorical(&p_draft, &mut seed);
        let out_tok = match speculative_reject_step(draft_tok, &p_target, &p_draft, &mut seed) {
            RejectOutcome::Accept(t) | RejectOutcome::RejectResample(t) => t,
        };
        counts[out_tok as usize] += 1;
    }
    let mut tv = 0.0f64;
    for i in 0..6 {
        let emp = counts[i] as f64 / trials as f64;
        tv += (emp - p_target[i] as f64).abs();
    }
    tv *= 0.5;
    assert!(tv < 0.012, "exact rejection sampling TV distance too high: {tv:.5}");

    let mut identical_accepts = 0usize;
    for _ in 0..1000 {
        let dt = sample_categorical(&p_target, &mut seed);
        if matches!(speculative_reject_step(dt, &p_target, &p_target, &mut seed), RejectOutcome::Accept(_)) {
            identical_accepts += 1;
        }
    }
    assert_eq!(identical_accepts, 1000);

    let p_a = [1.0f32, 0.0, 0.0];
    let p_b = [0.0f32, 0.5, 0.5];
    for _ in 0..200 {
        match speculative_reject_step(1, &p_a, &p_b, &mut seed) {
            RejectOutcome::RejectResample(t) => assert_eq!(t, 0),
            RejectOutcome::Accept(_) => panic!("disjoint support must never accept"),
        }
    }

    let mut tree_counts = [0usize; 6];
    for _ in 0..trials {
        let d0 = sample_categorical(&p_draft, &mut seed);
        let d1 = sample_categorical(&p_draft, &mut seed);
        let cands: [(i32, &[f32]); 2] = [(d0, &p_draft), (d1, &p_draft)];
        let tok = match speculative_reject_tree_step(&cands, &p_target, &mut seed) {
            RejectOutcome::Accept(t) | RejectOutcome::RejectResample(t) => t,
        };
        tree_counts[tok as usize] += 1;
    }
    let mut tree_tv = 0.0f64;
    for i in 0..6 {
        let emp = tree_counts[i] as f64 / trials as f64;
        tree_tv += (emp - p_target[i] as f64).abs();
    }
    tree_tv *= 0.5;
    assert!(tree_tv < 0.012, "tree rejection sampling TV distance too high: {tree_tv:.5}");
}
