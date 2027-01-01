# Playground Series S6E12 — Final Scores & Post-Mortem Archive

- **Competition:** `playground-series-s6e12` (Predicting Employee Attrition, ROC-AUC)
- **Final Official Finish:** **16th / 3,524** (Top 0.45%) — Private LB **`0.83910`** (`A1_27u_CB008_V33_income7.csv` & `A2_rebuilt_clean_own5f_v2.csv`)
- **Best Unsubmitted Post-Mortem:** **`0.83912` Private** (`A2_rebuilt_clean_absPFN_g3.csv`, Public `0.83921`) — would have been **sole 12th / 3,524** (1u behind 9th / Ole-Jakob `0.83913`).
- **Archived Raw Files:** [kaggle_all_submissions.csv](file:///I:/competitions/employee_attrition/postmortem_20270101/kaggle_all_submissions.csv), [kaggle_leaderboard_top50.csv](file:///I:/competitions/employee_attrition/postmortem_20270101/kaggle_leaderboard_top50.csv), [kaggle_all_my_datasets.csv](file:///I:/competitions/employee_attrition/postmortem_20270101/kaggle_all_my_datasets.csv)

## All Scored Submissions (Sorted by Private LB)

| Ref | File | Public LB | Private LB | Date (UTC) | Description |
|---|---|---:|---:|---|---|
| `60804032` | `A2_rebuilt_clean_absPFN_g3.csv` | 0.83921 | **0.83912** | 2027-01-01 06:47:50 | Post-mortem late sub: A2_rebuilt_clean_absPFN_g3.csv |
| `60804049` | `A2_frozen_local.csv` | 0.83923 | **0.83911** | 2027-01-01 06:48:10 | Post-mortem late sub: A2_frozen_local.csv |
| `60804041` | `A2_rebuilt_319b_local.csv` | 0.83921 | **0.83911** | 2027-01-01 06:48:00 | Post-mortem late sub: A2_rebuilt_319b_local.csv |
| `60803974` | `A1_27u_income7_plus_HPVTEcap.csv` | 0.83926 | **0.83910** | 2027-01-01 06:46:15 | Post-mortem late sub: A1_27u_income7_plus_HPVTEcap.csv |
| `60789594` | `A1_27u_CB008_V33_income7.csv` | 0.83926 | **0.83910** | 2026-12-31 23:50:26 |  |
| `60789417` | `A2_rebuilt_clean_own5f_v2.csv` | 0.83921 | **0.83910** | 2026-12-31 23:41:37 | Track2 clean purity A2_rebuilt_clean_own5f_v2 sha6012d30f OOF0.8380230 own exact SKF5-42 only |
| `60803983` | `A2_CleanOwn5f_V33_v3.csv` | 0.83919 | **0.83910** | 2027-01-01 06:46:33 | Post-mortem late sub: A2_CleanOwn5f_V33_v3.csv |
| `60804027` | `A1_27u_extra_antiQ_absPFN_only.csv` | 0.83927 | **0.83909** | 2027-01-01 06:47:42 | Post-mortem late sub: A1_27u_extra_antiQ_absPFN_only.csv |
| `60804001` | `A1_live_incr_ownGreedy.csv` | 0.83927 | **0.83909** | 2027-01-01 06:46:59 | Post-mortem late sub: A1_live_incr_ownGreedy.csv |
| `60803992` | `A1_live_minus394v2cb_s006.csv` | 0.83927 | **0.83909** | 2027-01-01 06:46:50 | Post-mortem late sub: A1_live_minus394v2cb_s006.csv |
| `60784531` | `A1_26u_antiQ_absPFN_g3.csv` | 0.83927 | **0.83909** | 2026-12-31 20:16:35 | A1_26u_antiQ_absPFN_g3: live 0.83926 + antiQ + orth-/ePFN/(0.005) + new_3gate / CV 0.8380591 (+2.10u vs 607840 |
| `60784060` | `A1_frozen_local.csv` | 0.83926 | **0.83909** | 2026-12-31 19:51:49 | A1_frozen_local: Sub5(0.83924) + frozen signed + disagreement weighting (V19/345/212-290) CV 0.8380382 (+3.72u |
| `60803988` | `A1_27u_CB008_V33_extra27.csv` | 0.83924 | **0.83909** | 2027-01-01 06:46:42 | Post-mortem late sub: A1_27u_CB008_V33_extra27.csv |
| `60804053` | `A1_26u_antiQ_local.csv` | 0.83928 | **0.83908** | 2027-01-01 06:48:18 | Post-mortem late sub: A1_26u_antiQ_local.csv |
| `60804056` | `A1_26u_dec24_local.csv` | 0.83927 | **0.83908** | 2027-01-01 06:48:26 | Post-mortem late sub: A1_26u_dec24_local.csv |
| `60804928` | `Track_16u__Arm1_391C_med_row.csv` | 0.83922 | **0.83908** | 2027-01-01 07:14:55 | Post-mortem recency batch: Track_16u__Arm1_391C_med_row.csv |
| `60804921` | `Track_16u__Arm1_391C_med_wllr.csv` | 0.83922 | **0.83908** | 2027-01-01 07:14:46 | Post-mortem recency batch: Track_16u__Arm1_391C_med_wllr.csv |
| `60804918` | `Track_16u__Arm1_391C_med_quad.csv` | 0.83921 | **0.83908** | 2027-01-01 07:14:37 | Post-mortem recency batch: Track_16u__Arm1_391C_med_quad.csv |
| `60804874` | `Track_16u__Arm2_joint_directauc_residual.csv` | 0.83921 | **0.83908** | 2027-01-01 07:13:29 | Post-mortem recency batch: Track_16u__Arm2_joint_directauc_residual.csv |
| `60804864` | `Track_16u__Arm4_zero_dof_gen_composite_alpha.csv` | 0.83921 | **0.83908** | 2027-01-01 07:13:12 | Post-mortem recency batch: Track_16u__Arm4_zero_dof_gen_composite_alpha.csv |
| `60804012` | `A1_27u_B4f_bumper.csv` | 0.83925 | **0.83907** | 2027-01-01 06:47:16 | Post-mortem late sub: A1_27u_B4f_bumper.csv |
| `60804008` | `A1_live_plusGPU5_ZeroFit.csv` | 0.83924 | **0.83907** | 2027-01-01 06:47:08 | Post-mortem late sub: A1_live_plusGPU5_ZeroFit.csv |
| `60804939` | `Track_16u__Arm1_394_fieldllr_tabm.csv` | 0.83922 | **0.83907** | 2027-01-01 07:15:04 | Post-mortem recency batch: Track_16u__Arm1_394_fieldllr_tabm.csv |
| `60804966` | `Sub1_Track16u_Clean_Arm1_361v3BlendMT.csv` | 0.83921 | **0.83907** | 2027-01-01 07:15:40 | Post-mortem recency batch: Sub1_Track16u_Clean_Arm1_361v3BlendMT.csv |
| `60804943` | `Track_16u__Arm1_394_fieldllr_lin.csv` | 0.83921 | **0.83907** | 2027-01-01 07:15:13 | Post-mortem recency batch: Track_16u__Arm1_394_fieldllr_lin.csv |
| `60804912` | `Track_16u__Arm1_393C_gpt2large_k4.csv` | 0.83921 | **0.83907** | 2027-01-01 07:14:29 | Post-mortem recency batch: Track_16u__Arm1_393C_gpt2large_k4.csv |
| `60804905` | `Track_16u__Arm1_393D_gpt2med_k8.csv` | 0.83921 | **0.83907** | 2027-01-01 07:14:21 | Post-mortem recency batch: Track_16u__Arm1_393D_gpt2med_k8.csv |
| `60804902` | `Track_16u__Arm1_393B_gpt2small_ta.csv` | 0.83921 | **0.83907** | 2027-01-01 07:14:11 | Post-mortem recency batch: Track_16u__Arm1_393B_gpt2small_ta.csv |
| `60804895` | `Track_16u__Arm1_393A_gptneo125m.csv` | 0.83921 | **0.83907** | 2027-01-01 07:14:03 | Post-mortem recency batch: Track_16u__Arm1_393A_gptneo125m.csv |
| `60804890` | `Track_16u__Arm1_405_combo_xgb.csv` | 0.83921 | **0.83907** | 2027-01-01 07:13:55 | Post-mortem recency batch: Track_16u__Arm1_405_combo_xgb.csv |
| `60804884` | `Track_16u__Arm1_402_em_lgb.csv` | 0.83921 | **0.83907** | 2027-01-01 07:13:46 | Post-mortem recency batch: Track_16u__Arm1_402_em_lgb.csv |
| `60804877` | `Track_16u__Arm1_403_copula_xgb.csv` | 0.83921 | **0.83907** | 2027-01-01 07:13:38 | Post-mortem recency batch: Track_16u__Arm1_403_copula_xgb.csv |
| `60804869` | `Track_16u__Arm3_joint_group_balanced_rg_rl_directauc.csv` | 0.83921 | **0.83907** | 2027-01-01 07:13:21 | Post-mortem recency batch: Track_16u__Arm3_joint_group_balanced_rg_rl_directauc.csv |
| `60728106` | `Sub2_Track16u_Clean_Arm1_369_383TabM.csv` | 0.83921 | **0.83907** | 2026-12-30 16:29:47 | Sub2 Track16u CleanZeroES OOF 0.8379821 (+16.83e-6 5/5 p=0.0220): 0.80*(LIVE_17u+361v3_16u_BlendMT)+0.16*369_1 |
| `60805001` | `sub_TrackB_FullRefitMaxCV.csv` | 0.83919 | **0.83907** | 2027-01-01 07:16:18 | Post-mortem recency batch: sub_TrackB_FullRefitMaxCV.csv |
| `60535991` | `sub_TrackB_FullRefitMaxCV.csv` | 0.83919 | **0.83907** | 2026-12-27 04:39:23 | Sub7 TrackB FullRefitMaxCV: Raw48(lam10,g0)+QH+0.07d247+0.04d270(VICReg)+0.03swap264 / CV 0.838016452 (+4.679u |
| `60804018` | `A1_27u_F5_hpvte9_absPFN_antiQ.csv` | 0.83925 | **0.83906** | 2027-01-01 06:47:25 | Post-mortem late sub: A1_27u_F5_hpvte9_absPFN_antiQ.csv |
| `60717564` | `sub_368v4_Clean17u_Plus369HardRow_DirectAUC_nonneg.csv` | 0.83919 | **0.83906** | 2026-12-30 11:46:57 | 368v4 17u CLEAN-ZERO-ES LIVE_a60 + 369_HardRow_GroupLR + 345_GPT2(rng5/6/7) + 360i_999k + 364/365/362/368/360h |
| `60803979` | `A2_rebuilt_clean_own5f_v3.csv` | 0.83915 | **0.83906** | 2027-01-01 06:46:24 | Post-mortem late sub: A2_rebuilt_clean_own5f_v3.csv |
| `60804982` | `sub_258c_clean_abulrob_monya1.csv` | 0.83910 | **0.83906** | 2027-01-01 07:16:00 | Post-mortem recency batch: sub_258c_clean_abulrob_monya1.csv |
| `60568437` | `sub_258c_clean_abulrob_monya1.csv` | 0.83910 | **0.83906** | 2026-12-27 16:28:11 | Clean 258c (core235+283br+gpt2own+abulrob13g+monya1_7g, zero m185/64-nowhere) / 5F CV 0.837976772 (+0.711u vs  |
| `60804851` | `Track_22u__Arm1_391C_med_row.csv` | 0.83925 | **0.83905** | 2027-01-01 07:12:45 | Post-mortem recency batch: Track_22u__Arm1_391C_med_row.csv |
| `60804845` | `Track_22u__Arm1_391C_med_wllr.csv` | 0.83924 | **0.83905** | 2027-01-01 07:12:36 | Post-mortem recency batch: Track_22u__Arm1_391C_med_wllr.csv |
| `60804841` | `Track_22u__Arm1_391C_med_quad.csv` | 0.83924 | **0.83905** | 2027-01-01 07:12:28 | Post-mortem recency batch: Track_22u__Arm1_391C_med_quad.csv |
| `60804804` | `Track_22u__Arm2_joint_directauc_residual.csv` | 0.83924 | **0.83905** | 2027-01-01 07:11:18 | Post-mortem recency batch: Track_22u__Arm2_joint_directauc_residual.csv |
| `60804793` | `Track_22u__Arm4_zero_dof_gen_composite_alpha.csv` | 0.83924 | **0.83905** | 2027-01-01 07:10:59 | Post-mortem recency batch: Track_22u__Arm4_zero_dof_gen_composite_alpha.csv |
| `60804977` | `sub_302_S5_SafePlus_L1_lam50.csv` | 0.83920 | **0.83905** | 2027-01-01 07:15:50 | Post-mortem recency batch: sub_302_S5_SafePlus_L1_lam50.csv |
| `60574549` | `sub_302_S5_SafePlus_L1_lam50.csv` | 0.83920 | **0.83905** | 2026-12-27 19:14:55 | 302 S5_SafePlus L1_Plus_r (Sub5+Q+H+sglm42+r283b w>=0 lam50) / CV 0.8379863 (+1.67u 5/5, R_S5=0.966) / sha faa |
| `60804024` | `A1_27u_M1_B4f_R6_Own2_MaxGain.csv` | 0.83919 | **0.83905** | 2027-01-01 06:47:34 | Post-mortem late sub: A1_27u_M1_B4f_R6_Own2_MaxGain.csv |
| `60676158` | `sub_359_16u_Track2_RankLogit_a60.csv` | 0.83917 | **0.83905** | 2026-12-29 17:33:46 | 359 16u Track2 RankLogit a60 (100% clean zero-ES per-regime bagged signed HC on A2) CV 0.837965589 (+1.503u vs |
| `60804959` | `Sub3_Track22u_MaxGain_Arm1_361v3BlendMT.csv` | 0.83924 | **0.83904** | 2027-01-01 07:15:32 | Post-mortem recency batch: Sub3_Track22u_MaxGain_Arm1_361v3BlendMT.csv |
| `60804949` | `Sub4_Track22u_MaxGain_Arm1_385multi_383TabM.csv` | 0.83924 | **0.83904** | 2027-01-01 07:15:22 | Post-mortem recency batch: Sub4_Track22u_MaxGain_Arm1_385multi_383TabM.csv |
| `60804860` | `Track_22u__Arm1_394_fieldllr_lin.csv` | 0.83924 | **0.83904** | 2027-01-01 07:13:03 | Post-mortem recency batch: Track_22u__Arm1_394_fieldllr_lin.csv |
| `60804856` | `Track_22u__Arm1_394_fieldllr_tabm.csv` | 0.83924 | **0.83904** | 2027-01-01 07:12:54 | Post-mortem recency batch: Track_22u__Arm1_394_fieldllr_tabm.csv |
| `60804837` | `Track_22u__Arm1_393C_gpt2large_k4.csv` | 0.83924 | **0.83904** | 2027-01-01 07:12:19 | Post-mortem recency batch: Track_22u__Arm1_393C_gpt2large_k4.csv |
| `60804836` | `Track_22u__Arm1_393D_gpt2med_k8.csv` | 0.83924 | **0.83904** | 2027-01-01 07:12:11 | Post-mortem recency batch: Track_22u__Arm1_393D_gpt2med_k8.csv |
| `60804834` | `Track_22u__Arm1_393B_gpt2small_ta.csv` | 0.83924 | **0.83904** | 2027-01-01 07:12:03 | Post-mortem recency batch: Track_22u__Arm1_393B_gpt2small_ta.csv |
| `60804829` | `Track_22u__Arm1_393A_gptneo125m.csv` | 0.83924 | **0.83904** | 2027-01-01 07:11:53 | Post-mortem recency batch: Track_22u__Arm1_393A_gptneo125m.csv |
| `60804823` | `Track_22u__Arm1_405_combo_xgb.csv` | 0.83924 | **0.83904** | 2027-01-01 07:11:44 | Post-mortem recency batch: Track_22u__Arm1_405_combo_xgb.csv |
| `60804814` | `Track_22u__Arm1_402_em_lgb.csv` | 0.83924 | **0.83904** | 2027-01-01 07:11:35 | Post-mortem recency batch: Track_22u__Arm1_402_em_lgb.csv |
| `60804809` | `Track_22u__Arm1_403_copula_xgb.csv` | 0.83924 | **0.83904** | 2027-01-01 07:11:26 | Post-mortem recency batch: Track_22u__Arm1_403_copula_xgb.csv |
| `60804798` | `Track_22u__Arm3_joint_group_balanced_rg_rl_directauc.csv` | 0.83924 | **0.83904** | 2027-01-01 07:11:10 | Post-mortem recency batch: Track_22u__Arm3_joint_group_balanced_rg_rl_directauc.csv |
| `60728048` | `Sub5_Track22u_MaxGain_Arm1_385inc_383TabM.csv` | 0.83924 | **0.83904** | 2026-12-30 16:27:59 | Sub5 Track22u MaxGain OOF 0.8380009 (+8.13e-6 5/5 p=0.0165): 0.68*(LIVE_23u+361v3_22u_BlendMT)+0.30*385_inc+0. |
| `60717117` | `sub_368v4_23u_DirectAUC_nonneg_proper.csv` | 0.83922 | **0.83904** | 2026-12-30 11:32:57 | 368v4 23u LIVE_a60 + 345_GPT2(rng5/6/7) + 360i_Transductive999k + 361d_Overcorr + 365_QDA_Nystrom DirectAUC no |
| `60803873` | `A1_27u_C2_ZeroL2_10f_Super.csv` | 0.83921 | **0.83904** | 2027-01-01 06:44:02 | Post-mortem late sub: A1_27u_C2_ZeroL2_10f_Super.csv |
| `60626146` | `submission_T2__ZD_nn_fam_deotte_all_wd12_wnn02_na334.csv` | 0.83920 | **0.83904** | 2026-12-28 18:27:49 | Sub5 336 Opt3b T2__ZD_nn_fam_deotte_all_wd12_wnn02_na334 zero-DOF gate-PASS P4_inc150+0.12*Deotte(331+332)+0.0 |
| `60805008` | `sub_TrackA_SafeNonNeg.csv` | 0.83919 | **0.83904** | 2027-01-01 07:16:28 | Post-mortem recency batch: sub_TrackA_SafeNonNeg.csv |
| `60620471` | `submission_A10_fixed_Lprobe_plus__w120.csv` | 0.83916 | **0.83904** | 2026-12-28 15:39:45 | 333 clean-v2 A10_fixed_Lprobe_plus_w120 CV 0.837951103 (+1.226u vs clean_v1 5/5 z+2.11; 331+332+324+327 0-ES 0 |
| `60609629` | `submission_slot35__P2_subset_pruned_clean_best_a300__incdec_lam150.csv` | 0.83916 | **0.83904** | 2026-12-28 10:40:17 | 321 clean-v1: P2_strict28+11clean(314+310a+247+320+318) a300 + IncDec lam150 (0 ES, 0 #5; CV 0.8379388, +3.64u |
| `60676155` | `sub_359_22u_Track1B_RankGauss_a60.csv` | 0.83923 | **0.83903** | 2026-12-29 17:33:38 | 359 22u Track1B RankGauss a60 (per-regime bagged signed HC + T2 clusters, 0 T3 ES) CV 0.837992646 (+1.256u vs  |
| `60805018` | `submission_sub6_jointref.csv` | 0.83921 | **0.83903** | 2027-01-01 07:16:37 | Post-mortem recency batch: submission_sub6_jointref.csv |
| `60624125` | `submission_T1__ZD_div_plus_wd10_wcsv030.csv` | 0.83921 | **0.83903** | 2026-12-28 17:23:10 | Sub3 336 T1__ZD_div_plus_wd10_wcsv030 zero-DOF Sub5+Deotte(331+332)+327_ded_csv+334_ResMLP+324_bpe_rev CV 0.83 |
| `60508696` | `submission_sub6_jointref.csv` | 0.83921 | **0.83903** | 2026-12-26 16:37:02 | Sub6: Sub5 + 0.07*d240 + 0.03*d120 + 0.20*raw_s_glm / CV 0.837988048 (+1.839u 5/5) |
| `60805025` | `sub5_skf42_sub2_212_w07_209ep120_w03_237matchedC_w05_clean.csv` | 0.83922 | **0.83902** | 2027-01-01 07:16:46 | Post-mortem recency batch: sub5_skf42_sub2_212_w07_209ep120_w03_237matchedC_w05_clean.csv |
| `60624563` | `submission_T1__ZD_nn_fam_deotte_all_wd10_wnn02_na334.csv` | 0.83922 | **0.83902** | 2026-12-28 17:35:45 | Sub4 336 T1__ZD_nn_fam_deotte_all_wd10_wnn02_na334 zero-DOF gate-PASS Sub5+0.10*Deotte(331+332)+0.02*334_ResML |
| `60492219` | `sub5_skf42_sub2_212_w07_209ep120_w03_237matchedC_w05_clean.csv` | 0.83922 | **0.83902** | 2026-12-26 09:35:08 | Sub5: Sub2 + 7% 212 DriverTop + 3% 209 ep120 + 5% 237 matched-C ep60 contrast (CV 0.8379697, +3.12u vs Sub2, 5 |
| `60803896` | `A1_27u_C5_HighParity_SepParAUC.csv` | 0.83919 | **0.83901** | 2027-01-01 06:44:29 | Post-mortem late sub: A1_27u_C5_HighParity_SepParAUC.csv |
| `60803962` | `A1_27u_C7_Joint_HighParity.csv` | 0.83918 | **0.83901** | 2027-01-01 06:45:50 | Post-mortem late sub: A1_27u_C7_Joint_HighParity.csv |
| `60803879` | `A1_27u_C3_ZeroDavut_HighParity.csv` | 0.83917 | **0.83901** | 2027-01-01 06:44:10 | Post-mortem late sub: A1_27u_C3_ZeroDavut_HighParity.csv |
| `60803891` | `A1_27u_C3_ZeroDavut_Super.csv` | 0.83915 | **0.83901** | 2027-01-01 06:44:21 | Post-mortem late sub: A1_27u_C3_ZeroDavut_Super.csv |
| `60803867` | `A1_27u_C4_ZeroL2_V33_Super.csv` | 0.83910 | **0.83901** | 2027-01-01 06:43:53 | Post-mortem late sub: A1_27u_C4_ZeroL2_V33_Super.csv |
| `60805029` | `sub_skf42_sub4_zeroAlex_Sub2_209_ep60w02_ep120w03_clean.csv` | 0.83920 | **0.83900** | 2027-01-01 07:16:56 | Post-mortem recency batch: sub_skf42_sub4_zeroAlex_Sub2_209_ep60w02_ep120w03_clean.csv |
| `60485271` | `sub_skf42_sub4_zeroAlex_Sub2_209_ep60w02_ep120w03_clean.csv` | 0.83920 | **0.83900** | 2026-12-26 06:51:37 | Sub 4/6: zero-Alex 0.95*Sub2+0.02*209_ep60+0.03*209_ep120 (CV 0.837951202, +1.272u/+1.344u/+1.329u 3sp, 15/15, |
| `60803902` | `A1_27u_C5_Balanced_SepParAUC.csv` | 0.83919 | **0.83900** | 2027-01-01 06:44:38 | Post-mortem late sub: A1_27u_C5_Balanced_SepParAUC.csv |
| `60803952` | `A1_27u_C7_Zero10fL2_Clean.csv` | 0.83913 | **0.83900** | 2027-01-01 06:45:42 | Post-mortem late sub: A1_27u_C7_Zero10fL2_Clean.csv |
| `60805038` | `sub_skf42_C2_gpt2_revorder_207_5fold_frozen05_clean.csv` | 0.83921 | **0.83899** | 2027-01-01 07:17:13 | Post-mortem recency batch: sub_skf42_C2_gpt2_revorder_207_5fold_frozen05_clean.csv |
| `60473107` | `sub_skf42_C2_gpt2_revorder_207_5fold_frozen05_clean.csv` | 0.83921 | **0.83899** | 2026-12-26 01:53:36 | Sub 2/6: C2 + 5% frozen 5-fold 207 GPT2-12L-RevOrder-LLR (CV 0.837938482, +0.864u, z=+2.07, 5/5 S42, 14/15 3-s |
| `60805043` | `sub_skf42_C2_gpt2_revorder_207_f0_swap50_clean.csv` | 0.83919 | **0.83899** | 2027-01-01 07:17:22 | Post-mortem recency batch: sub_skf42_C2_gpt2_revorder_207_f0_swap50_clean.csv |
| `60455207` | `sub_skf42_C2_gpt2_revorder_207_f0_swap50_clean.csv` | 0.83919 | **0.83899** | 2026-12-25 17:15:02 | Sub1/6 C2 + 50/50 col43 swap with GPT2-12L-RevOrder-LLR (207 Fold0, 5-fold C1+185 preserved); Fold0 CV 0.83805 |
| `60805034` | `sub_skf42_sub3_ArmB_ncGLM_207w05_209_ep60w01_ep120w04_clean.csv` | 0.83918 | **0.83899** | 2027-01-01 07:17:05 | Post-mortem recency batch: sub_skf42_sub3_ArmB_ncGLM_207w05_209_ep60w01_ep120w04_clean.csv |
| `60803968` | `A1_27u_C7_Joint_Balanced.csv` | 0.83918 | **0.83899** | 2027-01-01 06:45:58 | Post-mortem late sub: A1_27u_C7_Joint_Balanced.csv |
| `60484541` | `sub_skf42_sub3_ArmB_ncGLM_207w05_209_ep60w01_ep120w04_clean.csv` | 0.83918 | **0.83899** | 2026-12-26 06:34:44 | Sub 3/6: 0.95*(0.95*ArmB_ncGLM+0.05*207_5fold)+0.01*209_ep60+0.04*209_ep120 (CV 0.837959536, +2.105u/+2.263u 3 |
| `60803924` | `A1_27u_C5_MaxGain_V33_Super.csv` | 0.83916 | **0.83899** | 2027-01-01 06:45:05 | Post-mortem late sub: A1_27u_C5_MaxGain_V33_Super.csv |
| `60805138` | `local_43c_z75_suffix20.csv` | 0.83910 | **0.83899** | 2027-01-01 07:19:31 | Post-mortem recency batch: local_43c_z75_suffix20.csv |
| `60803853` | `A1_27u_C4_Clean_ZeroL2_Super.csv` | 0.83909 | **0.83899** | 2027-01-01 06:43:35 | Post-mortem late sub: A1_27u_C4_Clean_ZeroL2_Super.csv |
| `60803911` | `A1_27u_C5_MaxGain22u_SepAUC.csv` | 0.83918 | **0.83898** | 2027-01-01 06:44:47 | Post-mortem late sub: A1_27u_C5_MaxGain22u_SepAUC.csv |
| `60805129` | `local_43c_z50_suffix20.csv` | 0.83911 | **0.83898** | 2027-01-01 07:19:22 | Post-mortem recency batch: local_43c_z50_suffix20.csv |
| `60805151` | `sub_skf42_39c_p0_zlogit_bpedelta_clean.csv` | 0.83908 | **0.83898** | 2027-01-01 07:19:50 | Post-mortem recency batch: sub_skf42_39c_p0_zlogit_bpedelta_clean.csv |
| `60267313` | `sub_skf42_39c_p0_zlogit_bpedelta_clean.csv` | 0.83908 | **0.83898** | 2026-12-22 08:55:17 | clean SKF5-42 39c P0 z-logit + income BPE delta, CV 0.8378667 (+2.69u 4/5, 3-split +3.48u), zero dipoles |
| `60803918` | `A1_27u_C5_MaxGain22u_P2_SepAUC.csv` | 0.83917 | **0.83897** | 2027-01-01 06:44:57 | Post-mortem late sub: A1_27u_C5_MaxGain22u_P2_SepAUC.csv |
| `60007150` | `submission_consolidated_Aplus_all23.csv` | 0.83899 | **0.83897** | 2026-12-17 11:05:29 | Consolidated Recipe A A+ all23: Expanded365 + two-recipe LGB/XGB + field pos4 + compact384/full503 validators  |
| `60805056` | `cand3_C2_ref2_zero_stage2_l3_vedant_plus_185_w007.csv` | 0.83920 | **0.83896** | 2027-01-01 07:17:41 | Post-mortem recency batch: cand3_C2_ref2_zero_stage2_l3_vedant_plus_185_w007.csv |
| `60805052` | `sub_skf42_cand3_C2_zero_stage2_clean.csv` | 0.83920 | **0.83896** | 2027-01-01 07:17:32 | Post-mortem recency batch: sub_skf42_cand3_C2_zero_stage2_clean.csv |
| `60426294` | `sub_skf42_cand3_C2_zero_stage2_clean.csv` | 0.83920 | **0.83896** | 2026-12-25 04:20:48 | cand3_C2 zero-TFLM-Stage-2: 42c+raw154_k32_bayessep + L3 ADD Vedant + 185_A2_Log w0.07; split42 CV 0.837929842 |
| `60805148` | `sub_skf42_43c_poolB_ranklogit_bpedelta_clean.csv` | 0.83914 | **0.83896** | 2027-01-01 07:19:41 | Post-mortem recency batch: sub_skf42_43c_poolB_ranklogit_bpedelta_clean.csv |
| `60268269` | `sub_skf42_43c_poolB_ranklogit_bpedelta_clean.csv` | 0.83914 | **0.83896** | 2026-12-22 09:17:53 | clean SKF5-42 43c PoolB rank-logit + income BPE delta, CV 0.8378533 (+1.35u, 3-split +1.43u, net +1.35u), zero |
| `60803860` | `A1_27u_C4plusGPU_ZeroL2.csv` | 0.83905 | **0.83896** | 2027-01-01 06:43:44 | Post-mortem late sub: A1_27u_C4plusGPU_ZeroL2.csv |
| `60008794` | `submission_ABrank_with_B25_signed_l2.csv` | 0.83902 | **0.83896** | 2026-12-17 11:42:38 | Stage4 ABrank_with_B25_signed_l2: nested rank-space combo of frozen Consolidated388 A+ and latest 25-input Rec |
| `60805072` | `cand1_C5_sub3_l3_vedant_plus_185_w007.csv` | 0.83922 | **0.83895** | 2027-01-01 07:17:59 | Post-mortem recency batch: cand1_C5_sub3_l3_vedant_plus_185_w007.csv |
| `60805061` | `cand2_C3_sub3_purefrozen_wv015_w185005_w188002.csv` | 0.83919 | **0.83895** | 2027-01-01 07:17:49 | Post-mortem recency batch: cand2_C3_sub3_purefrozen_wv015_w185005_w188002.csv |
| `60805114` | `sub_skf42_42c_et_swap_xgb_clean.csv` | 0.83918 | **0.83895** | 2027-01-01 07:18:54 | Post-mortem recency batch: sub_skf42_42c_et_swap_xgb_clean.csv |
| `60805107` | `sub_skf42_43c_et_tflm_tf27_clean.csv` | 0.83918 | **0.83895** | 2027-01-01 07:18:46 | Post-mortem recency batch: sub_skf42_43c_et_tflm_tf27_clean.csv |
| `60805089` | `sub_skf42_47c_d_top1_clean.csv` | 0.83918 | **0.83895** | 2027-01-01 07:18:19 | Post-mortem recency batch: sub_skf42_47c_d_top1_clean.csv |
| `60407192` | `sub_skf42_47c_d_top1_clean.csv` | 0.83918 | **0.83895** | 2026-12-24 18:47:45 | 47c_d_top1: 165_46c+154_k32_bayessep (pure Stage-1 154), 3-split CV +1.364u vs Sub3, dip_ok=True |
| `60369801` | `sub_skf42_43c_et_tflm_tf27_clean.csv` | 0.83918 | **0.83895** | 2026-12-24 03:01:21 | 43c_et_tflm_tf27: 42c_et_swap_xgb + CompactBPE_TFLM41_tf27_L2Log, 3-split Panel-2 CV +1.555u vs 38c (+0.313u / |
| `60365679` | `sub_skf42_42c_et_swap_xgb_clean.csv` | 0.83918 | **0.83895** | 2026-12-24 01:33:45 | 42c_et_swap_xgb: 38c+ExpR+A1+CatBoost_d4+LGB_ET_d6_SurpShift, 3-split Panel-2 CV +1.241u mean, 12/15 folds, di |
| `60805119` | `sub_skf42_38c_37c_dedup_expr2a_labelfree_clean.csv` | 0.83916 | **0.83895** | 2027-01-01 07:19:02 | Post-mortem recency batch: sub_skf42_38c_37c_dedup_expr2a_labelfree_clean.csv |
| `60314120` | `sub_skf42_38c_37c_dedup_expr2a_labelfree_clean.csv` | 0.83916 | **0.83895** | 2026-12-23 05:06:06 | Clean 37c dedup + Exp R2a LabelFree SharedFieldNet SKF5-42 CV 0.8378833 |
| `60803971` | `A1_27u_C7_Joint_MaxGain.csv` | 0.83915 | **0.83895** | 2027-01-01 06:46:06 | Post-mortem late sub: A1_27u_C7_Joint_MaxGain.csv |
| `60788681` | `A1_27u_C5plusGPU_MaxGain.csv` | 0.83915 | **0.83895** | 2026-12-31 23:10:17 | C5plusGPU_MaxGain exploration sha9fef7388 OOF0.8382784 +21.9u vs live |
| `60225455` | `sub_skf42_42m_clean_tabpfn4v2_tabm_orignov_conv_pickB.csv` | 0.83913 | **0.83895** | 2026-12-21 15:02:43 | clean SKF5-42 42m PoolB conv PickB, 38m+OrigNov+TabM+TabPFN4_V2, CV 0.8378398 (+1.31u 5/5), zero dipoles |
| `60805125` | `sub_skf42_40c_ranklogit_bpedelta_next2060gentf_clean.csv` | 0.83912 | **0.83895** | 2027-01-01 07:19:12 | Post-mortem recency batch: sub_skf42_40c_ranklogit_bpedelta_next2060gentf_clean.csv |
| `60276756` | `sub_skf42_40c_ranklogit_bpedelta_next2060gentf_clean.csv` | 0.83912 | **0.83895** | 2026-12-22 12:42:28 | clean SKF5-42 40c rank-logit + income BPE delta + next2060 gentf_fixed_bag4 swap, CV 0.8378618 (+0.85u 4/5 vs  |
| `60803930` | `A1_27u_C6_HighParity_MultiScale.csv` | 0.83911 | **0.83895** | 2027-01-01 06:45:14 | Post-mortem late sub: A1_27u_C6_HighParity_MultiScale.csv |
| `60229656` | `sub_skf42_42m_poolB_D3blend_5050_conv_aucdirect.csv` | 0.83911 | **0.83895** | 2026-12-21 16:51:19 | clean SKF5-42 42m PoolB+D3 50/50 conv+AUC-Direct, CV 0.8378459 (+0.61u 4/5 vs 0.83913), zero dipoles |
| `60805104` | `sub_skf42_43c_swap_k32_QuadOnly_clean.csv` | 0.83919 | **0.83894** | 2027-01-01 07:18:38 | Post-mortem recency batch: sub_skf42_43c_swap_k32_QuadOnly_clean.csv |
| `60389941` | `sub_skf42_43c_swap_k32_QuadOnly_clean.csv` | 0.83919 | **0.83894** | 2026-12-24 10:26:02 | 43c_swap_k32_QuadOnly: 42c_et + TFLM41_k32_QuadOnly_L2Log, 3-split Panel-2 CV +2.033u vs 38c (+0.478u vs 43c), |
| `60203018` | `sub_skf42_38m_hybrid_conv_pickB.csv` | 0.83908 | **0.83893** | 2026-12-21 05:57:49 | clean SKF5-42 38m_hybrid converged PickB, B5_K6+gpt_hybrid, CV 0.8378267, 5/5 folds, Pre-TabPFN |
| `60049634` | `candAB_bestjointA_vs_B25.csv` | 0.83897 | **0.83893** | 2026-12-18 07:28:04 | canon20261218 CAND-AB BestJointA vs B25 strict AB-rank; local strict .837655648 (+9.33u vs AB-rank .837562356, |
| `60021758` | `submission_S1_ABrank_v2_exact33_glmraw.csv` | 0.83895 | **0.83893** | 2026-12-17 17:50:56 | S1 continuation Recipe AB: A+ + exact33 + GLM94-ResLGB94 contrast; ABrank with B25 signed_l2 (local v2 +11.82u |
| `60104920` | `ABrank_corrected426.csv` | 0.83894 | **0.83893** | 2026-12-19 09:21:43 | Corrected 426 AB-rank with matched combiner basis and B25, alpha 0.01 |
| `60186919` | `sub_skf42_wave23_altan_pickB_31m.csv` | 0.83907 | **0.83892** | 2026-12-20 23:00:03 | SKF5-42 wave23 clean 31-member altan PickB (Pre-TabPFN): nested OOF 0.837817 (+12.1u vs StackBase352, 4/5 fold |
| `59990548` | `submission_expanded_best4.csv` | 0.83896 | **0.83892** | 2026-12-17 02:53:41 | Expanded best4: production361 + 4 LLR carriers (LR constr_all9_seeds, XGB AB_mean9, GLMboost constr_AB_mean9,  |
| `60803937` | `A1_27u_C6_Balanced_MultiScale.csv` | 0.83910 | **0.83891** | 2027-01-01 06:45:23 | Post-mortem late sub: A1_27u_C6_Balanced_MultiScale.csv |
| `60805100` | `sub_skf42_49c_154bayessep_xgb170_tabm173_clean.csv` | 0.83914 | **0.83890** | 2027-01-01 07:18:29 | Post-mortem recency batch: sub_skf42_49c_154bayessep_xgb170_tabm173_clean.csv |
| `60805082` | `sub_skf42_49c_xgb170_tabm173_clean.csv` | 0.83914 | **0.83890** | 2027-01-01 07:18:09 | Post-mortem recency batch: sub_skf42_49c_xgb170_tabm173_clean.csv |
| `60407202` | `sub_skf42_49c_xgb170_tabm173_clean.csv` | 0.83914 | **0.83890** | 2026-12-24 18:48:01 | 49c_d_top1_xgb170_tabm173: 165_46c+154_k32_bayessep+XGB170+TabM173, 3-split CV +4.484u vs Sub3, 14/15 folds, d |
| `60803944` | `A1_27u_C6_MaxGain_MultiScale.csv` | 0.83908 | **0.83889** | 2027-01-01 06:45:33 | Post-mortem late sub: A1_27u_C6_MaxGain_MultiScale.csv |
| `60150663` | `sub_skf42_urad_pickB_7m_pre_storyteller.csv` | 0.83900 | **0.83889** | 2026-12-20 05:57:00 | SKF5-42 URAD AUC-Direct PickB 7-member K4 pre-Storyteller |
| `60218971` | `sub_skf42_54m_v4_orignov_tabm_conv_pickB.csv` | 0.83904 | **0.83888** | 2026-12-21 12:29:42 | clean SKF5-42 54m selective conv PickB, v4_native14+LGB_OrigNov+Official_TabM, CV 0.8378706 (+4.4u), Pre-TabPF |
| `59974942` | `submission_production_final.csv` | 0.83881 | **0.83884** | 2026-12-16 16:45:06 | production unpruned361 signed-L2 alpha300: 352 public + 9 regenerated additions, canonical9 9/9; local nested  |
| `59815544` | `submission (1).csv` | 0.83900 | **0.83877** | 2026-12-13 15:18:47 |  |
| `59793582` | `cand1_areeb.csv` | 0.83900 | **0.83877** | 2026-12-13 06:53:58 | cand1 v2 on Areeb83902 base: pruned10-proxy consolidated directions +3.78t stacked, HALNet/gam contrasts adopt |
| `59887972` | `submission_83906_b1only.csv` | 0.83906 | **0.83876** | 2026-12-14 21:28:36 | 83906 + B1 hier delta only (slot fallback probe) |
| `59887966` | `submission_83906_verbatim.csv` | 0.83906 | **0.83876** | 2026-12-14 21:28:20 | 83906 verbatim anchor (goodpjw Part4 V22) |
| `59887977` | `submission_83906_dir2half.csv` | 0.83905 | **0.83875** | 2026-12-14 21:28:46 | 83906 + dir2 half dose hedge |
| `59887964` | `submission_83906_dir2_b1.csv` | 0.83904 | **0.83875** | 2026-12-14 21:28:11 | 83906 + dir2 + B1 hier delta (slot5-lite, approximate) |
| `59887957` | `submission_83906_dir2.csv` | 0.83904 | **0.83874** | 2026-12-14 21:27:59 | 83906 base + Greedy2 dir2 correction (retained, slot2) |
| `59789042` | `submission.csv` | 0.83902 | **0.83874** | 2026-12-13 05:02:53 | Notebook S6E12 Part 4 / 265 OOF + GenTF Bag / LB 0.83902 / Version 1 |
| `59772757` | `P3_extrapolated_dose.csv` | 0.83901 | **0.83873** | 2026-12-12 20:56:39 | Probe P3: extrapolated Kaliden dose a=0.80ref + 0.080*midrisk*ind |
| `59772744` | `P1_kaliden_risk_gated.csv` | 0.83901 | **0.83873** | 2026-12-12 20:56:22 | Probe P1: Kaliden risk_gated unscored candidate (a=0.54 ref + 0.045*midrisk*ind) dose-response vs anchor 0.839 |
| `59771649` | `kaliden_latest_v32_submission.csv` | 0.83901 | **0.83872** | 2026-12-12 20:23:05 | Public best repro: Kaliden HALNet Two-Stack v32 submission SHA 2668eee4 (Sofiya B1/B2 balanced + orthogonal co |
| `59771042` | `submission.csv` | 0.83901 | **0.83872** | 2026-12-12 20:04:12 | Notebook S6E12 / HALNet + Two-Stack / 0.83901 / Version 1 |
| `59772750` | `P2_anchor_dennis_gate.csv` | 0.83901 | **0.83871** | 2026-12-12 20:56:30 | Probe P2: Dennis Gaussian risk gate (q=0.67) applied on Kaliden 0.83901 anchor |
| `59914806` | `submission_canonical9.csv` | 0.83853 | **0.83839** | 2026-12-15 10:41:53 | Canonical verified-9 stack (9 verified members, signed L2 LR, SKF42) - rebuilt independent ensemble |
| `60021786` | `submission_S2_combined_rep_ensemble.csv` | 0.83836 | **0.83819** | 2026-12-17 17:51:37 | S2 combined comprehensive representation (503+384+field243+EM4+periodic120 dedup 1041 cols) XGB/LGB/CatBoost/C |
| `59966157` | `v3_cum3minusllr_fulldata.csv` | 0.83837 | **0.83817** | 2026-12-16 12:41:36 | v2 cum3-minus-LLR full-data fixed-dose ensemble (16 members); local analogue pooled outside-S 0.836477 |
| `59787953` | `submission.csv` | 0.83824 | **0.83816** | 2026-12-13 04:33:31 | Notebook S6E12 / Fixed Order, Better Ranks / LB 0.83900 / Version 1 |
| `60804990` | `yekenot_realmlp_test.csv` | 0.83818 | **0.83794** | 2027-01-01 07:16:09 | Post-mortem recency batch: yekenot_realmlp_test.csv |

## Key Post-Mortem Findings
1. **Pure 100% own exact `SKF5-42` (`A2`) dominated the shakeup:** `A2_rebuilt_clean_absPFN_g3` (`0.83921` Pub → **`0.83912` Priv**, `-9u` drop) and `A2_frozen_local` / `A2_rebuilt_319b_local` (`0.83911` Priv) beat every `A1` MaxGain stack (`-16u` to `-20u` drop).
2. **All 18 `C2–C7` 10-fold dipole / ParAUC files crashed (`0.83889–0.83904` Priv):** even zero-L2-fit `C4_Clean_ZeroL2_Super` dropped to `0.83899` Priv (`-11u` vs final), proving normalized differences of 10-fold models selected on 5-fold OOF leaked via fold overlap + gross-exposure amplification.
3. **Fitted ridge hurt even on 100% own exact `SKF5-42`:** `A2_rebuilt_clean_own5f_v3` (`+11.2u` OOF) dropped to `0.83906` Priv vs zero-fit `A2_v2` (`0.83910`) and `A2_absPFN_g3` (`0.83912`).
4. **Capped-exposure incremental steps transferred:** `A1_27u_CB008_V33_income7` (`0.83910` Priv, `+6u` over Dec 30 `Sub5` `0.83904`) and `A1_27u_income7_plus_HPVTEcap` (`0.83910` Priv, 0.4% capped 10f exposure).
5. **Open-Sourced Dec 30 Endgame Datasets (Dec 30 14:58–16:20 UTC):** 4 S6E12 datasets (`s6e12-endgame-final-375v2-and-380`, `s6e12-endgame-r383-r385`, `s6e12-endgame-361v3-22u-rg-5f`, `s6e12-endgame-361v3-22u-rl-5f`, 134–661 downloads) were shared publicly and used in Aravindan's 36th-place `0.83906` notebook, followed by our full Dec 31 flagship clean OOF bank (`0.83910–0.83912` Private).