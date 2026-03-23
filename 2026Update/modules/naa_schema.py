"""
Column name constants for NAA pipeline DataFrames.

All hardcoded column name strings used across the pipeline modules are
centralised here so that a typo becomes a NameError instead of a silent
logic bug.  Import the class you need and use its attributes:

    from naa_schema import Col
    df[Col.CONFIDENCE]

IMPORTANT: This module defines constants only.  Existing modules have NOT
been migrated yet — that is a separate step.
"""


class Col:
    """Column name constants for NAA pipeline DataFrames."""

    # ── Identifiers & keys ───────────────────────────────────────────
    ISOTOPE          = "Isotope"
    ELEMENT          = "Element"
    SPECTRUM         = "Spectrum"
    ROW_ID           = "RowID"
    PEAK_ID          = "PeakID"
    HYPOTHESIS       = "Hypothesis"

    # ── Peak / spectrum columns ──────────────────────────────────────
    PEAK_ENERGY      = "PeakEnergy"
    PEAK_COUNTS      = "PeakCounts"
    PEAK_UNC         = "PeakUnc"
    PEAK_DOMAIN      = "PeakDomain"
    DET_E            = "DetE"
    COUNTS           = "Counts"
    UNCERTAINTY      = "Uncertainty"
    LIVETIME         = "Livetime"
    SNR              = "SNR"

    # ── Nuclear / library data columns ───────────────────────────────
    BR_FRAC          = "BRfrac"
    HALF_LIFE        = "HalfLife"
    HALF_LIFE_S      = "HalfLife_s"
    HALF_LIFE_UNC_S  = "HalfLifeUnc_s"
    NAT_ABUNDANCE    = "NatAbundance"
    METASTABLE       = "Metastable"
    XS_TH            = "XSth"
    XS_FAST          = "XSfast"

    # ── Expected / detected line arrays ──────────────────────────────
    EXPECTED_ENERGIES           = "ExpectedEnergies"
    EXPECTED_BRANCHING_RATIOS   = "ExpectedBranchingRatios"
    DETECTED_ENERGIES           = "DetectedEnergies"

    # ── Parent / pathway columns ─────────────────────────────────────
    PARENT_TYPE      = "ParentType"
    PARENT_ISOTOPE   = "ParentIsotope"
    PARENT_ABUN      = "ParentAbun"
    PARENT_RATE_PROXY = "ParentRateProxy"
    NG_PARENT        = "NGParent"
    NG_PARENT_XS_TH  = "NGParent_XSth"
    NG_PARENT_XS_FAST = "NGParent_XSfast"
    NG_PARENT_ABUN   = "NGParentAbun"
    NP_PARENT        = "NPParent"
    NP_PARENT_XS_TH  = "NPParent_XSth"
    NP_PARENT_XS_FAST = "NPParent_XSfast"
    NP_PARENT_ABUN   = "NPParentAbun"
    DOMINANT_PATHWAY  = "DominantPathway"
    PATHWAY_MERGED    = "PathwayMerged"
    PATHWAY_COUNT     = "PathwayCount"
    PATHWAY_BREAKDOWN = "PathwayBreakdown"
    PATHWAY_AMBIGUOUS = "PathwayAmbiguous"
    PARENT_CORROBORATION = "ParentCorroboration"
    PARENT_ENERGY    = "ParentEnergy"

    # ── Match / escape columns ───────────────────────────────────────
    MATCH_QUALITY    = "MatchQuality"
    MATCH_QUALITIES  = "MatchQualities"
    MATCH_DIST       = "MatchDist"
    MATCHED_EXP_LINES = "MatchedExpLines"
    BR_MATCH_SCORE   = "BRMatchScore"
    TOTAL_EXP_LINES  = "TotalExpLines"
    ESCAPE_FLAG      = "EscapeFlag"
    ESCAPE_FLAGS     = "EscapeFlags"
    ESCAPE_TYPE      = "EscapeType"
    ESCAPE_QUALITY   = "EscapeQuality"
    ESCAPE_QUALITIES = "EscapeQualities"
    IS_ESCAPE        = "IsEscape"

    # ── Flags / background ───────────────────────────────────────────
    FLAG             = "Flag"
    FLAG_DETAIL      = "FlagDetail"
    ACTIVE           = "Active"
    IS_BG            = "IsBG"
    IS_BACKGROUND    = "IsBackground"
    BG_CATEGORY      = "BG_Category"
    BUCKET           = "Bucket"

    # ── Confidence & tiering ─────────────────────────────────────────
    CONFIDENCE       = "Confidence"
    TIER             = "Tier"
    TIER_NUMERIC     = "TierNumeric"
    TIER_REASON      = "TierReason"
    PLOT_ISOTOPE     = "PlotIsotope"
    STAGE_DROPPED    = "StageDropped"
    REASON           = "Reason"
    REASON_CODE      = "ReasonCode"
    REJECTION_REASON = "RejectionReason"

    # ── Score columns (S1–S12 + composite) ───────────────────────────
    S1               = "S1"
    S2               = "S2"
    S3               = "S3"
    S4               = "S4"
    S5               = "S5"
    S6               = "S6"
    S7               = "S7"
    S8               = "S8"
    S9               = "S9"
    S10              = "S10"
    S11              = "S11"
    S12              = "S12"
    S_DECONV         = "S_deconv"
    S_MATRIX         = "S_matrix"

    # Score long names (used in diagnostics / column headers)
    S1_ACTIVITY_CONSISTENCY   = "S1_ActivityConsistency"
    S2_BR_MATCH               = "S2_BRMatch"
    S3_ACTIVITY_ROBUSTNESS    = "S3_ActivityRobustness"
    S4_SIGNAL_STRENGTH        = "S4_SignalStrength"
    S5_BR_EPS_CORRELATION     = "S5_BRepsilonCorrelation"
    S6_TIMING_PLAUSIBILITY    = "S6_TimingPlausibility"
    S7_PARENT_PLAUSIBILITY    = "S7_ParentPlausibility"
    S8_DECAY_CONSISTENCY      = "S8_DecayConsistency"
    S9_PRODUCTION_RATE        = "S9_ProductionRate"
    S10_METASTABLE_FEEDING    = "S10_MetastableFeeding"
    S11_SIGNAL_COVERAGE       = "S11_SignalCoverage"
    S12_ASSIGNED_COUNT_MASS   = "S12_AssignedCountMass"
    S_DECONV_COUNT_COMPETITION = "S_deconv_CountCompetition"

    # Convenience tuple of the 14 short score names
    SCORE_COLUMNS = (
        "S1", "S2", "S3", "S4", "S5", "S6",
        "S7", "S8", "S9", "S10", "S11", "S12",
        "S_deconv", "S_matrix",
    )

    # ── Activity columns ─────────────────────────────────────────────
    AVG_ACTIVITY             = "AvgActivity"
    AVG_ACTIVITY_ITERATIVE   = "AvgActivity_iterative"
    AVG_ACTIVITY_REFINED     = "AvgActivity_refined"
    AVG_ACTIVITY_UNC         = "AvgActivityUncertainty"
    AVG_ACTIVITY_UNC_ITERATIVE = "AvgActivityUnc_iterative"
    AVG_ACTIVITY_UNC_REFINED = "AvgActivityUnc_refined"

    # ── Quantification / concentration columns ───────────────────────
    CONCENTRATION_PPM        = "Concentration_ppm"
    CONCENTRATION_UNC_PPM    = "ConcentrationUnc_ppm"
    AVG_CONCENTRATION_PPM    = "AvgConcentration_ppm"
    AVG_CONCENTRATION_UNC_PPM = "AvgConcentrationUnc_ppm"
    CONC_PLAUSIBILITY        = "Conc_Plausibility"
    CONC_LOW                 = "Conc_Low"
    CONC_HIGH                = "Conc_High"
    CONC_TYPICAL             = "Conc_Typical"
    SHARE_PCT                = "Share_pct"

    # ── Solver internal columns ──────────────────────────────────────
    C_ASSIGNED               = "c_assigned"
    U_ASSIGNED               = "u_assigned"
    FRAC_PEAK                = "frac_peak"
    FRAC                     = "frac"
    FRAC_RESIDUAL            = "frac_residual"
    W_EDGE                   = "w_edge"
    W_LINE_EVD               = "w_line_evd"
    W_LINE_FULL              = "w_line_full"
    EFF                      = "eff"
    SIGMA_MATCH              = "sigma_match"
    ACTIVE_MASK              = "active_mask"
    A_ROW                    = "A_row"
    A_ROW_FULL               = "A_row_full"
    DA_ROW                   = "dA_row"
    A_LINE                   = "A_line"
    A_LINE_FULL              = "A_line_full"
    DA_LINE                  = "dA_line"
    DA_LINE_FULL             = "dA_line_full"
    PREV_CONF                = "prev_conf"
    PRUNING_FROZEN           = "pruning_frozen"
    NEAR_CONVERGE_COUNT      = "near_converge_count"
    CONVERGENCE_COUNT        = "convergence_count"
    CONVERGED                = "converged"
    LAST_CHANGE_ITER         = "_last_change_iter"
    PRUNE_ITERATION          = "PruneIteration"

    # ── Evidence / fit-quality columns ───────────────────────────────
    EVIDENCE_MASS            = "EvidenceMass"
    EVIDENCE_MASS_LINE       = "EvidenceMass_line"
    EVIDENCE_MASS_REFINED    = "EvidenceMass_refined"
    EVIDENCE_LINES           = "EvidenceLines"
    EVIDENCE_LINES_REFINED   = "EvidenceLines_refined"
    N_LINES                  = "NLines"
    N_LINES_REFINED          = "NLines_refined"
    CHI2_RED                 = "Chi2Red"
    CHI2_RED_ITERATIVE       = "Chi2Red_iterative"
    CHI2_RED_REFINED         = "Chi2Red_refined"
    RESIDUAL                 = "Residual"
    RESIDUAL_ABS             = "ResidualAbs"
    ITERATION                = "Iteration"
    MEDIAN_LINE_STRENGTH_SIGMA = "MedianLineStrengthSigma"
    LINE_STRENGTH_SIGMAS     = "LineStrengthSigmas"

    # ── Tier labels (string values, not column names) ────────────────
    TIER_CONFIRMED           = "CONFIRMED"
    TIER_PROBABLE            = "PROBABLE"
    TIER_POSSIBLE            = "POSSIBLE"
    TIER_REJECTED            = "REJECTED"
    TIER_UNQUANTIFIED        = "UNQUANTIFIED"

    # ── Concentration audit labels ───────────────────────────────────
    CONC_OVERSHOOT           = "OVERSHOOT"
    CONC_UNDERSHOOT          = "UNDERSHOOT"
    CONC_CROSS_SPECTRUM      = "CROSS_SPECTRUM"

    # ── Miscellaneous ────────────────────────────────────────────────
    TOTAL_COUNTS             = "TotalCounts"
    TIER_A_ASSIGNED          = "TierA_assigned"
    TIER_A_TOTAL             = "TierA_total"
    KEEP                     = "Keep"
    STATUS                   = "Status"
    UNCERTAINTY_BUDGET       = "UncertaintyBudget"
    IS_BACKGROUND_COL        = "is_background"
    OFFSET_KEV               = "Offset_keV"
    RADIATION                = "Radiation"
    MAX_MATCHED_BR           = "MaxMatchedBR"
    QUALITY_Q                = "Quality_q"
    DE_KEV                   = "dE_keV"
    DELTA_E                  = "delta_e"
    SPECTRA                  = "Spectra"
    PF                       = "PF"
