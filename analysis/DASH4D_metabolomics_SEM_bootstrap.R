library(lavaan)
library(variancePartition)
library(BiocParallel)
library(dplyr)
library(tibble)

#' Align a eigengene vector with the member direction
#' 
#' Helper function for build_all_hub_eigengenes
#'
#' @param M_residualized  residual feature matrix
#' @param module_labels the labels for the module
#' @param MEs the eigengenes from the WGCNA
#'
#' @return aligned vector
orient_eigengene_vector <- function(pc, M_residualized, members) {
  members <- intersect(members, colnames(M_residualized))
  if (length(members) == 0) return(pc)
  member_avg <- rowMeans(scale(M_residualized[, members, drop = FALSE]))
  if (cor(pc, member_avg) < 0) pc <- -pc
  pc
}

residual_function <- function(fit) residuals(fit, type = "response")

#' Regress effect out in multi-core fashion for high-dimensional data
#'
#' Take residuals based on formulas,
#' can be run on multiple features with multi-core fashion
#'
#' @param feature_matrix   matrix of raw features. Row as sample, column as feature
#' @param metadata_df     dataframe of metadata with Row names as the same as the feature matrix
#' @param formula regression formula. E.g.: ~1+(1|id)
#' @param fxn function to extract residuals: function(fit) residuals(fit, type = "response")
#' @param ncore number of cores. Default: 8
#' @param REML use REML for estimation
#'
#' @return matrix of residual features
regress_effect_out <- function(feature_matrix,
                               metadata_df,
                               formula,
                               fxn=residual_function,
                               ncores=8,
                               REML=FALSE) {
  ## register cores
  register(MulticoreParam(ncores))
  
  ## list of all fits
  fit_list <- fitVarPartModel(t(feature_matrix),
                              formula,
                              metadata_df,
                              REML=REML,
                              fxn=fxn)
  
  ## return it as data frame
  t(do.call(rbind, fit_list))
  
}


#' Joint multi-mediator SEM with full nested cluster bootstrap
#'
#' Re-derives residuals and module eigengenes within each cluster-bootstrap
#' replicate (rather than treating the original residualized data as fixed),
#' so bootstrap CIs propagate variance from the residualization step and
#' eigengene recomputation, not just from the SEM path estimates. Module
#' membership is fixed from the original (unsupervised) WGCNA run and is
#' NOT re-derived per replicate.
#'
#' Eigengene sign is intentionally left unaligned across replicates: since
#' all reported quantities (ind_i = a_i*b_i, total_ind, pm_i, pm_joint) are
#' invariant to a sign flip in the eigengene, alignment is unnecessary
#' overhead in the bootstrap loop. Sign is aligned once for the original fit
#' only, for interpretability of a/b paths and figures.
#'
#' @param metab_mat     raw metabolite matrix, subjects x features (rownames = subject-visit or similar; must align with metadata_df rows)
#' @param module_membership named list: module_id -> character vector of metabolite column names (fixed from original WGCNA)
#' @param metadata_df   data.frame aligned to metab_mat rows; must contain subject ID column, X, Y, and all vars used in resid_formula
#' @param resid_formula formula (or list of formulas) passed to fitVarPartModel-style residualization, e.g. ~ visit_order + baseline + (1|subject_id)
#' @param subject_col   column name in metadata_df giving subject ID (for clustering + relabeling)
#' @param X_col, Y_col  column names in metadata_df for exposure and outcome (Y is residualized the same way as metabolites; X is not)
#' @param bootstrap     number of bootstrap replicates
#' @param boot.ci.type  "perc" (default) or "bca"
#' @param seed          for reproducibility
#' @param ncores        cores for fitVarPartModel within each replicate
#' @param REML          passed to fitVarPartModel
#'
#' @return list with $fit (original, non-bootstrapped sem object, eigengene-sign-aligned),
#'         $module_results (tibble: per-module ACME/prop mediated, boot est + CI),
#'         $summary (joint indirect, ADE, total effect, joint prop mediated, boot est + CI),
#'         $boot_raw (matrix of per-replicate estimates, for diagnostics),
#'         $n_failed (count of non-converged/error replicates)
run_sem_joint_boot_v2 <- function(metab_mat,
                                  module_membership,
                                  metadata_df,
                                  resid_formula,
                                  subject_col,
                                  X_col,
                                  Y_col,
                                  baseline_pattern="(PRI)|(SV3)",
                                  bootstrap = 1000,
                                  boot.ci.type = "perc",
                                  seed = 1234,
                                  ncores = 8,
                                  REML = FALSE) {
  
  stopifnot(nrow(metab_mat) == nrow(metadata_df))
  module_names <- names(module_membership)
  n_mod <- length(module_names)
  subj_ids <- metadata_df[[subject_col]]
  uniq_subj <- unique(subj_ids)
  
  build_sem_model <- function() {
    a_paths <- paste0(module_names, " ~ a", seq_len(n_mod), "*X")
    b_terms <- paste0("b", seq_len(n_mod), "*", module_names, collapse = " + ")
    outcome_eq <- paste0("Y ~ c*X + ", b_terms)
    me_cov <- if (n_mod > 1) {
      combn(module_names, 2, function(p) paste0(p[1], " ~~ ", p[2]))
    } else character(0)
    ind_defs  <- paste0("ind", seq_len(n_mod), " := a", seq_len(n_mod), "*b", seq_len(n_mod))
    total_ind <- paste0("total_ind := ", paste0("ind", seq_len(n_mod), collapse = " + "))
    total_eff <- "total := c + total_ind"
    pm_joint  <- "pm_joint := total_ind / total"
    pm_module <- paste0("pm", seq_len(n_mod), " := ind", seq_len(n_mod), " / total")
    paste(c(a_paths, outcome_eq, me_cov, ind_defs, total_ind, total_eff, pm_joint, pm_module),
          collapse = "\n")
  }
  model <- build_sem_model()
  
  ## compute module eigengenes (fixed membership) from a residualized matrix
  compute_module_eigengenes <- function(resid_mat) {
    me <- lapply(module_membership, function(members) {
      members <- intersect(members, colnames(resid_mat))
      if (length(members) < 2) {
        return(as.numeric(scale(resid_mat[, members])))
      }
      pc <- prcomp(resid_mat[, members, drop = FALSE], scale. = TRUE)$x[, 1]
      as.numeric(pc)
    })
    me_mat <- as.data.frame(me)
    colnames(me_mat) <- module_names
    me_mat
  }
  
  ## one full replicate: resample -> residualize (multicore) -> eigengenes -> sem fit
  ## return named vector of parameters, or NULL on failure
  run_one_replicate <- function(row_idx, subj_relabel) {
    md_b <- metadata_df[row_idx, ]
    md_b[[subject_col]] <- subj_relabel
    metab_b <- metab_mat[row_idx, , drop = FALSE]
    
    ## capture baseline status from ORIGINAL rownames before any renaming —
    ## row_idx repeats under cluster bootstrap, so rownames(metab_b) here still
    ## reflect the true pre-resample sample labels (just duplicated)
    is_baseline <- grepl(baseline_pattern, rownames(metab_b))
    
    ## force unique, identical rownames on both objects so fitVarPartModel
    ## matches exprObj columns to metadata rows by name rather than falling
    ## back to position (duplicated row_idx under cluster bootstrap otherwise
    ## produces duplicate rownames, which is what's throwing the warning)
    new_rn <- paste0("row", seq_along(row_idx))
    rownames(metab_b) <- new_rn
    rownames(md_b)    <- new_rn
    
    fit_ok <- tryCatch({
      resid_mat <- regress_effect_out(
        feature_matrix = metab_b,
        metadata_df    = md_b,
        formula        = resid_formula,
        ncores         = ncores,
        REML           = REML
      )
      y_resid_mat <- regress_effect_out(
        feature_matrix = matrix(md_b[[Y_col]], ncol = 1,
                                dimnames = list(new_rn, "Y")),
        metadata_df    = md_b,
        formula        = resid_formula,
        ncores         = 1,
        REML           = REML
      )
      Y_resid <- as.numeric(y_resid_mat[, "Y"])
      
      ## use the captured baseline flag, NOT rownames(resid_mat) (those are
      ## now the generic row1/row2/... labels and no longer carry PRI/SV3 info)
      keep_rows <- !is_baseline
      resid_mat  <- resid_mat[keep_rows, , drop = FALSE]
      Y_resid    <- Y_resid[keep_rows]
      md_b_post  <- md_b[keep_rows, ]
      
      me_mat <- compute_module_eigengenes(resid_mat)
      sem_df <- data.frame(X = md_b_post[[X_col]], Y = Y_resid, me_mat)
      
      fit_b <- lavaan::sem(model, data = sem_df, se = "standard")
      if (!lavaan::lavInspect(fit_b, "converged")) stop("did not converge")
      pe <- lavaan::parameterEstimates(fit_b)
      est <- pe$est
      names(est) <- ifelse(is.na(pe$label) | pe$label == "", paste0(pe$lhs, pe$op, pe$rhs), pe$label)
      est
    }, error = function(e) NULL)
    
    fit_ok
  }
  
  ## --- original (non-bootstrap) fit, with eigengene sign aligned for interpretability ---
  orient_eigengene_vector <- function(pc, M_residualized, members) {
    members <- intersect(members, colnames(M_residualized))
    if (length(members) == 0) return(pc)
    member_avg <- rowMeans(scale(M_residualized[, members, drop = FALSE]))
    if (cor(pc, member_avg) < 0) pc <- -pc
    pc
  }
  
  is_baseline_orig <- grepl(baseline_pattern, rownames(metab_mat))
  new_rn_orig <- paste0("row", seq_len(nrow(metab_mat)))
  
  metab_mat_named    <- metab_mat
  metadata_df_named  <- metadata_df
  rownames(metab_mat_named)   <- new_rn_orig
  rownames(metadata_df_named) <- new_rn_orig
  
  orig_resid_mat <- regress_effect_out(
    feature_matrix = metab_mat_named,
    metadata_df    = metadata_df_named,
    formula        = resid_formula,
    ncores         = ncores,
    REML           = REML
  )
  orig_y_resid <- regress_effect_out(
    feature_matrix = matrix(metadata_df_named[[Y_col]], ncol = 1,
                            dimnames = list(new_rn_orig, "Y")),
    metadata_df    = metadata_df_named,
    formula        = resid_formula,
    ncores         = 1,
    REML           = REML
  )
  orig_Y_resid <- as.numeric(orig_y_resid[, "Y"])
  
  orig_keep_rows <- !is_baseline_orig
  orig_resid_mat   <- orig_resid_mat[orig_keep_rows, , drop = FALSE]
  orig_Y_resid     <- orig_Y_resid[orig_keep_rows]
  metadata_df_post <- metadata_df[orig_keep_rows, ] 
  
  orig_me_mat <- compute_module_eigengenes(orig_resid_mat)
  for (m in module_names) {
    orig_me_mat[[m]] <- orient_eigengene_vector(orig_me_mat[[m]], orig_resid_mat, module_membership[[m]])
  }
  orig_sem_df <- data.frame(X = metadata_df_post[[X_col]], Y = orig_Y_resid, orig_me_mat)
  fit <- lavaan::sem(model, data = orig_sem_df, se = "standard")
  
  ## --- bootstrap loop (sequential; regress_effect_out uses ncores internally per replicate) ---
  set.seed(seed)
  boot_list <- vector("list", bootstrap)
  n_failed <- 0
  
  pb <- utils::txtProgressBar(min = 0, max = bootstrap, style = 3)
  
  for (r in seq_len(bootstrap)) {
    samp_subj <- sample(uniq_subj, length(uniq_subj), replace = TRUE)
    row_idx <- unlist(lapply(samp_subj, function(s) which(subj_ids == s)), use.names = FALSE)
    subj_relabel <- unlist(mapply(function(s, i) rep(paste0(s, "_boot", i), sum(subj_ids == s)),
                                  samp_subj, seq_along(samp_subj), SIMPLIFY = FALSE),
                           use.names = FALSE)
    
    res <- run_one_replicate(row_idx, subj_relabel)
    if (is.null(res)) {
      n_failed <- n_failed + 1
    } else {
      boot_list[[r]] <- res
    }
    
    utils::setTxtProgressBar(pb, r)
  }
  
  close(pb)
  
# Failed or non-converged bootstrap runs are excluded before percentile intervals are computed;
  boot_list <- boot_list[!sapply(boot_list, is.null)]
  all_names <- Reduce(union, lapply(boot_list, names))
  boot_raw <- do.call(rbind, lapply(boot_list, function(x) x[all_names]))
  colnames(boot_raw) <- all_names
  
  ## percentile (or BCa) CI helper
  get_ci <- function(param_name, point_est) {
    vals <- boot_raw[, param_name]
    vals <- vals[!is.na(vals)]
    if (boot.ci.type == "bca") {
      bc <- tryCatch(
        coxed::bca(vals),
        error = function(e) quantile(vals, c(.025, .975))
      )
      c(lower = unname(bc[1]), upper = unname(bc[2]))
    } else {
      q <- quantile(vals, c(.025, .975))
      c(lower = unname(q[1]), upper = unname(q[2]))
    }
  }
  
  pe_orig <- lavaan::parameterEstimates(fit)
  pe_orig$key <- ifelse(is.na(pe_orig$label) | pe_orig$label == "",
                        paste0(pe_orig$lhs, pe_orig$op, pe_orig$rhs), pe_orig$label)
  
  get_row <- function(lbl, name, module = NA) {
    est <- pe_orig$est[pe_orig$key == lbl]
    ci <- get_ci(lbl, est)
    tibble::tibble(module = module, effect = name, est = est,
                   ci.lower = ci["lower"], ci.upper = ci["upper"])
  }
  
  module_results <- purrr::map_dfr(seq_len(n_mod), function(i) {
    dplyr::bind_rows(
      get_row(paste0("ind", i), "ACME",         module_names[i]),
      get_row(paste0("pm", i),  "Prop_mediated", module_names[i])
    )
  })
  
  summary_results <- dplyr::bind_rows(
    get_row("total_ind", "Total_joint_ACME", "ALL_MODULES"),
    get_row("c",         "ADE",              "ALL_MODULES"),
    get_row("total",     "Total_effect",     "ALL_MODULES"),
    get_row("pm_joint",  "Prop_mediated",    "ALL_MODULES")
  )
  
  list(fit = fit, module_results = module_results, summary = summary_results,
       boot_raw = boot_raw, n_failed = n_failed)
}



## This entry point expects eight command-line arguments (sample, diet, outcome, bootstrap count, cores, input RData, output object name, and output RData); document the actual HPC invocation in Section 4.2.
args <- commandArgs(trailingOnly=TRUE)

sample <- args[1]
diet <- args[2]
outcome <- args[3]
boot_num <- as.integer(args[4])
n_cores <- as.integer(args[5])
input_file_name <- args[6]
out_obj_name <- args[7]
out_file_name <- args[8]

load(input_file_name)


if (!sample %in% c("feces", "plasma")){
    stop("Sample has to be feces or plasma")
}

if (!diet %in% c("DASH_num", "sodium_num")){
    stop("Diet has to be DASH_num or sodium_num")
}


metabo_df <- NULL
meta_df <- NULL
member_list <- NULL

if (sample == "plasma"){
    metabo_df <- metabo_plasma_withbaseline
    meta_df <- plasma_metadata_withbaseline
    if (diet == "DASH_num"){
        member_list <- plasma_DASH_sig_modules_mem
    } else {
        member_list <- plasma_sodium_sig_modules_mem
    }
} else {
    metabo_df <- metabo_fecal_withbaseline
    meta_df <- fecal_metadata_withbaseline
    if (diet == "sodium_num"){
        stop("Sodium doesn't impact fecal metabolites")
    } else {
        member_list <- fecal_DASH_sig_modules_mem
    }
}


system.time(result <-
  run_sem_joint_boot_v2(
    metab_mat=metabo_df,
    module_membership=member_list,
    metadata_df=meta_df,
    resid_formula = ~1+ visit +(1|pptid),
    subject_col= "pptid",
    X_col=diet,
    Y_col=outcome,
    bootstrap=boot_num,
    boot.ci.type="perc",
    seed=1234,
    ncores=n_cores,
    REML=FALSE
  ))

assign(out_obj_name, result)

save(list=out_obj_name, file=out_file_name)

