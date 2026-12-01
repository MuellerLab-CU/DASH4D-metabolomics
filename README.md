# DASH4D untargeted metabolomics analysis

This repository contains R and Python code for the analysis and visualization of plasma and fecal untargeted metabolomics data from the DASH4D randomized trial. Data files and generated intermediate results are not distributed in this repository.

## Repository structure

```text
analysis/
  DASH4D_metabolomics_analysis.Rmd                 # Metabolite associations and enrichment analyses
  DASH4D_metabolomics_mediation_final_toexport.Rmd # WGCNA and mediation analyses
  DASH4D_metabolomics_SEM_bootstrap.R              # Bootstrap SEM estimation
  run_SEM_bootstrap.slurm                          # Example HPC job-array script
visualization/
  metabolomics_paper_vis.ipynb                     # Manuscript and supplementary figures
utils/
  __init__.py                                      # Python package initialization
  abbreviate_lipid.py                              # Lipid-name abbreviations
  netviz.py                                        # Network visualization functions
  pathway_forest_plot.py                           # Pathway forest plots
  environment_versions.py                          # Python environment reporting
resources/
  WGCNA_cluster_name.xlsx                          # Curated metabolite-module names
figures/                                           # Generated figures (not distributed)
environment/
  km2gcn_provenance.md                             # Original package attribution and modified fork for km2gcn
  analysis/                                        # R environment and package version for DASH4D_metabolomics_analysis.Rmd
  mediation/                                       # R environment and package version for DASH4D_metabolomics_mediation_final_toexport.Rmd
  python/                                          # python environment and package version to support the visualization
```

The R Markdown analyses generate intermediate files for subsequent analyses and visualization. The mediation workflow prepares the SEM input data, calls the separate bootstrap script, and then summarizes its outputs. The Jupyter notebook uses the plotting helpers in `utils/`. The `resources/` workbook is curated by the authors; restricted input data and generated files must be supplied or recreated locally.

## Untargeted metabolomics data preprocessing

Metabolite peaks were quantified using the area under the curve. Raw peak intensities were normalized to the median of each analytical batch within each acquisition platform (Pos Late, Pos Early, Polar, or Negative). Plasma metabolites with more than 20% missing values and fecal metabolites with more than 50% missing values were excluded, following criteria adapted from previous metabolomics studies. Medication-related metabolites were excluded from both plasma and fecal datasets based on their assigned subclasses. EDTA and glucose were additionally excluded from the plasma dataset. Remaining missing values were imputed using half the minimum non-zero value for each metabolite. The median-normalized intensities were log2-transformed for downstream analyses.

**Data availability.** The processed untargeted metabolomics data and de-identified participant-level randomized trial metadata supporting the findings of this study are available from the corresponding author upon reasonable request. Requests for access to the DASH4D data may be submitted to the DASH4D Publications Committee according to established study procedures.
