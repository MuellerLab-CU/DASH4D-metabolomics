#!/usr/bin/env bash
# Draft SLURM array launcher for the five SEM bootstrap models.
# Review resource requests and module/conda setup for your HPC environment.
#SBATCH --job-name=dash4d-sem
#SBATCH --array=0-4
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=../environment/HPC_logs/sem_%A_%a.out
#SBATCH --error=../environment/HPC_logs/sem_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the analysis directory}"

# NOTE: site-specific modules/environment activation belong here.
# E.g. module load R/<version> (replace after checking the real cluster).
# This example is not evidence of how the historical run was submitted.

bootstrap_count="${BOOTSTRAP_COUNT:-1000}"
ncores="${SLURM_CPUS_PER_TASK:-8}"
input="../intermediate/WGCNA/mediation_bootstrap/bootstrap_SEM_data.RData"
out_dir="../intermediate/WGCNA/mediation_bootstrap"
mkdir -p "$out_dir" ../environment/HPC_logs

samples=(plasma plasma plasma feces feces)
diets=(DASH_num DASH_num sodium_num DASH_num DASH_num)
outcomes=(fb_glucose SBP SBP fb_glucose SBP)
objects=(plasma_all_DASH_sem_glucose plasma_all_DASH_sem_SBP \
         plasma_all_sodium_sem_SBP fecal_all_DASH_sem_glucose fecal_all_DASH_sem_SBP)

idx="${SLURM_ARRAY_TASK_ID:?Expected Slurm array index 0-4}"
if (( idx < 0 || idx > 4 )); then
  echo "Invalid SLURM_ARRAY_TASK_ID: $idx" >&2
  exit 2
fi
out_file="$out_dir/${objects[idx]}.RData"

Rscript --vanilla DASH4D_metabolomics_SEM_bootstrap.R \
  "${samples[idx]}" "${diets[idx]}" "${outcomes[idx]}" \
  "$bootstrap_count" "$ncores" "$input" "${objects[idx]}" "$out_file"
