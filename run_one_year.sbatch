#!/bin/bash
#SBATCH --job-name=mahal_r${BUFFER_RADIUS}_${STARTDATE}
#SBATCH --output=job_output/mahal_r%x_%j.out
#SBATCH --error=job_output/mahal_r%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=20
#SBATCH --partition=cpuqueue-i7i

# ── STARTDATE, ENDDATE, BUFFER_RADIUS are passed via --export ─────────────────
if [ -z "$STARTDATE" ] || [ -z "$ENDDATE" ] || [ -z "$BUFFER_RADIUS" ]; then
    echo "ERROR: STARTDATE, ENDDATE, and BUFFER_RADIUS must all be set."
    echo "  Submit via submit_all_years.sh, or manually:"
    echo "  sbatch --export=ALL,STARTDATE=20190101,ENDDATE=20191231,BUFFER_RADIUS=1 run_one_year.sbatch"
    exit 1
fi

# ── environment ───────────────────────────────────────────────────────────────
MM=/s.siyuan/shared/tools/bin/micromamba
ENV=/s.siyuan/shared/envs/myenv
eval "$($MM shell hook -s bash)"
micromamba activate "$ENV"

# working directory is set by --chdir in submit_all_years.sh
mkdir -p job_output

echo "========================================"
echo "Job ID        : $SLURM_JOB_ID"
echo "Node          : $SLURMD_NODENAME"
echo "Startdate     : $STARTDATE"
echo "Enddate       : $ENDDATE"
echo "Buffer radius : ${BUFFER_RADIUS} km"
echo "Started       : $(date)"
echo "========================================"

python main_get_BLISCO_mahalanobis_distances.py \
    --startdate     "$STARTDATE" \
    --enddate       "$ENDDATE" \
    --buffer_radius "$BUFFER_RADIUS" \
    --n_neighbors 20 \
    --gpu_id 0

EXIT_CODE=$?
echo "----------------------------------------"
echo "Finished : $(date)"
echo "Exit code: $EXIT_CODE"
echo "========================================"
exit $EXIT_CODE
