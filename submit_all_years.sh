#!/bin/bash
# submit_all_years.sh
#
# Submits one SLURM job per (year × buffer_radius) combination.
# All jobs run in parallel — SLURM picks whichever partition has a free node first.
#
# Usage:
#   bash submit_all_years.sh                          # 2019-2023 × all radii
#   bash submit_all_years.sh 2020 2022                # override year range
#   bash submit_all_years.sh 2019 2023 "1 10"        # override radii (quoted list)
#   bash submit_all_years.sh 2019 2023 "0 1 3 5 7 10 20 30 40 50 70 100" \
#        "cpuqueue-i7i,gpuqueue"                      # override partition list (comma-separated)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/job_output"

# Exclude a node so jobs don't compete with your session (optional, 5th argument).
# Pass the SLURM node name, e.g.: bash submit_all_years.sh 2019 2023 "..." "..." cpuqueue-i7i-dy-i7i-48xlarge-1
EXCLUDE_NODE="${5:-}"

YEAR_START=${1:-2019}
YEAR_END=${2:-2023}

# All buffer radii to sweep; override via 3rd argument, e.g. "0 1 3"
RADII_STR=${3:-"0 1 3 5 7 10 20 30 40 50 70 100"}
read -ra RADII <<< "$RADII_STR"

# Comma-separated partition list — SLURM dispatches each job to the first available.
# cpuqueue (186GB/node) is excluded: too small for 200G jobs.
PARTITIONS=${4:-"cpuqueue-i7i,gpuqueue"}

echo "Years      : ${YEAR_START} to ${YEAR_END}"
echo "Radii (km) : ${RADII[*]}"
echo "Partitions : ${PARTITIONS}  (SLURM picks first available)"
echo "Exclude    : ${EXCLUDE_NODE:-none}"
echo "Total jobs : $(( (YEAR_END - YEAR_START + 1) * ${#RADII[@]} ))"
echo ""

JOB_IDS=()
for YEAR in $(seq "$YEAR_START" "$YEAR_END"); do
    SD="${YEAR}0101"
    ED="${YEAR}1231"
    for R in "${RADII[@]}"; do
        EXCLUDE_OPT=""
        [ -n "$EXCLUDE_NODE" ] && EXCLUDE_OPT="--exclude=${EXCLUDE_NODE}"
        JOB_ID=$(sbatch \
                    --chdir="$SCRIPT_DIR" \
                    --partition="${PARTITIONS}" \
                    $EXCLUDE_OPT \
                    --export=ALL,STARTDATE="${SD}",ENDDATE="${ED}",BUFFER_RADIUS="${R}" \
                    --job-name="mahal_r${R}_${SD}" \
                    "$SCRIPT_DIR/run_one_year.sbatch" \
                 | awk '{print $NF}')
        echo "  Submitted year=${YEAR}  radius=${R}km  -> job ${JOB_ID}"
        JOB_IDS+=("$JOB_ID")
    done
done

echo ""
echo "All ${#JOB_IDS[@]} jobs submitted."
echo "Monitor with  : squeue -u $USER"
echo "Cancel all with: scancel ${JOB_IDS[*]}"
