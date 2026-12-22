#!/bin/bash
# Comprueba: qué te da Slurm si solo pedís partición y tiempo.
# Esperado:  1 core, ~7918 MB de RAM (DefMemPerCPU) y ninguna GPU.
#SBATCH --account=TU_CUENTA
#SBATCH --partition=testing
#SBATCH --time=00:02:00
#SBATCH --output=logs/%x-%j.out

echo "Nodo:                 $(hostname)"
echo "Cores que puedo usar: $(nproc)"
for v in SLURM_CPUS_ON_NODE SLURM_CPUS_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE \
         GPU_DEVICE_ORDINAL ZE_AFFINITY_MASK; do
    echo "$v=${!v:-<no definida>}"
done
scontrol show job "$SLURM_JOB_ID" | grep -E 'TimeLimit|NumCPUs|TRES'
