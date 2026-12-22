#!/bin/bash
# Qué hace: DDP con mpirun, 4 procesos por nodo, uno por placa.
# Probado con --nodes=1 en ayor: 30 pasos, COMPLETED.
# Con 2 nodos, como está acá, el único intento se envió sin --model_path y terminó FAILED.
#SBATCH --account=TU_CUENTA
#SBATCH --partition=gpunode
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=14:00:00

# Ruta del modelo bajado (se pasa sola al programa; un --model_path al lanzar le gana)
MODELO=RUTA_DEL_MODELO

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export FI_PROVIDER=${FI_PROVIDER:-psm3}
export CCL_BCAST_ALGO=ring
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$(echo "$GPU_DEVICE_ORDINAL" | tr ',' '\n' \
  | awk '{printf "%s%d", (NR>1 ? "," : ""), 2*$1+1}')
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 10000))
mpirun -np $((SLURM_NNODES * SLURM_NTASKS_PER_NODE)) -ppn $SLURM_NTASKS_PER_NODE \
    python experimento_peft_multi.py --model_path "$MODELO" "$@"
