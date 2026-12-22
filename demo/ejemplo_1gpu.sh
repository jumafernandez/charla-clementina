#!/bin/bash
# Qué hace: entrenamiento en 1 GPU (un tile); los argumentos pasan a experimento_peft_multi.py.
# Probado en testing: 30 pasos, COMPLETED.
#SBATCH --account=TU_CUENTA
#SBATCH --partition=gpunode
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=20:00:00

# Ruta del modelo bajado (se pasa sola al programa; un --model_path al lanzar le gana)
MODELO=RUTA_DEL_MODELO

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$((2 * GPU_DEVICE_ORDINAL + 1))
echo "Job $SLURM_JOB_ID en $(hostname), placa $GPU_DEVICE_ORDINAL"
python experimento_peft_multi.py --model_path "$MODELO" "$@"
