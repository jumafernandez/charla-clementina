#!/bin/bash
# Comprueba: cuánta memoria de GPU ocupa Llama 3.1 8B solo cargado, sin entrenar, en un tile.
# Uso:       sbatch demo_memoria_llama.sbatch            (bf16)
#            sbatch demo_memoria_llama.sbatch 4bit       (cuantizado con bitsandbytes)
#SBATCH --account=TU_CUENTA
#SBATCH --partition=testing
#SBATCH --job-name=memoria_llama
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:15:00

# Ruta del modelo bajado
MODELO=RUTA_DEL_MODELO

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO

export MODEL_PATH=${MODEL_PATH:-$MODELO}
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$((2 * GPU_DEVICE_ORDINAL + 1))     # un solo tile de la placa asignada
echo "Nodo $(hostname) placa $GPU_DEVICE_ORDINAL mascara $ZE_AFFINITY_MASK modo ${1:-bf16}"

python demo_memoria_llama.py "${1:-bf16}"
