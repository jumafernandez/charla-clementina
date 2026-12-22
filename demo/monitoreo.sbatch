#!/bin/bash
# Comprueba: con un job corriendo se puede entrar por ssh a su nodo y mirar la GPU (xpu-smi, top, ps, sstat).
# Esperado:  corre 6 min con ~15 GB reservados en la GPU; mientras tanto, ssh <nodo> y xpu-smi stats -d <placa>.
#SBATCH --account=TU_CUENTA
#SBATCH --partition=testing
#SBATCH --job-name=monitoreo
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$((2 * GPU_DEVICE_ORDINAL + 1))
echo "Nodo $(hostname) placa $GPU_DEVICE_ORDINAL mascara $ZE_AFFINITY_MASK"
python - <<'PY'
import time, torch
x = torch.randn(16384, 16384, device="xpu")          # 1 GB
reserva = torch.empty(12 * 2**30, dtype=torch.uint8, device="xpu")  # 12 GB mas
t0 = time.time(); n = 0
while time.time() - t0 < 360:
    y = x @ x; torch.xpu.synchronize(); n += 1
print(f"{n} matmul en {time.time()-t0:.0f} s, memoria reservada {torch.xpu.memory_reserved()/2**30:.1f} GB", flush=True)
PY
rc=$?; echo "rc=$rc"; exit $rc
