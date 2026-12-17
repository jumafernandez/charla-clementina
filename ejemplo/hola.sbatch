#!/bin/bash
#SBATCH --job-name=hola
#SBATCH --partition=cpunode
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Trabajo mínimo, sin GPU. Se encola desde la raíz del repositorio:
#
#   mkdir -p logs resultados
#   sbatch --account=pci_NNN ejemplo/hola.sbatch
#
# La cuenta va en la línea de comandos porque depende de cada proyecto.
# PY permite elegir el intérprete: PY=/ruta/venv/bin/python sbatch ...

PY=${PY:-python3}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

srun $PY ejemplo/hola_nodo.py --semilla 1 --salida resultados/hola.json
