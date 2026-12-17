#!/usr/bin/env python3
"""Muestra dónde corre el script: nodo, variables de SLURM y dispositivos xpu.

Uso dentro de un trabajo SLURM, desde la raíz del repositorio:
    srun python3 ejemplo/hola_nodo.py --semilla 42 --salida resultados/hola_42.json
"""
import argparse
import json
import os
import platform
import random
import socket
from datetime import datetime

VARIABLES_SLURM = [
    "SLURM_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_CPUS_PER_TASK",
    "SLURM_MEM_PER_NODE",
]


def dispositivos_xpu():
    """Cuenta los dispositivos xpu de PyTorch (dos por GPU Intel). None si PyTorch no está instalado."""
    try:
        import torch
    except ImportError:
        return None
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return 0
    return torch.xpu.device_count()


def main():
    ap = argparse.ArgumentParser(description="Muestra dónde corre el script.")
    ap.add_argument("--semilla", type=int, default=0, help="semilla del número de muestra")
    ap.add_argument("--salida", default=None, help="archivo JSON donde guardar el resultado")
    a = ap.parse_args()

    random.seed(a.semilla)
    info = {
        "nodo": socket.gethostname(),
        "python": platform.python_version(),
        "inicio": datetime.now().isoformat(timespec="seconds"),
        "semilla": a.semilla,
        "muestra": round(random.random(), 6),
        "xpu_visibles": dispositivos_xpu(),
        "slurm": {v: os.environ.get(v) for v in VARIABLES_SLURM},
    }
    texto = json.dumps(info, indent=2, ensure_ascii=False)
    print(texto)
    if a.salida:
        os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True)
        with open(a.salida, "w", encoding="utf-8") as fh:
            fh.write(texto + "\n")


if __name__ == "__main__":
    main()
