<div align="center">

# Clementina XXI

### Comentarios del PCI-146 y algunos tips para su uso

Material de la charla de **Malek Camilo** y **Juan Manuel Fernández**
[LICDIA](https://licdia.unlu.edu.ar) - Laboratorio de Investigación en Ciencia de Datos e Inteligencia Artificial, UNLu

![SLURM](https://img.shields.io/badge/SLURM-sbatch-0B7F99)
![Python](https://img.shields.io/badge/Python-3-3FD2F2)
![Proyecto](https://img.shields.io/badge/IPAC-PCI--146-8A6DFF)

</div>

---

## ¿Qué hay acá?

| | Para qué sirve |
|---|---|
| [Diapositivas](https://docs.google.com/presentation/d/1W7kZcnDteTOHcmLK5tLqAjAcMc-VA3Yu3M2wWEr9PNw/edit?usp=sharing) | La presentación de la charla, en Google Slides. |
| [`CHULETA.md`](CHULETA.md) | Clementina XXI paso a paso: de la VPN a revisar un trabajo terminado, con un apartado final sobre Claude. |
| [`ejemplo/`](ejemplo/) | Un script de Python y su `sbatch`, listos para encolar. |
| [`demo/`](demo/) | Guía práctica de Slurm en Clementina XXI: scripts para probar, DDP y consejos. |
| Este README | El recorrido completo del ejemplo, comando por comando. |

## El ejemplo, paso a paso

El trabajo es mínimo a propósito: `hola_nodo.py` informa en qué nodo corrió, qué recursos le dio SLURM y cuántas GPU ve. Sirve para probar el circuito completo antes de encolar algo caro.

**1. Entrar al cluster.** Con la VPN activa:

```bash
ssh tu_usuario@ssh.clementinaxxi.org.ar
```

**2. Traer el repositorio.** Los nodos salen a Internet por un proxy. Conviene clonar en el espacio compartido del proyecto y no en `/home`:

```bash
export http_proxy=http://172.28.3.3:3128
export https_proxy=http://172.28.3.3:3128

cd /data/contrib/pci_NNN            # la carpeta de tu proyecto
git clone https://github.com/jumafernandez/charla-clementina.git
cd charla-clementina
```

**3. Encolar.** La cuenta es la de tu proyecto (`pad_NN`, `pci_NN` o `pisca_NN`):

```bash
mkdir -p logs resultados
sbatch --account=pci_NNN ejemplo/hola.sbatch
```

`sbatch` responde con el número de trabajo:

```
Submitted batch job 412857
```

**4. Seguirlo.**

```bash
squeue --me
```

En la columna `ST`, `PD` es pendiente y `R` es corriendo. Cuando el trabajo desaparece de la lista, terminó.

**5. Leer el resultado.**

```bash
cat logs/hola_412857.out            # lo que imprimió el script
cat resultados/hola.json            # lo mismo, guardado en JSON
sacct -j 412857 --format=JobID,State,Elapsed,MaxRSS,NodeList
```

Si el estado es `COMPLETED` y el JSON nombra un nodo `cnXXX`, el circuito funciona.

## Qué pide el `sbatch`

```bash
#SBATCH --job-name=hola
#SBATCH --partition=cpunode         # sin GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00             # siempre: sin límite de tiempo, la espera crece
#SBATCH --output=logs/%x_%j.out     # %x es el nombre, %j el número de trabajo
```

Para usar otro intérprete, por ejemplo el de un entorno virtual propio:

```bash
PY=/ruta/a/tu/venv/bin/python sbatch --account=pci_NNN ejemplo/hola.sbatch
```

## El desafío de la charla

1. Escribir un único script que calcule el término *n* de la sucesión de Fibonacci y encolarlo.
2. Pasarlo a un *job array*: una tarea por cada *n*, con `--array` y `SLURM_ARRAY_TASK_ID`.

La chuleta tiene lo necesario en la sección de *job arrays*.

## Fuentes

- Documentación oficial: <https://docs.clementinaxxi.org.ar>
- Soporte y alta de usuarios: <https://tickets.clementinaxxi.org.ar>

El trabajo del laboratorio en Clementina XXI corresponde al proyecto PCI-146 de la convocatoria IPAC 2025.
