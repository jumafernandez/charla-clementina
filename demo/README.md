# Guía práctica de Slurm en Clementina XXI

Guía práctica de Slurm en Clementina XXI, con scripts que se probaron en el cluster. La experiencia sale de ajustar LLaMA 3.1 8B para una tesis de maestría; los scripts completos de la tesis están en https://github.com/malekcamilo/tesis_maestria.

Cada nodo tiene 4 placas Intel Max 1550, y cada placa tiene 2 *tiles* de 64 GB que PyTorch puede ver como GPUs separadas. Acá, "GPU" es un tile. Los jobs independientes de 1 GPU fueron la forma más confiable de trabajar.

- [Nodos y particiones](#nodos-y-particiones)
- [Un script de sbatch, línea por línea](#un-script-de-sbatch-línea-por-línea)
- [Qué pasa si no se pide un recurso](#qué-pasa-si-no-se-pide-un-recurso)
- [Ver, controlar y monitorear los jobs](#ver-controlar-y-monitorear-los-jobs)
  - [Trabajar en forma interactiva](#trabajar-en-forma-interactiva)
  - [Monitorear un job desde su nodo](#monitorear-un-job-desde-su-nodo)
- [Demo para probar en el cluster](#demo-para-probar-en-el-cluster)
- [DDP: un entrenamiento en varias GPUs](#ddp-un-entrenamiento-en-varias-gpus)
- [Cómo se generaron las semillas](#cómo-se-generaron-las-semillas)
- [Consejos](#consejos)
- [Qué hay en el repositorio](#qué-hay-en-el-repositorio)

## Nodos y particiones

Clementina tiene 80 nodos de cómputo con el mismo procesador y la misma RAM; la diferencia es que 74 tienen GPU y 6 no.

| Nodo | Qué tiene | Para qué sirve |
| --- | --- | --- |
| Acceso (login) | Es donde se entra por SSH | Editar archivos y encolar jobs; no para calcular. Es snmgt01: no está en ninguna partición, no tiene GPU de cómputo y limita a cada usuario a 4 CPUs y 16 GB en total |
| GPU: cn001 a cn074 | 64 cores, 512 GB de RAM y 4 placas Intel Max 1550 de 128 GB | Entrenar modelos y correr simulaciones que usen GPU |
| CPU: cn075 a cn080 | 64 cores y 512 GB de RAM, sin GPU | Preprocesar datos y correr programas que solo usan CPU |

Un nodo con GPU tiene 4 placas y 8 tiles (numeración en modo FLAT):

![Un nodo con GPU tiene 4 placas y 8 tiles; en azul, los tiles 1, 3, 5 y 7 que se usan con ZE_AFFINITY_MASK=1,3,5,7](img/nodo.svg)

El login y los nodos comparten /home y /data, así que un archivo escrito en un job se lee desde el login. /tmp, en cambio, es local a cada máquina.

Normalmente no se elige un nodo, sino una partición: un grupo de nodos con sus propios límites.

| Partición | Para qué sirve | Nodos | Sin `--time` | Tiempo máximo |
| --- | --- | --- | --- | --- |
| `gpunode` | Trabajos con GPU | 68 | 48 h | 48 h |
| `cpunode` | Trabajos solo de CPU | 74: los de `gpunode` y los 6 sin GPU | 48 h | 48 h |
| `testing` | Pruebas cortas, con CPU o GPU | 2: cn034 y cn053 | 5 min | 20 min |
| `batch` | Es la que se asigna si no se indica otra. La wiki pide no usarla explícitamente | 74, los mismos que `cpunode` | 48 h | 48 h |

`testing` tenía solo dos nodos, cn034 y cn053, y en los dos algunos tiles rendían más lento de lo normal. Una prueba lenta ahí no siempre es culpa del código.

**Listar particiones y nodos:**

```bash
# Resumen de todas las particiones, incluidas las ocultas (-a)
sinfo -a -s

# Más detalle: nombre, tiempo máximo, cantidad de nodos, cores, RAM (MB), placas y lista de nodos
sinfo -o "%P %l %D %c %m %G %N"

# Nodos de una partición, uno por línea, con su estado
sinfo --Node --partition=gpunode -o "%N %t %c %m %G"

# Solo los nodos libres
sinfo --partition=gpunode --states=idle

# Detalle de un nodo: recursos totales y en uso
scontrol show node cn001
```

Estados de un nodo: `idle` está libre, `mix` tiene una parte ocupada, `alloc` está completo, y `drain` o `down` están fuera de servicio.

## Un script de sbatch, línea por línea

Un script de `sbatch` tiene dos partes: las líneas `#SBATCH` piden recursos y el resto es bash común, que corre en el nodo asignado. Este es el de 1 GPU, simplificado. Se probó en testing: completó 30 pasos de entrenamiento, a 6,5 s cada uno.

```bash
#!/bin/bash
#SBATCH --account=<proyecto>         # a qué proyecto se le cobra el uso
#SBATCH --output=logs/%x-%j.out      # salida: %x = nombre del job, %j = número
#SBATCH --error=logs/%x-%j.err       # errores, en otro archivo
#SBATCH --nodes=1                    # cantidad de nodos
#SBATCH --gres=gpu:1                 # placas por nodo (cada una, 2 tiles)
#SBATCH --cpus-per-task=8            # cores por proceso
#SBATCH --mem=128G                   # RAM por nodo (no es memoria de GPU)
#SBATCH --time=20:00:00              # al llegar a este límite, Slurm corta el job

# 1. Entorno: partir de cero y activar el propio
module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO

# 2. Usar tantos hilos como cores se pidieron
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 3. Elegir un tile de la placa asignada (acá, el segundo)
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$((2 * GPU_DEVICE_ORDINAL + 1))

# 4. Dejar registro de dónde corrió
echo "Job $SLURM_JOB_ID en $(hostname), placa $GPU_DEVICE_ORDINAL"

# 5. "$@" le pasa a Python todo lo que se escribió después del nombre del script
python experimento_peft_multi.py "$@"
```

--gres=gpu:N pide N placas, y cada placa tiene 2 tiles. Si se pide GPU con --gres, no hace falta poner --partition=gpunode. Este script no indica partición, así que va a batch, la partición por defecto; aunque batch incluye 6 nodos sin GPU, --gres=gpu:1 hace que Slurm solo lo asigne a un nodo con una placa libre.

**La máscara de tiles.** Con `--gres=gpu:1`, PyTorch ve los 2 tiles de la placa asignada y usa el primero si no se indica otro. `GPU_DEVICE_ORDINAL` es el número de la placa dentro del job, y la placa k contiene los tiles 2k y 2k+1: el paso 3 elige el segundo. Slurm no definió `ZE_AFFINITY_MASK` en las pruebas, así que la fija el script.

**FLAT o COMPOSITE.** Con `ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE`, los 2 tiles de la placa se ven como un solo dispositivo de 128 GB, y se comunican por el enlace interno de la placa. En las pruebas duplicaba el tiempo del experimento; por eso se descartó y se usa FLAT.

**La línea de comandos le gana al script.** `sbatch --time=28:00:00 ejemplo_1gpu.sh` cambia el tiempo solo para ese job. Lo que va antes del nombre del script es para Slurm; lo que va después, para el script: con `sbatch ejemplo_1gpu.sh --time=01:00:00`, Slurm no cambia el límite y ese texto le llega a Python.

**`#SBATCH --exclusive`** reserva el nodo entero: ningún otro job lo comparte. Se usó en los scripts de diagnóstico de tiles. Esos jobs pidieron 1 core y 7918 MB, y Slurm les asignó los 64 cores y 506.752 MB de RAM del nodo (billing=64).

Dos errores comunes:

- Las líneas `#SBATCH` van antes del primer comando. Slurm ignora las que aparecen después.
- En esas líneas no se expanden variables de bash: `#SBATCH --job-name=$METODO` no funciona. Ese valor se pasa por línea de comandos.

## Qué pasa si no se pide un recurso

Sin `--time`, Slurm aplica el tiempo por defecto de la partición: 48 h en `gpunode`, `cpunode` y `batch`, pero solo 5 min en `testing`. En las primeras, el job suele esperar más en la cola, porque Slurm no puede ubicarlo en huecos cortos. En `testing`, se corta a los 5 minutos aunque el máximo sea 20.

| Si falta | Qué asigna Slurm | Consecuencia |
| --- | --- | --- |
| `--time` | El tiempo por defecto de la partición: 48 h, o 5 min en testing | Más espera en la cola. Si el programa se cuelga, puede ocupar el nodo hasta 48 h |
| `--mem` | 7918 MB por core (casi 8 GB). Con 8 cores son unos 62 GB | Con 1 core, cargar un modelo termina en `OUT_OF_MEMORY` |
| `--cpus-per-task` | 1 core por proceso | La carga de datos es lenta. Además, `SLURM_CPUS_PER_TASK` queda sin definir |
| `--gres=gpu:N` | Ninguna placa, aunque la partición sea `gpunode` | `GPU_DEVICE_ORDINAL` queda vacío y la máscara no se puede calcular |
| `--nodes` y `--ntasks` | 1 nodo y 1 proceso | Alcanza para un programa común; DDP necesita indicarlos |
| `--partition` | `batch` | Con `--gres=gpu:N`, Slurm lo asigna a un nodo con placas libres |
| `--account` | La cuenta por defecto del usuario | Con más de un proyecto, las horas pueden cargarse al equivocado |
| `--output` | `slurm-<id>.out`, en la carpeta desde donde se lanzó | Salida y errores quedan mezclados en un archivo |

**Comprobarlo en el cluster.** Este job solo indica partición y tiempo:

```bash
srun --partition=testing --time=00:02:00 bash -c 'nproc; echo "GPU=[$GPU_DEVICE_ORDINAL]"; scontrol show job $SLURM_JOB_ID | grep AllocTRES'
```

Recibió 1 core, 7918 MB de RAM y ninguna placa:

```text
1
GPU=[]
   AllocTRES=cpu=1,mem=7918M,node=1,billing=1
```

El caso de la memoria ocurrió en la práctica: una prueba pidió las 4 placas sin indicar cores ni RAM. Recibió 1 core y unos 8 GB, y Slurm la cortó por falta de memoria.

**Ver los valores por defecto reales:**

```bash
scontrol show partition gpunode          # DefaultTime, MaxTime y DefMemPerCPU
scontrol show config | grep -i defmem    # memoria por defecto de todo el cluster
scontrol show job <id>                   # lo que recibió un job: TimeLimit, NumCPUs y TRES
```

## Ver, controlar y monitorear los jobs

| Para qué | Comando |
| --- | --- |
| Ver mis jobs en cola o corriendo | `squeue -u $USER` |
| Ver cuándo estima Slurm que arrancan | `squeue -u $USER --start` |
| Ver todo lo que pidió y recibió un job | `scontrol show job <id>` |
| Seguir el log en vivo | `tail -f logs/<nombre>-<id>.err` |
| Ver la memoria de un job que está corriendo | `sstat -j <id>.batch --format=JobID,MaxRSS` |
| Ver cómo terminó un job | `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList` |
| Ver mis jobs desde una fecha | `sacct -X -u $USER -S <AAAA-MM-DD>` |
| Cancelar un job | `scancel <id>` |
| Cancelar solo los que esperan | `scancel -u $USER --state=PENDING` |
| Ver particiones, límites de tiempo y nodos | `sinfo -o "%P %l %D %t"` |
| Ver el estado de un nodo | `scontrol show node cn053` |

`squeue` muestra solo los jobs activos; para los terminados se usa `sacct`. Estos son los estados más frecuentes:

| Estado | Qué significa |
| --- | --- |
| `PENDING (Resources)` | Espera que se liberen recursos |
| `PENDING (Priority)` | Hay jobs con más prioridad adelante |
| `RUNNING` | Está corriendo, aunque puede estar colgado: conviene mirar el log |
| `TIMEOUT` | Llegó al límite de `--time` |
| `OUT_OF_MEMORY` | Superó la RAM pedida, no la memoria de la GPU |
| `FAILED` | El script terminó con error |

Slurm decide entre `COMPLETED` y `FAILED` según el código de salida del script. Si después de Python hay un `echo`, el job figura como completado aunque Python haya fallado. Por eso conviene guardar el código y devolverlo:

```bash
python experimento_peft_multi.py "$@"
STATUS=$?
echo "Terminó con código $STATUS"
exit $STATUS
```

### Trabajar en forma interactiva

La forma interactiva sirve para probar el entorno o diagnosticar; para corridas largas conviene `sbatch`. Los tres comandos piden recursos de manera distinta:

| Comando | Qué hace |
| --- | --- |
| `sbatch ejemplo_1gpu.sh` | Encola el script y devuelve la terminal. El job sigue aunque se cierre la sesión |
| `srun comando` | Espera los recursos, ejecuta el comando y muestra la salida en la terminal |
| `salloc` | Reserva recursos y abre una sesión; adentro se lanzan varios `srun` |

**Abrir una terminal en un nodo con GPU:**

```bash
srun --account=<proyecto> --partition=testing --time=00:20:00 \
    --gres=gpu:1 --cpus-per-task=8 --mem=64G --pty bash
```

`--pty` conecta la terminal con el nodo. Al salir con `exit`, se liberan los recursos.

**Comprobar que PyTorch ve la GPU**, ya dentro del nodo y con el entorno activado:

```bash
echo "Placa asignada: $GPU_DEVICE_ORDINAL"
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.device_count())"
```

**Reservar una vez y probar varias:**

```bash
salloc --account=<proyecto> --partition=testing --time=00:20:00 --gres=gpu:1 --cpus-per-task=8 --mem=64G
srun --cpus-per-task=8 python prueba.py   # se puede repetir sin volver a la cola
exit                                      # libera la reserva
```

**Entrar a un job propio que ya está corriendo**, por ejemplo para ver si está colgado:

```bash
srun --jobid=<id> --overlap --pty bash
top -u $USER
```

`--overlap` permite compartir los recursos que el job ya tiene. Sin esa opción, el comando puede quedar esperando.

### Monitorear un job desde su nodo

Se puede entrar por ssh a un nodo solo mientras haya un job propio corriendo ahí. Sin job, el acceso se rechaza:

```text
$ ssh cn053 hostname
Access denied by pam_slurm_adopt: you have no active jobs on this node
```

Con un job corriendo en cn053, ssh cn053 entró y la sesión quedó dentro del job: ve solo la placa asignada. Desde ahí:

| Comando | Qué mostró |
| --- | --- |
| squeue -u $USER -o '%i %N' | En qué nodo corre cada job |
| top -b -n1 -u $USER | python al 100 % de CPU |
| xpu-smi discovery | Una sola placa, la del job (device 0) |
| xpu-smi stats -d 0 | Memoria por tile: tile 0, 477 MiB; tile 1, 15.732 MiB. Potencia: 94 W y 247 W |
| xpu-smi dump -d 0 -m 0,1,18 -n 3 | Una línea por segundo con potencia y memoria usada |
| xpu-smi ps | Qué proceso usa la GPU y cuánta memoria |
| free -g | La RAM de todo el nodo (503 GB), no la del job |

El uso de GPU en porcentaje salió N/A en todos los comandos; la memoria y la potencia sí se vieron. Con srun --jobid=\<id> --overlap se ve lo mismo. Sin entrar al nodo, sstat -j \<id>.batch --format=JobID,MaxRSS,AveCPU da la RAM y la CPU del job (en esta prueba, 353.948 KB y 1:35).

## Demo para probar en el cluster

Están en la carpeta demo/. Se lanzan desde esa carpeta, con logs/ creada antes. En cada uno hay que cambiar TU\_CUENTA y, en los que usan PyTorch, TU\_ENTORNO. Los que usan Llama necesitan el modelo ya descargado: su ruta va en la variable MODELO, al principio del script.

```bash
cd demo
mkdir -p logs
```

**demo\_defaults.sbatch**: qué asigna Slurm si solo se piden partición y tiempo.

```bash
sbatch demo_defaults.sbatch
```

```text
Cores que puedo usar: 1
SLURM_MEM_PER_CPU=7918
GPU_DEVICE_ORDINAL=<no definida>
   AllocTRES=cpu=1,mem=7918M,node=1,billing=1
```

**monitoreo.sbatch**: un job de 6 minutos con la GPU ocupada, para entrar a su nodo y mirarla (ver «Monitorear un job desde su nodo»).

```bash
sbatch monitoreo.sbatch
squeue -u $USER -o '%i %N'    # en qué nodo corre
ssh <nodo>
xpu-smi stats -d 0
```

```text
Nodo cn053 placa 0 mascara 1
993 matmul en 360 s, memoria reservada 15.0 GB
```

**demo\_memoria\_llama.sbatch** (usa demo\_memoria\_llama.py): cuánta memoria de GPU ocupa Llama 3.1 8B solo cargado, en un tile.

```bash
sbatch demo_memoria_llama.sbatch
sbatch demo_memoria_llama.sbatch 4bit
```

```text
Modo bf16: cargado en 59.6 s
memory_allocated:     14.96 GB
memory_reserved:      14.96 GB
Total del tile:       64.0 GB

Modo 4bit: cargado en 59.6 s
memory_allocated:     5.31 GB
memory_reserved:      5.42 GB
```

ejemplo\_1gpu.sh y ejemplo\_ddp.sh corren experimento\_peft\_multi.py, el programa de entrenamiento, que está en demo/. Ese programa lee train\_tesis.jsonl y val\_tesis.jsonl, que también están en demo/, de la carpeta desde donde se lanza.

**ejemplo\_1gpu.sh**: el script de 1 GPU de esta guía, completo. Lo que va después del nombre del script le llega a ese programa. Prueba corta de 30 pasos:

```bash
sbatch --partition=testing --time=00:20:00 ejemplo_1gpu.sh \
    --method dora --lora_r 32 --max_steps 30
```

```text
Job <id> en cn053, placa 0
{'train_runtime': '193.2', 'train_samples_per_second': '1.243', 'train_steps_per_second': '0.155', 'train_loss': '1.404', 'epoch': '0.01716'}
```

**ejemplo\_ddp.sh**: el script de DDP de la sección siguiente, con 4 procesos por nodo, uno por placa. Con 1 nodo completó los 30 pasos en ayor, una partición que no figura en la wiki:

```bash
sbatch --partition=ayor --nodes=1 --time=00:20:00 ejemplo_ddp.sh \
    --method dora --lora_r 32 --max_steps 30
```

```text
{'train_runtime': '211.1', 'train_samples_per_second': '4.548', 'train_steps_per_second': '0.142', 'train_loss': '1.383', 'epoch': '0.06865'}
```

## DDP: un entrenamiento en varias GPUs

DDP (*Distributed Data Parallel*) copia el modelo en cada GPU, reparte los datos y sincroniza los gradientes en cada paso. Por eso una sola GPU lenta o colgada frena a todas. Slurm reserva los nodos, `mpirun` inicia un proceso por GPU y PyTorch los conecta.

Versión simplificada del script que completó las corridas de 4 y 8 GPUs (está en demo/ejemplo\_ddp.sh):

```bash
#!/bin/bash
#SBATCH --account=<proyecto>
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1                # nodos
#SBATCH --ntasks-per-node=4      # procesos por nodo: uno por GPU
#SBATCH --partition=gpunode      # grupo de nodos con GPU
#SBATCH --gres=gpu:4             # placas por nodo: 4 placas, 8 tiles; se usa 1 tile por placa
#SBATCH --cpus-per-task=8        # cores para cada proceso
#SBATCH --mem-per-gpu=64G        # RAM por placa: 256 GB por nodo
#SBATCH --time=14:00:00

# Ruta del modelo bajado (se pasa sola al programa; un --model_path al lanzar le gana)
MODELO=RUTA_DEL_MODELO

module purge
eval "$(micromamba shell hook --shell bash)"
micromamba activate TU_ENTORNO
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Red entre nodos
export FI_PROVIDER=${FI_PROVIDER:-psm3}   # cómo se usa InfiniBand
export CCL_BCAST_ALGO=ring                # cómo se copia el modelo al arrancar

# Un tile por placa: con las 4 placas queda 1,3,5,7
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=$(echo "$GPU_DEVICE_ORDINAL" | tr ',' '\n' \
  | awk '{printf "%s%d", (NR>1 ? "," : ""), 2*$1+1}')

# Punto de encuentro: todos los procesos se conectan al primer nodo
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 10000))   # reduce choques de puerto entre jobs

# -np: procesos en total; -ppn: procesos por nodo
mpirun -np $((SLURM_NNODES * SLURM_NTASKS_PER_NODE)) -ppn $SLURM_NTASKS_PER_NODE \
    python experimento_peft_multi.py --model_path "$MODELO" "$@"
```

Con varios nodos hay que pedir las 4 placas de cada uno. La máscara se calcula en el primer nodo y se copia a los demás, así que tiene que valer para todos.

Esta versión simplificada completó 30 pasos con 4 GPUs en 1 nodo y no se probó con 2 nodos. Las corridas de 8 GPUs usaron el script original, slurm\_peft\_clementina.sh, que está en tesis\_maestria.

**Cómo se lanza.** El mismo script sirve para 4 u 8 GPUs, porque la línea de comandos le gana a `#SBATCH`:

```bash
# Prueba corta: 30 pasos en 1 nodo
sbatch --time=00:30:00 --job-name=prueba-4g ejemplo_ddp.sh --method dora --lora_r 32 --max_steps 30

# 4 GPUs: 1 nodo
sbatch --job-name=dora-4g ejemplo_ddp.sh --method dora --lora_r 32 --seed 42

# 8 GPUs: 2 nodos, sin los nodos que dieron problemas
sbatch --nodes=2 --exclude=cn034,cn049,cn053 --job-name=dora-8g \
    ejemplo_ddp.sh --method dora --lora_r 32 --seed 42
```

Al arrancar, en el log tiene que aparecer una línea por rank, cada una con una combinación distinta de nodo y GPU. Si falta alguna, ese proceso no inició y los demás van a quedar esperándolo.

**La red entre nodos: psm3.** FI\_PROVIDER elige cómo MPI usa la red entre nodos; el script usa psm3. Con psm3 se completaron las 3 corridas de 2 nodos. Se probaron otros proveedores. Los cuelgues de DDP siguen sin causa identificada: con psm3 también se colgaron 2 corridas de 4 nodos y 3 de un solo nodo.

**Escalar a más GPUs.** Con 8 GPUs el entrenamiento fue 6,5 veces más rápido, pero consumió un 24 % más de horas de GPU. Las tres filas usan el mismo script (slurm\_peft\_clementina.sh) y el mismo método (DoRA, r = 32); los valores son promedios: 2 semillas con 1 GPU y 3 semillas con 4 y con 8.

| GPUs | Tiempo (h) | Aceleración | Horas-GPU |
| --- | --- | --- | --- |
| 1 | 16,8 | 1× | 16,8 |
| 4 (1 nodo) | 4,5 | 3,7× | 17,9 |
| 8 (2 nodos) | 2,6 | 6,5× | 20,8 |

**Cuándo conviene cada opción:** para comparar muchas configuraciones, jobs independientes de 1 GPU. Para acortar una sola corrida larga, 4 GPUs en 1 nodo, con corte automático por si se cuelga. Dos nodos, solo si el tiempo ganado justifica el riesgo de cuelgue.

## Cómo se generaron las semillas

Las semillas usadas fueron 42, 731558364 y 3688191069. La 42 se fijó a mano; las otras dos se generaron así:

```bash
# Generar una única semilla a partir del OS
SEED=$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')

echo "Semilla unificada generada: $SEED"
echo "Enviando trabajos a la cola de SLURM..."
```

## Consejos

1. **Pedir solo los cores que se usan.** Se descuentan las horas según lo pedido, no según lo usado. La primera versión pedía los 64 cores del nodo para usar 1 GPU; con 8 alcanzó para casi todo.
2. **Si cada paso tarda mucho más de lo normal, excluir ese nodo con `--exclude`.** Lo normal eran unos 7 s por paso; con un tile más lento de lo normal, entre 35 y 55 s.
3. **DDP a veces se cuelga sin causa identificada: conviene un corte automático.** Un job colgado sigue ocupando nodos. En Python, esto termina el proceso y muestra dónde quedó si un paso supera los 10 minutos:

```python
faulthandler.dump_traceback_later(600, exit=True)  # al empezar cada paso
faulthandler.cancel_dump_traceback_later()         # al terminarlo
```

## Qué hay en el repositorio

- `demo/`: los scripts de la sección «Demo para probar en el cluster».
- Los scripts completos de la tesis, incluido el original de DDP (slurm\_peft\_clementina.sh), están en https://github.com/malekcamilo/tesis_maestria.
- En los scripts solo cambian la cuenta (`TU_CUENTA`), el entorno (`TU_ENTORNO`) y la ruta del modelo (`MODELO`).
