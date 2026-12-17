# Chuleta de Clementina XXI

De la configuración inicial a la revisión de un trabajo terminado. Sigue la [documentación oficial](https://docs.clementinaxxi.org.ar) (consultada el 16/12/2026). Lo que sale de nuestra experiencia y no de la documentación está marcado como **Nota del laboratorio**.

**Índice:** [1. Antes de empezar](#1-antes-de-empezar) - [2. VPN](#2-vpn) - [3. Entrar por ssh](#3-entrar-por-ssh) - [4. Dónde guardar](#4-dónde-guardar) - [5. Internet y software](#5-internet-y-software) - [6. Escribir el trabajo](#6-escribir-el-trabajo) - [7. Encolar](#7-encolar) - [8. Seguir la cola](#8-seguir-la-cola) - [9. Revisar lo que corrió](#9-revisar-lo-que-corrió) - [10. Si algo falla](#10-si-algo-falla) - [11. Trabajar con Claude](#11-trabajar-con-claude)

---

## 1. Antes de empezar

Tres cosas para tener a mano antes de abrir la terminal. Si falta alguna, lo que sigue no arranca.

- Usuario y contraseña de Clementina XXI. Las altas se piden por [tickets](https://tickets.clementinaxxi.org.ar), a nombre del proyecto.
- El identificador del proyecto, que es también la cuenta de SLURM: `pad_NN`, `pci_NN` o `pisca_NN`.
- La contraseña del cluster y la de la VPN son la misma. Cambiarla con `passwd` en el cluster cambia las dos.

## 2. VPN

Clementina no está expuesta a Internet: vive en una red privada, y la VPN es la puerta de entrada. Es lo primero que se levanta al sentarse a trabajar y lo primero que hay que mirar cuando el cluster deja de responder.

| | |
|---|---|
| Servidor | `vpn.clementinaxxi.org.ar`, puerto `10443` |
| Windows | FortiClient |
| Linux | `openfortivpn` |

```bash
sudo openfortivpn vpn.clementinaxxi.org.ar:10443 -u tu_usuario
```

En Linux también se puede dejar la configuración en `/etc/openfortivpn/config`. Si el certificado del servidor cambia, el cliente pide aceptarlo de nuevo.

> **Nota del laboratorio.** En macOS usamos FortiClient. Dos clientes de VPN abiertos a la vez rompen la ruta al cluster.

## 3. Entrar por ssh

Con la VPN arriba, el cluster es una máquina más a la que se entra por ssh. Caés en el nodo de acceso, que es la mesa de trabajo: ahí se edita, se mueven archivos y se encola. El cómputo va por SLURM, que es lo que cuentan las secciones 6 a 9.

```bash
ssh tu_usuario@ssh.clementinaxxi.org.ar
```

### Sin contraseña

Tipear la contraseña en cada conexión cansa rápido. Con un par de claves, ssh te reconoce solo: la privada se queda en tu máquina y la pública se deja en el cluster.

En tu máquina, una sola vez:

```bash
ssh-keygen -a 100 -t ed25519 -f ~/.ssh/id_ed25519     # con frase
```

Después se copia el contenido de `~/.ssh/id_ed25519.pub` dentro de `~/.ssh/authorized_keys` en el cluster. La clave privada no se comparte nunca.

### Con un alias

El paso siguiente es dejar de escribir el nombre largo del servidor. No está en la documentación, pero ahorra tipeo. En `~/.ssh/config` de tu máquina:

```
Host clementina
    HostName ssh.clementinaxxi.org.ar
    User tu_usuario
    IdentityFile ~/.ssh/id_ed25519
```

A partir de ahí alcanza con `ssh clementina`.

### Pasar archivos

Para llevar código y datos de tu máquina al cluster, y traer de vuelta los resultados.

```bash
sftp tu_usuario@ssh.clementinaxxi.org.ar
sftp> put -r carpeta_local        # subir
sftp> get -r carpeta_remota       # bajar
```

## 4. Dónde guardar

Hay dos lugares y conviene elegir bien desde el primer día. Tu home es personal y tiene tope; la carpeta del proyecto es enorme y la ve todo el equipo. Lo que pesa, a la carpeta del proyecto.

| Ruta | Qué es | Límite |
|---|---|---|
| `/home/tu_usuario` | personal | 500 GB por usuario |
| `/data/contrib/<cuenta>` | compartida por el proyecto | sin cuota publicada (`/data` tiene cerca de 1 PB) |

- Los datos, los checkpoints y la salida de los trabajos van a `/data/contrib/<cuenta>`.
- `du -sh .` muestra cuánto ocupa una carpeta.
- Todos los miembros del proyecto leen y escriben en la carpeta compartida.

## 5. Internet y software

El cluster trae poco a la vista: el software se activa con módulos, y lo que falte lo instalás vos en tu espacio. Para bajar cualquier cosa, primero hay que avisarle a la terminal que salga por el proxy.

Los nodos de acceso y de cómputo salen a Internet por ahí. Conviene dejarlo en `~/.bashrc`:

```bash
export http_proxy=http://172.28.3.3:3128
export https_proxy=http://172.28.3.3:3128
```

Con eso funcionan `git`, `pip`, `conda` y `curl`.

Módulos:

```bash
module avail                  # qué hay
module spider nombre          # buscar uno y ver cómo se carga
module load intel openmpi4    # cargar
module list                   # qué está cargado
module purge                  # limpiar
```

Solo se puede tener un compilador cargado a la vez (`module swap gnu12 intel`).

> **Nota del laboratorio.** Para PyTorch en las GPU Intel armamos un entorno virtual propio con el backend `xpu`, guardado en `/data/contrib`. Cada GPU aparece como dos dispositivos `xpu`.

## 6. Escribir el trabajo

Acá cambia la lógica respecto de una notebook. No corrés el programa: le dejás a SLURM una nota que dice qué correr y con qué recursos, y él decide cuándo y en qué nodo. Esa nota es un script de bash con directivas `#SBATCH` arriba.

```bash
#!/bin/bash
#SBATCH --account=pci_NNN
#SBATCH --job-name=hola
#SBATCH --partition=cpunode
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

srun python3 ejemplo/hola_nodo.py
```

### Particiones

La partición es la fila en la que te anotás. Se elige según lo que necesite el trabajo.

| Partición | Para qué | Tiempo máximo |
|---|---|---|
| `cpunode` | trabajos sin GPU | 48 h |
| `gpunode` | trabajos con GPU | 48 h |
| `testing` | pruebas cortas, con o sin GPU | 20 min |
| `batch` | la que se usa si no se indica ninguna; se desaconseja | 48 h |

### Lo que no puede faltar

De todas las directivas, estas tres son las que más problemas evitan.

- `--account`: la cuenta del proyecto.
- `--time`: sin límite de tiempo, SLURM asume el máximo de la partición y el trabajo espera más.
- `--partition`: si falta, cae en `batch`.

### Avisos por correo

Para no quedarte mirando la cola: SLURM te escribe cuando el trabajo termina o se cae.

```bash
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=vos@universidad.edu.ar
```

## 7. Encolar

Con el script listo, se lo entregás a SLURM. Te devuelve un número: guardalo, porque es la forma de preguntar después por ese trabajo.

```bash
sbatch ejemplo/hola.sbatch                        # responde: Submitted batch job 412857
sbatch --account=pci_NNN ejemplo/hola.sbatch      # una opción en la línea pisa la del script
```

### Sesión interactiva

Para cuando hace falta estar adentro de un nodo: depurar, probar una instalación o ver por qué algo falla solo ahí.

```bash
srun --time=00:10:00 --gpus=4 -n 64 --account=pci_NNN --pty /bin/bash
```

Consume horas igual que un trabajo encolado. Se sale con `exit`; mientras la sesión esté abierta, las horas siguen corriendo.

### Job arrays

El caso típico de investigación: el mismo experimento con veinte semillas o diez configuraciones. Un solo script y muchas tareas, cada una con su número.

```bash
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out      # %A es el trabajo, %a la tarea

srun python3 mi_script.py --semilla $SLURM_ARRAY_TASK_ID
```

También desde la línea de comandos, y encadenando trabajos:

```bash
JOBID=$(sbatch --parsable --array=1-3 multijobs.job)
sbatch --array=4 --depend=afterok:$JOBID multijobs.job    # corre si 1 a 3 terminaron bien
```

## 8. Seguir la cola

Encolar no es correr. El trabajo espera su turno, y estos comandos dicen en qué anda.

```bash
squeue --me               # mis trabajos
squeue -A pci_NNN         # los del proyecto
sinfo                     # particiones y nodos
scancel 412857            # cancelar
scontrol hold 412857      # retener en la cola
scontrol release 412857   # soltar
```

### Leer `squeue`

La salida tiene una fila por trabajo. Las dos columnas que importan son el estado y, si está esperando, el motivo.

```
JOBID  PARTITION NAME ST TIME NODES NODELIST(REASON)
412857 cpunode   hola R  0:42 1     cn076
412860 gpunode   lora PD 0:00 1     (Priority)
412861 gpunode   lora PD 0:00 1     (Resources)
```

| `ST` | Significa |
|---|---|
| `PD` | pendiente |
| `R` | corriendo |
| `CG` | terminando |

En los pendientes, la última columna da el motivo: `Priority` (hay trabajos antes), `Resources` (faltan nodos libres) o un límite de la cuenta.

### Por qué tarda en entrar

La pregunta de todos los días. SLURM no atiende por orden de llegada: arma un puntaje para cada trabajo, y ese puntaje sale de tres cosas: el tamaño del trabajo, el tiempo que lleva esperando y el *fairshare* del proyecto, que baja con el uso reciente y se recupera en unas semanas.

Cuando un trabajo no entra, casi siempre es por una de estas:

- Falta `--time`: es la causa más común.
- Pide menos de un nodo: esos trabajos tienen menos prioridad. Conviene empaquetar varios en un nodo.
- El proyecto usó mucho el cluster en el último mes.

```bash
sprio -j 412857                 # de qué está hecha su prioridad
sshare -a | grep tu_usuario     # fairshare por proyecto
```

## 9. Revisar lo que corrió

Que haya terminado no quiere decir que haya salido bien. Hay dos lugares para mirar: lo que escribió el programa y lo que anotó SLURM. Primero, los logs:

```bash
cat logs/hola_412857.out
cat logs/hola_412857.err
```

`sacct` no figura en la documentación del cluster, pero es parte de SLURM y es la forma de ver un trabajo que ya salió de la cola:

```bash
sacct -j 412857 --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS,NodeList
```

| `State` | Significa |
|---|---|
| `COMPLETED` | terminó bien |
| `FAILED` | el script devolvió error: mirar el `.err` |
| `TIMEOUT` | se acabó el `--time` |
| `OUT_OF_MEMORY` | se pasó del `--mem` |
| `CANCELLED` | lo canceló alguien |

`MaxRSS` es la memoria que usó de verdad: sirve para ajustar el `--mem` del próximo.

## 10. Si algo falla

Los tropiezos más comunes, más o menos en el orden en que suelen aparecer.

- No resuelve `ssh.clementinaxxi.org.ar`: la VPN está caída.
- Pide contraseña aunque haya clave: revisar permisos, `700` en `~/.ssh` y `600` en `authorized_keys`.
- `pip` o `git` no conectan: faltan las variables del proxy.
- El resto: [errores frecuentes](https://docs.clementinaxxi.org.ar/es/latest/FAQ/errores_frecuentes.html) y [tickets](https://tickets.clementinaxxi.org.ar).

---

## 11. Trabajar con Claude

Esta parte es **nota del laboratorio** y es opcional: todo lo anterior funciona sin Claude. En el PCI-146 conviven las dos formas de trabajar. Hay quien entra por ssh y encola a mano, y hay quien se apoya en Claude Code para una parte del trabajo, según el día y la tarea. Lo que sigue cuenta cómo lo sumamos cuando conviene.

### La idea

El miedo razonable es darle a un asistente la llave del cluster. No hace falta: se puede armar para que trabaje ahí sin conocer ninguna credencial.

Claude Code corre en tu máquina y llega al cluster con tu propio `ssh`. En Clementina no se instala nada, y Claude no ve ni tu contraseña, ni tu clave privada, ni la VPN.

### Paso 1. Una clave con frase, cargada en el agente

```bash
ssh-keygen -a 100 -t ed25519 -f ~/.ssh/id_ed25519
ssh-add --apple-use-keychain ~/.ssh/id_ed25519        # macOS; en Linux, ssh-add
```

La frase la escribís vos, una vez. El agente firma cada conexión.

### Paso 2. Un alias que no puede pedir contraseña

```
Host clementina
    HostName ssh.clementinaxxi.org.ar
    User tu_usuario
    IdentityFile ~/.ssh/id_ed25519
    BatchMode yes
    ConnectTimeout 15
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h
    ControlPersist 10m
```

- `BatchMode yes`: si no hay VPN o la clave no está en el agente, `ssh` falla en vez de preguntar. Claude no tiene qué pedir ni qué tipear.
- `ControlMaster`: una conexión compartida para todos los comandos. Si queda colgada, se cierra con `ssh -O exit clementina`.

### Paso 3. Los permisos de Claude Code

En `.claude/settings.local.json` del proyecto:

```json
{
  "permissions": {
    "allow": ["Bash(ssh clementina *)"],
    "ask":   ["Bash(ssh clementina *scancel*)"],
    "deny":  ["Read(~/.ssh/**)", "Read(./.env)", "Read(~/.netrc)"]
  }
}
```

Las reglas las aplica Claude Code, no el modelo, y `deny` gana sobre `ask`, que gana sobre `allow`. Dos límites para tener presentes:

- Un `deny` de lectura frena las herramientas de archivos de Claude, no un `cat` lanzado por Bash. Lo que protege la clave es la frase.
- Los patrones sobre argumentos, como el de `scancel`, son frágiles. Sirven de freno, no de garantía.

Las claves de API quedan en un `.env` local, que no se sube al cluster ni al repositorio.

### Paso 4. Las reglas del proyecto

En `CLAUDE.md`, lo que Claude lee al empezar cada sesión:

```markdown
## Clementina XXI
- Entrar con: ssh clementina. La VPN la levanto yo; si no hay conexión, esperar.
- Cuenta SLURM: pci_NNN.
- Nada de cómputo en el nodo de acceso.
- Mostrar el script y esperar mi OK antes de cada sbatch.
- Datos y checkpoints en /data/contrib/pci_NNN.
- Anotar decisiones, números de trabajo e incidentes en el archivo de estado.
```

### Qué se gana

- **Seguimiento.** Mira la cola y los logs mientras hacés otra cosa, y avisa cuando un trabajo arranca, termina o falla.
- **Canarios.** Antes de gastar horas de GPU, una corrida de pocos pasos con el peor caso (el lote más largo, el modelo más grande) mide memoria y tiempo por paso.
- **Vigías.** Un script envuelve la corrida: si el log no avanza en N minutos, la mata y la relanza, hasta un tope de intentos. En las GPU Intel nos salvó de cuelgues y caídas del runtime.
- **Reparto de carga.** El trabajo se parte en una cola de partes (pendientes, hechas, fallidas) y cada nodo que se libera toma la siguiente. Lo que falla vuelve a la cola.
- **Archivo de estado.** Todo queda anotado, y la sesión siguiente retoma desde ahí.

### Lo que sigue siendo tuyo

Levantar la VPN, aprobar lo que se encola y decidir cuántas horas vale un experimento.
