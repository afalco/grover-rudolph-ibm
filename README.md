# Grover-Rudolph sin ancillas: del SpinQ Triangulum a IBM Quantum

Código y datos del TFG *Implementación y evaluación empírica del algoritmo de preparación de estados Grover-Rudolph en SpinQ Triangulum* (Eduardo Ramos Campos, ETSIT-UPV, 2025-26), extendido con una campaña de escalado sobre hardware de IBM Quantum.

El TFG evalúa el algoritmo a 3 cúbits sobre un dispositivo de RMN de sobremesa. Este repositorio hace la pregunta que ese hardware no permitía formular: **hasta qué tamaño de registro sigue significando algo la distribución preparada**, una vez que el circuito tiene que vivir sobre una retícula heavy-hex real en lugar de sobre tres espines acoplados todos con todos.

## Qué se mide, y por qué

El Capítulo 3 demuestra que la escalera de código Gray con ángulos de Walsh-Hadamard reproduce las rotaciones uniformemente controladas usando exactamente `2^n - 1` puertas `Ry` y `2^n - 2` `CNOT`, sin cúbits auxiliares. Esa cota asume conectividad total. Es cierta en RMN y falsa en superconductores.

Tres números, y la distancia entre ellos:

| | qué es | qué cuesta |
|---|---|---|
| `teoría` | `2^n - 2`, la cota del Capítulo 3 | nada |
| `enrutado` | puertas de dos cúbits tras mapear a heavy-hex sin optimizar | nada |
| `optimizado` | lo mismo con `optimization_level=3` | nada |
| hardware | TVD y `W1` medidas en un QPU de IBM | minutos del Open Plan |

Los tres primeros se calculan en un portátil. Conviene agotarlos antes de gastar un solo segundo de QPU.

## Resultados preliminares

Con la implementación ya validada (ver más abajo), sobre heavy-hex sintético:

**El enrutado cuesta un factor ~3.4 estable en n.** La escalera de Gray apunta `CNOT` desde *todos* los cúbits de control hacia *uno solo* — una estrella sobre una retícula de grado 3. El router responde con SWAPs, y cada SWAP son tres puertas de dos cúbits más. A n=9 la cota teórica de 510 se convierte en 1713.

**El optimizador ya está podando gratis.** Para densidades simétricas, muchos coeficientes de Walsh-Hadamard son *exactamente* cero: 340 de 511 para la gaussiana a n=9. Qiskit elimina esas `Ry` y los `CNOT` adyacentes se cancelan por pares, dejando el coste optimizado por *debajo* de la cota teórica (215 frente a 510). La log-normal, asimétrica, no tiene ni un solo cero exacto, y su coste optimizado se queda en ~1.8× la teoría.

Esto último tiene una consecuencia directa sobre el modelo de poda del Capítulo 3: **a `τ = 0` un transpilador estándar ya realiza poda exacta**, así que cualquier ventaja atribuida a la poda debe medirse contra el circuito optimizado, no contra la cota teórica. Es coherente con lo que observa el Capítulo 5 ("en esta distribución no se elimina ninguna rotación con un ángulo τ = 0 rad" para la log-normal).

**La señal se agota alrededor de n = 7-8.** Bajo el propio modelo despolarizante del TFG (1% / 3%), que es optimista, la TVD medida alcanza la TVD de una distribución uniforme hacia n=8: el circuito deja de transportar información sobre la densidad.

Reproducir con `python experiments/01_scaling_cost.py` y `python experiments/02_scaling_simulation.py`.

## Validación

Nada de lo anterior vale nada si el circuito no es correcto, así que eso se comprueba primero y por dos vías independientes.

**Exactitud del circuito.** `tests/test_correctness.py` verifica por statevector que la distribución preparada coincide con la objetivo para `n = 1..8`, con densidades aleatorias, ramas de masa nula y masas puntuales. Concuerda a `1e-16`. También comprueba las cuentas de puertas contra `2^n - 1` y `2^n - 2`, y las métricas contra el ejemplo resuelto a mano de la sección 4.4.3 de la memoria.

**Regresión contra el Capítulo 5.** Este código se reconstruyó desde el texto de la memoria, no se heredó de los scripts originales, así que tiene que aterrizar sobre los números publicados. `experiments/00_reproduce_memoir.py` corre la simulación ruidosa a n=3:

| distribución | TVD | (memoria) | W1 | (memoria) |
|---|---|---|---|---|
| gaussiana | 0.0387 | 0.039 | 0.0895 | 0.093 |
| log-normal | 0.0549 | 0.061 | 0.2436 | 0.258 |
| bimodal | 0.0553 | 0.054 | 0.0603 | 0.061 |

Dentro del ruido de muestreo finito. El script devuelve código de salida distinto de cero si la desviación supera 0.02, y corre en CI.

## Instalación

```bash
git clone <url> && cd grover-rudolph-ibm
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ibm]"
pytest
```

### Credenciales de IBM

Si ya tienes una cuenta guardada en `~/.qiskit/qiskit-ibm.json` — la que escribe `QiskitRuntimeService.save_account()` — **no hay que hacer nada**. `QiskitRuntimeService()` la lee sola, y es lo que hacen los scripts. El `.env` es solo una alternativa por variables de entorno.

Antes de gastar un solo minuto, comprobar el acceso:

```bash
python experiments/check_ibm_access.py
```

Verifica la cuenta, el canal, la cuota y los backends disponibles, **sin imprimir nunca el token**.

> **Cuidado con los tokens antiguos.** IBM Quantum Platform Classic y su canal `ibm_quantum` se retiraron el 1 de julio de 2025. Un token de antes de esa fecha no funciona, por muy válido que parezca, y el historial de trabajos asociado ya no existe.
>
> Peor aún: `QiskitRuntimeService.saved_accounts()` **descarta esas entradas en silencio**. Un fichero que solo contenga una cuenta `ibm_quantum` se reporta como diccionario vacío, es decir, como si nunca hubieras guardado nada. Son dos problemas distintos con dos soluciones distintas, así que `check_ibm_access.py` lee el JSON en crudo además de preguntar a la librería, y distingue "no hay cuenta" de "la cuenta que hay ya no sirve".
>
> Si es tu caso: nueva API key en [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com) y `save_account(channel='ibm_quantum_platform', token=..., instance=<CRN>, overwrite=True)`.

## Uso

```bash
# comprobar credenciales, canal y cuota antes de nada
python experiments/check_ibm_access.py

# validar la reimplementación contra el Capítulo 5
python experiments/00_reproduce_memoir.py

# coste de enrutado y optimización — gratis
python experiments/01_scaling_cost.py --max-n 10

# dónde muere la señal, en simulación — gratis
python experiments/02_scaling_simulation.py --max-n 9
python experiments/02_scaling_simulation.py --max-n 9 --calibrated   # ruido real de IBM

# presupuestar el trabajo en hardware sin enviarlo
python experiments/03_scaling_hardware.py --max-n 7 --dry-run

# ejecutar en hardware — esto sí gasta
python experiments/03_scaling_hardware.py --max-n 7 --shots 4096

# regenerar todas las figuras desde los datos comprometidos
python experiments/04_figures.py
```

## El presupuesto

El Open Plan da **10 minutos de runtime cuántico por ventana móvil de 28 días**. Si registras 20 minutos de uso, IBM ofrece 180 minutos adicionales durante 12 meses.

Diez minutos no perdonan errores, así que:

- Todo el barrido va en **un solo job en modo Batch**. Cada job tiene un coste fijo de arranque.
- `grpy.budget.guard()` estima los segundos de QPU, los expresa como porcentaje de la cuota mensual, y **se niega a enviar** por encima de 120 s salvo que se suba el límite explícitamente. Además pide confirmación por teclado.
- La estimación es deliberadamente pesimista y aproximada. Es una alarma, no una predicción.
- Elegir el rango de `n` con `02_scaling_simulation.py` **antes** de comprarlo. Si la simulación dice que la señal ya es cero a n=8, no hay motivo para pagar n=9.

## Los datos crudos están versionados a propósito

`data/raw/` y `data/processed/` **se commitean**. No es descuido.

Una ejecución en hardware no es reproducible: la calibración que la produjo desaparece en horas, y el TFG contiene además una campaña sobre un SpinQ Triangulum al que nadie más va a tener acceso. El fichero de counts *es* el registro experimental. Cada figura se regenera desde él con `04_figures.py`, de modo que un `git diff` sobre `data/` explica cualquier cambio en una gráfica.

Lo que nunca se commitea son las credenciales. `.env` está en `.gitignore`.

## Estructura

```
src/grpy/
  angles.py         masas diádicas, ángulos físicos, Walsh-Hadamard, código Gray
  circuit.py        construcción de la escalera sobre {Ry, CX}, sin ancillas
  distributions.py  gaussiana, log-normal y bimodal; discretización diádica
  metrics.py        TVD, Wasserstein-1, conversión de counts
  noise.py          despolarizante estilo Triangulum, y calibrado desde IBM
  costs.py          coste tras enrutado sobre heavy-hex
  budget.py         estimación de segundos de QPU y freno de emergencia
experiments/        00 regresión, 01 coste, 02 simulación, 03 hardware, 04 figuras
tests/              54 tests: exactitud, degeneraciones, métricas, poda
data/raw/           counts crudos de hardware (versionados)
data/processed/     métricas derivadas (versionadas)
figures/            regeneradas, nunca editadas a mano
```

### Convención de cúbits

Fuente de errores número uno en este algoritmo, así que está fijada en un solo sitio y documentada en `angles.py`:

El resultado `k` tiene expansión binaria `b_n(k) = z_1 z_2 ... z_n` con `z_1` **el bit más significativo**. El nivel `j` del árbol diádico vive en el **cúbit `n - j`**. Como Qiskit imprime las cadenas de bits empezando por el cúbit de índice más alto, una clave de `counts` leída de izquierda a derecha es exactamente `b_n(k)`. No hay ninguna inversión en ninguna parte del código.

## Nota sobre Dropbox

Este repositorio vive dentro de una carpeta sincronizada con Dropbox. Git y Dropbox escribiendo `.git/` a la vez es una causa conocida de corrupción del repositorio. Conviene excluir `.git` de la sincronización selectiva, o mover el repositorio fuera de Dropbox y dejar que GitHub haga de sincronización.

## Referencias

- L. Grover, T. Rudolph, *Creating superpositions that correspond to efficiently integrable probability distributions* (2002).
- A. Falcó et al., *A rigorous analysis of Grover-Rudolph state preparation* (2026) — marco teórico y transpilación sin ancillas.
- V. Shende, S. Bullock, I. Markov, *Synthesis of quantum-logic circuits* (2006) — cota `O(2^n)`.
