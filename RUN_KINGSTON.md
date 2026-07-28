# Barrido de escalado en ibm_kingston — guía de ejecución

Los pasos, en orden. Los cuatro primeros no gastan un solo segundo de cuota; el quinto sí.

Todo desde la raíz del repositorio, con el entorno activado:

```bash
cd .../TFG_Edu_Ramos/grover-rudolph-ibm
source .venv/bin/activate        # o el entorno que uses
pip install -e ".[dev,ibm]"
```

---

## Paso 0 — Credenciales y estado del dispositivo

```bash
python experiments/check_ibm_access.py
```

Qué esperar: la cuenta, el canal, la cuota y la lista de QPUs, con `ibm_kingston` entre ellas.

Si sale `status=RETIRED`, tu token es del IBM Quantum Platform Classic, retirado el 1 de julio de 2025. La propia salida te da el `save_account()` con el canal nuevo.

Si `ibm_kingston` no aparece, es que tu instancia no lo tiene asignado. El script lista lo que sí ves, y puedes usar cualquiera de esos con `--backend`.

## Paso 1 — Validar la implementación

```bash
pytest
python experiments/00_reproduce_memoir.py
```

81 tests en verde, y las cifras del Capítulo 5 reproducidas dentro de 0.02. Si esto falla, para: cualquier número de hardware estaría midiendo un error de programación.

## Paso 2 — Coste real y suelo de muestreo

```bash
python experiments/01_scaling_cost.py --max-n 9
```

Gratis. Te da el sobrecoste de enrutado (factor ~3.4 sobre heavy-hex) y los ángulos exactamente nulos por densidad.

## Paso 3 — Simulación previa: dónde muere la señal

```bash
python experiments/02_scaling_simulation.py --max-n 8 --shots 4096
```

Ya ejecutado. Señal conservada bajo el modelo despolarizante 1 % / 3 %:

| densidad | n=3 | n=5 | n=7 | n=8 | n=9 | n\* |
|---|---|---|---|---|---|---|
| gaussiana | 0.65 | 0.40 | 0.19 | 0.03 | −0.03 | 8 |
| lognormal | 0.72 | 0.59 | 0.45 | 0.29 | 0.06 | 9 |
| lognormal_espejo | 0.72 | 0.58 | 0.44 | 0.26 | 0.05 | 9 |
| bimodal | 0.59 | 0.30 | 0.00 | −0.01 | 0.01 | 6 |
| bimodal_asimetrica | 0.73 | 0.56 | 0.36 | 0.20 | 0.10 | 9 |

Dos lecturas. La primera: el rango útil llega hasta n≈9, y la bimodal simétrica se agota mucho antes, en n≈6. La segunda importa más — **el par espejo se sigue casi exactamente** (0.72/0.72, 0.59/0.58, 0.45/0.44). Es lo que debe pasar: el ruido despolarizante no tiene dirección. Si en hardware se separan, la diferencia es sesgo del dispositivo y no dificultad de la forma. Ese es el contraste de H3.

## Paso 4 — Presupuestar sin enviar nada

```bash
python experiments/03_scaling_hardware.py --max-n 7 --floor 0.03 --dry-run
```

Coste estimado de las combinaciones, con las 5 densidades:

| rango | disparos | QPU | cuota mensual |
|---|---|---|---|
| n=3..7 | 4096 fijos | 5.3 s | 0.9 % |
| n=3..7 | suelo 0.03 | 10.9 s | 1.8 % |
| n=3..8 | suelo 0.03 | 32.4 s | 5.4 % |
| n=3..9 | suelo 0.03 | 112 s | 18.7 % |

`--floor 0.03` escala los disparos con 2ⁿ para que el suelo de muestreo de la TVD se mantenga constante a lo largo del barrido. Sin él, la curva TVD-frente-a-n mide sobre todo estadística de conteo: a n=9 con 4096 disparos un circuito perfecto ya da TVD 0.136.

## Paso 5 — Hardware

**Primero un piloto.** Es tu primer envío; no arriesgues el 19 % de la cuota en un trabajo que puede fallar por un detalle de la API.

```bash
python experiments/03_scaling_hardware.py --max-n 7 --floor 0.03
```

Pide confirmación por teclado y aborta solo si la estimación pasa de 120 s. Escribe los recuentos crudos en `data/raw/` en cuanto llegan.

Si el piloto sale bien, el barrido completo:

```bash
python experiments/03_scaling_hardware.py --max-n 9 --floor 0.03 --limit-seconds 200
```

Hay que subir `--limit-seconds` a propósito: el freno está en 120 s justamente para que este paso sea una decisión consciente.

## Paso 6 — Figuras y versionado

```bash
python experiments/04_figures.py
git add -A && git commit -m "Barrido de escalado en ibm_kingston"
```

**Versiona los ficheros de `data/raw/`.** Una ejecución en hardware no se repite: la calibración que la produjo desaparece en horas. Ese JSON es el registro experimental.

---

## Antes de cualquier envío: ¿está la máquina en servicio?

```bash
python experiments/compare_backends.py
```

**Este es el primer comando, no el tercero.** Un dispositivo en mantenimiento sigue reportando `operational=True`; lo que lo delata es `status_msg`. Si no está `active`, cualquier envío rebota con el error genérico 1245, que no menciona el mantenimiento por ninguna parte y manda a buscar la causa a cualquier otro sitio.

### Registro del 28 de julio de 2026

Las tres QPU disponibles en el Open Plan —Kingston, Fez y Marrakesh— entraron en mantenimiento simultáneo. Síntomas observados, todos con la misma causa:

| Síntoma | Cuándo |
|---|---|
| Trabajo enviado el día anterior, 15 h en `QUEUED`, `quantum_seconds: 0`, sin posición ni arranque estimado | la máquina entró en mantenimiento con él en cola |
| `job.cancel()` colgado 45 s desde el cliente | lectura de estado OK, escritura no |
| `Internal error cancelling job` desde el panel web | el trabajo quedó en estado inconsistente |
| `HTTP 500` al enviar, seis trabajos creados en `ERROR` | el cliente reintenta; todos con 1245 |
| `Error code 1245; Error queueing job` | mensaje genérico, no dice "mantenimiento" |

Coste total: **0 segundos de cuota**. Un trabajo que no llega a ejecutar no consume nada.

Conviene recogerlo en la memoria, en las limitaciones del protocolo. No como anécdota sino como dato sobre el estado de la computación cuántica en la nube: la disponibilidad no está garantizada, los tres dispositivos de un plan pueden caer a la vez, y la plataforma no distingue en sus errores entre "tu petición es inválida" y "la máquina no está".

## Si algo va mal

**El trabajo se queda en cola mucho tiempo.** Normal en el Open Plan. El script espera; puedes cortarlo con Ctrl-C y recuperar los resultados luego con el `job id` que imprime:

```python
from qiskit_ibm_runtime import QiskitRuntimeService
job = QiskitRuntimeService().job("<job id>")
print(job.status()); res = job.result()
```

**La medida sale igual de mala en todos los n.** Mira la columna `suelo` que imprime el script. Si la TVD está cerca de su suelo, no estás midiendo el hardware sino los disparos; sube `--floor`.

**El par espejo da resultados idénticos en hardware.** Es un resultado, no un fallo: significa que ibm_kingston no tiene el sesgo direccional que sí mostraba el Triangulum. Merece decirse en la memoria tal cual.

## Lo que aún no está hecho

El experimento con y sin `--fractional` (puertas RX/RZZ nativas de Heron). Es el que pone a prueba la premisa del modelo de poda: con el ISA estándar una `Ry` cuesta dos pulsos SX pase lo que pase, pero con fractional gates el error de RX(θ) escala con θ, así que podar rotaciones pequeñas debería dejar de compensar. La bandera ya está en el script; falta decidir si entra en el alcance del TFG.
