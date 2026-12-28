# Guía para agentes de código

Instrucciones para cualquier asistente o agente de código (independiente del
proveedor o modelo de lenguaje) que trabaje en este repositorio. Es la única
fuente de instrucciones para agentes: no se versionan archivos específicos de
una herramienta (por ejemplo `CLAUDE.md`, `GEMINI.md`, `.cursorrules` o
`.github/copilot-instructions.md`). Si tu herramienta sólo lee su propio
archivo, apúntalo localmente a este documento sin subirlo.

## Proyecto

Clasificador Iris con un flujo MLOps completo sobre MLflow: entrenamiento
(Random Forest y XGBoost), registro `Challenger`, evaluación con gates,
aprobación, despliegue con smoke test, promoción `Champion` y rollback. Corre en
modo **local** (pandas + MLflow sobre SQLite) o en **Databricks** (Delta, Unity
Catalog y Model Serving). Contexto completo en [README.md](README.md) y
[docs/architecture.md](docs/architecture.md).

## Estructura

- `src/iris_mlflow_utils/`: lógica reutilizable incluida en el wheel. Toda
  regla de negocio nueva va aquí, no en notebooks.
- `notebooks/` y `deployment/`: orquestación y presentación; deben quedar
  livianos y sin salidas guardadas.
- `config/`: configuración versionada (`training.toml`, políticas de promoción
  y monitoreo).
- `ops/databricks/`: preflight, permisos y monitoreo operacional.
- `quality/`: configuración de Ruff y mypy, gate de cobertura y smoke test del
  wheel.
- `tests/unit`, `tests/integration`, `tests/contracts`: ver
  [docs/testing.md](docs/testing.md) para decidir dónde va una prueba nueva.

## Comandos

Python 3.12 y [uv](https://docs.astral.sh/uv/). Desde la raíz:

```powershell
uv sync --locked --all-groups
uv run --group test pytest
uv run --group quality ruff check --config quality/ruff.toml src tests quality ops
uv run --group quality ruff format --check --config quality/ruff.toml src tests quality ops
uv run --group test --group quality mypy --config-file quality/mypy.ini src tests quality ops
uv build
```

Un cambio está listo cuando pytest, Ruff (lint y formato) y mypy estricto
pasan. CI exige además 90 % de cobertura de sentencias y 85 % de ramas
(`quality/check_coverage.py`).

## Convenciones

- Documentación, docstrings visibles para usuarios y mensajes de commit en
  español; identificadores de código en inglés.
- Tipado estricto: todo código nuevo debe pasar `mypy --strict`.
- Las pruebas unitarias no usan red, Databricks ni MLflow persistente.
- Si cambias notebooks, configuración o infraestructura, actualiza la
  documentación en `docs/` y los contratos en `tests/contracts/`.
- Los artefactos locales (MLflow, cobertura, pytest, despliegue simulado) se
  escriben bajo `.local/`, que no se versiona.

## Límites

- No subas secretos, tokens, `.env`, bases MLflow (`mlflow.db`, `mlruns/`),
  salidas de notebooks ni estado de Jupyter.
- No ejecutes `databricks bundle deploy`, despliegues ni cambios sobre
  endpoints o Unity Catalog sin autorización explícita de una persona.
- No modifiques umbrales de promoción (`config/promotion.*.toml`) ni workflows
  de CI sin explicarlo en el pull request.
- Las ramas parten de `dev` y los pull requests apuntan a `dev`; `main`
  representa la versión productiva.
