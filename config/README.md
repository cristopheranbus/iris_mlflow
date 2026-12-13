# Configuración

La configuración de entrenamiento conserva las variables que ya consumen los
notebooks. La precedencia es: variables de entorno, widgets de Databricks (sólo
si `IRIS_ENABLE_WIDGET_OVERRIDES=true`) y valores de `training.toml`. Detalle en
[docs/configuration.md](../docs/configuration.md).

Los archivos de esta carpeta son documentación y ejemplos. No deben contener
tokens, secretos ni credenciales reales.

- `training.toml`: runtime, modelos y serving.
- `promotion.dev.toml` y `promotion.prod.toml`: gates declarativos de Champion.
- `monitoring.toml`: ventana y thresholds de observabilidad alert-only.
