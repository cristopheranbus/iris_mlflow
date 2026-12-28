# Seguridad

No publiques vulnerabilidades ni credenciales en issues. Repórtalas mediante la opción
**Security advisories** del repositorio. Incluye impacto, pasos de reproducción y versión afectada.

Las credenciales de Databricks se administran con OIDC; nunca deben almacenarse en archivos,
notebooks, variables versionadas ni artefactos de MLflow.

## Excepciones temporales

CI ejecuta `pip-audit` sin ignorar advisories (`--ignore-vuln` está prohibido por
contrato). Para resolver `PYSEC-2026-3552`, `pyproject.toml` fuerza
`cryptography>=50,<51` mediante `override-dependencies`, porque MLflow 3.15 todavía
declara `cryptography<50`. El override debe retirarse cuando MLflow publique una
versión compatible.
