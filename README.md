# COMPAS Recidivism: Fairness & Explainability in Criminal Justice

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange)](https://jupyter.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Análisis exhaustivo de equidad algorítmica, explicabilidad y mitigación de sesgo en el sistema COMPAS de evaluación del riesgo de reincidencia penal. Este proyecto replica y expande la auditoría original de **ProPublica**, integrando técnicas modernas de **fairness** (Fairlearn), **explicabilidad** (SHAP) y **prevención de data leakage** mediante pipelines de scikit-learn.

---

## Tabla de Contenidos

1. [Descripción General](#descripción-general)
2. [Características Principales](#características-principales)
3. [Estructura del Proyecto](#estructura-del-proyecto)
4. [Instalación](#instalación)
5. [Quick Start](#quick-start)
6. [Pipeline de Datos](#pipeline-de-datos)
7. [Notebooks](#notebooks)
8. [Resultados Principales](#resultados-principales)
9. [Prevención de Data Leakage](#prevención-de-data-leakage)
10. [Autores](#autores)
11. [Referencias](#referencias)
12. [Licencia](#licencia)

---

## Descripción General

### Contexto

El sistema COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) es una herramienta ampliamente utilizada en el sistema judicial estadounidense para predecir el riesgo de reincidencia de individuos. Sin embargo, ProPublica documentó en 2016 que el sistema presenta **disparidades sistemáticas** entre grupos raciales, clasificando incorrectamente a individuos afroamericanos como de "alto riesgo" a tasas significativamente mayores.

### Objetivo

Este proyecto desarrolla un **pipeline completo de aprendizaje automático** que:

- ✅ Replica los criterios de limpieza de ProPublica
- ✅ Implementa modelos alternativos (Logistic Regression, Random Forest)
- ✅ Cuantifica disparidades mediante métricas de fairness
- ✅ Aplica técnicas de mitigación de sesgo
- ✅ Explica predicciones mediante SHAP
- ✅ Previene completamente data leakage usando sklearn pipelines

---

## Características Principales

| Característica | Descripción |
|---|---|
| **Reproducibilidad** | Código 100% reproducible con `random_state=42` |
| **Limpieza Rigurosa** | Filtros de calidad ProPublica aplicados simétricamente |
| **Data Leakage Prevention** | Imputación y escalado diferidos al pipeline (X_train isolated) |
| **Fairness Analysis** | Métricas: Equalized Odds, Demographic Parity, TPR/FPR por grupo |
| **Bias Mitigation** | ThresholdOptimizer (Fairlearn) con calibración en validation set |
| **Explainability** | SHAP feature importance, waterfall plots, beeswarm analysis |
| **Hyperparameter Tuning** | GridSearchCV: LR (24 combos), RF (216 combos) con 5-fold CV |
| **Comprehensive Reporting** | Visualizaciones PNG, métricas CSV, LaTeX document |

---

## Estructura del Proyecto

```
recidivism/
│
├── notebooks/                         # Jupyter notebooks (orden de ejecución)
│   ├── 01_eda.ipynb                      # EDA inicial
│   ├── 02_preprocessing_eda.ipynb        # Limpieza + EDA integrado
│   ├── 03_1_fairness_general.ipynb       # Análisis fairness (general)
│   ├── 03_2_fairness_violent.ipynb       # Análisis fairness (violento)
│   ├── 04_1_data_split.ipynb             # Split 56/24/20 estratificado
│   ├── 04_2_models_train.ipynb           # Entrenamiento con pipelines
│   ├── 04_3_evaluate.ipynb               # Evaluación en test set
│   ├── 04_4_fairness_models.ipynb        # Fairness en modelos entrenados
│   └── 05_xai.ipynb                      # SHAP + LIME explanability
│
├── src/
│   └── setup_repo.py                   # Script para mover datos ProPublica
│
├── results/                          # Visualizaciones y reportes
│   ├── preprocessing/                   # EDA: distribuciones, outliers
│   ├── eda/                             # Análisis exploratorio
│   ├── fairness_general/                # Métricas fairness (general)
│   ├── fairness_violent/                # Métricas fairness (violento)
│   ├── final_analysis/                  # Comparativas finales
│   └── xai/                             # SHAP plots, importancias, LIME
│
├── compas-analysis-master/           # Referencia ProPublica (No en repositorio, asegurar descarga)
│   ├── Compas Analysis.ipynb
│   ├── compas-scores*.csv               # Datos crudos
│   └── README
│
├── requirements.txt                  # Dependencias Python
├── .gitignore                        # Reglas de exclusión Git
└── README.md                         # Este archivo
```

---

## Instalación

### Prerrequisitos

- **Python** 3.9+
- **Git**
- **Jupyter Notebook** o **JupyterLab**

### 1. Clonar el Repositorio

```bash
git clone https://github.com/yourusername/recidivism-compas.git
cd recidivism
```

### 2. Crear Entorno Virtual (Recomendado)

```bash
# Con venv
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# O con conda
conda create -n recidivism python=3.9
conda activate recidivism
```

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

**Dependencias principales:**
- `pandas`, `numpy` - Manipulación de datos
- `scikit-learn` - Modelos + pipelines
- `matplotlib`, `seaborn` - Visualizaciones
- `fairlearn` - Métricas y mitigación de fairness
- `shap` - Explicabilidad
- `jupyter` - Notebooks interactivos

### 4. Descargar Datos de ProPublica

```bash
# Ejecutar script de setup (descarga automáticamente + copia datos)
python src/setup_repo.py
```

**El script hace automáticamente:**
- Descarga el repositorio ProPublica si no existe (requiere `git` instalado)
- Copia CSVs crudos a `data/`
- Copia notebook de referencia a `notebooks/`

---

## Quick Start

### 2. Descargar Datos

```bash
python src/setup_repo.py  # Descarga automáticamente los datos ProPublica
```

### 3. Ejecutar el Pipeline Completo (En Orden)

```bash
# FASE 1: EDA de DATOS CRUDOS
jupyter notebook notebooks/01_eda.ipynb

# FASE 2: LIMPIEZA + EDA de DATOS LIMPIOS
jupyter notebook notebooks/02_preprocessing_eda
.ipynb

# FASE 3: VERIFICAR SESGOS EN COMPAS (sin entrenar modelos aún)
jupyter notebook notebooks/03_1_fairness_general.ipynb
jupyter notebook notebooks/03_2_fairness_violent.ipynb

# FASE 4: PREPARACIÓN PARA MODELADO
jupyter notebook notebooks/04_1_data_split.ipynb

# FASE 5: ENTRENAR MODELOS ALTERNATIVOS
jupyter notebook notebooks/04_2_models_train.ipynb

# FASE 6: EVALUAR MODELOS
jupyter notebook notebooks/04_3_evaluate.ipynb

# FASE 7: ANALIZAR FAIRNESS EN NUESTROS MODELOS + MITIGACIÓN
jupyter notebook notebooks/04_4_fairness_models.ipynb

# FASE 8: EXPLICABILIDAD (SHAP)
jupyter notebook notebooks/05_xai.ipynb
```

**Los notebooks se ejecutan en orden estricto** — cada uno depende de los outputs del anterior.

---

## 📊 Pipeline Completo de Análisis

```
FASE 1: EXPLORACIÓN INICIAL
┌─────────────────────────────────────────────────────────────────┐
│ RAW DATA (ProPublica COMPAS)                                    │
│ - compas-scores-two-years.csv (7,214 registros, SUCIO)         │
│ - compas-scores-two-years-violent.csv (4,020 registros)        │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│ 01_eda_cleaning.ipynb (EDA INICIAL DATOS CRUDOS)              │
│ ────────────────────────────────────────────                  │
│ • Explorar valores faltantes, tipos, rangos                    │
│ • Histogramas, correlaciones, distribuciones                   │
│ • Identificar problemas de calidad                             │
│ OUTPUTS: Visualizaciones EDA, reportes faltantes               │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
FASE 2: LIMPIEZA + EDA SOBRE DATOS LIMPIOS
┌─────────────────────────────────────────────────────────────────┐
│ 02_preprocessing_comparison.ipynb (LIMPIEZA + EDA)             │
│ ────────────────────────────────────────────────              │
│ • Drop: 28 columnas irrelevantes (IDs, fechas redundantes)    │
│ • Filtros ProPublica: días_arresto, scores válidos, etc       │
│ • Codificación: race, sex, age_cat, scores → numérico         │
│ • EDA sobre datos LIMPIOS: distribuciones, correlaciones      │
│ • Reporte: NaN detectados (pero NO imputados aún)             │
│ OUTPUTS: CSVs clean/encoded (6,172 general, 4,020 violento)   │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
FASE 3: VERIFICAR SESGOS EN COMPAS (ANTES de entrenar nuestros modelos)
         ┌────────────────────────────┬────────────────────────────┐
         ↓                            ↓
   ┌──────────────────────┐    ┌──────────────────────┐
   │ 03_1_fairness_general│    │03_2_fairness_violent │
   │ ────────────────────│    │ ───────────────────  │
   │ • Comparar COMPAS   │    │ • Paralelo a 03_1   │
   │   vs reincidencia   │    │ • Dataset violento  │
   │ • Métricas por raza │    │ • ¿Amplificado?     │
   │ OUTPUTS: Reports    │    │ OUTPUTS: Reports    │
   └──────────────────────┘    └──────────────────────┘
         ↓                            ↓
         └────────────────────────────┬────────────────────────────┘
                             ↓
FASE 4-8: MODELADO PROPIO + EVALUACIÓN + MITIGACIÓN
┌─────────────────────────────────────────────────────────────────┐
│ 04_1_data_split.ipynb (SPLIT ESTRATIFICADO)                   │
│ • 56% train (3,455), 24% val (1,482), 20% test (1,235)         │
│ OUTPUTS: Splits en .joblib                                      │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│ 04_2_models_train.ipynb (ENTRENAR SIN DATA LEAKAGE)            │
│ • Pipeline: Impute (X_train) → Scale (X_train) → Model        │
│ • LR (24 combos), RF (216 combos), 5-fold CV                   │
│ OUTPUTS: Pipelines entrenados                                   │
└────────────────────────────┬────────────────────────────────────┘
                             ↓
         ┌────────────────┬───────────────────────┐
         ↓                ↓                       ↓
   ┌──────────────┐  ┌──────────────────┐  ┌───────────┐
   │04_3_evaluate │  │04_4_fairness     │  │ 05_xai    │
   │Eval test set │  │Fairness + Mitiga │  │SHAP plots │
   └──────────────┘  └──────────────────┘  └───────────┘
```

---

### Notas por Notebook

**`01_eda_cleaning.ipynb`** — EDA inicial datos crudos
- Exploración de problemas de calidad
- Justifica necesidad de limpieza posterior

**`02_preprocessing_comparison.ipynb`** — Limpieza + EDA datos limpios
- Drop 28 columnas irrelevantes
- Filtros ProPublica (elimina ~15% registros)
- Codificación categórica
- EDA sobre datos limpios
- **Importante:** NaN reportados pero NO imputados (diferido al pipeline)

**`03_1_fairness_general.ipynb`** + **`03_2_fairness_violent.ipynb`** — Auditoría COMPAS
- Comparar COMPAS vs reincidencia real
- Identificar sesgos por raza/sexo/edad
- Comparativa general vs violento

**`04_1_data_split.ipynb`** — Split estratificado reproducible
- Mantiene `race` en cada split (crucial para fairness)
- 56/24/20 proporciones

**`04_2_models_train.ipynb`** — Entrenar sin data leakage
- Pipeline: Impute (X_train) → Scale (X_train) → Model
- GridSearchCV 5-fold CV con aislamiento automático

**`04_3_evaluate.ipynb`** — Evaluar en test aislado
- Métricas globales: accuracy, AUC-ROC, F1

**`04_4_fairness_models.ipynb`** — Fairness de nuestros modelos
- Análisis disparidades por raza/sexo/edad
- ThresholdOptimizer para mitigación
- Comparativa pre/post mitigación

**`05_xai.ipynb`** — Explicabilidad con SHAP
- Feature importance global + por raza
- Beeswarm, waterfall, dependence plots
- Análisis heterogéneo por grupo

---

## Prevención de Data Leakage

Este proyecto implementa **mejores prácticas** para evitar data leakage:

### El Problema Clásico

```python
# INCORRECTO (data leakage)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Fit en TODO X
X_train, X_test = train_test_split(X_scaled)  # Split después
# ↑ Test set información filtra a través de µ, σ
```

### Nuestra Solución

```python
# CORRECTO (aislado)
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier())
])

GridSearchCV(pipeline, cv=StratifiedKFold(5)).fit(X_train, y_train)
# ↑ Fit solo en X_train, dentro de cada fold
```

### Garantías por Fase

| Transformación | Fit sobre | Resultado |
|---|---|---|
| Drop columnas | Todo dataset | ✓ Mejora calidad |
| Filtros ProPublica | Todo dataset | ✓ Mapeos consistentes |
| **Imputación** | **X_train solo** | ✓ Parámetros aislados |
| **Escalado** | **X_train solo** | ✓ Test completamente limpio |
| Modelado | X_train + CV | ✓ Evaluación justa |

---

## Métricas de Fairness

### Equalized Odds Difference (EOD)

$$\text{EOD} = \max_{a,a'} \max(|\text{TPR}_a - \text{TPR}_{a'}|, |\text{FPR}_a - \text{FPR}_{a'}|)$$

- **Interpretación:** Diferencia máxima en tasas de error entre grupos
- **Ideal:** EOD → 0

### Demographic Parity Difference (DPD)

$$\text{DPD} = \max_{a,a'} |P(\hat{Y}=1|A=a) - P(\hat{Y}=1|A=a')|$$

- **Interpretación:** Diferencia en tasa de selección positiva
- **Ideal:** DPD → 0
- **Nuestro resultado:** Mitigado con ThresholdOptimizer

---

## Explicabilidad (SHAP)

### Importancia Agregada

```
1. priors_count       ████████████████████ (muy importante)
2. days_b_screening   ███████████ 
3. age_at_release     ██████████
4. juv_fel_count      █████
5. juv_misd_count     ████
```

### Hallazgos SHAP

- **`priors_count`** es el predictor dominante (consistente con literatura)
- Efectos heterogéneos por raza:
  - Afroamericanos: más penalizados por priors_count
  - Caucásicos: descuentos implícitos por edad

---

## Referencias

### Académicas
- **ProPublica COMPAS Analysis:** https://github.com/propublica/compas-analysis
- **Fairlearn Documentation:** https://fairlearn.org/
- **SHAP Documentation:** https://shap.readthedocs.io/

### Papers
- Dressel, J., & Farid, H. (2018). "The accuracy, fairness, and limits of predicting recidivism." *Science Advances*.
- Corbett-Davies, S., et al. (2016). "Algorithmic Decision Making and the Cost of Fairness." *KDD*.

### Dataset
- **COMPAS:** https://www.equivant.com/
- **Original Data:** https://github.com/propublica/compas-analysis

---

## Autores

- **María Mestre Sánchez** — mms254@alu.ua.es
- **Alejandro Operé Sirvent** — aos35@alu.ua.es
- **Celia Ribes Flor** — crf41@alu.ua.es

**Asignatura:** Aprendizaje Avanzado  
**Curso:** 2025/2026  
**Universidad:** Universidad de Alicante, Escuela Politécnica Superior

---

## Licencia

Este proyecto está bajo licencia **MIT**. Ver [LICENSE](LICENSE) para detalles.

---

## Preguntas Frecuentes

### ¿Por qué se difiere la imputación al pipeline?

Porque si se imputa antes del split, los estadísticos (mediana) se calculan sobre datos que incluyen el test set, contaminándolo. El pipeline garantiza que la imputación se ajuste **solo** sobre X_train en cada fold.

### ¿Qué es ThresholdOptimizer?

Técnica de Fairlearn que ajusta **diferentes umbrales de decisión** para cada grupo racial, minimizando diferencias en TPR y FPR mientras se mantiene rendimiento general.

### ¿Por qué Random Forest en lugar de solo Logistic Regression?

- LR: interpretable, baseline
- RF: captura no-linearidades, refleja disparidades más realistas
- Comparar ambos muestra si las disparidades son artefactos de la función de pérdida o inherentes a los datos

### ¿Debo usar estos modelos en producción?

**No sin mitigación.** Las disparidades documentadas hacen que ambos modelos sean potencialmente discriminatorios legalmente. Requieren auditoría continua y mitigación antes de despliegue judicial.

---

**Última actualización:** May 24, 2026  
**Versión:** 1.0.0
