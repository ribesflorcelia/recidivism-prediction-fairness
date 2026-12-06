"""
setup_repo.py - Configurar repositorio COMPAS Recidivism

Este script descarga automáticamente los datos crudos de ProPublica 
(compas-analysis-master/) y los copia hacia la carpeta data/ para que 
los notebooks puedan encontrarlos.

Uso:
    python src/setup_repo.py

Se ejecuta completamente automático (descarga + copia).
"""

from pathlib import Path
import shutil
import sys
import subprocess
from logging import getLogger, basicConfig, INFO

basicConfig(level=INFO, format='%(levelname)s: %(message)s')
log = getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / 'compas-analysis-master'
DATA_DIR = ROOT / 'data'
GITHUB_URL = 'https://github.com/propublica/compas-analysis.git'

# Archivos a copiar
CSV_FILES = [
    'compas-scores.csv',
    'compas-scores-raw.csv',
    'compas-scores-two-years.csv',
    'compas-scores-two-years-violent.csv',
]

NOTEBOOK_FILES = [
    'Compas Analysis.ipynb',
]

def clone_propublica():
    """Descargar repositorio ProPublica si no existe."""
    if SRC_DIR.exists():
        log.info(f'{SRC_DIR.name}/ ya existe, omitiendo descarga')
        return True
    
    log.info(f'Descargando repositorio ProPublica desde {GITHUB_URL}...')
    try:
        subprocess.run(
            ['git', 'clone', GITHUB_URL, str(SRC_DIR)],
            check=True,
            capture_output=True,
            text=True
        )
        log.info(f'✓ Repositorio clonado a {SRC_DIR}')
        return True
    except FileNotFoundError:
        log.error('ERROR: git no está instalado. Por favor instala git:')
        log.error('  Windows: https://git-scm.com/download/win')
        log.error('  Mac: brew install git')
        log.error('  Linux: sudo apt-get install git')
        return False
    except subprocess.CalledProcessError as e:
        log.error(f'ERROR al clonar repositorio: {e.stderr}')
        return False

def main():
    log.info(f'Setup repository: {ROOT}')
    
    # Descargar repositorio ProPublica si falta
    if not clone_propublica():
        sys.exit(1)
    
    # Crear carpeta data/
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log.info(f'Directorio {DATA_DIR} listo')
    
    # Copiar CSVs
    log.info('Copiando CSVs...')
    copied_count = 0
    for fname in CSV_FILES:
        src = SRC_DIR / fname
        if src.exists():
            dst = DATA_DIR / fname
            shutil.copy2(src, dst)
            log.info(f'  ✓ {fname}')
            copied_count += 1
        else:
            log.warning(f'  ✗ {fname} no encontrado')
    
    # Copiar notebooks de referencia
    log.info('Copiando notebooks de referencia...')
    for fname in NOTEBOOK_FILES:
        src = SRC_DIR / fname
        if src.exists():
            dst = ROOT / 'notebooks' / f'00_compas_analysis_reference.ipynb'
            shutil.copy2(src, dst)
            log.info(f'  ✓ {fname} → {dst.name}')
            copied_count += 1
        else:
            log.warning(f'  ✗ {fname} no encontrado')
    
    log.info(f'\n✓ Setup completado ({copied_count} archivos copiados)')
    log.info('Ahora puedes ejecutar: jupyter notebook notebooks/02_preprocessing_comparison.ipynb')

if __name__ == '__main__':
    main()
