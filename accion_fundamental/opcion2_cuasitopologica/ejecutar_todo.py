"""Ejecuta los pasos Q1-Q5 de la opción 2 (gravedad cuasi-topológica) en orden.
Uso (desde cualquier carpeta):  python accion_fundamental/opcion2_cuasitopologica/ejecutar_todo.py
Tarda alrededor de 1-2 minutos."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("paso_Q1_teoremas.py", "paso_Q2_familia_qt.py", "paso_Q3_comparacion.py", "paso_Q4_tablas_V2_con_QTAlpha.py", "paso_Q5_inflacion_escala_figuras.py"):
    print("=" * 72, "\n", script, "\n" + "=" * 72, flush=True)
    res = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE)
    if res.returncode != 0:
        sys.exit(f"{script} terminó con error {res.returncode}")
