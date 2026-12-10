"""Ejecuta los cuatro pasos A1-A4 en orden y muestra el resumen de cada uno.
Uso (desde cualquier carpeta):  python accion_fundamental/ejecutar_todo.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("paso_A1_ecuaciones_NED.py", "paso_A2_reconstruccion_LF_alpha.py",
               "paso_A3_covariancia_umbral.py", "paso_A4_campo_escalar.py"):
    print("=" * 72, "\n", script, "\n" + "=" * 72, flush=True)
    res = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE)
    if res.returncode != 0:
        sys.exit(f"{script} terminó con error {res.returncode}")
