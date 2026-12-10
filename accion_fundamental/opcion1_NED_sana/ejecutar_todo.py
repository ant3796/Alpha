"""Ejecuta los pasos S1-S3 de la opción 1 (NED sana) en orden.
Uso (desde cualquier carpeta):  python accion_fundamental/opcion1_NED_sana/ejecutar_todo.py
Tarda alrededor de 1 minuto."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for script in ("paso_S1_condicion_y_teoremas.py", "paso_S2_familia_sana.py", "paso_S3_comparacion_V2.py"):
    print("=" * 72, "\n", script, "\n" + "=" * 72, flush=True)
    res = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE)
    if res.returncode != 0:
        sys.exit(f"{script} terminó con error {res.returncode}")
