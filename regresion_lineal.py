"""
=============================================================
MÓDULO DE REGRESIÓN LINEAL SIMPLE
Estadística II - Ing. Noemí Mejía J.
Problema: Tiempo en pantalla vs. Nivel de fatiga visual
=============================================================
Este módulo realiza todos los cálculos estadísticos necesarios
para el análisis de regresión lineal simple, siguiendo la
metodología del documento de referencia:

  1. Ecuación lineal de regresión (mínimos cuadrados)
  2. Coeficiente de correlación de Pearson (r)
  3. Coeficiente de determinación (R²)
  4. Prueba de hipótesis (H0: β1=0  vs  H1: β1≠0)
     - Error estándar S_yx
     - Estadístico t de prueba
     - t crítico (distribución t, gl = n-2, α = 0.05)
  5. Predicciones puntuales
  6. Tabla resumen de valores calculados
=============================================================
"""

import math
import json

# ─────────────────────────────────────────────
#  DATOS DEL PROBLEMA
# ─────────────────────────────────────────────
x_data = [5, 6, 8, 6, 4, 2, 10, 4, 10, 4,
           4, 8, 7, 2, 5, 6, 7, 5, 3, 3,
           9, 4, 4, 10, 8, 10, 5, 3, 2, 5,
           4, 4, 6, 8, 6, 2, 4, 4, 3]

y_data = [7, 5, 10, 5, 2, 3, 5, 2, 5, 2,
           6, 4, 5, 5, 4, 2, 4, 3, 4, 3,
           10, 7, 5, 10, 5, 7, 4, 2, 3, 3,
           7, 3, 6, 7, 6, 3, 4, 4, 5]


# ─────────────────────────────────────────────
#  FUNCIÓN AUXILIAR: t crítico (aproximación)
# ─────────────────────────────────────────────
def t_critico_aproximado(gl: int, alpha: float = 0.05) -> float:
    
    # Cuantil normal estándar z para alpha/2
    p = 1 - alpha / 2          # 0.975 para alpha=0.05
    # Aproximación de Beasley-Springer-Moro para la inversa normal
    a = [0, -3.969683028665376e+01,  2.209460984245205e+02,
         -2.759285104469687e+02,  1.383577518672690e+02,
         -3.066479806614716e+01,  2.506628277459239e+00]
    b = [0, -5.447609879822406e+01,  1.615858368580409e+02,
         -1.556989798598866e+02,  6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [0, -7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00,  2.938163982698783e+00]
    d = [0,  7.784695709041462e-03,  3.224671290700398e-01,
          2.445134137142996e+00,  3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        z = (((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / \
            ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6])*q / \
            (((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        z = -(((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) / \
             ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1)
    # Corrección de Cornish-Fisher z → t
    t = z + (z**3 + z) / (4*gl) + \
            (5*z**5 + 16*z**3 + 3*z) / (96*gl**2) + \
            (3*z**7 + 19*z**5 + 17*z**3 - 15*z) / (384*gl**3)
    return round(t, 4)


# ─────────────────────────────────────────────
#  PASO 1 – SUMAS NECESARIAS
# ─────────────────────────────────────────────
def calcular_sumas(x: list, y: list) -> dict:
    n = len(x)
    suma_x   = sum(x)
    suma_y   = sum(y)
    suma_xy  = sum(xi * yi for xi, yi in zip(x, y))
    suma_x2  = sum(xi**2 for xi in x)
    suma_y2  = sum(yi**2 for yi in y)
    x_bar    = suma_x / n
    y_bar    = suma_y / n
    return {
        "n"      : n,
        "suma_x" : suma_x,
        "suma_y" : suma_y,
        "suma_xy": suma_xy,
        "suma_x2": suma_x2,
        "suma_y2": suma_y2,
        "x_bar"  : round(x_bar, 6),
        "y_bar"  : round(y_bar, 6),
    }


# ─────────────────────────────────────────────
#  PASO 2 – SUMAS DE CUADRADOS CENTRADAS
# ─────────────────────────────────────────────
def calcular_sc(sumas: dict) -> dict:
    n, x_bar, y_bar = sumas["n"], sumas["x_bar"], sumas["y_bar"]
    SCxy = sumas["suma_xy"] - n * x_bar * y_bar
    SCx  = sumas["suma_x2"] - n * x_bar**2
    SCy  = sumas["suma_y2"] - n * y_bar**2
    return {
        "SCxy": round(SCxy, 6),
        "SCx" : round(SCx,  6),
        "SCy" : round(SCy,  6),
    }


# ─────────────────────────────────────────────
#  PASO 3 – COEFICIENTES DE REGRESIÓN
# ─────────────────────────────────────────────
def calcular_coeficientes(sumas: dict, sc: dict) -> dict:
    b1 = sc["SCxy"] / sc["SCx"]
    b0 = sumas["y_bar"] - b1 * sumas["x_bar"]
    return {
        "b0": round(b0, 6),
        "b1": round(b1, 6),
    }


# ─────────────────────────────────────────────
#  PASO 4 – CORRELACIÓN Y DETERMINACIÓN
# ─────────────────────────────────────────────
def calcular_correlacion(sc: dict) -> dict:
    r  = sc["SCxy"] / math.sqrt(sc["SCx"] * sc["SCy"])
    r2 = r**2
    return {
        "r" : round(r,  6),
        "r2": round(r2, 6),
    }


# ─────────────────────────────────────────────
#  PASO 5 – ERROR ESTÁNDAR
# ─────────────────────────────────────────────
def calcular_error_estandar(sumas: dict, coef: dict) -> dict:
    n    = sumas["n"]
    b0   = coef["b0"]
    b1   = coef["b1"]
    num  = sumas["suma_y2"] - b0 * sumas["suma_y"] - b1 * sumas["suma_xy"]
    Syx  = math.sqrt(abs(num) / (n - 2))
    return {"Syx": round(Syx, 6), "numerador_Syx": round(num, 6)}


# ─────────────────────────────────────────────
#  PASO 6 – ESTADÍSTICO DE PRUEBA t
# ─────────────────────────────────────────────
def calcular_estadistico_t(sumas: dict, sc: dict, error: dict) -> dict:
    n   = sumas["n"]
    gl  = n - 2
    Sb1 = error["Syx"] / math.sqrt(sumas["suma_x2"] - n * sumas["x_bar"]**2)
    t_calc  = coef_tmp["b1"] / Sb1  if "coef_tmp" in dir() else None
    return {
        "gl" : gl,
        "Sb1": round(Sb1, 6),
    }


# ─────────────────────────────────────────────
#  PREDICCIÓN
# ─────────────────────────────────────────────
def predecir(b0: float, b1: float, x_val: float) -> float:
    return round(b0 + b1 * x_val, 4)


# ─────────────────────────────────────────────
#  FUNCIÓN PRINCIPAL – ANÁLISIS COMPLETO
# ─────────────────────────────────────────────
def analisis_completo(x: list, y: list) -> dict:
    sumas = calcular_sumas(x, y)
    sc    = calcular_sc(sumas)
    coef  = calcular_coeficientes(sumas, sc)
    corr  = calcular_correlacion(sc)
    err   = calcular_error_estandar(sumas, coef)

    n   = sumas["n"]
    gl  = n - 2
    Sb1 = err["Syx"] / math.sqrt(sc["SCx"])
    t_calculado = round(coef["b1"] / Sb1, 4)
    t_tabla     = t_critico_aproximado(gl, alpha=0.05)

    # Decisión hipótesis
    rechaza_H0 = abs(t_calculado) > t_tabla

    # Interpretación r
    r_abs = abs(corr["r"])
    if r_abs >= 0.90:
        interpretacion_r = "Correlación muy fuerte"
    elif r_abs >= 0.85:
        interpretacion_r = "Correlación fuerte (umbral requerido ✓)"
    elif r_abs >= 0.70:
        interpretacion_r = "Correlación moderada"
    elif r_abs >= 0.50:
        interpretacion_r = "Correlación débil"
    else:
        interpretacion_r = "Correlación muy débil o nula"

    # Puntos para la recta (mínimo y máximo de x)
    x_min, x_max = min(x), max(x)
    y_linea = [
        {"x": x_min, "y": predecir(coef["b0"], coef["b1"], x_min)},
        {"x": x_max, "y": predecir(coef["b0"], coef["b1"], x_max)},
    ]

    # Residuales
    residuales = []
    for xi, yi in zip(x, y):
        y_hat = predecir(coef["b0"], coef["b1"], xi)
        residuales.append({
            "x": xi, "y": yi,
            "y_hat": y_hat,
            "residual": round(yi - y_hat, 4)
        })

    return {
        "datos": {"x": x, "y": y},
        "sumas": sumas,
        "sc"   : sc,
        "coef" : coef,
        "corr" : corr,
        "error": {**err, "Sb1": round(Sb1, 6)},
        "hipotesis": {
            "H0": "β₁ = 0 (no existe relación lineal)",
            "H1": "β₁ ≠ 0 (existe relación lineal significativa)",
            "alpha": 0.05,
            "gl": gl,
            "t_calculado": t_calculado,
            "t_tabla"    : t_tabla,
            "rechaza_H0" : rechaza_H0,
            "conclusion" : (
                f"Se RECHAZA H₀ (|t_calc| = {abs(t_calculado)} > t_tabla = {t_tabla}). "
                "Existe evidencia estadística suficiente para afirmar que hay relación "
                "lineal significativa entre las horas frente a pantalla y el nivel de fatiga visual."
            ) if rechaza_H0 else (
                f"No se puede rechazar H₀ (|t_calc| = {abs(t_calculado)} ≤ t_tabla = {t_tabla}). "
                "No hay evidencia estadística suficiente de relación lineal."
            ),
        },
        "interpretacion_r": interpretacion_r,
        "ecuacion": f"Ŷ = {coef['b0']} + {coef['b1']}·x",
        "y_linea_regresion": y_linea,
        "residuales": residuales,
        "predicciones_ejemplo": [
            {"x_val": v, "y_pred": predecir(coef["b0"], coef["b1"], v)}
            for v in [1, 3, 5, 7, 9, 11]
        ],
    }


# ─────────────────────────────────────────────
#  EJECUCIÓN Y SALIDA
# ─────────────────────────────────────────────
if __name__ == "__main__":
    resultado = analisis_completo(x_data, y_data)

    print("=" * 62)
    print("   REGRESIÓN LINEAL SIMPLE — Tiempo en pantalla vs Fatiga")
    print("=" * 62)

    s = resultado["sumas"]
    print(f"\n▌ DATOS BÁSICOS")
    print(f"  n           = {s['n']}")
    print(f"  Σx          = {s['suma_x']}")
    print(f"  Σy          = {s['suma_y']}")
    print(f"  Σxy         = {s['suma_xy']}")
    print(f"  Σx²         = {s['suma_x2']}")
    print(f"  Σy²         = {s['suma_y2']}")
    print(f"  x̄           = {s['x_bar']}")
    print(f"  ȳ           = {s['y_bar']}")

    sc = resultado["sc"]
    print(f"\n▌ SUMAS DE CUADRADOS CENTRADAS")
    print(f"  SCxy        = {sc['SCxy']}")
    print(f"  SCx         = {sc['SCx']}")
    print(f"  SCy         = {sc['SCy']}")

    c = resultado["coef"]
    print(f"\n▌ COEFICIENTES DE REGRESIÓN")
    print(f"  b₁          = {c['b1']}")
    print(f"  b₀          = {c['b0']}")
    print(f"  Ecuación    : {resultado['ecuacion']}")

    cr = resultado["corr"]
    print(f"\n▌ CORRELACIÓN Y DETERMINACIÓN")
    print(f"  r (Pearson) = {cr['r']}")
    print(f"  R²          = {cr['r2']}")
    print(f"  Interpretación: {resultado['interpretacion_r']}")

    e = resultado["error"]
    print(f"\n▌ ERROR ESTÁNDAR")
    print(f"  S_yx        = {e['Syx']}")
    print(f"  S_b1        = {e['Sb1']}")

    h = resultado["hipotesis"]
    print(f"\n▌ PRUEBA DE HIPÓTESIS (α = {h['alpha']})")
    print(f"  H₀: {h['H0']}")
    print(f"  H₁: {h['H1']}")
    print(f"  gl          = {h['gl']}")
    print(f"  t calculado = {h['t_calculado']}")
    print(f"  t tabla     = {h['t_tabla']}")
    print(f"  ¿Rechaza H₀?: {'SÍ' if h['rechaza_H0'] else 'NO'}")
    print(f"\n  CONCLUSIÓN: {h['conclusion']}")

    print(f"\n▌ PREDICCIONES DE EJEMPLO")
    for p in resultado["predicciones_ejemplo"]:
        print(f"  x = {p['x_val']:2d} horas  →  Ŷ = {p['y_pred']}")

    print("\n" + "=" * 62)
    print("  JSON completo guardado en: resultado_regresion.json")
    print("=" * 62)

    with open("/home/claude/resultado_regresion.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
