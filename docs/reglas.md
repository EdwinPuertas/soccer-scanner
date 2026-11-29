# Reglas y veredictos

1. **Selección**. p_modelo = 0.5·motor A + 0.5·motor B (`pick.blend_a`). Con cuotas 1X2, se calcula la probabilidad sin margen (normalización proporcional) y se elige el resultado con mayor ventaja p_modelo − p_sin_margen. Sin cuotas, se elige el resultado más probable.
2. **Puntaje**. Cada chequeo da una fracción de 0 a 1 que se multiplica por su peso. El puntaje es la suma de esos puntos sobre la suma de pesos, escalada a 0–100.
3. **Veredicto por umbral**: FUERTE ≥ 75, VALOR ≥ 60, NEUTRO ≥ 45 y EVITAR por debajo.
4. **Banderas**. Las de tipo `cap` limitan el veredicto (por ejemplo, a NEUTRO como máximo) y las de tipo `force` lo fijan. Una bandera `force` siempre manda sobre una `cap`.

| Bandera | Acción | Cuándo |
|---|---|---|
| MUESTRA_INSUFICIENTE | force EVITAR | algún equipo con menos de 6 partidos en el pool |
| MOTORES_EN_DESACUERDO | cap NEUTRO | favorito distinto entre A y B, o Δ > 15 pp en la selección |
| EDGE_SOSPECHOSO | cap NEUTRO | ventaja > 15 pp frente al mercado sin margen: casi siempre es información que el modelo no tiene (lesiones, alineaciones) |
| PARTIDO_SIN_CUOTA | cap NEUTRO | no hay cuota: no se puede medir la ventaja |

**Calendario** (`model/calendar.py`). Usa todos los cachés de todas las ligas. Mide las horas desde el partido anterior y hasta el siguiente en cualquier competición, y detecta otra competición a ±3 días. El viaje es una aproximación: visitante en copa continental, o regreso de un partido de visitante en copa continental hace 4 días o menos. No se usan coordenadas de las sedes.

**Estilo en el escenario del panel**. Es un supuesto ilustrativo y declarado: ofensivo multiplica λ propio por 1.10 y λ rival por 1.06; defensivo, por 0.90 y 0.92. No se estima con datos. La sede (neutral o invertida) sí usa los parámetros ajustados del motor B.
