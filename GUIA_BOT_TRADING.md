# 📖 Guía Completa - Bot de Trading Híbrido

## 🎯 Flujo Principal para Backtest

El flujo tiene **7 pasos** en el sidebar. Para hacer un backtest, sigue estos pasos en orden:

---

## Paso 1: Conectar a MetaTrader 5 (MT5)

**Ubicación:** Sidebar - Sección "🔌 Conexión MT5"

**Qué hacer:**
1. Abre MetaTrader 5 en tu computadora
2. Inicia sesión con tu cuenta
3. En la app, haz clic en **"🔌 CONECTAR A MT5"**

**Qué verifica:**
- Que MT5 esté abierto y logueado
- Obtiene tu balance y datos de cuenta

**Importante:** Si MT5 no está abierto, el resto no funcionará.

---

## Paso 2: Seleccionar Símbolo y Timeframe

**Ubicación:** Sidebar - Sección "Datos y símbolo"

**Qué hacer:**
1. En **"Símbolo"**, escribe el par que quieres operar:
   - `EURUSD` (Euro/Dólar)
   - `BTCUSD` (Bitcoin/Dólar)
   - `XAUUSD` (Oro/Dólar)
   - `USDJPY` (Dólar/Yen)

2. En **"Timeframe"**, selecciona:
   - `M5` (5 minutos) - Recomendado para scalping
   - `M15` (15 minutos)
   - `H1` (1 hora)

**Ejemplo:** EURUSD + M5

---

## Paso 3 (Opcional): Usar Presets

**Ubicación:** Debajo de los parámetros, expander **"🎛️ Presets rápidos"**

**Qué hace cada preset:**

| Preset | Descripción | Riesgo | Threshold |
|--------|-------------|--------|-----------|
| **Aggresivo** | Más operaciones, mayor riesgo | 0.45% | 0.44-0.51 |
| **Balanceado** | Equilibrio riesgo/beneficio | 0.35% | 0.46-0.53 |
| **Conservador** | Menos operaciones, menor riesgo | 0.25% | 0.48-0.55 |

**Cómo usar:**
1. Expande "🎛️ Presets rápidos"
2. Selecciona el preset según tu preferencia
3. Haz clic en **"Aplicar preset"**

---

## Paso 4: Configurar Parámetros (si no usas preset)

**Ubicación:** Varios sliders y checkboxes

**Parámetros importantes:**

| Parámetro | Qué hace | Rango típico |
|-----------|----------|--------------|
| **Nº barras históricas** | Cuántos datos históricos descargar | 50,000-100,000 |
| **ADX mínimo** | Fuerza mínima de tendencia | 14-22 |
| **Threshold ML** | Probabilidad mínima para operar | 0.44-0.54 |
| **Volatility ratio máx** | Volatilidad máxima permitida | 2.0-4.0 |
| **Risk per trade** | % de capital por operación | 0.25%-0.45% |

**Qué hacer:**
1. Mantén **"⚙️ Aplicar parámetros automáticos según mercado"** marcado (marcado por defecto)
2. Ajusta manualmente solo si sabes lo que haces

---

## Paso 5: Descargar Datos y Entrenar Modelo (ML)

**Ubicación:** Sección **"⚡ Pipeline Automático (1 click)"**

**Botón grande:** **"🚀 Ejecutar pipeline: Descargar + Features + Entrenar"**

**Qué hace este botón (automáticamente):**
1. ✅ Descarga datos históricos de MT5
2. ✅ Calcula features técnicos (RSI, MACD, Bollinger, etc.)
3. ✅ Entrena modelo de Machine Learning (LightGBM)
4. ✅ Valida con walk-forward analysis

**Tiempo estimado:** 2-5 minutos dependiendo de cuántos datos

**Qué buscar cuando termine:**
- Mensaje verde con "✅ Pipeline completado"
- Métricas de entrenamiento (AUC > 0.55 es bueno)

---

## Paso 6: Ejecutar Backtest

**Ubicación:** Sección **"🎯 Backtest Híbrido"**

**Botón:** **"Ejecutar backtest híbrido"**

**Qué hace:**
- Simula operaciones con los parámetros configurados
- Usa el modelo ML entrenado
- Aplica filtros técnicos y de sesión

**Tiempo estimado:** 1-3 minutos

---

## Paso 7: Ver Resultados

**Ubicación:** Debajo del botón de backtest

**Qué muestra:**
- 📊 Gráfico de precio + equity curve
- 📈 Métricas principales:
  - Net Profit (ganancia/pérdida total)
  - Profit Factor (> 1.0 es bueno)
  - Win Rate (% de operaciones ganadoras)
  - Max Drawdown (pérdida máxima)
- 📋 Tabla de operaciones realizadas
- 📁 Exportar a CSV si deseas

---

## 🔧 Resumen de Botones Importantes

| Botón | Ubicación | Para qué sirve |
|-------|-----------|----------------|
| **🔌 CONECTAR A MT5** | Sidebar | Conectar a MetaTrader 5 |
| **Aplicar preset** | 🎛️ Presets | Aplicar configuración predefinida |
| **♻️ Reset perfil activo** | Debajo de parámetros | Volver a valores por defecto |
| **🚀 Pipeline Automático** | Sección Pipeline | Descargar + Features + Entrenar |
| **Ejecutar backtest híbrido** | Sección Backtest | Correr simulación |
| **⚡ Optimizar parámetros** | Sección Optimización | Encontrar mejores parámetros |

---

## ⚠️ Problemas Comunes y Soluciones

### 1. "No se generó ninguna operación"
**Causas posibles:**
- Threshold muy alto (reduce a 0.46-0.48)
- ADX muy alto (reduce a 16-18)
- Filtro de sesión muy restrictivo

**Solución:** Usa el preset "Balanceado" primero

### 2. "MT5 NO CONECTADO"
**Solución:**
1. Abre MetaTrader 5
2. Inicia sesión
3. Haz clic en "CONECTAR A MT5" en la app

### 3. "No hay suficientes datos"
**Solución:** Aumenta "Nº barras históricas" a 80,000 o más

---

## 📋 Flujo Rápido (Recomendado para principiantes)

```
1. Conectar MT5
2. Elegir símbolo (EURUSD) y timeframe (M5)
3. Expander "🎛️ Presets rápidos"
4. Seleccionar "EURUSD M5 Scalping balanceado"
5. Hacer clic en "Aplicar preset"
6. Hacer clic en "🚀 Ejecutar pipeline: Descargar + Features + Entrenar"
7. Esperar a que termine (2-5 min)
8. Hacer clic en "Ejecutar backtest híbrido"
9. Ver resultados
```

---

## 🎯 Configuraciones Recomendadas por Símbolo

### EURUSD M5 (Forex)
- Preset: **Balanceado**
- Threshold: 0.46-0.53
- ADX mínimo: 18
- Risk: 0.35%

### BTCUSD M5 (Crypto)
- Preset: **Crypto balanceado**
- Threshold: 0.45-0.50
- ADX mínimo: 14
- Risk: 0.15%

### XAUUSD M5 (Oro)
- Preset: **Oro balanceado**
- Threshold: 0.48-0.52
- ADX mínimo: 20
- Risk: 0.20%
