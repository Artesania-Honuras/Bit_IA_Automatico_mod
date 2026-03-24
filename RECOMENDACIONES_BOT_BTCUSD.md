# 📋 RECOMENDACIONES PARA MEJORAR EL BOT DE TRADING BTCUSD

---

## 1. PROBLEMAS CRÍTICOS IDENTIFICADOS

### 1.1 Target del ML inadecuado para BTCUSD

**Ubicación actual en código**: Líneas 1737-1738 en `train_lightgbm()`

```python
# Código actual
horizon, thr, lr, n_est1, n_est2 = 3, 0.0005, 0.015, 600, 900  # M5
horizon, thr, lr, n_est1, n_est2 = 5, 0.0008, 0.02, 500, 700  # M15/M30
```

**Problema**: 
- El horizonte de predicción es muy corto (3-5 velas = 15-75 minutos)
- BTCUSD necesita más tiempo para desarrollar movimientos significativos
- El modelo captura solo micro-movimientos, no tendencias reales
- En M5, 3 velas = 15 minutos, insuficiente para capturar momentum

**Solución recomendada**:
- **Para M5**: Usar horizonte 8-12 velas (40-60 minutos)
- **Para M15**: Usar horizonte 5-8 velas (75-120 minutos)
- **Para M30/H1**: Usar horizonte 4-6 velas (2-6 horas)
- Además, implementar predicción de magnitud además de dirección

---

### 1.2 Filtros demasiado restrictivos para crypto

**Ubicación actual en código**: 
- Líneas 896-903: `min_adx` slider
- Líneas 904-911: `max_vol_ratio` slider
- Líneas 854-872: Filtros de sesión (London/NY)

**Problema**:
- **ADX mínimo de 18-22**: BTCUSD es naturalmente más volátil que forex. Un ADX de 18 en BTC es como 25 en forex. Muchas oportunidades válidas son descartadas.
- **Volatility ratio máximo de 3.2**: En BTC, la volatilidad puede subir a 5-8 en movimientos fuertes. Este filtro elimina operaciones durante los mejores movimientos.
- **Filtros de sesión (London/NY)**: Estos filtros están diseñados para forex. BTC opera 24/7 y tiene volatilidad constante. Filtrar por "sesión de Londres" no tiene sentido para crypto.

**Solución recomendada**:
| Parámetro | Valor Actual | Valor Recomendado BTCUSD |
|-----------|-------------|------------------------|
| min_adx | 18-22 | 12-15 |
| max_vol_ratio | 3.2 | 4.5-6.0 |
| session_filter_enabled | True | False |

---

### 1.3 Parámetros de riesgo inadecuados para BTC

**Ubicación actual en código**:
- Líneas 937-944: `risk_per_trade` slider (default 0.6%)
- Líneas 921-936: SL/TP basados en ATR

**Problema**:
- **Risk per trade 0.6%**: Para un activo tan volátil como BTC, esto es muy agresivo. Un par de operaciones perdedoras consecutivas pueden diezmar el capital.
- **SL 1.3 ATR**: En BTC, un ATR puede representar $200-400. Un SL de 1.3 ATR = $260-520. Demasiado grande para operaciones frecuentes.
- **TP 2.5 ATR**: Similar problema. Puede requerir movimientos de $500-1000 para alcanzar target.

**Solución recomendada**:
| Parámetro | Valor Actual | Valor Recomendado BTCUSD |
|-----------|-------------|------------------------|
| risk_per_trade | 0.6% | 0.2-0.35% |
| sl_atr_mult | 1.3 | 2.0-2.5 |
| tp_atr_mult | 2.5 | 4.0-5.0 |
| max_positions | 6 | 2-3 |

**Importante**: Reducir el número de posiciones máxima a 2-3 para BTC. Es mejor calidad que cantidad.

---

### 1.4 Sin protección contra drawdown

**Problema**:
- No hay stop de pérdida diario
- No hay limitación de operaciones perdedoras consecutivas
- No hay reducción de exposición tras rachas negativas
- El bot puede seguir operando y acumular pérdidas indefinidamente

**Solución recomendada**:

```python
# Implementar protecciones de drawdown

# 1. Stop diario máximo
MAX_DAILY_DRAWDOWN_PCT = 4.0  # 4% máximo por día
MAX_CONSECUTIVE_LOSSES = 3   # Detener tras 3 pérdidas consecutivas

# 2. Reducir riesgo tras rachas negativas
def adjust_risk_after_losses(consecutive_losses, base_risk):
    """Reduce el riesgo tras pérdidas consecutivas"""
    if consecutive_losses >= 2:
        return base_risk * 0.5  # Reducir 50%
    elif consecutive_losses >= 1:
        return base_risk * 0.75  # Reducir 25%
    return base_risk

# 3. Verificar antes de cada operación
def check_daily_limits(account_balance, daily_pnl_pct):
    """Verifica límites diarios"""
    if abs(daily_pnl_pct) >= MAX_DAILY_DRAWDOWN_PCT:
        return False, "Límite diario de drawdown alcanzado"
    return True, "OK"
```

---

### 1.5 El modelo solo predice dirección, no magnitud

**Ubicación actual en código**: Función `train_lightgbm()` y `evaluate_signal_quality()`

**Problema**:
- El ML solo dice "el precio subirá" o "el precio bajará"
- No predice qué tan lejos irá el precio
- Muchas operaciones "correctas en dirección" son perdedoras porque el precio se mueve pero no alcanza el TP
- El modelo no diferencia entre un movimiento de 0.1% y uno de 2%

**Solución recomendada**:

**Opción A - Modelo de regresión dual**:
```python
# Entrenar dos modelos:
# 1. Clasificación: direction (up/down)
# 2. Regresión: magnitude (expected % move)

# Luego filtrar: solo operar si 
# direction == UP AND magnitude > threshold
```

**Opción B - Features de momentum**:
```python
# Agregar features que capturen momentum
features.extend([
    "momentum_5",    # % change last 5 candles
    "momentum_10",   # % change last 10 candles  
    "momentum_ratio", # momentum_5 / momentum_10
    "atr_percent",   # ATR as % of price
    "volume_ratio",  # current volume / avg volume
])
```

**Opción C - Probabilidad compuesta**:
```python
# No solo probabilidad de dirección, 
# sino probabilidad de movimiento suficiente para alcanzar TP

# Calcular: ¿Cuál es la probabilidad de que el movimiento 
# sea mayor al R:R mínimo necesario?
required_move = sl_mult * atr_percent  # ej: 2.0 * 1.5% = 3%
```

---

### 1.6 Thresholds muy agresivos

**Ubicación actual en código**: Líneas 1005-1012, `ml_threshold` slider (default 0.52)

**Problema**:
- Threshold de 0.52 significa: "opera si hay 52% de probabilidad"
- Esto genera muchas señales en mercados laterales
- En BTC, que frecuentemente está en rango, esto causa spam de operaciones perdedoras
- Un threshold más alto = menos operaciones pero de mayor calidad

**Solución recomendada**:
| Escenario | Threshold LONG | Threshold SHORT |
|-----------|---------------|-----------------|
| Actual | 0.52 | 0.48 |
| Conservador | 0.60 | 0.40 |
| Muy conservador | 0.65 | 0.35 |
| Solo tendencias fuertes | 0.70 | 0.30 |

**Regla práctica**: 
- Threshold + Confianza mínima deben filtrar el 70-80% de las señales
- Es mejor perderse 10 buenas operaciones que tomar 1 mala

---

## 2. PROBLEMAS ESTRATÉGICOS

### 2.1 Timeframe inadecuado

**Problema actual**: El código está optimizado para forex M5, no para BTCUSD

BTCUSD tiene características distintas:
- Ruido de mercado muy alto en M5
- Falsos rompimientos frecuentes
- Movimientos rápidos que confunden al ML

**Solución recomendada**:

| Timeframe | Pros | Contras | Recomendación |
|-----------|------|---------|---------------|
| M1 | Más señales | Mucho ruido | ❌ No usar |
| M5 | Frecuente | Mucho ruido | ⚠️ Solo con filtros estrictos |
| **M15** | Balance | Medio ruido | ✅ **Recomendado** |
| **M30** | Menos ruido | Menos señales | ✅ **Recomendado** |
| H1 | Tendencias claras | Few signals | ✅ Ideal para swing |

**Cambio recomendado**: Usar M15 o M30 como mínimo para BTCUSD

---

### 2.2 Features inadecuados para crypto

**Ubicación actual en código**: Líneas 1753-1782, `base_cols` en `train_lightgbm()`

**Features actuales** (orientados a forex):
- RSI, EMA, MACD, Bollinger Bands, ADX
- Sesiones de mercado (London, NY)
- MA Crossovers

**Features faltantes para crypto**:
```python
# Features recomendados para BTC
crypto_features = [
    # Volatilidad
    "atr_percent",           # ATR como % del precio (más relevante que ATR absoluto)
    "daily_range_pct",       # Rango diario como %
    "volatility_5",          # Ya existe
    "volatility_20",         # Ya existe  
    "volatility_ratio",      # Ya existe
    
    # Momentum
    "momentum_3",            # Cambio últimos 3 velas
    "momentum_5",            # Cambio últimos 5 velas
    "momentum_10",           # Cambio últimos 10 velas
    
    # Volumen
    "volume_ma_ratio",       # Volumen actual / promedio
    "volume_trend",          # Tendencia de volumen
    
    # Estructura
    "higher_high",           # Precio haciendo máximos más altos
    "lower_low",             # Precio haciendo mínimos más bajos
    "breakout_signal",       # Señal de rompimiento
    
    # BTC específico (si hay datos)
    "btc_dominance",         # Dominance del mercado
    "funding_rate",          # Funding rate (si está disponible)
    
    # Eliminar para crypto
    # "is_london", "is_ny", "is_asian" - No aplican a crypto 24/7
]
```

---

### 2.3 Falta de filtro de régimen de mercado

**Problema**: El bot opera en todos los mercados, pero BTC tiene regímenes distintos:

1. **Tendencia alcista** - Operar a favor de la tendencia
2. **Tendencia bajista** - Operar en corto o evitar
3. **Mercado lateral/rango** - No operar o operar rangos
4. **Alta volatilidad** - Reducir exposición
5. **Baja volatilidad** - Esperar mejores oportunidades

**Solución recomendada**:

```python
def detect_market_regime(df):
    """Detecta el régimen actual del mercado"""
    # Calcular indicadores de régimen
    adx = df['adx'].iloc[-1]
    bb_width = df['bb_width'].iloc[-1]
    rsi = df['rsi'].iloc[-1]
    price = df['close'].iloc[-1]
    ma_50 = df['ma_50'].iloc[-1]
    ma_200 = df['ma_200'].iloc[-1]
    
    # Clasificar régimen
    if adx > 30:
        if price > ma_50 and price > ma_200:
            regime = "TREND_UP"
        elif price < ma_50 and price < ma_200:
            regime = "TREND_DOWN"
        else:
            regime = "TREND_WEAK"
    elif adx < 15 and bb_width < 0.015:
        regime = "RANGE"
    else:
        regime = "TRANSITION"
    
    return regime

# En la función de trading:
regime = detect_market_regime(df_row)

# Aplicar reglas por régimen
if regime == "RANGE":
    # No operar o solo scalping muy corto
    allow_trading = False
elif regime == "TREND_UP":
    # Solo largos
    allow_short = False
elif regime == "TREND_DOWN":
    # Solo cortos
    allow_long = False
```

---

## 3. MEJORAS EN LA LÓGICA DE TRADING

### 3.1 Sistema de confirmación múltiples

**Problema actual**: Solo usa EMA crossover + ML probability + confluencia técnica

**Mejora recomendada - Sistema de confirmación en capas**:

```
Capa 1: ML (obligatoria)
├── Probabilidad > threshold (0.58-0.65)
└── Confianza mínima (distancia de 0.5)

Capa 2: Tendencia (obligatoria)
├── Precio > EMA 50 (para largos)
└── Precio < EMA 50 (para cortos)

Capa 3: Momentum (al menos 2 de 3)
├── RSI en zona correcta (30-45 corto, 55-70 largo)
├── MACD histogram en dirección correcta
└── Estocástico no sobrecomprado/sobrevendido

Capa 4: Volatilidad (obligatoria)
├── ATR% > 0.8% (suficiente movimiento posible)
└── No en squeeze de Bollinger

Capa 5: Volumen (recomendado)
├── Volumen > promedio móvil
└── Creciente en dirección de la operación
```

---

### 3.2 Cálculo de lotaje mejorado

**Ubicación actual en código**: Líneas 6637-6641

```python
# Código actual
equity = st.session_state.get("account_balance", 10000.0)
risk_amount = equity * (risk_per_trade / 100.0)
sl_distance = sl
lot = risk_amount / (sl_distance * 10000)
lot = max(min(lot, 10.0), 0.01)
```

**Problemas**:
- No considera volatilidad actual
- No ajusta por número de posiciones abiertas
- No considera drawdown actual

**Mejora recomendada**:

```python
def calculate_smart_lot(account_balance, risk_pct, sl_distance_pips, 
                       volatility_factor=1.0, open_positions=0, 
                       consecutive_losses=0):
    """
    Calcula lotaje inteligente considerando múltiples factores
    """
    # Factor de reducción por posiciones abiertas
    position_factor = 1.0 - (open_positions * 0.15)  # Reducir 15% por posición
    
    # Factor de reducción por pérdidas consecutivas
    if consecutive_losses >= 2:
        loss_factor = 0.5
    elif consecutive_losses >= 1:
        loss_factor = 0.75
    else:
        loss_factor = 1.0
    
    # Factor de volatilidad (ATR actual vs histórico)
    # Si volatilidad muy alta, reducir riesgo
    if volatility_factor > 2.0:
        vol_factor = 0.7
    elif volatility_factor > 1.5:
        vol_factor = 0.85
    else:
        vol_factor = 1.0
    
    # Calcular lotaje final
    risk_amount = account_balance * risk_pct / 100
    risk_amount *= position_factor * loss_factor * vol_factor
    
    lot = risk_amount / (sl_distance_pips * 10)  # Asumiendo 10$/pip por lote estándar
    lot = max(min(lot, 0.5), 0.01)  # Máximo 0.5 lotes para crypto
    
    return lot
```

---

### 3.3 Gestión de posiciones mejorada

**Problema actual**: 
- SL/TP fijos
- Sin trailing stop
- Sin gestión de posición activa

**Mejoras recomendadas**:

```python
def manage_open_position(ticket, symbol, current_price, 
                        entry_price, position_type, atr, max_positions):
    """
    Gestiona posiciones abiertas con trailing stop dinámico
    """
    position = mt5.positions_get(ticket=ticket)[0]
    
    # Calcular ganancia en pips
    if position_type == "BUY":
        gain_pips = (current_price - entry_price) * 10000  # Para EURUSD
    else:
        gain_pips = (entry_price - current_price) * 10000
    
    # Trailing stop: mover SL cuando ganancia > 1.5*R
    target_gain = atr * 1.5
    current_sl_distance = abs(current_price - position.sl)
    
    if gain_pips > target_gain * 1.5:  # 2.25R ganado
        # Mover SL a BE + 0.5R
        new_sl = entry_price + (target_gain * 0.5 if position_type == "BUY" 
                                else -target_gain * 0.5)
        modify_position(ticket, sl=new_sl)
    
    # Si hay varias posiciones, cerrar parciales
    if max_positions >= 3:
        if gain_pips > target_gain * 2:
            # Cerrar 50% de la posición
            close_partial(ticket, volume=position.volume * 0.5)
```

---

## 4. RECOMENDACIONES DE CONFIGURACIÓN

### 4.1 Perfil optimizado para BTCUSD

Basado en el análisis, este sería el perfil recomendado:

```json
{
    "symbol": "BTCUSD",
    "timeframe": "M15",
    
    "risk": {
        "risk_per_trade": 0.30,
        "max_positions": 2,
        "max_daily_loss_pct": 4.0,
        "max_consecutive_losses": 3
    },
    
    "ml": {
        "threshold": 0.60,
        "short_threshold": 0.40,
        "ml_min_confidence": 0.06,
        "ml_invert_signal": false
    },
    
    "technical": {
        "min_adx": 14,
        "max_vol_ratio": 5.0,
        "bb_width_min": 0.002,
        "sl_atr_mult": 2.2,
        "tp_atr_mult": 4.5
    },
    
    "filters": {
        "session_filter_enabled": false,
        "confluence_min": 3,
        "use_adaptive_thresholds": true
    },
    
    "health": {
        "health_block_red": true,
        "auto_recovery_on_red": true,
        "pre_autocalibrate": true,
        "strict_autocalibration": true
    },
    
    "production": {
        "production_live_mode": true,
        "production_require_wf": true,
        "production_min_wf_pf": 1.15,
        "production_min_wf_folds": 3
    }
}
```

---

### 4.2 Parámetros por timeframe para BTCUSD

| Parámetro | M5 | M15 | M30 | H1 |
|-----------|-----|------|------|-----|
| horizon (ML) | 8 | 6 | 4 | 3 |
| min_adx | 12 | 14 | 16 | 18 |
| max_vol_ratio | 5.5 | 5.0 | 4.5 | 4.0 |
| sl_atr_mult | 2.0 | 2.2 | 2.5 | 3.0 |
| tp_atr_mult | 4.0 | 4.5 | 5.0 | 6.0 |
| threshold | 0.60 | 0.60 | 0.58 | 0.55 |
| risk_per_trade | 0.25% | 0.30% | 0.35% | 0.40% |
| min_confidence | 0.07 | 0.06 | 0.05 | 0.04 |
| confluence_min | 3 | 3 | 2 | 2 |
| max_positions | 2 | 2 | 2 | 3 |

---

## 5. MEJORAS EN EL ENTRENAMIENTO

### 5.1 Estrategia de validación mejorada

**Problema actual**: 
- Solo usa TimeSeriesSplit con 3-4 folds
- No considera la evolución del mercado en el tiempo
- Puede haber data leakage implícito

**Solución recomendada**:

```python
def robust_walk_forward_validation(X, y, df, n_splits=5, train_size_pct=0.6):
    """
    Walk-forward validation más robusto para crypto
    """
    results = []
    
    total_samples = len(X)
    train_size = int(total_samples * train_size_pct)
    
    for i in range(n_splits):
        # Train: todo antes del período de validación
        train_end = train_size + int((total_samples - train_size) * i / n_splits)
        val_start = train_end
        val_end = min(train_end + int((total_samples - train_size) / n_splits), 
                      total_samples)
        
        if val_end - val_start < 500:
            continue
            
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]
        X_val = X.iloc[val_start:val_end]
        y_val = y.iloc[val_start:val_end]
        
        # Entrenar modelo
        model = train_model(X_train, y_train)
        
        # Validar
        predictions = model.predict(X_val)
        metrics = calculate_metrics(y_val, predictions)
        
        # IMPORTANTE: El walk-forward debe ser en datos NO vistos
        # No reentrenar con datos de validación
        
        results.append({
            'train_period': f"{df.index[train_end]}",
            'val_period': f"{df.index[val_start]} to {df.index[val_end]}",
            **metrics
        })
    
    return pd.DataFrame(results)
```

---

### 5.2 Features de mayor calidad

**Problema**: Features actuales pueden no ser los más relevantes para BTC

**Solución - Feature Engineering**:

```python
def create_advanced_features(df):
    """Crea features más relevantes para crypto"""
    df = df.copy()
    
    # === Momentum Features ===
    for window in [3, 5, 10, 20]:
        df[f'momentum_{window}'] = df['close'].pct_change(window) * 100
    
    # Momentum rank (0-1, normalizado)
    df['momentum_rank'] = df['momentum_5'].rank(pct=True)
    
    # === Volatility Features ===
    df['atr_pct'] = (df['atr'] / df['close']) * 100  # ATR como %
    df['daily_range_pct'] = ((df['high'] - df['low']) / df['close']) * 100
    
    # === Volume Features ===
    df['volume_ma'] = df['volume'].rolling(20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma']
    
    # === Structure Features ===
    df['higher_high'] = (df['high'] > df['high'].shift(1)).astype(int)
    df['lower_low'] = (df['low'] < df['low'].shift(1)).astype(int)
    
    # === Trend Strength ===
    df['ema_9_21_diff'] = (df['ema_9'] - df['ema_21']) / df['close']
    df['ema_slope'] = df['ema_21'].pct_change(5)
    
    # === Regime Indicators ===
    df['adx_trend_strength'] = np.where(df['adx'] > 25, 'STRONG', 
                                        np.where(df['adx'] < 15, 'WEAK', 'MODERATE'))
    
    # === Eliminar features no relevantes para crypto ===
    # is_london, is_ny, is_asian no aplican
    
    return df
```

---

## 6. ESTRATEGIA DE RECUPERACIÓN

### 6.1 Plan de acción si el bot está en racha perdedora

1. **Detener inmediatamente** el trading en vivo
2. **No aumentar** el tamaño de posición para "recuperar"
3. **Análisis post-racha**:
   - ¿Cuántas operaciones? ¿Ganadoras/Perdedoras?
   - ¿Qué condiciones del mercado?
   - ¿Se respetaron todas las reglas?
4. **Ajustar parámetros**:
   - Subir threshold de 0.05 a 0.10
   - Reducir risk_per_trade a la mitad
   - Aumentar confluence_min
5. **Backtest** con nuevos parámetros
6. **Solo reanudar** si backtest muestra improvement

### 6.2 Checklist antes de iniciar trading en vivo

- [ ] AUC del modelo > 0.52
- [ ] CV AUC > 0.50
- [ ] Holdout trades > 100
- [ ] Balance L/S > 0.7
- [ ] PF en holdout > 1.1
- [ ] Health status = GREEN
- [ ] Walk-forward PF > 1.0 en al menos 3 folds
- [ ] Drawdown máximo en backtest < 15%

---

## 7. RESUMEN DE IMPLEMENTACIÓN PRIORITARIA

### Prioridad Alta (implementar inmediatamente):

1. ⭐ **Desactivar filtros de sesión** (London/NY) para BTC
2. ⭐ **Reducir risk_per_trade** a 0.25-0.35%
3. ⭐ **Aumentar threshold ML** a 0.60+
4. ⭐ **Cambiar timeframe** a M15 o M30
5. ⭐ **Agregar stop diario** de drawdown

### Prioridad Media (implementar en siguientes iteraciones):

6. ⭐ **Sistema de protección** contra rachas perdedoras
7. ⭐ **Reducir max_positions** a 2-3
8. ⭐ **Aumentar SL/TP** en múltiplos de ATR
9. ⭐ **Features de crypto** (momentum, volumen)
10. ⭐ **Filtro de régimen** de mercado

### Prioridad Baja (optimización avanzada):

11. Modelo de magnitud además de dirección
12. Trailing stop dinámico
13. Cierre parcial de posiciones
14. Aprendizaje continuo del modelo

---

## 8. NOTAS FINALES

### ¿Por qué el bot puede no estar funcionando?

1. **Sobreoptimización**: El modelo puede estar "memorizando" datos históricos en lugar de aprender patrones reales
2. **Distribución cambiante**: BTC es muy volátil, la distribución de datos cambia constantemente
3. **Falta de robustez**: Parámetros ajustados para condiciones específicas que ya no existen
4. **Fees y spread**: En crypto, el spread puede ser más alto y comer las ganancias
5. **Psicología del mercado**: El modelo no captura sentimiento/.news

### La mejor recomendación:

> **"Men es mejor que más"** - Menos operaciones, más selectivas, con menor riesgo, en timeframes más largos.

El objetivo no es operar constantemente, sino operar BIEN. Un 70% de acierto con operaciones pequeñas es mejor que 50% con operaciones grandes.

---

*Documento generado automáticamente - Fecha: 2026-03-15*
*Archivo de recomendaciones para Bot de Trading BTCUSD*
