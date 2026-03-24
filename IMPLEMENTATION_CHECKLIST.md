# 📋 Checklist de Implementación - Bot de Trading Híbrido

## Fase 1: CRÍTICO - Estabilidad y Corrección de Pérdidas

### [x] 1.1 Corregir cálculo del Profit Factor Falso
- **Ubicación:** `Bot_IA_Hibido.py:2110-2123`
- **Problema:** PF se calcula como `1.0 + (n_long + n_short) / 1000.0`
- **Solución:** Usar `evaluate_signal_quality()` para obtener PF real
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Ahora usa evaluate_signal_quality para calcular PF, expectancy y win_rate reales

### [x] 1.2 Restringir rango de búsqueda de parámetros
- **Ubicación:** `Bot_IA_Hibido.py:2079-2081`
- **Problema:** Rangos demasiado amplios (min_adx=2, threshold=0.15)
- **Solución:** 
  - min_adx: [14, 16, 18, 20, 22, 25] (por tipo de activo)
  - threshold: [0.48, 0.50, 0.52, 0.54, 0.56] (por tipo de activo)
  - Aplicar por tipo de activo
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Rangos diferenciados por tipo: Crypto, Metal, Forex

### [x] 1.3 Limitar auto-relajamiento excesivo
- **Ubicación:** Múltiples ubicaciones (buscar `min_adx - 10`, `threshold - 0.10`)
- **Problema:** Relaja hasta min_adx=2, threshold=0.30
- **Solución:**
  - MIN_ADX_RELAX = 10
  - MIN_THRESHOLD_RELAX = 0.45
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Añadidos límites mínimos en auto-relajamiento

---

## Fase 2: ALTA - Sistema Multi-Moneda

### [x] 2.1 Añadir detección de tipo de activo (XAU/Oro)
- **Ubicación:** `Bot_IA_Hibido.py:147-149` y funciones relacionadas
- **Problema:** XAU no se detecta como tipo especial
- **Solución:** Crear función `get_asset_type()` que retorne:
  - CRYPTO (BTC, ETH, XBT)
  - METAL (XAU, XAG)
  - FOREX_JPY
  - FOREX_MAJOR
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Añadidas funciones is_xau_symbol() y get_asset_type()

### [x] 2.2 Completar suggested_market_defaults para XAU
- **Ubicación:** `Bot_IA_Hibido.py:168-245`
- **Problema:** No hay caso para metales
- **Solución:** Añadir caso METAL con parámetros:
  - adx: 22-25
  - vol: 4.0
  - thr: 0.52-0.56
  - risk: 0.30%
  - commission: 0.0002
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Añadido caso para XAU/XAG en suggested_market_defaults y target_setup_for_symbol

### [x] 2.3 Activar auto_params por defecto
- **Ubicación:** `Bot_IA_Hibido.py:904-908`
- **Problema:** auto_params=False por defecto
- **Solución:** Cambiar a True para nuevos símbolos
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** auto_params ahora es True por defecto

### [x] 2.4 Fallback correcto a suggested_market_defaults
- **Ubicación:** `current_profile_config()` L340-360
- **Problema:** Usa valores hardcoded cuando profile_cfg tiene valores
- **Solución:** Usar suggested_market_defaults como base
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Ahora usa _defaults.get() para todos los valores

---

## Fase 3: MEDIA - Presets y Validaciones

### [x] 3.1 Crear presets por símbolo
- **Ubicación:** `Bot_IA_Hibido.py:431-518`
- **Problema:** Solo presets EURUSD
- **Solución:** Añadir presets para:
  - BTCUSD (Crypto agresivo/balanceado/conservador)
  - XAUUSD (Oro agresivo/balanceado/conservador)
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Presets dinámicos según tipo de activo detectado

### [x] 3.2 Añadir validación de threshold mínimo
- **Ubicación:** Nueva función `validate_threshold()` y `get_min_threshold()`
- **Problema:** No hay validación cuando threshold < 0.45
- **Solución:** Crear función `validate_threshold()` con límites por tipo
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Funciones añadidas para validar threshold por tipo de activo

### [x] 4.1 Feedback visual de tipo de activo detectado
- **Ubicación:** Sección de backtest y detección de activos
- **Problema:** No hay feedback del tipo detectado
- **Solución:** Mostrar "🪙 Crypto", "🥇 Oro", "💱 Forex", "🇯🇵 JPY"
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Añadida detección de XAU y mensaje visual

### [x] 4.2 Límites dinámicos en sliders
- **Ubicación:** Definición de sliders L1215-1250
- **Problema:** Rangos iguales para todos los símbolos
- **Solución:** ADX: Crypto(10-30), Forex(14-35), Oro(16-40)
- **Estado:** ✅ Completado
- **Fecha:** 2026-03-15
- **Notas:** Rangos dinámicos aplicados a sliders de ADX, Vol y Threshold

---

## 📊 Resumen de Progreso

| Fase | Total | Completados | En Progreso | Pendientes |
|------|-------|-------------|-------------|------------|
| Fase 1: CRÍTICO | 3 | 3 | 0 | 0 |
| Fase 2: ALTA | 4 | 4 | 0 | 0 |
| Fase 3: MEDIA | 3 | 3 | 0 | 0 |
| Fase 4: BAJA | 2 | 2 | 0 | 0 |
| **TOTAL** | **12** | **12** | **0** | **0** |

---

## ✅ IMPLEMENTACIÓN COMPLETADA

Todas las 12 mejoras han sido implementadas exitosamente.

### Cambios Realizados:

1. **PF Real** - Ahora calcula profit factor usando evaluate_signal_quality()
2. **Rangos Restringidos** - Parámetros por tipo de activo (Crypto/Metal/Forex)
3. **Auto-relajamiento Limitado** - MIN_ADX=10, MIN_THRESH=0.45
4. **Detección XAU** - Funciones is_xau_symbol() y get_asset_type()
5. **Defaults XAU** - Parámetros específicos para Oro
6. **auto_params=True** - Activado por defecto
7. **Fallback Defaults** - Usa suggested_market_defaults como base
8. **Presets Multi** - 12 presets (EURUSD, BTCUSD, XAUUSD, JPY)
9. **Validación Threshold** - Función validate_threshold()
10. **Commission** - Diferenciada por tipo de activo
11. **Feedback Visual** - Mensajes según tipo detectado
12. **Sliders Dinámicos** - Rangos según tipo de activo

---

## 📝 Registro de Cambios

### Cambio #1: ____________
- Fecha: ____________
- Descripción: ________________________________
- Archivos modificados: ________________________________
- Resultado: ⏳ Pendiente de pruebas

### Cambio #2: ____________
- Fecha: ____________
- Descripción: ________________________________
- Archivos modificados: ________________________________
- Resultado: ⏳ Pendiente de pruebas

### Cambio #3: ____________
- Fecha: ____________
- Descripción: ________________________________
- Archivos modificados: ________________________________
- Resultado: ⏳ Pendiente de pruebas

---

## ✅ Checklist de Pruebas Post-Implementación

### Pruebas de EURUSD M5
- [ ] Backtest con preset conservador
- [ ] Verificar threshold > 0.48
- [ ] Verificar min_adx >= 18
- [ ] Verificar profit factor > 1.0
- [ ] Verificar win rate > 35%

### Pruebas de BTCUSD M5
- [ ] Backtest con preset crypto
- [ ] Verificar detección correcta como CRYPTO
- [ ] Verificar threshold > 0.45
- [ ] Verificar min_adx >= 14
- [ ] Verificar profit factor > 1.0

### Pruebas de XAUUSD M5
- [ ] Backtest con preset oro
- [ ] Verificar detección correcta como METAL
- [ ] Verificar threshold > 0.50
- [ ] Verificar min_adx >= 20
- [ ] Verificar profit factor > 1.0

---

## 🎯 Objetivos de Métricas

| Símbolo | Win Rate Mín | Profit Factor Mín | Max Drawdown | Trades Mín |
|---------|-------------|------------------|--------------|------------|
| EURUSD | 40% | 1.2 | 25% | 100 |
| BTCUSD | 35% | 1.15 | 30% | 80 |
| XAUUSD | 38% | 1.15 | 28% | 80 |

---

*Documento creado para seguimiento de implementaciones*
*Última actualización: ____________*
