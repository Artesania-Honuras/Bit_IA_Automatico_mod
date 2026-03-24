# -------------------------
# REPORTE COMPLETO DE OPERACIONES EN VIVO
# Este c\u00f3digo se debe agregar al final del Bot_IA_Hibido.py
# -------------------------

# Agregar despu\u00e9s de la secci\u00f3n de trading en vivo (despu\u00e9s de la l\u00ednea 1702)

st.markdown("---")
st.header("\ud83d\udcca Reporte Completo de Operaciones en Vivo")

if (
    "live_trades_history" in st.session_state
    and len(st.session_state.live_trades_history) > 0
):
    trades_history = st.session_state.live_trades_history

    # Crear DataFrame del historial
    df_history = pd.DataFrame(trades_history)

    # Calcular estad\u00edsticas generales
    total_trades = len(df_history)
    open_trades = len(df_history[df_history["status"] == "OPEN"])
    closed_trades = len(df_history[df_history["status"] == "CLOSED"])

    # Estad\u00edsticas de operaciones cerradas
    if closed_trades > 0:
        df_closed = df_history[df_history["status"] == "CLOSED"].copy()
        total_pnl = df_closed["pnl"].sum()
        winning_trades = len(df_closed[df_closed["pnl"] > 0])
        losing_trades = len(df_closed[df_closed["pnl"] < 0])
        breakeven_trades = len(df_closed[df_closed["pnl"] == 0])
        win_rate = (winning_trades / closed_trades * 100) if closed_trades > 0 else 0

        avg_win = (
            df_closed[df_closed["pnl"] > 0]["pnl"].mean() if winning_trades > 0 else 0
        )
        avg_loss = (
            df_closed[df_closed["pnl"] < 0]["pnl"].mean() if losing_trades > 0 else 0
        )
        profit_factor = (
            abs(
                df_closed[df_closed["pnl"] > 0]["pnl"].sum()
                / df_closed[df_closed["pnl"] < 0]["pnl"].sum()
            )
            if losing_trades > 0 and df_closed[df_closed["pnl"] < 0]["pnl"].sum() != 0
            else 0
        )

        best_trade = df_closed["pnl"].max()
        worst_trade = df_closed["pnl"].min()
        avg_duration = df_closed["duration_minutes"].mean()

        # M\u00e9tricas principales en columnas
        st.subheader("\ud83d\udcca Estad\u00edsticas Generales")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric(
                "\ud83d\udcc8 Total Operaciones",
                total_trades,
                delta=f"{open_trades} abiertas",
            )
        with col2:
            pnl_color = (
                "\ud83d\udfe2"
                if total_pnl > 0
                else "\ud83d\udd34"
                if total_pnl < 0
                else "\u26aa"
            )
            st.metric(f"{pnl_color} P&L Total", f"${total_pnl:.2f}")
        with col3:
            win_color = (
                "\ud83d\udfe2"
                if win_rate >= 50
                else "\ud83d\udfe1"
                if win_rate >= 40
                else "\ud83d\udd34"
            )
            st.metric(
                f"{win_color} Win Rate",
                f"{win_rate:.1f}%",
                delta=f"{winning_trades}/{closed_trades}",
            )
        with col4:
            pf_color = (
                "\ud83d\udfe2"
                if profit_factor > 1.5
                else "\ud83d\udfe1"
                if profit_factor > 1.0
                else "\ud83d\udd34"
            )
            st.metric(f"{pf_color} Profit Factor", f"{profit_factor:.2f}")
        with col5:
            st.metric("\u23f1\ufe0f Duraci\u00f3n Promedio", f"{avg_duration:.1f} min")

        st.write("")
        col6, col7, col8, col9 = st.columns(4)

        with col6:
            st.metric("\ud83c\udfc6 Mejor Operaci\u00f3n", f"${best_trade:.2f}")
        with col7:
            st.metric("\ud83d\udcc9 Peor Operaci\u00f3n", f"${worst_trade:.2f}")
        with col8:
            st.metric("\ud83d\udcb9 Ganancia Promedio", f"${avg_win:.2f}")
        with col9:
            st.metric("\ud83d\udcb8 P\u00e9rdida Promedio", f"${avg_loss:.2f}")

        # An\u00e1lisis por direcci\u00f3n
        st.write("")
        st.subheader("\ud83c\udfaf An\u00e1lisis por Direcci\u00f3n")
        col_dir1, col_dir2 = st.columns(2)

        with col_dir1:
            long_trades = df_closed[df_closed["direction"] == "BUY"]
            if len(long_trades) > 0:
                long_pnl = long_trades["pnl"].sum()
                long_wins = len(long_trades[long_trades["pnl"] > 0])
                long_wr = long_wins / len(long_trades) * 100
                st.metric(
                    "\ud83d\udd3c LONG Trades",
                    f"{len(long_trades)} ops",
                    delta=f"${long_pnl:.2f} | WR: {long_wr:.1f}%",
                )
            else:
                st.metric("\ud83d\udd3c LONG Trades", "0 ops")

        with col_dir2:
            short_trades = df_closed[df_closed["direction"] == "SELL"]
            if len(short_trades) > 0:
                short_pnl = short_trades["pnl"].sum()
                short_wins = len(short_trades[short_trades["pnl"] > 0])
                short_wr = short_wins / len(short_trades) * 100
                st.metric(
                    "\ud83d\udd3d SHORT Trades",
                    f"{len(short_trades)} ops",
                    delta=f"${short_pnl:.2f} | WR: {short_wr:.1f}%",
                )
            else:
                st.metric("\ud83d\udd3d SHORT Trades", "0 ops")

        # An\u00e1lisis por raz\u00f3n de cierre
        st.write("")
        st.subheader("\ud83d\udd0d An\u00e1lisis por Raz\u00f3n de Cierre")
        close_reasons = df_closed["close_reason"].value_counts()
        col_reasons = st.columns(min(len(close_reasons), 4))
        for idx, (reason, count) in enumerate(close_reasons.items()):
            if idx < 4:
                with col_reasons[idx]:
                    reason_pnl = df_closed[df_closed["close_reason"] == reason][
                        "pnl"
                    ].sum()
                    reason_color = "\ud83d\udfe2" if reason_pnl > 0 else "\ud83d\udd34"
                    st.metric(
                        f"{reason_color} {reason.upper()}",
                        f"{count} ops",
                        delta=f"${reason_pnl:.2f}",
                    )

        # An\u00e1lisis por Threshold ML
        st.write("")
        st.subheader("\ud83e\udd16 An\u00e1lisis por Threshold ML")
        df_closed["threshold_pct"] = (df_closed["threshold_ml"] * 100).astype(int)
        threshold_groups = (
            df_closed.groupby("threshold_pct")
            .agg(
                {
                    "ticket": "count",
                    "pnl": ["sum", "mean"],
                }
            )
            .round(2)
        )
        threshold_groups.columns = ["Operaciones", "P&L Total", "P&L Promedio"]
        st.dataframe(threshold_groups, use_container_width=True)

        # An\u00e1lisis por s\u00edmbolo
        st.write("")
        st.subheader("\ud83d\udcb1 An\u00e1lisis por S\u00edmbolo")
        symbol_groups = (
            df_closed.groupby("symbol")
            .agg(
                {
                    "ticket": "count",
                    "pnl": ["sum", "mean"],
                    "duration_minutes": "mean",
                }
            )
            .round(2)
        )
        symbol_groups.columns = [
            "Operaciones",
            "P&L Total",
            "P&L Promedio",
            "Duraci\u00f3n Avg (min)",
        ]
        st.dataframe(symbol_groups, use_container_width=True)

        # Gr\u00e1fico de curva de equity
        st.write("")
        st.subheader("\ud83d\udcc8 Curva de Equity")
        df_closed_sorted = df_closed.sort_values("datetime_close")
        df_closed_sorted["cumulative_pnl"] = df_closed_sorted["pnl"].cumsum()

        fig_equity = go.Figure()
        fig_equity.add_trace(
            go.Scatter(
                x=df_closed_sorted["datetime_close"],
                y=df_closed_sorted["cumulative_pnl"],
                mode="lines+markers",
                name="Equity",
                line=dict(color="green" if total_pnl > 0 else "red", width=2),
                marker=dict(size=6),
            )
        )
        fig_equity.update_layout(
            title="Curva de Equity Acumulada",
            xaxis_title="Fecha/Hora",
            yaxis_title="P&L Acumulado ($)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_equity, use_container_width=True)

        # Distribuci\u00f3n de P&L
        st.write("")
        st.subheader("\ud83d\udcca Distribuci\u00f3n de P&L")
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=df_closed["pnl"], nbinsx=30, name="P&L", marker_color="lightblue"
            )
        )
        fig_hist.update_layout(
            title="Distribuci\u00f3n de Ganancias y P\u00e9rdidas",
            xaxis_title="P&L ($)",
            yaxis_title="Frecuencia",
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # Tabla detallada de todas las operaciones
    st.write("")
    st.subheader("\ud83d\udcdd Detalle de Todas las Operaciones")

    # Formatear DataFrame para visualizaci\u00f3n
    df_display = df_history.copy()
    if "pnl" in df_display.columns:
        df_display["pnl"] = df_display["pnl"].apply(
            lambda x: f"${x:.2f}" if pd.notna(x) else "-"
        )
    if "pnl_pct" in df_display.columns:
        df_display["pnl_pct"] = df_display["pnl_pct"].apply(
            lambda x: f"{x:.2f}%" if pd.notna(x) else "-"
        )
    if "threshold_ml" in df_display.columns:
        df_display["threshold_ml"] = df_display["threshold_ml"].apply(
            lambda x: f"{x:.2%}" if pd.notna(x) else "-"
        )
    if "duration_minutes" in df_display.columns:
        df_display["duration_minutes"] = df_display["duration_minutes"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "-"
        )
    if "entry_price" in df_display.columns:
        df_display["entry_price"] = df_display["entry_price"].apply(
            lambda x: f"{x:.5f}" if pd.notna(x) else "-"
        )
    if "exit_price" in df_display.columns:
        df_display["exit_price"] = df_display["exit_price"].apply(
            lambda x: f"{x:.5f}" if pd.notna(x) else "-"
        )
    if "sl" in df_display.columns:
        df_display["sl"] = df_display["sl"].apply(
            lambda x: f"{x:.5f}" if pd.notna(x) else "-"
        )
    if "tp" in df_display.columns:
        df_display["tp"] = df_display["tp"].apply(
            lambda x: f"{x:.5f}" if pd.notna(x) else "-"
        )
    if "spread" in df_display.columns:
        df_display["spread"] = df_display["spread"].apply(
            lambda x: f"{x:.5f}" if pd.notna(x) else "-"
        )
    if "volume" in df_display.columns:
        df_display["volume"] = df_display["volume"].apply(
            lambda x: f"{x:.2f}" if pd.notna(x) else "-"
        )

    st.dataframe(df_display, use_container_width=True, height=400)

    # Botones de descarga
    st.write("")
    st.subheader("\u2b07\ufe0f Descargar Reporte")

    col_download1, col_download2 = st.columns(2)

    with col_download1:
        # CSV completo con todas las operaciones
        csv_data = df_history.to_csv(index=False).encode("utf-8")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="\ud83d\udcc4 Descargar Reporte Completo (CSV)",
            data=csv_data,
            file_name=f"live_trades_report_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_download2:
        # Estad\u00edsticas resumidas
        if closed_trades > 0:
            stats_data = {
                "Metrica": [
                    "Total Operaciones",
                    "Operaciones Cerradas",
                    "Operaciones Abiertas",
                    "P&L Total",
                    "Win Rate",
                    "Profit Factor",
                    "Ganadores",
                    "Perdedores",
                    "Breakeven",
                    "Mejor Operaci\u00f3n",
                    "Peor Operaci\u00f3n",
                    "Ganancia Promedio",
                    "P\u00e9rdida Promedio",
                    "Duraci\u00f3n Promedio (min)",
                ],
                "Valor": [
                    total_trades,
                    closed_trades,
                    open_trades,
                    f"${total_pnl:.2f}",
                    f"{win_rate:.2f}%",
                    f"{profit_factor:.2f}",
                    winning_trades,
                    losing_trades,
                    breakeven_trades,
                    f"${best_trade:.2f}",
                    f"${worst_trade:.2f}",
                    f"${avg_win:.2f}",
                    f"${avg_loss:.2f}",
                    f"{avg_duration:.1f}",
                ],
            }
            df_stats = pd.DataFrame(stats_data)
            stats_csv = df_stats.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="\ud83d\udcca Descargar Estad\u00edsticas (CSV)",
                data=stats_csv,
                file_name=f"live_trades_statistics_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # Guardar autom\u00e1ticamente en exports/
    export_dir = Path("exports")
    export_dir.mkdir(exist_ok=True)

    if st.button("\ud83d\udcbe Guardar Reporte en exports/", use_container_width=True):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = export_dir / f"live_trades_report_{timestamp}.csv"
        df_history.to_csv(report_file, index=False)

        if closed_trades > 0:
            stats_file = export_dir / f"live_trades_statistics_{timestamp}.csv"
            df_stats.to_csv(stats_file, index=False)
            st.success(
                f"\u2705 Reporte guardado: {report_file.name} y {stats_file.name}"
            )
        else:
            st.success(f"\u2705 Reporte guardado: {report_file.name}")

    # Bot\u00f3n para limpiar historial
    st.write("")
    if st.button(
        "\ud83d\uddd1\ufe0f Limpiar Historial de Operaciones", type="secondary"
    ):
        if st.session_state.get("confirm_clear", False):
            st.session_state.live_trades_history = []
            st.session_state.confirm_clear = False
            st.success("\u2705 Historial limpiado")
            st.rerun()
        else:
            st.session_state.confirm_clear = True
            st.warning("\u26a0\ufe0f Haz clic nuevamente para confirmar")

else:
    st.info(
        "\u2139\ufe0f No hay operaciones en el historial a\u00fan. Ejecuta el bot en vivo para comenzar a registrar operaciones."
    )
    st.write("""
    **El sistema registrar\u00e1 autom\u00e1ticamente:**
    - \u2705 Ticket de operaci\u00f3n
    - \u2705 Fecha y hora de apertura/cierre
    - \u2705 S\u00edmbolo y direcci\u00f3n (BUY/SELL)
    - \u2705 Volumen y precios (entrada, salida, SL, TP)
    - \u2705 Threshold ML utilizado
    - \u2705 P&L en d\u00f3lares y porcentaje
    - \u2705 Duraci\u00f3n de la operaci\u00f3n
    - \u2705 Raz\u00f3n de cierre (manual, SL, TP, etc.)
    - \u2705 Estad\u00edsticas completas y gr\u00e1ficos
    """)
