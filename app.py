from __future__ import annotations

import streamlit as st

# Единая русскоязычная навигация приложения.
# Основная страница остаётся в cable_calculator_page.py,
# а Streamlit Cloud по-прежнему запускает app.py.
pages = [
    st.Page(
        "cable_calculator_page.py",
        title="Расчёт волнового сопротивления и коэффициента укорочения кабеля",
        icon="📡",
        default=True,
    ),
    st.Page(
        "pages/CSV_to_S1P.py",
        title="Конвертер из .csv в .s1p",
        icon="🔄",
    ),
]

selected_page = st.navigation(pages, position="sidebar")
selected_page.run()
