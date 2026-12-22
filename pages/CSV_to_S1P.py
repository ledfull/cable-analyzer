from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from csv_to_s1p_converter import (
    calculate_s_parameters,
    make_s1p,
    parse_csv_bytes,
)

st.set_page_config(page_title="CSV → S1P", page_icon="📡", layout="wide")
st.title("📡 CSV → S1P")
st.caption("Преобразование частоты и импеданса R + jX в Touchstone S1P (S11)")

with st.sidebar:
    st.header("Параметры")
    z0 = st.number_input("Опорное сопротивление Z₀, Ом", min_value=0.1, value=50.0, step=1.0)
    input_unit = st.selectbox("Единицы частоты во входном CSV", ["Auto", "Hz", "kHz", "MHz", "GHz"])
    output_unit = st.selectbox("Единицы частоты в S1P", ["MHz", "GHz", "kHz", "Hz"])
    representation = st.radio(
        "Представление S11 в S1P",
        ["RI", "MA"],
        help="RI — действительная/мнимая части; MA — модуль/фаза в градусах.",
    )
    st.divider()
    st.caption("Используются только частота, R и X. Столбцы SWR, Ga и F/B не нужны.")

uploaded = st.file_uploader(
    "Загрузи CSV-файл",
    type=["csv", "txt"],
    help="Например: Freq(MHz),R(Ohm),jX(Ohm),SWR,Ga,F/B",
)

if uploaded is None:
    st.info("Загрузи CSV, чтобы рассчитать S11 и скачать готовый файл .s1p.")
    st.subheader("Пример входных данных")
    st.code(
        "Freq(MHz),R(Ohm),jX(Ohm),SWR(50.0Ohm),Ga(dBi),F/B(dB)\n"
        "140.0,32.38,-46.86,3.24,5.63,-0.34\n"
        "141.25,33.69,-39.49,2.72,5.85,-0.42\n"
        "142.5,36.64,-31.97,2.2,6.23,-0.75",
        language="csv",
    )
    st.stop()

try:
    raw_data = uploaded.getvalue()
    frame, detected_unit = parse_csv_bytes(raw_data, input_unit)
    results = calculate_s_parameters(frame, z0)
    s1p_text = make_s1p(
        frame, z0=z0, representation=representation,
        frequency_unit=output_unit, source_name=uploaded.name,
    )
except Exception as exc:
    st.error(f"Не удалось обработать файл: {exc}")
    st.stop()

swr_values = results["SWR"].tolist()
if any(value == float("inf") for value in swr_values):
    max_swr_text = "∞"
else:
    finite_swr = [value for value in swr_values if pd.notna(value)]
    max_swr_text = f"{max(finite_swr):.2f}" if finite_swr else "—"
min_s11_db = float(results["S11 |Γ| dB"].min())
min_s11_text = "−∞ dB" if min_s11_db == float("-inf") else f"{min_s11_db:.2f} dB"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Точек", f"{len(results)}")
m2.metric(
    "Диапазон",
    f'{results["Frequency (MHz)"].min():g}–{results["Frequency (MHz)"].max():g} МГц',
)
m3.metric("Минимальный |S11|", min_s11_text)
m4.metric("Максимальный КСВ", max_swr_text)

st.caption(f"Единица частоты во входном файле: **{detected_unit}**. Данные отсортированы по частоте.")
output_name = f"{Path(uploaded.name).stem or 'converted'}.s1p"
st.download_button(
    "⬇️ Скачать файл S1P",
    data=s1p_text.encode("ascii"),
    file_name=output_name,
    mime="application/octet-stream",
    type="primary",
)

tab_s11, tab_impedance, tab_file = st.tabs(["S11 и КСВ", "Импеданс", "Содержимое S1P"])
with tab_s11:
    left, right = st.columns(2)
    with left:
        st.markdown("**Модуль S11, dB**")
        st.line_chart(results.set_index("Frequency (MHz)")[["S11 |Γ| dB"]])
    with right:
        st.markdown("**КСВ относительно Z₀**")
        swr_plot = results[["Frequency (MHz)", "SWR"]].copy()
        swr_plot["SWR"] = swr_plot["SWR"].replace(float("inf"), pd.NA)
        st.line_chart(swr_plot.set_index("Frequency (MHz)"))
    st.dataframe(
        results[["Frequency (MHz)", "S11 real", "S11 imag", "S11 |Γ| dB", "S11 phase (deg)", "SWR"]],
        use_container_width=True, hide_index=True,
    )

with tab_impedance:
    st.markdown("**Импеданс Z = R + jX**")
    st.line_chart(results.set_index("Frequency (MHz)")[["R (Ohm)", "X (Ohm)"]])
    st.dataframe(frame, use_container_width=True, hide_index=True)

with tab_file:
    st.code(s1p_text, language="text")

with st.expander("Формула преобразования"):
    st.latex(r"Z = R + jX")
    st.latex(r"S_{11} = \Gamma = \frac{Z-Z_0}{Z+Z_0}")
    st.write(
        "S1P содержит частоту и комплексный коэффициент отражения одного порта. "
        "Усиление Ga и F/B не являются S-параметрами и в S1P не записываются."
    )
