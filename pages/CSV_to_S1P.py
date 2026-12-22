from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from csv_to_s1p_converter import (
    calculate_s_parameters,
    make_s1p,
    parse_csv_bytes,
)

st.set_page_config(page_title="Конвертер из .csv в .s1p", page_icon="📡", layout="wide")
st.title("📡 Конвертер из .csv в .s1p")
st.caption("Преобразование измеренных частоты и импеданса R + jX в однопортовый файл Touchstone S1P.")

with st.sidebar:
    st.header("Параметры")
    z0 = st.number_input("Опорное сопротивление Z₀, Ом", min_value=0.1, value=50.0, step=1.0)
    input_unit_label = st.selectbox("Единицы частоты во входном CSV", ["Автоматически", "Hz", "kHz", "MHz", "GHz"])
    input_unit = "Auto" if input_unit_label == "Автоматически" else input_unit_label
    output_unit = st.selectbox("Единицы частоты в S1P", ["MHz", "GHz", "kHz", "Hz"])
    representation = st.radio(
        "Представление S11 в S1P",
        ["RI", "MA"],
        help="RI — действительная и мнимая части S11; MA — модуль S11 и фаза в градусах.",
    )
    st.divider()
    st.caption("Используются только частота, R и X. Столбцы SWR, Ga и F/B не нужны.")

uploaded = st.file_uploader(
    "Загрузить исходный файл .csv",
    type=["csv", "txt"],
    help="Например: Freq(MHz),R(Ohm),jX(Ohm),SWR,Ga,F/B",
)

if uploaded is None:
    st.info("Загрузите файл .csv, чтобы рассчитать S11 и скачать готовый файл .s1p.")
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
min_s11_text = "−∞ dB" if min_s11_db == float("-inf") else f"{min_s11_db:.2f} дБ"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Точек", f"{len(results)}")
m2.metric(
    "Диапазон",
    f'{results["Frequency (MHz)"].min():g}–{results["Frequency (MHz)"].max():g} МГц',
)
m3.metric("Минимальный |S11|", min_s11_text)
m4.metric("Максимальный КСВ", max_swr_text)

st.caption(f"Единица частоты в исходном файле: **{detected_unit}**. Строки отсортированы по возрастанию частоты.")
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
    display_results = results.rename(columns={
        "Frequency (MHz)": "Частота, МГц",
        "S11 real": "Re(S11)",
        "S11 imag": "Im(S11)",
        "S11 |Γ| dB": "|S11|, дБ",
        "S11 phase (deg)": "Фаза S11, град",
        "SWR": "КСВ",
        "R (Ohm)": "Активное сопротивление R, Ом",
        "X (Ohm)": "Реактивное сопротивление X, Ом",
    })
    left, right = st.columns(2)
    with left:
        st.markdown("**Модуль коэффициента отражения |S11|, дБ**")
        st.line_chart(display_results.set_index("Частота, МГц")[["|S11|, дБ"]])
    with right:
        st.markdown("**Коэффициент стоячей волны относительно Z₀**")
        swr_plot = display_results[["Частота, МГц", "КСВ"]].copy()
        swr_plot["КСВ"] = swr_plot["КСВ"].replace(float("inf"), pd.NA)
        st.line_chart(swr_plot.set_index("Частота, МГц"))
    st.dataframe(
        display_results[["Частота, МГц", "Re(S11)", "Im(S11)", "|S11|, дБ", "Фаза S11, град", "КСВ"]],
        use_container_width=True, hide_index=True,
    )

with tab_impedance:
    st.markdown("**Входной импеданс Z = R + jX**")
    st.line_chart(display_results.set_index("Частота, МГц")[["Активное сопротивление R, Ом", "Реактивное сопротивление X, Ом"]])
    st.dataframe(frame.rename(columns={"Frequency (MHz)": "Частота, МГц", "R (Ohm)": "Активное сопротивление R, Ом", "X (Ohm)": "Реактивное сопротивление X, Ом"}), use_container_width=True, hide_index=True)

with tab_file:
    st.code(s1p_text, language="text")

with st.expander("Формула преобразования"):
    st.latex(r"Z = R + jX")
    st.latex(r"S_{11} = \Gamma = \frac{Z-Z_0}{Z+Z_0}")
    st.write(
        "S1P содержит частоту и комплексный коэффициент отражения одного порта. "
        "Усиление Ga и F/B не являются S-параметрами и в S1P не записываются."
    )
