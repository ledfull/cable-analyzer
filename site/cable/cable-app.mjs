import {
  parseS1P,
  analyzeCableMeasurements,
  csvFromRows,
  C_LIGHT,
} from "./cable-core.mjs";

const $ = (id) => document.getElementById(id);
let latestResult = null;

const DETAIL_COLUMNS = [
  ["freq_MHz", "Частота, МГц"],
  ["Gamma_open_Re", "Re Γ (ХХ)"],
  ["Gamma_open_Im", "Im Γ (ХХ)"],
  ["Gamma_short_Re", "Re Γ (КЗ)"],
  ["Gamma_short_Im", "Im Γ (КЗ)"],
  ["dist_open_to_nearest_endpoint", "Расстояние Γ (ХХ) до ближайшей границы"],
  ["dist_short_to_nearest_endpoint", "Расстояние Γ (КЗ) до ближайшей границы"],
  ["open_outside_exclusion_zone", "ХХ вне зоны исключения"],
  ["short_outside_exclusion_zone", "КЗ вне зоны исключения"],
  ["both_measurements_outside_exclusion_zones", "Оба измерения вне зон исключения"],
  ["physical_Z0", "Z₀ физически допустимо"],
  ["selected_for_Z0_statistics", "Использовано в статистике Z₀"],
  ["Z_open_Re_Ohm", "Re Z (ХХ), Ом"],
  ["Z_open_Im_Ohm", "Im Z (ХХ), Ом"],
  ["Z_short_Re_Ohm", "Re Z (КЗ), Ом"],
  ["Z_short_Im_Ohm", "Im Z (КЗ), Ом"],
  ["Z0_Re_Ohm", "Re Z₀, Ом"],
  ["Z0_Im_Ohm", "Im Z₀, Ом"],
  ["Z0_abs_Ohm", "|Z₀|, Ом"],
];
const RESONANCE_COLUMNS = [
  ["termination", "Режим окончания"],
  ["order", "Порядок резонанса"],
  ["frequency_MHz", "Частота, МГц"],
  ["magnitude_Ohm", "|Z| в резонансе, Ом"],
  ["relative_magnitude", "Относительная амплитуда"],
  ["slope_Ohm_per_Hz", "Наклон, Ом/Гц"],
];

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}
function fmt(value, digits = 3) {
  return Number.isFinite(value)
    ? new Intl.NumberFormat("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
    : "—";
}
function fmtInt(value) { return Number.isFinite(value) ? new Intl.NumberFormat("ru-RU").format(value) : "—"; }
function pct(value, digits = 2) { return Number.isFinite(value) ? `${fmt(value, digits)} %` : "—"; }
function metricCard(name, value, foot = "") {
  return `<div class="metric"><div class="name">${escapeHtml(name)}</div><div class="value">${escapeHtml(value)}</div>${foot ? `<div class="foot">${escapeHtml(foot)}</div>` : ""}</div>`;
}
function qualityClass(quality) {
  if (quality === "ВЫСОКАЯ") return "high";
  if (quality === "УДОВЛЕТВОРИТЕЛЬНАЯ" || quality === "ОГРАНИЧЕННАЯ") return "mid";
  return "low";
}
function setQuality(id, quality) {
  const node = $(id);
  node.className = `quality ${qualityClass(quality)}`;
  node.textContent = `Надёжность: ${quality}`;
}
function formatTick(value, digits = 2) {
  if (!Number.isFinite(value)) return "";
  const abs = Math.abs(value);
  if (abs >= 10000 || (abs > 0 && abs < 0.001)) return value.toExponential(1).replace("e", "×10^");
  return Number(value.toFixed(digits)).toString();
}

function renderLineChart(container, xValues, datasets, xLabel, yLabel) {
  const width = 950;
  const height = 330;
  const margin = { left: 70, right: 24, top: 18, bottom: 52 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const valid = datasets.flatMap((series) => series.values.filter((value) => Number.isFinite(value)));
  if (!valid.length || !xValues.length) {
    container.innerHTML = '<div class="notice warning">Нет конечных значений для построения графика.</div>';
    return;
  }
  let minY = Math.min(...valid);
  let maxY = Math.max(...valid);
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const pad = (maxY - minY) * 0.08;
  minY -= pad;
  maxY += pad;
  const minX = Math.min(...xValues);
  const maxX = Math.max(...xValues);
  const x = (value) => margin.left + (value - minX) / (maxX - minX || 1) * plotW;
  const y = (value) => margin.top + (maxY - value) / (maxY - minY) * plotH;
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(`${yLabel} по ${xLabel}`)}">`;
  for (let i = 0; i <= 5; i += 1) {
    const yy = margin.top + plotH * i / 5;
    const value = maxY - (maxY - minY) * i / 5;
    svg += `<line x1="${margin.left}" y1="${yy}" x2="${width - margin.right}" y2="${yy}" stroke="#e8edf4"/>`;
    svg += `<text x="${margin.left - 10}" y="${yy + 4}" text-anchor="end" font-size="11" fill="#64748b">${escapeHtml(formatTick(value))}</text>`;
  }
  for (let i = 0; i <= 5; i += 1) {
    const xx = margin.left + plotW * i / 5;
    const value = minX + (maxX - minX) * i / 5;
    svg += `<line x1="${xx}" y1="${margin.top}" x2="${xx}" y2="${height - margin.bottom}" stroke="#f1f4f8"/>`;
    svg += `<text x="${xx}" y="${height - margin.bottom + 20}" text-anchor="middle" font-size="11" fill="#64748b">${escapeHtml(formatTick(value, 1))}</text>`;
  }
  svg += `<line x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height - margin.bottom}" stroke="#94a3b8"/>`;
  svg += `<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}" stroke="#94a3b8"/>`;
  datasets.forEach((series) => {
    let segment = [];
    const flush = () => {
      if (segment.length > 1) svg += `<polyline points="${segment.join(" ")}" fill="none" stroke="${series.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
      segment = [];
    };
    series.values.forEach((value, i) => {
      if (!Number.isFinite(value)) { flush(); return; }
      segment.push(`${x(xValues[i]).toFixed(2)},${y(value).toFixed(2)}`);
    });
    flush();
  });
  svg += `<text x="${margin.left + plotW / 2}" y="${height - 8}" text-anchor="middle" font-size="12" fill="#475569">${escapeHtml(xLabel)}</text>`;
  svg += `<text transform="translate(17 ${margin.top + plotH / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#475569">${escapeHtml(yLabel)}</text>`;
  svg += `</svg>`;
  container.innerHTML = svg;
}

function renderSmithChart(gamma, keepMask, radius, title, color) {
  const width = 390;
  const height = 365;
  const cx = 195;
  const cy = 177;
  const r = 145;
  const clipId = title.includes("Холостой") ? "clip-smith-open" : "clip-smith-short";
  const sx = (re) => cx + re * r;
  const sy = (im) => cy - im * r;
  let svg = `<div class="panel"><h3>${escapeHtml(title)}</h3><svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Диаграмма Смита: ${escapeHtml(title)}"><defs><clipPath id="${clipId}"><circle cx="${cx}" cy="${cy}" r="${r}"/></clipPath></defs>`;
  svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="#fbfdff" stroke="#64748b" stroke-width="1.5"/>`;
  svg += `<g clip-path="url(#${clipId})" stroke="#e2e8f0" fill="none" stroke-width="1">`;
  // Constant-resistance circles, normalized to the file's real reference impedance.
  for (const resistance of [0, 0.2, 0.5, 1, 2, 5]) {
    const center = resistance / (1 + resistance);
    const radiusCircle = 1 / (1 + resistance);
    svg += `<circle cx="${sx(center)}" cy="${cy}" r="${radiusCircle * r}"/>`;
  }
  // Constant-reactance circles (+jX and -jX).
  for (const reactance of [0.2, 0.5, 1, 2, 5]) {
    const circleRadius = 1 / Math.abs(reactance);
    for (const sign of [-1, 1]) {
      const centerY = 1 / (sign * reactance);
      svg += `<circle cx="${sx(1)}" cy="${sy(centerY)}" r="${circleRadius * r}"/>`;
    }
  }
  svg += `<line x1="${cx - r}" y1="${cy}" x2="${cx + r}" y2="${cy}" stroke="#94a3b8" stroke-width="1.1"/>`;
  svg += `</g>`;
  svg += `<g clip-path="url(#${clipId})" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="5 4" opacity=".8">`;
  svg += `<circle cx="${sx(1)}" cy="${cy}" r="${radius * r}"/><circle cx="${sx(-1)}" cy="${cy}" r="${radius * r}"/>`;
  svg += `</g>`;
  svg += `<g clip-path="url(#${clipId})">`;
  gamma.forEach((point, index) => {
    if (!Number.isFinite(point.re) || !Number.isFinite(point.im)) return;
    const px = sx(point.re);
    const py = sy(point.im);
    if (keepMask[index]) svg += `<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="2.15" fill="${color}" opacity=".78"/>`;
    else svg += `<path d="M ${px - 2.7} ${py - 2.7} L ${px + 2.7} ${py + 2.7} M ${px - 2.7} ${py + 2.7} L ${px + 2.7} ${py - 2.7}" stroke="#64748b" stroke-width="1.15" opacity=".78"/>`;
  });
  svg += `</g>`;
  svg += `<text x="${cx - r}" y="${cy + r + 19}" text-anchor="middle" font-size="11" fill="#64748b">−1</text><text x="${cx + r}" y="${cy + r + 19}" text-anchor="middle" font-size="11" fill="#64748b">+1</text>`;
  svg += `<text x="${cx}" y="${height - 8}" text-anchor="middle" font-size="11" fill="#64748b">Re(Γ) / Im(Γ) · δ = ${radius.toFixed(2)}</text>`;
  svg += `</svg><div class="legend"><span><i class="swatch" style="background:${color}"></i> Вне своей зоны</span><span><i class="swatch gray"></i> В зоне исключения</span><span>Пунктир — границы исключения</span></div></div>`;
  return svg;
}

function renderRegressionChart(container, fitOpen, fitShort) {
  const width = 950;
  const height = 330;
  const margin = { left: 70, right: 24, top: 18, bottom: 52 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;
  const allValues = [...fitOpen.resonances, ...fitShort.resonances, ...fitOpen.fitted, ...fitShort.fitted].filter(Number.isFinite).map((value) => value / 1e6);
  if (!allValues.length) { container.innerHTML = '<div class="notice warning">Резонансы не найдены.</div>'; return; }
  let minY = Math.min(...allValues); let maxY = Math.max(...allValues);
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const pad = (maxY - minY) * .08; minY -= pad; maxY += pad;
  const maxN = Math.max(1, fitOpen.n, fitShort.n);
  const x = (n) => margin.left + (n - 1) / Math.max(1, maxN - 1) * plotW;
  const y = (v) => margin.top + (maxY - v) / (maxY - minY) * plotH;
  let svg = `<svg class="chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Регрессия частоты резонанса по порядковому номеру">`;
  for (let i = 0; i <= 5; i += 1) {
    const yy = margin.top + plotH * i / 5; const val = maxY - (maxY - minY) * i / 5;
    svg += `<line x1="${margin.left}" y1="${yy}" x2="${width - margin.right}" y2="${yy}" stroke="#e8edf4"/><text x="${margin.left - 10}" y="${yy + 4}" text-anchor="end" font-size="11" fill="#64748b">${escapeHtml(formatTick(val, 2))}</text>`;
  }
  for (let i = 1; i <= maxN; i += 1) {
    if (maxN > 16 && i % Math.ceil(maxN / 12) !== 1 && i !== maxN) continue;
    const xx = x(i); svg += `<line x1="${xx}" y1="${margin.top}" x2="${xx}" y2="${height - margin.bottom}" stroke="#f1f4f8"/><text x="${xx}" y="${height - margin.bottom + 20}" text-anchor="middle" font-size="11" fill="#64748b">${i}</text>`;
  }
  svg += `<line x1="${margin.left}" y1="${height - margin.bottom}" x2="${width - margin.right}" y2="${height - margin.bottom}" stroke="#94a3b8"/><line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${height - margin.bottom}" stroke="#94a3b8"/>`;
  const addFit = (fit, color) => {
    if (fit.fitted.length > 1) {
      const points = fit.fitted.map((v, i) => `${x(i + 1)},${y(v / 1e6)}`).join(" ");
      svg += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2"/>`;
    }
    fit.resonances.forEach((v, i) => { svg += `<circle cx="${x(i + 1)}" cy="${y(v / 1e6)}" r="4.2" fill="${color}" stroke="#fff" stroke-width="1.2"/>`; });
  };
  addFit(fitOpen, "#2563eb"); addFit(fitShort, "#dc2626");
  svg += `<text x="${margin.left + plotW / 2}" y="${height - 8}" text-anchor="middle" font-size="12" fill="#475569">Порядковый номер найденного резонанса</text><text transform="translate(17 ${margin.top + plotH / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="#475569">Частота, МГц</text></svg>`;
  container.innerHTML = svg;
}

function renderTable(container, rows, columns, maxRows = Infinity) {
  if (!rows.length) { container.innerHTML = '<p class="small-note">Нет строк для отображения.</p>'; return; }
  const shown = rows.slice(0, maxRows);
  let html = '<div class="table-wrap"><table><thead><tr>';
  html += columns.map(([, label]) => `<th>${escapeHtml(label)}</th>`).join("");
  html += '</tr></thead><tbody>';
  for (const row of shown) {
    html += '<tr>' + columns.map(([key]) => {
      let value = row[key];
      if (typeof value === "boolean") value = value ? "Да" : "Нет";
      else if (typeof value === "number") value = Number.isFinite(value) ? (Math.abs(value) >= 1e4 ? value.toExponential(4) : fmt(value, 5)) : "—";
      return `<td>${escapeHtml(value)}</td>`;
    }).join("") + '</tr>';
  }
  html += '</tbody></table></div>';
  if (shown.length < rows.length) html += `<p class="small-note">Показаны первые ${fmtInt(shown.length)} из ${fmtInt(rows.length)} строк. Полная таблица доступна в CSV.</p>`;
  container.innerHTML = html;
}

function renderFitCard(label, fit) {
  const reasons = fit.reasons.length ? fit.reasons.join("; ") : "Все заданные проверки пройдены.";
  return `<div class="panel"><h3>${escapeHtml(label)}: ${fmtInt(fit.n)} резонансов</h3>
    <div class="stat-list">
      <span class="key">VF</span><span class="val">${fmt(fit.vf, 6)}</span>
      <span class="key">Шаг Δf</span><span class="val">${fmt(fit.deltaF / 1e6, 4)} МГц</span>
      <span class="key">R²</span><span class="val">${fmt(fit.r2, 8)}</span>
      <span class="key">Относительный остаток</span><span class="val">${pct(fit.rmsRelative * 100, 3)}</span>
      <span class="key">Макс. интервал / медианный</span><span class="val">${fmt(fit.maxGapRatio, 3)}</span>
      <span class="key">Оценка ошибки VF регрессии</span><span class="val">${fmt(fit.slopeErrorVf, 6)}</span>
    </div>
    <p class="chart-caption">${escapeHtml(reasons)}</p></div>`;
}


function renderResults(result) {
  const { metadata: meta, z0Stats: z, vfStats: v, fitOpen, fitShort } = result;
  $("results").hidden = false;
  $("input-metrics").innerHTML = [
    metricCard("Точек ХХ", fmtInt(meta.openPoints)),
    metricCard("Точек КЗ", fmtInt(meta.shortPoints)),
    metricCard("Опорное сопротивление ХХ", `${fmt(meta.openZref, 2)} Ом`),
    metricCard("Опорное сопротивление КЗ", `${fmt(meta.shortZref, 2)} Ом`),
  ].join("");
  $("grid-note").textContent = `ХХ: ${meta.openFMinMHz.toFixed(2)}–${meta.openFMaxMHz.toFixed(2)} МГц · КЗ: ${meta.shortFMinMHz.toFixed(2)}–${meta.shortFMaxMHz.toFixed(2)} МГц · общий диапазон: ${meta.fLowMHz.toFixed(2)}–${meta.fHighMHz.toFixed(2)} МГц · точек в расчёте: ${meta.usedPoints}. ${meta.gridNote}${meta.optionLineNote ? ` ${meta.optionLineNote}` : ""}`;

  setQuality("z0-quality", z.quality);
  $("z0-metrics").innerHTML = [
    metricCard("Медиана |Z₀|", `${fmt(z.medianAbs, 3)} Ом`),
    metricCard("Робастное σ", `${fmt(z.robustSigma, 3)} Ом`),
    metricCard("Относительный разброс CV", pct(z.robustCv, 2)),
    metricCard("Точек после фильтра", `${fmtInt(z.selectedCount)} / ${fmtInt(meta.usedPoints)}`, `${fmt(z.selectedFraction, 1)} %`),
  ].join("");
  $("z0-points-note").textContent = `Вне зон исключения: ХХ — ${z.smithOpenKeptCount}; КЗ — ${z.smithShortKeptCount}. Пар ХХ/КЗ одновременно вне зон: ${z.smithKeptCount}.`;

  setQuality("vf-quality", v.quality);
  $("vf-metrics").innerHTML = [
    metricCard("Итоговый VF", fmt(v.vf, 6)),
    metricCard("Расхождение ХХ и КЗ", pct(v.differencePct, 3)),
    metricCard("Фазовая скорость", Number.isFinite(v.vf) ? `${fmt(v.vf * C_LIGHT / 1e6, 3)} млн м/с` : "—"),
    metricCard("Оценка ошибки регрессии", fmt(v.fitError, 6)),
  ].join("");
  if (Number.isFinite(v.vf) && (v.vf < 0.66 || v.vf > 0.85)) {
    $("vf-warning").textContent = `VF = ${fmt(v.vf, 4)} выходит за ориентировочный типичный диапазон 0,66–0,85 для многих коаксиальных кабелей. Это не универсальный норматив; проверьте длину, частотный диапазон и идентификацию резонансов.`;
  } else $("vf-warning").textContent = "Ориентировочный диапазон 0,66–0,85 не является обязательным для всех конструкций кабеля.";

  $("termination-note").textContent = meta.terminationCorrectionEnabled
    ? `Для расчёта Z₀ учтены параметры дальних окончаний: ёмкость разомкнутого конца ${fmt(meta.openCapacitancePf, 3)} пФ и индуктивность перемычки КЗ ${fmt(meta.shortInductanceNh, 3)} нГн. Поправка применяется к Z₀; регрессия VF по резонансам отдельно не корректируется.`
    : "Паразитные параметры окончаний не заданы: разомкнутый конец и короткое замыкание моделируются как идеальные.";

  const selectedMask = result.smith.keepPair.map((keep, i) => keep && result.physicalMask[i]);
  renderLineChart($("z0-chart"), result.freqs.map((f) => f / 1e6), [
    { name: "Re(Z₀)", color: "#2563eb", values: result.z0.map((value, i) => selectedMask[i] ? value.re : Number.NaN) },
    { name: "Im(Z₀)", color: "#dc2626", values: result.z0.map((value, i) => selectedMask[i] ? value.im : Number.NaN) },
  ], "Частота, МГц", "Сопротивление, Ом");

  $("smith-charts").innerHTML =
    renderSmithChart(result.gammaOpen, result.smith.keepOpen, z.smithRadius, "Холостой ход (ХХ)", "#2563eb") +
    renderSmithChart(result.gammaShort, result.smith.keepShort, z.smithRadius, "Короткое замыкание (КЗ)", "#dc2626");

  renderRegressionChart($("vf-chart"), fitOpen, fitShort);
  $("vf-fit-cards").innerHTML = renderFitCard("ХХ", fitOpen) + renderFitCard("КЗ", fitShort);
  const rejected = [
    ...result.rejectedOpen.map((item) => ({ mode: "ХХ", ...item })),
    ...result.rejectedShort.map((item) => ({ mode: "КЗ", ...item })),
  ];
  if (!rejected.length) $("rejected-resonances").innerHTML = '<p class="small-note">Отклонённых кандидатов нет.</p>';
  else $("rejected-resonances").innerHTML = `<p class="small-note">Отклонено кандидатов: ${rejected.length}. «Отрицательный наклон» означает пересечение Im(Z) в направлении сверху вниз; «большое сопротивление» — превышение установленного относительного порога.</p>` +
    `<div class="table-wrap"><table><thead><tr><th>Режим</th><th>Частота, МГц</th><th>Причина</th></tr></thead><tbody>${rejected.map((item) => `<tr><td>${item.mode}</td><td>${fmt(item.frequency / 1e6, 6)}</td><td>${item.reason === "negative_slope" ? "Отрицательный наклон" : "Большое сопротивление"}</td></tr>`).join("")}</tbody></table></div>`;

  $("z0-criteria").innerHTML = Object.entries(z.conditions).map(([label, passed]) => `<li><span class="${passed ? "ok" : "no"}">${passed ? "✓" : "✕"}</span><span>${escapeHtml(label)}</span></li>`).join("");
  const diagnostics = [
    ["Радиус исключения δ", fmt(z.smithRadius, 2)],
    ["Точек в общем диапазоне", fmtInt(meta.usedPoints)],
    ["ХХ вне зон исключения", fmtInt(z.smithOpenKeptCount)],
    ["КЗ вне зон исключения", fmtInt(z.smithShortKeptCount)],
    ["Пар ХХ/КЗ вне зон", fmtInt(z.smithKeptCount)],
    ["Использовано в статистике Z₀", `${fmtInt(z.selectedCount)} (${fmt(z.selectedFraction, 1)} %)`],
    ["Физически допустимо после фильтра Смита", pct(z.physicalFractionAfterSmith, 2)],
    ["Медиана Im(Z₀)", `${fmt(z.medianIm, 4)} Ом`],
    ["Медиана |Im/Re|", pct(z.imMedianPct, 3)],
    ["90-й процентиль |Im/Re|", pct(z.imP90Pct, 3)],
    ["Разброс по частотным участкам", pct(z.bandSpreadPct, 3)],
    ["Медианы Re(Z₀) по участкам", z.bandMedians.map((value) => fmt(value, 3)).join("; ") || "—"],
  ];
  $("z0-diagnostics").innerHTML = diagnostics.map(([key, value]) => `<span class="key">${escapeHtml(key)}</span><span class="val">${escapeHtml(value)}</span>`).join("");

  renderTable($("resonance-table"), result.resonanceRows, RESONANCE_COLUMNS);
  renderTable($("detail-table"), result.detailRows, DETAIL_COLUMNS, 200);
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function readNumeric(id, label) {
  const input = $(id);
  const value = Number(input.value);
  if (input.value.trim() === "" || !Number.isFinite(value)) throw new Error(`Проверьте поле «${label}».`);
  return value;
}
function showError(message) {
  const box = $("error-box");
  box.textContent = message;
  box.style.display = "block";
}
function clearError() { $("error-box").style.display = "none"; $("error-box").textContent = ""; }

$("open-file").addEventListener("change", (event) => {
  $("open-file-name").textContent = event.target.files?.[0]?.name ?? "Файл ХХ не выбран";
});
$("short-file").addEventListener("change", (event) => {
  $("short-file-name").textContent = event.target.files?.[0]?.name ?? "Файл КЗ не выбран";
});

$("run-analysis").addEventListener("click", async () => {
  clearError();
  const button = $("run-analysis");
  const status = $("run-status");
  const openFile = $("open-file").files?.[0];
  const shortFile = $("short-file").files?.[0];
  try {
    if (!openFile || !shortFile) throw new Error("Загрузите оба файла: измерение ХХ и измерение КЗ.");
    if (openFile.size > 30 * 1024 * 1024 || shortFile.size > 30 * 1024 * 1024) throw new Error("Размер каждого S1P не должен превышать 30 МБ.");
    const options = {
      cableLength: readNumeric("cable-length", "Длина кабеля"),
      fMinMHz: readNumeric("f-min", "Начальная частота"),
      fMaxMHz: readNumeric("f-max", "Конечная частота"),
      smithRadius: readNumeric("smith-radius", "Радиус исключения"),
      openCapacitancePf: readNumeric("open-capacitance", "Ёмкость разомкнутого конца"),
      shortInductanceNh: readNumeric("short-inductance", "Индуктивность перемычки КЗ"),
    };
    if (options.cableLength <= 0) throw new Error("Длина кабеля должна быть положительной.");
    if (!(options.fMinMHz > 0 && options.fMaxMHz > options.fMinMHz)) throw new Error("Начальная частота должна быть положительной и меньше конечной.");
    if (!(options.smithRadius >= 0.05 && options.smithRadius <= 0.8)) throw new Error("Радиус исключения должен находиться в диапазоне от 0,05 до 0,80.");
    if (options.openCapacitancePf < 0 || options.shortInductanceNh < 0) throw new Error("Паразитные ёмкость и индуктивность не могут быть отрицательными.");

    button.disabled = true;
    status.textContent = "Чтение и анализ файлов…";
    const [openText, shortText] = await Promise.all([openFile.text(), shortFile.text()]);
    const open = parseS1P(openText, openFile.name);
    const short = parseS1P(shortText, shortFile.name);
    latestResult = analyzeCableMeasurements(open, short, options);
    renderResults(latestResult);
    status.textContent = "Расчёт завершён.";
  } catch (error) {
    latestResult = null;
    $("results").hidden = true;
    showError(error instanceof Error ? error.message : String(error));
    status.textContent = "Расчёт не выполнен.";
  } finally {
    button.disabled = false;
  }
});

$("clear-analysis").addEventListener("click", () => {
  latestResult = null;
  $("open-file").value = "";
  $("short-file").value = "";
  $("open-file-name").textContent = "Файл ХХ не выбран";
  $("short-file-name").textContent = "Файл КЗ не выбран";
  $("results").hidden = true;
  $("run-status").textContent = "Результаты очищены.";
  clearError();
});

function downloadCsv(filename, rows, columns) {
  if (!rows?.length) { showError("Нет данных для выгрузки."); return; }
  const mappedRows = rows.map((row) => Object.fromEntries(columns.map(([key, label]) => [label, row[key]])));
  const csv = csvFromRows(mappedRows, columns.map(([, label]) => label));
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("download-detail").addEventListener("click", () => downloadCsv("podrobnye_rezultaty_kabelya.csv", latestResult?.detailRows, DETAIL_COLUMNS));
$("download-resonances").addEventListener("click", () => downloadCsv("rezonansy_kabelya.csv", latestResult?.resonanceRows, RESONANCE_COLUMNS));
