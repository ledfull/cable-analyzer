/*
 * Browser-side cable analyzer core.
 * Numerical routines mirror cable_model.py and cable_calculator_page.py.
 * No dependencies; also importable from Node.js for regression tests.
 */

export const C_LIGHT = 299_792_458;
export const DEFAULTS = Object.freeze({
  cableLength: 0.92,
  fMinMHz: 150,
  fMaxMHz: 1500,
  smithRadius: 0.35,
  openCapacitancePf: 0,
  shortInductanceNh: 0,
});

export const LIMITS = Object.freeze({
  vfMin: 0.40,
  vfMax: 1.00,
  vfTypicalMin: 0.66,
  vfTypicalMax: 0.85,
  resonanceZ0Fraction: 0.50,
  minResonances: 4,
  minR2: 0.995,
  maxRelativeResidual: 0.02,
  maxGapRatio: 1.50,
  defaultSmithRadius: 0.35,
});

const C = (re = 0, im = 0) => ({ re, im });
const cAdd = (a, b) => C(a.re + b.re, a.im + b.im);
const cSub = (a, b) => C(a.re - b.re, a.im - b.im);
const cMul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const cAbs = (a) => Math.hypot(a.re, a.im);
const cFinite = (a) => Number.isFinite(a.re) && Number.isFinite(a.im);
function cDiv(a, b) {
  const den = b.re * b.re + b.im * b.im;
  if (!Number.isFinite(den) || den === 0) return C(Number.NaN, Number.NaN);
  return C((a.re * b.re + a.im * b.im) / den, (a.im * b.re - a.re * b.im) / den);
}
function cScale(a, scalar) { return C(a.re * scalar, a.im * scalar); }
function cSqrt(z) {
  if (!cFinite(z)) return C(Number.NaN, Number.NaN);
  const magnitude = cAbs(z);
  const re = Math.sqrt(Math.max(0, (magnitude + z.re) / 2));
  let im = Math.sqrt(Math.max(0, (magnitude - z.re) / 2));
  if (z.im < 0) im = -im;
  return C(re, im);
}

function parseNumericToken(token, context) {
  const normalized = token.replace(/[dD]/g, "E");
  const value = Number(normalized);
  if (!Number.isFinite(value)) throw new Error(`Некорректное числовое значение в S1P (${context}): «${token}».`);
  return value;
}

/** Parse a Touchstone v1/v2 one-port S-parameter file (.s1p). */
export function parseS1P(text, fileName = "измерение.s1p") {
  if (typeof text !== "string" || !text.trim()) throw new Error(`${fileName}: файл пустой.`);
  if (!/\.s1p$/i.test(fileName)) throw new Error(`Ожидается однопортовый файл .s1p, получен: ${fileName}`);

  let frequencyUnit = "GHZ"; // Touchstone default when the option line is absent.
  let parameterType = "S";
  let dataFormat = "MA";
  let referenceOhm = 50;
  let touchstone2Reference = null;
  let portCount = 1;
  let inNetworkData = false;
  let sawNetworkDataSection = false;
  let optionLineSeen = false;
  let version = "1.0";
  const numericTokens = [];
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/);

  for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
    let line = lines[lineIndex].trim();
    if (!line) continue;
    const commentAt = line.indexOf("!");
    if (commentAt >= 0) line = line.slice(0, commentAt).trim();
    if (!line) continue;

    if (line.startsWith("[")) {
      const match = line.match(/^\[([^\]]+)\]\s*(.*)$/);
      if (!match) continue;
      const section = match[1].trim().toLowerCase();
      const rest = match[2].trim();
      if (section === "version" && rest) version = rest;
      else if (section === "number of ports") {
        portCount = Number(rest);
        if (portCount !== 1) throw new Error(`${fileName}: поддерживаются только файлы Touchstone с одним портом; указано портов: ${rest}.`);
      } else if (section === "reference" && rest) {
        const refs = rest.split(/\s+/).map(Number);
        if (refs.length !== 1 || !Number.isFinite(refs[0]) || refs[0] <= 0) {
          throw new Error(`${fileName}: для однопортового S1P ожидается одно положительное опорное сопротивление в [Reference].`);
        }
        touchstone2Reference = refs[0];
      } else if (section === "network data") {
        inNetworkData = true;
        sawNetworkDataSection = true;
      } else if (section === "noise data" || section === "end") {
        break;
      }
      continue;
    }

    if (line.startsWith("#")) {
      const parts = line.slice(1).trim().split(/\s+/).map((part) => part.toUpperCase());
      if (parts.length < 3) throw new Error(`${fileName}: неполная строка параметров Touchstone (строка ${lineIndex + 1}).`);
      const unit = parts[0];
      if (!["HZ", "KHZ", "MHZ", "GHZ"].includes(unit)) throw new Error(`${fileName}: неподдерживаемая единица частоты «${unit}».`);
      frequencyUnit = unit;
      parameterType = parts[1];
      dataFormat = parts[2];
      if (parameterType !== "S") throw new Error(`${fileName}: поддерживаются S-параметры, найден тип ${parameterType}.`);
      if (!["RI", "MA", "DB"].includes(dataFormat)) throw new Error(`${fileName}: неподдерживаемый формат S1P «${dataFormat}».`);
      const rIndex = parts.indexOf("R");
      if (rIndex >= 0) {
        if (rIndex + 1 >= parts.length) throw new Error(`${fileName}: после R не указано опорное сопротивление.`);
        referenceOhm = parseNumericToken(parts[rIndex + 1], `строка ${lineIndex + 1}`);
      }
      optionLineSeen = true;
      continue;
    }

    if (sawNetworkDataSection && !inNetworkData) continue;
    if (!sawNetworkDataSection) inNetworkData = true;
    if (inNetworkData) numericTokens.push(...line.split(/\s+/));
  }

  if (touchstone2Reference !== null) referenceOhm = touchstone2Reference;
  if (portCount !== 1) throw new Error(`${fileName}: поддерживается только один порт.`);
  if (!(referenceOhm > 0) || !Number.isFinite(referenceOhm)) throw new Error(`${fileName}: опорное сопротивление должно быть положительным.`);
  if (numericTokens.length === 0) throw new Error(`${fileName}: не найдены данные S11.`);
  if (numericTokens.length % 3 !== 0) {
    throw new Error(`${fileName}: неполная запись S11. Для каждой частоты нужны три значения: частота и пара S11.`);
  }

  const frequencyScale = { HZ: 1, KHZ: 1e3, MHZ: 1e6, GHZ: 1e9 }[frequencyUnit];
  const frequencies = [];
  const gamma = [];
  const z = [];
  for (let i = 0; i < numericTokens.length; i += 3) {
    const rowNo = Math.floor(i / 3) + 1;
    const frequency = parseNumericToken(numericTokens[i], `точка ${rowNo}`) * frequencyScale;
    const first = parseNumericToken(numericTokens[i + 1], `точка ${rowNo}`);
    const second = parseNumericToken(numericTokens[i + 2], `точка ${rowNo}`);
    if (!(frequency > 0)) throw new Error(`${fileName}: частота в точке ${rowNo} должна быть положительной.`);

    let s;
    if (dataFormat === "RI") s = C(first, second);
    else {
      const magnitude = dataFormat === "DB" ? 10 ** (first / 20) : first;
      const phase = second * Math.PI / 180;
      s = C(magnitude * Math.cos(phase), magnitude * Math.sin(phase));
    }
    if (!cFinite(s)) throw new Error(`${fileName}: неконечное значение S11 в точке ${rowNo}.`);
    const denominator = cSub(C(1, 0), s);
    const impedance = cScale(cDiv(cAdd(C(1, 0), s), denominator), referenceOhm);
    frequencies.push(frequency);
    gamma.push(s);
    z.push(impedance);
  }

  if (frequencies.length < 3) throw new Error(`${fileName}: недостаточно частотных точек (минимум 3).`);
  for (let i = 1; i < frequencies.length; i += 1) {
    if (!(frequencies[i] > frequencies[i - 1])) {
      throw new Error(`${fileName}: частоты должны строго возрастать (ошибка около точки ${i + 1}).`);
    }
  }

  return {
    fileName,
    version,
    optionLineSeen,
    frequencyUnit,
    dataFormat,
    referenceOhm,
    frequencies,
    gamma,
    z,
    pointCount: frequencies.length,
    fMinHz: frequencies[0],
    fMaxHz: frequencies[frequencies.length - 1],
  };
}

function interpolateComplex(targetFrequencies, sourceFrequencies, sourceValues) {
  const output = [];
  let j = 0;
  for (const f of targetFrequencies) {
    while (j < sourceFrequencies.length - 2 && sourceFrequencies[j + 1] < f) j += 1;
    if (f === sourceFrequencies[j]) { output.push(sourceValues[j]); continue; }
    if (f === sourceFrequencies[j + 1]) { output.push(sourceValues[j + 1]); continue; }
    const span = sourceFrequencies[j + 1] - sourceFrequencies[j];
    const t = (f - sourceFrequencies[j]) / span;
    const a = sourceValues[j];
    const b = sourceValues[j + 1];
    output.push(C(a.re + t * (b.re - a.re), a.im + t * (b.im - a.im)));
  }
  return output;
}

function positiveRealContinuousSqrt(values) {
  const output = [];
  let previous = null;
  for (const value of values) {
    if (!cFinite(value)) {
      output.push(C(Number.NaN, Number.NaN));
      previous = null;
      continue;
    }
    const root = cSqrt(value);
    const tolerance = 1e-10 * Math.max(1, cAbs(root));
    let chosen;
    if (root.re < -tolerance) chosen = cScale(root, -1);
    else if (root.re > tolerance) chosen = root;
    else if (previous === null) chosen = root.im >= 0 ? root : cScale(root, -1);
    else {
      const other = cScale(root, -1);
      chosen = cAbs(cSub(root, previous)) <= cAbs(cSub(other, previous)) ? root : other;
    }
    output.push(chosen);
    previous = chosen;
  }
  return output;
}

/** Port of cable_model.estimate_characteristic_impedance(). */
export function estimateCharacteristicImpedance(zOpen, zShort, frequenciesHz, openCapacitancePf = 0, shortInductanceNh = 0) {
  if (zOpen.length !== zShort.length || zOpen.length !== frequenciesHz.length) {
    throw new Error("Массивы Z(ХХ), Z(КЗ) и частот должны иметь одинаковую длину.");
  }
  if (frequenciesHz.some((f) => !Number.isFinite(f) || f <= 0)) throw new Error("Частоты должны быть конечными и положительными.");
  if (!Number.isFinite(openCapacitancePf) || openCapacitancePf < 0) throw new Error("Ёмкость разомкнутого конца должна быть конечной и неотрицательной.");
  if (!Number.isFinite(shortInductanceNh) || shortInductanceNh < 0) throw new Error("Индуктивность перемычки КЗ должна быть конечной и неотрицательной.");

  const squared = [];
  for (let i = 0; i < frequenciesHz.length; i += 1) {
    const zo = zOpen[i];
    const zs = zShort[i];
    const omega = 2 * Math.PI * frequenciesHz[i];
    if (openCapacitancePf === 0 && shortInductanceNh === 0) {
      squared.push(cMul(zo, zs));
      continue;
    }
    const zLoadShort = C(0, omega * shortInductanceNh * 1e-9);
    if (openCapacitancePf === 0) {
      squared.push(cAdd(cMul(zo, cSub(zs, zLoadShort)), cMul(zs, zLoadShort)));
      continue;
    }
    const zLoadOpen = C(0, -1 / (omega * openCapacitancePf * 1e-12));
    if (shortInductanceNh === 0) {
      const denominator = cAdd(cSub(zLoadOpen, zo), zs);
      const numerator = cMul(cMul(zo, zs), zLoadOpen);
      const scale = Math.max(1, cAbs(zLoadOpen), cAbs(zo), cAbs(zs));
      squared.push(cAbs(denominator) > 1e-12 * scale ? cDiv(numerator, denominator) : C(Number.NaN, Number.NaN));
    } else {
      const deltaOpen = cSub(zo, zLoadOpen);
      const deltaShort = cSub(zs, zLoadShort);
      const denominator = cSub(deltaOpen, deltaShort);
      const numerator = cSub(
        cMul(cMul(deltaOpen, zs), zLoadShort),
        cMul(cMul(deltaShort, zo), zLoadOpen),
      );
      const scale = Math.max(1, cAbs(deltaOpen), cAbs(deltaShort));
      squared.push(cAbs(denominator) > 1e-12 * scale ? cDiv(numerator, denominator) : C(Number.NaN, Number.NaN));
    }
  }
  return positiveRealContinuousSqrt(squared);
}

export function smithSelectionMask(gammaOpen, gammaShort, radius) {
  if (!(radius > 0 && radius < 2)) throw new Error("Радиус исключения должен находиться между 0 и 2.");
  const dOpen = [];
  const dShort = [];
  const keepOpen = [];
  const keepShort = [];
  const keepPair = [];
  for (let i = 0; i < gammaOpen.length; i += 1) {
    const go = gammaOpen[i];
    const gs = gammaShort[i];
    const doValue = Math.min(cAbs(cSub(go, C(1, 0))), cAbs(cAdd(go, C(1, 0))));
    const dsValue = Math.min(cAbs(cSub(gs, C(1, 0))), cAbs(cAdd(gs, C(1, 0))));
    const openKeep = doValue > radius;
    const shortKeep = dsValue > radius;
    dOpen.push(doValue);
    dShort.push(dsValue);
    keepOpen.push(openKeep);
    keepShort.push(shortKeep);
    keepPair.push(openKeep && shortKeep);
  }
  return { dOpen, dShort, keepOpen, keepShort, keepPair };
}

function median(values) {
  if (!values.length) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function percentile(values, percentileValue) {
  if (!values.length) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * percentileValue / 100;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower];
  const fraction = position - lower;
  return sorted[lower] + fraction * (sorted[upper] - sorted[lower]);
}

function frequencyBandSpread(freqs, values, fLow, fHigh, numberOfBands = 5) {
  const edges = Array.from({ length: numberOfBands + 1 }, (_, i) => fLow + (fHigh - fLow) * i / numberOfBands);
  const bandMedians = [];
  for (let band = 0; band < numberOfBands; band += 1) {
    const selected = [];
    for (let i = 0; i < freqs.length; i += 1) {
      const inBand = band === numberOfBands - 1
        ? freqs[i] >= edges[band] && freqs[i] <= edges[band + 1]
        : freqs[i] >= edges[band] && freqs[i] < edges[band + 1];
      if (inBand) selected.push(values[i]);
    }
    if (selected.length >= 3) bandMedians.push(median(selected));
  }
  if (bandMedians.length < 2) return { spreadPct: Number.NaN, bandMedians };
  const overallMedian = median(values);
  const spreadPct = overallMedian ? 100 * (Math.max(...bandMedians) - Math.min(...bandMedians)) / overallMedian : Number.POSITIVE_INFINITY;
  return { spreadPct, bandMedians };
}

/** Find positive-slope Im(Z) zero crossings with sufficiently low |Z|. */
export function findResonances(frequencies, impedance, z0Scale, relativeThreshold = LIMITS.resonanceZ0Fraction) {
  const resonances = [];
  const rejected = [];
  const n = frequencies.length;
  const consider = (frequency, zAtCrossing, slope, sourceFrequency) => {
    if (slope <= 0) {
      rejected.push({ frequency: sourceFrequency, reason: "negative_slope" });
      return;
    }
    const magnitude = cAbs(zAtCrossing);
    const ratio = z0Scale > 0 ? magnitude / z0Scale : Number.POSITIVE_INFINITY;
    if (ratio > relativeThreshold || !Number.isFinite(ratio)) {
      rejected.push({ frequency, reason: "large_impedance" });
      return;
    }
    resonances.push({ frequency, magnitude, relativeMagnitude: ratio, slope });
  };

  // Handle an exact zero at an interior sample (the Python implementation's
  // y1*y2 >= 0 condition otherwise silently skips this valid crossing).
  for (let i = 1; i < n - 1; i += 1) {
    if (impedance[i - 1].im < 0 && impedance[i].im === 0 && impedance[i + 1].im > 0) {
      const slope = (impedance[i + 1].im - impedance[i - 1].im) / (frequencies[i + 1] - frequencies[i - 1]);
      consider(frequencies[i], impedance[i], slope, frequencies[i]);
    }
  }

  for (let i = 0; i < n - 1; i += 1) {
    const y1 = impedance[i].im;
    const y2 = impedance[i + 1].im;
    if (!Number.isFinite(y1) || !Number.isFinite(y2) || y1 === 0 || y2 === 0 || y1 * y2 >= 0) continue;
    const df = frequencies[i + 1] - frequencies[i];
    const slope = (y2 - y1) / df;
    const t = -y1 / (y2 - y1);
    const fZero = frequencies[i] + t * df;
    const zZero = C(
      impedance[i].re + t * (impedance[i + 1].re - impedance[i].re),
      impedance[i].im + t * (impedance[i + 1].im - impedance[i].im),
    );
    consider(fZero, zZero, slope, frequencies[i]);
  }
  resonances.sort((a, b) => a.frequency - b.frequency);
  return { resonances, rejected };
}

export function fitVF(resonances, cableLength) {
  const resonanceFrequencies = resonances.map((item) => item.frequency).sort((a, b) => a - b);
  const n = resonanceFrequencies.length;
  const result = {
    n,
    resonances: resonanceFrequencies,
    vf: Number.NaN,
    deltaF: Number.NaN,
    r2: Number.NaN,
    rmsRelative: Number.NaN,
    slopeErrorVf: Number.NaN,
    maxGapRatio: Number.NaN,
    reliable: false,
    reasons: [],
    intercept: Number.NaN,
    fitted: [],
    residuals: [],
  };
  if (n < 3) {
    result.reasons.push("Меньше трех резонансов");
    return result;
  }

  const order = Array.from({ length: n }, (_, i) => i);
  const meanX = (n - 1) / 2;
  const meanY = resonanceFrequencies.reduce((sum, value) => sum + value, 0) / n;
  const sxx = order.reduce((sum, value) => sum + (value - meanX) ** 2, 0);
  const sxy = order.reduce((sum, value, i) => sum + (value - meanX) * (resonanceFrequencies[i] - meanY), 0);
  const slope = sxy / sxx;
  const intercept = meanY - slope * meanX;
  const fitted = order.map((value) => intercept + slope * value);
  const residuals = resonanceFrequencies.map((value, i) => value - fitted[i]);
  const ssRes = residuals.reduce((sum, value) => sum + value * value, 0);
  const ssTot = resonanceFrequencies.reduce((sum, value) => sum + (value - meanY) ** 2, 0);
  const r2 = ssTot > 0 ? 1 - ssRes / ssTot : 1;
  const rms = Math.sqrt(residuals.reduce((sum, value) => sum + value * value, 0) / n);
  const rmsRelative = slope > 0 ? rms / slope : Number.POSITIVE_INFINITY;
  const slopeSe = n > 2 && sxx > 0 ? Math.sqrt(ssRes / (n - 2) / sxx) : Number.NaN;
  const vf = 2 * cableLength * slope / C_LIGHT;
  const vfSe = 2 * cableLength * slopeSe / C_LIGHT;
  const intervals = resonanceFrequencies.slice(1).map((value, i) => value - resonanceFrequencies[i]);
  const medianInterval = median(intervals);
  const maxInterval = intervals.length ? intervals.reduce((maximum, value) => Math.max(maximum, value), Number.NEGATIVE_INFINITY) : Number.NaN;
  const maxGapRatio = intervals.length && medianInterval > 0 ? maxInterval / medianInterval : Number.POSITIVE_INFINITY;

  Object.assign(result, { vf, deltaF: slope, r2, rmsRelative, slopeErrorVf: vfSe, maxGapRatio, intercept, fitted, residuals });
  if (n < LIMITS.minResonances) result.reasons.push("Недостаточно резонансов");
  if (!(LIMITS.vfMin < vf && vf < LIMITS.vfMax)) result.reasons.push("VF вне заданного физического диапазона");
  if (r2 < LIMITS.minR2) result.reasons.push("Низкий R² регрессии");
  if (rmsRelative > LIMITS.maxRelativeResidual) result.reasons.push("Большие остатки регрессии");
  if (maxGapRatio > LIMITS.maxGapRatio) result.reasons.push("Возможны пропущенные резонансы");
  result.reliable = result.reasons.length === 0;
  return result;
}

function calculateZ0Statistics(freqs, z0, physicalMask, smith, fLow, fHigh) {
  const selectedMask = smith.keepPair.map((keep, i) => keep && physicalMask[i]);
  const selected = z0.filter((_, i) => selectedMask[i]);
  const selectedFreqs = freqs.filter((_, i) => selectedMask[i]);
  if (selected.length < 5) throw new Error("После фильтрации диаграммы Смита осталось меньше пяти точек. Уменьшите радиус исключения.");

  const re = selected.map((value) => value.re);
  const im = selected.map((value) => value.im);
  const abs = selected.map(cAbs);
  const medianRe = median(re);
  const medianIm = median(im);
  const medianAbs = median(abs);
  const mad = median(re.map((value) => Math.abs(value - medianRe)));
  const robustSigma = 1.4826 * mad;
  const robustCv = medianRe ? 100 * robustSigma / medianRe : Number.POSITIVE_INFINITY;
  const imRatio = selected.map((value) => 100 * Math.abs(value.im) / Math.max(Math.abs(value.re), 1e-15));
  const imMedianPct = median(imRatio);
  const imP90Pct = percentile(imRatio, 90);
  const bands = frequencyBandSpread(selectedFreqs, re, fLow, fHigh, 5);

  const smithOpenKeptCount = smith.keepOpen.filter(Boolean).length;
  const smithShortKeptCount = smith.keepShort.filter(Boolean).length;
  const smithKeptCount = smith.keepPair.filter(Boolean).length;
  const selectedCount = selected.length;
  const selectedFraction = 100 * selectedCount / freqs.length;
  const physicalFractionAfterSmith = smithKeptCount ? 100 * selectedCount / smithKeptCount : 0;
  const conditions = {
    "Физически допустимых среди прошедших фильтр диаграммы Смита ≥ 98%": physicalFractionAfterSmith >= 98,
    "Робастный коэффициент вариации (CV) ≤ 2%": robustCv <= 2,
    "Медиана |Im/Re| ≤ 3%": imMedianPct <= 3,
    "90-й процентиль |Im/Re| ≤ 10%": imP90Pct <= 10,
    "Разброс между частотными участками ≤ 3%": Number.isFinite(bands.spreadPct) && bands.spreadPct <= 3,
    "После фильтра осталось ≥ 50% исходных точек": selectedFraction >= 50,
  };
  const high = physicalFractionAfterSmith >= 98 && selectedFraction >= 50 && robustCv <= 2 && imMedianPct <= 3 && imP90Pct <= 10 && Number.isFinite(bands.spreadPct) && bands.spreadPct <= 3;
  const satisfactory = physicalFractionAfterSmith >= 95 && selectedFraction >= 30 && robustCv <= 10 && imMedianPct <= 5 && imP90Pct <= 20 && Number.isFinite(bands.spreadPct) && bands.spreadPct <= 8;
  const quality = high ? "ВЫСОКАЯ" : satisfactory ? "УДОВЛЕТВОРИТЕЛЬНАЯ" : "НИЗКАЯ";

  return {
    medianRe,
    medianIm,
    medianAbs,
    robustSigma,
    robustCv,
    imMedianPct,
    imP90Pct,
    bandSpreadPct: bands.spreadPct,
    bandMedians: bands.bandMedians,
    physicalFractionAfterSmith,
    smithOpenKeptCount,
    smithShortKeptCount,
    smithKeptCount,
    selectedCount,
    selectedFraction,
    quality,
    conditions,
    score: Object.values(conditions).filter(Boolean).length,
    smithRadius: smith.radius,
  };
}

/** Complete analysis, equivalent to analyze() in cable_calculator_page.py. */
export function analyzeCableMeasurements(open, short, options = {}) {
  const cableLength = Number(options.cableLength ?? DEFAULTS.cableLength);
  const fMinMHz = Number(options.fMinMHz ?? DEFAULTS.fMinMHz);
  const fMaxMHz = Number(options.fMaxMHz ?? DEFAULTS.fMaxMHz);
  const smithRadius = Number(options.smithRadius ?? DEFAULTS.smithRadius);
  const openCapacitancePf = Number(options.openCapacitancePf ?? 0);
  const shortInductanceNh = Number(options.shortInductanceNh ?? 0);
  if (!(cableLength > 0) || !Number.isFinite(cableLength)) throw new Error("Длина кабеля должна быть положительной.");
  if (!(fMinMHz > 0 && fMaxMHz > fMinMHz)) throw new Error("Проверьте границы частотного диапазона: начальная частота должна быть меньше конечной.");
  if (!(smithRadius > 0 && smithRadius < 2)) throw new Error("Радиус исключения должен находиться между 0 и 2.");

  const fOpen = open.frequencies;
  const fShort = short.frequencies;
  const fLow = Math.max(fMinMHz * 1e6, fOpen[0], fShort[0]);
  const fHigh = Math.min(fMaxMHz * 1e6, fOpen[fOpen.length - 1], fShort[fShort.length - 1]);
  if (!(fLow < fHigh)) throw new Error("Нет общего частотного диапазона в заданных пределах.");

  const sameGrid = fOpen.length === fShort.length && fOpen.every((f, i) => Math.abs(f - fShort[i]) <= 1 + 1e-10 * Math.abs(fShort[i]));
  let freqs;
  let zOpen;
  let zShort;
  let gammaOpen;
  let gammaShort;
  let gridNote;
  if (sameGrid) {
    const indices = fOpen.map((f, i) => (f >= fLow && f <= fHigh ? i : -1)).filter((i) => i >= 0);
    freqs = indices.map((i) => fOpen[i]);
    zOpen = indices.map((i) => open.z[i]);
    zShort = indices.map((i) => short.z[i]);
    gammaOpen = indices.map((i) => open.gamma[i]);
    gammaShort = indices.map((i) => short.gamma[i]);
    gridNote = "Частотные сетки совпадают; интерполяция не выполнялась.";
  } else if (fOpen.length <= fShort.length) {
    const indices = fOpen.map((f, i) => (f >= fLow && f <= fHigh ? i : -1)).filter((i) => i >= 0);
    freqs = indices.map((i) => fOpen[i]);
    zOpen = indices.map((i) => open.z[i]);
    gammaOpen = indices.map((i) => open.gamma[i]);
    zShort = interpolateComplex(freqs, fShort, short.z);
    gammaShort = interpolateComplex(freqs, fShort, short.gamma);
    gridNote = "Сетки различаются; КЗ интерполировано на сетку ХХ.";
  } else {
    const indices = fShort.map((f, i) => (f >= fLow && f <= fHigh ? i : -1)).filter((i) => i >= 0);
    freqs = indices.map((i) => fShort[i]);
    zShort = indices.map((i) => short.z[i]);
    gammaShort = indices.map((i) => short.gamma[i]);
    zOpen = interpolateComplex(freqs, fOpen, open.z);
    gammaOpen = interpolateComplex(freqs, fOpen, open.gamma);
    gridNote = "Сетки различаются; ХХ интерполировано на сетку КЗ.";
  }

  if (freqs.length < 20) throw new Error("Слишком мало точек в общем частотном диапазоне (минимум 20).");
  const z0 = estimateCharacteristicImpedance(zOpen, zShort, freqs, openCapacitancePf, shortInductanceNh);
  const physicalMask = z0.map((value) => cFinite(value) && value.re > 0);
  if (!physicalMask.some(Boolean)) throw new Error("Не удалось получить физически допустимые значения Z₀.");

  const smith = smithSelectionMask(gammaOpen, gammaShort, smithRadius);
  smith.radius = smithRadius;
  const z0Stats = calculateZ0Statistics(freqs, z0, physicalMask, smith, fLow, fHigh);

  // VF deliberately uses all common frequency samples, not the Smith-selected subset.
  const z0AllPhysical = z0.filter((_, i) => physicalMask[i]);
  const resonanceScale = median(z0AllPhysical.map(cAbs));
  const openRes = findResonances(freqs, zOpen, resonanceScale);
  const shortRes = findResonances(freqs, zShort, resonanceScale);
  const fitOpen = fitVF(openRes.resonances, cableLength);
  const fitShort = fitVF(shortRes.resonances, cableLength);
  const validFits = [fitOpen, fitShort].filter((fit) => Number.isFinite(fit.vf));
  let vfFinal = Number.NaN;
  let vfFitError = Number.NaN;
  let vfDifferencePct = Number.NaN;
  let vfQuality;
  if (validFits.length === 2) {
    vfFinal = (fitOpen.vf + fitShort.vf) / 2;
    vfFitError = Math.sqrt(fitOpen.slopeErrorVf ** 2 + fitShort.slopeErrorVf ** 2) / 2;
    vfDifferencePct = vfFinal ? 100 * Math.abs(fitOpen.vf - fitShort.vf) / vfFinal : Number.POSITIVE_INFINITY;
    if (fitOpen.reliable && fitShort.reliable && vfDifferencePct <= 2) vfQuality = "ВЫСОКАЯ";
    else if (vfDifferencePct <= 5) vfQuality = "УДОВЛЕТВОРИТЕЛЬНАЯ";
    else vfQuality = "НИЗКАЯ";
  } else if (validFits.length === 1) {
    vfFinal = validFits[0].vf;
    vfFitError = validFits[0].slopeErrorVf;
    vfQuality = "ОГРАНИЧЕННАЯ";
  } else vfQuality = "НЕ ОПРЕДЕЛЕНА";

  const detailRows = freqs.map((frequency, i) => ({
    freq_MHz: frequency / 1e6,
    Gamma_open_Re: gammaOpen[i].re,
    Gamma_open_Im: gammaOpen[i].im,
    Gamma_short_Re: gammaShort[i].re,
    Gamma_short_Im: gammaShort[i].im,
    dist_open_to_nearest_endpoint: smith.dOpen[i],
    dist_short_to_nearest_endpoint: smith.dShort[i],
    open_outside_exclusion_zone: smith.keepOpen[i],
    short_outside_exclusion_zone: smith.keepShort[i],
    both_measurements_outside_exclusion_zones: smith.keepPair[i],
    physical_Z0: physicalMask[i],
    selected_for_Z0_statistics: smith.keepPair[i] && physicalMask[i],
    Z_open_Re_Ohm: zOpen[i].re,
    Z_open_Im_Ohm: zOpen[i].im,
    Z_short_Re_Ohm: zShort[i].re,
    Z_short_Im_Ohm: zShort[i].im,
    Z0_Re_Ohm: z0[i].re,
    Z0_Im_Ohm: z0[i].im,
    Z0_abs_Ohm: cAbs(z0[i]),
  }));
  const resonanceRows = [];
  for (const [termination, items] of [["ХХ", openRes.resonances], ["КЗ", shortRes.resonances]]) {
    items.forEach((item, index) => resonanceRows.push({
      termination,
      order: index + 1,
      frequency_MHz: item.frequency / 1e6,
      magnitude_Ohm: item.magnitude,
      relative_magnitude: item.relativeMagnitude,
      slope_Ohm_per_Hz: item.slope,
    }));
  }

  return {
    freqs,
    gammaOpen,
    gammaShort,
    zOpen,
    zShort,
    z0,
    physicalMask,
    smith,
    detailRows,
    resonanceRows,
    openResonances: openRes.resonances,
    shortResonances: shortRes.resonances,
    rejectedOpen: openRes.rejected,
    rejectedShort: shortRes.rejected,
    fitOpen,
    fitShort,
    z0Stats,
    vfStats: { vf: vfFinal, fitError: vfFitError, differencePct: vfDifferencePct, quality: vfQuality, resonanceScaleUnfiltered: resonanceScale },
    metadata: {
      openPoints: open.pointCount,
      shortPoints: short.pointCount,
      openFMinMHz: open.fMinHz / 1e6,
      openFMaxMHz: open.fMaxHz / 1e6,
      shortFMinMHz: short.fMinHz / 1e6,
      shortFMaxMHz: short.fMaxHz / 1e6,
      openZref: open.referenceOhm,
      shortZref: short.referenceOhm,
      fLowMHz: fLow / 1e6,
      fHighMHz: fHigh / 1e6,
      usedPoints: freqs.length,
      gridNote,
      optionLineNote: (!open.optionLineSeen || !short.optionLineSeen)
        ? "В одном из S1P отсутствовала строка опций (#); использованы значения Touchstone по умолчанию: GHz, S, MA, R=50 Ом. Проверьте формат исходного файла."
        : "",
      cableLength,
      openCapacitancePf,
      shortInductanceNh,
      terminationCorrectionEnabled: Boolean(openCapacitancePf || shortInductanceNh),
    },
  };
}

export function csvFromRows(rows, columns = null) {
  if (!rows.length) return "";
  const keys = columns ?? Object.keys(rows[0]);
  const escape = (value) => {
    if (value === null || value === undefined) return "";
    const text = typeof value === "boolean" ? (value ? "true" : "false") : String(value);
    return /[",\r\n;]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return `\uFEFF${keys.map(escape).join(",")}\r\n${rows.map((row) => keys.map((key) => escape(row[key])).join(",")).join("\r\n")}`;
}

export function complexToString(value, digits = 4) {
  if (!cFinite(value)) return "—";
  const re = value.re.toFixed(digits);
  const im = Math.abs(value.im).toFixed(digits);
  return `${re} ${value.im < 0 ? "−" : "+"} j${im}`;
}
