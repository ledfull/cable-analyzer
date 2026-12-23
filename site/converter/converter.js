/*
 * CSV -> Touchstone S1P converter (core logic, browser version).
 *
 * Порт csv_to_s1p_converter.py из https://github.com/ledfull/cable-analyzer
 * (каноническая логика приложения) 1-в-1: разбор CSV, поиск столбцов
 * частоты/R/X, расчёт S11 = (Z - Z0)/(Z + Z0), запись однопортового файла
 * Touchstone. Форматирование чисел повторяет Python '%.12g' / '%g'.
 *
 * Тесты: web/CSV_to_S1P/tests/test_web_vs_python.js сверяет вывод байт-в-байт
 * с эталонным Python-модулем репозитория.
 *
 * В браузере: window.CsvToS1p, в Node: require('./converter.js').
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.CsvToS1p = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Строгое число (float() в Python), допускает экспоненту и разделители-подчёркивания.
  var VALUE_RE = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
  // float() принимает эти слова, но math.isfinite() их отвергает.
  var NONFINITE_RE = /^[+-]?(?:nan|inf|infinity)$/i;

  var FREQUENCY_TO_MHZ = { Hz: 1e-6, kHz: 1e-3, MHz: 1.0, GHz: 1e3 };
  var MHZ_TO_FREQUENCY = { Hz: 1e6, kHz: 1e3, MHz: 1.0, GHz: 1e-3 };

  /* ---------- чтение файла (_decode) ---------- */

  // Порядок кодировок как в _decode(): utf-8-sig, cp1251, latin-1.
  function decodeText(arrayBuffer) {
    try {
      return new TextDecoder("utf-8", { fatal: true }).decode(arrayBuffer);
    } catch (e) { /* not utf-8 */ }
    try {
      return new TextDecoder("windows-1251", { fatal: true }).decode(arrayBuffer);
    } catch (e) { /* not cp1251 */ }
    return new TextDecoder("iso-8859-1").decode(arrayBuffer);
  }

  /* ---------- разбор входного текста ---------- */

  // _clean_lines(): пустые строки, комментарии (# и !), рамки markdown-таблиц.
  function cleanLines(text) {
    var result = [];
    var rawLines = text.split(/\r\n|\r|\n/);
    for (var i = 0; i < rawLines.length; i++) {
      var line = rawLines[i].replace(/^\s+|\s+$/g, "");
      if (!line || line.charAt(0) === "#" || line.charAt(0) === "!") continue;
      if (line.charAt(0) === "|" && line.charAt(line.length - 1) === "|") {
        line = line.slice(1, -1).replace(/^\s+|\s+$/g, "");
      }
      if (/^[\s|:\-]+$/.test(line)) continue;
      result.push(line);
    }
    return result;
  }

  // Разделитель: самый частый в строке заголовков; запятая по умолчанию.
  function detectDelimiter(headerLine) {
    var delimiters = [",", ";", "\t"];
    var best = ",";
    var bestCount = 0;
    for (var i = 0; i < delimiters.length; i++) {
      var count = 0;
      for (var j = 0; j < headerLine.length; j++) {
        if (headerLine.charAt(j) === delimiters[i]) count++;
      }
      if (count > bestCount) { bestCount = count; best = delimiters[i]; }
    }
    return bestCount ? best : ",";
  }

  // Разбор строки CSV с кавычками и skipinitialspace=True.
  function parseCsvLine(line, delimiter) {
    var out = [];
    var field = "";
    var inQuotes = false;
    var i = 0;
    while (i < line.length) {
      var c = line.charAt(i);
      if (inQuotes) {
        if (c === '"') {
          if (line.charAt(i + 1) === '"') { field += '"'; i += 2; continue; }
          inQuotes = false; i++; continue;
        }
        field += c; i++; continue;
      }
      if (c === '"' && field === "") { inQuotes = true; i++; continue; }
      if (c === delimiter) {
        out.push(field); field = ""; i++;
        while (i < line.length && line.charAt(i) === " ") i++;
        continue;
      }
      field += c; i++;
    }
    out.push(field);
    return out;
  }

  // _normalize(): нижний регистр, всё кроме a-z0-9а-я вырезается.
  function normalizeHeader(value) {
    return value.replace(/^\s+|\s+$/g, "").toLowerCase().replace(/[^a-z0-9а-я]+/g, "");
  }

  /* ---------- поиск столбцов (_locate_columns) ---------- */

  function findIndex(list, predicate) {
    for (var i = 0; i < list.length; i++) {
      if (predicate(list[i])) return i;
    }
    return null;
  }

  // Возвращает { freqIdx, rIdx, xIdx, unit } — единицу частоты по заголовку.
  function locateColumns(headers) {
    var names = [];
    for (var i = 0; i < headers.length; i++) names.push(normalizeHeader(headers[i]));

    var frequency = findIndex(names, function (h) {
      return h.indexOf("freq") !== -1 || h.indexOf("частот") !== -1 ||
        /^f(?:hz|khz|mhz|ghz)?$/.test(h); // MMANA-GAL: F, F (MHz) и т.п.
    });
    var resistance = findIndex(names, function (h) {
      return h === "r" || h === "rohm" || h === "resistance" || h === "real" ||
        h === "rez" || h.indexOf("rohms") === 0;
    });
    var reactance = findIndex(names, function (h) {
      return h === "x" || h === "xohm" || h === "jx" || h === "jxohm" ||
        h === "imagz" || h === "imz" || h === "reactance" ||
        h.indexOf("jxohm") === 0;
    });

    if (resistance === null) {
      resistance = findIndex(names, function (h) {
        return (h.indexOf("real") === 0 || h.indexOf("re") === 0) && h.indexOf("swr") === -1;
      });
    }
    if (reactance === null) {
      reactance = findIndex(names, function (h) {
        return h.indexOf("imag") === 0 || h.indexOf("im") === 0;
      });
    }

    if (frequency === null || resistance === null || reactance === null) {
      throw new Error("Не найдены столбцы частоты, R и jX. Ожидаются, например: Freq(MHz), R(Ohm), jX(Ohm).");
    }

    // Единица частоты по имени столбца (как в _locate_columns).
    var name = names[frequency];
    var unit;
    if (name.indexOf("ghz") !== -1) unit = "GHz";
    else if (name.indexOf("khz") !== -1) unit = "kHz";
    else if (name.indexOf("mhz") !== -1) unit = "MHz";
    else if (/hz$/.test(name)) unit = "Hz";
    else unit = "MHz";

    return { freqIdx: frequency, rIdx: resistance, xIdx: reactance, unit: unit };
  }

  /* ---------- числа (_parse_number) ---------- */

  function pyRepr(value) {
    return value.indexOf("'") === -1 ? "'" + value + "'" : '"' + value + '"';
  }

  // decimalComma: как в оригинале — замена запятой на точку только при
  // разделителе, отличном от запятой.
  function parseNumber(value, column, rowNumber, decimalComma) {
    var raw = value.replace(/^\s+|\s+$/g, "").replace(/\u2212/g, "-");
    if (decimalComma && raw.indexOf(",") !== -1 && raw.indexOf(".") === -1) {
      raw = raw.replace(/,/g, ".");
    }
    raw = raw.replace(/_/g, "");
    var number;
    if (VALUE_RE.test(raw)) {
      number = Number(raw);
    } else if (NONFINITE_RE.test(raw)) {
      number = Number(raw); // NaN / Infinity - ниже даст "NaN или Inf"
    } else {
      throw new Error("Строка " + rowNumber + ": некорректное число " + pyRepr(raw) +
        " в столбце " + pyRepr(column) + ".");
    }
    if (!isFinite(number)) {
      throw new Error("Строка " + rowNumber + ": в столбце " + pyRepr(column) +
        " обнаружено NaN или Inf.");
    }
    return number;
  }

  /* ---------- форматирование чисел как '%.12g' / '%g' в Python ---------- */

  function fmtG(x, p) {
    p = p || 12;
    if (x === 0) return Object.is(x, -0) ? "-0" : "0";
    var neg = x < 0;
    var a = Math.abs(x);
    var parts = a.toExponential(p - 1).split("e");
    var e = parseInt(parts[1], 10);
    var digits = parts[0].replace(".", ""); // p значащих цифр
    var out;
    if (e < -4 || e >= p) {
      var m = digits.replace(/0+$/, "");
      out = m + "e" + (e < 0 ? "-" : "+") +
        String(Math.abs(e)).replace(/^(\d)$/, "0$1");
    } else {
      var intPart, fracPart;
      if (e >= 0) {
        intPart = digits.slice(0, e + 1);
        fracPart = digits.slice(e + 1);
      } else {
        intPart = "0";
        fracPart = new Array(-e).join("0") + digits;
      }
      fracPart = fracPart.replace(/0+$/, "");
      out = intPart + (fracPart ? "." + fracPart : "");
    }
    return neg ? "-" + out : out;
  }

  /* ---------- главная функция (parse_csv_bytes + calculate_s_parameters + make_s1p) ---------- */

  /**
   * convert(text, options) -> { s1pText, count, freqMin, freqMax, samples, rows }
   *
   * options:
   *   fileName   - имя исходного файла (для комментария в .s1p)
   *   z0         - опорное сопротивление, Ом (по умолчанию 50)
   *   inputUnit  - "Auto" (по заголовку) или Hz/kHz/MHz/GHz
   *   outputUnit - единицы частоты в S1P: Hz/kHz/MHz/GHz (по умолчанию MHz)
   *   format     - "RI" или "MA" (представление S11)
   *
   * Ошибки бросаются как Error с текстом эталонного Python-модуля.
   */
  function convert(text, options) {
    options = options || {};
    var fileName = options.fileName || "measurements.csv";
    var z0 = options.z0 === undefined ? 50 : Number(options.z0);
    var inputUnit = options.inputUnit || "Auto";
    var outputUnit = options.outputUnit || "MHz";
    var format = (options.format || "RI").toUpperCase();

    if (text.length === 0) {
      throw new Error("Загруженный файл пуст.");
    }

    /* --- parse_csv_bytes --- */
    var lines = cleanLines(text);
    if (lines.length < 2) {
      throw new Error("В CSV должны быть заголовки и хотя бы одна строка данных.");
    }

    var delimiter = detectDelimiter(lines[0]);
    var parsed = [];
    for (var i = 0; i < lines.length; i++) {
      parsed.push(parseCsvLine(lines[i], delimiter));
    }
    var headers = [];
    for (var h = 0; h < parsed[0].length; h++) {
      headers.push(parsed[0][h].replace(/^\s+|\s+$/g, "").replace(/^"+|"+$/g, ""));
    }

    var cols = locateColumns(headers);
    var unit = inputUnit === "Auto" ? cols.unit : inputUnit;
    if (!(unit in FREQUENCY_TO_MHZ)) {
      throw new Error("Неизвестная единица частоты: " + unit);
    }
    var required = Math.max(cols.freqIdx, cols.rIdx, cols.xIdx);
    var decimalComma = delimiter !== ",";

    var samples = [];
    for (var rowIdx = 1; rowIdx < parsed.length; rowIdx++) {
      var rowNumber = rowIdx + 1; // нумерация как в оригинале: заголовок = строка 1
      var row = parsed[rowIdx];
      var allEmpty = true;
      for (var c = 0; c < row.length; c++) {
        if (row[c].replace(/^\s+|\s+$/g, "")) { allEmpty = false; break; }
      }
      if (row.length === 0 || allEmpty) continue;
      if (row.length <= required) {
        throw new Error("Строка " + rowNumber + ": найдено " + row.length +
          " столбцов, требуется не менее " + (required + 1) + ".");
      }

      var freq = parseNumber(row[cols.freqIdx], headers[cols.freqIdx], rowNumber, decimalComma);
      var resistance = parseNumber(row[cols.rIdx], headers[cols.rIdx], rowNumber, decimalComma);
      var reactance = parseNumber(row[cols.xIdx], headers[cols.xIdx], rowNumber, decimalComma);
      var freqMHz = freq * FREQUENCY_TO_MHZ[unit];
      if (freqMHz <= 0) {
        throw new Error("Строка " + rowNumber + ": частота должна быть больше нуля.");
      }
      samples.push({ freqMHz: freqMHz, r: resistance, x: reactance });
    }

    if (!samples.length) {
      throw new Error("В CSV не найдено ни одной строки с данными.");
    }

    // Сортировка по частоте (как sort_values в parse_csv_bytes).
    samples.sort(function (a, b) { return a.freqMHz - b.freqMHz; });

    /* --- make_s1p: проверки представления и единиц --- */
    if (format !== "RI" && format !== "MA") {
      throw new Error("Формат S11 должен быть RI или MA.");
    }
    if (!(outputUnit in MHZ_TO_FREQUENCY)) {
      throw new Error("Неизвестная выходная единица частоты: " + outputUnit);
    }

    /* --- calculate_s_parameters --- */
    if (!isFinite(z0) || z0 <= 0) {
      throw new Error("Опорное сопротивление Z0 должно быть положительным числом.");
    }
    for (var s = 0; s < samples.length; s++) {
      if (samples[s].r + z0 === 0 && samples[s].x === 0) {
        throw new Error("Невозможно вычислить S11: в одной точке Z + Z0 = 0.");
      }
    }

    // Gamma = S11 = (Z - Z0) / (Z + Z0), где Z = R + jX.
    // Деление - алгоритм CPython/npy_cdiv (масштабируемый, без переполнения).
    var rows = [];
    for (var s2 = 0; s2 < samples.length; s2++) {
      var ar = samples[s2].r - z0;
      var ai = samples[s2].x;
      var br = samples[s2].r + z0;
      var bi = samples[s2].x;
      var gr, gi;
      if (Math.abs(br) >= Math.abs(bi)) {
        var ratio = bi / br;
        var denom = br + bi * ratio;
        gr = (ar + ai * ratio) / denom;
        gi = (ai - ar * ratio) / denom;
      } else {
        var ratio2 = br / bi;
        var denom2 = br * ratio2 + bi;
        gr = (ar * ratio2 + ai) / denom2;
        gi = (ai * ratio2 - ar) / denom2;
      }
      samples[s2].re = gr;
      samples[s2].im = gi;
      rows.push({ freqMHz: samples[s2].freqMHz, re: gr, im: gi });
    }

    /* --- сборка Touchstone --- */
    var factor = MHZ_TO_FREQUENCY[outputUnit];
    var out = [];
    out.push("! Converted from " + fileName.replace(/^.*[\\/]/, ""));
    out.push("! S11 calculated from Z = R + jX");
    out.push("# " + outputUnit + " S " + format + " R " + fmtG(z0, 6));
    for (var k = 0; k < samples.length; k++) {
      var f = samples[k].freqMHz * factor;
      if (format === "MA") {
        var mag = Math.hypot(samples[k].re, samples[k].im);
        var ang = Math.atan2(samples[k].im, samples[k].re) * (180 / Math.PI);
        out.push(fmtG(f, 12) + " " + fmtG(mag, 12) + " " + fmtG(ang, 12));
      } else {
        out.push(fmtG(f, 12) + " " + fmtG(samples[k].re, 12) + " " + fmtG(samples[k].im, 12));
      }
    }

    return {
      s1pText: out.join("\n") + "\n",
      count: samples.length,
      freqMin: samples[0].freqMHz,
      freqMax: samples[samples.length - 1].freqMHz,
      detectedUnit: cols.unit,
      samples: samples,
      rows: rows
    };
  }

  return {
    decodeText: decodeText,
    cleanLines: cleanLines,
    detectDelimiter: detectDelimiter,
    parseCsvLine: parseCsvLine,
    normalizeHeader: normalizeHeader,
    locateColumns: locateColumns,
    parseNumber: parseNumber,
    fmtG: fmtG,
    convert: convert
  };
});
