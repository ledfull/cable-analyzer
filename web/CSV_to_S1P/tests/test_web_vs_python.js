/*
 * Сверка веб-версии конвертера (converter.js) с эталонным модулем репозитория
 * csv_to_s1p_converter.py: одинаковый вход -> байт-в-байт одинаковый .s1p
 * (и одинаковые тексты ошибок). Запуск: node tests\test_web_vs_python.js
 *
 * Требуется Python с numpy и pandas (как в CI репозитория).
 */
"use strict";

const fs = require("fs");
const path = require("path");
const os = require("os");
const { execFileSync } = require("child_process");
const conv = require("../converter.js");

const dir = __dirname;
const driver = path.join(dir, "repo_driver.py");
const pyEnv = Object.assign({}, process.env, { PYTHONIOENCODING: "utf-8" });
const PY = process.env.PYTHON || "python";

function pyConvert(inputPath, opts) {
  const out = execFileSync(
    PY,
    [driver, inputPath, String(opts.z0), opts.inputUnit, opts.outputUnit, opts.format, opts.fileName],
    { encoding: "utf8", env: pyEnv }
  );
  const nl = out.indexOf("\n");
  const marker = out.slice(0, nl);
  return { ok: marker === "OK", body: out.slice(nl + 1) };
}

function jsConvert(inputPath, opts) {
  const buf = fs.readFileSync(inputPath);
  const text = conv.decodeText(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  try {
    return { ok: true, body: conv.convert(text, opts).s1pText };
  } catch (e) {
    return { ok: false, body: e.message };
  }
}

let failed = 0;
function compare(label, inputPath, opts) {
  const py = pyConvert(inputPath, opts);
  const js = jsConvert(inputPath, opts);
  if (py.ok === js.ok && py.body === js.body) {
    console.log("OK   " + label + (py.ok ? "" : " -> " + py.body));
  } else {
    failed++;
    console.log("FAIL " + label);
    console.log("  python ok=" + py.ok + ": " + JSON.stringify(py.body.slice(0, 300)));
    console.log("  js     ok=" + js.ok + ": " + JSON.stringify(js.body.slice(0, 300)));
  }
}

const base = { z0: 50, inputUnit: "Auto", outputUnit: "MHz", format: "RI" };
const inputs = path.join(dir, "inputs");
const repoExamples = path.join(dir, "..", "..", "..", "examples");

const cases = [
  ["example", "example.csv", {}],
  ["comma_spaces z50", "comma_spaces.csv", { z0: 50 }],
  ["comma_spaces z75.5", "comma_spaces.csv", { z0: 75.5 }],
  ["markdown_table", "markdown_table.csv", {}],
  ["cp1251_ru", "cp1251_ru.csv", {}],
  ["units_exponent", "units_exponent.csv", {}],
  ["quoted", "quoted.csv", {}],
  ["example MA", "example.csv", { format: "MA" }],
  ["example out GHz", "example.csv", { outputUnit: "GHz" }],
  ["example out Hz", "example.csv", { outputUnit: "Hz" }],
  ["example out kHz", "example.csv", { outputUnit: "kHz" }],
  ["example in kHz (override)", "example.csv", { inputUnit: "kHz" }],
  ["example z0 300", "example.csv", { z0: 300 }],
  ["example MA out GHz", "example.csv", { format: "MA", outputUnit: "GHz" }],
  ["bad_row", "bad_row.csv", {}],
  ["bad_cols", "bad_cols.csv", {}],
  ["mmana_comma", "mmana_comma.csv", {}],
  ["mmana_comma MA", "mmana_comma.csv", { format: "MA" }],
  ["mmana_semicolon", "mmana_semicolon.csv", {}],
  ["mmana_semicolon out Hz", "mmana_semicolon.csv", { outputUnit: "Hz" }],
];

for (const [label, file, over] of cases) {
  compare(label, path.join(inputs, file), Object.assign({}, base, over, { fileName: file }));
}

// Примеры из репозитория автора.
for (const file of fs.readdirSync(repoExamples)) {
  if (file.endsWith(".csv")) {
    compare("examples/" + file, path.join(repoExamples, file),
      Object.assign({}, base, { fileName: file }));
    compare("examples/" + file + " MA", path.join(repoExamples, file),
      Object.assign({}, base, { format: "MA", fileName: file }));
  }
}

// Граничные случаи ошибок (проверяем точность текстов).
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "s1p-test-"));
function writeTmp(name, content) {
  const p = path.join(tmp, name);
  fs.writeFileSync(p, content);
  return p;
}
const edge = [
  ["пустой файл", writeTmp("empty.csv", ""), {}],
  ["одна строка", writeTmp("one.csv", "Freq(MHz),R(Ohm),jX(Ohm)\n"), {}],
  ["z0 = 0", path.join(inputs, "example.csv"), { z0: 0 }],
  ["z0 < 0", path.join(inputs, "example.csv"), { z0: -50 }],
  ["z0 = NaN", path.join(inputs, "example.csv"), { z0: "nan" }],
  ["формат X", path.join(inputs, "example.csv"), { format: "X" }],
  ["выходные единицы TГц", path.join(inputs, "example.csv"), { outputUnit: "THz" }],
  ["входные единицы МГц", path.join(inputs, "example.csv"), { inputUnit: "MHzs" }],
  ["частота 0", writeTmp("zerofreq.csv", "Freq(MHz),R(Ohm),jX(Ohm)\n0,50,0\n"), {}],
  ["NaN в данных", writeTmp("nan.csv", "Freq(MHz),R(Ohm),jX(Ohm)\n140,nan,0\n"), {}],
  ["Z + Z0 = 0", writeTmp("zz0.csv", "Freq(MHz),R(Ohm),jX(Ohm)\n140,-50,0\n"), {}],
  ["Inf в данных", writeTmp("inf.csv", "Freq(MHz),R(Ohm),jX(Ohm)\n140,inf,0\n"), {}],
];
for (const [label, file, over] of edge) {
  compare(label, file, Object.assign({}, base, over, { fileName: path.basename(file) }));
}

// Стресс: случайные значения с высокой точностью - проверка совпадения
// арифметики и форматирования чисел (деление комплексов, %.12g, MA).
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rnd = mulberry32(20261222);
let stress = "Freq(kHz);R(Ohm);jX(Ohm)\n";
for (let i = 0; i < 400; i++) {
  const f = 1e5 + rnd() * 1e7;
  const r = 0.001 + rnd() * 1000;
  const x = (rnd() - 0.5) * 2000;
  stress += f.toPrecision(17) + ";" + r.toPrecision(17) + ";" + x.toPrecision(17) + "\n";
}
const stressPath = writeTmp("stress.csv", stress);
compare("стресс 400 строк (RI)", stressPath, Object.assign({}, base, { fileName: "stress.csv" }));
compare("стресс 400 строк (MA, ГГц)", stressPath,
  Object.assign({}, base, { format: "MA", outputUnit: "GHz", fileName: "stress.csv" }));
compare("стресс 400 строк (z0=123.456)", stressPath,
  Object.assign({}, base, { z0: 123.456, fileName: "stress.csv" }));

console.log(failed ? "\nПровалено: " + failed : "\nВсе тесты пройдены.");
process.exit(failed ? 1 : 0);
