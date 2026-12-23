import test from "node:test";
import assert from "node:assert/strict";
import {
  parseS1P,
  estimateCharacteristicImpedance,
  findResonances,
  fitVF,
  analyzeCableMeasurements,
  C_LIGHT,
} from "../site/cable/cable-core.mjs";

const C = (re = 0, im = 0) => ({ re, im });
const add = (a, b) => C(a.re + b.re, a.im + b.im);
const sub = (a, b) => C(a.re - b.re, a.im - b.im);
const mul = (a, b) => C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const div = (a, b) => {
  const d = b.re * b.re + b.im * b.im;
  return C((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};
const abs = (z) => Math.hypot(z.re, z.im);

function lineInputImpedance(zc, tanh, load) {
  return div(mul(zc, add(load, mul(zc, tanh))), add(zc, mul(load, tanh)));
}
function syntheticTerminations(freqs, capacitancePf = 0, inductanceNh = 0) {
  const zc = C(75, 0);
  const t = [C(.3,.2), C(.25,.18), C(.2,.15)];
  const zOpen = [];
  const zShort = [];
  for (let i=0;i<freqs.length;i++) {
    const w=2*Math.PI*freqs[i];
    const loadOpen=capacitancePf ? C(0,-1/(w*capacitancePf*1e-12)) : null;
    const loadShort=C(0,w*inductanceNh*1e-9);
    zOpen.push(loadOpen ? lineInputImpedance(zc,t[i],loadOpen) : div(zc,t[i]));
    zShort.push(lineInputImpedance(zc,t[i],loadShort));
  }
  return {zOpen,zShort};
}
function gammaFromZ(z, reference = 50) {
  return div(sub(z,C(reference,0)), add(z,C(reference,0)));
}
function makeS1P(frequenciesHz, impedances, unit = "MHz") {
  const scale = unit === "MHz" ? 1e6 : 1;
  const rows = frequenciesHz.map((f,i)=>{
    const gamma=gammaFromZ(impedances[i]);
    return `${(f/scale).toFixed(9)} ${gamma.re.toPrecision(14)} ${gamma.im.toPrecision(14)}`;
  });
  return `! synthetic test\n# ${unit} S RI R 50\n${rows.join("\n")}\n`;
}

test("Touchstone RI parser converts S11 into complex impedance", () => {
  const parsed = parseS1P("# MHz S RI R 50\n10 0 0\n20 0.5 0\n30 0 0.5\n", "test.s1p");
  assert.equal(parsed.pointCount, 3);
  assert.equal(parsed.referenceOhm, 50);
  assert.ok(Math.abs(parsed.z[0].re - 50) < 1e-12);
  assert.ok(Math.abs(parsed.z[1].re - 150) < 1e-12);
  assert.ok(Math.abs(parsed.z[2].re - 30) < 1e-10);
  assert.ok(Math.abs(parsed.z[2].im - 40) < 1e-10);
});

test("Touchstone MA and DB formats are decoded", () => {
  const ma = parseS1P("# MHz S MA R 50\n1 1 0\n2 0.5 90\n3 0.25 -180\n", "ma.s1p");
  assert.ok(Math.abs(ma.gamma[0].re - 1) < 1e-12);
  assert.ok(Math.abs(ma.gamma[1].im - 0.5) < 1e-12);
  assert.ok(Math.abs(ma.gamma[2].re + 0.25) < 1e-12);
  const db = parseS1P("# GHz S DB R 75\n1 -6.020599913 0\n2 -6.020599913 90\n3 -6.020599913 180\n", "db.s1p");
  assert.ok(Math.abs(abs(db.gamma[0]) - 0.5) < 1e-8);
  assert.equal(db.frequencies[0], 1e9);
  assert.equal(db.referenceOhm, 75);
});

test("Touchstone v2 one-port reference and Network Data section are read", () => {
  const data = `[Version] 2.0\n# MHz S RI R 50\n[Number of Ports] 1\n[Reference] 75\n[Network Data]\n1 0 0\n2 0.1 0\n3 0.2 0\n[End]\n`;
  const parsed = parseS1P(data, "v2.s1p");
  assert.equal(parsed.referenceOhm, 75);
  assert.equal(parsed.pointCount, 3);
});

test("Parser rejects wrong port count, unordered frequency and incomplete records", () => {
  assert.throws(() => parseS1P("[Number of Ports] 2\n# MHz S RI R 50\n1 0 0\n2 0 0\n3 0 0", "two.s1p"), /одним портом/);
  assert.throws(() => parseS1P("# MHz S RI R 50\n1 0 0\n1 0 0\n2 0 0", "unordered.s1p"), /строго возрастать/);
  assert.throws(() => parseS1P("# MHz S RI R 50\n1 0 0\n2 0", "broken.s1p"), /неполная запись/);
});

test("Z0 estimate recovers 75 ohms for ideal and parasitic terminations", () => {
  const f = [145e6,146e6,147e6];
  for (const [cp,ls] of [[0,0],[.3,0],[0,1.2],[.3,1.2]]) {
    const {zOpen,zShort}=syntheticTerminations(f,cp,ls);
    const result=estimateCharacteristicImpedance(zOpen,zShort,f,cp,ls);
    for (const value of result) {
      assert.ok(Math.abs(value.re-75)<1e-7, `${cp}/${ls}: ${JSON.stringify(value)}`);
      assert.ok(Math.abs(value.im)<1e-7);
    }
  }
});

test("Resonance finder detects both interpolated and exact positive-slope zeros", () => {
  const found = findResonances([1,2,3,4,5], [C(10,-1),C(10,0),C(10,1),C(10,-1),C(10,1)], 100);
  assert.equal(found.resonances.length, 2);
  assert.ok(Math.abs(found.resonances[0].frequency-2)<1e-12);
  assert.ok(Math.abs(found.resonances[1].frequency-4.5)<1e-12);
});

test("VF regression recovers known equally spaced resonance series", () => {
  const length = 1.25;
  const vf = 0.78;
  const deltaF = vf*C_LIGHT/(2*length);
  const resonances = Array.from({length:7},(_,i)=>({frequency:120e6+i*deltaF}));
  const fit = fitVF(resonances,length);
  assert.ok(Math.abs(fit.vf-vf)<1e-12);
  assert.ok(Math.abs(fit.deltaF-deltaF)<1e-6);
  assert.ok(fit.reliable);
  assert.ok(fit.r2>0.999999999);
});

test("Full two-file analysis recovers 75-ohm Z0 and known cable VF", () => {
  const cableLength = 0.92;
  const expectedVF = 0.70;
  const zc = 75;
  const fStart = 80.123e6;
  const fStop = 1200.123e6;
  const count = 5601;
  const frequencies = Array.from({length:count},(_,i)=>fStart+(fStop-fStart)*i/(count-1));
  const zOpen=[];
  const zShort=[];
  for (const f of frequencies) {
    const theta=2*Math.PI*f*cableLength/(expectedVF*C_LIGHT);
    const tan=Math.tan(theta);
    zOpen.push(C(0,-zc/tan));
    zShort.push(C(0,zc*tan));
  }
  const open=parseS1P(makeS1P(frequencies,zOpen),"open.s1p");
  const short=parseS1P(makeS1P(frequencies,zShort),"short.s1p");
  const result=analyzeCableMeasurements(open,short,{
    cableLength, fMinMHz:80, fMaxMHz:1200, smithRadius:.35,
    openCapacitancePf:0, shortInductanceNh:0,
  });
  assert.ok(Math.abs(result.z0Stats.medianRe-zc)<0.02, `${result.z0Stats.medianRe}`);
  assert.ok(Math.abs(result.z0Stats.medianAbs-zc)<0.02, `${result.z0Stats.medianAbs}`);
  assert.ok(Math.abs(result.vfStats.vf-expectedVF)<0.001, `${result.vfStats.vf}`);
  assert.ok(result.openResonances.length>=4);
  assert.ok(result.shortResonances.length>=4);
  assert.equal(result.detailRows.length,result.freqs.length);
  assert.equal(result.resonanceRows.length,result.openResonances.length+result.shortResonances.length);
});

test("Different frequency grids are interpolated onto the selected common grid", () => {
  const f1=Array.from({length:121},(_,i)=>(100+i*2)*1e6);
  const f2=Array.from({length:241},(_,i)=>(100+i)*1e6);
  const z1=f1.map((f)=>C(70+f/1e9, 2));
  const z2=f2.map((f)=>C(70+f/1e9, 2));
  const open=parseS1P(makeS1P(f1,z1),"open.s1p");
  const short=parseS1P(makeS1P(f2,z2),"short.s1p");
  const result=analyzeCableMeasurements(open,short,{cableLength:1,fMinMHz:100,fMaxMHz:340,smithRadius:.35});
  assert.match(result.metadata.gridNote,/КЗ интерполировано на сетку ХХ/);
  assert.equal(result.freqs.length,121);
});
