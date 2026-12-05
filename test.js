// Тесты формул калькулятора. Запуск: node test.js
// Формулы живут в index.html внутри <script id="calc">, чтобы страница была одним файлом.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const html = fs.readFileSync(__dirname + '/index.html', 'utf8');
const m = html.match(/<script id="calc">([\s\S]*?)<\/script>/);
if (!m) throw new Error('В index.html нет блока <script id="calc">');
const ctx = { console };
vm.runInNewContext(m[1], ctx);
const C = ctx.LLMCalc;

const GB = 1024 ** 3;
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} ≉ ${b} (±${tol})`);

const tests = [];
const test = (name, fn) => tests.push({ name, fn });

// Модели-стенды
const llama8b = { params: 8.03e9, active: 8.03e9, layers: 32, kvHeads: 8, headDim: 128, hidden: 4096 };
const deepseek = { params: 671e9, active: 37e9, layers: 61, kvHeads: 1, headDim: 576, hidden: 7168, kvFactor: 1 };
const gemma27 = { params: 27e9, active: 27e9, layers: 62, kvHeads: 16, headDim: 128, hidden: 5376, localRatio: 5 / 6, window: 1024 };

test('веса: параметры × бит на вес / 8', () => {
  near(C.weightsBytes(8e9, 4.85), 4.85e9, 1, 'Q4_K_M 8B');
  near(C.weightsBytes(8e9, 16), 16e9, 1, 'FP16 8B');
});

test('KV на токен для плотной модели с GQA', () => {
  // 2 × 32 слоя × 8 голов × 128 × 2 байта = 131072 байт
  assert.strictEqual(C.kvBytesPerToken(llama8b, 16, 8192), 131072);
  assert.strictEqual(C.kvBytesPerToken(llama8b, 8, 8192), 65536);
});

test('KV на токен для MLA (DeepSeek): один вектор на слой, не пара', () => {
  // 1 × 61 × 1 × 576 × 2 = 70272
  assert.strictEqual(C.kvBytesPerToken(deepseek, 16, 8192), 70272);
});

test('KV для скользящего окна: локальные слои хранят не больше окна', () => {
  const full = 2 * 62 * 16 * 128 * 2; // 507904 на токен без окна
  // при ctx 8192 глобальные 1/6 слоёв держат весь контекст, локальные 5/6 — только 1024
  const expected = full * (1 / 6 + (5 / 6) * (1024 / 8192));
  near(C.kvBytesPerToken(gemma27, 16, 8192), expected, 1, 'gemma окно');
  // при ctx меньше окна — как без окна
  near(C.kvBytesPerToken(gemma27, 16, 512), full, 1, 'gemma малый ctx');
});

test('KV только в части слоёв (гибриды: Qwen 3.5+, Nemotron 3, Kimi K3)', () => {
  const hybrid = { ...llama8b, layers: 64, kvLayers: 16 };
  // 2 × 16 × 8 × 128 × 2 = 65536
  assert.strictEqual(C.kvBytesPerToken(hybrid, 16, 8192), 65536);
});

test('KV со сжатием (DeepSeek V4: 10 % от обычного MLA)', () => {
  const v4 = { ...deepseek, kvScale: 0.1 };
  near(C.kvBytesPerToken(v4, 16, 8192), 7027.2, 0.01, 'v4');
});

test('полная память: веса + KV + накладные', () => {
  const r = C.memoryNeeded({ model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16 });
  near(r.weights, 8.03e9 * 4.85 / 8, 1, 'веса');
  near(r.kv, 131072 * 8192, 1, 'kv');
  assert.ok(r.overhead > 0.5 * GB, 'накладные не меньше полугигабайта');
  near(r.total, r.weights + r.kv + r.overhead, 1, 'сумма');
});

test('скорость генерации ограничена пропускной способностью', () => {
  // 1000 ГБ/с × 0.7 / (8B × 4.85 бит + KV 8192 токенов) ≈ 117 ток/с
  const bytes = C.bytesPerGeneratedToken({ model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16 });
  near(bytes, 8.03e9 * 4.85 / 8 + 131072 * 8192, 1, 'байт на токен');
  near(C.genTokPerSec(1000, bytes), 1000e9 * 0.7 / bytes, 0.01, 'tps');
});

test('MoE: скорость считается по активным параметрам', () => {
  const bytes = C.bytesPerGeneratedToken({ model: deepseek, bpw: 4.85, ctx: 0, kvBits: 16 });
  near(bytes, 37e9 * 4.85 / 8, 1, 'активные байты');
});

test('обработка промпта ограничена вычислениями', () => {
  // 165 TFLOPS × 0.5 / (2 × 8.03e9) ≈ 5137 ток/с
  near(C.prefillTokPerSec(165, llama8b), 165e12 * 0.5 / (2 * 8.03e9), 1, 'prefill');
});

test('требуемая пропускная способность и TFLOPS под цель', () => {
  near(C.requiredBandwidthGBs(5e9, 10), 5e9 * 10 / 0.7 / 1e9, 0.01, 'ГБ/с');
  near(C.requiredBandwidthGBs(5e9, 10, 0.05), 5e9 / 0.05 / 0.7 / 1e9, 0.01, 'с задержкой 50 мс остаётся 50 мс на чтение');
  assert.strictEqual(C.requiredBandwidthGBs(5e9, 10, 0.1), Infinity, 'цель быстрее задержки — недостижима');
  // 4096 токенов за 10 с при 8B: (2 × 8e9 + внимание 2 × 4096 × 32 × 4096) × 409.6 / 0.5 ≈ 14.0 TFLOPS
  near(C.requiredTflops(llama8b, 4096, 10), (2 * 8.03e9 + 2 * 4096 * 32 * 4096) * 409.6 / 0.5 / 1e12, 0.01, 'TFLOPS');
});

test('доступная память: Mac отдаёт GPU 2/3 до 36 ГБ и 3/4 выше', () => {
  near(C.usableMemoryBytes({ unified: true, memGB: 16 }), 16 * GB * 2 / 3, 1, '16 ГБ');
  near(C.usableMemoryBytes({ unified: true, memGB: 64 }), 64 * GB * 3 / 4, 1, '64 ГБ');
  near(C.usableMemoryBytes({ unified: false, memGB: 24 }), 24 * GB, 1, 'дискретная');
});

test('влезает целиком — скорость по памяти ускорителя', () => {
  const hw = { unified: false, memGB: 24, bandwidthGBs: 1000, tflops: 165, sysMemGB: 32, sysBandwidthGBs: 80 };
  const cfg = { model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16 };
  const f = C.fit(cfg, hw);
  assert.strictEqual(f.status, 'fits');
  near(f.gpuFraction, 1, 1e-9, 'доля на GPU');
  // время на токен = байты / (пропускная × 0,7) + слои × задержка на слой
  near(f.genTps, 1 / (C.bytesPerGeneratedToken(cfg) / (1000e9 * 0.7) + C.stepLatencySec(llama8b, hw)), 0.01, 'tps');
  assert.ok(f.genTps < C.genTokPerSec(1000, C.bytesPerGeneratedToken(cfg)), 'задержка на слой отнимает скорость');
});

test('не влезает в VRAM, но влезает в VRAM+ОЗУ — частичная выгрузка', () => {
  const hw = { unified: false, memGB: 8, bandwidthGBs: 1000, tflops: 165, sysMemGB: 32, sysBandwidthGBs: 80 };
  const cfg = { model: llama8b, bpw: 8.5, ctx: 4096, kvBits: 16 }; // ~8.5 ГБ весов
  const f = C.fit(cfg, hw);
  assert.strictEqual(f.status, 'offload');
  assert.ok(f.gpuFraction > 0 && f.gpuFraction < 1, 'часть на GPU');
  // время на токен = доля_gpu × байт / bw_gpu + доля_cpu × байт / bw_cpu
  const bytes = C.bytesPerGeneratedToken(cfg);
  const t = f.gpuFraction * bytes / (1000e9 * 0.7) + (1 - f.gpuFraction) * bytes / (80e9 * 0.7) + C.stepLatencySec(llama8b, hw, true);
  near(f.genTps, 1 / t, 0.01, 'tps при выгрузке');
  const onlyGpu = C.genTokPerSec(1000, bytes), onlySys = C.genTokPerSec(80, bytes);
  assert.ok(f.genTps < onlyGpu && f.genTps > onlySys, 'между чистым GPU и чистой ОЗУ');
});

test('не влезает никуда', () => {
  const hw = { unified: false, memGB: 8, bandwidthGBs: 1000, tflops: 165, sysMemGB: 8, sysBandwidthGBs: 80 };
  const f = C.fit({ model: llama8b, bpw: 16, ctx: 32768, kvBits: 16 }, hw); // ~22 ГБ против 8 + 8×0.85
  assert.strictEqual(f.status, 'nofit');
});

test('единая память: нет выгрузки, либо влезает, либо нет', () => {
  const hw = { unified: true, memGB: 16, bandwidthGBs: 120, tflops: 4.6 };
  assert.strictEqual(C.fit({ model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16 }, hw).status, 'fits');
  assert.strictEqual(C.fit({ model: llama8b, bpw: 16, ctx: 8192, kvBits: 16 }, hw).status, 'nofit');
});

test('максимальный контекст, который поместится', () => {
  const hw = { unified: false, memGB: 24, bandwidthGBs: 1000, tflops: 165, sysMemGB: 32, sysBandwidthGBs: 80 };
  const cfg = { model: llama8b, bpw: 4.85, kvBits: 16 };
  const mx = C.maxContext(cfg, hw);
  assert.ok(mx > 100000, `ожидали >100k, получили ${mx}`);
  // при этом контексте память ещё влезает, а при +10% — нет
  assert.strictEqual(C.fit({ ...cfg, ctx: mx }, hw).status, 'fits');
  assert.notStrictEqual(C.fit({ ...cfg, ctx: Math.round(mx * 1.1) }, hw).status, 'fits');
});

test('вердикт: удобно / терпимо / не годится', () => {
  const goal = { genTps: 10, promptTokens: 4096, promptSeconds: 10 };
  assert.strictEqual(C.verdict({ status: 'fits', genTps: 50, prefillTps: 2000 }, goal), 'good');
  assert.strictEqual(C.verdict({ status: 'fits', genTps: 6, prefillTps: 2000 }, goal), 'ok');
  assert.strictEqual(C.verdict({ status: 'fits', genTps: 50, prefillTps: 200 }, goal), 'ok'); // 20 с на промпт
  assert.strictEqual(C.verdict({ status: 'offload', genTps: 3, prefillTps: 100 }, goal), 'bad');
  assert.strictEqual(C.verdict({ status: 'nofit' }, goal), 'bad');
});

// --- диагностика узкого места и рекомендации
const rtx4090 = { unified: false, memGB: 24, bandwidthGBs: 1008, tflops: 165, sysMemGB: 64, sysBandwidthGBs: 90, sysTflops: 1 };
const goal = { genTps: 10, promptTokens: 4096, promptSeconds: 10 };

test('диагностика: не влезает — узкое место память, подсказан самый качественный влезающий квант', () => {
  const d = C.diagnose({ model: llama8b, bpw: 16, ctx: 8192, kvBits: 16 }, { ...rtx4090, memGB: 12, sysMemGB: 4 }, goal);
  assert.strictEqual(d.bottleneck, 'memory');
  // FP16 (16 ГБ) не влезает в 12, Q8_0 (8.5 ГБ) — влезает
  assert.strictEqual(d.bestQuantFits, 'Q8_0');
  assert.ok(d.bestQuantMeetsTarget === 'Q8_0', 'Q8 и в цель по скорости попадает');
});

test('диагностика: ничего не влезает — bestQuantFits пустой', () => {
  const d = C.diagnose({ model: { ...llama8b, params: 405e9, active: 405e9 }, bpw: 4.85, ctx: 8192, kvBits: 16 }, { ...rtx4090, sysMemGB: 16 }, goal);
  assert.strictEqual(d.bottleneck, 'memory');
  assert.strictEqual(d.bestQuantFits, null);
});

test('диагностика: MoE с выгрузкой — скорость упирается в ОЗУ по активным весам и остаётся пригодной', () => {
  const qwen235 = { params: 235e9, active: 22e9, layers: 94, kvHeads: 4, headDim: 128, hidden: 4096 };
  const cfg = { model: qwen235, bpw: 4.85, ctx: 8192, kvBits: 16 };
  const hw = { ...rtx4090, sysMemGB: 192 };
  assert.strictEqual(C.fit(cfg, hw).status, 'offload');
  const d = C.diagnose(cfg, hw, goal);
  assert.strictEqual(d.bottleneck, 'offload');
  // ≈ 90 ГБ/с × 0.7 ÷ (22B × 4.85/8) с поправкой на KV с GPU
  near(d.expertOffloadTps, 90e9 * 0.7 / (22e9 * 4.85 / 8), 0.2, 'формула');
  // плотная модель того же размера при той же выгрузке была бы на порядок медленнее
  const dense = C.fit({ ...cfg, model: { ...qwen235, active: 235e9 } }, hw);
  assert.ok(d.expertOffloadTps > 5 * dense.genTps, `${d.expertOffloadTps} против плотной ${dense.genTps}`);
});

test('диагностика: плотная модель с выгрузкой — совета про экспертов нет', () => {
  const d = C.diagnose({ model: llama8b, bpw: 8.5, ctx: 4096, kvBits: 16 }, { ...rtx4090, memGB: 8 }, goal);
  assert.strictEqual(d.bottleneck, 'offload');
  assert.strictEqual(d.expertOffloadTps, null);
});

test('диагностика: влезает, но медленно — пропускная способность; подсказан квант под цель', () => {
  const l70 = { params: 70.6e9, active: 70.6e9, layers: 80, kvHeads: 8, headDim: 128, hidden: 8192 };
  const m4pro = { unified: true, memGB: 64, bandwidthGBs: 273, tflops: 9.2 };
  const d = C.diagnose({ model: l70, bpw: 4.85, ctx: 8192, kvBits: 16 }, m4pro, { ...goal, genTps: 5 });
  assert.strictEqual(d.bottleneck, 'bandwidth');
  // плотная: задержка 80 слоёв × 0,19 × 0,2 мс; Q4_K_M ~4,4 ток/с, Q3_K_M ~5,4 → под цель 5 подходит Q3_K_M
  assert.strictEqual(d.bestQuantMeetsTarget, 'Q3_K_M');
});

test('диагностика: генерация в норме, промпт медленный — вычисления', () => {
  const l70 = { params: 70.6e9, active: 70.6e9, layers: 80, kvHeads: 8, headDim: 128, hidden: 8192 };
  const m2ultra = { unified: true, memGB: 192, bandwidthGBs: 800, tflops: 27 };
  const d = C.diagnose({ model: l70, bpw: 4.85, ctx: 8192, kvBits: 16 }, m2ultra, goal);
  assert.strictEqual(d.bottleneck, 'compute');
  assert.ok(d.promptSec > goal.promptSeconds);
});

test('диагностика: всё в норме — узкого места нет, есть запас по качеству', () => {
  const d = C.diagnose({ model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16 }, rtx4090, goal);
  assert.strictEqual(d.bottleneck, 'none');
  assert.strictEqual(d.bestQuantMeetsTarget, 'FP16', 'на 4090 8B влезает даже FP16 и держит цель');
  assert.ok(d.kvShare < 0.5, 'KV не доминирует');
});

test('диагностика: Mac — совет поднять лимит GPU, если модель влезает в 90 % памяти', () => {
  const m4 = { unified: true, memGB: 16, bandwidthGBs: 120, tflops: 4.6 };
  // 8B Q8 при 32k: ~14.2 ГБ; лимит по умолчанию 2/3 от 16 = 10.7 ГБ — не влезает, а в 90 % (14.4 ГБ) влезает
  const d = C.diagnose({ model: llama8b, bpw: 8.5, ctx: 32768, kvBits: 16 }, m4, goal);
  assert.strictEqual(d.bottleneck, 'memory');
  assert.strictEqual(d.macWiredLimitHelps, true);
  const d2 = C.diagnose({ model: llama8b, bpw: 16, ctx: 8192, kvBits: 16 }, m4, goal);
  assert.strictEqual(d2.macWiredLimitHelps, false);
});

test('диагностика: KV Q8 спасает, когда не хватает чуть-чуть', () => {
  // 8B Q4 ctx 128k: веса 4.9 ГБ + KV 16 ГБ = не влезает в 16 ГБ, с KV Q8 (8 ГБ) — влезает
  const hw = { ...rtx4090, memGB: 16, sysMemGB: 4 };
  const d = C.diagnose({ model: llama8b, bpw: 4.85, ctx: 131072, kvBits: 16 }, hw, goal);
  assert.strictEqual(d.bottleneck, 'memory');
  assert.strictEqual(d.kvQ8Fits, true);
  assert.ok(d.kvShare > 0.5, 'KV доминирует');
});

test('оценка слоёв для своей модели по числу параметров', () => {
  assert.strictEqual(C.estimateLayers(8e9), 32);
  assert.strictEqual(C.estimateLayers(70e9), 80);
  const mid = C.estimateLayers(30e9);
  assert.ok(mid > 32 && mid < 80, `30B → ${mid}`);
});

test('пресеты моделей и железа заполнены', () => {
  assert.ok(C.MODELS.length >= 110, `моделей мало: ${C.MODELS.length}`);
  assert.ok(C.HARDWARE.length >= 80, `железа мало: ${C.HARDWARE.length}`);
  for (const m of C.MODELS) {
    for (const k of ['family', 'name', 'params', 'active', 'layers', 'kvHeads', 'headDim', 'hidden', 'maxCtx']) assert.ok(m[k] !== undefined, `${m.name}: нет ${k}`);
    assert.ok(m.active <= m.params, `${m.name}: активных больше общих`);
    assert.ok(m.layers >= 8 && m.layers <= 160, `${m.name}: странное число слоёв ${m.layers}`);
    if (m.kvLayers !== undefined) assert.ok(m.kvLayers > 0 && m.kvLayers <= m.layers, `${m.name}: kvLayers вне диапазона`);
    if (m.kvScale !== undefined) assert.ok(m.kvScale > 0 && m.kvScale <= 1, `${m.name}: kvScale вне диапазона`);
    assert.ok(m.kvHeads * m.headDim <= m.hidden * 2, `${m.name}: KV шире скрытого слоя`);
  }
  const names = C.MODELS.map(m => m.name);
  assert.strictEqual(new Set(names).size, names.length, 'имена моделей повторяются');
  for (const h of C.HARDWARE) {
    for (const k of ['name', 'group', 'memGB', 'bandwidthGBs', 'tflops', 'unified']) assert.ok(h[k] !== undefined, `${h.name}: нет ${k}`);
    if (h.unified) assert.ok(Array.isArray(h.memOptions) && h.memOptions.includes(h.memGB), `${h.name}: у единой памяти нет вариантов объёма`);
    assert.ok(h.bandwidthGBs > 0 && h.bandwidthGBs < 10000 && h.tflops > 0, `${h.name}: странные числа`);
  }
  const hnames = C.HARDWARE.map(h => h.name);
  assert.strictEqual(new Set(hnames).size, hnames.length, 'имена железа повторяются');
  for (const g of ['Apple · текущие Mac', 'Коробки NVIDIA GB10', 'Коробки AMD Strix Halo', 'NVIDIA Jetson']) assert.ok(C.HARDWARE.some(h => h.group === g), `нет группы ${g}`);
  assert.ok(C.QUANTS.Q4_K_M.bpw > 4 && C.QUANTS.Q4_K_M.bpw < 5.5, 'Q4_K_M ≈ 4.85 бит');
});

test('обновление 01.11.2026: новые модели и поправки железа', () => {
  const M = n => C.MODELS.find(m => m.name.startsWith(n));
  const H = n => C.HARDWARE.find(h => h.name === n);
  for (const n of ['Mistral Large 4', 'MiniMax-M3.1-Flash', 'Ling-3.0-flash', 'LFM3 1.7B', 'Nemotron-Labs Dory 4B']) assert.ok(M(n), `нет модели ${n}`);
  assert.strictEqual(M('Mistral Large 4').kvFactor, 1, 'Mistral Large 4 — MLA');
  assert.strictEqual(M('Ling-3.0-flash').kvLayers, 7, 'Ling 3.0: MLA только в каждом шестом слое');
  // LFM3: KV держат 11 слоёв из 24, из них 5 — окно 256
  const lfm = M('LFM3 1.7B');
  assert.ok(lfm.kvLayers === 11 && lfm.window === 256, 'LFM3: 6 полных + 5 оконных слоёв');
  assert.strictEqual(H('Qualcomm Snapdragon X2 Elite').bandwidthGBs, 152, 'X2 Elite: 128 бит × 9523 МТ/с');
  assert.ok(H('NVIDIA DGX Spark').memOptions.includes(64), 'DGX Spark 64 ГБ с 23.10.2026');
  assert.ok(H('Arc Pro B70 32 ГБ'), 'нет Arc Pro B70');
  assert.ok(H('Framework Desktop (AI Max+ PRO 495, 192 ГБ)')?.bandwidthGBs === 273, 'нет Gorgon Halo 192 ГБ');
});

// --- Оболочки (движки вывода) и режимы размещения, 01.11.2026
const moe120 = { params: 120e9, active: 6e9, layers: 48, kvHeads: 2, headDim: 256, hidden: 2560, kvLayers: 12 };
const rtx5070 = { unified: false, vendor: 'nvidia', memGB: 12, bandwidthGBs: 672, tflops: 123, sysMemGB: 64, sysBandwidthGBs: 90 };
const mac128 = { unified: true, vendor: 'apple', memGB: 128, bandwidthGBs: 614, tflops: 40 };

test('оболочки: у каждой подпись, платформы и режимы', () => {
  for (const k of ['llama.cpp', 'mlx', 'vllm', 'ktrans', 'strata', 'stream']) {
    const e = C.ENGINES[k];
    assert.ok(e && e.label && e.note && Array.isArray(e.modes) && Array.isArray(e.kv), `нет оболочки ${k}`);
  }
});

test('оболочки: совместимость с железом и моделью', () => {
  assert.ok(C.engineOk('mlx', moe120, mac128));
  assert.ok(!C.engineOk('mlx', moe120, rtx5070), 'MLX только на Mac');
  assert.ok(!C.engineOk('vllm', moe120, mac128), 'vLLM не для Mac');
  assert.ok(!C.engineOk('strata', moe120, rtx5070), 'Strata — только свои модели');
  assert.ok(C.engineOk('strata', { ...moe120, strata: true }, rtx5070));
  assert.ok(!C.engineOk('strata', { ...moe120, strata: true }, { ...rtx5070, memGB: 8 }), 'Strata: видеокарта от 12 ГБ');
  assert.ok(!C.engineOk('stream', llama8b, rtx5070), 'подкачка с SSD — только MoE');
});

test('доля памяти под GPU у единой памяти: своя у коробок (gpuShare)', () => {
  near(C.usableMemoryBytes({ unified: true, memGB: 128, gpuShare: 0.9 }), 128 * GB * 0.9, 1, 'GB10');
});

test('vLLM резервирует 10 % видеопамяти', () => {
  near(C.fit({ model: llama8b, bpw: 4.85, ctx: 4096, kvBits: 16, engine: 'vllm' }, rtx5070).usable, 12 * GB * 0.9, 1, 'usable');
});

test('эксперты в ОЗУ: внимание и общие веса на GPU, эксперты читаются через ОЗУ', () => {
  const cfg = { model: moe120, bpw: 3.35, ctx: 8192, kvBits: 16, engine: 'ktrans' };
  const f = C.fit(cfg, rtx5070);
  assert.strictEqual(f.status, 'experts');
  assert.ok(f.gpuNeed <= f.usable && f.ramNeed <= 64 * GB * 0.85, 'GPU и ОЗУ вмещают свои части');
  // на GPU остаётся место — часть экспертов кэшируется там, скорость не ниже «все эксперты через ОЗУ»
  const g = C.NON_EXPERT_SHARE, act = moe120.active * 3.35 / 8;
  const kv = C.kvBytesPerToken(moe120, 16, 8192) * 8192;
  const worst = 1 / (act * (1 - g) / (90e9 * C.BW_EFF) + (act * g + kv) / (672e9 * C.BW_EFF) + C.stepLatencySec(moe120, rtx5070, true, 'ktrans'));
  assert.ok(f.genTps >= worst * 0.999, `${f.genTps} < ${worst}`);
  assert.ok(f.genTps < C.genTokPerSec(672, C.bytesPerGeneratedToken(cfg)), 'медленнее, чем целиком на GPU');
});

test('задержка на слой: Mac 0,19 мс, видеокарты 0,09, при выгрузке плюс синхронизация оболочки', () => {
  near(C.stepLatencySec(llama8b, mac128), 32 * 0.19e-3 * 0.2, 1e-9, 'Mac, плотная');
  near(C.stepLatencySec(moe120, mac128), moe120.layers * 0.19e-3, 1e-9, 'Mac, MoE');
  near(C.stepLatencySec(llama8b, rtx5070), 32 * 0.09e-3 * 0.2, 1e-9, 'NVIDIA, плотная');
  assert.ok(C.stepLatencySec(llama8b, rtx5070, true, 'strata') < C.stepLatencySec(llama8b, rtx5070, true, 'llama.cpp'), 'Strata синхронизируется быстрее');
});

test('llama.cpp у MoE выбирает экспертов в ОЗУ, если это быстрее слоёв', () => {
  const f = C.fit({ model: moe120, bpw: 3.35, ctx: 8192, kvBits: 16, engine: 'llama.cpp' }, rtx5070);
  assert.strictEqual(f.status, 'experts');
  const dense = C.fit({ model: { ...llama8b, params: 30e9, active: 30e9 }, bpw: 4.85, ctx: 4096, kvBits: 16, engine: 'llama.cpp' }, rtx5070);
  assert.strictEqual(dense.status, 'offload', 'плотная модель — по слоям');
});

test('n-gram/Engram-таблицы уходят на SSD только в оболочках, которые это умеют', () => {
  const ng = { ...moe120, params: 171e9, ssdParams: 51e9, mtp: true, strata: true };
  const viaLlama = C.memoryNeeded({ model: ng, bpw: 4.5, ctx: 8192, kvBits: 16, engine: 'llama.cpp' });
  const viaMlx = C.memoryNeeded({ model: ng, bpw: 4.5, ctx: 8192, kvBits: 16, engine: 'mlx' });
  near(viaLlama.weights - viaMlx.weights, 51e9 * 4.5 / 8, 1, 'разница — таблица');
  near(viaMlx.ssd, 51e9 * 4.5 / 8, 1, 'таблица на диске');
});

test('MTP ускоряет генерацию там, где оболочка его поддерживает', () => {
  const m = { ...moe120, params: 30e9, mtp: true };
  const base = C.fit({ model: { ...m, mtp: false }, bpw: 4.85, ctx: 4096, kvBits: 16, engine: 'mlx' }, mac128).genTps;
  near(C.fit({ model: m, bpw: 4.85, ctx: 4096, kvBits: 16, engine: 'mlx' }, mac128).genTps, base * C.MTP_GAIN, 0.01, 'MLX/MTPLX');
  // llama.cpp на Metal: MTP пока в минусе — без ускорения
  near(C.fit({ model: m, bpw: 4.85, ctx: 4096, kvBits: 16, engine: 'llama.cpp' }, mac128).genTps, base, 0.01, 'llama.cpp на Mac');
});

test('подкачка экспертов с SSD: запускается, когда не влезает даже в ОЗУ, и упирается в диск', () => {
  const huge = { ...moe120, params: 400e9, active: 17e9 };
  const mac48 = { unified: true, vendor: 'apple', memGB: 48, bandwidthGBs: 400, tflops: 14, ssdGBs: 12 };
  assert.strictEqual(C.fit({ model: huge, bpw: 4.5, ctx: 4096, kvBits: 16, engine: 'mlx' }, mac48).status, 'nofit');
  const f = C.fit({ model: huge, bpw: 4.5, ctx: 4096, kvBits: 16, engine: 'stream' }, mac48);
  assert.strictEqual(f.status, 'ssd');
  assert.ok(f.genTps > 0.5 && f.genTps < 10, `ожидаются единицы ток/с, а не ${f.genTps}`);
});

test('лучшая оболочка: Flash-Next-подобная модель на 12 ГБ + 64 ГБ — Strata', () => {
  const ng = { ...moe120, params: 171e9, ssdParams: 51e9, mtp: true, strata: true };
  const best = C.bestEngine({ model: ng, bpw: 3, ctx: 8192, kvBits: 16 }, rtx5070);
  assert.strictEqual(best.engine, 'strata');
  assert.strictEqual(best.fit.status, 'experts');
  assert.strictEqual(C.bestEngine({ model: { ...moe120, params: 30e9, mtp: true }, bpw: 4.85, ctx: 4096, kvBits: 16 }, mac128).engine, 'mlx');
});

test('обработка промпта: внимание дорожает с длиной промпта', () => {
  const short = C.prefillTokPerSec(165, llama8b), long = C.prefillTokPerSec(165, llama8b, 32768);
  near(C.prefillTokPerSec(165, llama8b, 0), short, 1e-6, 'без длины — как раньше');
  // 8B: 2·8e9 = 16 GFLOP на токен + 2·4096·32·32768 ≈ 8.6 GFLOP на внимание
  near(short / long, 1 + 2 * 4096 * 32 * 32768 / (2 * 8.03e9), 0.01, 'доля внимания');
});

test('кванты и KV: реальные биты и формат', () => {
  near(C.QUANTS.MLX4.bpw, 4.5, 1e-9, 'MLX 4-bit g64');
  assert.strictEqual(C.QUANTS.MLX4.fmt, 'mlx');
  near(C.QUANTS.NVFP4.bpw, 4.5, 1e-9, 'NVFP4');
  near(C.QUANTS.IQ4_XS.bpw, 4.25, 1e-9, 'IQ4_XS');
  near(C.KV_QUANTS.Q8_0, 8.5, 1e-9, 'q8_0 KV 8.5 бит');
  near(C.KV_QUANTS.Q4_0, 4.5, 1e-9, 'q4_0 KV 4.5 бит');
});

// Сборки Qwen3.8-Flash-Next на MacBook Pro M5 Max 128 ГБ: замеры MTPLX 2.11.3 и Strata (mtplx.com, Strata docs/MAC.md, 01.11.2026)
const m5max128 = { ...C.HARDWARE.find(h => h.name.includes('MacBook Pro') && h.name.includes('M5 Max 40')), memGB: 128 };
const flashNext = C.MODELS.find(md => md.name.startsWith('Qwen3.8-Flash-Next'));
const rowOf = (rows, label) => rows.find(r => r.build.label === label);

test('сборки Flash-Next: биты из размера файла, 180 млрд параметров', () => {
  near(flashNext.params, 180e9, 1, 'параметров по карточке');
  const b = C.buildsFor(flashNext).find(x => x.label === 'Unsloth UD-Q4_K_XL');
  near(C.buildBpw(flashNext, b), 111.33 * 8 / 180, 1e-9, 'UD-Q4_K_XL');
  assert.strictEqual(C.buildsFor({ name: 'Llama 2 7B' }).length, 0);
});

test('сборки Flash-Next на M5 Max 128: MTPLX влезает до 262K и попадает в замер', () => {
  const rows = C.compareBuilds(flashNext, m5max128, { kvBits: 16, ctxs: [111616, 204800] });
  const opt = rowOf(rows, 'MTPLX Optimized Speed');
  assert.strictEqual(opt.engine, 'mlx');
  assert.strictEqual(opt.maxCtx, 262144);
  // замер: 61,8 ток/с на 109K, 50,3 на 200K
  near(opt.runs[0].fit.genTps, 61.8, 61.8 * 0.2, 'MTPLX 109K');
  near(opt.runs[1].fit.genTps, 50.3, 50.3 * 0.2, 'MTPLX 200K');
});

test('сборки Flash-Next на M5 Max 128: таблицы в памяти — только с sysctl, NVFP4 не для Mac', () => {
  const rows = C.compareBuilds(flashNext, m5max128, { kvBits: 16 });
  const plain = rowOf(rows, 'MLX 4-bit');
  assert.strictEqual(plain.runs[0].fit.status, 'nofit');
  assert.ok(plain.runs[0].raised, 'с поднятым лимитом GPU влезает');
  assert.strictEqual(rowOf(rows, 'NVIDIA NVFP4').engine, null);
  assert.strictEqual(rowOf(rows, 'Unsloth UD-Q4_K_XL').engine, 'strata');
});

test('Strata на M5 Max: Flash-Next UD-Q4_K_XL ≈ 94 ток/с, DeepSeek V4.1 2,25 бита — 13–18', () => {
  const f = C.fit({ model: flashNext, bpw: 111.33 * 8 / 180, ctx: 4096, kvBits: 16, engine: 'strata', promptTokens: 4096 }, m5max128);
  assert.strictEqual(f.status, 'fits');
  near(f.genTps, 94, 94 * 0.2, 'Flash-Next с MTP');
  const ds = C.MODELS.find(md => md.name.startsWith('DeepSeek V4.1 Flash'));
  const g = C.fit({ model: ds, bpw: 2.25, ctx: 32768, kvBits: 16, engine: 'strata', promptTokens: 4096 }, m5max128);
  assert.strictEqual(g.status, 'ssd');
  assert.ok(g.genTps >= 11 && g.genTps <= 20, `DeepSeek V4.1 на Strata: ${g.genTps}`);
});

test('сборки DeepSeek V4.1 на M5 Max 128: Engram отдельным файлом, Strata и ds4 по замерам', () => {
  const ds = C.MODELS.find(md => md.name.startsWith('DeepSeek V4.1 Flash'));
  const b = C.buildsFor(ds).find(x => x.label.startsWith('ISTA-DASLab IQ2_XS'));
  near(C.buildBpw(ds, b), 155.2 * 8 / 567, 0.01, 'биты основной части');
  const rows = C.compareBuilds(ds, m5max128, { kvBits: 16, ctxs: [32768] });
  const ista = rowOf(rows, b.label), ds4 = rowOf(rows, 'ds4 Q2 (antirez)');
  assert.strictEqual(ista.engine, 'strata');
  assert.strictEqual(ista.runs[0].fit.status, 'ssd');
  assert.ok(ista.runs[0].fit.genTps >= 11 && ista.runs[0].fit.genTps <= 20, `Strata: ${ista.runs[0].fit.genTps}`);
  near(ds4.runs[0].fit.genTps, 13.4, 13.4 * 0.2, 'ds4 Q2');
  // таблицы на SSD не входят в память, а при загрузке целиком — входят по своему размеру
  const cfg = { model: ds, bpw: 2.19, ctx: 4096, kvBits: 16, tablesBytes: 110.6e9 };
  near(C.memoryNeeded({ ...cfg, engine: 'llama.cpp' }).weights - C.memoryNeeded({ ...cfg, engine: 'strata' }).weights, 110.6e9, 1, 'Engram');
});

test('ds4 — только DeepSeek V4 и только Mac', () => {
  const ds = C.MODELS.find(md => md.name.startsWith('DeepSeek V4.1 Flash'));
  assert.ok(C.engineOk('ds4', ds, m5max128));
  assert.ok(!C.engineOk('ds4', flashNext, m5max128));
  assert.ok(!C.engineOk('ds4', ds, rtx5070));
});

test('сборки Qwen3.8 27B на M5 Max 128: MTPLX с MTP ×2,3–3,0 по замеру', () => {
  const q27 = C.MODELS.find(md => md.name.startsWith('Qwen3.8 27B'));
  const rows = C.compareBuilds(q27, m5max128, { kvBits: 16, ctxs: [4096] });
  near(rowOf(rows, 'MTPLX Optimized Quality').runs[0].fit.genTps, 40.6, 40.6 * 0.2, 'Optimized Quality');
  near(rowOf(rows, 'MTPLX Bare Speed').runs[0].fit.genTps, 65.2, 65.2 * 0.25, 'Bare Speed');
  assert.ok(rowOf(rows, 'MLX 8-bit').runs[0].fit.genTps < 20, 'без MTP 8 бит медленно');
});

test('оболочки: причина, по которой не запустится, и сравнение при одних условиях', () => {
  const q27 = C.MODELS.find(md => md.name.startsWith('Qwen3.8 27B'));
  assert.strictEqual(C.engineWhyNot('vllm', q27, m5max128), 'не для Mac');
  assert.strictEqual(C.engineWhyNot('mlx', q27, rtx5070), 'только Mac');
  assert.strictEqual(C.engineWhyNot('stream', q27, m5max128), 'только для MoE');
  assert.strictEqual(C.engineWhyNot('mlx', q27, m5max128), null);
  const rows = C.compareEngines({ model: q27, bpw: 4.5, ctx: 32768, kvBits: 16, promptTokens: 4096 }, m5max128);
  assert.strictEqual(rows.length, Object.keys(C.ENGINES).length, 'все оболочки в таблице');
  const firstOff = rows.findIndex(r => r.why);
  assert.ok(rows.slice(firstOff).every(r => r.why), 'не запускающиеся — в конце');
  const tps = k => rows.find(r => r.engine === k).fit.genTps;
  assert.ok(tps('mlx') > tps('llama.cpp') && tps('llama.cpp') > tps('ollama'), 'на Mac с Qwen: MLX > llama.cpp > Ollama');
  assert.strictEqual(rows[0].engine, C.bestEngine({ model: q27, bpw: 4.5, ctx: 32768, kvBits: 16, promptTokens: 4096 }, m5max128).engine, 'первая строка = «Авто»');
});

test('КПД оболочки: vLLM при одном запросе быстрее llama.cpp, Ollama медленнее; на Gemma Mac без поправки', () => {
  const q27 = C.MODELS.find(md => md.name.startsWith('Qwen3.8 27B'));
  const r5090 = C.HARDWARE.find(h => h.name.startsWith('RTX 5090'));
  const g = k => C.fit({ model: q27, bpw: 4.5, ctx: 4096, kvBits: 16, engine: k, mtp: false }, r5090).genTps;
  near(g('vllm') / g('llama.cpp'), 1.1, 0.001, 'vLLM');
  near(g('ollama') / g('llama.cpp'), 0.8, 0.001, 'Ollama');
  const gem = C.MODELS.find(md => md.name.startsWith('Gemma 4 31B'));
  const m = k => C.fit({ model: gem, bpw: 4.5, ctx: 4096, kvBits: 16, engine: k }, m5max128).genTps;
  near(m('llama.cpp'), m('mlx'), 1e-9, 'Gemma: MLX и llama.cpp вровень');
  assert.ok(C.buildsFor(q27).find(b => b.label === 'Ollama qwen3.8:27b').engines.includes('ollama'));
});

test('сверка с замерами: каждый в ±40 %, медиана расхождения до 12 %, у каждой оболочки — до 20 %', () => {
  const all = C.MEASURED.map(C.checkMeasured);
  assert.ok(all.every(Boolean), 'для каждого замера нашлись модель и железо');
  for (const x of all) assert.ok(Math.abs(x.dev) <= 0.4, `${x.engine} ${x.model} ${x.chip}: ${x.calcTps.toFixed(1)} против ${x.genTps}`);
  const med = a => { const b = a.map(Math.abs).sort((p, q) => p - q); return b[Math.floor(b.length / 2)]; };
  assert.ok(med(all.map(x => x.dev)) <= 0.12, `медиана ${med(all.map(x => x.dev))}`);
  for (const k of new Set(all.map(x => x.engine))) {
    const d = med(all.filter(x => x.engine === k).map(x => x.dev));
    assert.ok(d <= 0.2, `${k}: медиана ${d}`);
  }
});

// «Куда уходит память»: части полоски в порядке показа
const sumParts = (L, where) => L.parts.filter(p => p.where === where).reduce((s, p) => s + p.bytes, 0);

test('куда уходит память: влезает — веса, KV, служебное, запас и доля системы складываются во всю память', () => {
  const cfg = { model: llama8b, bpw: 4.85, ctx: 8192, kvBits: 16, engine: 'llama.cpp' };
  const hw = { unified: true, memGB: 32, bandwidthGBs: 400, tflops: 20 };
  const f = C.fit(cfg, hw), L = C.memoryLayout(cfg, hw, f);
  assert.deepStrictEqual(Array.from(L.parts, p => p.key), ['weights', 'kv', 'overhead', 'free', 'system']);   // Array.from — массив из vm-контекста
  near(sumParts(L, 'mem'), 32 * GB, 1, 'внутри памяти — ровно вся память');
  near(L.parts.find(p => p.key === 'system').bytes, 32 * GB / 3, 1, 'Mac 32 ГБ (до 36 ГБ) оставляет системе 1/3');
  const o = L.parts.find(p => p.key === 'overhead');
  near(o.sub.runtime + o.sub.tensors + o.sub.buffer, f.mem.overhead, 1, 'служебное = программа + служебные тензоры + буфер');
  assert.strictEqual(sumParts(L, 'out'), 0);
});

test('куда уходит память: не влезло — лишнее за пределами памяти, n-gram-таблицы MTPLX — на SSD', () => {
  const cfg = { model: llama8b, bpw: 16, ctx: 8192, kvBits: 16, engine: 'llama.cpp' };
  const hw = { unified: false, memGB: 8, bandwidthGBs: 1000, tflops: 165, sysMemGB: 32, sysBandwidthGBs: 80 };
  const f = C.fit(cfg, hw), L = C.memoryLayout(cfg, hw, f);
  assert.strictEqual(f.status, 'offload');
  near(sumParts(L, 'mem'), 8 * GB, 1, 'видеопамять занята целиком');
  near(L.parts.find(p => p.key === 'over').bytes, f.mem.total - f.usable, 1, 'сверх памяти = нужно − доступно');
  assert.ok(!L.parts.some(p => p.key === 'free' || p.key === 'system'), 'запаса нет, у видеокарты нет доли системы');

  const cfg2 = { model: flashNext, bpw: 4.6, ctx: 32768, kvBits: 16, engine: 'mlx', tablesBytes: 32e9 };
  const L2 = C.memoryLayout(cfg2, m5max128, C.fit(cfg2, m5max128));
  near(L2.parts.find(p => p.key === 'ssd').bytes, 32e9, 1, 'таблицы 32 ГБ — на SSD, вне памяти');
  near(sumParts(L2, 'mem'), 128 * GB, 1, 'память Mac — целиком');
});

test('KV на токен с объяснением: слои полного внимания у гибрида и окно у Gemma', () => {
  const x = C.kvExplain(flashNext, 8.5, 32768);
  assert.strictEqual(x.fullLayers, 12); assert.strictEqual(x.layers, 48);
  near(x.perToken, C.kvBytesPerToken(flashNext, 8.5, 32768), 0.001, 'то же, что kvBytesPerToken');
  const g = C.kvExplain(gemma27, 16, 65536);
  assert.ok(g.windowLayers > 0 && g.perToken < C.kvBytesPerToken({ ...gemma27, window: 0 }, 16, 65536), 'окно уменьшает KV');
});

test('документ: 500 токенов на страницу, KV растёт линейно', () => {
  assert.strictEqual(C.TOKENS_PER_PAGE, 500);
  const d = C.docMemory({ model: llama8b, kvBits: 16 }, 50);
  assert.strictEqual(d.tokens, 25000);
  near(d.kv, 131072 * 25000, 1, '50 страниц у Llama 8B FP16');
});

test('окно контекста: родное и расширение (сверено с карточками 08.11.2026)', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  assert.strictEqual(M('Qwen3 8B').maxCtx, 32768); assert.strictEqual(M('Qwen3 8B').extCtx, 131072);
  assert.strictEqual(M('Qwen2.5 72B').maxCtx, 32768);
  assert.strictEqual(M('Qwen3.8-Flash-Next').maxCtx, 262144); assert.strictEqual(M('Qwen3.8-Flash-Next').extCtx, 1000000);
  assert.ok(M('Qwen3.8 27B').extWarn.includes('YaRN'));
  assert.strictEqual(M('Qwen3.5 0.8B').extCtx, undefined, 'у малых Qwen3.5 расширение не заявлено');
  assert.strictEqual(M('DeepSeek V4 Flash').extCtx, undefined, 'у DeepSeek V4 YaRN уже в обучении — 1M родное');
  for (const md of C.MODELS) if (md.extCtx) assert.ok(md.extCtx > md.maxCtx, md.name + ': расширение больше родного окна');
});

test('обновление 28.11.2026: GigaChat и модели ноября (по config.json)', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  for (const n of ['GigaChat4 37B-A4B', 'GigaChat4 708B-A41B', 'GigaChat3.5 Ultra 432B', 'GigaChat3.1 Ultra 702B', 'GigaChat3 / 3.1 10B',
    'Inkling 2 Small', 'Inkling 2 Mini', 'LongCat-2.5', 'Ripple-65B']) assert.ok(M(n), `нет модели ${n}`);
  assert.ok(M('Kimi K3 ').name.includes('K3.1 Pro'), 'Kimi K3.1 Pro — та же архитектура, что K3');
  assert.ok(M('Qwen3.5 27B').name.includes('Arete'), 'Nous Arete 27B — дообучение Qwen3.5 27B');
  const g4 = M('GigaChat4 37B-A4B'), g708 = M('GigaChat4 708B-A41B');
  // 8 слоёв MLA из 32 (остальные Gated DeltaNet): 8 × 576 × 2 байта = 9216 байт на токен в FP16
  assert.strictEqual(C.kvBytesPerToken(g4, 16, 4096), 9216);
  assert.strictEqual(g708.kvLayers, 16);
  assert.ok(g4.mtp && g708.mtp && M('GigaChat3.5 Ultra').mtp && M('LongCat-2.5').mtp && M('Inkling 2 Small').mtp, 'MTP-головы по config.json');
  assert.ok(!M('Kimi K3 ').mtp, 'у Kimi K3.1 Pro MTP нет');
  assert.strictEqual(g4.maxCtx, 1048576);
  // Inkling 2 Mini: середина (слои 6–17) идёт трижды → 48 проходов, глобальных из них 8
  const ink = M('Inkling 2 Mini');
  assert.strictEqual(ink.layers, 48); near(ink.localRatio, 40 / 48, 1e-9, 'доля слоёв с окном');
  const rip = M('Ripple-65B');
  assert.strictEqual(rip.active, rip.params, 'Ripple — плотная'); assert.strictEqual(rip.window, 1024);
});

test('обновление 02.12.2026: Raon-1 mini, Hy4-flash, Ling-3.2-air, Maxwell-V1-Flash, Hy-MT3 (по config.json)', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  for (const n of ['Raon-1 mini', 'Hy4-flash', 'Ling-3.2-air', 'Maxwell-V1-Flash', 'Hy-MT3-30B-A3B']) assert.ok(M(n), `нет модели ${n}`);
  // Raon: MLA только в 7 слоях из 25 (mla_layers), остальные — линейное внимание RDA: 7 × 576 × 2 = 8064 байт
  const raon = M('Raon-1 mini');
  assert.strictEqual(C.kvBytesPerToken(raon, 16, 4096), 8064);
  near(raon.active / raon.params, 4.3 / 28.8, 1e-9, 'Raon 28.8B-A4.3B');
  // Hy4-flash: MLA во всех 42 слоях, 30 из них — окно 512; Engram 63,5B уходит на SSD
  const hy4 = M('Hy4-flash');
  assert.strictEqual(C.kvBytesPerToken(hy4, 16, 4096), 1152 * (12 + 30 * 512 / 4096));
  near(hy4.ssdParams, 63.5e9, 1, 'Engram Hy4'); assert.strictEqual(hy4.maxCtx, 1048576);
  // Ling-3.2-air: та же схема, что у Ling-3.0-flash-VL (MLA в каждом 6-м слое), но родное окно 256K и MTP
  const ling = M('Ling-3.2-air');
  assert.strictEqual(ling.kvLayers, 7); assert.strictEqual(ling.maxCtx, 262144); assert.ok(ling.mtp, 'MTP у Ling-3.2-air');
  const mx = M('Maxwell-V1-Flash');
  assert.strictEqual(mx.maxCtx, 262144, 'по карточке 256K'); assert.strictEqual(mx.extCtx, 524288); assert.ok(mx.mtp);
  assert.strictEqual(C.kvBytesPerToken(M('Hy-MT3-30B-A3B'), 16, 4096), 2 * 48 * 4 * 128 * 2);
});

test('поддержка моделей 02.12.2026 в llama.cpp и MLX', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  const mac = { ...C.HARDWARE.find(h => h.name.includes('Mac Studio · M5 Max 40')), memGB: 128 };
  const rtx = C.HARDWARE.find(h => h.name.includes('RTX 5090'));
  const mx = M('Maxwell-V1-Flash'), hy4 = M('Hy4-flash'), ling = M('Ling-3.2-air'), raon = M('Raon-1 mini'), mt3 = M('Hy-MT3');
  // Maxwell: в llama.cpp — только PR #32643 / патч AtomicChat (оговорка), под MLX переноса нет
  assert.ok(C.engineWhyNot('mlx', mx, mac), 'Maxwell под MLX не запускается');
  assert.strictEqual(C.engineWhyNot('llama.cpp', mx, rtx), null);
  const cav = (e, md) => (C.ENGINES[e].caveats ?? []).find(c => md.name.startsWith(c.model));
  for (const md of [mx, hy4, raon]) assert.ok(cav('llama.cpp', md), `оговорка llama.cpp: ${md.name}`);
  for (const md of [hy4, raon, ling, mt3]) assert.ok(cav('mlx', md), `оговорка MLX: ${md.name}`);
  // Hy4-flash под MLX: файл модели из сборки грузит Engram-таблицы в память, а не на SSD
  const memMlx = C.memoryNeeded({ model: hy4, bpw: 4.5, ctx: 0, kvBits: 16, engine: 'mlx' });
  assert.strictEqual(memMlx.ssd, 0); near(memMlx.weights, 220e9 * 4.5 / 8, 1, 'Hy4 MLX: таблицы в памяти');
  // Ling-3.2-air: mlx-lm MTP-голову не использует, llama.cpp на CUDA — использует
  const cfg = { model: ling, bpw: 4.5, ctx: 8192, kvBits: 16 };
  assert.strictEqual(C.fit({ ...cfg, engine: 'mlx' }, mac).mtpGain, 1);
  assert.strictEqual(C.fit({ ...cfg, engine: 'llama.cpp' }, { ...rtx, memGB: 96 }).mtpGain, C.MTP_GAIN);
});

test('обновление 04.12.2026: Qwen4-35B-A3B, Xing4.1-Preview, Amazon Ergo, flint-v1.1, EKA-1 (по config.json)', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  for (const n of ['Qwen4-35B-A3B', 'Xing4.1-Preview', 'Amazon Ergo', 'flint-v1.1', 'EKA-1', 'Qwen3.5 4B / DR-Tulu2-4B']) assert.ok(M(n), `нет модели ${n}`);
  // Qwen4: полное внимание в 10 слоях из 40 (2 KV-головы по 256), n-gram 20,48B на SSD, MTP, окно 1M родное
  const q4 = M('Qwen4-35B');
  assert.strictEqual(C.kvBytesPerToken(q4, 16, 4096), 10 * 2 * 2 * 256 * 2);
  near(q4.ssdParams, 20.48e9, 1, 'n-gram Qwen4'); assert.ok(q4.mtp, 'MTP у Qwen4'); assert.strictEqual(q4.maxCtx, 1048576);
  // Xing4.1: MLA во всех 45 слоях, MTP
  const xing = M('Xing4.1');
  assert.strictEqual(C.kvBytesPerToken(xing, 16, 4096), 45 * 576 * 2); assert.ok(xing.mtp);
  // Ergo: окно 512 в 48 слоях из 64, GQA 8 × 128
  const ergo = M('Amazon Ergo');
  assert.strictEqual(C.kvBytesPerToken(ergo, 16, 4096), 2 * 8 * 128 * 2 * (16 + 48 * 512 / 4096)); assert.ok(!ergo.mtp);
  // flint: окно 513 в 35 слоях из 49
  const flint = M('flint-v1.1');
  near(C.kvBytesPerToken(flint, 16, 4096), 2 * 4 * 128 * 2 * (14 + 35 * 513 / 4096), 1e-6, 'KV flint');
  // EKA-1: MLA 256+64 только в 6 слоях из 52
  const eka = M('EKA-1');
  assert.strictEqual(C.kvBytesPerToken(eka, 16, 4096), 6 * 320 * 2); assert.ok(eka.mtp);
});

test('поддержка моделей 04.12.2026 в llama.cpp и MLX', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  const mac = { ...C.HARDWARE.find(h => h.name.includes('Mac Studio · M5 Max 40')), memGB: 128 };
  const rtx = C.HARDWARE.find(h => h.name.includes('RTX 5090'));
  const eka = M('EKA-1'), ergo = M('Amazon Ergo'), q4 = M('Qwen4-35B'), flint = M('flint-v1.1');
  assert.ok(C.engineWhyNot('llama.cpp', eka, rtx), 'EKA-1 в llama.cpp нет');
  assert.ok(C.engineWhyNot('mlx', eka, mac), 'EKA-1 под MLX нет');
  assert.ok(C.engineWhyNot('mlx', ergo, mac), 'Ergo под MLX нет');
  assert.strictEqual(C.engineWhyNot('llama.cpp', q4, rtx), null);
  assert.strictEqual(C.engineWhyNot('mlx', q4, mac), null);
  assert.strictEqual(C.engineWhyNot('mlx', flint, mac), null);
  const cav = (e, md) => (C.ENGINES[e].caveats ?? []).find(c => md.name.startsWith(c.model));
  assert.ok(cav('llama.cpp', q4) && cav('mlx', q4) && cav('mlx', M('Xing4.1')) && cav('llama.cpp', ergo));
});

test('Qwen4-35B-A3B на M5 Max 128: сборки, таблицы на SSD у oMLX, llama.cpp на Mac медленнее MLX', () => {
  const md = C.MODELS.find(m => m.name.startsWith('Qwen4-35B'));
  const mac = { ...C.HARDWARE.find(h => h.name.includes('Mac Studio · M5 Max 40')), memGB: 128 };
  const rows = C.compareBuilds(md, mac);
  assert.ok(rows.length >= 16, 'сборок Qwen4');
  const row = l => rows.find(r => r.build.label === l);
  // oQ4e: таблицы 12,8 ГБ на SSD, MTP; бит на вес — по основной части
  const oq4 = row('MLX oQ4e-mtp');
  assert.strictEqual(oq4.engine, 'mlx'); near(oq4.bpw, (35.22 - 12.8) * 8e9 / (56.8e9 - 20.48e9), 1e-9, 'бит oQ4e');
  // oQ8e-mtp (05.12): таблица 23,04 ГБ на SSD, основа ~8,5 бит, влезает в 128 ГБ
  const oq8 = row('MLX oQ8e-mtp');
  assert.strictEqual(oq8.engine, 'mlx'); near(oq8.bpw, (62.06 - 23.04) * 8e9 / (56.8e9 - 20.48e9), 1e-9, 'бит oQ8e');
  assert.ok(oq8.runs.some(r => r.fit.status === 'fits'), 'oQ8e влезает');
  // 8-битные влезают в 128 ГБ; MLX 8-bit без MTP
  for (const l of ['MLX 8-bit (cguldogan)', 'Unsloth Q8_0']) assert.ok(row(l).runs.some(r => r.fit.status === 'fits'), `${l} влезает`);
  // NVIDIA-сборки на Mac не запускаются
  assert.strictEqual(row('RadixArk NVFP4').engine, null);
  // llama.cpp на Mac с Qwen4 — поправка 0,7 к MLX
  const cfg = { model: md, bpw: 8.5, ctx: 32768, kvBits: 16 };
  const mlxNoMtp = C.fit({ ...cfg, engine: 'mlx' }, mac), lc = C.fit({ ...cfg, engine: 'llama.cpp' }, mac);
  near(lc.genTps, mlxNoMtp.genTps / mlxNoMtp.mtpGain * 0.7, 0.05, 'llama.cpp ×0,7');
});

test('GigaChat 4 на M5 Max 128: где запустится, MTP и сборки', () => {
  const M = n => C.MODELS.find(md => md.name.startsWith(n));
  const g4 = M('GigaChat4 37B-A4B'), g708 = M('GigaChat4 708B-A41B');
  assert.ok(/GigaChat 4/.test(C.engineWhyNot('ollama', g4, m5max128)), 'Ollama GigaChat 4 не знает');
  assert.ok(/GigaChat 4/.test(C.engineWhyNot('ktrans', g4, rtx5070)), 'KTransformers поддержку не заявлял');
  assert.strictEqual(C.engineWhyNot('ollama', M('GigaChat3.5 Ultra'), m5max128), null, 'запрет только для GigaChat 4');
  assert.strictEqual(C.engineWhyNot('mlx', g4, m5max128), null);
  assert.strictEqual(C.engineWhyNot('vllm', g4, rtx5070), null);
  const f = C.fit({ model: g4, bpw: 8.5, ctx: 32768, kvBits: 16, engine: 'mlx', promptTokens: 0 }, m5max128);
  assert.strictEqual(f.status, 'fits');
  assert.strictEqual(f.mtpGain, 1, 'MLX-сборки без MTP: Xylolabs вырезали голову, MTPLX модель не знает');
  assert.ok(f.genTps > 40 && f.genTps < 120, `8 бит, 4B активных: ${f.genTps}`);
  assert.strictEqual(C.fit({ model: g708, bpw: 2.06, ctx: 32768, kvBits: 16, engine: 'mlx', promptTokens: 0 }, m5max128).status, 'nofit',
    '708B не влезает в 128 ГБ даже в 2 бита');
  const b = C.buildsFor(g4);
  assert.ok(b.length >= 10, `сборок ${b.length}`);
  near(C.buildBpw(g4, b.find(x => x.label === 'ai-sage Q4_K_M')), 23.25 * 8 / 38.26, 0.01, 'бит на вес из размера файла');
  const rows = C.compareBuilds(g4, m5max128, { kvBits: 16, ctxs: [32768] });
  const x8 = rowOf(rows, 'Xylolabs MLX 8-bit');
  assert.strictEqual(x8.engine, 'mlx'); assert.strictEqual(x8.runs[0].fit.status, 'fits');
  assert.strictEqual(rowOf(rows, 'ai-sage FP8 (официальная)').engine, null, 'FP8 — для видеокарт');
});

let failed = 0;
for (const t of tests) {
  try { t.fn(); console.log('  ok   ' + t.name); }
  catch (e) { failed++; console.log('  FAIL ' + t.name + '\n       ' + e.message); }
}
console.log(failed ? `\n${failed} из ${tests.length} упало` : `\nвсе ${tests.length} прошли`);
process.exit(failed ? 1 : 0);
