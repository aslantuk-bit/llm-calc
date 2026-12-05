// Формулы и справочники калькулятора. Всё в одном объекте LLMCalc, без DOM.
var LLMCalc = (() => {
  const GB = 1024 ** 3;
  const BW_EFF = 0.7;       // реальная доля пропускной способности, которую достигают llama.cpp / MLX / vLLM при генерации
  const COMPUTE_EFF = 0.5;  // реальная доля пиковых TFLOPS при обработке промпта
  const RUNTIME_BYTES = 0.5 * GB;   // сама программа, драйвер, CUDA-контекст
  const OS_RESERVE_SYS = 0.85;      // сколько системной ОЗУ можно занять под выгрузку

  // Реальные биты на вес у GGUF-квантов (с учётом масштабов и смешанных типов слоёв)
  // fmt — в каких оболочках квант родной: gguf (llama.cpp и производные), mlx (Mac), fp4 (vLLM, Strata на NVIDIA), gptq (vLLM), any — везде
  const QUANTS = {
    FP16:    { bpw: 16,   fmt: 'any',  label: 'FP16 / BF16', note: 'без потерь, вдвое больше Q8' },
    Q8_0:    { bpw: 8.5,  fmt: 'gguf', label: 'Q8_0',        note: 'почти без потерь' },
    MLX8:    { bpw: 8.5,  fmt: 'mlx',  label: 'MLX 8-bit',   note: 'почти без потерь; формат MLX (группы по 64)' },
    Q6_K:    { bpw: 6.56, fmt: 'gguf', label: 'Q6_K',        note: 'потери незаметны' },
    Q5_K_M:  { bpw: 5.69, fmt: 'gguf', label: 'Q5_K_M',      note: 'лёгкие потери' },
    Q4_K_M:  { bpw: 4.85, fmt: 'gguf', label: 'Q4_K_M',      note: 'стандарт: баланс размера и качества' },
    UD_Q4:   { bpw: 4.6,  fmt: 'gguf', label: 'UD-Q4_K_XL',  note: 'динамический квант Unsloth: качество Q4_K_M, файл чуть меньше' },
    MLX4:    { bpw: 4.5,  fmt: 'mlx',  label: 'MLX 4-bit',   note: 'стандарт для Mac (группы по 64: 4 бита + масштаб и сдвиг)' },
    NVFP4:   { bpw: 4.5,  fmt: 'fp4',  label: 'NVFP4',       note: 'аппаратный FP4 у Blackwell (RTX 50, RTX PRO, GB10)' },
    Q4_0:    { bpw: 4.55, fmt: 'gguf', label: 'Q4_0',        note: 'быстрый на Apple, чуть хуже K_M' },
    MXFP4:   { bpw: 4.25, fmt: 'any',  label: 'MXFP4',       note: 'родной формат GPT-OSS' },
    GPTQ4:   { bpw: 4.25, fmt: 'gptq', label: 'AWQ / GPTQ int4', note: 'для vLLM и SGLang' },
    IQ4_XS:  { bpw: 4.25, fmt: 'gguf', label: 'IQ4_XS',      note: 'почти как Q4_K_M, на 12 % меньше' },
    Q3_K_M:  { bpw: 3.91, fmt: 'gguf', label: 'Q3_K_M',      note: 'заметные потери' },
    Q2_K:    { bpw: 3.35, fmt: 'gguf', label: 'Q2_K',        note: 'сильные потери' },
    IQ3_XXS: { bpw: 3.06, fmt: 'gguf', label: 'IQ3_XXS',     note: 'для больших MoE, у которых иначе не влезает' },
    IQ2_XXS: { bpw: 2.06, fmt: 'gguf', label: 'IQ2_XXS',     note: 'крайний случай, качество падает' },
  };
  // KV-кэш: q8_0 и q4_0 в llama.cpp хранят масштаб на блок из 32 — реально 8,5 и 4,5 бита; fp8 и NVFP4 в vLLM — столько же
  const KV_QUANTS = { FP16: 16, Q8_0: 8.5, Q4_0: 4.5, TQ3: 3.25 };
  const KV_LABELS = { FP16: 'FP16', Q8_0: 'Q8_0 / FP8', Q4_0: 'Q4_0 / NVFP4', TQ3: 'TurboQuant 3 бит (vLLM)' };

  // Модели: params/active в штуках параметров; kvFactor 1 — MLA (один латентный вектор вместо пары K/V);
  // window/localRatio — скользящее окно: доля слоёв с локальным вниманием и его размер;
  // kvLayers — сколько слоёв вообще держат KV (гибриды с линейным вниманием / Mamba); kvScale — сжатие кэша.
  // Источник чисел для моделей 2026 года — config.json на Hugging Face (проверено 13.09.2026).
  const B = 1e9;
  const MODELS = [];
  // m(семейство, имя, всего млрд, активных млрд, слои, KV-головы, размер головы, скрытая, макс. контекст, доп.)
  const m = (family, name, params, active, layers, kvHeads, headDim, hidden, maxCtx, extra = {}) =>
    MODELS.push({ family, name, params: params * B, active: active * B, layers, kvHeads, headDim, hidden, maxCtx, ...extra });
  const SW = (window, localRatio) => ({ window, localRatio });   // скользящее окно: размер и доля локальных слоёв
  const MLA = { kvHeads: 1, headDim: 576, kvFactor: 1 };          // DeepSeek-подобное сжатое внимание: один вектор 576 на слой

  // --- Meta Llama
  m('Llama', 'Llama 2 7B',                7,    7,    32, 32, 128, 4096,  4096);
  m('Llama', 'Llama 2 13B',               13,   13,   40, 40, 128, 5120,  4096);
  m('Llama', 'Llama 2 70B',               69,   69,   80, 8,  128, 8192,  4096);
  m('Llama', 'CodeLlama 34B',             34,   34,   48, 8,  128, 8192,  16384);
  m('Llama', 'Llama 3.2 1B',              1.24, 1.24, 16, 8,  64,  2048,  131072);
  m('Llama', 'Llama 3.2 3B',              3.21, 3.21, 28, 8,  128, 3072,  131072);
  m('Llama', 'Llama 3.1 8B / R1-Distill-8B', 8.03, 8.03, 32, 8, 128, 4096, 131072);
  m('Llama', 'Llama 3.3 70B / 3.1 70B / R1-Distill-70B', 70.6, 70.6, 80, 8, 128, 8192, 131072);
  m('Llama', 'Llama 3.1 405B',            405,  405,  126, 8, 128, 16384, 131072);
  m('Llama', 'Llama 4 Scout 109B-A17B (MoE)',    109, 17, 48, 8, 128, 5120, 1048576, SW(8192, 3/4));
  m('Llama', 'Llama 4 Maverick 400B-A17B (MoE)', 400, 17, 48, 8, 128, 5120, 1048576, SW(8192, 3/4));
  // --- Qwen
  m('Qwen', 'Qwen2.5 0.5B',               0.49, 0.49, 24, 2,  64,  896,   32768);
  m('Qwen', 'Qwen2.5 1.5B / R1-Distill-1.5B', 1.54, 1.54, 28, 2, 128, 1536, 32768);
  m('Qwen', 'Qwen2.5 3B',                 3.09, 3.09, 36, 2,  128, 2048,  32768);
  m('Qwen', 'Qwen2.5 7B / Coder 7B / R1-Distill-7B', 7.6, 7.6, 28, 4, 128, 3584, 131072);
  m('Qwen', 'Qwen2.5 14B / R1-Distill-14B', 14.8, 14.8, 48, 8, 128, 5120, 131072);
  m('Qwen', 'Qwen2.5 32B / Coder 32B / QwQ / R1-Distill-32B', 32.8, 32.8, 64, 8, 128, 5120, 131072);
  m('Qwen', 'Qwen2.5 72B',                72.7, 72.7, 80, 8,  128, 8192,  131072);
  m('Qwen', 'Qwen3 0.6B',                 0.6,  0.6,  28, 8,  128, 1024,  32768);
  m('Qwen', 'Qwen3 1.7B',                 1.7,  1.7,  28, 8,  128, 2048,  32768);
  m('Qwen', 'Qwen3 4B',                   4.0,  4.0,  36, 8,  128, 2560,  131072);
  m('Qwen', 'Qwen3 8B',                   8.2,  8.2,  36, 8,  128, 4096,  131072);
  m('Qwen', 'Qwen3 14B',                  14.8, 14.8, 40, 8,  128, 5120,  131072);
  m('Qwen', 'Qwen3 32B',                  32.8, 32.8, 64, 8,  128, 5120,  131072);
  m('Qwen', 'Qwen3 30B-A3B / Coder 30B-A3B (MoE)', 30.5, 3.3, 48, 4, 128, 2048, 262144);
  m('Qwen', 'Qwen3 235B-A22B (MoE)',      235,  22,   94, 4,  128, 4096,  262144);
  m('Qwen', 'Qwen3-Coder 480B-A35B (MoE)', 480, 35,   62, 8,  128, 6144,  262144);
  m('Qwen', 'Qwen3-Next 80B-A3B (MoE, гибрид)', 80, 3, 48, 2, 256, 2048, 262144, { kvLayers: 12 });
  // Qwen 3.5 / 3.6 / 3.8 — гибрид Gated DeltaNet + полное внимание в каждом 4-м слое (config.json, 2026)
  m('Qwen 3.5–3.8', 'Qwen3.5 0.8B',                 0.8,  0.8,  24, 2, 256, 1024, 262144, { kvLayers: 6 });
  m('Qwen 3.5–3.8', 'Qwen3.5 2B',                   2,    2,    24, 2, 256, 2048, 262144, { kvLayers: 6 });
  m('Qwen 3.5–3.8', 'Qwen3.5 4B / DR-Tulu2-4B',      4,    4,    32, 4, 256, 2560, 262144, { kvLayers: 8 });
  m('Qwen 3.5–3.8', 'Qwen3.5 9B',                   9,    9,    32, 4, 256, 4096, 262144, { kvLayers: 8 });
  m('Qwen 3.5–3.8', 'Qwen3.5 27B / Qwen3.6 27B / Nous Arete 27B', 27,   27,   64, 4, 256, 5120, 262144, { kvLayers: 16 });
  m('Qwen 3.5–3.8', 'Qwen3.5 35B-A3B / Qwen3.6 35B-A3B (MoE)', 35, 3, 40, 2, 256, 2048, 262144, { kvLayers: 10 });
  m('Qwen 3.5–3.8', 'Qwen3.5 122B-A10B (MoE)',      122,  10,   48, 2, 256, 3072, 262144, { kvLayers: 12 });
  m('Qwen 3.5–3.8', 'Qwen3.5 397B-A17B (MoE)',      397,  17,   60, 2, 256, 4096, 262144, { kvLayers: 15 });
  m('Qwen 3.5–3.8', 'Qwen3.8 27B',                  27,   27,   64, 4, 256, 5120, 262144, { kvLayers: 16 });
  m('Qwen 3.5–3.8', 'Qwen3.8-Max 2.4T-A95B (MoE)',      2400, 95,   92, 4, 256, 8192, 262144, { kvLayers: 23 });
  // Flash-Next: 125B трансформер + 51B n-gram-таблиц + 4B MTP-голова = 180B (карточка и счётчик Hugging Face, 01.11.2026).
  // llama.cpp грузит всё; MTPLX и Strata держат n-gram-таблицы на SSD (ssdParams), тогда в памяти ~129B.
  m('Qwen 3.5–3.8', 'Qwen3.8-Flash-Next 180B-A6B (MoE, n-gram 51B)', 180, 6, 48, 2, 256, 2560, 262144, { kvLayers: 12, ssdParams: 51 * B, note: 'из них 51B — n-gram-таблицы и 4B — MTP-голова; 262K родной, до 1M через YaRN' });
  // --- Qwen4 (03.12.2026, config.json): 30 слоёв Gated DeltaNet + 10 полного внимания с индексатором QSA; n-gram 20,48B в слое 2, MTP 2B
  m('Qwen4', 'Qwen4-35B-A3B (MoE, гибрид, n-gram 20B)', 56.8, 3, 40, 2, 256, 2048, 1048576, { kvLayers: 10, ssdParams: 20.48 * B, note: 'из них 20,5B — n-gram-таблицы, 2B — MTP-голова, остальное с энкодером зрения; текст, картинки, видео; индексатор читает 2048 токенов, кэш хранится весь; окно 1M родное; Apache 2.0' });
  // --- Google Gemma
  m('Gemma', 'Gemma 2 2B',                2.6,  2.6,  26, 4,  256, 2304,  8192,  SW(4096, 1/2));
  m('Gemma', 'Gemma 2 9B',                9.2,  9.2,  42, 8,  256, 3584,  8192,  SW(4096, 1/2));
  m('Gemma', 'Gemma 2 27B',               27.2, 27.2, 46, 16, 128, 4608,  8192,  SW(4096, 1/2));
  m('Gemma', 'Gemma 3 1B',                1.0,  1.0,  26, 1,  256, 1152,  32768, SW(512, 5/6));
  m('Gemma', 'Gemma 3 4B',                4.3,  4.3,  34, 4,  256, 2560,  131072, SW(1024, 5/6));
  m('Gemma', 'Gemma 3 12B',               12.2, 12.2, 48, 8,  256, 3840,  131072, SW(1024, 5/6));
  m('Gemma', 'Gemma 3 27B',               27.4, 27.4, 62, 16, 128, 5376,  131072, SW(1024, 5/6));
  m('Gemma', 'Gemma 3n E4B',              8.0,  4.0,  35, 2,  256, 2048,  32768, SW(512, 4/5));
  // Gemma 4 (2026): часть слоёв делит KV с предыдущими (num_kv_shared_layers), у E-моделей — per-layer embeddings
  m('Gemma', 'Gemma 4 E2B',               5.1,  2.3,  35, 1,  256, 1536,  131072, { ...SW(512, 29/35), kvLayers: 15 });
  m('Gemma', 'Gemma 4 E4B',               8.0,  4.5,  42, 2,  256, 2560,  131072, { ...SW(512, 6/7), kvLayers: 24 });
  m('Gemma', 'Gemma 4 12B',               12,   12,   48, 8,  256, 3840,  131072, SW(1024, 5/6));
  m('Gemma', 'Gemma 4 26B-A4B (MoE)',     26,   3.8,  30, 8,  256, 2816,  262144, SW(1024, 5/6));
  m('Gemma', 'Gemma 4 31B',               31,   31,   60, 16, 256, 5376,  262144, SW(1024, 5/6));
  // --- Mistral
  m('Mistral', 'Mistral 7B v0.3',         7.25, 7.25, 32, 8,  128, 4096,  32768);
  m('Mistral', 'Ministral 8B (2024)',     8.0,  8.0,  36, 8,  128, 4096,  131072);
  m('Mistral', 'Ministral 3 3B',          3.4,  3.4,  26, 8,  128, 3072,  262144);
  m('Mistral', 'Ministral 3 8B',          8.4,  8.4,  34, 8,  128, 4096,  262144);
  m('Mistral', 'Ministral 3 14B',         14.4, 14.4, 40, 8,  128, 5120,  262144);
  m('Mistral', 'Mistral Nemo 12B',        12.2, 12.2, 40, 8,  128, 5120,  131072);
  m('Mistral', 'Codestral 22B',           22.2, 22.2, 56, 8,  128, 6144,  32768);
  m('Mistral', 'Mistral Small 3.x / Magistral / Devstral Small 2 24B', 24, 24, 40, 8, 128, 5120, 131072);
  m('Mistral', 'Mistral Small 4 119B-A6B (MoE, MLA)', 119, 6.5, 36, 1, 320, 4096, 1048576, { kvFactor: 1, note: 'сжатое внимание 256+64' });
  m('Mistral', 'Mistral Medium 3.5 128B', 128,  128,  88, 8,  128, 12288, 262144);
  m('Mistral', 'Mixtral 8x7B (MoE)',      46.7, 12.9, 32, 8,  128, 4096,  32768);
  m('Mistral', 'Mixtral 8x22B (MoE)',     141,  39,   56, 8,  128, 6144,  65536);
  m('Mistral', 'Mistral Large 2 123B',    123,  123,  88, 8,  128, 12288, 131072);
  m('Mistral', 'Mistral Large 3 675B-A41B (MoE)', 675, 41, 60, 8, 128, 7168, 262144, { note: 'слои и KV-головы оценены, конфиг закрыт' });
  m('Mistral', 'Mistral Large 4 1T-A52B (MoE, MLA)', 1050, 52, 72, 1, 576, 6144, 1048576, { ...MLA, note: 'индексатор читает часть кэша, хранится весь' });
  // --- DeepSeek
  m('DeepSeek', 'DeepSeek-V2-Lite 16B-A2.4B (MoE, MLA)', 15.7, 2.4, 27, 1, 576, 2048, 32768, MLA);
  m('DeepSeek', 'DeepSeek-V2 / Coder-V2 236B-A21B (MoE, MLA)', 236, 21, 60, 1, 576, 5120, 131072, MLA);
  m('DeepSeek', 'DeepSeek V3 / V3.1 / V3.2 / R1 671B-A37B (MoE, MLA)', 671, 37, 61, 1, 576, 7168, 131072, MLA);
  // V4 (2026): сжатое разрежённое внимание, по карточке модели KV ≈ 10 % от V3.2
  m('DeepSeek', 'DeepSeek V4 Flash 284B-A13B (MoE)', 284, 13, 43, 1, 576, 4096, 1048576, { ...MLA, kvScale: 0.1, note: 'KV ≈ 10 % от V3 по карточке' });
  m('DeepSeek', 'DeepSeek V4 Pro 1.6T-A49B (MoE)',   1600, 49, 61, 1, 576, 7168, 1048576, { ...MLA, kvScale: 0.1, note: 'KV ≈ 10 % от V3 по карточке' });
  m('DeepSeek', 'DeepSeek V4.1 Flash 763B-A16B (MoE, Engram)', 763, 16, 40, 1, 576, 5120, 1048576, { ...MLA, kvScale: 0.0125, ssdParams: 196 * B, note: 'из них 196B — Engram-память; KV ≈ 1/8 от V4 Flash по карточке' });
  // --- OpenAI
  m('OpenAI', 'GPT-OSS 20B (MoE)',        21,   3.6,  24, 8,  64,  2880,  131072, SW(128, 1/2));
  m('OpenAI', 'GPT-OSS 120B (MoE)',       117,  5.1,  36, 8,  64,  2880,  131072, SW(128, 1/2));
  // --- Microsoft Phi
  m('Phi', 'Phi-3 / 3.5 mini 3.8B',       3.8,  3.8,  32, 32, 96,  3072,  131072);
  m('Phi', 'Phi-4 mini 3.8B',             3.8,  3.8,  32, 8,  128, 3072,  131072);
  m('Phi', 'Phi-3 medium 14B',            14,   14,   40, 10, 128, 5120,  131072);
  m('Phi', 'Phi-4 / Phi-4 reasoning 14B', 14.7, 14.7, 40, 10, 128, 5120,  16384);
  // --- Zhipu GLM
  m('GLM', 'GLM-4 9B',                    9.4,  9.4,  40, 2,  128, 4096,  131072);
  m('GLM', 'GLM-4.5 Air 106B-A12B (MoE)', 106,  12,   46, 8,  128, 4096,  131072);
  m('GLM', 'GLM-4.5 / 4.6 355B-A32B (MoE)', 355, 32,  92, 8,  128, 5120,  131072);
  m('GLM', 'GLM-5 / 5.1 / 5.2 / 5.3 744B-A40B (MoE, MLA)', 744, 40, 78, 1, 576, 6144, 1048576, MLA);
  m('GLM', 'GLM-5.3-Flash 320B-A18B (MoE, гибрид, MLA)', 320, 18, 45, 1, 512, 4096, 1048576, { kvFactor: 1, kvLayers: 11 });
  // --- Moonshot Kimi
  m('Kimi', 'Kimi Linear 48B-A3B (MoE, гибрид)', 48, 3, 27, 1, 576, 2304, 1048576, { ...MLA, kvLayers: 7 });
  m('Kimi', 'Kimi K2 / K2 Thinking 1T-A32B (MoE, MLA)', 1026, 32, 61, 1, 576, 7168, 131072, MLA);
  m('Kimi', 'Kimi K2.5 / K2.6 / K2.7 Code 1T-A32B (MoE, MLA)', 1026, 32, 61, 1, 576, 7168, 262144, MLA);
  m('Kimi', 'Kimi K3 / K3.1 Pro 2.8T-A104B (MoE, гибрид)', 2800, 104, 93, 1, 576, 7168, 1048576, { ...MLA, kvLayers: 24, note: 'у K3.1 Pro полные слои — разрежённое внимание (DSA), кэш хранится весь; веса MXFP4' });
  // --- Сбер GigaChat (config.json на Hugging Face, 28.11.2026). 3 / 3.1 — архитектура DeepSeek V3; с 3.5 — гибрид:
  // Gated DeltaNet и MLA в каждом 4-м слое; у 4 в слоях MLA ещё разрежённое внимание DSA (индексатор выбирает 2048 токенов).
  m('GigaChat', 'GigaChat3 / 3.1 10B-A1.8B (MoE, MLA)', 11.5, 1.8, 26, 1, 576, 1536, 262144, MLA);
  m('GigaChat', 'GigaChat3.1 Ultra 702B-A36B (MoE, MLA)', 715, 36, 64, 1, 576, 7168, 262144, MLA);
  m('GigaChat', 'GigaChat3.5 Ultra 432B-A28B (MoE, гибрид, MLA)', 434, 28, 40, 1, 576, 7168, 262144, { ...MLA, kvLayers: 10, note: 'Omni-версия (27.11.2026) — та же основа с энкодерами зрения и звука, окно 128K' });
  m('GigaChat', 'GigaChat4 37B-A4B (MoE, гибрид, MLA)', 38.26, 4, 32, 1, 576, 2560, 1048576, { ...MLA, kvLayers: 8, note: 'лицензия некоммерческая и только для частных лиц: бизнесу и госучреждениям нельзя; DSA читает 2048 токенов, кэш хранится весь' });
  m('GigaChat', 'GigaChat4 708B-A41B (MoE, гибрид, MLA)', 710.2, 41, 64, 1, 576, 7168, 1048576, { ...MLA, kvLayers: 16, note: 'лицензия MIT; DSA читает 2048 токенов, кэш хранится весь' });
  // --- MiniMax, Xiaomi, Tencent, Baidu, ByteDance, Ant
  m('Китайские MoE', 'MiniMax-M1 456B-A46B (MoE, гибрид)', 456, 46, 80, 8, 128, 6144, 1048576, { kvLayers: 10 });
  m('Китайские MoE', 'MiniMax-M2 230B-A10B (MoE)', 230, 10, 62, 8, 128, 3072, 196608);
  m('Китайские MoE', 'MiniMax-M2.5 / M2.7 229B-A10B (MoE)', 229, 10, 62, 8, 128, 3072, 204800);
  m('Китайские MoE', 'MiniMax-M3 428B-A23B (MoE)', 428, 23, 60, 4, 128, 6144, 1048576, { note: 'разрежённое внимание, кэш хранится целиком' });
  m('Китайские MoE', 'MiniMax-M3.1-Flash 428B-A23B (MoE)', 428, 23, 60, 4, 128, 6144, 1048576, { note: 'блочно-разрежённое внимание, кэш хранится целиком' });
  m('Китайские MoE', 'MiMo-V2-Flash 309B-A15B (MoE)', 309, 15, 48, 4, 192, 4096, 262144, SW(128, 39/48));
  m('Китайские MoE', 'MiMo-V2.5 310B-A15B (MoE)', 310, 15, 48, 4, 192, 4096, 1048576, SW(128, 39/48));
  m('Китайские MoE', 'MiMo-V2.5-Pro 1T-A42B (MoE)', 1020, 42, 70, 8, 192, 6144, 1048576, SW(128, 6/7));
  m('Китайские MoE', 'MiMo-V2.6-Flash 310B-A15B (MoE)', 310, 15, 48, 4, 160, 4096, 1048576, { ...SW(128, 39/48), note: 'K 192 + V 128' });
  m('Китайские MoE', 'MiMo-V2.6-Pro 1T-A42B (MoE)', 1024, 42, 70, 8, 160, 6144, 1048576, { ...SW(128, 6/7), note: 'K 192 + V 128' });
  m('Китайские MoE', 'Ring-2.6-1T 1T-A63B (MoE, MLA)', 1000, 63, 80, 1, 576, 8192, 131072, MLA);
  m('Китайские MoE', 'Hunyuan-A13B 80B (MoE)', 80, 13, 32, 8, 128, 4096, 262144);
  // Tencent Hy4-flash (26.11.2026): MLA во всех слоях, 12 из 42 — разрежённое DSA, 30 — окно 512; Engram 63,5B (n-граммы)
  m('Китайские MoE', 'Hy4-flash 220B-A12B (MoE, MLA, Engram 64B)', 220, 12, 42, 1, 576, 3072, 1048576, { ...MLA, ...SW(512, 30/42), ssdParams: 63.5 * B, note: 'из них 63,5B — Engram-таблицы; текст и картинки на входе; DSA читает 2048 токенов, кэш хранится весь; лицензия Tencent Hy' });
  // Xing4.1-Preview (China Telecom, 25.11.2026): архитектура DeepSeek V3.2 (MLA + DSA), 45 слоёв, MTP
  m('Китайские MoE', 'Xing4.1-Preview 285B-A17B (MoE, MLA)', 286.5, 17, 45, 1, 576, 4096, 1048576, { ...MLA, note: 'бывший TeleChat; индексатор DSA читает 2048 токенов, кэш хранится весь; окно 1M родное; Apache 2.0' });
  m('Китайские MoE', 'Hy-MT3-30B-A3B (MoE, перевод)', 30.06, 3, 48, 4, 128, 2048, 262144, { note: 'переводческая модель Tencent (24.11.2026), есть ещё плотные 1.8B и 7B' });
  m('Китайские MoE', 'ERNIE 4.5 21B-A3B (MoE)', 21, 3, 28, 4, 128, 2560, 131072);
  m('Китайские MoE', 'ERNIE 4.5 300B-A47B (MoE)', 300, 47, 54, 8, 128, 8192, 131072);
  m('Китайские MoE', 'Seed-OSS 36B',      36,   36,   64, 8,  128, 5120,  524288);
  m('Китайские MoE', 'Step 3.5 Flash 196B-A11B (MoE)', 196, 11, 45, 8, 128, 4096, 262144, SW(512, 3/4));
  m('Китайские MoE', 'Step 5 Preview 600B-A27B (MoE)', 600, 27, 92, 4, 192, 4096, 1048576, { ...SW(512, 3/4), note: 'полные слои — разрежённое внимание top-512' });
  // LongCat-2.5 (Meituan, 04.11.2026): 768 экспертов + 128 «нулевых» (пропуск), поэтому активных в среднем 48B
  m('Китайские MoE', 'LongCat-2.5 1.6T-A48B (MoE, MLA)', 1780, 48, 38, 1, 576, 8192, 524288, { ...MLA, note: '1,78T по счётчику Hugging Face (с энкодером зрения и MTP); DSA, кэш хранится весь' });
  // --- NVIDIA Nemotron 3 (гибрид Mamba-2 + MoE, внимание лишь в части слоёв)
  m('NVIDIA', 'Nemotron 3 Nano 30B-A3B (MoE, гибрид)',  31.6, 3.5,  52, 2,  128, 2688,  262144, { kvLayers: 6 });
  m('NVIDIA', 'Nemotron 3 Super 120B-A12B (MoE, гибрид)', 120, 12,  88, 2,  128, 4096,  262144, { kvLayers: 9 });
  m('NVIDIA', 'Nemotron 3 Ultra 550B-A55B (MoE, гибрид)', 550, 55,  128, 2, 128, 8192,  262144, { kvLayers: 16 });
  m('NVIDIA', 'Nemotron 3.5 Lightning 30B-A3B (MoE, гибрид)', 31.6, 3, 52, 2, 128, 2688, 262144, { kvLayers: 6 });
  m('NVIDIA', 'Nemotron 3.5 Bolt 74B-A9B (MoE, гибрид)',  74.9, 9,  88, 2,  128, 4096,  262144, { kvLayers: 8 });
  m('NVIDIA', 'Nemotron 3.5 Super VL 120B-A12B (MoE, гибрид)', 124.5, 12, 88, 2, 128, 4096, 1048576, { kvLayers: 8 });
  // Dory: 36 блоков внимания, середина (20 из них) проходится дважды со своим кэшем на каждый проход → 56 слоёв KV
  m('NVIDIA', 'Nemotron-Labs Dory 4B (петля)', 4, 4, 56, 4, 256, 2560, 262144, { ...SW(1024, 3/4), note: 'середина модели идёт дважды: генерация медленнее оценки примерно на треть' });
  // --- Poolside
  m('Poolside', 'Laguna XS 2.1 33B-A3B (MoE)', 33, 3, 40, 8, 128, 2048, 262144, SW(512, 3/4));
  m('Poolside', 'Laguna S 2.1 118B-A8B (MoE)', 118, 8, 48, 8, 128, 3072, 1048576, SW(512, 3/4));
  // --- Meta Muse, Reflection, Marin (открытые веса, осень 2026)
  m('Прочие MoE', 'Meta Muse Spark Open 816B-A42B (MoE)', 822, 42, 62, 16, 64, 8192, 1048576, SW(2048, 46/62));
  m('Прочие MoE', 'Reflection Beam 1.0 501B-A23B (MoE)', 501, 23, 52, 8, 128, 5120, 1048576, SW(512, 43/52));
  m('Прочие MoE', 'Marin Snowball 67B-A2B v0 (MoE)', 67, 2, 26, 5, 128, 2560, 262144, SW(2048, 3/4));
  // Inkling 2 (Thinking Machines, ноябрь 2026): каждый 6-й слой глобальный, остальные — окно 1024
  m('Прочие MoE', 'Inkling 2 Small 594B-A17B (MoE)', 594, 17, 48, 8, 128, 4608, 1048576, SW(1024, 40/48));
  // Mini — петля: слои 6–17 проходятся трижды (loop_config), 24 слоя дают 48 проходов; кэш на каждый проход — как у Dory
  m('Прочие MoE', 'Inkling 2 Mini 26B-A3.4B (MoE, петля)', 26.4, 5.4, 48, 8, 128, 2304, 1048576, { ...SW(1024, 40/48), note: 'середина модели идёт трижды: активных с повторами 5,4B (по карточке)' });
  m('Прочие MoE', 'Ling-3.0-flash-VL 124B-A5.5B (MoE, гибрид, MLA)', 124, 5.5, 42, 1, 576, 2560, 131072, { ...MLA, kvLayers: 7 });
  m('Прочие MoE', 'Ling-3.2-air 124B-A5.5B (MoE, гибрид, MLA)', 127.9, 5.5, 42, 1, 576, 2560, 262144, { ...MLA, kvLayers: 7, note: 'линейное внимание KDA, MLA в каждом 6-м слое; 127,9B по счётчику Hugging Face (с энкодером зрения); лицензия MIT' });
  // KRAFTON Raon-1 mini (24–27.11.2026): линейное внимание RDA в 18 слоях, MLA в 7 (rda_config.mla_layers)
  m('Прочие MoE', 'Raon-1 mini 28.8B-A4.3B (MoE, гибрид, MLA)', 28.8, 4.3, 25, 1, 576, 2560, 262144, { ...MLA, kvLayers: 7, note: 'обучена с нуля, сильна в корейском; веса MXFP8 и NVFP4; Apache 2.0' });
  // Maxwell-V1-Flash: блочно-разрежённое GQA во всех слоях (16 блоков по 128 + окно 1024), кэш хранится весь
  m('Прочие MoE', 'Maxwell-V1-Flash 37B-A3B (MoE)', 36.8, 3.4, 45, 4, 128, 2048, 262144, { note: '3B активных без embeddings (3,4B с выходным слоем); блочно-разрежённое внимание, кэш хранится целиком; упор на языки Юго-Восточной Азии' });
  // Новинки 27.11–02.12.2026 (config.json и карточки): Ergo — окно 512 в 48 слоях из 64; flint — окно 513 в 35 из 49; EKA-1 — MLA (512+64 → 256+64) только в 6 слоях из 52
  m('Прочие MoE', 'Amazon Ergo 1.1T-A55B (MoE)', 1105.6, 55, 64, 8, 128, 8192, 1048576, { ...SW(512, 48/64), note: 'веса MXFP4 (626 ГБ), MXFP8 и BF16; только текст; лицензия Amazon Ergo Open-Weights: свободна, кроме продажи доступа при выручке от $20 млн' });
  m('Прочие MoE', 'flint-v1.1 40B-A2.5B (MoE)', 39.8, 2.5, 49, 4, 128, 2048, 262144, { ...SW(513, 35/49), note: 'Recursive, для агентов-программистов; 2,5B активных с выходным слоем; Apache 2.0' });
  m('Прочие MoE', 'EKA-1 26B-A3.6B (MoE, гибрид, MLA)', 26.3, 3.6, 52, 1, 320, 2688, 65536, { kvFactor: 1, kvLayers: 6, note: 'IndiaAI: 23 слоя Mamba-2, 23 MoE, 6 MLA; математика, код, индийские языки; Apache 2.0' });
  // --- Cohere
  m('Cohere', 'Command R 35B',            35,   35,   40, 8,  128, 8192,  131072);
  m('Cohere', 'Command R+ 104B',          104,  104,  64, 8,  128, 12288, 131072);
  m('Cohere', 'Command A 111B',           111,  111,  64, 8,  128, 12288, 262144, SW(4096, 3/4));
  // --- Прочие открытые
  m('Прочие', 'TinyLlama 1.1B',           1.1,  1.1,  22, 4,  64,  2048,  2048);
  m('Прочие', 'SmolLM3 3B',               3.1,  3.1,  36, 4,  128, 2048,  65536);
  m('Прочие', 'LFM3 1.7B (гибрид со свёртками)', 1.7, 1.7, 24, 4, 128, 2048, 262144, { kvLayers: 11, ...SW(256, 5/11) });
  m('Прочие', 'Granite 3.x 8B',           8.2,  8.2,  40, 8,  128, 4096,  131072);
  m('Прочие', 'Granite 4.0 H Small 32B-A9B (MoE, гибрид)', 32, 9, 40, 8, 128, 4096, 131072, { kvLayers: 10 });
  m('Прочие', 'OLMo 2 7B',                7.3,  7.3,  32, 32, 128, 4096,  4096);
  m('Прочие', 'OLMo 2 13B',               13.7, 13.7, 40, 40, 128, 5120,  4096);
  m('Прочие', 'OLMo 2 32B',               32.2, 32.2, 64, 40, 128, 5120,  4096);
  m('Прочие', 'OLMo 3 7B',                7.3,  7.3,  32, 32, 128, 4096,  65536, SW(4096, 3/4));
  m('Прочие', 'OLMo 3 32B',               32.2, 32.2, 64, 8,  128, 5120,  65536, SW(4096, 3/4));
  m('Прочие', 'Trinity Mini 26B-A3B (MoE)', 26, 3,    32, 4,  128, 2048,  131072, SW(2048, 3/4));
  m('Прочие', 'Yi 1.5 34B',               34.4, 34.4, 60, 8,  128, 7168,  32768);
  m('Прочие', 'StarCoder2 15B',           16,   16,   40, 4,  128, 6144,  16384);
  m('Прочие', 'DBRX 132B-A36B (MoE)',     132,  36,   40, 8,  128, 6144,  32768);
  m('Прочие', 'EXAONE 4.0 32B',           32,   32,   64, 8,  128, 5120,  131072, SW(4096, 3/4));
  m('Прочие', 'Falcon3 10B',              10.3, 10.3, 40, 4,  256, 3072,  32768);
  m('Прочие', 'Ripple-65B Preview',       64.8, 64.8, 80, 8,  128, 5120,  1048576, SW(1024, 64/80));

  // MTP-голова в config.json (num_nextn_predict_layers, mtp_num_hidden_layers, num_mtp_modules) — проверено 01.11.2026
  const MTP_PREFIXES = ['Qwen3.5 ', 'Qwen3.8 27B', 'Qwen3.8-Flash-Next', 'DeepSeek V3', 'DeepSeek V4', 'GLM-4.5', 'GLM-5',
    'MiniMax-M2', 'MiniMax-M3 ', 'MiMo-V2.6-Flash', 'Step 3.5', 'Step 5', 'Nemotron 3 Super', 'Nemotron 3 Ultra',
    'Nemotron 3.5 Lightning', 'Nemotron 3.5 Super VL', 'GigaChat', 'Inkling 2', 'LongCat-2.5', 'Ling-3.2-air', 'Maxwell-V1-Flash',
    'Qwen4-35B', 'Xing4.1', 'EKA-1'];
  // Модели, под которые написан Strata (README, docs/MODELS.md, 31.10.2026)
  const STRATA_PREFIXES = ['Qwen3.8-Flash-Next', 'Qwen3.5 27B / Qwen3.6', 'Qwen3.5 35B-A3B / Qwen3.6', 'DeepSeek V4.1 Flash'];
  // Готовые сборки на Hugging Face для моделей, у которых их много и они заметно различаются.
  // sizeGB — размер файлов в репозитории (десятичные ГБ), из него реальные биты на вес; bpw — если размер не годится
  // (например, таблицы в файле не лежат). engines — где сборка запускается; quant — ближайший квант из QUANTS для выбора в форме.
  const HF = 'huggingface.co/';
  const BUILDS = {
    'Qwen3.8-Flash-Next': {
      note: 'Размеры — из списков файлов на Hugging Face и ollama.com (01.11.2026); бит на вес = размер × 8 ÷ 180 млрд, n-gram-таблицы и MTP-голова в счёте. «KLD» — расхождение с Q8_0 по замеру Unsloth: меньше — ближе к оригиналу (0,05 почти незаметно, 0,2+ заметно).',
      howTitle: 'Откуда сборки и что проверено',
      how: 'Официально выложены только BF16 (~360 ГБ) и FP8 (~180 ГБ) — обе больше 128 ГБ. Для Mac: MTPLX-сборки (Youssofal, mtplx.com) выносят n-gram-таблицы в отдельный файл ~32 ГБ и читают их с SSD, используют MTP-голову; замер на M5 Max 128 ГБ, MTPLX 2.11.3: 73,5 ток/с с MTP против 43,8 без, 61,8 ток/с на 109K контекста, 50,3 на 200K. Калькулятор даёт 66 и 55 — расхождение около 10 %. mlx-community 4bit и TensorFold грузят модель целиком. GGUF Unsloth: n-gram-таблицы не ниже 4 бит, MTP — отдельным файлом и пока только в ветке llama.cpp qwen4exp/mtp. Strata 0.2.9 на M5 Max (docs/MAC.md): свои сборки Q2_0 — 119,5 ток/с с MTP (87,4 без), IQ3_XXS — 108,9, Unsloth UD-Q4_K_XL — 94 (60,7 без MTP), промпт ~1430 ток/с; таблицы 28,8 ГБ на SSD; нужен macOS 27 (на 15 и 26 падает, issue #4634), один запрос за раз. Обычный llama.cpp Flash-Next пока не поддерживает (черновик PR), GGUF идут через Strata, Ollama или ветку Unsloth. AtomicChat утверждает, что их GGUF держит таблицы на SSD, и приводит 36 ток/с на MacBook 64 ГБ — не проверено, калькулятор этого не учитывает. NVFP4 и FP8 — только vLLM и Strata на NVIDIA. Не найдены: MLX 3/5/6/8 бит, DWQ, сборки bartowski и lmstudio-community. Производные без проверенных размеров: OrcaRouter Uncensored (GGUF и MLX), AtomicChat Uncensored, ISTA-DASLab Coder (по списку Strata).',
      list: [
        { label: 'MTPLX Optimized Speed', repo: HF + 'Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed', sizeGB: 115.06, engines: ['mlx'], ssd: true, quant: 'MLX4', rec: 'для M5 Max 128',
          q: '4 бит; 8 бит — индексатор и выход внимания, общий эксперт, маршрутизатор, embeddings; MTP 4', note: 'таблицы 32 ГБ на SSD, MTP-голова; рекомендована авторами MTPLX для 128 ГБ' },
        { label: 'MTPLX Bare Speed', repo: HF + 'Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed', sizeGB: 106.3, engines: ['mlx'], ssd: true, quant: 'MLX4',
          q: 'ровно 4 бит', note: 'размер по mtplx.com; для 96 ГБ и больше' },
        { label: 'MTPLX Optimized Quality', repo: HF + 'Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality', sizeGB: 169.96, engines: ['mlx'], ssd: true, quant: 'MLX8',
          q: '8 бит, таблицы 4', note: 'по mtplx.com — для 256 ГБ' },
        { label: 'oMLX oQ4e-mtp', repo: 'oMLX (github.com/jundot/omlx), сборка oQ4e-mtp', sizeGB: 105.5, engines: ['mlx'], ssd: false, quant: 'MLX4',
          q: '4 бит', note: 'в памяти 104–107 ГБ (проверка 27.10.2026); KV-кэш на SSD; замер: 110–120 ток/с на 16K, 64–76 на 128K, промпт ~2,8K ток/с' },
        { label: 'MLX 4-bit + MTP', repo: HF + 'mlx-community/Qwen3.8-Flash-Next-4bit-mtp', sizeGB: 113.27, engines: ['mlx'], ssd: false, quant: 'MLX4',
          q: '4 бит', note: 'mlx-lm с MTP-головой; таблицы в памяти' },
        { label: 'MLX 4-bit', repo: HF + 'mlx-community/Qwen3.8-Flash-Next-4bit', sizeGB: 111.55, engines: ['mlx'], ssd: false, mtp: false, quant: 'MLX4',
          q: '4 бит', note: 'обычный mlx-lm, без MTP; таблицы в памяти. Та же сборка у TensorFold (111,6 ГБ)' },
        { label: 'Ollama MLX (125b-mlx)', repo: 'ollama.com/library/qwen3.8-flash-next', sizeGB: 105, engines: ['ollama'], ssd: false, mtp: false, quant: 'MLX4',
          q: '4 бит', note: 'тег по умолчанию; что лежит в 105 ГБ, Ollama не пишет' },
        { label: 'Ollama Q4_K_M', repo: 'ollama.com/library/qwen3.8-flash-next:125b-a6b-q4_K_M', sizeGB: 120, engines: ['ollama'], quant: 'Q4_K_M',
          q: 'Q4_K_M', note: 'GGUF через Ollama' },
        { label: 'Unsloth UD-IQ1_S', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 72.55, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'IQ2_XXS',
          q: 'KLD 0,40', note: 'крайний случай: совпадение с Q8_0 77 %' },
        { label: 'Unsloth UD-Q2_K_XL', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 78.87, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'Q2_K',
          q: 'KLD 0,23', note: 'совпадение с Q8_0 83 %' },
        { label: 'Unsloth UD-IQ3_XXS', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 81.96, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'IQ3_XXS',
          q: 'KLD 0,17', note: 'совпадение 85 %' },
        { label: 'Unsloth UD-Q3_K_XL', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 89.99, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'Q3_K_M',
          q: 'KLD 0,11', note: 'совпадение 88 %' },
        { label: 'Unsloth UD-IQ4_XS', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 93.68, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'IQ4_XS',
          q: 'KLD 0,08', note: 'совпадение 90 %' },
        { label: 'Unsloth UD-Q4_K_XL', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 111.33, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'UD_Q4', rec: 'лучший GGUF до 128',
          q: 'KLD 0,05', note: 'совпадение 92 %; MTP — отдельный файл 1,9–2,8 ГБ' },
        { label: 'Unsloth UD-Q5_K_XL', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 158.29, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'Q5_K_M',
          q: 'KLD 0,03', note: 'совпадение 94 %' },
        { label: 'Unsloth UD-Q6_K_XL', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 169.17, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'Q6_K',
          q: 'KLD 0,027', note: 'почти как Q8_0' },
        { label: 'Unsloth Q8_0', repo: HF + 'unsloth/Qwen3.8-Flash-Next-GGUF', sizeGB: 188.23, engines: ['llama.cpp', 'strata', 'ktrans'], quant: 'Q8_0',
          q: 'эталон', note: 'точка отсчёта для KLD' },
        { label: 'AtomicChat AD-3.84bpw IQ4_XS', repo: HF + 'AtomicChat/Qwen3.8-Flash-Next-GGUF', sizeGB: 84.93, engines: ['llama.cpp'], quant: 'IQ4_XS',
          q: 'нет замера', note: 'imatrix; авторы обещают таблицы на SSD — не проверено' },
        { label: 'AtomicChat AD-4.27bpw Q4_K_M', repo: HF + 'AtomicChat/Qwen3.8-Flash-Next-GGUF', sizeGB: 94.53, engines: ['llama.cpp'], quant: 'Q4_K_M',
          q: 'нет замера', note: 'у авторов: 36 ток/с и промпт 518 ток/с на MacBook 64 ГБ' },
        { label: 'AtomicChat AD-5.00bpw Q5_K_M', repo: HF + 'AtomicChat/Qwen3.8-Flash-Next-GGUF', sizeGB: 110.53, engines: ['llama.cpp'], quant: 'Q5_K_M',
          q: 'нет замера', note: 'самый плотный GGUF, который ещё помещается в 128 ГБ' },
        { label: 'NVIDIA NVFP4', repo: HF + 'nvidia/Qwen3.8-Flash-Next-NVFP4', sizeGB: 132.73, engines: ['vllm', 'strata'], vendors: ['nvidia'], quant: 'NVFP4',
          q: 'FP4 с калибровкой', note: 'только NVIDIA Blackwell' },
        { label: 'Qwen FP8 (официальная)', repo: HF + 'Qwen/Qwen3.8-Flash-Next-FP8', sizeGB: 180, engines: ['vllm', 'ktrans'], vendors: ['nvidia', 'amd'], quant: 'Q8_0', kvBits: 8.5,
          q: 'почти без потерь', note: 'размер — оценка; только видеокарты' },
      ],
    },
    'DeepSeek V4.1 Flash': {
      note: 'Размеры — из списков файлов на Hugging Face (01.11.2026). Engram-таблицы (196 млрд параметров) во всех сборках — отдельный файл: IQ4_NL 110,6 ГБ у ISTA-DASLab и Unsloth, FP8 202,8 ГБ у ds4; бит на вес считается только по основной части. Качество: у ISTA — доля среднего балла оригинала по AIME25, GPQA-D и LiveCodeBench; у Unsloth — KLD к оригиналу и совпадение первого токена.',
      howTitle: 'Откуда сборки и что проверено',
      how: 'Официальная сборка — FP8 плюс FP4-эксперты, 510 ГБ; NVIDIA NVFP4 — 429 ГБ; обе только для серверов. Основная часть модели у любой сборки — от 120 ГБ, поэтому на Mac 128 ГБ целиком она не влезает: эксперты подкачиваются с SSD. Замеры на M5 Max 128 ГБ: Strata 0.2.9 с ISTA 2,25 бита — 13–17,6 ток/с (по умолчанию 5–6,7 из-за бага #4771, обход DS4_BUSY_CAP=2000), промпт 240–500 ток/с; ds4 с V4.1 Flash Q2 — 13,4 ток/с. Числа 34–39 ток/с у ds4 относятся к прошлой V4 Flash (284B), которая влезает в память. Для сравнения: M3 Ultra 256 ГБ — 21–45 ток/с (ds4, Rapid-MLX), три M5 Max по Thunderbolt — 35,6. В Ollama есть только облачные теги. Не включены: OrcaRouter abliterated (Mix-128G 224,6 ГБ), Strata-сборка kaushikvira GSQ-agentic (под карту 72 ГБ), mlx-community MLX-2bit/4bit без проверенной базы.',
      list: [
        { label: 'ISTA-DASLab IQ2_XS (2,25 бита)', repo: HF + 'ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF', sizeGB: 265.8, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ2_XXS', rec: 'в комплекте',
          q: '99,8 % оригинала', note: 'в Strata — ist-das-2.25bpw; основная часть 155,2 ГБ' },
        { label: 'ISTA-DASLab IQ2_XXS (2,00 бита)', repo: HF + 'ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF', sizeGB: 248.8, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ2_XXS',
          q: '100 % оригинала', note: 'в Strata — ist-das-2.00bpw; основная часть 138,2 ГБ' },
        { label: 'ISTA-DASLab IQ1_M (1,75 бита)', repo: HF + 'ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF', sizeGB: 231.3, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ2_XXS',
          q: '98,7 % оригинала', note: 'основная часть 120,7 ГБ — ближе всего к памяти Mac 128' },
        { label: 'ds4 Q2 (antirez)', repo: HF + 'antirez/deepseek-v4.1-flash-gguf', sizeGB: 365.7, tablesGB: 202.8, engines: ['ds4'], quant: 'Q2_K',
          q: 'нет замера', note: 'эксперты IQ2_XXS/Q2_K, Engram FP8; сборка из V4.1 Flash без 1017' },
        { label: 'ds4 Q2 1017 (nazeshinjite)', repo: HF + 'nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF', sizeGB: 365.7, tablesGB: 202.8, engines: ['ds4'], quant: 'Q2_K',
          q: 'нет замера', note: '2,36 бита с imatrix из весов 1017; у автора «до 20 ток/с на 128 ГБ» — не проверено' },
        { label: 'ds4 Q4 (antirez)', repo: HF + 'antirez/deepseek-v4.1-flash-gguf', sizeGB: 518.6, tablesGB: 202.8, engines: ['ds4'], quant: 'Q4_K_M',
          q: 'нет замера', note: 'эксперты Q4_K' },
        { label: 'Unsloth UD-IQ1_S', repo: HF + 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', sizeGB: 233.0, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ2_XXS',
          q: 'KLD 0,46', note: 'совпадение 83 %; таблицы считаю IQ4_NL — Unsloth кладёт их последним шардом' },
        { label: 'Unsloth UD-IQ2_XXS', repo: HF + 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', sizeGB: 300.5, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ2_XXS',
          q: 'KLD 0,20', note: 'совпадение 90,5 %' },
        { label: 'Unsloth UD-Q2_K_XL', repo: HF + 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', sizeGB: 334.8, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'Q2_K',
          q: 'KLD 0,14', note: 'совпадение 91,5 %' },
        { label: 'Unsloth UD-IQ3_XXS', repo: HF + 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', sizeGB: 394.7, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'IQ3_XXS',
          q: 'KLD 0,06', note: 'совпадение 94,6 %' },
        { label: 'Unsloth UD-Q4_K_XL', repo: HF + 'unsloth/DeepSeek-V4.1-Flash-1017-GGUF', sizeGB: 500.7, tablesGB: 110.6, engines: ['strata', 'llama.cpp', 'ktrans'], quant: 'Q4_K_M',
          q: 'KLD 0,009', note: 'совпадение 98 %; почти оригинал' },
        { label: 'MLX oQ2e-mtp', repo: HF + 'mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-mtp', sizeGB: 313.3, tablesGB: 122.9, engines: ['mlx'], ssd: true, quant: 'MLX4',
          q: 'нет замера', note: 'смешанные 2 бита с MTP; Engram считаю как у oQ4e (122,9 ГБ)' },
        { label: 'MLX oQ4e-mtp', repo: HF + 'mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp', sizeGB: 432.0, tablesGB: 122.9, engines: ['mlx'], ssd: true, quant: 'MLX4',
          q: 'нет замера', note: 'основная часть 300 ГБ' },
        { label: 'Rapid-MLX GPTQ', repo: HF + 'rapid-mlx/DeepSeek-V4.1-Flash-1017-MLX', sizeGB: 338.8, tablesGB: 122.9, engines: ['mlx'], ssd: true, quant: 'MLX4',
          q: 'нет замера', note: 'в памяти ~216 ГБ — для Mac 256 ГБ; на M3 Ultra 33–45 ток/с' },
        { label: 'NVIDIA NVFP4', repo: HF + 'nvidia/DeepSeek-V4.1-Flash-1017-NVFP4', sizeGB: 429.0, engines: ['vllm'], vendors: ['nvidia'], quant: 'NVFP4',
          q: 'FP4 с калибровкой', note: 'серверы на Blackwell' },
        { label: 'DeepSeek официальная (FP8 + FP4)', repo: HF + 'deepseek-ai/DeepSeek-V4.1-Flash-1017', sizeGB: 510.3, engines: ['vllm', 'ktrans'], vendors: ['nvidia', 'amd'], quant: 'Q8_0',
          q: 'оригинал', note: 'Engram внутри' },
      ],
    },
    'Qwen3.8 27B': {
      note: 'Размеры — из списков файлов на Hugging Face и ollama.com (01.11.2026); бит на вес = размер × 8 ÷ 27 млрд (в некоторые файлы входят зрение и MTP-голова, поэтому бит чуть больше). Качество: KL к BF16 по замерам авторов сборок (MTPLX — свой набор задач по коду, bartowski — wiki); меньше — ближе к оригиналу. MTPLX угадывает по 3 токена вперёд: ×2,3 к скорости у 4-битных сборок и ×3,0 у 8-битной (замер на M5 Max 128 ГБ).',
      howTitle: 'Откуда сборки и что проверено',
      how: 'Замеры MTPLX на MacBook Pro M5 Max 128 ГБ (mtplx.com/benchmarks, версии 2.7–2.12): задача по коду — Bare Speed 65,2 ток/с, Optimized Speed 58,7, Optimized Quality 40,6; после промпта 16K — 51,0; на 88K контекста — 30,4, на 147K — 18,4 (калькулятор на длинном контексте завышает: MTP угадывает хуже); промпт на 88K — 535 ток/с, калькулятор занижает его почти вдвое (~290). Там же oMLX 0.5.7 со своей 4-битной MTP-сборкой — 63,3, LM Studio на длинном ответе — 17,4 против 32,4 у MTPLX. Strata Qwen3.8 27B не поддерживает (только Qwen3.6/3.5 27B). В llama.cpp MTP работает с b10896 (bartowski, ggml-org кладут MTP в сборку), но на Mac выигрыша пока нет. Есть ещё unsloth (все кванты от IQ1_S до BF16, без KLD), lmstudio-community GGUF и MLX 4/6/8 бит, производные (abliterated, Uncensored, Swift, Coder390) — их качество не проверено.',
      list: [
        { label: 'MTPLX Optimized Speed', repo: HF + 'Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed', sizeGB: 20.70, engines: ['mlx'], mtpGain: 2.3, quant: 'MLX4',
          q: 'KL 0,022', note: '4 бит, чувствительные слои выше; в памяти 23,6 ГБ' },
        { label: 'MTPLX Optimized Quality', repo: HF + 'Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality', sizeGB: 29.97, engines: ['mlx'], mtpGain: 3.0, quant: 'MLX8', rec: 'в комплекте',
          q: 'KL 0,001', note: '8 бит, чувствительные части 16; практически оригинал' },
        { label: 'MTPLX Bare Speed', repo: HF + 'Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed', sizeGB: 16.31, engines: ['mlx'], mtpGain: 2.3, quant: 'MLX4',
          q: 'KL 0,038', note: 'ровно 4 бит' },
        { label: 'MLX 8-bit', repo: HF + 'mlx-community/Qwen3.8-27B-8bit', sizeGB: 29.53, engines: ['mlx'], mtp: false, quant: 'MLX8',
          q: 'почти без потерь', note: 'mlx-lm без MTP; то же у lmstudio-community (29,5 ГБ)' },
        { label: 'MLX 6-bit (LM Studio)', repo: HF + 'lmstudio-community/Qwen3.8-27B-MLX-6bit', sizeGB: 22.80, engines: ['mlx'], mtp: false, quant: 'MLX8',
          q: 'нет замера', note: 'без MTP' },
        { label: 'MLX OptiQ-4bit', repo: HF + 'mlx-community/Qwen3.8-27B-OptiQ-4bit', sizeGB: 20.68, engines: ['mlx'], mtp: false, quant: 'MLX4',
          q: 'нет замера', note: 'смешанные биты по чувствительности; MTP-тензоры приложены, но требуют правки' },
        { label: 'MLX 4-bit', repo: HF + 'mlx-community/Qwen3.8-27B-4bit', sizeGB: 16.08, engines: ['mlx'], mtp: false, quant: 'MLX4',
          q: 'нет замера', note: 'без MTP; есть nvfp4 (16,1) и mxfp4 (15,2)' },
        { label: 'MLX oQ6 (oMLX)', repo: HF + 'mlx-community/Qwen3.8-27B-oQ6', sizeGB: 23.33, engines: ['mlx'], mtp: false, quant: 'MLX8',
          q: 'нет замера', note: 'есть и oQ4 — 16,7 ГБ' },
        { label: 'MLX BF16', repo: HF + 'mlx-community/Qwen3.8-27B-bf16', sizeGB: 54.74, engines: ['mlx'], mtp: false, quant: 'FP16',
          q: 'оригинал', note: 'без MTP' },
        { label: 'bartowski Q8_0', repo: HF + 'bartowski/Qwen3.8-27B-GGUF', sizeGB: 29.12, engines: ['llama.cpp'], quant: 'Q8_0',
          q: 'KLD 0,0009', note: 'MTP внутри (llama.cpp b10896+)' },
        { label: 'bartowski Q6_K', repo: HF + 'bartowski/Qwen3.8-27B-GGUF', sizeGB: 23.86, engines: ['llama.cpp'], quant: 'Q6_K',
          q: 'нет в выдержке', note: '' },
        { label: 'bartowski Q5_K_M', repo: HF + 'bartowski/Qwen3.8-27B-GGUF', sizeGB: 20.92, engines: ['llama.cpp'], quant: 'Q5_K_M',
          q: 'нет в выдержке', note: '' },
        { label: 'bartowski Q4_K_M', repo: HF + 'bartowski/Qwen3.8-27B-GGUF', sizeGB: 17.44, engines: ['llama.cpp'], quant: 'Q4_K_M',
          q: 'KLD 0,014', note: 'у Unsloth UD-Q4_K_XL — 17,6 ГБ, у ggml-org Q4_K_M — 19,0' },
        { label: 'bartowski Q3_K_M', repo: HF + 'bartowski/Qwen3.8-27B-GGUF', sizeGB: 13.40, engines: ['llama.cpp'], quant: 'Q3_K_M',
          q: 'KLD 0,056', note: '' },
        { label: 'ISTA-DASLab IQ2_S-mtp', repo: HF + 'ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF', sizeGB: 9.61, engines: ['llama.cpp'], quant: 'IQ2_XXS',
          q: 'нет замера', note: 'GSQ-RCO; для 16 ГБ' },
        { label: 'Ollama qwen3.8:27b', repo: 'ollama.com/library/qwen3.8', sizeGB: 18, engines: ['ollama'], quant: 'Q4_K_M',
          q: 'не указано', note: 'есть и :27b-mlx (18 ГБ)' },
        { label: 'Qwen FP8 (официальная)', repo: HF + 'Qwen/Qwen3.8-27B-FP8', sizeGB: 30.89, engines: ['vllm'], vendors: ['nvidia', 'amd'], quant: 'Q8_0',
          q: 'почти без потерь', note: 'с MTP; для видеокарт' },
        { label: 'NVIDIA NVFP4', repo: HF + 'nvidia/Qwen3.8-27B-NVFP4', sizeGB: 21.95, engines: ['vllm'], vendors: ['nvidia'], quant: 'NVFP4',
          q: 'FP4 + FP8 во внимании', note: 'только Blackwell' },
      ],
    },
    'Qwen4-35B': {
      note: 'Размеры — из списков файлов на Hugging Face (04.12.2026); бит на вес = размер × 8 ÷ 56,8 млрд, n-gram-таблицы в счёте (у oQ3e–oQ6e таблицы 4-бит, у oQ8e 8-бит; бит — по основной части); oQ8e-mtp добавлена 05.12.2026. Замеров качества у сборок пока нет.',
      howTitle: 'Откуда сборки и где они запускаются',
      how: 'Qwen выложила BF16 (113 ГБ) и FP8 (60 ГБ). Mac: MTPLX 2.13 и mlx-lm модель не знают (qwen4_exp в mlx-lm — это Flash-Next). Сборки mlx-community oQ3e/oQ4e/oQ6e/oQ8e-mtp запускает oMLX 0.8.5: n-gram-таблицы (12,8–23 ГБ) можно держать на SSD (настройка SSD N-gram Offload), MTP работает. Обычные mlx-community 3/4/6 бит и частная 8-битная — через mlx-vlm, без MTP и без видео, таблицы в памяти. GGUF: llama.cpp с 03.12.2026 (PR #33626), MTP — отдельный файл 1,3–3,8 ГБ (на Mac ускорения не даёт), энкодер зрения — mmproj 0,9 ГБ; на Mac llama.cpp с этой архитектурой (линейное внимание) медленнее MLX. NVIDIA: FP8 официальная и NVFP4 — vLLM, SGLang.',
      list: [
        { label: 'MLX oQ3e-mtp', repo: HF + 'mlx-community/Qwen4-35B-A3B-oQ3e-mtp', sizeGB: 30.86, tablesGB: 12.8, engines: ['mlx'], ssd: true, quant: 'Q3_K_M',
          q: 'нет замера', note: 'смешанные 3 бита, MTP; с таблицами на SSD в памяти 18 ГБ; oMLX' },
        { label: 'MLX oQ4e-mtp', repo: HF + 'mlx-community/Qwen4-35B-A3B-oQ4e-mtp', sizeGB: 35.22, tablesGB: 12.8, engines: ['mlx'], ssd: true, quant: 'MLX4', rec: 'быстрая для Mac',
          q: 'нет замера', note: 'смешанные 4 бита, MTP; с таблицами на SSD в памяти 22,4 ГБ; oMLX' },
        { label: 'MLX oQ6e-mtp', repo: HF + 'mlx-community/Qwen4-35B-A3B-oQ6e-mtp', sizeGB: 48.72, tablesGB: 17.9, engines: ['mlx'], ssd: true, quant: 'Q6_K', rec: 'качество для Mac',
          q: 'нет замера', note: '6 бит, MTP; с таблицами на SSD в памяти 30,8 ГБ; oMLX' },
        { label: 'MLX oQ8e-mtp', repo: HF + 'mlx-community/Qwen4-35B-A3B-oQ8e-mtp', sizeGB: 62.06, tablesGB: 23.04, engines: ['mlx'], ssd: true, quant: 'MLX8',
          q: 'почти без потерь', note: '8 бит группами по 64 с imatrix (8,5 бит на основе), таблица 8 бит группами по 32; MTP; с таблицей на SSD в памяти 39 ГБ; oMLX' },
        { label: 'MLX 4-bit (mlx-community)', repo: HF + 'mlx-community/Qwen4-35B-A3B-4bit', sizeGB: 32.15, engines: ['mlx'], ssd: false, mtp: false, quant: 'MLX4',
          q: 'ровно 4 бит', note: 'mlx-vlm: текст и картинки, без MTP и видео' },
        { label: 'MLX 6-bit (mlx-community)', repo: HF + 'mlx-community/Qwen4-35B-A3B-6bit', sizeGB: 46.03, engines: ['mlx'], ssd: false, mtp: false, quant: 'Q6_K',
          q: 'ровно 6 бит', note: 'mlx-vlm, без MTP' },
        { label: 'MLX 8-bit (cguldogan)', repo: HF + 'cguldogan/Qwen4-35B-A3B-8bit', sizeGB: 59.88, engines: ['mlx'], ssd: false, mtp: false, quant: 'MLX8',
          q: 'почти без потерь', note: 'частная сборка mlx-vlm, без MTP' },
        { label: 'Unsloth UD-IQ3_XXS', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 28.74, engines: ['llama.cpp', 'ollama'], quant: 'IQ3_XXS', q: 'нет замера', note: '' },
        { label: 'Unsloth UD-Q4_K_XL', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 36.24, engines: ['llama.cpp', 'ollama'], quant: 'UD_Q4', rec: 'лучший GGUF 4 бит',
          q: 'нет замера', note: 'MTP — отдельный файл 2 ГБ' },
        { label: 'ggml-org Q4_K_M', repo: HF + 'ggml-org/Qwen4-35B-A3B-GGUF', sizeGB: 36.01, engines: ['llama.cpp', 'ollama'], quant: 'Q4_K_M', q: 'нет замера', note: 'от разработчиков llama.cpp' },
        { label: 'Unsloth UD-Q5_K_XL', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 43.2, engines: ['llama.cpp', 'ollama'], quant: 'Q5_K_M', q: 'нет замера', note: '' },
        { label: 'Unsloth UD-Q6_K_XL', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 52.21, engines: ['llama.cpp', 'ollama'], quant: 'Q6_K', q: 'нет замера', note: '' },
        { label: 'Unsloth Q8_0', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 59.99, engines: ['llama.cpp', 'ollama'], quant: 'Q8_0', q: 'почти без потерь', note: '' },
        { label: 'Unsloth UD-Q8_K_XL', repo: HF + 'unsloth/Qwen4-35B-A3B-GGUF', sizeGB: 62.29, engines: ['llama.cpp', 'ollama'], quant: 'Q8_0', q: 'почти без потерь', note: 'чувствительные слои в 16 бит' },
        { label: 'RadixArk NVFP4', repo: HF + 'RadixArk/Qwen4-35B-A3B-NVFP4', sizeGB: 46.88, engines: ['vllm'], vendors: ['nvidia'], quant: 'NVFP4',
          q: 'FP4 с калибровкой', note: 'Blackwell (RTX 50, GB10)' },
        { label: 'Qwen официальная FP8', repo: HF + 'Qwen/Qwen4-35B-A3B-FP8', sizeGB: 60.17, engines: ['vllm'], vendors: ['nvidia', 'amd'], quant: 'Q8_0',
          q: 'оригинал', note: 'одна карта от 80 ГБ' },
      ],
    },
    'GigaChat4 37B': {
      note: 'Размеры — из списков файлов на Hugging Face (28.11.2026); бит на вес = размер × 8 ÷ 38,3 млрд (в GGUF и FP8 входит MTP-голова, в MLX-сборках её нет). Качество MLX — расхождение с BF16 по замеру Xylolabs (KL и совпадение первого токена); у остальных сборок замеров нет.',
      howTitle: 'Откуда сборки и где они запускаются',
      how: 'Сбер выложил FP8 (41,3 ГБ, одна H100), BF16 и свои GGUF от Q4_K_M до BF16 с MTP-головой; AtomicChat выложил те же файлы ещё раз. Оболочек на 28.11.2026 мало: SGLang поддерживает модель штатно, vLLM — через ветку PR #69762, llama.cpp — через ветку PR #32767 (не влита; MTP работает на коммите 0541e50 — ×1,42 на H100, на свежем master падает). Ollama, LM Studio и MTPLX 2.12.3 модель не запускают. На Mac остаются MLX-сборки в mlx-lm 0.32.2 с файлом gigachat4.py от Xylolabs (без MTP) и llama.cpp из ветки PR; замеров на Mac нет. Лицензия 37B — Noncommercial License for individuals 1.0: только личное некоммерческое использование, бизнесу, госучреждениям, учебным и благотворительным организациям нельзя. У 708B лицензия MIT, но даже Q4_K_M занимает 429 ГБ.',
      list: [
        { label: 'ai-sage Q4_K_M', repo: HF + 'ai-sage/GigaChat4-37B-A4B-GGUF', sizeGB: 23.25, engines: ['llama.cpp'], quant: 'Q4_K_M',
          q: 'нет замера', note: 'официальная, с MTP-головой' },
        { label: 'ai-sage Q6_K', repo: HF + 'ai-sage/GigaChat4-37B-A4B-GGUF', sizeGB: 31.48, engines: ['llama.cpp'], quant: 'Q6_K',
          q: 'нет замера', note: 'официальная, с MTP-головой' },
        { label: 'ai-sage Q8_0', repo: HF + 'ai-sage/GigaChat4-37B-A4B-GGUF', sizeGB: 40.74, engines: ['llama.cpp'], quant: 'Q8_0',
          q: 'почти без потерь', note: 'официальная, с MTP-головой' },
        { label: 'ai-sage BF16', repo: HF + 'ai-sage/GigaChat4-37B-A4B-GGUF', sizeGB: 76.58, engines: ['llama.cpp'], quant: 'FP16',
          q: 'без потерь', note: 'официальная, два файла' },
        { label: 'Xylolabs MLX 4-bit', repo: HF + 'Xylolabs/GigaChat4-37B-A4B-MLX-4bit', sizeGB: 22.29, engines: ['mlx'], mtp: false, quant: 'MLX4',
          q: 'KL 0,08, первый токен 91 %', note: 'эксперты 4 бит, остальное 8; без MTP' },
        { label: 'Xylolabs MLX 8-bit', repo: HF + 'Xylolabs/GigaChat4-37B-A4B-MLX-8bit', sizeGB: 39.84, engines: ['mlx'], mtp: false, quant: 'MLX8', rec: 'для Mac от 64 ГБ',
          q: 'KL 0,012, первый токен 96 %', note: 'без MTP' },
        { label: 'skyzer4ever MLX 4-bit', repo: HF + 'skyzer4ever/GigaChat4-37B-A4B-MLX-4bit', sizeGB: 21.06, engines: ['mlx'], mtp: false, quant: 'MLX4',
          q: 'нет замера', note: 'без MTP' },
        { label: 'skyzer4ever MLX 8-bit', repo: HF + 'skyzer4ever/GigaChat4-37B-A4B-MLX-8bit', sizeGB: 39.73, engines: ['mlx'], mtp: false, quant: 'MLX8',
          q: 'нет замера', note: 'без MTP' },
        { label: 'skyzer4ever IQ2_M', repo: HF + 'skyzer4ever/GigaChat4-37B-A4B-imatrix-GGUF', sizeGB: 13.32, engines: ['llama.cpp'], quant: 'IQ2_XXS',
          q: 'нет замера', note: 'imatrix; для 16–24 ГБ' },
        { label: 'skyzer4ever IQ3_XXS', repo: HF + 'skyzer4ever/GigaChat4-37B-A4B-imatrix-GGUF', sizeGB: 15.5, engines: ['llama.cpp'], quant: 'IQ3_XXS',
          q: 'нет замера', note: 'imatrix' },
        { label: 'skyzer4ever IQ4_XS', repo: HF + 'skyzer4ever/GigaChat4-37B-A4B-imatrix-GGUF', sizeGB: 20.6, engines: ['llama.cpp'], quant: 'IQ4_XS',
          q: 'нет замера', note: 'imatrix' },
        { label: 'Xylolabs Q5_K_M', repo: HF + 'Xylolabs/GigaChat4-37B-A4B-GGUF', sizeGB: 27.22, engines: ['llama.cpp'], quant: 'Q5_K_M',
          q: 'нет замера', note: 'есть и Q4_K_M, Q6_K, Q8_0' },
        { label: 'necrasov-ilya Mixed20', repo: HF + 'necrasov-ilya/GigaChat4-37B-A4B-Mixed20-GGUF', sizeGB: 21.43, engines: ['llama.cpp'], quant: 'IQ4_XS',
          q: 'нет замера', note: 'смешанные биты; там же Calibrated 16,7 и 20,1 ГБ' },
        { label: 'ai-sage FP8 (официальная)', repo: HF + 'ai-sage/GigaChat4-37B-A4B', sizeGB: 41.3, engines: ['vllm'], vendors: ['nvidia', 'amd'], quant: 'Q8_0',
          q: 'почти без потерь', note: 'SGLang, vLLM; с MTP' },
      ],
    },
  };
  // BUILDS[начало имени модели] = { note, how — пояснения для страницы; list — сборки }
  const buildsInfo = model => { const k = Object.keys(BUILDS).find(p => model.name?.startsWith(p)); return k ? BUILDS[k] : null; };
  const buildsFor = model => buildsInfo(model)?.list ?? [];

  for (const md of MODELS) {
    if (MTP_PREFIXES.some(p => md.name.startsWith(p))) md.mtp = true;
    if (STRATA_PREFIXES.some(p => md.name.startsWith(p))) md.strata = true;
  }

  // Окно контекста: maxCtx — родное (на нём модель обучена и его заявляет производитель; YaRN, уже включённый в config.json
  // при обучении, сюда входит — так у DeepSeek V4, Kimi, GPT-OSS, Phi, Mistral). extCtx — то, что пользователь включает сам
  // (YaRN в config, флаги сервера), с ценой в extWarn. Сверено с config.json и карточками Hugging Face 08.11.2026.
  const QWEN_YARN = 'по карточке Qwen, статический YaRN (так его делают llama.cpp, MLX, vLLM) растягивает позиции на весь разговор и может ухудшать ответы на коротких текстах — включайте только под длинные документы и с наименьшим нужным множителем';
  const CONFIG_ONLY = 'столько допускает config.json, но производитель заявляет только родное окно — дальше качество не гарантировано';
  const NEMOTRON_1M = { extCtx: 1048576, extHow: 'флагом сервера (VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 или SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1), RoPE не растягивается' };
  const CTX = [
    [['Qwen2.5 7B', 'Qwen2.5 14B', 'Qwen2.5 32B', 'Qwen2.5 72B', 'Qwen3 4B', 'Qwen3 8B', 'Qwen3 14B', 'Qwen3 32B'],
      { maxCtx: 32768, extCtx: 131072, extHow: 'YaRN ×4 (вписать rope_scaling в config.json)', extWarn: QWEN_YARN }],
    [['Qwen3 30B-A3B', 'Qwen3 235B-A22B'], { extCtx: 1010000, extHow: 'Dual Chunk Attention и разреженное внимание (версии 2507, флаги vLLM/SGLang)',
      ctxNote: 'окно 256K — у версий 2507 и Coder; исходная Qwen3 весны 2025 — 32K, с YaRN ×4 до 128K' }],
    [['Qwen3-Coder 480B'], { extCtx: 1000000, extHow: 'YaRN (по карточке)' }],
    [['Qwen3-Next', 'Qwen3.5 4B', 'Qwen3.5 9B', 'Qwen3.5 27B', 'Qwen3.5 35B', 'Qwen3.5 122B', 'Qwen3.5 397B'], { extCtx: 1010000, extHow: 'YaRN ×4', extWarn: QWEN_YARN }],
    [['Qwen3.8 27B', 'Qwen3.8-Flash-Next'], { extCtx: 1000000, extHow: 'YaRN', extWarn: QWEN_YARN }],
    [['Llama 4 Scout'], { maxCtx: 10485760 }],
    [['Gemma 4 12B'], { maxCtx: 262144 }],
    [['Mistral Small 4'], { maxCtx: 262144, extCtx: 1048576, extHow: 'по config.json (YaRN ×128 от 8K)', extWarn: CONFIG_ONLY }],
    [['DeepSeek-V2', 'DeepSeek V3'], { extCtx: 163840, extHow: 'по config.json (YaRN ×40 от 4K)', extWarn: CONFIG_ONLY }],
    [['GLM-5 '], { maxCtx: 202752, ctxNote: 'у GLM-5 — 200K по config.json; 1M подтверждён только у GLM-5.3-Flash' }],
    [['MiniMax-M2.5'], { maxCtx: 196608 }],
    [['Ring-2.6-1T', 'Ling-3.0-flash-VL'], { extCtx: 262144, extHow: 'YaRN ×2 (рецепт карточки)' }],
    [['SmolLM3'], { extCtx: 131072, extHow: 'YaRN ×2 (по карточке, в config.json не включён)' }],
    [['Nemotron 3 Nano', 'Nemotron 3 Super', 'Nemotron 3 Ultra', 'Nemotron 3.5 Lightning'], NEMOTRON_1M],
    [['Ripple-65B'], { extCtx: 2097152, extHow: 'по config.json', extWarn: CONFIG_ONLY }],
    [['Maxwell-V1-Flash'], { extCtx: 524288, extHow: 'по config.json', extWarn: CONFIG_ONLY }],
  ];
  for (const [prefixes, v] of CTX) for (const p of prefixes) {
    const hit = MODELS.filter(md => md.name.startsWith(p));
    if (!hit.length) throw new Error('CTX: нет модели ' + p);
    hit.forEach(md => Object.assign(md, v));
  }

  // Железо. memGB — память ускорителя (или вся ОЗУ при unified). tflops — практичные FP16 без разрежённости
  // (у NVIDIA это половина маркетинговых tensor-цифр, у Apple M1–M4 — пиковые FP32; у M5/M6 с нейроускорителями в GPU
  // взято ×2 к M4-аналогу, консервативно к заявленным ×3–4). Для дискретных карт sysMemGB/sysBandwidthGBs — ОЗУ под выгрузку.
  // Коробки и Mac проверены по спецификациям производителей 13.09.2026.
  const HARDWARE = [];
  // vendor — по группе: от него зависит, какие оболочки запускаются; ssdGBs — чтение с SSD при подкачке экспертов
  const vendorOf = (group, name) => /Apple/.test(group) ? 'apple' : /GB10|Jetson|^NVIDIA/.test(group) ? 'nvidia'
    : /Strix|^AMD/.test(group) ? 'amd' : /^Intel/.test(group) ? 'intel' : /процессор/.test(group) ? 'cpu'
    : /Intel/.test(name) ? 'intel' : /AMD/.test(name) ? 'amd' : 'qualcomm';
  const add = (group, name, memGB, bandwidthGBs, tflops, opts = {}) => {
    const vendor = vendorOf(group, name);
    HARDWARE.push({ group, name, memGB, bandwidthGBs, tflops, unified: false, sysMemGB: 32, sysBandwidthGBs: 80, sysTflops: 1,
      vendor, ssdGBs: vendor === 'apple' ? 12 : 6, ...opts });
  };
  const uni = (group, name, bw, tf, mems, def) => add(group, name, def ?? mems[Math.floor(mems.length / 2)], bw, tf, { unified: true, memOptions: mems });

  // --- Apple: что продаётся сейчас (сентябрь 2026)
  const G_MAC = 'Apple · текущие Mac';
  uni(G_MAC, 'Mac mini · M6 (12-core GPU)',                170,  13,  [16, 24, 32]);
  uni(G_MAC, 'Mac mini · M5 Pro (16/20-core GPU)',         307,  20,  [24, 48, 64]);
  uni(G_MAC, 'Mac Studio · M5 Max 32-core GPU',            460,  32,  [36, 48, 64, 128]);
  uni(G_MAC, 'Mac Studio · M5 Max 40-core GPU',            614,  40,  [36, 48, 64, 128], 128);
  uni(G_MAC, 'Mac Studio · M5 Ultra 64-core GPU',          1200, 64,  [96, 256, 512]);
  uni(G_MAC, 'Mac Studio · M5 Ultra 80-core GPU',          1200, 80,  [96, 256, 512], 512);
  uni(G_MAC, 'MacBook Pro 14" · M5',                       153,  10,  [16, 24, 32]);
  uni(G_MAC, 'MacBook Pro 14"/16" · M5 Pro 16-core GPU',   307,  16,  [16, 24, 32]);
  uni(G_MAC, 'MacBook Pro 14"/16" · M5 Pro 20-core GPU',   307,  20,  [24, 36, 48, 64, 128]);
  uni(G_MAC, 'MacBook Pro 14"/16" · M5 Max 32-core GPU',   460,  32,  [36, 48, 64, 128]);
  uni(G_MAC, 'MacBook Pro 14"/16" · M5 Max 40-core GPU',   614,  40,  [36, 48, 64, 128]);
  uni(G_MAC, 'MacBook Air 13"/15" · M5',                   153,  10,  [16, 24, 32]);
  uni(G_MAC, 'iMac · M4',                                  120,  4.6, [16, 24, 32]);

  // --- Apple: прошлые чипы (Mac mini, Studio, MacBook 2020–2025, б/у рынок)
  const G_OLD = 'Apple · прошлые чипы';
  uni(G_OLD, 'M1',        68,  2.6,  [8, 16]);
  uni(G_OLD, 'M1 Pro',    200, 5.2,  [16, 32]);
  uni(G_OLD, 'M1 Max',    400, 10.4, [32, 64]);
  uni(G_OLD, 'M1 Ultra',  800, 21,   [64, 128]);
  uni(G_OLD, 'M2',        100, 3.6,  [8, 16, 24]);
  uni(G_OLD, 'M2 Pro',    200, 6.8,  [16, 32]);
  uni(G_OLD, 'M2 Max',    400, 13.6, [32, 64, 96]);
  uni(G_OLD, 'M2 Ultra',  800, 27,   [64, 128, 192]);
  uni(G_OLD, 'M3',        100, 4.1,  [8, 16, 24]);
  uni(G_OLD, 'M3 Pro',    150, 7,    [18, 36]);
  uni(G_OLD, 'M3 Max 30-core GPU', 300, 10.6, [36, 96]);
  uni(G_OLD, 'M3 Max 40-core GPU', 400, 14,   [48, 64, 128]);
  uni(G_OLD, 'M3 Ultra',  800, 28,   [96, 256, 512]);
  uni(G_OLD, 'M4',        120, 4.6,  [16, 24, 32]);
  uni(G_OLD, 'M4 Pro',    273, 9.2,  [24, 48, 64]);
  uni(G_OLD, 'M4 Max 32-core GPU', 410, 14.5, [36]);
  uni(G_OLD, 'M4 Max 40-core GPU', 546, 18,   [48, 64, 128]);
  uni(G_OLD, 'M5 (первые MacBook Pro 14", 2025)', 153, 10, [16, 24, 32]);

  // --- Коробки на NVIDIA GB10: одна платформа, 64 (с 23.10.2026) или 128 ГБ LPDDR5X 273 ГБ/с, 1 PFLOP FP4 (≈60 TFLOPS FP16 практичных)
  const G_GB10 = 'Коробки NVIDIA GB10';
  for (const n of ['NVIDIA DGX Spark', 'ASUS Ascent GX10', 'Dell Pro Max with GB10', 'HP ZGX Nano AI Station G1n', 'Lenovo ThinkStation PGX',
                   'MSI EdgeXpert MS-C931', 'Acer Veriton GN100', 'Gigabyte AI TOP Atom'])
    uni(G_GB10, n, 273, 60, [64, 128], 128);
  uni(G_GB10, '2× DGX Spark в связке (ConnectX-7)', 273, 60, [256], 256);
  // DGX OS (Linux): CUDA видит почти всю общую память, системе остаётся ~10 %
  for (const h of HARDWARE) if (h.group === G_GB10) h.gpuShare = 0.9;

  // --- Коробки на AMD Strix Halo (Ryzen AI Max+ 395: 40 CU, 256 ГБ/с; GPU отдают до 96 из 128 ГБ)
  const G_SH = 'Коробки AMD Strix Halo';
  const sh = (n, mems, tf = 15, bw = 256) => uni(G_SH, n, bw, tf, mems, mems[mems.length - 1]);
  sh('Framework Desktop (AI Max+ 395)', [64, 128]);
  sh('Framework Desktop (AI Max 385, 32 CU)', [32], 12);
  sh('Framework Desktop (AI Max+ PRO 495, 192 ГБ)', [192], 15, 273);   // Gorgon Halo: LPDDR5X-8533, GPU до 160 ГБ
  HARDWARE[HARDWARE.length - 1].gpuShare = 160 / 192;
  sh('GMKtec EVO-X2', [64, 96, 128]);
  sh('Beelink GTR9 Pro', [64, 128]);
  sh('Minisforum MS-S1 MAX', [128]);
  sh('HP Z2 Mini G1a', [32, 64, 128]);
  sh('Bosgame M5', [64, 96, 128]);
  sh('Corsair AI Workstation 300', [32, 64, 128]);
  sh('Sixunited AXB35 / AXB88', [64, 128]);
  sh('Acemagic Tank M1A Pro Plus', [128]);
  sh('Thunderobot Station', [128]);
  sh('Nimo AI PC (AI Max+ 395)', [128]);
  sh('ASUS ROG Flow Z13 / HP ZBook Ultra G1a (ноутбуки)', [32, 64, 128]);

  // --- NVIDIA Jetson (единая память, LPDDR5)
  const G_JET = 'NVIDIA Jetson';
  uni(G_JET, 'Jetson Orin Nano Super 8 ГБ', 102, 8,   [8]);
  uni(G_JET, 'Jetson Orin NX 16 ГБ',        102, 12,  [16]);
  uni(G_JET, 'Jetson AGX Orin 32 ГБ',       205, 35,  [32]);
  uni(G_JET, 'Jetson AGX Orin 64 ГБ',       205, 35,  [64]);
  uni(G_JET, 'Jetson AGX Thor 128 ГБ',      273, 130, [128]);
  for (const h of HARDWARE) if (h.group === G_JET) h.gpuShare = 0.9;   // JetPack (Linux), как у GB10

  // --- Мини-ПК и ноутбуки на других чипах (GPU встроенный, память общая)
  const G_MINI = 'Мини-ПК на других чипах';
  uni(G_MINI, 'Intel Core Ultra X9 388H Panther Lake (GMKtec EVO-T2 и др.)', 136, 15, [32, 64, 96, 128]);
  uni(G_MINI, 'Intel Core Ultra 9 285H Arrow Lake (ASUS NUC 15 Pro и др.)',  102, 8,  [32, 64, 96]);
  uni(G_MINI, 'AMD Ryzen AI 9 HX 370 (Beelink SER9, GEEKOM A9 Max, EVO-X1)',   90, 6,  [32, 64, 96]);
  uni(G_MINI, 'Qualcomm Snapdragon X2 Elite Extreme',                          228, 6,  [48, 64, 128]);
  uni(G_MINI, 'Qualcomm Snapdragon X2 Elite',                                  152, 5,  [32, 48, 64, 128]);
  uni(G_MINI, 'Qualcomm Snapdragon X Elite',                                   135, 4.6, [16, 32, 64]);

  // --- Дискретные карты NVIDIA
  add('NVIDIA', 'RTX 3060 12 ГБ',       12, 360,  51);
  add('NVIDIA', 'RTX 3080 10 ГБ',       10, 760,  119);
  add('NVIDIA', 'RTX 3090 24 ГБ',       24, 936,  142);
  add('NVIDIA', 'RTX 4060 Ti 16 ГБ',    16, 288,  88);
  add('NVIDIA', 'RTX 4070 12 ГБ',       12, 504,  116);
  add('NVIDIA', 'RTX 4070 Ti Super 16 ГБ', 16, 672, 158);
  add('NVIDIA', 'RTX 4080 16 ГБ',       16, 717,  195);
  add('NVIDIA', 'RTX 4090 24 ГБ',       24, 1008, 165);
  add('NVIDIA', 'RTX 5060 Ti 16 ГБ',    16, 448,  95);
  add('NVIDIA', 'RTX 5070 12 ГБ',       12, 672,  123);
  add('NVIDIA', 'RTX 5070 Ti 16 ГБ',    16, 896,  176);
  add('NVIDIA', 'RTX 5080 16 ГБ',       16, 960,  225);
  add('NVIDIA', 'RTX 5090 32 ГБ',       32, 1792, 210);
  add('NVIDIA', 'RTX A6000 48 ГБ',      48, 768,  155);
  add('NVIDIA', 'RTX 6000 Ada 48 ГБ',   48, 960,  182);
  add('NVIDIA', 'RTX PRO 6000 Blackwell 96 ГБ', 96, 1792, 250);
  add('NVIDIA (сервер)', 'A100 80 ГБ',  80, 2039, 312, { sysMemGB: 256, sysBandwidthGBs: 200 });
  add('NVIDIA (сервер)', 'H100 SXM 80 ГБ', 80, 3350, 990, { sysMemGB: 512, sysBandwidthGBs: 300 });
  add('NVIDIA (сервер)', 'H200 141 ГБ', 141, 4800, 990, { sysMemGB: 512, sysBandwidthGBs: 300 });
  add('NVIDIA (сервер)', 'DGX Station GB300 (252 ГБ HBM3e + 496 ГБ LPDDR5X)', 252, 7100, 1100, { sysMemGB: 496, sysBandwidthGBs: 396, sysTflops: 4 });
  add('AMD', 'RX 7900 XTX 24 ГБ',       24, 960,  123);
  add('AMD', 'RX 9070 XT 16 ГБ',        16, 640,  97);
  add('AMD', 'Radeon AI PRO R9700 32 ГБ', 32, 640, 96);
  add('Intel', 'Arc B580 12 ГБ',        12, 456,  58);
  add('Intel', 'Arc Pro B70 32 ГБ',     32, 608,  91);
  const cpu = (name, mem, bw, tf, mems) => add('Только процессор', name, mem, bw, tf, { unified: true, cpuOnly: true, memOptions: mems });
  cpu('Ноутбук, DDR4-3200 двухканал',      16,  51,  0.8, [8, 16, 32, 64]);
  cpu('ПК, DDR5-5600 двухканал',           32,  90,  1.5, [16, 32, 64, 96, 128, 192]);
  cpu('ПК, DDR5-6400 двухканал',           32,  102, 1.5, [16, 32, 64, 96, 128, 192]);
  cpu('Рабочая станция, DDR5 8-канал',     256, 300, 4,   [128, 256, 512, 1024]);
  cpu('Сервер, DDR5 12-канал (EPYC)',      512, 460, 6,   [256, 512, 1024, 2048]);

  // Оболочки (движки вывода). modes — куда можно положить то, что не влезло в память ускорителя:
  // layers — слои в ОЗУ; experts — эксперты MoE в ОЗУ, внимание/общие веса/KV на GPU; ssd — эксперты подкачиваются с SSD.
  // ssd: true — n-gram/Engram-таблицы (ssdParams) читаются с диска и не занимают память. kv — какие кэши поддерживает.
  // Источники: README и документация движков, проверено 01.11.2026.
  const ALL = ['apple', 'nvidia', 'amd', 'intel', 'qualcomm', 'cpu'];
  // GigaChat 4 (28.11.2026): поддержка есть в SGLang, в ветках PR vLLM и llama.cpp и в патче mlx-lm от Xylolabs — больше нигде
  const NO_G4_LLAMA = { model: 'GigaChat4', why: 'GigaChat 4 не знает: в llama.cpp модели ещё нет (PR #32767 не влит)' };
  const NO_G4 = { model: 'GigaChat4', why: 'поддержка GigaChat 4 не заявлена' };
  // Модели конца ноября 2026 (проверено по исходникам llama.cpp master, mlx-lm main и карточкам сборок 02.12.2026)
  const NO_MAXWELL_MLX = { model: 'Maxwell-V1-Flash', why: 'под MLX переноса нет: ни в mlx-lm, ни в сборках на Hugging Face' };
  // Начало декабря 2026 (llama.cpp master, mlx-lm main, 04.12.2026)
  const NO_EKA = { model: 'EKA-1', why: 'архитектуры EkaV1 нет ни в llama.cpp, ни в mlx-lm: только Transformers с trust_remote_code и vLLM' };
  const NO_ERGO_MLX = { model: 'Amazon Ergo', why: 'в mlx-lm модели нет и MLX-сборок нет' };
  const ENGINES = {
    'llama.cpp': { label: 'llama.cpp (llama-server, LM Studio GGUF)', vendors: ALL, unsupported: [NO_EKA], modes: ['layers', 'experts'], kv: ['FP16', 'Q8_0', 'Q4_0'],
      fmts: ['gguf', 'any'], mtp: hw => hw.vendor !== 'apple' && !hw.cpuOnly, syncMs: 0.3, eff: (model, v) => macQwen(model, v),
      caveats: [{ model: 'Qwen3.8-Flash-Next', text: 'в основной ветке модели нет (черновик PR): ветка Unsloth или Strata' },
        { model: 'GigaChat4', text: 'в основной ветке нет: ветка PR #32767 (коммит 0541e50); на свежем master MTP падает' },
        { model: 'Hy4-flash', text: 'в основной ветке с 25.11.2026 (PR #32960): только текст, энкодер зрения и черновик DFly2 не переносятся; Engram-таблицы в памяти' },
        { model: 'Raon-1 mini', text: 'в основной ветке с 25.11.2026 (PR #32176): нужна сборка не старше этой даты' },
        { model: 'Maxwell-V1-Flash', text: 'в основной ветке нет: PR #32643 не влит, GGUF от AtomicChat идут со своим патчем (maxwell-moe-port.patch)' },
        { model: 'Qwen4-35B', text: 'в основной ветке с 03.12.2026 (PR #33626): нужна сборка не старше этой даты; GGUF ggml-org, unsloth, lmstudio-community' },
        { model: 'Amazon Ergo', text: 'в основной ветке с 02.12.2026 (PR #33485)' }],
      note: 'Универсальная, любая платформа. Не влезло — слои (-ngl) или эксперты MoE (--n-cpu-moe) уходят в ОЗУ. MTP-головы (--spec-type draft-mtp) с мая 2026; на Mac пока без выигрыша. LM Studio (GGUF) работает на ней же. На Mac с Qwen 3.5–3.8 генерация медленнее MLX: в замерах 0,55–0,8 от него (Metal-ядра линейного внимания). Qwen3.8-Flash-Next в основной ветке пока нет (черновик PR), запускается через Ollama, Strata или ветку Unsloth.' },
    ollama: { label: 'Ollama', vendors: ALL, unsupported: [NO_G4_LLAMA, NO_EKA], modes: ['layers'], kv: ['FP16', 'Q8_0', 'Q4_0'], fmts: ['gguf', 'mlx', 'any'], mtp: () => false, syncMs: 0.3,
      eff: (model, v) => ({ gen: OLLAMA_GEN * (macQwen(model, v)?.gen ?? 1), why: 'в замерах 0,5–1,0 от голого llama.cpp на том же GGUF' + (macQwen(model, v) ? ', и на Mac с Qwen 3.5–4 ещё медленнее MLX' : '') }),
      note: 'Самая простая установка, но медленнее голого llama.cpp на том же файле: в замерах 0,5–1,0 от него (внутри старая сборка llama.cpp; на RTX 5090 с Qwen3.8 27B разницы нет, на L40S — вдвое). Слои, которые не влезли, уходят в ОЗУ; эксперты MoE отдельно не выгружает. На Mac есть MLX-режим (превью). MTP не использует; запросы к Qwen3.8 обслуживает по одному.' },
    mlx: { label: 'MLX / MTPLX (только Mac)', vendors: ['apple'], unsupported: [NO_MAXWELL_MLX, NO_ERGO_MLX, NO_EKA], modes: [], ssd: true, kv: ['FP16', 'Q8_0', 'Q4_0'],
      fmts: ['mlx', 'any'], mtp: () => true,
      caveats: [{ model: 'GigaChat4', mtp: false, text: 'MTPLX 2.12 и штатный mlx-lm модель не знают: mlx-lm 0.32.2 с файлом gigachat4.py от Xylolabs, без MTP' },
        { model: 'Hy4-flash', ssd: false, text: 'в mlx-lm модели нет: mlx-lm 0.32.2 с --trust-remote-code и файлом hy_v4_flash.py из сборки (nace-ai); Engram-таблицы грузятся в память' },
        { model: 'Hy-MT3', text: 'в mlx-lm модели нет: mlx-lm 0.32.2 с --trust-remote-code (файл модели в сборке netprojects)' },
        { model: 'Raon-1 mini', text: 'в mlx-lm пока нет (PR #2015 не влит): форк KRAFTON (сборка KRAFTON/Raon-1-mini-mlx) или mlx-vlm' },
        { model: 'Ling-3.2-air', mtp: false, text: 'mlx-lm (bailing_moe_v3) берёт только текстовую сборку с переложенным MLA (digiflow/Ling-3.2-air-mlx) и MTP не использует; MTP — в mlx-serve (PR)' },
        { model: 'Qwen4-35B', text: 'MTPLX 2.13 и mlx-lm модель не знают (qwen4_exp в mlx-lm — это Flash-Next): oMLX 0.8.5 держит n-gram-таблицы на SSD и использует MTP, ещё mlx-vlm; сборки mlx-community 3/4/6 бит и oQ3e/oQ4e/oQ6e/oQ8e-mtp' },
        { model: 'Xing4.1', text: 'mlx-lm знает архитектуру как deepseek_v32: в config.json поменять model_type на deepseek_v32; готовых MLX-сборок нет' }],
      note: 'Только Mac: mlx-lm 0.32, MTPLX 2.12, LM Studio (движки MLX и oMLX), Ollama (MLX-режим), oMLX, mlx-serve, vllm-mlx. MTPLX использует MTP-голову модели (×1,6–3,0) и держит n-gram-таблицы Qwen3.8-Flash-Next на SSD; обычный mlx-lm грузит их в память.' },
    vllm: { label: 'vLLM / SGLang', vendors: ['nvidia', 'amd', 'intel'], modes: [], usable: 0.9, eff: () => ({ gen: 1.1, why: 'один запрос: в замерах на 10–12 % быстрее llama.cpp' }), kv: ['FP16', 'Q8_0', 'Q4_0', 'TQ3'],
      fmts: ['any', 'fp4', 'gptq'], mtp: () => true,
      caveats: [{ model: 'GigaChat4', text: 'SGLang — штатно; vLLM — ветка PR #69762' }],
      note: 'Серверная: всё в видеопамяти (занимает 90 %), KV в FP8, NVFP4 или TurboQuant 3 бит, MTP и EAGLE. Выигрывает при многих запросах сразу; при одном запросе на 10–12 % быстрее llama.cpp (Qwen3.8 27B на RTX 4090, 5090, L40S).' },
    ktrans: { label: 'KTransformers / ik_llama.cpp (CPU + GPU)', vendors: ['nvidia', 'amd'], discreteOnly: true, unsupported: [NO_G4, NO_EKA], modes: ['experts'], kv: ['FP16', 'Q8_0'], syncMs: 0.15,
      fmts: ['gguf', 'any'], mtp: () => true,
      note: 'Для больших MoE на одной видеокарте: экспертов в ОЗУ считает процессор (AMX, AVX-512), внимание и KV — на видеокарте. MTP у GLM и Qwen 3.5+.' },
    strata: { label: 'Strata (Flash-Next, Qwen3.6, DeepSeek V4.1)', vendors: ['nvidia', 'amd', 'intel', 'apple'], strataOnly: true, minVramGB: 12,
      modes: ['experts', 'ssd'], ssd: true, kv: ['FP16'], fmts: ['gguf', 'fp4', 'any'], mtp: () => true, syncMs: 0.07, ubatch: 4096, ssdHitPower: 0.9,
      note: 'Узкая: только Qwen3.8-Flash-Next, Qwen3.6 и DeepSeek V4.1 Flash. На видеокарте внимание, общие эксперты, KV и кэш горячих экспертов; остальные эксперты в ОЗУ, n-gram/Engram — на SSD; MTP ×1,4–1,6. Нужна карта от 12 ГБ; на Mac — macOS 27 (0.2.9 падает на 15 и 26). Замер на M5 Max: Flash-Next UD-Q4_K_XL 94 ток/с с MTP, DeepSeek V4.1 2,25 бита 13–18.' },
    ds4: { label: 'ds4 / DwarfStar (antirez, только DeepSeek V4)', vendors: ['apple'], only: ['DeepSeek V4'], modes: ['ssd'], ssd: true, kv: ['FP16'],
      fmts: ['gguf'], mtp: () => false, ssdHitPower: 0.5,
      note: 'Только Mac (Metal) и только DeepSeek V4 / V4.1 Flash, свои GGUF (antirez/deepseek-v4.1-flash-gguf). Не влезающих экспертов читает с SSD, Engram — тоже с SSD; сервер с API для Claude Code и OpenCode. Замер на M5 Max 128 ГБ: V4.1 Flash Q2 — 13,4 ток/с с подкачкой, V4 Flash Q2 (влезает целиком) — 34–39.' },
    stream: { label: 'Подкачка с SSD (flash-moe, AirLLM)', vendors: ALL, moeOnly: true, unsupported: [NO_G4], noTables: true, modes: ['ssd'], ssd: true, kv: ['FP16', 'Q8_0', 'Q4_0'],
      fmts: ['mlx', 'gguf', 'any'], mtp: () => false,
      note: 'Эксперты MoE читаются с SSD по мере надобности, в памяти только горячие. Запускает модели больше памяти, но это единицы ток/с: для проб, не для работы.' },
  };
  // КПД оболочки относительно базовой формулы (она откалибрована по llama.cpp и MTPLX) — только там, где есть парные замеры
  // на одном железе с одной моделью: bishal.io (M1 Max), rapidmlx.com (M2 Pro), antekapetanovic.com (M4 Max), computingforgeeks.com
  // (RTX 4090/5090, L40S), famstack.dev — сентябрь–октябрь 2026. llama.cpp на Mac с Qwen 3.5–3.8: 0,55–0,8 от MLX, берём 0,7
  // (у Q4_K_M файл на 7 % больше — это формула учитывает сама). Ollama: 0,43–0,98 от llama.cpp, без вендорского замера — 0,8.
  const MAC_QWEN_GEN = 0.7, OLLAMA_GEN = 0.8;
  const macQwen = (model, v) => v === 'apple' && /^Qwen(3\.[5-8]|4-)/.test(model.name ?? '') ? { gen: MAC_QWEN_GEN, why: 'на Mac с Qwen 3.5–3.8 в замерах 0,55–0,8 от MLX' + (/^Qwen4-/.test(model.name) ? ' (у Qwen4 те же слои линейного внимания, замеров пока нет)' : '') } : null;
  const NON_EXPERT_SHARE = 0.4;   // доля активных весов MoE вне экспертов: внимание, роутер, общие эксперты (оценка)
  const MTP_GAIN = 1.6;           // MTP-голова как черновик: замеры 1,4–1,6 (Strata), 1,6–3,0 (MTPLX), 1,4–1,7 (llama.cpp на CUDA); у сборки может быть своё mtpGain
  const PCIE_GBs = 25;            // PCIe 4.0 x16 на практике: по ней при чтении промпта гоняются эксперты из ОЗУ
  const UBATCH = 2048;            // токенов промпта на один проход экспертов
  // Попадание в кэш горячих экспертов = (доля кэша)^0,2: калибровка по flash-moe (15 % кэша → ~70 %).
  // У Strata своё — ssdHitPower 0,9: DeepSeek V4.1 Flash 2,25 бита на M5 Max 128 ГБ — 13–17,6 ток/с в замере (0.2.9),
  // с 0,2 выходило 40.
  const SSD_HIT_POWER = 0.2;
  // Задержка на слой при генерации (запуск ядер, синхронизация), мс. Калибровка: gpt-oss-120b на M5 Max — 76 ток/с
  // против 75–79 в замере (без неё 129); Qwen3.5-35B-A3B на RTX 5090 — 194 в замере. Плюс syncMs оболочки на слой,
  // когда часть работы на процессоре: llama.cpp --n-cpu-moe на RTX 3060 — 41 ток/с в замере.
  const LAYER_MS = { apple: 0.19, cpu: 0.02 }, LAYER_MS_GPU = 0.09, DENSE_LAT = 0.2;

  const vendorOfHw = hw => hw.vendor ?? (hw.cpuOnly ? 'cpu' : hw.unified ? 'apple' : 'nvidia');
  const isMoe = model => model.active < model.params * 0.5;
  // Почему оболочка здесь не запустится; null — запустится
  function engineWhyNot(key, model, hw) {
    const e = ENGINES[key];
    if (!e) return 'неизвестная оболочка';
    const v = vendorOfHw(hw);
    if (!e.vendors.includes(v)) return e.vendors.join() === 'apple' ? 'только Mac' : v === 'apple' ? 'не для Mac' : v === 'cpu' ? 'нужна видеокарта' : 'не для этого железа';
    const un = (e.unsupported ?? []).find(u => model.name?.startsWith(u.model));
    if (un) return un.why;
    if (e.strataOnly && !model.strata) return 'эту модель не поддерживает';
    if (e.only && !e.only.some(p => model.name?.startsWith(p))) return 'только ' + e.only.join(', ');
    if (e.noTables && model.ssdParams) return 'не умеет n-gram/Engram-таблицы';   // их умеют только Strata, ds4, MTPLX
    if (e.moeOnly && !isMoe(model)) return 'только для MoE';
    if (e.discreteOnly && hw.unified) return 'нужна отдельная видеокарта';
    if (e.minVramGB && !hw.unified && hw.memGB < e.minVramGB) return `нужна видеокарта от ${e.minVramGB} ГБ`;
    return null;
  }
  const engineOk = (key, model, hw) => !engineWhyNot(key, model, hw);

  function weightsBytes(params, bpw) { return params * bpw / 8; }

  function kvBytesPerToken(model, kvBits, ctx) {
    const factor = model.kvFactor ?? 2;
    const layers = model.kvLayers ?? model.layers;   // у гибридов KV-кэш растёт только в слоях полного внимания
    const full = factor * layers * model.kvHeads * model.headDim * kvBits / 8 * (model.kvScale ?? 1);
    if (model.window && model.localRatio && ctx > model.window) {
      return full * ((1 - model.localRatio) + model.localRatio * model.window / ctx);
    }
    return full;
  }

  // Накладные: сама программа + служебные тензоры (~4 % весов) + буфер вычислений (0,25 ГБ + растёт с контекстом; считаем с flash attention)
  function overheadBytes(weights, model, ctx) {
    return RUNTIME_BYTES + 0.04 * weights + 0.25 * GB + ctx * model.hidden * 2;
  }
  // То же по частям — для полоски «Куда уходит память»
  function overheadParts(weights, model, ctx) {
    const runtime = RUNTIME_BYTES, tensors = 0.04 * weights;
    return { runtime, tensors, buffer: overheadBytes(weights, model, ctx) - runtime - tensors };
  }

  // KV на токен с разбивкой: сколько слоёв держат полный KV, сколько — только скользящее окно
  function kvExplain(model, kvBits, ctx) {
    const layers = model.layers, fullLayers = model.kvLayers ?? model.layers;
    const windowed = model.window && model.localRatio && ctx > model.window;
    return { perToken: kvBytesPerToken(model, kvBits, ctx), layers, fullLayers, factor: model.kvFactor ?? 2,
      heads: model.kvHeads, headDim: model.headDim, bits: kvBits, scale: model.kvScale ?? 1,
      windowLayers: windowed ? Math.round(fullLayers * model.localRatio) : 0, window: model.window ?? 0 };
  }

  // Документ: ~500 токенов на страницу русского текста (≈1 800 знаков; окно 262K ≈ 520 страниц)
  const TOKENS_PER_PAGE = 500;
  function docMemory({ model, kvBits }, pages) {
    const tokens = Math.round(pages * TOKENS_PER_PAGE);
    return { tokens, kv: kvBytesPerToken(model, kvBits, tokens) * tokens };
  }

  // Куда уходит память ускорителя: части полоски по порядку. where: 'mem' — внутри памяти, 'out' — за её пределами.
  // Что не влезло, считаем частью весов: при выгрузке и подкачке наружу уходят слои или эксперты.
  function memoryLayout(cfg, hw, f) {
    const mem = f.mem, total = hw.memGB * GB, usableHw = usableMemoryBytes(hw);
    const over = Math.max(0, mem.total - f.usable);
    const overW = Math.min(over, mem.weights), overKv = Math.min(over - overW, mem.kv);
    const parts = [
      { key: 'weights', where: 'mem', bytes: mem.weights - overW },
      { key: 'kv', where: 'mem', bytes: mem.kv - overKv },
      { key: 'overhead', where: 'mem', bytes: mem.overhead - (over - overW - overKv), sub: overheadParts(mem.weights, cfg.model, cfg.ctx) },
      { key: 'free', where: 'mem', bytes: Math.max(0, f.usable - mem.total) },
      { key: 'engine', where: 'mem', bytes: usableHw - f.usable },
      { key: 'system', where: 'mem', bytes: total - usableHw },
      { key: 'over', where: 'out', bytes: over, status: f.status },
      { key: 'ssd', where: 'out', bytes: mem.ssd },
    ];
    return { total, usable: f.usable, need: mem.total, parts: parts.filter(p => p.bytes > 0.5) };
  }

  // ssd — n-gram/Engram-таблицы, которые оболочка держит на диске (в память они не идут)
  // cfg.ssd — переопределение для конкретной сборки (MLX-сборка без вынесенных таблиц грузит их в память)
  // tablesBytes — размер файла таблиц у сборки, где они квантованы отдельно; bpw тогда — только основной части
  function memoryNeeded({ model, bpw, ctx, kvBits, engine, ssd, tablesBytes }) {
    const cav = engine ? (ENGINES[engine]?.caveats ?? []).find(c => c.ssd != null && model.name?.startsWith(c.model)) : null;
    const toSsd = !!(ssd ?? cav?.ssd ?? (engine && ENGINES[engine]?.ssd)) && !!model.ssdParams;   // оговорка ssd: false — таблицы в памяти
    const onSsd = toSsd ? model.ssdParams : 0;
    const tables = tablesBytes != null && model.ssdParams ? tablesBytes : null;
    const weights = tables != null ? weightsBytes(model.params - model.ssdParams, bpw) + (toSsd ? 0 : tables) : weightsBytes(model.params - onSsd, bpw);
    const kv = kvBytesPerToken(model, kvBits, ctx) * ctx;
    const overhead = overheadBytes(weights, model, ctx);
    return { weights, kv, overhead, ssd: toSsd ? (tables ?? weightsBytes(onSsd, bpw)) : 0, total: weights + kv + overhead };
  }

  // На каждый новый токен читаются активные веса и весь KV-кэш
  function bytesPerGeneratedToken({ model, bpw, ctx, kvBits }) {
    return weightsBytes(model.active, bpw) + kvBytesPerToken(model, kvBits, ctx) * ctx;
  }

  // Внимание при чтении промпта длиной P: в среднем 2 × скрытая × P FLOP на токен в слое полного внимания,
  // в слое со скользящим окном W — не больше 4 × скрытая × W. На коротких промптах почти ноль, на 100K+ — главное.
  function attnFlopsPerToken(model, P) {
    if (!P) return 0;
    const layers = model.kvLayers ?? model.layers, d = model.hidden;
    const local = model.window && model.localRatio ? model.localRatio : 0;
    const W = model.window ?? P;
    const localAvg = P <= W ? 2 * d * P : 4 * d * W * (1 - W / (2 * P));
    return layers * ((1 - local) * 2 * d * P + local * localAvg);
  }

  function genTokPerSec(bandwidthGBs, bytesPerToken) { return bandwidthGBs * 1e9 * BW_EFF / bytesPerToken; }
  // Постоянная часть времени на токен: слои × задержка; hybrid — часть работы на процессоре (выгрузка).
  // У плотных моделей нет маршрутизации и сбора экспертов — задержка в 5 раз меньше (DENSE_LAT): Qwen3.8 27B на M5 Max
  // без MTP 25–28 ток/с в замере MTPLX (с полной задержкой выходило 17–20), Llama 8B Q4 на M4 Max — ~83 (было 53).
  function stepLatencySec(model, hw, hybrid = false, engine = null) {
    const per = (LAYER_MS[vendorOfHw(hw)] ?? LAYER_MS_GPU) * (isMoe(model) ? 1 : DENSE_LAT);
    const sync = hybrid ? (engine ? ENGINES[engine].syncMs ?? 0.3 : 0.3) : 0;
    return model.layers * (per + sync) / 1000;
  }
  function prefillTokPerSec(tflops, model, promptTokens = 0) {
    return tflops * 1e12 * COMPUTE_EFF / (2 * model.active + attnFlopsPerToken(model, promptTokens));
  }
  // latencySec — постоянная часть времени на токен: если цель быстрее неё, никакая память не поможет (Infinity)
  function requiredBandwidthGBs(bytesPerToken, targetTps, latencySec = 0) {
    const left = 1 / targetTps - latencySec;
    return left > 0 ? bytesPerToken / left / BW_EFF / 1e9 : Infinity;
  }
  function requiredTflops(model, promptTokens, seconds) {
    return (2 * model.active + attnFlopsPerToken(model, promptTokens)) * (promptTokens / seconds) / COMPUTE_EFF / 1e12;
  }

  // macOS по умолчанию отдаёт GPU 2/3 памяти при ≤36 ГБ и 3/4 выше (можно поднять через sysctl, но по умолчанию так).
  // У коробок на Linux (GB10, Jetson, Gorgon Halo) доля своя — gpuShare.
  function usableMemoryBytes(hw) {
    const total = hw.memGB * GB;
    if (hw.cpuOnly) return total * OS_RESERVE_SYS;
    if (hw.unified) return total * (hw.gpuShare ?? (hw.memGB <= 36 ? 2 / 3 : 3 / 4));
    return total;
  }

  // cfg.engine — ключ ENGINES (без него — как llama.cpp без MTP: только выгрузка слоёв); cfg.promptTokens — для цены внимания
  function fit(cfg, hw) {
    const e = cfg.engine ? ENGINES[cfg.engine] : null;
    const modes = e ? e.modes : ['layers'];
    const { model, bpw } = cfg;
    const mem = memoryNeeded(cfg);
    const usable = usableMemoryBytes(hw) * (e?.usable ?? 1);
    const bytes = bytesPerGeneratedToken(cfg);
    const noMtp = (e?.caveats ?? []).some(c => c.mtp === false && model.name?.startsWith(c.model));   // оболочка знает модель, но без MTP
    const mtpGain0 = e && model.mtp && !noMtp && cfg.mtp !== false && e.mtp({ ...hw, vendor: vendorOfHw(hw) }) ? (cfg.mtpGain ?? MTP_GAIN) : 1;
    const eff = e?.eff?.(model, vendorOfHw(hw)) ?? null;
    const mtpGain = mtpGain0 * (eff?.gen ?? 1);   // дальше множитель скорости: MTP × КПД оболочки
    const gpuBw = hw.bandwidthGBs * 1e9 * BW_EFF;
    const gpuPre = prefillTokPerSec(hw.tflops, model, cfg.promptTokens);
    const base = { need: mem.total, usable, mem, bytesPerToken: bytes, engine: cfg.engine, mtpGain: mtpGain0, eff };
    const lat = stepLatencySec(model, hw), latHybrid = stepLatencySec(model, hw, true, cfg.engine);
    if (mem.total <= usable) {
      return { ...base, status: 'fits', gpuFraction: 1, genTps: mtpGain / (bytes / gpuBw + lat), prefillTps: gpuPre, latency: lat };
    }
    const sysUsable = hw.unified ? 0 : (hw.sysMemGB ?? 0) * GB * OS_RESERVE_SYS;
    const sysBw = (hw.sysBandwidthGBs ?? 0) * 1e9 * BW_EFF;
    const options = [];
    if (modes.includes('layers') && !hw.unified && mem.total <= usable + sysUsable) {
      const f = usable / mem.total;
      const tGen = f * bytes / gpuBw + (1 - f) * bytes / sysBw + latHybrid;
      const tPre = f / gpuPre + (1 - f) / prefillTokPerSec(hw.sysTflops ?? 1, model, cfg.promptTokens);
      options.push({ status: 'offload', gpuFraction: f, genTps: mtpGain / tGen, prefillTps: 1 / tPre, latency: latHybrid });
    }
    // MoE: на GPU внимание, общие веса и KV; эксперты — в ОЗУ (experts) или на SSD с кэшем горячих в памяти (ssd)
    if (isMoe(model) && (modes.includes('experts') || modes.includes('ssd'))) {
      const act = weightsBytes(model.active, bpw), shared = act * NON_EXPERT_SHARE, expAct = act - shared;
      const experts = mem.weights - shared;
      const gpuNeed = shared + mem.kv + mem.overhead;
      if (gpuNeed <= usable) {
        const tShared = (shared + mem.kv) / gpuBw + latHybrid;
        const ub = e?.ubatch ?? UBATCH;
        const spare = usable - gpuNeed;
        if (modes.includes('experts') && !hw.unified) {
          const onGpu = Math.min(experts, spare), ramNeed = experts - onGpu, c = onGpu / experts;
          if (ramNeed <= sysUsable) {
            const t = tShared + expAct * (c / gpuBw + (1 - c) / sysBw);
            options.push({ status: 'experts', gpuFraction: (gpuNeed + onGpu) / mem.total, gpuNeed: gpuNeed + onGpu, ramNeed,
              genTps: mtpGain / t, prefillTps: 1 / (1 / gpuPre + ramNeed / (PCIE_GBs * 1e9) / ub), latency: latHybrid });
          }
        }
        if (modes.includes('ssd')) {
          const cache = spare + sysUsable, ramBw = hw.unified ? gpuBw : sysBw;
          const tBase = hw.unified ? (shared + mem.kv) / gpuBw + lat : tShared;
          const hit = Math.min(0.9, Math.pow(Math.min(1, cache / experts), e?.ssdHitPower ?? SSD_HIT_POWER));
          const ssdBw = (hw.ssdGBs ?? 6) * 1e9;
          const t = tBase + expAct * (hit / ramBw + (1 - hit) / ssdBw);
          options.push({ status: 'ssd', gpuFraction: gpuNeed / mem.total, gpuNeed, ramNeed: Math.min(cache, experts), ssdHit: hit,
            genTps: mtpGain / t, prefillTps: 1 / (1 / gpuPre + experts * (1 - hit) / ssdBw / ub), latency: tBase - (shared + mem.kv) / gpuBw });
        }
      }
    }
    if (!options.length) return { ...base, status: 'nofit', gpuFraction: 0, genTps: 0, prefillTps: 0 };
    options.sort((a, b) => b.genTps - a.genTps);
    return { ...base, ...options[0] };
  }

  const RUNS = ['fits', 'experts', 'offload', 'ssd'];
  // Наибольший контекст, при котором модель остаётся в одном из режимов statuses (по умолчанию — целиком в памяти ускорителя)
  function maxContext(cfg, hw, statuses = ['fits']) {
    let lo = 0, hi = 1 << 22;
    if (!statuses.includes(fit({ ...cfg, ctx: lo }, hw).status)) return 0;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (statuses.includes(fit({ ...cfg, ctx: mid }, hw).status)) lo = mid; else hi = mid;
    }
    return lo;
  }

  // Эксперты в ОЗУ у MoE — рабочий режим (так задуманы Strata и KTransformers), поэтому может быть «удобно»
  function verdict(f, goal) {
    if (f.status === 'nofit') return 'bad';
    const promptSec = goal.promptTokens / f.prefillTps;
    const genOk = f.genTps >= goal.genTps, preOk = promptSec <= goal.promptSeconds;
    if ((f.status === 'fits' || f.status === 'experts') && genOk && preOk) return 'good';
    if (f.genTps >= goal.genTps / 2 && promptSec <= goal.promptSeconds * 3) return 'ok';
    return 'bad';
  }

  // KV-кэш, который оболочка умеет: если выбранного нет — ближайший поддерживаемый не меньше (иначе FP16)
  function kvFor(engine, kvBits) {
    const ok = ENGINES[engine].kv.map(k => KV_QUANTS[k]).sort((a, b) => a - b);
    return ok.find(b => b >= kvBits) ?? ok[ok.length - 1];
  }

  // Все оболочки, которые запустятся на этом железе с этой моделью, от лучшей к худшей
  function rankEngines(cfg, hw) {
    const score = f => (f.status === 'fits' || f.status === 'experts' ? 2 : f.status === 'nofit' ? 0 : 1) * 1e6 + f.genTps;
    return Object.keys(ENGINES).filter(k => engineOk(k, cfg.model, hw))
      .map(k => ({ engine: k, fit: fit({ ...cfg, engine: k, kvBits: kvFor(k, cfg.kvBits) }, hw) }))
      .sort((a, b) => score(b.fit) - score(a.fit));
  }
  function bestEngine(cfg, hw) { return rankEngines(cfg, hw)[0] ?? null; }

  // Все оболочки при одних условиях (модель, биты, контекст, KV из формы): что меняется — только сама оболочка.
  // Не запускающиеся — в конце, с причиной. maxCtx — до какого контекста держится этот же режим или лучше.
  function compareEngines(cfg, hw, { fmt = 'any' } = {}) {
    const score = f => (f.status === 'fits' || f.status === 'experts' ? 2 : f.status === 'nofit' ? 0 : 1) * 1e6 + f.genTps;
    return Object.keys(ENGINES).map(k => {
      const why = engineWhyNot(k, cfg.model, hw);
      const measured = measuredFor(k, cfg.model, hw);
      if (why) return { engine: k, why, measured };
      const kvBits = kvFor(k, cfg.kvBits), c = { ...cfg, engine: k, kvBits };
      const f = fit(c, hw);
      const maxCtx = f.status === 'nofit' ? 0 : Math.min(maxContext(c, hw, RUNS.slice(0, RUNS.indexOf(f.status) + 1)), cfg.model.maxCtx);
      return { engine: k, why: null, fit: f, kvBits, native: ENGINES[k].fmts.includes(fmt), maxCtx, measured };
    }).sort((a, b) => (b.why ? -1 : score(b.fit)) - (a.why ? -1 : score(a.fit)));
  }

  // Сравнение готовых сборок (BUILDS) на этом железе: лучшая из их оболочек, скорость при нескольких контекстах,
  // наибольший контекст и запасной вариант на Mac — с лимитом памяти GPU, поднятым через sysctl до 90 %.
  const COMPARE_CTX = [32768, 131072, 262144];
  function buildBpw(model, b) {
    if (b.bpw) return b.bpw;
    return b.tablesGB && model.ssdParams ? (b.sizeGB - b.tablesGB) * 1e9 * 8 / (model.params - model.ssdParams) : b.sizeGB * 1e9 * 8 / model.params;
  }
  function compareBuilds(model, hw, { kvBits = 16, promptTokens = 0, ctxs = COMPARE_CTX } = {}) {
    const score = f => (f.status === 'fits' || f.status === 'experts' ? 2 : f.status === 'nofit' ? 0 : 1) * 1e6 + f.genTps;
    const apple = vendorOfHw(hw) === 'apple' && hw.unified && !hw.cpuOnly;
    const raised = apple ? { ...hw, gpuShare: 0.9 } : null;
    const limit = b => Math.min(model.maxCtx, b.maxCtx ?? Infinity);
    return buildsFor(model).map(b => {
      const bpw = buildBpw(model, b);
      const engines = b.vendors && !b.vendors.includes(vendorOfHw(hw)) ? [] : b.engines.filter(k => engineOk(k, model, hw));
      if (!engines.length) return { build: b, bpw, engine: null, alts: [], runs: [], maxCtx: 0, maxCtxRaised: 0 };
      const cfgFor = (k, ctx) => ({ model, bpw, ctx, kvBits: kvFor(k, b.kvBits ?? kvBits), engine: k, promptTokens,
        ...(b.ssd !== undefined ? { ssd: b.ssd } : {}), ...(b.mtp === false ? { mtp: false } : {}), ...(b.mtpGain ? { mtpGain: b.mtpGain } : {}),
        ...(b.tablesGB ? { tablesBytes: b.tablesGB * 1e9 } : {}) });
      const engine = engines.map(k => ({ k, s: score(fit(cfgFor(k, ctxs[0]), hw)) })).sort((a, c) => c.s - a.s)[0].k;
      // другие оболочки той же сборки — чтобы было видно, сколько даёт выбор оболочки
      const alts = engines.filter(k => k !== engine).map(k => ({ engine: k, fit: fit(cfgFor(k, ctxs[0]), hw) })).filter(a => a.fit.status !== 'nofit');
      const runs = ctxs.filter(c => c <= limit(b)).map(ctx => {
        const f = fit(cfgFor(engine, ctx), hw);
        const fr = raised && f.status !== 'fits' ? fit(cfgFor(engine, ctx), raised) : null;
        return { ctx, fit: f, raised: fr && fr.status === 'fits' ? fr : null };
      });
      const keep = ['fits', 'experts'];
      const maxCtx = Math.min(maxContext(cfgFor(engine, 0), hw, keep), limit(b));
      const maxCtxRaised = raised ? Math.min(maxContext(cfgFor(engine, 0), raised, keep), limit(b)) : 0;
      return { build: b, bpw, engine, alts, runs, maxCtx, maxCtxRaised };
    });
  }

  // Замеры: оболочка, модель (начало названия), чип (часть названия пресета) и память, сборка или биты, контекст.
  // Каждый пересчитывается калькулятором в тех же условиях — расхождение видно в интерфейсе и проверяется в test.js.
  // range — разброс замера, value — середина. Только опубликованные числа, с источником.
  const M5MAX = { chip: 'M5 Max 40', memGB: 128 };
  const MEASURED = [
    { engine: 'mlx', model: 'Qwen3.8-Flash-Next', ...M5MAX, build: 'MTPLX Optimized Speed', ctx: 111616, genTps: 61.8, src: 'mtplx.com, MTPLX 2.11.3', what: 'MTPLX, контекст 109K' },
    { engine: 'mlx', model: 'Qwen3.8-Flash-Next', ...M5MAX, build: 'MTPLX Optimized Speed', ctx: 204800, genTps: 50.3, src: 'mtplx.com, MTPLX 2.11.3', what: 'MTPLX, контекст 200K' },
    { engine: 'strata', model: 'Qwen3.8-Flash-Next', ...M5MAX, build: 'Unsloth UD-Q4_K_XL', ctx: 4096, genTps: 94, src: 'Strata 0.2.9, docs/MAC.md', what: 'с MTP' },
    { engine: 'strata', model: 'Qwen3.8-Flash-Next', ...M5MAX, build: 'Unsloth UD-Q4_K_XL', ctx: 4096, mtp: false, genTps: 60.7, src: 'Strata 0.2.9, docs/MAC.md', what: 'без MTP' },
    { engine: 'strata', model: 'DeepSeek V4.1 Flash', ...M5MAX, build: 'ISTA-DASLab IQ2_XS (2,25 бита)', ctx: 32768, genTps: 15.3, range: [13, 17.6], src: 'Strata 0.2.9, DS4_BUSY_CAP=2000', what: 'эксперты с SSD' },
    { engine: 'ds4', model: 'DeepSeek V4.1 Flash', ...M5MAX, build: 'ds4 Q2 (antirez)', ctx: 32768, genTps: 13.4, src: 'antirez/ds4, README', what: 'эксперты с SSD' },
    { engine: 'mlx', model: 'Qwen3.8 27B', ...M5MAX, build: 'MTPLX Optimized Quality', ctx: 4096, genTps: 40.6, src: 'mtplx.com/benchmarks', what: 'MTPLX, задача по коду' },
    { engine: 'mlx', model: 'Qwen3.8 27B', ...M5MAX, build: 'MTPLX Optimized Speed', ctx: 4096, genTps: 58.7, src: 'mtplx.com/benchmarks', what: 'MTPLX, задача по коду' },
    { engine: 'mlx', model: 'Qwen3.8 27B', ...M5MAX, build: 'MTPLX Bare Speed', ctx: 4096, genTps: 65.2, src: 'mtplx.com/benchmarks', what: 'MTPLX, задача по коду' },
    // Парные замеры оболочек на одном железе (без MTP, короткий промпт): MLX против llama.cpp, Ollama, vLLM
    ...[['mlx', 'Qwen3.8 27B', 4.5, 19.0], ['llama.cpp', 'Qwen3.8 27B', 4.85, 11.8], ['mlx', 'Qwen3.5 35B-A3B', 4.5, 67.8], ['llama.cpp', 'Qwen3.5 35B-A3B', 4.85, 54.5],
      ['mlx', 'Qwen3.5 9B', 4.5, 57.1], ['llama.cpp', 'Qwen3.5 9B', 4.85, 37.1], ['mlx', 'Gemma 4 12B', 4.5, 33.1], ['llama.cpp', 'Gemma 4 12B', 4.5, 36.7],
      ['mlx', 'Gemma 4 31B', 4.5, 14.9], ['llama.cpp', 'Gemma 4 31B', 4.5, 16.5]]
      .map(([engine, model, bpw, genTps]) => ({ engine, model, chip: 'M1 Max', memGB: 32, bpw, ctx: 640, promptTokens: 512, mtp: false, genTps,
        src: 'bishal.io, 16.09.2026', what: engine === 'mlx' ? 'mlx-lm, 4 бита' : bpw === 4.5 ? 'llama-bench, q4_0' : 'llama-bench, Q4_K_M' })),
    ...[['mlx', 4.5, 130.2, 'MLX 4 бита'], ['llama.cpp', 4.6, 71.0, 'UD-Q4_K_XL'], ['ollama', 4.85, 43.5, 'Q4_K_M']]
      .map(([engine, bpw, genTps, what]) => ({ engine, model: 'Qwen3.5 35B-A3B', chip: 'M4 Max 40', memGB: 128, bpw, ctx: 1024, mtp: false, genTps,
        src: 'antekapetanovic.com', what: what + ', без thinking' })),
    ...[['RTX 4090', 24, 54.3, 49.5, 39.4], ['RTX 5090', 32, 85.7, 77.8, 75.9]].flatMap(([chip, memGB, vllm, llama, ollama]) =>
      [['vllm', 4.25, vllm, 'INT4 W4A16'], ['llama.cpp', 4.85, llama, 'UD-Q4_K_M'], ['ollama', 4.85, ollama, 'тот же GGUF']]
        .map(([engine, bpw, genTps, what]) => ({ engine, model: 'Qwen3.8 27B', chip, memGB, bpw, ctx: 730, promptTokens: 474, mtp: false, genTps,
          src: 'computingforgeeks.com, октябрь 2026', what: what + ', один запрос' }))),
  ];
  const measuredHw = (m, hw) => !!hw.name?.includes(m.chip) && hw.memGB === m.memGB;
  function measuredFor(engine, model, hw) {
    return MEASURED.filter(m => m.engine === engine && model.name?.startsWith(m.model) && measuredHw(m, hw));
  }
  // Расчёт для условий замера: сборка даёт биты и свои флаги (таблицы, MTP), иначе — m.bpw
  function checkMeasured(m) {
    const model = MODELS.find(md => md.name.startsWith(m.model));
    const hw0 = HARDWARE.find(h => h.name.includes(m.chip));
    if (!model || !hw0) return null;
    const hw = { ...hw0, memGB: m.memGB };
    const b = m.build ? buildsFor(model).find(x => x.label === m.build) : null;
    const cfg = { model, bpw: b ? buildBpw(model, b) : m.bpw, ctx: m.ctx, kvBits: kvFor(m.engine, m.kvBits ?? b?.kvBits ?? 16), engine: m.engine, promptTokens: m.promptTokens ?? 0,
      ...(b?.ssd !== undefined ? { ssd: b.ssd } : {}), ...(b?.mtp === false || m.mtp === false ? { mtp: false } : {}), ...(b?.mtpGain ? { mtpGain: b.mtpGain } : {}),
      ...(b?.tablesGB ? { tablesBytes: b.tablesGB * 1e9 } : {}) };
    const f = fit(cfg, hw);
    return { ...m, hwName: hw0.name.replace(/^.*· /, ''), calcTps: f.genTps, status: f.status, dev: f.genTps / m.genTps - 1 };
  }

  const quantFits = (k, engine) => (engine ? ENGINES[engine].fmts : ['gguf', 'any']).includes(QUANTS[k].fmt);

  // Диагностика: во что упёрлись и что с этим делать. Возвращает числа, текст собирает интерфейс.
  function diagnose(cfg, hw, goal) {
    const f = fit(cfg, hw);
    const promptSec = f.prefillTps ? goal.promptTokens / f.prefillTps : Infinity;
    const kvShare = f.mem.kv / (f.mem.weights + f.mem.kv);
    const moe = isMoe(cfg.model);
    const ok = s => s === 'fits';
    const byQuality = Object.keys(QUANTS).filter(k => quantFits(k, cfg.engine)).sort((a, b) => QUANTS[b].bpw - QUANTS[a].bpw);
    let bestQuantFits = null, bestQuantMeetsTarget = null;
    for (const k of byQuality) {
      const ff = fit({ ...cfg, bpw: QUANTS[k].bpw }, hw);
      if (!ok(ff.status)) continue;
      if (!bestQuantFits) bestQuantFits = k;
      if (!bestQuantMeetsTarget && ff.genTps >= goal.genTps) bestQuantMeetsTarget = k;
    }
    const kvOk = k => !cfg.engine || ENGINES[cfg.engine].kv.includes(k);
    const kvQ8Fits = kvOk('Q8_0') && cfg.kvBits > KV_QUANTS.Q8_0 && ok(fit({ ...cfg, kvBits: KV_QUANTS.Q8_0 }, hw).status);
    const kvQ4Fits = kvOk('Q4_0') && cfg.kvBits > KV_QUANTS.Q4_0 && ok(fit({ ...cfg, kvBits: KV_QUANTS.Q4_0 }, hw).status);
    // macOS по умолчанию режет память GPU; sysctl iogpu.wired_limit_mb поднимает её примерно до 90 %
    const macWiredLimitHelps = !!(hw.unified && !hw.cpuOnly && vendorOfHw(hw) === 'apple' && f.status !== 'fits' && f.need <= hw.memGB * GB * 0.9);
    // MoE: эксперты в ОЗУ, внимание и KV на GPU — читаются только активные веса через шину ОЗУ
    // (для nofit — оценка «если бы ОЗУ хватило», чтобы совет добавить память был с числом)
    let expertOffloadTps = null;
    if (moe && !hw.unified && f.status !== 'fits') {
      const kvBytes = kvBytesPerToken(cfg.model, cfg.kvBits, cfg.ctx) * cfg.ctx;
      const t = weightsBytes(cfg.model.active, cfg.bpw) / (hw.sysBandwidthGBs * 1e9 * BW_EFF) + kvBytes / (hw.bandwidthGBs * 1e9 * BW_EFF);
      expertOffloadTps = 1 / t;
    }
    let bottleneck;
    if (f.status === 'nofit') bottleneck = 'memory';
    else if (f.status !== 'fits' && f.status !== 'experts') bottleneck = 'offload';
    else if (f.genTps < goal.genTps) bottleneck = 'bandwidth';
    else if (promptSec > goal.promptSeconds) bottleneck = 'compute';
    else bottleneck = 'none';
    // Другие оболочки, которые на этом железе дадут больше
    const engines = rankEngines(cfg, hw);
    const better = engines.filter(r => r.engine !== cfg.engine && r.fit.status !== 'nofit'
      && (f.status === 'nofit' || (RUNS.indexOf(r.fit.status) < RUNS.indexOf(f.status)) || r.fit.genTps > f.genTps * 1.15));
    return { bottleneck, fit: f, promptSec, kvShare, moe, bestQuantFits, bestQuantMeetsTarget, kvQ8Fits, kvQ4Fits,
      macWiredLimitHelps, expertOffloadTps, engines, betterEngines: better,
      requiredBandwidthGBs: requiredBandwidthGBs(f.bytesPerToken, goal.genTps / (f.mtpGain ?? 1) / (f.eff?.gen ?? 1), stepLatencySec(cfg.model, hw)),
      requiredTflops: requiredTflops(cfg.model, goal.promptTokens, goal.promptSeconds) };
  }

  // Число слоёв для своей модели: интерполяция по известным архитектурам в логарифме числа параметров
  const LAYER_ANCHORS = [[1e9, 16], [3e9, 28], [8e9, 32], [14e9, 40], [32e9, 64], [70e9, 80], [405e9, 126]];
  function estimateLayers(params) {
    if (params <= LAYER_ANCHORS[0][0]) return LAYER_ANCHORS[0][1];
    for (let i = 1; i < LAYER_ANCHORS.length; i++) {
      const [p0, l0] = LAYER_ANCHORS[i - 1], [p1, l1] = LAYER_ANCHORS[i];
      if (params <= p1) {
        const t = (Math.log(params) - Math.log(p0)) / (Math.log(p1) - Math.log(p0));
        return 2 * Math.round((l0 + t * (l1 - l0)) / 2);
      }
    }
    return LAYER_ANCHORS[LAYER_ANCHORS.length - 1][1];
  }

  return { GB, BW_EFF, COMPUTE_EFF, QUANTS, KV_QUANTS, KV_LABELS, MODELS, HARDWARE, ENGINES, NON_EXPERT_SHARE, MTP_GAIN,
    weightsBytes, kvBytesPerToken, memoryNeeded, bytesPerGeneratedToken, genTokPerSec, prefillTokPerSec, attnFlopsPerToken, stepLatencySec,
    requiredBandwidthGBs, requiredTflops, usableMemoryBytes, fit, maxContext, verdict, diagnose, estimateLayers,
    engineOk, engineWhyNot, compareEngines, MEASURED, measuredFor, checkMeasured, kvFor, rankEngines, bestEngine, BUILDS, buildsFor, buildsInfo, buildBpw, compareBuilds, COMPARE_CTX,
    overheadParts, kvExplain, TOKENS_PER_PAGE, docMemory, memoryLayout };
})();
