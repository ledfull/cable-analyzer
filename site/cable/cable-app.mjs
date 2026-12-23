// Loader for the compressed browser UI bundle.
async function startCableAnalyzer() {
  const status = document.getElementById("run-status");
  try {
    if (typeof DecompressionStream !== "function") {
      throw new Error("Браузер не поддерживает распаковку gzip. Обновите браузер до актуальной версии.");
    }
    const assetUrl = new URL("./cable-app.mjs.gz.b64", import.meta.url);
    const response = await fetch(assetUrl);
    if (!response.ok) throw new Error(`Не удалось загрузить интерфейс анализатора (HTTP ${response.status}).`);
    const encoded = (await response.text()).trim();
    const binary = Uint8Array.from(atob(encoded), (char) => char.charCodeAt(0));
    const stream = new Blob([binary]).stream().pipeThrough(new DecompressionStream("gzip"));
    let source = await new Response(stream).text();
    const coreUrl = new URL("./cable-core.mjs", import.meta.url).href;
    source = source.replace('from "./cable-core.mjs"', `from "${coreUrl}"`);
    if (source === "") throw new Error("Распакованный файл интерфейса пуст.");
    const moduleUrl = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    try {
      await import(moduleUrl);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    const box = document.getElementById("error-box");
    if (box) {
      box.textContent = `Не удалось запустить анализатор: ${message}`;
      box.style.display = "block";
    }
    if (status) status.textContent = "Интерфейс не загружен.";
    console.error("Cable analyzer UI failed to load:", error);
  }
}
startCableAnalyzer();
