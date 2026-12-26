/**
 * BSAI Qwen Model Loader - 后端切换时动态显隐参数
 * 参考 BSAI-Qwen-Prompt-Enhancer 的实现
 */

import { app } from "../../../scripts/app.js";

// Common params: always visible on both backends
const COMMON_WIDGETS = [
  "backend",
  "enable_thinking",
  "context_length",
];

// 后端值 -> 该后端可见的 widget 名
const BACKEND_WIDGET_GROUPS = {
  "llama.cpp (local GGUF)": COMMON_WIDGETS.concat(["model_family", "model_file", "mmproj", "gpu_layers"]),
  "BSAI Strata HTTP (Qwen3.8-Flash-Next @127.0.0.1:8080)": COMMON_WIDGETS.concat(["strata_quant"]),
  "BSAI Nemotron HTTP (llama.cpp @127.0.0.1:8085)": COMMON_WIDGETS.concat(["nemotron_model"]),
  "BSAI NInfer HTTP (local reverse @127.0.0.1:808x)": COMMON_WIDGETS.concat(["ninfer_model"]),
  "BSAI Flint HTTP (Flint-40B @127.0.0.1:8082)": COMMON_WIDGETS.concat(["flint_model"]),
  "BSAI DeepSeek HTTP (DeepSeek-V4.1-Flash @127.0.0.1:8083)": COMMON_WIDGETS.concat(["deepseek_model"]),
  "BSAI Glimmer HTTP (Meta Muse-Glimmer 1.5 30B @127.0.0.1:8089)": COMMON_WIDGETS,
  "BSAI Glimmer NSFW HTTP (Muse-Glimmer 1.5 30B 最开放版 CHiPS-Abliterated @127.0.0.1:8089)": COMMON_WIDGETS,
  "BSAI Hy4 HTTP (腾讯 Hy4.1-Flash 220B-A12B @127.0.0.1:8090)": COMMON_WIDGETS,
  "BSAI NemoChonk HTTP (Mistral 5 Nano 95B-A7B @127.0.0.1:8091)": COMMON_WIDGETS,
  "BSAI Qwen4 HTTP (Qwen4-35B-A3B @127.0.0.1:8084)": COMMON_WIDGETS.concat(["qwen4_model"]),
  "BSAI Strata Qwen4 HTTP (Qwen4-35B-A3B .strata @127.0.0.1:8086)": COMMON_WIDGETS.concat([
    "strata_q4_model", "strata_q4_tier", "strata_q4_ple", "strata_q4_mtp",
  ]),
  "BSAI Basalt HTTP (任选 .basalt 包 · Blackwell 专属 @127.0.0.1:8087)": COMMON_WIDGETS.concat([
    "basalt_pack", "basalt_kv", "basalt_ctx",
  ]),
};

function setWidgetHidden(widget, hidden) {
  if (!widget) return;
  if (widget.options) {
    widget.options.hidden = hidden;
  }
  // 新版 Vue 前端兼容
  if (widget.element) {
    widget.element.style.display = hidden ? "none" : "";
  }
}

function syncWidgetVisibility(node) {
  if (!node || !node.widgets) return;
  const backendWidget = node.widgets.find((w) => w.name === "backend");
  if (!backendWidget) return;

  const backendValue = backendWidget.value;
  const visibleWidgets = BACKEND_WIDGET_GROUPS[backendValue] || COMMON_WIDGETS;

  for (const w of node.widgets) {
    if (w.name === "backend") continue;
    setWidgetHidden(w, !visibleWidgets.includes(w.name));
  }
}

app.registerExtension({
  name: "BSAI.QwenModelLoader",
  nodeCreated(node) {
    if (node.comfyClass !== "BSAI_QwenModelLoader") return;

    // 后端切换时同步显隐
    const backendWidget = node.widgets.find((w) => w.name === "backend");
    if (backendWidget) {
      const origCallback = backendWidget.callback;
      backendWidget.callback = function (value, ...args) {
        const r = origCallback ? origCallback.call(this, value, ...args) : undefined;
        syncWidgetVisibility(node);
        return r;
      };
    }

    // 工作流加载时恢复显隐
    const origConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
      const r = origConfigure ? origConfigure.apply(this, args) : undefined;
      setTimeout(() => syncWidgetVisibility(node), 100);
      return r;
    };

    // 初始同步
    setTimeout(() => syncWidgetVisibility(node), 100);
  },
});
