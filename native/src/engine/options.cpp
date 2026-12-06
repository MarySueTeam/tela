#include "engine/options.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::engine {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::split;
using parse::toggle;
using parse::trim;
using parse::vram_budget_bytes;

template <class T = float>
T positive(std::string_view key, std::string_view value, std::string_view text) {
  const T parsed = number<T>(key, value, text);
  if (parsed <= T(0)) fail(key, value, "must be positive");
  return parsed;
}

void set_path(std::filesystem::path& target, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "is empty");
  target = value;
}

void apply_lora(Options& opts, std::string_view key, std::string_view value, bool& has_loras) {
  if (value == "none" || value == "off") {
    opts.loras.clear();
    opts.extra.push_back("lora=none");
    has_loras = true;
    return;
  }
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty() || tail.size() > 3) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  const std::string_view path_sv = value.substr(0, base_start + tail[0].size());
  const float strength = (tail.size() > 1 && !tail[1].empty()) ? number<float>(key, value, tail[1]) : 1.f;
  if (tail.size() > 2 && ascii_lower(tail[2]) == "ref") {
    opts.extra.push_back("lora=" + std::string(value));
    return;
  }
  lora::File file{.path = std::filesystem::path(path_sv), .strength = strength};
  if (tail.size() > 2) file.apply = named(key, value, lora::apply_names, tail[2]);
  if (!has_loras) opts.loras.clear();
  has_loras = true;
  opts.loras.push_back(file);
}

void apply_quant(Options& opts, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() ||
      value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type>");
  const std::string part = ascii_lower(value.substr(0, eq));
  const std::string type = ascii_lower(value.substr(eq + 1));

  if (part == "dit") {
    if (type == "bf16") { opts.overrides.weights = linear::Format::bf16; opts.overrides.linear = linear::Path::base; }
    else if (type == "int8") { opts.overrides.weights = linear::Format::int8; opts.overrides.linear = linear::Path::base; }
    else if (type == "w4a4") { opts.overrides.weights = linear::Format::int4; opts.overrides.linear = linear::Path::base; }
    else if (type == "w4a8") { opts.overrides.weights = linear::Format::int4; opts.overrides.linear = linear::Path::w4a8; }
    else if (type == "nvfp4") { opts.overrides.weights = linear::Format::nvfp4; opts.overrides.linear = linear::Path::base; }
    else if (type == "nvfp4a8") { opts.overrides.weights = linear::Format::nvfp4; opts.overrides.linear = linear::Path::w4a8; }
    else fail("quant", value, "dit must be one of bf16 int8 w4a4 w4a8 nvfp4 nvfp4a8");
  } else if (part == "attn") {
    if (type == "fp4") opts.overrides.dense = opts.overrides.sparse = attn::Path::mma_fp4;
    else if (type == "fp8") opts.overrides.dense = opts.overrides.sparse = attn::Path::mma_fp8;
    else if (type == "int8") opts.overrides.dense = opts.overrides.sparse = attn::Path::mma_int8;
    else fail("quant", value, "attn must be one of fp4 fp8 int8");
  } else if (part == "attn-dense") {
    if (type == "f16") opts.overrides.dense = attn::Path::mma_int8_f16;
    else if (type == "fp4") opts.overrides.dense = attn::Path::mma_fp4;
    else if (type == "fp8") opts.overrides.dense = attn::Path::mma_fp8;
    else if (type == "int8") opts.overrides.dense = attn::Path::mma_int8;
    else fail("quant", value, "attn-dense must be one of f16 fp4 fp8 int8");
  } else if (part == "attn-sparse") {
    if (type == "int8") opts.overrides.sparse = attn::Path::mma_int8;
    else if (type == "fp4") opts.overrides.sparse = attn::Path::mma_fp4;
    else if (type == "fp8") opts.overrides.sparse = attn::Path::mma_fp8;
    else fail("quant", value, "attn-sparse must be one of fp4 fp8 int8");
  } else if (part == "text") {
    opts.text_quant = type;
    opts.has_explicit_text_quant = (type != "auto");
  } else {
    opts.extra.push_back("quant=" + std::string(value));
  }
}

void apply_pair(Options& opts, std::string_view pair, bool& has_loras) {
  const std::size_t equals = pair.find('=');
  const std::string_view raw_key = pair.substr(0, equals);
  const std::string_view value = equals == std::string_view::npos ? "" : pair.substr(equals + 1);
  std::string norm(raw_key);
  std::replace(norm.begin(), norm.end(), '_', '-');

  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") {
      opts = Options{};
      opts.has_reset = true;
      has_loras = false;
    } else {
      fail(norm, value, "on");
    }
    return;
  }
  if (norm == "preset") {
    for (const auto& [line, p] : read_preset_lines(value)) {
      try {
        apply_pair(opts, p, has_loras);
      } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
      }
    }
    return;
  }
  if (apply_option(opts, norm, value, has_loras)) return;
  if (equals == std::string_view::npos) opts.extra.push_back(std::move(norm));
  else opts.extra.push_back(norm + "=" + std::string(value));
}

}

std::vector<std::pair<int, std::string>> read_preset_lines(std::string_view value) {
  const std::filesystem::path resolved = find_preset(value, os::executable_dir());
  std::ifstream file{resolved.empty() ? std::filesystem::path(value) : resolved};
  if (!file) fail("preset", value, "cannot read the file");
  std::vector<std::pair<int, std::string>> out;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    const std::string_view pair = trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    if (pair.substr(0, pair.find('=')) == "preset") {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": preset=" + std::string(value) +
                               ": a preset cannot name a preset");
    }
    out.emplace_back(line, std::string(pair));
  }
  return out;
}

bool apply_option(Options& opts, std::string_view norm, std::string_view value, bool& has_loras) {
  if (norm == "checkpoint") { set_path(opts.checkpoint, norm, value); return true; }
  if (norm == "models") { set_path(opts.models, norm, value); opts.has_explicit_models = true; return true; }
  if (norm == "text-encoder") { set_path(opts.text_encoder, norm, value); opts.has_explicit_text_encoder = true; return true; }
  if (norm == "tokenizer") { set_path(opts.tokenizer, norm, value); return true; }
  if (norm == "act-scales") { set_path(opts.act_scales, norm, value); return true; }
  if (norm == "hessians") { set_path(opts.hessians, norm, value); return true; }
  if (norm == "capture-hessians") { set_path(opts.capture_hessians, norm, value); return true; }
  if (norm == "lora") { apply_lora(opts, norm, value, has_loras); return true; }
  if (norm == "format") {
    const std::string low = ascii_lower(value);
    if (low == "int4") opts.quantize_format = linear::Format::int4;
    else if (low == "nvfp4") opts.quantize_format = linear::Format::nvfp4;
    else fail(norm, value, "must be one of int4 nvfp4");
    return true;
  }
  if (norm == "hadamard") {
    const std::string low = ascii_lower(value);
    if (low.empty() || low == "16" || low == "on" || low == "1" || low == "true") opts.is_nvfp4_hadamard = true;
    else if (low == "none" || low == "off" || low == "0" || low == "false") opts.is_nvfp4_hadamard = false;
    else fail(norm, value, "must be one of 16 none on off");
    return true;
  }
  if (norm == "device") {
    opts.device = number<int>(norm, value, value);
    if (opts.device < 0) fail(norm, value, "must be 0 or more");
    return true;
  }
  if (norm == "encode-cache") { opts.is_cache = toggle(norm, value, false); return true; }
  if (norm == "preload-codecs") {
    opts.is_preload_codecs = toggle(norm, value);
    opts.has_explicit_preload_codecs = true;
    return true;
  }
  if (norm == "vram-budget") {
    opts.vram_budget_bytes = vram_budget_bytes(norm, value);
    opts.has_explicit_vram_budget = true;
    return true;
  }
  if (norm == "gpu-limit") {
    opts.gpu_limit = parse::gpu_limit(norm, value);
    opts.has_explicit_gpu_limit = true;
    return true;
  }
  if (norm == "preview") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") opts.preview = PreviewMode::auto_;
    else if (mode.empty() || mode == "on" || mode == "1" || mode == "true") opts.preview = PreviewMode::on;
    else if (mode == "off" || mode == "0" || mode == "false") opts.preview = PreviewMode::off;
    else fail(norm, value, "wanted auto, on, or off");
    return true;
  }
  if (norm == "residency") { opts.overrides.residency = named(norm, value, gpu::residency_names); return true; }
  if (norm == "cfg") {
    const float cfg = number<float>(norm, value, value);
    if (cfg < 0.f) fail(norm, value, "must be 0 or more");
    opts.cfg_scale = cfg;
    opts.has_explicit_cfg = true;
    return true;
  }
  if (norm == "prompt-neg") { opts.prompt_neg = std::string(value); return true; }
  if (norm == "quant") { apply_quant(opts, value); return true; }
  if (norm == "sampler") {
    if (value.empty()) fail(norm, value, "is empty");
    opts.sampler_name = ascii_lower(value);
    opts.has_explicit_sampler = true;
    return true;
  }
  if (norm == "steps") {
    opts.steps = number<int>(norm, value, value);
    if (opts.steps < 1) fail(norm, value, "must be 1 or more");
    return true;
  }
  if (norm == "megapixels") {
    opts.megapixels = positive<double>(norm, value, value);
    opts.has_explicit_megapixels = true;
    return true;
  }
  return false;
}

bool is_engine_option_key(std::string_view normalized_key) noexcept {
  static constexpr std::array<std::string_view, 25> k_keys = {
      "reset", "preset", "checkpoint", "models", "text-encoder", "tokenizer", "act-scales", "hessians",
      "capture-hessians", "lora", "format", "hadamard", "device", "encode-cache", "preload-codecs",
      "vram-budget", "gpu-limit", "preview", "residency", "cfg", "prompt-neg", "quant", "sampler",
      "steps", "megapixels",
  };
  return std::find(k_keys.begin(), k_keys.end(), normalized_key) != k_keys.end();
}

std::filesystem::path find_preset(std::string_view name, const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  std::error_code ec;
  const fs::path literal(name);
  if (fs::is_regular_file(literal, ec)) return fs::weakly_canonical(literal, ec);
  if (name.find('/') != std::string_view::npos || name.find('\\') != std::string_view::npos) return {};
  const std::string file = name.ends_with(".txt") ? std::string(name) : std::string(name) + ".txt";
  std::vector<fs::path> candidates;
  if (!exe_dir.empty()) {
    for (const char* rel : {"../presets", "presets", "../../presets", "../../native/presets"})
      candidates.push_back(exe_dir / rel / file);
  }
  candidates.push_back(fs::path("native/presets") / file);
  candidates.push_back(fs::path("presets") / file);
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "../presets" / file);
#endif
  for (const fs::path& p : candidates) {
    if (fs::is_regular_file(p, ec)) return fs::weakly_canonical(p, ec);
  }
  return {};
}

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir) {
  return find_preset("default.txt", exe_dir);
}

void apply_env_defaults(Options& opts) {
  if (!opts.has_explicit_models) opts.models = parse::resolve_models_dir();
  if (!opts.has_explicit_vram_budget) opts.vram_budget_bytes = parse::default_vram_budget_bytes();
  if (!opts.has_explicit_gpu_limit) opts.gpu_limit = parse::default_gpu_limit();
  if (!opts.has_explicit_preload_codecs) opts.is_preload_codecs = parse::default_preload_codecs();
}

Options parse(std::span<const std::string_view> pairs, Options base) {
  bool has_loras = false;
  for (const std::string_view pair : pairs) apply_pair(base, pair, has_loras);
  return base;
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& opts) {
  return gpu::pick(facts, opts.overrides);
}

}
