#include "models/h3/options.h"

#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "models/h3/dit.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::model {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;
using parse::split;
using parse::toggle;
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

float parse_drop(std::string_view key, std::string_view value, std::string_view text) {
  const float drop = number<float>(key, value, text);
  if (!(drop > 0.f && drop < 1.f)) fail(key, value, "drop must be in (0, 1)");
  return drop;
}

struct ParseState {
  bool has_loras = false;
  bool has_knots = false;
  bool has_refmods = false;
};

int parse_nonneg_int(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "off") return 0;
  const int n = number<int>(key, value, value);
  if (n < 0) fail(key, value, "must be 0 or more");
  return n;
}

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) out.push_back(number<float>(key, value, piece));
  if (out.size() < 2) fail(key, value, "needs at least 2 values");
  if (out.front() > 1.f || out.back() < 0.f) fail(key, value, "every knot must be in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i)
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  return out;
}

void apply_sampler(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  const std::string low = ascii_lower(value);
  for (const auto& [name, val] : sampler_names) {
    if (low == name) {
      if (val != options.pack.sampler && !state.has_knots) options.pack.knots.clear();
      options.pack.sampler = val;
      options.sampler_name = low;
      options.has_explicit_sampler = true;
      return;
    }
  }
  fail(key, value, "must be one of lcm euler piflow");
}

void apply_text_quant(Options& options, std::string_view raw_value, std::string_view type) {
  if (type == "auto") {
    options.has_explicit_text_precision = false;
    options.text_precision = text_encoder::WeightPrecision::int8;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_int8_file;
  } else if (type == "int8") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::int8;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_int8_file;
  } else if (type == "int4") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::int4;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_int8_file;
  } else if (type == "w4a8") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::w4a8;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_w4a8_file;
  } else if (type == "nvfp4") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::nvfp4;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_nvfp4_file;
  } else if (type == "nvfp4a8") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::nvfp4a8;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_nvfp4_file;
  } else if (type == "bf16") {
    options.has_explicit_text_precision = true;
    options.text_precision = text_encoder::WeightPrecision::bf16;
    if (!options.has_explicit_text_encoder) options.text_encoder = k_text_bf16_file;
  } else {
    fail("quant", raw_value, "text must be one of auto int8 int4 w4a8 nvfp4 nvfp4a8 bf16");
  }
}

void apply_quant(Options& options, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() || value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type> (parts: dit, attn, attn-dense, attn-sparse, vae-video-enc, vae-video-dec, text)");
  const std::string part = ascii_lower(value.substr(0, eq)), type = ascii_lower(value.substr(eq + 1));

  if (part == "dit" || part == "attn" || part == "attn-dense" || part == "attn-sparse") {
    const std::string pair = "quant=" + std::string(value);
    const std::string_view v[1]{pair};
    engine::Options tmp{};
    tmp.overrides = options.overrides;
    options.overrides = engine::parse(v, std::move(tmp)).overrides;
  } else if (part == "vae-video-enc") {
    if (type == "int8" || type == "fp16") options.is_vae_encode_int8 = (type == "int8");
    else fail("quant", value, "vae-video-enc must be one of int8 fp16");
  } else if (part == "vae-video-dec") {
    if (type == "int8") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int8;
    } else if (type == "int8:bf16") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int8_bf16;
    } else if (type == "int4") {
      options.video_vae_decode = k_vae_int8_file;
      options.vae_decode_precision = vae::DecodePrecision::int4;
    } else {
      fail("quant", value, "vae-video-dec must be one of int8 int8:bf16 int4");
    }
  } else if (part == "text") {
    apply_text_quant(options, value, type);
  } else {
    fail("quant", value, "unknown part '" + part + "' (must be one of dit attn attn-dense attn-sparse vae-video-enc vae-video-dec text)");
  }
}

void apply_ref_tokens(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  auto& co = options.codec_opsd;
  if (mode == "full" || mode == "off") {
    if (parts.size() > 1) fail(key, value, "full takes no parameters");
    co.mode = engine::RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (mode == "codec") {
    if (parts.size() > 2) fail(key, value, "wanted codec[:drop|threshold]");
    co.mode = engine::RefTokensMode::codec, co.is_enabled = true;
    if (parts.size() == 1 || parts[1].empty()) co.video_drop = 0.70f;
    else if (ascii_lower(parts[1]) == "threshold") co.video_drop.reset();
    else co.video_drop = parse_drop(key, value, parts[1]);
  } else if (mode == "pcrg") {
    if (parts.size() > 3) fail(key, value, "wanted pcrg[:drop[:sigma]]");
    co.mode = engine::RefTokensMode::pcrg, co.is_enabled = true, co.video_drop = 0.70f, co.pcrg_sigma = 0.40f;
    if (parts.size() >= 2 && !parts[1].empty()) co.video_drop = parse_drop(key, value, parts[1]);
    if (parts.size() == 3 && !parts[2].empty()) {
      const float sigma = number<float>(key, value, parts[2]);
      if (!(sigma >= 0.f && sigma <= 1.f)) fail(key, value, "sigma must be in [0, 1]");
      co.pcrg_sigma = sigma;
    }
  } else {
    fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  }
}

void apply_window_blend(Options& options, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  engine::WindowBlend wb{};
  if (mode == "auto") {
    if (parts.size() > 1) fail(key, value, "auto takes no parameters");
    wb.mode = engine::WindowBlendMode::auto_;
  } else if (mode == "average") {
    if (parts.size() > 1) fail(key, value, "average takes no parameters");
    wb.mode = engine::WindowBlendMode::average;
  } else if (mode == "pin") {
    if (parts.size() > 2) fail(key, value, "wanted pin[:carry_frames]");
    wb.mode = engine::WindowBlendMode::pin;
    if (parts.size() == 2 && !parts[1].empty()) {
      const std::string p1 = ascii_lower(parts[1]);
      if (p1 != "full" && p1 != "auto") {
        const int carry = number<int>(key, value, parts[1]);
        if (carry < 5) fail(key, value, "carry_frames must be >= 5");
        wb.carry_frames = carry;
      }
    }
  } else if (mode == "warmup") {
    if (parts.size() > 3) fail(key, value, "wanted warmup[:steps[:carry_frames]]");
    wb.mode = engine::WindowBlendMode::warmup;
    if (parts.size() >= 2 && !parts[1].empty()) {
      const std::string p1 = ascii_lower(parts[1]);
      if (p1 != "auto") {
        const int st = number<int>(key, value, parts[1]);
        if (st == 0) fail(key, value, "use --window-blend average for 0 sequential steps");
        if (st < 0) fail(key, value, "steps must be >= 1");
        wb.seq_steps = st;
      }
    }
    if (parts.size() == 3 && !parts[2].empty()) {
      const std::string p2 = ascii_lower(parts[2]);
      if (p2 != "auto") {
        const int carry = number<int>(key, value, parts[2]);
        if (carry < 5) fail(key, value, "carry_frames must be >= 5");
        wb.carry_frames = carry;
      }
    }
  } else {
    fail(key, value, "wanted auto, average, pin[:carry_frames], or warmup[:steps[:carry_frames]]");
  }
  options.window_blend = wb;
}

void apply_lora(Options& options, std::string_view key, std::string_view value, ParseState& state, bool ref_only = false) {
  if (value == "none" || value == "off") {
    if (!ref_only) options.loras.clear();
    options.codec_opsd.lora.clear();
    state.has_loras = true;
    return;
  }
  const std::size_t sep = value.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::vector<std::string_view> tail = split(value.substr(base_start), ':');
  if (tail[0].empty() || tail.size() > 3) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  const std::string_view path_sv = value.substr(0, base_start + tail[0].size());
  const float strength = (tail.size() > 1 && !tail[1].empty()) ? number<float>(key, value, tail[1]) : 1.f;
  if (tail.size() > 2 && ascii_lower(tail[2]) == "ref") {
    options.codec_opsd.lora = std::filesystem::path(path_sv);
    options.codec_opsd.lora_strength = strength;
    return;
  }
  if (ref_only) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  lora::File file{.path = std::filesystem::path(path_sv), .strength = strength};
  if (tail.size() > 2) file.apply = named(key, value, lora::apply_names, tail[2]);
  if (!state.has_loras) options.loras.clear();
  state.has_loras = true;
  options.loras.push_back(file);
}

void apply_refmod(Options& options, std::string_view value, ParseState& state) {
  const std::string low = ascii_lower(value);
  if (low == "none" || low == "off") {
    options.refmods.clear();
    state.has_refmods = true;
    return;
  }
  const refmod::Spec spec = refmod::parse_spec(value);
  if (!state.has_refmods) options.refmods.clear();
  state.has_refmods = true;
  options.refmods.push_back(spec);
}

bool apply_h3_only_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "video-vae") {
    set_path(options.video_vae, key, value);
    options.has_explicit_video_vae = true;
  } else if (key == "video-vae-decode") {
    set_path(options.video_vae_decode, key, value);
    if (options.vae_decode_precision == vae::DecodePrecision::int4)
      options.vae_decode_precision = vae::DecodePrecision::int8;
  } else if (key == "image-vae") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none" || low == "0" || low == "false") options.image_vae.clear();
    else if (low.empty() || low == "auto") options.image_vae = "auto";
    else set_path(options.image_vae, key, value);
    options.has_explicit_image_vae = true;
  } else if (key == "audio-vae") {
    set_path(options.audio_vae, key, value);
  } else if (key == "refmod") {
    apply_refmod(options, value, state);
  } else if (key == "dwd-adapter") {
    if (value == "off" || value == "none") options.dwd_adapter.clear();
    else set_path(options.dwd_adapter, key, value);
  } else if (key == "window-frames") {
    options.window_frames = parse_nonneg_int(key, value);
  } else if (key == "window-overlap") {
    options.window_overlap = parse_nonneg_int(key, value);
  } else if (key == "window-rope") {
    const std::string mode = ascii_lower(value);
    if (mode == "local") options.is_window_rope_global = false;
    else if (mode == "global") options.is_window_rope_global = true;
    else fail(key, value, "wanted local or global");
  } else if (key == "window-blend") {
    apply_window_blend(options, key, value);
  } else if (key == "audio") {
    const std::string mode = ascii_lower(value);
    if (mode == "forced") options.pack.audio_mode = engine::AudioMode::forced;
    else if (mode == "generate") options.pack.audio_mode = engine::AudioMode::generate;
    else if (mode == "none") options.pack.audio_mode = engine::AudioMode::none;
    else fail(key, value, "wanted forced, generate, or none");
    options.has_explicit_audio_mode = true;
  } else if (key == "knots") {
    options.pack.knots = parse_knots(key, value);
    options.steps = 0, state.has_knots = true, options.has_explicit_knots = true;
  } else if (key == "shift") {
    const std::vector<std::string_view> parts = split(value, '/');
    if (parts.size() != 2) fail(key, value, "wanted video/audio");
    const float sv = positive(key, value, parts[0]), sa = positive(key, value, parts[1]);
    if ((sv != options.pack.shift_video || sa != options.pack.shift_audio) && !state.has_knots)
      options.pack.knots.clear();
    options.pack.shift_video = sv, options.pack.shift_audio = sa;
  } else if (key == "guide-megapixels") {
    options.pack.guide_megapixels = positive<double>(key, value, value);
    options.pack.has_explicit_guide_megapixels = true;
  } else if (key == "sheet-megapixels") {
    options.pack.sheet_megapixels = positive<double>(key, value, value);
  } else if (key == "ref-tokens") {
    apply_ref_tokens(options, key, value);
  } else if (key == "ref-mask") {
    if (value == "off" || value == "none") options.codec_opsd.ref_mask.clear();
    else set_path(options.codec_opsd.ref_mask, key, value);
  } else if (key == "first-frame") {
    if (value == "off" || value == "none") options.first_frame.clear();
    else set_path(options.first_frame, key, value);
  } else if (key == "last-frame") {
    if (value == "off" || value == "none") options.last_frame.clear();
    else set_path(options.last_frame, key, value);
  } else if (key == "ref-vlm-drop") {
    options.codec_opsd.is_vlm_drop = toggle(key, value);
  } else if (key == "remake") {
    options.pack.is_remake = toggle(key, value);
  } else if (key == "pins") {
    options.pack.pins.clear();
    std::string low = ascii_lower(engine::trim(value));
    if (!low.empty() && low != "none" && low != "off") {
      std::replace(low.begin(), low.end(), ',', ' ');
      for (const std::string_view tok : split(low, ' ')) {
        const std::string_view t = engine::trim(tok);
        if (t.empty()) continue;
        const int p = number<int>(key, value, t);
        if (p < 0) fail(key, value, "pin frame indices must be 0 or more");
        options.pack.pins.push_back(p);
      }
    }
  } else if (key == "keyframe-until") {
    const float ku = number<float>(key, value, value);
    if (!(ku >= 0.f && ku <= 1.f)) fail(key, value, "must be in [0, 1]");
    options.pack.keyframe_until = ku;
  } else if (key == "canvas") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none") options.canvas.clear();
    else set_path(options.canvas, key, value);
  } else if (key == "mask") {
    options.mask = engine::inpaint::parse_mask_spec(key, value);
  } else if (key == "denoise") {
    const float d = number<float>(key, value, value);
    if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
    options.pack.denoise = d;
  } else if (key == "diff-diffusion") {
    const std::string low = ascii_lower(value);
    if (low == "auto") options.pack.diff_diffusion = engine::DiffDiffusion::auto_;
    else if (low == "on" || low == "1" || low == "true") options.pack.diff_diffusion = engine::DiffDiffusion::on;
    else if (low == "off" || low == "0" || low == "false") options.pack.diff_diffusion = engine::DiffDiffusion::off;
    else fail(key, value, "wanted auto, on, or off");
  } else if (key == "facefix") {
    options.pack.is_facefix = toggle(key, value);
  } else if (plan::set(options.attention, key, value, block_count)) {
    return true;
  } else {
    return false;
  }
  return true;
}

void apply_pair(Options& options, std::string_view pair, ParseState& state);

void read_preset(Options& options, std::string_view value, ParseState& state) {
  const std::filesystem::path resolved = engine::find_preset(value, os::executable_dir());
  std::ifstream file{resolved.empty() ? std::filesystem::path(value) : resolved};
  if (!file) fail("preset", value, "cannot read the file");
  const bool saved_has_knots = state.has_knots;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    const std::string_view pair = engine::trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    try {
      if (pair.substr(0, pair.find('=')) == "preset") fail("preset", value, "a preset cannot name a preset");
      apply_pair(options, pair, state);
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
    }
  }
  state.has_knots = saved_has_knots;
}

void apply_pair(Options& options, std::string_view pair, ParseState& state) {
  const std::size_t equals = pair.find('=');
  const std::string_view key_raw = pair.substr(0, equals);
  const std::string_view value = equals == std::string_view::npos ? "" : pair.substr(equals + 1);
  std::string norm(key_raw);
  std::replace(norm.begin(), norm.end(), '_', '-');

  if (norm == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") options = Options{}, state = {};
    else fail(norm, value, "on");
    return;
  }
  if (norm == "preset") { read_preset(options, value, state); return; }
  if (norm == "checkpoint") {
    const std::filesystem::path prev = options.checkpoint;
    set_path(options.checkpoint, norm, value);
    if (!prev.empty() && options.checkpoint != prev && !state.has_knots) options.pack.knots.clear();
    return;
  }
  if (norm == "models") { set_path(options.models, norm, value); options.has_explicit_models = true; return; }
  if (norm == "text-encoder") { set_path(options.text_encoder, norm, value); options.has_explicit_text_encoder = true; return; }
  if (norm == "tokenizer") { set_path(options.tokenizer, norm, value); return; }
  if (norm == "act-scales") { set_path(options.act_scales, norm, value); return; }
  if (norm == "hessians") { set_path(options.hessians, norm, value); return; }
  if (norm == "capture-hessians") { set_path(options.capture_hessians, norm, value); return; }
  if (norm == "lora") { apply_lora(options, norm, value, state); return; }
  if (norm == "format") {
    const std::string low = ascii_lower(value);
    if (low == "int4") options.quantize_format = linear::Format::int4;
    else if (low == "nvfp4") options.quantize_format = linear::Format::nvfp4;
    else fail(norm, value, "must be one of int4 nvfp4");
    return;
  }
  if (norm == "hadamard") {
    const std::string low = ascii_lower(value);
    if (low.empty() || low == "16" || low == "on" || low == "1" || low == "true") options.is_nvfp4_hadamard = true;
    else if (low == "none" || low == "off" || low == "0" || low == "false") options.is_nvfp4_hadamard = false;
    else fail(norm, value, "must be one of 16 none on off");
    return;
  }
  if (norm == "device") {
    options.device = number<int>(norm, value, value);
    if (options.device < 0) fail(norm, value, "must be 0 or more");
    return;
  }
  if (norm == "encode-cache") { options.is_cache = toggle(norm, value, false); return; }
  if (norm == "preload-codecs") {
    options.is_preload_codecs = toggle(norm, value);
    options.has_explicit_preload_codecs = true;
    return;
  }
  if (norm == "vram-budget") {
    options.vram_budget = vram_budget_bytes(norm, value);
    options.has_explicit_vram_budget = true;
    return;
  }
  if (norm == "gpu-limit") {
    options.gpu_limit = parse::gpu_limit(norm, value);
    options.has_explicit_gpu_limit = true;
    return;
  }
  if (norm == "preview") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") options.preview = engine::PreviewMode::auto_;
    else if (mode.empty() || mode == "on" || mode == "1" || mode == "true") options.preview = engine::PreviewMode::on;
    else if (mode == "off" || mode == "0" || mode == "false") options.preview = engine::PreviewMode::off;
    else fail(norm, value, "wanted auto, on, or off");
    return;
  }
  if (norm == "residency") { options.overrides.residency = named(norm, value, gpu::residency_names); return; }
  if (norm == "cfg") {
    const float cfg = number<float>(norm, value, value);
    if (cfg < 0.f) fail(norm, value, "must be 0 or more");
    options.cfg_scale = cfg, options.has_explicit_cfg = true;
    return;
  }
  if (norm == "prompt-neg") { options.prompt_neg = std::string(value); return; }
  if (norm == "quant") { apply_quant(options, value); return; }
  if (norm == "sampler") { apply_sampler(options, norm, value, state); return; }
  if (norm == "steps") {
    options.steps = number<int>(norm, value, value);
    if (options.steps < 1) fail(norm, value, "must be 1 or more");
    options.pack.knots.clear(), state.has_knots = false, options.has_explicit_knots = true;
    return;
  }
  if (norm == "megapixels") {
    options.pack.megapixels = positive<double>(norm, value, value);
    options.has_explicit_megapixels = true;
    return;
  }
  if (apply_h3_only_option(options, norm, value, state)) return;
  throw std::runtime_error("unknown option '" + norm + "'");
}

}

std::filesystem::path find_default_checkpoint(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  namespace fs = std::filesystem;
  std::vector<fs::path> nvfp4, w4a4, others;
  std::set<std::string> seen;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / "diffusion_models";
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    std::vector<fs::path> entries;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
      std::error_code f_ec;
      if (fs::is_regular_file(entry.path(), f_ec)) entries.push_back(entry.path());
    }
    std::sort(entries.begin(), entries.end());
    for (const fs::path& p : entries) {
      const std::string fname = p.filename().string();
      const std::string name = ascii_lower(fname);
      if (!name.ends_with(".safetensors")) continue;
      if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
      if (!seen.insert(fname).second) continue;
      if (name.find("nvfp4") != std::string::npos) {
        if (prefer_nvfp4) nvfp4.push_back(p);
      } else if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) {
        w4a4.push_back(p);
      } else {
        others.push_back(p);
      }
    }
  }
  if (!nvfp4.empty()) return nvfp4.front();
  if (!w4a4.empty()) return w4a4.front();
  if (!others.empty()) return others.front();
  return {};
}

std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir, bool prefer_nvfp4) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_checkpoint(std::span<const parse::ModelRoot>(&root, 1), prefer_nvfp4);
}

std::filesystem::path find_default_text_encoder(std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
  namespace fs = std::filesystem;
  static constexpr std::string_view k_blackwell_order[5] = {
      k_text_nvfp4_awq_file, k_text_nvfp4_file, k_text_w4a8_file, k_text_int8_file, k_text_bf16_file};
  static constexpr std::string_view k_universal_order[3] = {k_text_w4a8_file, k_text_int8_file, k_text_bf16_file};
  const std::span<const std::string_view> order =
      prefer_nvfp4 ? std::span<const std::string_view>(k_blackwell_order)
                   : std::span<const std::string_view>(k_universal_order);
  std::error_code ec;
  for (const std::string_view name : order) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path cand = rt.dir / "text_encoders" / name;
      if (fs::is_regular_file(cand, ec) && !ec) return cand;
    }
  }
  return k_text_int8_file;
}

std::filesystem::path find_default_text_encoder(const std::filesystem::path& models_dir, bool prefer_nvfp4) {
  if (models_dir.empty()) return k_text_int8_file;
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_text_encoder(std::span<const parse::ModelRoot>(&root, 1), prefer_nvfp4);
}

text_encoder::WeightPrecision resolve_text_precision(const Options& options, bool has_fp4) {
  if (options.has_explicit_text_precision) return options.text_precision;
  std::error_code ec;
  if (!options.text_encoder.empty() && std::filesystem::is_regular_file(options.text_encoder, ec) && !ec) {
    std::optional<Safetensors> st;
    try {
      st.emplace(options.text_encoder);
    } catch (const std::exception&) {
      return options.text_precision;
    }
    if (text_encoder::is_nvfp4_checkpoint(*st)) {
      if (!has_fp4) {
        throw std::runtime_error(
            options.text_encoder.string() +
            ": NVFP4 text encoder requires Blackwell (sm_120+); use a W4A8 or INT8 checkpoint on this GPU");
      }
      return text_encoder::WeightPrecision::nvfp4a8;
    }
    if (text_encoder::is_w4a8_checkpoint(*st)) return text_encoder::WeightPrecision::w4a8;
    return text_encoder::WeightPrecision::int8;
  }
  return options.text_precision;
}

std::filesystem::path find_default_image_vae(std::span<const parse::ModelRoot> roots) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const std::string_view name : {k_ostris_image_vae_file, k_minimax_image_vae_file}) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path cand = rt.dir / "vae" / name;
      if (fs::is_regular_file(cand, ec)) return cand;
    }
  }
  return {};
}

std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir) {
  if (models_dir.empty()) return {};
  const parse::ModelRoot root{models_dir, "explicit"};
  return find_default_image_vae(std::span<const parse::ModelRoot>(&root, 1));
}

void apply_env_defaults(Options& options) {
  if (!options.has_explicit_models) options.models = parse::resolve_models_dir();
  if (!options.has_explicit_vram_budget) options.vram_budget = parse::default_vram_budget_bytes();
  if (!options.has_explicit_gpu_limit) options.gpu_limit = parse::default_gpu_limit();
  if (!options.has_explicit_preload_codecs) options.is_preload_codecs = parse::default_preload_codecs();
}

Options parse(const engine::Options& common) {
  Options opts;
  opts.checkpoint = common.checkpoint;
  opts.models = common.models;
  if (common.has_explicit_text_encoder) {
    opts.text_encoder = common.text_encoder;
    opts.has_explicit_text_encoder = true;
  }
  opts.tokenizer = common.tokenizer;
  opts.act_scales = common.act_scales;
  opts.hessians = common.hessians;
  opts.capture_hessians = common.capture_hessians;
  opts.loras = common.loras;
  opts.device = common.device;
  opts.vram_budget = common.vram_budget_bytes;
  opts.gpu_limit = common.gpu_limit;
  opts.preview = common.preview;
  opts.is_cache = common.is_cache;
  opts.is_preload_codecs = common.is_preload_codecs;
  opts.cfg_scale = common.cfg_scale;
  opts.prompt_neg = common.prompt_neg;
  opts.quantize_format = common.quantize_format;
  opts.is_nvfp4_hadamard = common.is_nvfp4_hadamard;
  opts.overrides = common.overrides;
  opts.has_explicit_models = common.has_explicit_models;
  opts.has_explicit_vram_budget = common.has_explicit_vram_budget;
  opts.has_explicit_gpu_limit = common.has_explicit_gpu_limit;
  opts.has_explicit_preload_codecs = common.has_explicit_preload_codecs;
  opts.has_explicit_cfg = common.has_explicit_cfg;
  opts.has_explicit_megapixels = common.has_explicit_megapixels;
  if (common.has_explicit_megapixels) opts.pack.megapixels = common.megapixels;
  if (common.has_explicit_text_quant || !common.text_quant.empty())
    apply_text_quant(opts, "text=" + common.text_quant, ascii_lower(common.text_quant));

  ParseState state;
  for (const std::string& raw : common.extra) {
    const std::string_view sv(raw);
    const std::size_t eq = sv.find('=');
    const std::string_view key_raw = sv.substr(0, eq);
    const std::string_view value = eq == std::string_view::npos ? "" : sv.substr(eq + 1);
    std::string norm(key_raw);
    std::replace(norm.begin(), norm.end(), '_', '-');
    if (norm == "lora") {
      apply_lora(opts, norm, value, state, true);
      continue;
    }
    if (norm == "quant") {
      apply_quant(opts, value);
      continue;
    }
    if (!apply_h3_only_option(opts, norm, value, state))
      throw std::runtime_error("unknown option '" + norm + "'");
  }
  if (common.has_explicit_sampler) apply_sampler(opts, "sampler", common.sampler_name, state);
  if (common.steps > 0) {
    opts.steps = common.steps;
    opts.pack.knots.clear();
    opts.has_explicit_knots = true;
  }
  return opts;
}

Options parse(std::span<const std::string_view> pairs, Options options) {
  ParseState state;
  for (const std::string_view pair : pairs) apply_pair(options, pair, state);
  return options;
}

void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio) {
  if (!has_audio && !options.has_explicit_audio_mode) options.pack.audio_mode = engine::AudioMode::none;
  if (pdd_steps <= 1) return;
  if (!options.has_explicit_knots && options.steps == 0 && !pdd_sigmas.empty()) {
    options.pack.knots.assign(pdd_sigmas.begin(), pdd_sigmas.end());
    if (!options.has_explicit_sampler) {
      options.pack.sampler = Sampler::euler;
      options.sampler_name = "euler";
    }
  }
  if (!options.has_explicit_cfg) options.cfg_scale = 1.0f;
  if (!options.has_explicit_audio_mode) options.pack.audio_mode = engine::AudioMode::none;
  if (!options.has_explicit_image_vae && (options.image_vae.empty() || options.image_vae == "auto")) {
    auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : std::filesystem::path{});
    if (!options.has_explicit_models && !options.models.empty()) {
      std::error_code ec;
      if (std::filesystem::is_directory(options.models, ec) &&
          std::none_of(roots.begin(), roots.end(), [&](const parse::ModelRoot& r) {
            return std::filesystem::equivalent(r.dir, options.models, ec) && !ec;
          }))
        roots.insert(roots.begin(), {options.models, "tela"});
    }
    options.image_vae = find_default_image_vae(roots);
  }
  options.pack.is_image_model = !has_audio;
  if (!has_audio && !options.has_explicit_megapixels) options.pack.megapixels = 16.0;
}

gpu::Profile pick_profile(const gpu::Facts& facts, const Options& options) {
  if (options.vae_decode_precision == vae::DecodePrecision::int4 &&
      !gpu::supported(linear::Format::int4, linear::Path::base, facts)) {
    throw std::runtime_error("vae-video-dec=int4 is unsupported on compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             " (s4x4 MMA removed on sm_90+); use --quant vae-video-dec=int8");
  }
  if (text_encoder::is_nvfp4_precision(options.text_precision) &&
      !gpu::supported(linear::Format::nvfp4, linear::Path::base, facts)) {
    throw std::runtime_error("text=nvfp4 requires Blackwell (sm_120+); got compute capability " +
                             std::to_string(facts.cc / 10) + "." + std::to_string(facts.cc % 10) +
                             "; use --quant text=w4a8, --quant text=int8, or --quant text=int4");
  }
  gpu::Overrides overrides = options.overrides;
  if (!overrides.weights) {
    std::error_code ec;
    if (!options.checkpoint.empty() && std::filesystem::is_regular_file(options.checkpoint, ec) && !ec) {
      const Safetensors st(options.checkpoint);
      if (is_self_contained_nvfp4(st)) {
        overrides.weights = linear::Format::nvfp4;
        if (!overrides.linear) overrides.linear = linear::Path::base;
      } else if (is_self_contained_w4a4(st)) {
        overrides.weights = linear::Format::int4;
      }
    }
  }
  return gpu::pick(facts, overrides);
}

}
