#include "models/h3/refmod.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::refmod {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Source {
  Kind kind = Kind::image;
  fs::path path;
  double megapixels = 0.0;
};

struct BuildConfig {
  std::string name, concept_type, description;
  fs::path mask;
  float retention = 1.0f;
  double max_seconds = 30.0;
  int max_frames = 0;
  Dtype dtype = Dtype::f32;
};

double parse_size_mp(std::string_view flag, std::string_view spec, std::string_view size_sv) {
  const std::string low = parse::ascii_lower(size_sv);
  if (low.ends_with("mp")) {
    const double mp = parse::number<double>(flag, spec, std::string_view(low).substr(0, low.size() - 2));
    if (!(mp > 0.0)) throw std::runtime_error("refmod: " + std::string(flag) + " megapixels must be positive");
    return mp;
  }
  const std::size_t x = low.find('x');
  if (x == std::string::npos) throw std::runtime_error("refmod: " + std::string(flag) + " size must be <float>mp or WxH");
  const int w = parse::number<int>(flag, spec, std::string_view(low).substr(0, x));
  const int h = parse::number<int>(flag, spec, std::string_view(low).substr(x + 1));
  if (w <= 0 || h <= 0) throw std::runtime_error("refmod: " + std::string(flag) + " WxH must be positive");
  return double(w) * double(h) / (1024.0 * 1024.0);
}

Source parse_ref_arg(std::string_view spec) {
  const std::size_t sep = spec.find_last_of("/\\"), base = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t colon = spec.find(':', base);
  const std::string_view path_sv = (colon == std::string_view::npos) ? spec : spec.substr(0, colon);
  const std::string_view size_sv = (colon == std::string_view::npos) ? std::string_view{} : spec.substr(colon + 1);
  if (path_sv.empty()) throw std::runtime_error("refmod: --ref path is empty");
  const fs::path p(path_sv);
  const std::string ext = parse::ascii_lower(p.extension().string());
  auto has_ext = [&](std::initializer_list<std::string_view> xs) {
    return std::find(xs.begin(), xs.end(), ext) != xs.end();
  };
  Kind kind = Kind::image;
  if (has_ext({".png", ".jpg", ".jpeg", ".webp", ".bmp"})) kind = Kind::image;
  else if (has_ext({".mp4", ".mov", ".mkv", ".webm", ".avi"})) kind = Kind::video;
  else if (has_ext({".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"})) kind = Kind::audio;
  else throw std::runtime_error("refmod: unsupported --ref extension '" + ext + "'");
  double mp = 0.0;
  if (!size_sv.empty()) {
    if (kind == Kind::audio) throw std::runtime_error("refmod: audio --ref does not take a size");
    mp = parse_size_mp("--ref", spec, size_sv);
  }
  return {kind, p, mp};
}

Item encode_source(const Source& src, const model::Options& opts, const BuildConfig& cfg,
                   const engine::Picture* mask_pic, engine::Codecs& codecs, Arena& arena, cudaStream_t stream) {
  Item item;
  item.kind = src.kind, item.name = src.path.stem().string(), item.mode = "encode";
  item.description = cfg.description, item.retention = std::clamp(cfg.retention, 0.0f, 1.0f);
  item.concept_type = cfg.concept_type.empty() ? (src.kind == Kind::audio ? "voice" : "generic") : cfg.concept_type;
  if (src.kind == Kind::image) {
    const engine::Picture pic = engine::read_picture(src.path);
    const h3_picture view{pic.rgb.data(), pic.width, pic.height, src.megapixels};
    h3_inputs in{};
    in.sheet = view.rgb, in.sheet_width = view.width, in.sheet_height = view.height;
    in.sheets = &view, in.sheet_count = 1, in.frames = 1;
    engine::Sheet encoded = codecs.encode_sheets(in, engine::geometry(in, opts.pack), arena, stream).at(0);
    item.t = 1, item.h = encoded.h, item.w = encoded.w, item.latent = std::move(encoded.latent), item.source = "image";
  } else if (src.kind == Kind::video) {
    const engine::Clip clip =
        engine::read_clip(src.path, cfg.max_frames <= 0 ? 0 : engine::round_up_frames(cfg.max_frames));
    const h3_video vid{clip.frames.data(), clip.count, clip.width, clip.height, 24.f, src.megapixels, nullptr, 0, 0, 0};
    h3_inputs in{};
    in.guides = &vid, in.guide_count = 1, in.frames = cfg.max_frames;
    engine::Guide encoded = codecs.encode_guides(in, engine::geometry(in, opts.pack), arena, stream).at(0);
    item.t = encoded.t, item.h = encoded.h, item.w = encoded.w, item.latent = std::move(encoded.latent), item.source = "video";
  } else {
    const engine::Pcm pcm = engine::read_pcm(src.path);
    const int use_samples = std::min(pcm.count, std::max(1, int(std::llround(cfg.max_seconds * double(pcm.rate)))));
    auto [latent, steps] = codecs.encode_audio_ref(pcm.samples.data(), use_samples, 2, pcm.rate, arena, stream);
    item.t = steps, item.sample_rate = k_default_sample_rate, item.latent = std::move(latent);
    item.source = "audio", item.source_shape = std::to_string(item.t);
    return item;
  }
  item.source_shape = std::to_string(item.t) + "x" + std::to_string(item.h) + "x" + std::to_string(item.w);
  if (mask_pic) apply_mask(item, mask_pic->rgb, mask_pic->width, mask_pic->height);
  return item;
}

void build_bundle(std::span<const std::string_view> option_pairs, std::span<const Source> sources,
                  std::string_view out_spec, const BuildConfig& cfg) {
  if (sources.empty()) throw std::runtime_error("refmod: at least one --ref input is required");
  if (sources.size() > k_max_bundle_members)
    throw std::runtime_error("refmod: at most 256 --ref inputs are supported per bundle");
  const auto t0 = Clock::now();
  model::Options opts = model::parse(option_pairs);
  engine::apply_env_defaults(opts);
  const fs::path explicit_models = opts.has_explicit_models ? opts.models : fs::path{};
  model::resolve_vae_paths(opts, parse::model_search_roots(explicit_models), false);

  const fs::path out_path = resolve_save_path(out_spec, parse::writable_models_dir(explicit_models));
  bool need_video = false, need_audio = false;
  for (const Source& src : sources) {
    engine::check_file(src.path, "ref");
    (src.kind == Kind::audio ? need_audio : need_video) = true;
  }
  std::optional<engine::Picture> mask_pic;
  if (!cfg.mask.empty()) {
    engine::check_file(cfg.mask, "mask");
    mask_pic = engine::read_picture(cfg.mask);
  }

  require_free_vram(opts.device);
  verify_device_select(cudaSetDevice(opts.device), opts.device, "cudaSetDevice", __FILE__, __LINE__);
  gpu::Stream stream = gpu::Stream::create(false);

  engine::Codecs codecs(model::make_codec_paths(opts, true));
  codecs.check_required(need_video, false, false, need_audio);

  Arena arena;
  std::vector<Item> items;
  items.reserve(sources.size());
  int total_tokens = 0;
  for (const Source& src : sources) {
    Item item = encode_source(src, opts, cfg, mask_pic ? &*mask_pic : nullptr, codecs, arena, stream);
    if (sources.size() == 1 && !cfg.name.empty()) item.name = cfg.name;
    total_tokens += item.token_count();
    items.push_back(std::move(item));
  }
  gpu::sync_download(stream);

  const std::string bundle_name = cfg.name.empty() ? out_path.stem().string() : cfg.name;
  save(out_path, items, bundle_name, cfg.dtype);
  const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  const int fmt = items.size() == 1 ? 4 : 5;
  log("refmod", std::format("saved {} format=v{} items={} tokens={} dtype={} ms={:.1f}",
                            out_path.string(), fmt, items.size(), total_tokens, dtype_name(cfg.dtype), elapsed_ms));
  std::printf("saved %s (v%d, %zu item%s, %d tokens, %.1f ms)\n", out_path.string().c_str(),
              fmt, items.size(), items.size() == 1 ? "" : "s", total_tokens, elapsed_ms);
}

}

int run_cli(int argc, char** argv) {
  std::vector<Source> sources;
  std::string output;
  BuildConfig cfg;
  std::vector<std::string> opt_storage;

  int i = (argc > 0 && std::string_view(argv[0]) == "refmod") ? 1 : 0;
  auto need = [&](std::string_view flag, const std::optional<std::string>& eq) -> std::string {
    if (eq) return *eq;
    if (i >= argc) throw std::runtime_error("refmod: --" + std::string(flag) + " requires a value");
    return argv[i++];
  };
  while (i < argc) {
    const std::string_view raw = argv[i++];
    std::string key;
    std::optional<std::string> eq;
    if (raw == "-o") key = "output";
    else if (raw.starts_with("--")) {
      const std::string_view body = raw.substr(2);
      const std::size_t pos = body.find('=');
      key = std::string(body.substr(0, pos));
      if (pos != std::string_view::npos) eq = std::string(body.substr(pos + 1));
    } else {
      throw std::runtime_error("refmod: unexpected argument '" + std::string(raw) + "'");
    }
    if (key == "ref") sources.push_back(parse_ref_arg(need(key, eq)));
    else if (key == "output") output = need(key, eq);
    else if (key == "name") cfg.name = need(key, eq);
    else if (key == "concept" || key == "concept-type") cfg.concept_type = need(key, eq);
    else if (key == "description") cfg.description = need(key, eq);
    else if (key == "mask") cfg.mask = need(key, eq);
    else if (key == "retention") {
      const std::string val = need(key, eq);
      if (const auto preset = parse_retention_preset(val)) cfg.retention = *preset;
      else if (cfg.retention = parse::number<float>("--retention", val, val);
               !(cfg.retention >= 0.f && cfg.retention <= 1.f))
        throw std::runtime_error("refmod: --retention must be in [0, 1]");
    } else if (key == "max-seconds") {
      const std::string val = need(key, eq);
      cfg.max_seconds = parse::positive<double>("--max-seconds", val, val);
    } else if (key == "frames") {
      const std::string val = need(key, eq);
      cfg.max_frames = parse::number<int>("--frames", val, val);
      if (cfg.max_frames < 0) throw std::runtime_error("refmod: --frames must be 0 or more");
    } else if (key == "dtype") {
      static constexpr std::pair<std::string_view, Dtype> k_dtypes[] = {
          {"f32", Dtype::f32}, {"fp32", Dtype::f32}, {"f16", Dtype::f16}, {"fp16", Dtype::f16}, {"bf16", Dtype::bf16},
      };
      const std::string val = need(key, eq);
      cfg.dtype = parse::named("--dtype", val, k_dtypes, parse::ascii_lower(val));
    } else if (key == "size") {
      const std::string val = need(key, eq);
      opt_storage.push_back("megapixels=" + std::to_string(parse_size_mp("--size", val, val)));
    } else {
      const std::string val = eq ? *eq : (i < argc && !std::string_view(argv[i]).starts_with("-") ? argv[i++] : "");
      opt_storage.push_back(val.empty() ? key : (key + "=" + val));
    }
  }
  if (sources.empty()) throw std::runtime_error("refmod: at least one --ref <path> is required");
  if (output.empty()) throw std::runtime_error("refmod: -o <name|path> is missing");

  std::vector<std::string_view> views(opt_storage.begin(), opt_storage.end());
  build_bundle(views, sources, output, cfg);
  return 0;
}

}
