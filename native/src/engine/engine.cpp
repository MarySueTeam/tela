#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/duty.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {
namespace {

namespace fs = std::filesystem;

std::string short_gpu_name(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

bool device_has_fp4(int device) noexcept {
  cudaDeviceProp prop{};
  return cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
         (prop.major * 10 + prop.minor == 120 || prop.major * 10 + prop.minor == 121);
}

Options parse_with_auto_preset(const char* const* pairs, int count, const Options& base, bool allow_auto_preset) {
  if (count < 0 || (count > 0 && !pairs))
    throw std::runtime_error("options: a negative count or a missing list");
  int scan_from = 0;
  bool has_reset = false;
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    const std::string_view p(pairs[i]);
    if (p.substr(0, p.find('=')) == "reset") {
      has_reset = true;
      scan_from = i + 1;
    }
  }
  bool has_preset_or_ckpt = (!has_reset && !base.checkpoint.empty());
  for (int i = scan_from; !has_preset_or_ckpt && i < count; ++i) {
    const std::string_view p(pairs[i]), k = p.substr(0, p.find('='));
    if (k == "preset" || k == "checkpoint") has_preset_or_ckpt = true;
  }
  std::string auto_preset;
  if (allow_auto_preset && !has_preset_or_ckpt) {
    if (const fs::path p = find_default_preset(os::executable_dir()); !p.empty())
      auto_preset = "preset=" + p.string();
  }
  std::vector<std::string_view> view;
  view.reserve(std::size_t(count) + 1);
  for (int i = 0; i < count; ++i) {
    if (i == scan_from && !auto_preset.empty()) view.emplace_back(auto_preset);
    view.emplace_back(pairs[i]);
  }
  if (scan_from == count && !auto_preset.empty()) view.emplace_back(auto_preset);
  Options parsed = parse(view, base);
  apply_env_defaults(parsed);
  return parsed;
}

fs::path resolve_checkpoint(const Options& opts, const Family* prefer_family) {
  const auto roots = parse::model_search_roots(opts.has_explicit_models ? opts.models : fs::path{});
  if (!opts.checkpoint.empty()) {
    return parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "checkpoint");
  }
  const bool fp4 = device_has_fp4(opts.device);
  if (prefer_family && prefer_family->find_default_ckpt) {
    if (const fs::path p = prefer_family->find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  for (const Family& f : families()) {
    if (&f == prefer_family || !f.find_default_ckpt) continue;
    if (const fs::path p = f.find_default_ckpt(roots, fp4); !p.empty()) return p;
  }
  throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
}

void recreate_stream_on_device(h3_engine& e, int to_device) {
  if (e.stream) {
    (void)cudaSetDevice(e.options.device);
    (void)cudaStreamDestroy(e.stream);
    e.stream = nullptr;
  }
  require_free_vram(to_device);
  verify_device_select(cudaSetDevice(to_device), to_device, "cudaSetDevice", __FILE__, __LINE__);
  e.gpu_name = short_gpu_name(to_device);
  CUDA_CHECK(cudaStreamCreate(&e.stream));
}

void populate_outputs(const RenderResult& r, h3_outputs& out) noexcept {
  out = {};
  out.frames = r.frames.empty() ? nullptr : r.frames.data();
  out.frame_count = r.frame_count;
  out.width = r.width;
  out.height = r.height;
  out.audio = r.audio.empty() ? nullptr : r.audio.data();
  out.audio_samples = int(r.audio.size() / 2);
  out.audio_rate = r.audio_rate;
  out.latent = r.latent.empty() ? nullptr : r.latent.data();
  out.latent_floats = r.latent.size();
  out.is_cache_hit = r.is_cache_hit;
  out.encode_ms = r.encode_ms;
  out.pack_ms = r.pack_ms;
  out.sample_ms = r.sample_ms;
  out.decode_ms = r.decode_ms;
  out.restore_ms = r.restore_ms;
  out.step_ms = r.step_ms.empty() ? nullptr : r.step_ms.data();
  out.steps = int(r.step_ms.size());
  out.peak_bytes = r.peak_bytes;
}

void set_baseline_spec(h3_engine& e) {
  if (!e.pipeline) {
    e.last_spec = {};
    return;
  }
  const ModelSpec ms = e.pipeline->spec();
  e.last_spec = {ms.default_fps, ms.latent_channels, 0, 0, 0, ms.family ? ms.family : ""};
}

}

std::span<const Family> families() { return detail::builtin_families(); }

const Family* probe_family(const Safetensors& ckpt) {
  for (const Family& f : families()) {
    if (f.probe && f.probe(ckpt).has_value()) return &f;
  }
  return nullptr;
}

std::optional<ProbedModel> probe_model(const fs::path& path) {
  if (path.empty()) return std::nullopt;
  try {
    const Safetensors st(path);
    for (const Family& f : families()) {
      if (!f.probe) continue;
      if (std::optional<ModelSpec> spec = f.probe(st)) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, static_cast<std::uint64_t>(st.total_bytes())};
      }
    }
    return std::nullopt;
  } catch (...) {
    return std::nullopt;
  }
}

const Family* probe_family_path(const fs::path& path) {
  const auto probed = probe_model(path);
  return probed ? probed->family : nullptr;
}

RenderMeta render_meta(const h3_engine* e) {
  if (!e) return {};
  return e->last_meta;
}

fs::path resolved_checkpoint(const h3_engine* e) {
  return e ? e->options.checkpoint : fs::path{};
}

namespace detail {

h3_engine* open(const char* const* options, int count, h3_progress_fn fn, void* ctx) {
  auto e = std::make_unique<h3_engine>();
  e->progress_fn = fn;
  e->progress_ctx = ctx;

  Options next = parse_with_auto_preset(options, count, {}, true);
  try {
    next.checkpoint = resolve_checkpoint(next, nullptr);
    check_file(next.checkpoint, "checkpoint");
  } catch (...) {
    if (!next.extra.empty() && !families().empty()) {
      std::exception_ptr first_err;
      bool any_valid = false;
      for (const Family& f : families()) {
        if (!f.validate) {
          any_valid = true;
          break;
        }
        try {
          f.validate(next);
          any_valid = true;
          break;
        } catch (...) {
          if (!first_err) first_err = std::current_exception();
        }
      }
      if (!any_valid && first_err) std::rethrow_exception(first_err);
    }
    throw;
  }

  const Family* target = probe_family_path(next.checkpoint);
  if (!target)
    throw std::runtime_error(next.checkpoint.string() + ": unrecognized model checkpoint (no registered family matched)");
  if (target->validate) target->validate(next);

  require_free_vram(next.device);
  verify_device_select(cudaSetDevice(next.device), next.device, "cudaSetDevice", __FILE__, __LINE__);
  e->options.device = next.device;
  e->gpu_name = short_gpu_name(next.device);
  const gpu::Profile profile = pick_profile(gpu::read(next.device), next);
  CUDA_CHECK(cudaStreamCreate(&e->stream));

  auto pipe = target->create();
  try {
    pipe->configure(next, profile, e->stream, fn, ctx);
  } catch (...) {
    if (e->stream) {
      try {
        pipe->free_vram(e->stream);
        gpu::sync_setup(e->stream);
      } catch (...) {}
    }
    throw;
  }

  e->family = target;
  e->pipeline = std::move(pipe);
  e->options = std::move(next);
  e->profile = profile;
  e->last_meta = e->pipeline->meta();
  set_baseline_spec(*e);
  e->is_ready = true;
  return e.release();
}

void set(h3_engine& e, const char* const* options, int count) {
  Options next = parse_with_auto_preset(options, count, e.options, true);
  next.checkpoint = resolve_checkpoint(next, e.family);
  check_file(next.checkpoint, "checkpoint");

  const Family* target = probe_family_path(next.checkpoint);
  if (!target)
    throw std::runtime_error(next.checkpoint.string() + ": unrecognized model checkpoint (no registered family matched)");
  if (target->validate) target->validate(next);

  const bool device_changed = (next.device != e.options.device);
  if (device_changed) require_free_vram(next.device);
  verify_device_select(cudaSetDevice(next.device), next.device, "cudaSetDevice", __FILE__, __LINE__);
  const gpu::Profile profile = pick_profile(gpu::read(next.device), next);

  const bool same_family =
      e.family != nullptr && (target == e.family || std::string_view(target->name) == std::string_view(e.family->name));
  if (same_family && e.pipeline) {
    if (device_changed) {
      verify_device_select(cudaSetDevice(e.options.device), e.options.device, "cudaSetDevice", __FILE__, __LINE__);
      if (e.stream) {
        e.pipeline->free_vram(e.stream);
        gpu::sync_setup(e.stream);
      }
      recreate_stream_on_device(e, next.device);
      e.options.device = next.device;
    }
    try {
      e.pipeline->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
    } catch (...) {
      if (device_changed) e.is_ready = false;
      throw;
    }
    e.options = std::move(next);
    e.profile = profile;
    e.last_meta = e.pipeline->meta();
    set_baseline_spec(e);
    e.is_ready = true;
    return;
  }

  if (e.pipeline) {
    verify_device_select(cudaSetDevice(e.options.device), e.options.device, "cudaSetDevice", __FILE__, __LINE__);
    if (e.stream) {
      e.pipeline->free_vram(e.stream);
      gpu::sync_setup(e.stream);
    }
    e.pipeline.reset();
    e.family = nullptr;
    e.last_result = {};
    e.last_meta = {};
    e.last_spec = {};
    e.is_ready = false;
  }

  if (device_changed || !e.stream) {
    recreate_stream_on_device(e, next.device);
    e.options.device = next.device;
  } else {
    verify_device_select(cudaSetDevice(next.device), next.device, "cudaSetDevice", __FILE__, __LINE__);
  }

  auto next_pipe = target->create();
  try {
    next_pipe->configure(next, profile, e.stream, e.progress_fn, e.progress_ctx);
  } catch (...) {
    if (e.stream) {
      try {
        next_pipe->free_vram(e.stream);
        gpu::sync_setup(e.stream);
      } catch (...) {}
    }
    next_pipe.reset();
    e.pipeline.reset();
    e.family = nullptr;
    e.is_ready = false;
    throw;
  }

  e.pipeline = std::move(next_pipe);
  e.family = target;
  e.options = std::move(next);
  e.profile = profile;
  e.last_meta = e.pipeline->meta();
  set_baseline_spec(e);
  e.is_ready = true;
}

void render(h3_engine& e, const h3_inputs& in, h3_outputs& out) {
  if (!e.is_ready || !e.pipeline)
    throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  CUDA_CHECK(cudaSetDevice(e.options.device));
  out = {};
  perf::state().reset();
  perf::state().gpu_limit = e.options.gpu_limit;
  gpu::DutyScope duty_scope(e.options.gpu_limit);

  e.last_result = e.pipeline->render(in, e.stream, e.progress_fn, e.progress_ctx);
  e.last_meta = e.pipeline->meta();
  const ModelSpec ms = e.pipeline->spec();
  e.last_spec = {
      e.last_result.fps > 0.f ? e.last_result.fps : ms.default_fps,
      e.last_result.latent_c > 0 ? e.last_result.latent_c : ms.latent_channels,
      e.last_result.latent_t,
      e.last_result.latent_h,
      e.last_result.latent_w,
      ms.family ? ms.family : "",
  };
  populate_outputs(e.last_result, out);
}

void free_vram(h3_engine& e) {
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) gpu::sync_setup(e.stream);
  if (e.pipeline) e.pipeline->free_vram(e.stream);
  e.last_result = {};
  if (e.stream) gpu::sync_setup(e.stream);
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path, h3_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path)
    throw std::runtime_error("h3_quantize_checkpoint: out_path must not be empty");
  Options opts = parse_with_auto_preset(options, count, {}, false);
  opts.checkpoint = resolve_checkpoint(opts, nullptr);
  check_file(opts.checkpoint, "checkpoint");

  require_free_vram(opts.device);
  verify_device_select(cudaSetDevice(opts.device), opts.device, "cudaSetDevice", __FILE__, __LINE__);
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  struct StreamGuard {
    cudaStream_t s = nullptr;
    ~StreamGuard() {
      if (s) (void)cudaStreamDestroy(s);
    }
  } guard{stream};

  if (try_quantize_encoder(opts, fs::path(out_path), stream, fn, ctx)) {
    gpu::sync_download(stream);
    return;
  }

  const Family* target = probe_family_path(opts.checkpoint);
  if (!target || !target->quantize)
    throw std::runtime_error(opts.checkpoint.string() + ": checkpoint family does not support quantize");
  target->quantize(opts, fs::path(out_path), stream, fn, ctx);
  gpu::sync_download(stream);
}

}
}
