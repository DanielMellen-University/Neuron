#include "neuron/model.hpp"
#include "neuron/kernels.hpp"
#include "neuron/quant.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace neuron {
namespace {
[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("model: " + message); }
std::size_t dimension(const Gguf& file, const std::string& key) {
  const auto n = file.at(key).uint();
  if (n == 0 || n > 1048576) fail("invalid dimension: " + key);
  return static_cast<std::size_t>(n);
}
float positive_float(const Gguf& file, const std::string& key, float fallback) {
  const auto* v = file.find(key);
  const auto result = v ? static_cast<float>(v->number()) : fallback;
  if (!std::isfinite(result) || result <= 0) fail("invalid parameter: " + key);
  return result;
}
void add_bias(std::span<float> output, std::span<const float> bias) {
  for (std::size_t i = 0; i < bias.size(); ++i) output[i] += bias[i];
}
void layernorm(std::span<const float> input, std::span<const float> gain,
               std::span<const float> bias, std::span<float> output, float epsilon) {
  const auto width = static_cast<float>(input.size());
  const float mean = std::accumulate(input.begin(), input.end(), 0.0f) / width;
  float squared = 0.0f;
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = input[i] - mean;
    squared += output[i] * output[i];
  }
  const float stddev = std::sqrt(squared / width + epsilon);
  for (std::size_t i = 0; i < input.size(); ++i) output[i] = (output[i] / stddev) * gain[i] + bias[i];
}
float gelu(float value) {
  const float gate = std::tanh(0.7978846f * value * (1.0f + 0.044715f * value * value));
  return gate == -1.0f ? 0.0f : value * (0.5f * (1.0f + gate));
}
}  // namespace
void Model::Weight::multiply(std::span<const float> input, std::span<float> output,
                             std::size_t rows, std::size_t cols) const {
  if (blocks.empty()) kernels::matmul(data, input, output, rows, cols);
  else kernels::matmul_quantized(blocks, type, input, output, rows, cols);
}
void Model::Weight::row(std::size_t index, std::span<float> output) const {
  if (blocks.empty()) std::copy_n(data.begin() + static_cast<std::ptrdiff_t>(index * output.size()), output.size(), output.begin());
  else {
    const auto bytes = output.size() / quant_block_elements(type) * quant_block_bytes(type);
    dequantize(blocks.subspan(index * bytes, bytes), type, output);
  }
}
Model::Weight Model::load(const std::string& name, std::initializer_list<std::uint64_t> dimensions) {
  const auto& t = file_.tensor(name);
  if (t.dimensions != std::vector<std::uint64_t>(dimensions)) fail("wrong shape for " + name);
  if (synapse_ && t.type != 0) fail("Synapse tensors must be F32: " + name);
  const auto bytes = file_.tensor_data(t);
  Weight result;
  result.type = t.type;
  if (t.type > 1 && dimensions.size() == 2) result.blocks = bytes;
  else if (t.type == 0 && reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(float) == 0) {
    result.data = {reinterpret_cast<const float*>(bytes.data()), t.bytes / sizeof(float)};
  } else {
    result.converted = file_.tensor_f32(name);
    result.data = result.converted;
  }
  return result;
}
Model::Model(const std::string& path, std::size_t context_override) : file_(path) {
  const auto architecture = file_.at("general.architecture").string();
  synapse_ = architecture == "synapse";
  if (!synapse_ && architecture != "llama" && architecture != "qwen2") fail("unsupported architecture: " + architecture);
  if (synapse_ && file_.at("synapse.version").uint() != 1) fail("unsupported Synapse format version");
  const auto key = architecture + ".";
  if (const auto* scaling = file_.find(key + "rope.scaling.type"))
    if (scaling->string() != "none") fail("RoPE scaling is not supported");
  auto& c = config_;
  c.rope_neox = architecture == "qwen2";
  c.width = dimension(file_, key + "embedding_length");
  c.hidden = dimension(file_, key + "feed_forward_length");
  c.layers = dimension(file_, key + "block_count");
  c.heads = dimension(file_, key + "attention.head_count");
  c.kv_heads = !synapse_ && file_.find(key + "attention.head_count_kv")
      ? dimension(file_, key + "attention.head_count_kv") : c.heads;
  if (c.width % c.heads != 0 || c.heads % c.kv_heads != 0) fail("incompatible attention head counts");
  c.head_size = c.width / c.heads;
  c.context = dimension(file_, key + "context_length");
  if (context_override > 1048576) fail("context override exceeds resource limit");
  c.vocabulary = file_.at("tokenizer.ggml.tokens").array().size();
  if (c.vocabulary == 0 || c.vocabulary > static_cast<std::size_t>(INT32_MAX)) fail("invalid vocabulary size");
  if (synapse_) {
    if (c.vocabulary != 256 || file_.at("tokenizer.ggml.model").string() != "synapse-byte")
      fail("Synapse requires a 256-token byte vocabulary");
    if (context_override > c.context) fail("context override exceeds learned positions");
    layer_norm_epsilon_ = positive_float(file_, key + "attention.layer_norm_epsilon", 1e-5f);
    positions_ = load("position_embd.weight", {c.width, c.context});
    output_norm_bias_ = load("output_norm.bias", {c.width});
  } else {
    c.rotary_dims = file_.find(key + "rope.dimension_count") ? dimension(file_, key + "rope.dimension_count") : c.head_size;
    if (c.rotary_dims > c.head_size || c.rotary_dims % 2 != 0) fail("invalid RoPE dimension count");
    c.rms_epsilon = positive_float(file_, key + "attention.layer_norm_rms_epsilon", 1e-5f);
    c.rope_base = positive_float(file_, key + "rope.freq_base", 10000);
  }
  if (context_override != 0) c.context = context_override;
  const auto kv_width = c.kv_heads * c.head_size;
  embedding_ = load("token_embd.weight", {c.width, c.vocabulary});
  output_norm_ = load("output_norm.weight", {c.width});
  const bool tied = std::none_of(file_.tensors().begin(), file_.tensors().end(), [](const auto& t) { return t.name == "output.weight"; });
  if (tied) { output_.data = embedding_.data; output_.blocks = embedding_.blocks; output_.type = embedding_.type; }
  else output_ = load("output.weight", {c.width, c.vocabulary});
  for (std::size_t i = 0; i < c.layers; ++i) {
    const auto prefix = "blk." + std::to_string(i) + ".";
    Layer l;
    l.attn_norm = load(prefix + "attn_norm.weight", {c.width});
    l.q = load(prefix + "attn_q.weight", {c.width, c.width});
    l.k = load(prefix + "attn_k.weight", {c.width, kv_width});
    l.v = load(prefix + "attn_v.weight", {c.width, kv_width});
    if (architecture == "qwen2" || synapse_) {
      l.q_bias = load(prefix + "attn_q.bias", {c.width});
      l.k_bias = load(prefix + "attn_k.bias", {kv_width});
      l.v_bias = load(prefix + "attn_v.bias", {kv_width});
    }
    l.attn_output = load(prefix + "attn_output.weight", {c.width, c.width});
    l.ffn_norm = load(prefix + "ffn_norm.weight", {c.width});
    if (synapse_) {
      l.attn_norm_bias = load(prefix + "attn_norm.bias", {c.width});
      l.attn_output_bias = load(prefix + "attn_output.bias", {c.width});
      l.ffn_norm_bias = load(prefix + "ffn_norm.bias", {c.width});
      l.up_bias = load(prefix + "ffn_up.bias", {c.hidden});
      l.down_bias = load(prefix + "ffn_down.bias", {c.width});
    } else {
      l.gate = load(prefix + "ffn_gate.weight", {c.width, c.hidden});
    }
    l.up = load(prefix + "ffn_up.weight", {c.width, c.hidden});
    l.down = load(prefix + "ffn_down.weight", {c.hidden, c.width});
    layers_.push_back(std::move(l));
  }
  x_.resize(c.width); normalized_.resize(c.width); q_.resize(c.width);
  k_.resize(kv_width); v_.resize(kv_width); attention_.resize(c.width); projected_.resize(c.width);
  gate_.resize(c.hidden); up_.resize(c.hidden); scores_.resize(c.context); logits_.resize(c.vocabulary);
  rope_cos_.resize(c.rotary_dims / 2); rope_sin_.resize(c.rotary_dims / 2);
  // Reserve a small context page, retaining bounded startup memory even for
  // large context overrides. Later cache growth is occasional, not per token.
  for (auto& l : layers_) {
    l.keys.reserve(std::min(c.context, std::size_t{256}) * kv_width);
    l.values.reserve(std::min(c.context, std::size_t{256}) * kv_width);
  }
}
void Model::reset() {
  position_ = 0;
  for (auto& l : layers_) { l.keys.clear(); l.values.clear(); }
}
std::vector<float> Model::step(std::int32_t token, bool output) {
  const auto result = step_view(token, output);
  return {result.begin(), result.end()};
}
std::span<const float> Model::step_view(std::int32_t token, bool output) {
  const auto& c = config_;
  if (token < 0 || static_cast<std::size_t>(token) >= c.vocabulary) fail("token id out of range");
  if (position_ >= c.context) fail("context limit exceeded (" + std::to_string(c.context) + " tokens)");
  const auto kv_width = c.kv_heads * c.head_size;
  auto& x = x_; auto& normalized = normalized_; auto& q = q_; auto& k = k_; auto& v = v_;
  auto& attention = attention_; auto& projected = projected_; auto& gate = gate_; auto& up = up_;
  auto scores = std::span(scores_).first(position_ + 1);
  embedding_.row(static_cast<std::size_t>(token), x);
  if (synapse_) {
    positions_.row(position_, projected);
    add_bias(x, projected);
  } else {
    const float theta_step = std::pow(c.rope_base, -2.0f / static_cast<float>(c.rotary_dims));
    float theta = static_cast<float>(position_);
    for (std::size_t i = 0; i < c.rotary_dims / 2; ++i) {
      rope_cos_[i] = std::cos(theta); rope_sin_[i] = std::sin(theta); theta *= theta_step;
    }
  }
  auto rotate = [&](std::span<float> values) {
    for (std::size_t h = 0; h < values.size(); h += c.head_size) {
      for (std::size_t i = 0; i < c.rotary_dims / 2; ++i) {
        const auto a = h + (c.rope_neox ? i : i * 2);
        const auto b = c.rope_neox ? a + c.rotary_dims / 2 : a + 1;
        const float first = values[a], second = values[b];
        values[a] = first * rope_cos_[i] - second * rope_sin_[i];
        values[b] = first * rope_sin_[i] + second * rope_cos_[i];
      }
    }
  };
  const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_size));
  auto normalize = [&](const Weight& gain, const Weight& bias) {
    if (synapse_) layernorm(x, gain.data, bias.data, normalized, layer_norm_epsilon_);
    else scalar::rmsnorm(x, gain.data, normalized, c.rms_epsilon);
  };
  for (auto& l : layers_) {
    normalize(l.attn_norm, l.attn_norm_bias);
    l.q.multiply(normalized, q, c.width, c.width);
    l.k.multiply(normalized, k, kv_width, c.width);
    l.v.multiply(normalized, v, kv_width, c.width);
    add_bias(q, l.q_bias.data);
    add_bias(k, l.k_bias.data);
    add_bias(v, l.v_bias.data);
    if (!synapse_) { rotate(q); rotate(k); }
    l.keys.insert(l.keys.end(), k.begin(), k.end()); l.values.insert(l.values.end(), v.begin(), v.end());
    for (std::size_t h = 0; h < c.heads; ++h) {
      const auto group = h / (c.heads / c.kv_heads);
      for (std::size_t t = 0; t <= position_; ++t) {
        const double dot = kernels::dot(std::span(q).subspan(h * c.head_size, c.head_size),
            std::span(l.keys).subspan(t * kv_width + group * c.head_size, c.head_size));
        scores[t] = static_cast<float>(dot) * scale;
      }
      scalar::softmax(scores);
      for (std::size_t d = 0; d < c.head_size; ++d) {
        double sum = 0;
        for (std::size_t t = 0; t <= position_; ++t)
          sum += static_cast<double>(scores[t]) * l.values[t * kv_width + group * c.head_size + d];
        attention[h * c.head_size + d] = static_cast<float>(sum);
      }
    }
    l.attn_output.multiply(attention, projected, c.width, c.width);
    add_bias(projected, l.attn_output_bias.data);
    add_bias(x, projected);
    normalize(l.ffn_norm, l.ffn_norm_bias);
    l.up.multiply(normalized, up, c.hidden, c.width);
    if (synapse_) {
      add_bias(up, l.up_bias.data);
      std::transform(up.begin(), up.end(), up.begin(), gelu);
      l.down.multiply(up, projected, c.width, c.hidden);
      add_bias(projected, l.down_bias.data);
    } else {
      l.gate.multiply(normalized, gate, c.hidden, c.width);
      for (std::size_t d = 0; d < c.hidden; ++d) gate[d] = (gate[d] / (1.0f + std::exp(-gate[d]))) * up[d];
      l.down.multiply(gate, projected, c.width, c.hidden);
    }
    add_bias(x, projected);
  }
  ++position_;
  if (!output) return {};
  normalize(output_norm_, output_norm_bias_);
  output_.multiply(normalized, logits_, c.vocabulary, c.width);
  return logits_;
}
std::vector<float> Model::forward(std::span<const std::int32_t> tokens) {
  const auto result = forward_view(tokens);
  return {result.begin(), result.end()};
}
std::span<const float> Model::forward_view(std::span<const std::int32_t> tokens) {
  if (tokens.empty()) fail("cannot evaluate an empty token sequence");
  if (tokens.size() > config_.context) fail("prompt exceeds context limit");
  for (auto token : tokens)
    if (token < 0 || static_cast<std::size_t>(token) >= config_.vocabulary) fail("token id out of range");
  reset();
  std::span<const float> result;
  for (std::size_t i = 0; i < tokens.size(); ++i) result = step_view(tokens[i], i + 1 == tokens.size());
  return result;
}
}  // namespace neuron
