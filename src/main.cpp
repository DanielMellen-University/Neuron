#include <algorithm>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

#include "neuron/model.hpp"
#include "neuron/inspect.hpp"
#include "neuron/kernels.hpp"
#include "neuron/perplexity.hpp"
#include "neuron/chat.hpp"
#include "neuron/completion.hpp"
#include "neuron/sampling.hpp"
#include "neuron/server.hpp"
#include "neuron/stop.hpp"
#include "neuron/tokenizer.hpp"
#include "neuron/version.hpp"
#include "json.hpp"

namespace {
volatile std::sig_atomic_t server_stopped = 0;
extern "C" void stop_server(int) { server_stopped = 1; }
void print_usage() {
  std::printf(
      "usage: neuron [--version] [--help]\n"
      "       neuron run -m MODEL -p PROMPT [-n 128] --greedy [--json] [--ctx-size N]\n"
      "       neuron run -m MODEL -p PROMPT --temp T [--top-k K] [--top-p P] [--min-p P] [--seed N]\n"
      "       neuron run ... [--stop TEXT]...\n"
      "       neuron tokenize -m MODEL -p PROMPT [--no-add-special] [--no-parse-special] [--pieces]\n"
      "       neuron detokenize -m MODEL -p IDS\n"
      "       neuron logits -m MODEL -p PROMPT --output FILE [--ctx-size N]\n"
      "\n"
      "       neuron run -m MODEL --chat -p PROMPT [--system TEXT] -n N --greedy\n"
      "       neuron tokenize|template -m MODEL --chat [--message ROLE TEXT]... [-p TEXT]\n"
      "\n"
      "       neuron perplexity -m MODEL --prompt-file FILE --ctx-size N [--chunks N]\n"
      "       neuron chat -m MODEL [-n 128] [--system TEXT] [--ctx-size N] [sampling flags] [--stop TEXT]...\n"
      "       neuron inspect -m MODEL [--no-tensors] [--array-items N] [--json] [--key KEY]\n"
      "       neuron serve -m MODEL [--host 127.0.0.1] [--port 8080] [--ctx-size N] [-n 128] [sampling flags]\n"
      "\nDense Llama and Qwen2 GGUF models with F32/F16/Q8_0/Q4_0/Q4_K/Q6_K weights.\n"
      "Synapse GGUF models use F32 and default to their learned context length.\n"
      "--prompt-file FILE reads prompt bytes instead of -p; use - for standard input.\n"
      "--pieces prints one token per line: ID, vocabulary entry and decoded bytes.\n"
      "detokenize decodes IDs separated by commas, spaces or brackets (tokenize output works).\n"
      "--chat applies Qwen2.5 ChatML; repeated --message flags supply history.\n"
      "--system replaces the default system text; -p adds a final user message.\n"
      "--recompute checks generation by evaluating the full sequence at every step.\n"
      "--teacher-tokens FILE replays whitespace-separated IDs while recording argmax.\n"
      "--json emits prompt/generated token IDs and timings. logits writes raw F32.\n"
      "--temp 0 is the same as --greedy. Above 0, --top-k (0 = off), --top-p and --min-p\n"
      "filter the scaled distribution. --seed makes sampling repeatable (default: random).\n"
      "--repeat-penalty X (default 1, off) and --repeat-last-n N (default 64) discourage repeats.\n"
      "--stop TEXT ends generation before TEXT; repeat it for more stop strings.\n"
      "--threads N sets total matmul threads (default NEURON_THREADS or 1).\n"
      "--isa auto|scalar|avx2|avx512|vnni overrides NEURON_ISA.\n"
      "--ctx-size defaults to 2048 for Llama and Qwen2.\n");
}
std::size_t count(std::string_view text) {
  std::size_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value == 0)
    throw std::invalid_argument("expected a positive integer");
  return value;
}
std::uint64_t whole(std::string_view text) {
  std::uint64_t value = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
    throw std::invalid_argument("expected a non-negative integer");
  return value;
}
float real(const std::string& text, const char* name) {
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value))
    throw std::invalid_argument(std::string(name) + " expects a number");
  return static_cast<float>(value);
}
// Reads every byte of a prompt file, or of standard input for "-".
std::string read_prompt(const std::string& path) {
  std::ostringstream text;
  if (path == "-") {
    if (std::cin.peek() != std::char_traits<char>::eof()) text << std::cin.rdbuf();
    if (std::cin.bad()) throw std::invalid_argument("cannot read prompt from standard input");
    return text.str();
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::invalid_argument("cannot read prompt file: " + path);
  if (stream.peek() != std::char_traits<char>::eof()) text << stream.rdbuf();
  if (stream.bad()) throw std::invalid_argument("cannot read prompt file: " + path);
  return text.str();
}
// Token IDs separated by commas, whitespace or brackets, as tokenize prints them.
std::vector<std::int32_t> parse_ids(std::string_view text, std::size_t vocabulary) {
  std::vector<std::int32_t> out;
  std::size_t i = 0;
  while (i < text.size()) {
    if (std::string_view(" \t\r\n,[]").find(text[i]) != std::string_view::npos) { ++i; continue; }
    std::size_t end = i;
    while (end < text.size() && std::string_view(" \t\r\n,[]").find(text[end]) == std::string_view::npos) ++end;
    const auto word = text.substr(i, end - i);
    std::uint64_t id = 0;
    const auto parsed = std::from_chars(word.data(), word.data() + word.size(), id);
    if (parsed.ec != std::errc{} || parsed.ptr != word.data() + word.size())
      throw std::invalid_argument("not a token ID: " + std::string(word));
    if (id >= vocabulary)
      throw std::invalid_argument("token ID " + std::string(word) + " is outside the vocabulary of " + std::to_string(vocabulary));
    out.push_back(static_cast<std::int32_t>(id));
    i = end;
  }
  return out;
}
void ids(const std::vector<std::int32_t>& values) {
  std::printf("[");
  for (std::size_t i = 0; i < values.size(); ++i) std::printf("%s%d", i == 0 ? "" : ",", values[i]);
  std::printf("]");
}
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
int execute(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::printf("neuron %s (%s; selected %s; threads %zu)\n", neuron::version_string().data(),
        neuron::compiled_isa().data(), neuron::kernels::selected_isa().data(), neuron::kernels::threads()); return 0;
  }
  if (argc == 1 || (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0))) {
    print_usage(); return 0;
  }
  const std::string command = argv[1];
  if (command != "run" && command != "tokenize" && command != "logits" && command != "template" && command != "perplexity" && command != "chat" && command != "serve" && command != "inspect" && command != "detokenize") throw std::invalid_argument("unknown command: " + command);
  std::string path, prompt, output, teacher_file;
  bool has_prompt = false, greedy = false, json = false, add_special = true, parse_special = true;
  bool chat = false, recompute = false, has_system = false, pieces = false, context_given = false;
  neuron::InspectOptions inspect;
  std::string inspect_key;
  std::string system;
  std::vector<neuron::ChatMessage> messages;
  std::size_t predict = 128, context = 2048, chunks = 0;
  std::string host = "127.0.0.1";
  std::size_t port = 8080;
  neuron::SamplingOptions sampling;
  bool has_temperature = false, has_seed = false;
  std::vector<std::string> stops;
  for (int i = 2; i < argc; ++i) {
    const std::string_view option = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(option));
      return argv[++i];
    };
    if (option == "--threads") neuron::kernels::set_threads(count(value()));
    else if (option == "--isa") neuron::kernels::set_isa(value());
    else if (option == "-m") path = value();
    else if (option == "--host" && command == "serve") host = value();
    else if (option == "--port" && command == "serve") { port = count(value()); if (port > 65535) throw std::invalid_argument("port must be in 1..65535"); }
    else if (option == "-p") { prompt = value(); has_prompt = true; }
    else if (option == "--prompt-file") { prompt = read_prompt(value()); has_prompt = true; }
    else if (option == "-n" && (command == "run" || command == "chat" || command == "serve")) predict = count(value());
    else if (option == "--chunks" && command == "perplexity") chunks = count(value());
    else if (option == "--chat" && command != "perplexity") chat = true;
    else if (option == "--system" && command != "perplexity") { system = value(); has_system = true; chat = true; }
    else if (option == "--message" && command != "perplexity") { const auto role = value(); messages.push_back({role, value()}); chat = true; }
    else if (option == "--teacher-tokens" && command == "run") teacher_file = value();
    else if (option == "--recompute" && command == "run") recompute = true;
    else if (option == "--ctx-size" && command != "tokenize" && command != "template") {
      context = count(value());
      context_given = true;
    }
    else if (option == "--output" && command == "logits") output = value();
    else if (option == "--greedy" && command == "run") greedy = true;
    else if (option == "--temp" && (command == "run" || command == "chat" || command == "serve")) { sampling.temperature = real(value(), "--temp"); has_temperature = true; }
    else if (option == "--top-k" && (command == "run" || command == "chat" || command == "serve")) sampling.top_k = static_cast<std::size_t>(whole(value()));
    else if (option == "--top-p" && (command == "run" || command == "chat" || command == "serve")) sampling.top_p = real(value(), "--top-p");
    else if (option == "--min-p" && (command == "run" || command == "chat" || command == "serve")) sampling.min_p = real(value(), "--min-p");
    else if (option == "--seed" && (command == "run" || command == "chat" || command == "serve")) { sampling.seed = whole(value()); has_seed = true; }
    else if (option == "--repeat-penalty" && (command == "run" || command == "chat" || command == "serve")) sampling.repeat_penalty = real(value(), "--repeat-penalty");
    else if (option == "--stop" && (command == "run" || command == "chat" || command == "serve")) stops.push_back(value());
    else if (option == "--repeat-last-n" && (command == "run" || command == "chat" || command == "serve")) sampling.repeat_last_n = static_cast<std::size_t>(whole(value()));
    else if (option == "--json" && (command == "run" || command == "inspect")) json = true;
    else if (option == "--array-items" && command == "inspect") {
      const auto items = whole(value());
      if (items > 1000000000) throw std::invalid_argument("--array-items is too large");
      inspect.array_items = static_cast<std::size_t>(items);
    }
    else if (option == "--no-add-special" && command == "tokenize") add_special = false;
    else if (option == "--no-parse-special" && command == "tokenize") parse_special = false;
    else if (option == "--pieces" && command == "tokenize") pieces = true;
    else if (option == "--no-tensors" && command == "inspect") inspect.tensors = false;
    else if (option == "--key" && command == "inspect") inspect_key = value();
    else throw std::invalid_argument("unknown option: " + std::string(option));
  }
  if (greedy && sampling.temperature != 0) throw std::invalid_argument("--greedy conflicts with a nonzero --temp");
  sampling.validate();
  neuron::StopMatcher stop(stops);
  // serve always needs a random start for its per-request seed stream.
  if ((!sampling.greedy() || command == "serve") && !has_seed) sampling.seed = (static_cast<std::uint64_t>(std::random_device{}()) << 32) | std::random_device{}();
  if (command == "inspect") {
    if (path.empty()) throw std::invalid_argument("-m MODEL is required");
    const neuron::Gguf file(path);
    if (!inspect_key.empty() && json) throw std::invalid_argument("use either --key or --json");
    const auto text = !inspect_key.empty() ? neuron::metadata_value(file, inspect_key) :
        json ? neuron::describe_gguf_json(file, inspect) : neuron::describe_gguf(file, inspect);
    std::fwrite(text.data(), 1, text.size(), stdout);
    return 0;
  }
  if (command == "detokenize") {
    if (path.empty() || !has_prompt) throw std::invalid_argument("-m MODEL and token IDs (-p or --prompt-file) are required");
    const neuron::Gguf file(path);
    const neuron::Tokenizer tokenizer(file);
    const auto text = tokenizer.decode(parse_ids(prompt, tokenizer.size()));
    std::fwrite(text.data(), 1, text.size(), stdout);
    return 0;
  }
  if (command == "chat" || command == "serve") {
    if (path.empty()) throw std::invalid_argument("-m MODEL is required");
    neuron::ModelChat backend(path, context);
    if (command == "chat") {
      const neuron::GenerationOptions options{predict, sampling, stops};
      neuron::terminal_chat(backend, options, has_system ? &system : nullptr);
    }
    else {
      neuron::HttpServer server(backend, std::filesystem::path(path).filename().string(), host, static_cast<std::uint16_t>(port));
      server.set_defaults({predict, sampling, stops});
      struct sigaction action{};
      action.sa_handler = stop_server;
      sigemptyset(&action.sa_mask);
      if (sigaction(SIGINT, &action, nullptr) != 0 || sigaction(SIGTERM, &action, nullptr) != 0)
        throw std::runtime_error("cannot install server signal handlers");
      std::printf("Neuron listening on http://%s:%u (model: %s)\n", host.c_str(),
          static_cast<unsigned int>(server.port()), std::filesystem::path(path).filename().c_str());
      std::fflush(stdout);
      server.run([] { return server_stopped != 0; });
    }
    return 0;
  }
  if (path.empty() || (!has_prompt && messages.empty()))
    throw std::invalid_argument("-m MODEL and a prompt (-p or --message) are required");
  if (command == "template" && !chat) throw std::invalid_argument("template requires --chat");
  // Validate and tokenize before loading weights or allocating a model cache.
  neuron::Gguf file(path);
  neuron::Tokenizer tokenizer(file);
  if (chat) {
    if (file.at("general.architecture").string() != "qwen2") throw std::invalid_argument("--chat requires a Qwen2 model");
    if (has_system) {
      if (!messages.empty() && messages.front().role == "system")
        throw std::invalid_argument("use either --system or a leading system message");
      messages.insert(messages.begin(), {"system", system});
    }
    if (has_prompt) messages.push_back({"user", prompt});
    prompt = neuron::qwen2_chat(messages);
  }
  if (command == "template") { std::fwrite(prompt.data(), 1, prompt.size(), stdout); return 0; }
  const auto tokens = tokenizer.encode(prompt, add_special, parse_special);
  if (command == "tokenize" && pieces) {
    for (const auto token : tokens)
      std::printf("%d\t%s\t%s\n", token, neuron::json::quote(tokenizer.text(token)).c_str(), neuron::json::quote(tokenizer.piece(token)).c_str());
    return 0;
  }
  if (command == "tokenize") { ids(tokens); std::printf("\n"); return 0; }
  if (file.at("general.architecture").string() == "synapse") {
    const auto learned = file.at("synapse.context_length").uint();
    if (learned == 0 || learned > 1048576) throw std::invalid_argument("invalid Synapse context length");
    if (context_given && context > learned) throw std::invalid_argument("context override exceeds learned positions");
    if (!context_given) context = static_cast<std::size_t>(learned);
  }
  if (command == "run" && !greedy && !has_temperature) throw std::invalid_argument("run requires --greedy or --temp T");
  if (command == "logits" && output.empty()) throw std::invalid_argument("logits requires --output FILE");
  if (command == "perplexity") {
    neuron::Model model(path, context);
    const auto start = Clock::now();
    const auto result = neuron::perplexity(model, tokens, chunks);
    std::printf("{\"context\":%zu,\"chunks\":%zu,\"scored_tokens\":%zu,\"nll\":%.17g,\"perplexity\":%.17g,\"seconds\":%.9g,\"tokens\":",
                context, result.chunks, result.scored_tokens, result.negative_log_likelihood, result.value(), seconds(start));
    ids(tokens); std::printf("}\n");
    return 0;
  }
  if (tokens.size() > context || (command == "run" && predict > context - tokens.size()))
    throw std::invalid_argument("prompt plus requested generation exceeds context limit; use --ctx-size to override explicitly");
  std::vector<std::int32_t> teacher;
  if (!teacher_file.empty()) {
    std::ifstream stream(teacher_file);
    if (!stream) throw std::invalid_argument("cannot read teacher token file");
    std::string word;
    while (stream >> word) {
      std::int32_t token = 0;
      const auto parsed = std::from_chars(word.data(), word.data() + word.size(), token);
      if (parsed.ec != std::errc{} || parsed.ptr != word.data() + word.size() || token < 0 ||
          static_cast<std::size_t>(token) >= file.at("tokenizer.ggml.tokens").array().size())
        throw std::invalid_argument("teacher token outside vocabulary");
      teacher.push_back(token);
    }
    if (!stream.eof() || teacher.size() != predict || !json || recompute)
      throw std::invalid_argument("teacher tokens require exactly -n IDs, --json and cached generation");
    if (!sampling.greedy() || sampling.repeat_penalty != 1 || !stops.empty())
      throw std::invalid_argument("teacher tokens require plain greedy decoding without --stop");
  }
  neuron::Model model(path, context);
  const auto start = Clock::now(); auto logits = model.forward_view(tokens); const double prompt_seconds = seconds(start);
  if (command == "logits") {
    std::ofstream stream(output, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    if (!stream) throw std::runtime_error("cannot write logits: " + output);
    return 0;
  }
  struct TopTwo { std::int32_t first, second; float gap; };
  std::vector<TopTwo> top2;
  std::vector<std::int32_t> generated, sequence = tokens;
  top2.reserve(predict); generated.reserve(predict); sequence.reserve(context);
  neuron::Sampler sampler(sampling);
  for (const auto token : tokens) sampler.accept(token);
  const auto generation_start = Clock::now();
  for (std::size_t i = 0; i < predict; ++i) {
    const auto best = neuron::argmax(logits);
    const auto next = sampler.sample(logits);
    sampler.accept(next);
    // top2 describes the model's raw logits, whatever the sampler picked.
    std::int32_t second = best;
    for (std::size_t t = 0; t < logits.size(); ++t)
      if (static_cast<std::int32_t>(t) != best && (second == best || logits[t] > logits[static_cast<std::size_t>(second)])) second = static_cast<std::int32_t>(t);
    top2.push_back({best, second, logits[static_cast<std::size_t>(best)] - logits[static_cast<std::size_t>(second)]});
    if (teacher.empty() && tokenizer.is_eog(next)) break;
    generated.push_back(next);
    const auto text = stop.push(tokenizer.piece(next));
    if (!json) { std::fwrite(text.data(), 1, text.size(), stdout); std::fflush(stdout); }
    if (stop.stopped()) break;
    if (i + 1 < predict) {
      if (recompute) { sequence.push_back(next); logits = model.forward_view(sequence); }
      else logits = model.step_view(teacher.empty() ? next : teacher[i]);
    }
  }
  const double generation_seconds = seconds(generation_start);
  if (json) {
    std::printf("{\"isa\":\"%s\",\"threads\":%zu,\"prompt_tokens\":",
        neuron::kernels::selected_isa().data(), neuron::kernels::threads()); ids(tokens); std::printf(",\"generated_tokens\":"); ids(generated);
    std::printf(",\"top2\":[");
    for (std::size_t i = 0; i < top2.size(); ++i)
      std::printf("%s{\"first\":%d,\"second\":%d,\"gap\":%.9g}", i == 0 ? "" : ",", top2[i].first, top2[i].second, static_cast<double>(top2[i].gap));
    std::printf("]");
    if (!sampling.greedy() || sampling.repeat_penalty != 1)
      std::printf(",\"sampling\":{\"temperature\":%.7g,\"top_k\":%zu,\"top_p\":%.7g,\"min_p\":%.7g,\"repeat_penalty\":%.7g,\"repeat_last_n\":%zu,\"seed\":%llu}",
          static_cast<double>(sampling.temperature), sampling.top_k, static_cast<double>(sampling.top_p), static_cast<double>(sampling.min_p),
          static_cast<double>(sampling.repeat_penalty), sampling.repeat_last_n, static_cast<unsigned long long>(sampling.seed));
    if (!stop.empty()) std::printf(",\"stop\":%s", stop.stopped() ? neuron::json::quote(stop.matched()).c_str() : "null");
    const double steps = static_cast<double>(generated.empty() ? 0 : generated.size() - 1);
    std::printf(",\"timings\":{\"prompt_n\":%zu,\"prompt_ms\":%.9g,\"predicted_n\":%zu,\"predicted_ms\":%.9g,\"prompt_per_second\":%.9g,\"predicted_per_second\":%.9g}}\n",
                tokens.size(), prompt_seconds * 1000, generated.size(), generation_seconds * 1000,
                static_cast<double>(tokens.size()) / prompt_seconds, steps / generation_seconds);
  } else {
    const auto rest = stop.finish();
    std::fwrite(rest.data(), 1, rest.size(), stdout);
    std::printf("\n");
  }
  return 0;
}
}  // namespace
int main(int argc, char** argv) {
  try { return execute(argc, argv); }
  catch (const std::exception& e) { std::fprintf(stderr, "neuron: %s\n", e.what()); return 2; }
}
