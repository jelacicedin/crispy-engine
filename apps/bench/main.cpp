//
// crispy_bench: time prefill and decode at a given context length.
//
//   crispy_bench --ctx 500 --decode 32
//
// Prefill feeds ctx synthetic tokens in one forward; decode then generates
// `decode` tokens greedily on top, so each decode step attends over ~ctx
// positions. Speed doesn't depend on which tokens these are, only on how many,
// so no tokenizer is needed. Model loading is not timed.
//
import std;
import gpt2;
import ops;
import inference;

namespace {

struct BenchOptions {
    std::filesystem::path model_dir = CRISPY_MODEL_DIR;
    std::size_t ctx = 128;
    std::size_t decode = 32;
};

BenchOptions parse(int argc, char **argv) {
    BenchOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument{std::format("{} needs a value", a)};
            }
            return argv[++i];
        };
        if (a == "--model") {
            o.model_dir = next();
        } else if (a == "--ctx") {
            o.ctx = std::stoul(next());
        } else if (a == "--decode") {
            o.decode = std::stoul(next());
        } else {
            std::println("usage: crispy_bench [--ctx 128] [--decode 32] "
                         "[--model DIR]");
            std::exit(a == "--help" || a == "-h" ? 0 : 1);
        }
    }
    return o;
}

// Deterministic, varied token IDs (7919 is prime, so this cycles widely)
std::vector<std::int32_t> synthetic_tokens(std::size_t n, std::size_t n_vocab) {
    std::vector<std::int32_t> t(n);
    for (std::size_t i = 0; i < n; ++i) {
        t[i] = static_cast<std::int32_t>((i * 7919 + 464) % (n_vocab - 1));
    }
    return t;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
}

} // namespace

int main(int argc, char **argv) try {
    const BenchOptions o = parse(argc, argv);

    const auto model = GPT2::load(o.model_dir);
    const std::size_t n_ctx = model.config().n_ctx;
    if (o.ctx == 0 || o.ctx + o.decode > n_ctx) {
        throw std::invalid_argument{std::format(
            "need 1 <= ctx and ctx + decode <= n_ctx ({}), got {} + {}", n_ctx,
            o.ctx, o.decode)};
    }

    Session session{model};
    Sampler greedy{SamplingParams{.temperature = 0.0f}};
    // No stop tokens: always decode exactly o.decode tokens
    const GenerateOptions gen{.max_new_tokens = o.decode, .stop_tokens = {}};

    // Prefill
    const auto prompt = synthetic_tokens(o.ctx, model.config().n_vocab);
    const auto t_prefill = std::chrono::steady_clock::now();
    session.feed(prompt);
    const double prefill_s = seconds_since(t_prefill);

    // Decode
    const auto t_decode = std::chrono::steady_clock::now();
    const auto out = session.generate(greedy, gen);
    const double decode_s = seconds_since(t_decode);

    std::println("ctx {:>4} | prefill {:>4} tok in {:7.3f} s = {:7.1f} tok/s "
                 "| decode {:>3} tok in {:7.3f} s = {:6.1f} ms/tok, {:5.1f} tok/s",
                 o.ctx, o.ctx, prefill_s, o.ctx / prefill_s, out.size(),
                 decode_s, out.empty() ? 0.0 : 1000.0 * decode_s / out.size(),
                 decode_s > 0 ? out.size() / decode_s : 0.0);
    return 0;
} catch (const std::exception &e) {
    std::println(std::cerr, "error: {}", e.what());
    return 1;
}
