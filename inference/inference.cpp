//
// Inference: the generation loop around a model, a KV cache and a sampler.
// Like llama.cpp's llama_context: the model (weights) is shared and read-only,
// the Session holds the per-conversation state.
//
export module inference;
import std;
import gpt2;
import ops; // Sampler

export struct GenerateOptions {
    std::size_t max_new_tokens = 60;
    // sampling one of these ends generation; the stop token is not fed or
    // returned
    std::vector<std::int32_t> stop_tokens{50256}; // <|endoftext|>
};

// Called with each sampled token before it is fed to the model.
// Return false to stop: that token is then dropped (not fed, not returned).
export using OnToken = std::function<bool(std::int32_t)>;

export class Session {
public:
    explicit Session(const GPT2 &model)
        : model_{model}, cache_{model.config()} {}
    // Holds a reference: a temporary model would dangle
    explicit Session(GPT2 &&) = delete;

    // Prefill: run new tokens through the model and keep the logits after the
    // last one, ready for the next sample. Feeding a prompt in several pieces
    // gives the same state as feeding it at once.
    void feed(std::span<const std::int32_t> tokens) {
        if (tokens.empty()) {
            return;
        }
        if (position() + tokens.size() > model_.config().n_ctx) {
            throw std::length_error{
                std::format("context full: {} + {} tokens > n_ctx {}",
                            position(), tokens.size(), model_.config().n_ctx)};
        }
        const auto logits = model_.forward(tokens, cache_); // [1, n_vocab]
        const auto row = logits.get_row_span(0);
        logits_.assign(row.begin(), row.end());
        tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    }

    // Sample up to opts.max_new_tokens, feeding each accepted token back in.
    // Needs at least one feed() first. Returns the accepted tokens.
    std::vector<std::int32_t> generate(Sampler &sampler,
                                       const GenerateOptions &opts,
                                       const OnToken &on_token = {}) {
        if (logits_.empty()) {
            throw std::logic_error{"generate: feed a prompt first"};
        }
        std::vector<std::int32_t> out;
        while (out.size() < opts.max_new_tokens &&
               position() < model_.config().n_ctx) {
            const auto id = sampler.sample(logits_, tokens_);
            if (std::ranges::contains(opts.stop_tokens, id)) {
                break;
            }
            if (on_token && !on_token(id)) {
                break;
            }
            out.push_back(id);
            feed(std::span{&id, 1});
        }
        return out;
    }

    // Forget everything: the cache rows are left as they are and will be
    // overwritten, since pos is what defines what is valid.
    void reset() {
        cache_.reset();
        tokens_.clear();
        logits_.clear();
    }

    std::size_t position() const { return cache_.pos; }
    std::span<const std::int32_t> tokens() const { return tokens_; }
    std::span<const float> logits() const { return logits_; }

private:
    const GPT2 &model_;
    KVCache cache_;
    std::vector<std::int32_t> tokens_; // everything in the cache, in order
    std::vector<float> logits_;        // after the last fed token
};
