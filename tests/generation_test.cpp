//
// Created by Edin Jelacic on 2026-12-11.
//
// Session (inference module): KV cache + sampler + generation loop.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;
import ops;
import gpt2;
import inference;

namespace {

template <typename T> std::vector<T> to_vector(const TensorView &view) {
    std::vector<T> out(view.data.size() / sizeof(T));
    std::memcpy(out.data(), view.data.data(), view.data.size());
    return out;
}

const SamplingParams kGreedy{.temperature = 0.0f};

} // namespace

// Loads the model and the reference once for all tests in this suite
class SessionTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
            return;
        model_.emplace(GPT2::load(GPT2_DIR));
        const SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
        prompt_ = to_vector<std::int32_t>(ref.get_tensor("tokens"));
        expected_ = to_vector<std::int32_t>(ref.get_tensor("generated"));
    }
    static void TearDownTestSuite() { model_.reset(); }

    void SetUp() override {
        if (!model_)
            GTEST_SKIP() << "run scripts/dump_reference.py first";
    }

    static std::optional<GPT2> model_;
    static std::vector<std::int32_t> prompt_, expected_;
};
std::optional<GPT2> SessionTest::model_;
std::vector<std::int32_t> SessionTest::prompt_, SessionTest::expected_;

// prompt + greedy generate == HF generate(do_sample=False)
TEST_F(SessionTest, GreedyMatchesRef) {
    Session s{*model_};
    Sampler greedy{kGreedy};
    s.feed(prompt_);
    const auto out = s.generate(
        greedy, GenerateOptions{.max_new_tokens = expected_.size() - prompt_.size()});

    EXPECT_EQ(std::vector(s.tokens().begin(), s.tokens().end()), expected_);
    EXPECT_EQ(out.size(), expected_.size() - prompt_.size());
    EXPECT_EQ(s.position(), expected_.size());
}

// Feeding the prompt token by token must give the same state as all at once
TEST_F(SessionTest, FeedInPiecesEqualsFeedAtOnce) {
    Session whole{*model_}, pieces{*model_};
    whole.feed(prompt_);
    for (const auto t : prompt_)
        pieces.feed(std::span{&t, 1});

    ASSERT_EQ(whole.position(), pieces.position());
    const auto a = whole.logits(), b = pieces.logits();
    ASSERT_EQ(a.size(), b.size());
    float max_err = 0.0f, max_abs = 0.0f;
    for (std::size_t v = 0; v < a.size(); ++v) {
        max_err = std::max(max_err, std::abs(a[v] - b[v]));
        max_abs = std::max(max_abs, std::abs(a[v]));
    }
    EXPECT_LT(max_err / max_abs, 1e-5f);
}

// After reset, the same prompt gives the same generation again
TEST_F(SessionTest, ResetReproduces) {
    Session s{*model_};
    Sampler greedy{kGreedy};
    const GenerateOptions opts{.max_new_tokens = 5};

    s.feed(prompt_);
    const auto first = s.generate(greedy, opts);
    s.reset();
    EXPECT_EQ(s.position(), 0u);
    EXPECT_TRUE(s.tokens().empty());

    s.feed(prompt_);
    EXPECT_EQ(s.generate(greedy, opts), first);
}

// on_token returning false stops and drops that token; a stop token too
TEST_F(SessionTest, CallbackAndStopTokensEndGeneration) {
    Sampler greedy{kGreedy};
    const auto first_new = expected_[prompt_.size()];

    Session s{*model_};
    s.feed(prompt_);
    const auto out = s.generate(greedy, GenerateOptions{.max_new_tokens = 10},
                                [](std::int32_t) { return false; });
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(s.position(), prompt_.size()); // dropped token was not fed

    Session s2{*model_};
    s2.feed(prompt_);
    const auto out2 = s2.generate(
        greedy, GenerateOptions{.max_new_tokens = 10, .stop_tokens = {first_new}});
    EXPECT_TRUE(out2.empty());
}

TEST_F(SessionTest, GenerateWithoutPromptThrows) {
    Session s{*model_};
    Sampler greedy{kGreedy};
    EXPECT_THROW(s.generate(greedy, GenerateOptions{}), std::logic_error);
}

TEST_F(SessionTest, OverflowingContextThrows) {
    Session s{*model_};
    const std::vector<std::int32_t> too_many(model_->config().n_ctx + 1, 0);
    EXPECT_THROW(s.feed(too_many), std::length_error);
}
