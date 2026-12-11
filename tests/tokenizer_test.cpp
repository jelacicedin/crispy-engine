//
// Created by Edin Jelacic on 2026-12-11.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import json;
import tokenizer;

namespace {

// Loaded once: vocab + merges take a moment to parse.
const GPT2Tokenizer &tok() {
    static const GPT2Tokenizer t{VOCAB_PATH, MERGES_PATH, 50257};
    return t;
}

std::string prompt(const std::string &key) {
    std::ifstream f(PROMPTS_PATH);
    return nlohmann::json::parse(f).at(key).get<std::string>();
}

using Ids = std::vector<std::int32_t>;

} // namespace

// Expected ids from tiktoken.get_encoding("gpt2").encode(...)

TEST(Tokenizer, DecodeHello) {
    EXPECT_EQ(tok().decode(Ids{15496, 11, 616, 1438, 318}), prompt("hello"));
}

TEST(Tokenizer, DecodeSpecialAndSpace) {
    EXPECT_EQ(tok().decode(Ids{50256}), "<|endoftext|>");
    EXPECT_EQ(tok().decode(Ids{220}), " ");
    EXPECT_EQ(tok().decode(Ids{198}), "\n");
}

TEST(Tokenizer, DecodeEmpty) { EXPECT_EQ(tok().decode(Ids{}), ""); }

TEST(Tokenizer, DecodeOutOfRangeThrows) {
    EXPECT_THROW(tok().decode(Ids{50257}), std::invalid_argument);
    EXPECT_THROW(tok().decode(Ids{-1}), std::invalid_argument);
}

TEST(Tokenizer, EncodeHello) {
    EXPECT_EQ(tok().encode(prompt("hello")), (Ids{15496, 11, 616, 1438, 318}));
}

TEST(Tokenizer, EncodeEmpty) { EXPECT_EQ(tok().encode(""), Ids{}); }

TEST(Tokenizer, EncodeContractions) {
    EXPECT_EQ(tok().encode(" don't stop"), (Ids{836, 470, 2245}));
    EXPECT_EQ(tok().encode("I'm here, they'll go"),
              (Ids{40, 1101, 994, 11, 484, 1183, 467}));
}

TEST(Tokenizer, EncodeWhitespace) {
    EXPECT_EQ(tok().encode("Hello  world"), (Ids{15496, 220, 995}));
    EXPECT_EQ(tok().encode("x\n\ny"), (Ids{87, 198, 198, 88}));
    EXPECT_EQ(tok().encode("end   "), (Ids{437, 220, 220, 220}));
}

TEST(Tokenizer, EncodeNumbers) {
    EXPECT_EQ(tok().encode("123456789"), (Ids{10163, 2231, 3134, 4531}));
}

TEST(Tokenizer, EncodeNonAscii) {
    EXPECT_EQ(tok().encode("café — naïve"), (Ids{66, 1878, 2634, 851, 41492}));
    EXPECT_EQ(tok().encode("a b"), (Ids{64, 1849, 65}));
    EXPECT_EQ(tok().encode("\U0001F600!"), (Ids{47249, 222, 0}));
}

TEST(Tokenizer, EncodeLongPrompt) {
    const Ids expected{41984, 439,   11088, 337,  1032,  82,  6711,
                       357,   6286,  3267,  1596, 11,    16101, 828,
                       1900,  28049, 355,   49428, 11,  318};
    EXPECT_EQ(tok().encode(prompt("long")), expected);
}

TEST(Tokenizer, RoundTrip) {
    const auto text = prompt("long");
    EXPECT_EQ(tok().decode(tok().encode(text)), text);
}
