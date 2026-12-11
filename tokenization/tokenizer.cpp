//
// Created by Edin Jelacic on 2026-12-11.
//
export module tokenizer;
import std;
import json;

namespace {

// One code point read from UTF-8: the value and how many bytes it used.
struct CodePoint {
    char32_t value;
    std::size_t length;
};

// Reads the code point starting at text[i]. Invalid UTF-8 is returned as a
// single raw byte, so the caller always makes progress.
CodePoint read_utf8(std::string_view text, std::size_t i) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    const auto cont = [&](std::size_t k) {
        return i + k < text.size() &&
               (static_cast<unsigned char>(text[i + k]) & 0xC0) == 0x80;
    };
    const auto at = [&](std::size_t k) {
        return static_cast<char32_t>(static_cast<unsigned char>(text[i + k]) &
                                     0x3F);
    };

    if (b0 < 0x80) {
        return {b0, 1};
    }
    if ((b0 & 0xE0) == 0xC0 && cont(1)) {
        return {(static_cast<char32_t>(b0 & 0x1F) << 6) | at(1), 2};
    }
    if ((b0 & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        return {(static_cast<char32_t>(b0 & 0x0F) << 12) | (at(1) << 6) | at(2),
                3};
    }
    if ((b0 & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        return {(static_cast<char32_t>(b0 & 0x07) << 18) | (at(1) << 12) |
                    (at(2) << 6) | at(3),
                4};
    }
    return {b0, 1};
}

// Appends a code point below U+0800 as UTF-8 (all byte_to_cp values are).
void append_utf8(std::string &out, char32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Character classes of GPT-2's pre-tokenizer regex:
// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// ASCII is exact. Beyond ASCII this is an approximation of the Unicode
// categories: common spaces, digits and punctuation blocks are listed,
// everything else counts as a letter.
enum class CharClass { Letter, Number, Space, Other };

CharClass classify(char32_t cp) {
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z'))
            return CharClass::Letter;
        if (cp >= '0' && cp <= '9')
            return CharClass::Number;
        if (cp == ' ' || (cp >= '\t' && cp <= '\r'))
            return CharClass::Space;
        return CharClass::Other;
    }
    if (cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000)
        return CharClass::Space;
    if (cp == 0xAA || cp == 0xB5 || cp == 0xBA)
        return CharClass::Letter;
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9 || (cp >= 0xBC && cp <= 0xBE))
        return CharClass::Number;
    if (cp < 0xC0 || cp == 0xD7 || cp == 0xF7)
        return CharClass::Other;          // Latin-1 controls and punctuation
    if ((cp >= 0x2010 && cp <= 0x206F) || // general punctuation
        (cp >= 0x20A0 && cp <= 0x20CF) || // currency
        (cp >= 0x2100 && cp <= 0x2BFF) || // symbols, arrows, math, boxes
        (cp >= 0x3001 && cp <= 0x303F) || // CJK punctuation
        (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF01 && cp <= 0xFF0F) ||
        (cp >= 0x1F000 && cp <= 0x1FAFF)) // emoji and pictographs
        return CharClass::Other;
    return CharClass::Letter;
}

// Splits text into the chunks BPE runs on, following the regex above.
std::vector<std::string_view> pre_tokenize(std::string_view text) {
    std::vector<std::string_view> chunks;

    // Decode once: code points with their byte offsets.
    std::vector<char32_t> cps;
    std::vector<std::size_t> starts;
    for (std::size_t i = 0; i < text.size();) {
        const auto [cp, len] = read_utf8(text, i);
        cps.push_back(cp);
        starts.push_back(i);
        i += len;
    }
    starts.push_back(text.size());

    const std::size_t n = cps.size();
    const auto cls = [&](std::size_t k) { return classify(cps[k]); };
    const auto emit = [&](std::size_t from, std::size_t to) {
        chunks.push_back(text.substr(starts[from], starts[to] - starts[from]));
    };

    std::size_t i = 0;
    while (i < n) {
        // Contractions: 's 't 're 've 'm 'll 'd (lowercase only, like GPT-2)
        if (cps[i] == '\'' && i + 1 < n) {
            const char32_t c1 = cps[i + 1];
            const char32_t c2 = i + 2 < n ? cps[i + 2] : 0;
            std::size_t len = 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd')
                len = 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                     (c1 == 'l' && c2 == 'l'))
                len = 3;
            if (len > 0) {
                emit(i, i + len);
                i += len;
                continue;
            }
        }

        // Optional single leading space, then a run of one class.
        std::size_t j = i;
        if (cps[i] == ' ' && i + 1 < n && cls(i + 1) != CharClass::Space)
            j = i + 1;
        if (const auto c = cls(j); c != CharClass::Space) {
            std::size_t k = j;
            while (k < n && cls(k) == c)
                ++k;
            emit(i, k);
            i = k;
            continue;
        }

        // Whitespace run. \s+(?!\S): if non-space text follows, leave the
        // last whitespace character for the next chunk (it can become the
        // leading space of a word). A run of one is taken whole by \s+.
        std::size_t k = i;
        while (k < n && cls(k) == CharClass::Space)
            ++k;
        if (k < n && k - i > 1)
            --k;
        emit(i, k);
        i = k;
    }
    return chunks;
}

} // namespace

export class GPT2Tokenizer {
    std::array<char32_t, 256> byte_to_cp_;
    std::array<std::int16_t, 324> cp_to_byte_;                  // -1 unmapped
    std::vector<std::string> id_to_token_;                      // decode
    std::unordered_map<std::string, std::int32_t> token_to_id_; // encode
    std::unordered_map<std::string, int> merge_rank_; // encode, key "Ġ t"

    // Byte-pair merges on one pre-tokenized chunk, appending the ids to out.
    void bpe(std::string_view chunk, std::vector<std::int32_t> &out) const {
        // Every byte becomes one symbol: its mapped code point as UTF-8.
        std::vector<std::string> symbols;
        symbols.reserve(chunk.size());
        for (const char c : chunk) {
            std::string s;
            append_utf8(s, byte_to_cp_[static_cast<unsigned char>(c)]);
            symbols.push_back(std::move(s));
        }

        // Merge the lowest-rank adjacent pair until none is in merges.txt.
        while (symbols.size() > 1) {
            int best_rank = std::numeric_limits<int>::max();
            std::string best_left, best_right;
            for (std::size_t k = 0; k + 1 < symbols.size(); ++k) {
                const auto it =
                    merge_rank_.find(symbols[k] + " " + symbols[k + 1]);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_left = symbols[k];
                    best_right = symbols[k + 1];
                }
            }
            if (best_rank == std::numeric_limits<int>::max())
                break;

            // Merge every occurrence, left to right.
            std::vector<std::string> merged;
            merged.reserve(symbols.size());
            for (std::size_t k = 0; k < symbols.size();) {
                if (k + 1 < symbols.size() && symbols[k] == best_left &&
                    symbols[k + 1] == best_right) {
                    merged.push_back(best_left + best_right);
                    k += 2;
                } else {
                    merged.push_back(std::move(symbols[k]));
                    k += 1;
                }
            }
            symbols = std::move(merged);
        }

        for (const auto &s : symbols) {
            const auto it = token_to_id_.find(s);
            if (it == token_to_id_.end()) {
                throw std::runtime_error{std::format(
                    "BPE produced a symbol not in the vocab: {}", s)};
            }
            out.push_back(it->second);
        }
    }

public:
    GPT2Tokenizer(const std::filesystem::path &vocab_json,
                  const std::filesystem::path &merges_txt,
                  const std::size_t n_vocab) {
        // Read vocab json
        std::ifstream voc(vocab_json);
        if (!voc.is_open()) {
            throw std::runtime_error("Cannot open vocabulary file");
        }

        std::ifstream merges(merges_txt);
        if (!merges.is_open()) {
            throw std::runtime_error("Cannot open merges file");
        }

        id_to_token_.resize(n_vocab);
        for (const auto vocab = nlohmann::json::parse(voc);
             const auto &item : vocab.items()) {
            const std::string &token = item.key();
            const auto id = item.value().get<std::int32_t>();
            if (!(0 <= id && static_cast<std::size_t>(id) < n_vocab)) {
                throw std::runtime_error(
                    std::format("Invalid vocabulary id: {}", id));
            }
            id_to_token_[id] = token;
            token_to_id_[token] = id;
        }

        // Check id_to_token for holes
        if (std::ranges::any_of(
                id_to_token_, [](const std::string &s) { return s.empty(); })) {
            throw std::runtime_error{std::format(
                "vocab.json does not cover every id in [0, {})", n_vocab)};
        }

        // Merges: one "left right" pair per line, line order = rank.
        // The first line is a "#version" header.
        std::string line;
        int rank = 0;
        while (std::getline(merges, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (line.empty() || line.starts_with("#version"))
                continue;
            merge_rank_.emplace(line, rank++);
        }

        // Based on OpenAI's algo
        // Load byte to cp
        cp_to_byte_.fill(-1);
        char32_t count = 0;
        for (char32_t b = 0; b < 256; ++b) {
            if ((33 <= b && b <= 126) || (161 <= b && b <= 172) ||
                (174 <= b && b <= 255)) {
                byte_to_cp_[b] = b;
            } else {
                byte_to_cp_[b] = count + 256;
                count++;
            }
            cp_to_byte_[byte_to_cp_[b]] = static_cast<std::int16_t>(b);
        }
    }

    std::string decode(std::span<const std::int32_t> ids) const {
        std::string out;
        for (const auto id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) {
                throw std::invalid_argument{
                    std::format("Token id {} is outside the vocab", id)};
            }
            // The token string is UTF-8 of mapped code points: map each back
            // to the raw byte it stands for.
            const std::string_view tok = id_to_token_[id];
            for (std::size_t i = 0; i < tok.size();) {
                const auto [cp, len] = read_utf8(tok, i);
                if (cp >= cp_to_byte_.size() || cp_to_byte_[cp] < 0) {
                    throw std::runtime_error{std::format(
                        "Token {} contains an unmapped code point", id)};
                }
                out.push_back(static_cast<char>(cp_to_byte_[cp]));
                i += len;
            }
        }
        return out;
    }

    std::vector<std::int32_t> encode(std::string_view text) const {
        std::vector<std::int32_t> ids;
        for (const auto chunk : pre_tokenize(text)) {
            bpe(chunk, ids);
        }
        return ids;
    }
};
