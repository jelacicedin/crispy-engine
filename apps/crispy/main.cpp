//
// crispy: command-line chat / completion with GPT-2 on the CPU engine.
//
//   crispy                         chat (the "Crispy" persona)
//   crispy --prompt "Once upon"    one plain completion, then exit
//
import std;
import gpt2;
import tokenizer;
import ops; // Sampler, SamplingParams
import inference;

namespace {

constexpr std::int32_t NEWLINE = 198; // "\n" in GPT-2's vocab

struct CliOptions {
    std::filesystem::path model_dir = CRISPY_MODEL_DIR;
    SamplingParams sampling{.penalty_exempt = {NEWLINE}};
    GenerateOptions generate{};
    std::uint32_t seed = std::random_device{}();
    std::string prompt; // non-empty: one completion, then exit
};

void print_usage() {
    std::println("usage: crispy [--model DIR] [--prompt \"text\"] [--max 60]\n"
                 "              [--temp 0.7] [--top-k 40] [--top-p 0.9] "
                 "[--rep 1.15] [--seed N] [--greedy]");
}

CliOptions parse(int argc, char **argv) {
    CliOptions o;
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
        } else if (a == "--prompt") {
            o.prompt = next();
        } else if (a == "--max") {
            o.generate.max_new_tokens = std::stoul(next());
        } else if (a == "--temp") {
            o.sampling.temperature = std::stof(next());
        } else if (a == "--top-k") {
            o.sampling.top_k = std::stoul(next());
        } else if (a == "--top-p") {
            o.sampling.top_p = std::stof(next());
        } else if (a == "--rep") {
            o.sampling.repetition_penalty = std::stof(next());
        } else if (a == "--seed") {
            o.seed = static_cast<std::uint32_t>(std::stoul(next()));
        } else if (a == "--greedy") {
            o.sampling.temperature = 0.0f;
        } else {
            print_usage();
            std::exit(a == "--help" || a == "-h" ? 0 : 1);
        }
    }
    return o;
}

const std::string PREAMBLE =
    "The following is a conversation between a user and a friendly, "
    "helpful AI assistant called Crispy.\n\n"
    "User: Hello, who are you?\n"
    "Crispy: Hi! I'm Crispy, an AI assistant. How can I help you today?\n";

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
}

void print_stats(std::size_t n, double secs) {
    std::println("\n\x1b[2m[{} tokens, {:.1f} tokens/s]\x1b[0m", n,
                 secs > 0 ? n / secs : 0.0);
}

} // namespace

int main(int argc, char **argv) try {
    const auto [model_dir, sampling, generate, seed, prompt] =
        parse(argc, argv);

    std::print("Loading GPT-2 from {}... ", model_dir.string());
    std::cout << std::flush;
    const auto t0 = std::chrono::steady_clock::now();
    const auto model = GPT2::load(model_dir);
    const GPT2Tokenizer tok{model_dir / "vocab.json", model_dir / "merges.txt",
                            model.config().n_vocab};
    std::println("done in {:.1f} s", seconds_since(t0));

    Session session{model};
    Sampler sampler{sampling, seed};

    // Prints each token as it arrives
    const auto print_token = [&](std::int32_t id) {
        std::cout << tok.decode(std::span{&id, 1}) << std::flush;
        return true;
    };

    // Completion mode
    if (!prompt.empty()) {
        std::cout << prompt << std::flush;
        session.feed(tok.encode(prompt));
        const auto start = std::chrono::steady_clock::now();
        const auto out = session.generate(sampler, generate, print_token);
        print_stats(out.size(), seconds_since(start));
        return 0;
    }

    // Chat mode: one continuous transcript in the cache
    const auto start_conversation = [&] {
        session.reset();
        session.feed(tok.encode(PREAMBLE));
    };
    start_conversation();

    // Chat answers end at the end of their line
    const auto print_until_newline = [&](std::int32_t id) {
        const auto piece = tok.decode(std::span{&id, 1});
        if (const auto nl = piece.find('\n'); nl != std::string::npos) {
            std::cout << piece.substr(0, nl) << std::flush;
            return false;
        }
        std::cout << piece << std::flush;
        return true;
    };

    std::println("Chat with GPT-2 (not instruction-tuned, so please be kind). "
                 "/reset clears the history, /quit exits.");
    const std::size_t n_ctx = model.config().n_ctx;
    std::string line;
    while (true) {
        std::cout << "\nYou: " << std::flush;
        if (!std::getline(std::cin, line) || line == "/quit") {
            break;
        }
        if (line == "/reset") {
            start_conversation();
            std::println("[history cleared]");
            continue;
        }
        if (line.empty()) {
            continue;
        }

        const auto turn = tok.encode("User: " + line + "\nCrispy:");
        // Room for the turn, the answer and the closing newline
        if (session.position() + turn.size() + generate.max_new_tokens + 1 >
            n_ctx) {
            start_conversation();
            std::println("[context full, history cleared]");
        }

        std::cout << "Crispy:" << std::flush;
        session.feed(turn);
        const auto start = std::chrono::steady_clock::now();
        const auto out =
            session.generate(sampler, generate, print_until_newline);
        print_stats(out.size(), seconds_since(start));
        // Close the answer's line so the next "User:" starts fresh
        session.feed(std::array{NEWLINE});
    }
    return 0;
} catch (const std::exception &e) {
    std::println(std::cerr, "error: {}", e.what());
    return 1;
}
