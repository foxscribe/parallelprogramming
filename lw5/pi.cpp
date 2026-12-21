#include <chrono>
#include <complex>
#include <print>
#include <omp.h>

// constexpr long double PI = 3.1415926535897932384;

namespace {
    enum class Mode {
        Single,
        Parallel,
        Critical,
        Atomic,
        Reduction
    };

    constexpr auto DEFAULT_MODE = Mode::Single;

    struct Arguments {
        Mode mode = DEFAULT_MODE;
        uint64_t precision = 0;
    };

    constexpr std::string_view mode(const Mode mode) {
        switch (mode) {
            case Mode::Single:
                return "single";
            case Mode::Parallel:
                return "parallel";
            case Mode::Critical:
                return "critical";
            case Mode::Atomic:
                return "atomic";
            case Mode::Reduction:
                return "reduction";
            default:
                return "invalid";
        }
    }

    constexpr long double Leibniz(const uint64_t k) {
        return (k % 2 == 0 ? 1.0L : -1.0L) / (2.0L * k + 1.0L);
    }
} // namespace

[[nodiscard]] static long double SingleThreadedPi(uint64_t precision);

[[nodiscard]] static long double ParallelPi(uint64_t precision);

[[nodiscard]] static long double CriticalPi(uint64_t precision);

[[nodiscard]] static long double AtomicPi(uint64_t precision);

[[nodiscard]] static long double ReductionPi(uint64_t precision);

[[nodiscard]] static Arguments ParseArguments(int argc, char *argv[]);

int main(const int argc, char **argv) {
    Arguments args;
    try {
        args = ParseArguments(argc, argv);
    } catch (std::exception &e) {
        std::println("Error: {}", e.what());
        return 1;
    }

    long double pi;
    const auto start = std::chrono::steady_clock::now();
    switch (args.mode) {
        case Mode::Single:
            pi = SingleThreadedPi(args.precision);
            break;
        case Mode::Parallel:
            pi = ParallelPi(args.precision);
            break;
        case Mode::Critical:
            pi = CriticalPi(args.precision);
            break;
        case Mode::Atomic:
            pi = AtomicPi(args.precision);
            break;
        case Mode::Reduction:
            pi = ReductionPi(args.precision);
            break;
    }
    const auto finish = std::chrono::steady_clock::now();

    std::println("{},{},{},{},{}", pi, args.precision, mode(args.mode), omp_get_max_threads(),
        std::chrono::duration_cast<std::chrono::milliseconds>(finish - start));
}

static long double SingleThreadedPi(const uint64_t precision) {
    long double pi = 0;
    for (int k = 0; k < precision; k++) {
        pi += Leibniz(k);
    }
    return pi * 4.0l;
}

long double ParallelPi(const uint64_t precision) {
    long double pi = 0;

#pragma omp parallel for default(none) shared(pi) shared(precision)
    for (uint64_t k = 0; k < precision; k++) {
        pi += Leibniz(k);
    }

    return pi * 4.l;
}

long double CriticalPi(uint64_t precision) {
    long double pi = 0;

#pragma omp parallel for default(none) shared(pi) shared(precision)
    for (uint64_t k = 0; k < precision; k++) {
#pragma omp critical
        pi += Leibniz(k);
    }

    return pi * 4.l;
}

long double AtomicPi(uint64_t precision) {
    long double pi = 0;

#pragma omp parallel for default(none) shared(pi) shared(precision)
    for (uint64_t k = 0; k < precision; k++) {
#pragma omp atomic
        pi += Leibniz(k);
    }

    return pi * 4.l;
}

long double ReductionPi(uint64_t precision) {
    long double pi = 0;

#pragma omp parallel for default(none) reduction(+:pi) shared(precision)
    for (uint64_t k = 0; k < precision; k++) {
        pi += Leibniz(k);
    }

    return pi * 4.l;
}

static Arguments ParseArguments(const int argc, char *argv[]) {
    Arguments args;

    for (int i = 1; i < argc; ++i) {
        if (const std::string option = argv[i]; option == "--mode" && i + 1 < argc) {
            auto mode = std::string(argv[++i]);
            std::transform(mode.begin(), mode.end(), mode.begin(),
                           [](unsigned char c) { return std::toupper(c); });
            if (mode == "SINGLE") {
                args.mode = Mode::Single;
                continue;
            }
            if (mode == "PARALLEL") {
                args.mode = Mode::Parallel;
                continue;
            }
            if (mode == "CRITICAL") {
                args.mode = Mode::Critical;
                continue;
            }
            if (mode == "ATOMIC") {
                args.mode = Mode::Atomic;
                continue;
            }
            if (mode == "REDUCTION") {
                args.mode = Mode::Reduction;
            }
        } else if (option == "--precision" && i + 1 < argc) {
            try {
                uint64_t pos = 0;
                const std::string value = argv[++i];
                args.precision = std::stoll(value, &pos);

                if (pos != value.size())
                    throw std::invalid_argument("Invalid precision");
            } catch (...) {
                throw std::invalid_argument("Invalid precision");
            }
        } else {
            throw std::invalid_argument("Unknown argument: " + option);
        }
    }

    if (args.precision <= 0)
        throw std::invalid_argument(
            "Precision must be positive");

    return args;
}
