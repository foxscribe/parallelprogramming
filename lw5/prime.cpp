
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <omp.h>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
    enum class Mode {
        Single,
        Static,
        Dynamic,
        Guided
    };

    constexpr auto DEFAULT_MODE = Mode::Single;

    struct Arguments {
        Mode mode = DEFAULT_MODE;
        uint64_t limit = 50000000;
        int32_t omp_count = 1000;
    };

    constexpr std::string_view mode(const Mode mode) {
        switch (mode) {
            case Mode::Single:  return "single";
            case Mode::Static:  return "static";
            case Mode::Dynamic: return "dynamic";
            case Mode::Guided:  return "guided";
            default:            return "invalid";
        }
    }

    struct Result {
        uint64_t found = 0;
        std::vector<double> thread_times;
    };
}

static Result FindPrimesSingle(uint64_t lim);
static Result FindPrimesStatic(uint64_t lim);
static Result FindPrimesDynamic(uint64_t lim, int32_t count);
static Result FindPrimesGuided(uint64_t lim);

static constexpr bool IsPrime(uint64_t k);
static Arguments ParseArguments(int argc, char *argv[]);

int main(const int argc, char *argv[]) {
    Arguments args;

    try {
        args = ParseArguments(argc, argv);
    } catch (const std::exception &e) {
        std::println("Error: {}", e.what());
        return 1;
    }

    Result result;

    const double start = omp_get_wtime();

    switch (args.mode) {
        case Mode::Single:
            result = FindPrimesSingle(args.limit);
            break;

        case Mode::Static:
            result = FindPrimesStatic(args.limit);
            break;

        case Mode::Dynamic:
            result = FindPrimesDynamic(args.limit, args.omp_count);
            break;

        case Mode::Guided:
            result = FindPrimesGuided(args.limit);
            break;
    }

    const double finish = omp_get_wtime();

    const double total_time = (finish - start) * 1000.0;

    std::println("{},{},{},{},{}",
        result.found,
        args.limit,
        mode(args.mode),
        result.thread_times.size(),
        total_time
    );

    for (size_t i = 0; i < result.thread_times.size(); ++i) {
        std::println("thread_{},{}",
            i,
            result.thread_times[i] * 1000.0
        );
    }

    return 0;
}

static Result FindPrimesSingle(const uint64_t lim) {
    Result result;
    result.found = 1;

    const double start = omp_get_wtime();

    for (uint64_t k = 3; k <= lim; k += 2) {
        if (IsPrime(k))
            result.found++;
    }

    result.thread_times.push_back(omp_get_wtime() - start);

    return result;
}

static Result FindPrimesStatic(const uint64_t lim) {
    Result result;

    const int threads = omp_get_max_threads();
    result.thread_times.resize(threads);

    uint64_t found = 1;

#pragma omp parallel default(none) shared(lim, result) reduction(+: found)
    {
        const int tid = omp_get_thread_num();
        const double start = omp_get_wtime();

#pragma omp for schedule(static) nowait
        for (uint64_t k = 3; k <= lim; k += 2) {
            if (IsPrime(k))
                found++;
        }

        result.thread_times[tid] = omp_get_wtime() - start;
    }

    result.found = found;
    return result;
}

static Result FindPrimesDynamic(
    const uint64_t lim,
    const int32_t count
) {
    Result result;

    const int threads = omp_get_max_threads();
    result.thread_times.resize(threads);

    uint64_t found = 1;

    omp_set_schedule(omp_sched_dynamic, count);

#pragma omp parallel default(none) shared(lim, result) reduction(+: found)
    {
        const int tid = omp_get_thread_num();
        const double start = omp_get_wtime();

#pragma omp for schedule(runtime) nowait
        for (uint64_t k = 3; k <= lim; k += 2) {
            if (IsPrime(k))
                found++;
        }

        result.thread_times[tid] = omp_get_wtime() - start;
    }

    result.found = found;
    return result;
}

static Result FindPrimesGuided(const uint64_t lim) {
    Result result;

    const int threads = omp_get_max_threads();
    result.thread_times.resize(threads);

    uint64_t found = 1;

#pragma omp parallel default(none) shared(lim, result) reduction(+: found)
    {
        const int tid = omp_get_thread_num();
        const double start = omp_get_wtime();

#pragma omp for schedule(guided) nowait
        for (uint64_t k = 3; k <= lim; k += 2) {
            if (IsPrime(k))
                found++;
        }

        result.thread_times[tid] = omp_get_wtime() - start;
    }

    result.found = found;
    return result;
}

static constexpr bool IsPrime(const uint64_t k) {
    if (k == 2)
        return true;

    if (k % 2 == 0)
        return false;

    const auto lim = static_cast<uint64_t>(
        std::ceill(std::sqrtl(k))
    );

    for (uint64_t i = 3; i <= lim; i += 2) {
        if (k % i == 0)
            return false;
    }

    return true;
}

static Arguments ParseArguments(const int argc, char *argv[]) {
    Arguments args;

    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];

        if (option == "--mode" && i + 1 < argc) {
            std::string value = argv[++i];

            std::ranges::transform(
                value,
                value.begin(),
                [](const unsigned char c) {
                    return std::toupper(c);
                }
            );

            if (value == "SINGLE")
                args.mode = Mode::Single;
            else if (value == "STATIC")
                args.mode = Mode::Static;
            else if (value == "DYNAMIC")
                args.mode = Mode::Dynamic;
            else if (value == "GUIDED")
                args.mode = Mode::Guided;
            else
                throw std::invalid_argument("Invalid mode");

        } else if (option == "--limit" && i + 1 < argc) {
            try {
                const std::string value = argv[++i];
                size_t pos = 0;

                args.limit = std::stoull(value, &pos);

                if (pos != value.size())
                    throw std::invalid_argument("Invalid limit");

            } catch (...) {
                throw std::invalid_argument("Invalid limit");
            }

        } else if (option == "--omp-count" && i + 1 < argc) {
            try {
                const std::string value = argv[++i];
                size_t pos = 0;

                args.omp_count = std::stoi(value, &pos);

                if (pos != value.size() || args.omp_count <= 0)
                    throw std::invalid_argument("Invalid count");

            } catch (...) {
                throw std::invalid_argument("Invalid count");
            }

        } else {
            throw std::invalid_argument("Unknown argument: " + option);
        }
    }

    if (args.limit < 2)
        throw std::invalid_argument("Limit must be at least 2");

    return args;
}
