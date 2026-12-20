#include "Simulation.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

std::atomic g_stopRequested(false);

namespace {
    void SignalHandler(int) {
        g_stopRequested.store(true, std::memory_order_relaxed);
    }

    struct Arguments {
        std::string mode;
        int seconds = 0;
        bool quiet = false;
    };

    Arguments ParseArguments(const int argc, char *argv[]) {
        Arguments args;

        for (int i = 1; i < argc; ++i) {
            if (const std::string option = argv[i]; option == "--mode" && i + 1 < argc) {
                args.mode = argv[++i];
            } else if (option == "--seconds" && i + 1 < argc) {
                try {
                    std::size_t pos = 0;
                    const std::string value = argv[++i];
                    args.seconds = std::stoi(value, &pos);

                    if (pos != value.size())
                        throw std::invalid_argument("Invalid seconds");
                } catch (...) {
                    throw std::invalid_argument(
                        "Invalid --seconds value");
                }
            } else if (option == "--quiet") {
                args.quiet = true;
            } else {
                throw std::invalid_argument(
                    "Unknown argument: " + option);
            }
        }

        if (args.mode != "single" && args.mode != "parallel")
            throw std::invalid_argument(
                "Mode must be single or parallel");

        if (args.seconds <= 0)
            throw std::invalid_argument(
                "--seconds must be positive");

        return args;
    }
}

int main(const int argc, char *argv[]) {
    try {
        const auto [mode, seconds, quiet] = ParseArguments(argc, argv);

        std::signal(SIGINT, SignalHandler);

        g_stopRequested.store(false, std::memory_order_relaxed);

        Simulation simulation(quiet);

        const auto start = std::chrono::steady_clock::now();

        std::thread simulationThread([&] {
            if (mode == "single")
                simulation.RunSingle();
            else
                simulation.RunParallel();
        });

        const auto deadline =
                start + std::chrono::seconds(seconds);

        while (!g_stopRequested.load(std::memory_order_relaxed) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(
                std::chrono::milliseconds(20));
        }

        g_stopRequested.store(true, std::memory_order_relaxed);

        simulationThread.join();

        const double elapsed =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start
                ).count();

        simulation.PrintResults(elapsed);

        std::cout << "\nTime elapsed: "
                << elapsed << "s\n";

        std::cout << "Mode: " << mode << '\n';

        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
