#include <iostream>
#include <thread>
#include <vector>
#include <print>
#include <syncstream>

static void Worker(const int index) {
    std::osyncstream(std::cout) << "Thread #" << index << " performs its task" << '\n';
} // https://en.cppreference.com/cpp/io/basic_osyncstream

int main(const int argc, char *argv[]) {
    if (argc < 2) {
        std::println("Usage: {} <threads>", argv[0]);
        return 1;
    }

    int n;
    try {
        n = std::stoi(argv[1]);
    } catch (std::invalid_argument&) {
        std::println("{} is not a number", argv[1]);
        return 2;
    } catch (std::out_of_range&) {
        std::println("{} is too large", argv[1]);
        return 3;
    }
    if (n < 0) {
        std::println("{} is an invalid option", n);
        return 4;
    }

    std::vector<std::jthread> threads;
    threads.reserve(n);
    for (int i = 1; i <= n; ++i) {
        threads.emplace_back(Worker, i);
    }
    return 0;
}
