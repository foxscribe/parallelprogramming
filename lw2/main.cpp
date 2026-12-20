#define STBI_FAILURE_USERMSG
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION

#include "stb_image_write.h"
#include "stb_image.h"
#include <chrono>
#include <cstring>
#include <thread>
#include <print>

namespace {
    struct Rect {
        int x0{}, y0{}, x1{}, y1{};
        bool assigned = true;
    };

    struct Image {
        int width{}, height{}, channels{};
        std::unique_ptr<uint8_t[]> pixels;

        Image() = default;

        Image(const int width, const int height, const int channels)
            : width{width}, height{height}, channels{channels},
              pixels{
                  std::make_unique<uint8_t[]>(
                      width * height * channels
                  )
              } {
        }
    };
} // namespace

/**
 * Blurs a region of the source image
 * @param src source image
 * @param dst destination image
 * @param rc region coordinates
 * @param radius blur radius
 */
static void BlurRect(const Image &src, Image &dst, const Rect &rc, int radius);

/**
 * Assigns coordinates to each thread
 * @param width image width
 * @param height image height
 * @param threadCount amount of threads
 * @return vector containing coordinates for each thread
 */
static std::vector<Rect> MakeWork(int width, int height, int& threadCount);

int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::println("Usage: blur <input.bmp> <output.bmp> <threads> [radius]");
        return 1;
    }

    std::string input_file = argv[1];
    std::string output_file = argv[2];
    int threadCount;
    try {
        threadCount = std::stoi(argv[3]);
    } catch (std::invalid_argument &) {
        std::println("Error: {} is not a valid thread amount", argv[3]);
        return 2;
    } catch (std::out_of_range &) {
        std::println("Warning: thread count {} is too large", argv[3]);
        return 3;
    }

    int radius = 4;
    if (argc > 4)
        try {
            radius = std::stoi(argv[4]);
        } catch (std::invalid_argument &) {
            std::println("Warning: {} is not a valid radius", argv[4]);
        } catch (std::out_of_range &) {
            std::println("Warning: radius {} is too large", argv[4]);
        }

    int width, height, channels;

    uint8_t *data = stbi_load(
        input_file.c_str(),
        &width,
        &height,
        &channels,
        0
    );

    if (!data) {
        std::println("Error loading image: {}", stbi_failure_reason());
        return 4;
    }

    const Image src(width, height, channels);

    std::memcpy(
        src.pixels.get(),
        data,
        width * height * channels
    );

    stbi_image_free(data);

    auto dst = Image(src.width, src.height, src.channels);
    const auto work = MakeWork(src.width, src.height, threadCount);


    const auto start = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> threads;
        for (const auto &k: work) {
            threads.emplace_back(BlurRect, std::cref(src), std::ref(dst), std::cref(k), radius);
        }
    }
    const auto finish = std::chrono::steady_clock::now();

    if (!stbi_write_bmp(
        output_file.c_str(),
        dst.width,
        dst.height,
        dst.channels,
        dst.pixels.get()
    )) {
        std::println("Error while writing image.");
        return 5;
    }

    std::println("{},{},{},{}", threadCount,radius, std::thread::hardware_concurrency(),
        std::chrono::duration_cast<std::chrono::milliseconds>(finish - start));
    return 0;
}

// https://en.wikipedia.org/wiki/Box_blur
static void BlurRect(
    const Image &src,
    Image &dst,
    const Rect &rc,
    const int radius
) {
    if (src.width != dst.width || src.height != dst.height || src.channels != dst.channels)
        throw std::logic_error("parameters of source and destination do not match");

    const int width = src.width;
    const int height = src.height;
    const int channels = src.channels;

    for (int y = rc.y0; y < rc.y1; y++) {
        for (int x = rc.x0; x < rc.x1; x++) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(width - 1, x + radius);
            const int y0 = std::max(0, y - radius);
            const int y1 = std::min(height - 1, y + radius);

            uint64_t sums[4] = {};
            int count = 0;

            for (int sy = y0; sy <= y1; sy++) {
                for (int sx = x0; sx <= x1; sx++) {
                    const int index = (sy * width + sx) * channels;
                    for (int c = 0; c < channels; ++c) {
                        sums[c] += src.pixels[index + c];
                    }
                    count++;
                }
            }

            const int dstIndex = (y * width + x) * channels;
            for (int c = 0; c < channels; c++) {
                dst.pixels[dstIndex + c] = static_cast<uint8_t>(sums[c] / count);
            }
        }
    }
}


static std::vector<Rect> MakeWork(
    const int width,
    const int height,
    int& threadCount
) {
    if (threadCount <= 0 || height <= 0)
        throw std::invalid_argument("Invalid dimensions or thread count");
    threadCount = std::min(threadCount, height);

    std::vector<Rect> result;
    result.reserve(threadCount);

    const int baseHeight = height / threadCount;
    const int remainder = height % threadCount;

    int y = 0;

    for (int i = 0; i < threadCount; i++) {
        const int stripHeight = baseHeight + (i < remainder ? 1 : 0);

        result.push_back({
            .x0 = 0,
            .y0 = y,
            .x1 = width,
            .y1 = y + stripHeight
        });

        y += stripHeight;
    }

    return result;
}
