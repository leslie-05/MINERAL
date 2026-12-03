// Disk-streaming, full-geography template retrieval and local lunar registration.
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <wincodec.h>
#include <wrl/client.h>
#else
#include <png.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(_WIN32) || defined(MINERAL_PORTABLE_FFT)
#define POCKETFFT_CACHE_SIZE 4
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"
#else
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <array>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr double radius = 1737400, pi = 3.141592653589793;
constexpr double metres_per_degree = radius * pi / 180;
constexpr double camera_width = 2048 * 5.5 / 70000.0;
constexpr int side = 512, exponent = 9, area = side * side, base = 128;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point started) {
    return std::chrono::duration<double, std::milli>(Clock::now() - started).count();
}

#ifdef _WIN32
PROCESS_MEMORY_COUNTERS memory() {
    PROCESS_MEMORY_COUNTERS info{};
    info.cb = sizeof(info);
    GetProcessMemoryInfo(GetCurrentProcess(), &info, info.cb);
    return info;
}

uint64_t rss() { return memory().WorkingSetSize; }
uint64_t peak() { return memory().PeakWorkingSetSize; }
#else
uint64_t rss() {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    const auto status = task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                                  reinterpret_cast<task_info_t>(&info), &count);
    return status == KERN_SUCCESS ? info.resident_size : 0;
}

uint64_t peak() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}
#endif

double longitude(double x) {
    return x - 360 * std::floor(x / 360);
}

double wrapped(double x) {
    return longitude(x + 180) - 180;
}

int panel(double x, double y) {
    return (y >= 0 ? 20 : 0) + static_cast<int>(longitude(x) / 18);
}

struct Image {
    int width, height;
    std::vector<uint8_t> pixels;

    Image(int w, int h) : width(w), height(h), pixels(static_cast<size_t>(w) * h) {}

    float sample(double x, double y) const {
        const int i = static_cast<int>(std::floor(x)), j = static_cast<int>(std::floor(y));
        if (i < 0 || j < 0 || i + 1 >= width || j + 1 >= height) return 0;
        const auto *p = pixels.data() + j * width + i;
        if (!p[0] || !p[1] || !p[width] || !p[width + 1]) return 0;
        const float u = x - i, v = y - j;
        return (1-v) * ((1-u)*p[0] + u*p[1]) + v * ((1-u)*p[width] + u*p[width+1]);
    }
};

bool valid_png_size(unsigned width, unsigned height, unsigned processing_size) {
    return width == height && width <= 2048 && width >= processing_size && width % processing_size == 0;
}

#ifdef _WIN32
void check_wic(HRESULT status, const char *operation, const std::string &path = {}) {
    if (SUCCEEDED(status)) return;
    std::ostringstream error;
    error << operation;
    if (!path.empty()) error << ": " << path;
    error << " (0x" << std::hex << static_cast<uint32_t>(status) << ')';
    throw std::runtime_error(error.str());
}

class ComApartment {
public:
    ComApartment() { check_wic(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "Could not initialize COM"); }
    ComApartment(const ComApartment &) = delete;
    ComApartment &operator=(const ComApartment &) = delete;
    ~ComApartment() { CoUninitialize(); }
};

Image decode_png(const std::string &path, int processing_size) {
    using Microsoft::WRL::ComPtr;
    ComPtr<IWICImagingFactory> factory;
    check_wic(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(factory.GetAddressOf())), "Could not initialize Windows PNG decoder");
    const auto filename = std::filesystem::u8path(path);
    ComPtr<IWICBitmapDecoder> decoder;
    check_wic(factory->CreateDecoderFromFilename(filename.c_str(), nullptr, GENERIC_READ,
                                                WICDecodeMetadataCacheOnDemand, decoder.GetAddressOf()),
              "Could not open PNG", path);
    GUID container;
    check_wic(decoder->GetContainerFormat(&container), "Could not identify image format", path);
    if (!IsEqualGUID(container, GUID_ContainerFormatPng)) throw std::runtime_error("Expected a PNG: " + path);
    ComPtr<IWICBitmapFrameDecode> frame;
    check_wic(decoder->GetFrame(0, frame.GetAddressOf()), "Could not read PNG frame", path);
    UINT width, height;
    check_wic(frame->GetSize(&width, &height), "Could not read PNG dimensions", path);
    if (!valid_png_size(width, height, processing_size)) {
        throw std::runtime_error("Expected a square PNG of at most 2048 px, divisible by processing size");
    }
    Image input(width, height);
    WICPixelFormatGUID format;
    check_wic(frame->GetPixelFormat(&format), "Could not read PNG pixel format", path);
    IWICBitmapSource *pixels = frame.Get();
    ComPtr<IWICFormatConverter> converter;
    if (!IsEqualGUID(format, GUID_WICPixelFormat8bppGray)) {
        check_wic(factory->CreateFormatConverter(converter.GetAddressOf()), "Could not create grayscale converter");
        check_wic(converter->Initialize(frame.Get(), GUID_WICPixelFormat8bppGray, WICBitmapDitherTypeNone,
                                       nullptr, 0, WICBitmapPaletteTypeCustom), "Could not convert PNG to grayscale", path);
        pixels = converter.Get();
    }
    check_wic(pixels->CopyPixels(nullptr, width, width * height, input.pixels.data()), "Could not decode PNG pixels", path);
    return input;
}
#else
Image decode_png(const std::string &path, int processing_size) {
    png_image info{};
    info.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&info, path.c_str())) {
        throw std::runtime_error(path + ": " + info.message);
    }
    if (!valid_png_size(info.width, info.height, processing_size)) {
        png_image_free(&info);
        throw std::runtime_error("Expected a square PNG of at most 2048 px, divisible by processing size");
    }
    info.format = PNG_FORMAT_GRAY;
    Image input(info.width, info.height);
    if (!png_image_finish_read(&info, nullptr, input.pixels.data(), 0, nullptr)) {
        const std::string error = info.message;
        png_image_free(&info);
        throw std::runtime_error(path + ": " + error);
    }
    return input;
}
#endif

Image load_png(const std::string &path, int processing_size) {
    auto input = decode_png(path, processing_size);
    if (processing_size == input.width) return input;
    Image output(processing_size, processing_size);
    const int factor = input.width / processing_size;
    for (int y = 0; y < processing_size; ++y) {
        for (int x = 0; x < processing_size; ++x) {
            unsigned sum = 0;
            for (int j = 0; j < factor; ++j) {
                const auto *p = input.pixels.data() + (y * factor + j) * input.width + x * factor;
                for (int i = 0; i < factor; ++i) sum += p[i];
            }
            output.pixels[y * processing_size + x] = (sum + factor * factor / 2) / (factor * factor);
        }
    }
    return output;
}

std::vector<float> resize(const Image &image, int w, int h) {
    const double dx = static_cast<double>(image.width) / w, dy = static_cast<double>(image.height) / h;
    std::vector<float> horizontal(static_cast<size_t>(image.height) * w), output(w * h);
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < w; ++x) {
            double sum = 0, lo = x * dx, hi = (x + 1) * dx;
            for (int i = std::floor(lo); i < std::min(image.width, static_cast<int>(std::ceil(hi))); ++i) {
                double weight = std::min(hi, i + 1.0) - std::max(lo, static_cast<double>(i));
                sum += weight * image.pixels[y * image.width + i];
            }
            horizontal[y * w + x] = sum / dx;
        }
    }
    for (int y = 0; y < h; ++y) {
        double lo = y * dy, hi = (y + 1) * dy;
        for (int j = std::floor(lo); j < std::min(image.height, static_cast<int>(std::ceil(hi))); ++j) {
            double weight = (std::min(hi, j + 1.0) - std::max(lo, static_cast<double>(j))) / dy;
            for (int x = 0; x < w; ++x) output[y * w + x] += weight * horizontal[j * w + x];
        }
    }
    return output;
}

std::vector<float> blur(const std::vector<float> &pixels, int n, int radius) {
    std::vector<float> output(n * n);
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            float sum = 0;
            for (int j = -radius; j <= radius; ++j)
                for (int i = -radius; i <= radius; ++i)
                    sum += pixels[std::clamp(y+j,0,n-1) * n + std::clamp(x+i,0,n-1)];
            output[y*n+x] = sum / ((2*radius+1) * (2*radius+1));
        }
    }
    return output;
}

std::vector<float> detail(const std::vector<float> &values, int n) {
    const auto smooth = blur(values,n,1), background = blur(smooth,n,3);
    std::vector<float> signal(n*n), squares(n*n);
    for (int i = 0; i < n*n; ++i) {
        signal[i] = smooth[i] - background[i];
        squares[i] = signal[i] * signal[i];
    }
    const auto variance = blur(squares,n,3);
    for (int i = 0; i < n*n; ++i)
        signal[i] = std::clamp(128 + 26 * signal[i] / std::sqrt(std::max(9.0f, variance[i])),1.0f,255.0f);
    return signal;
}

class Bank {
#ifdef _WIN32
    mutable std::ifstream file;
#else
    int fd;
#endif
    const bool packed;

    void read_bytes(uint8_t *destination, int count, int64_t offset) const {
#ifdef _WIN32
        file.seekg(offset);
        if (!file.read(reinterpret_cast<char *>(destination), count)) {
            throw std::runtime_error("Could not read atlas data");
        }
#else
        while (count) {
            const auto got = pread(fd, destination, count, offset);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) throw std::runtime_error("Could not read atlas data");
            count -= got;
            destination += got;
            offset += got;
        }
#endif
    }

    void read_row(uint8_t *destination, int count, int x, int y) const {
        if (!packed) {
            read_bytes(destination, count, static_cast<int64_t>(y)*width + x);
            return;
        }
        std::array<uint8_t,side/2+1> bytes;
        const int parity = x%2;
        read_bytes(bytes.data(), (count+parity+1)/2, static_cast<int64_t>(y)*(width/2) + x/2);
        for (int i = 0; i < count; ++i) {
            const int at = i+parity;
            destination[i] = (bytes[at/2] >> ((at%2)*4) & 15) * 16;
        }
    }

public:
    const int width, height;
    Bank(const std::string &path, int ppd, bool packed_pixels = false) :
#ifdef _WIN32
        file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate),
#else
        fd(open(path.c_str(), O_RDONLY)),
#endif
        packed(packed_pixels), width(360 * ppd), height(20 * ppd) {
        const int64_t expected = static_cast<int64_t>(width) * height / (packed ? 2 : 1);
#ifdef _WIN32
        if (!file) throw std::runtime_error("Could not open " + path);
        if (file.tellg() != expected) throw std::runtime_error("Unexpected atlas size " + path);
#else
        if (fd < 0) throw std::runtime_error("Could not open " + path);
        if (lseek(fd, 0, SEEK_END) != expected) {
            close(fd);
            throw std::runtime_error("Unexpected atlas size " + path);
        }
#endif
    }
    Bank(const Bank &) = delete;
    Bank &operator=(const Bank &) = delete;
#ifndef _WIN32
    ~Bank() { close(fd); }
#endif

    void read(Image &result, int x, int y) const {
        if (result.width > width || (packed && result.width > side)) throw std::runtime_error("Atlas read exceeds longitude circumference");
        const int left = (x % width + width) % width;
        const int first = std::min(width - left, result.width);
        for (int i = 0; i < result.height; ++i) {
            auto *p = result.pixels.data() + i * result.width;
            if (y + i < 0 || y + i >= height) {
                std::fill_n(p, result.width, 0);
                continue;
            }
            read_row(p, first, left, y+i);
            if (first < result.width) read_row(p + first, result.width - first, 0, y+i);
        }
    }
};

struct Complex {
    std::vector<float> real = std::vector<float>(area), imag = std::vector<float>(area);
#if !defined(_WIN32) && !defined(MINERAL_PORTABLE_FFT)
    DSPSplitComplex split() { return {real.data(), imag.data()}; }
#endif
};

class Fourier {
#if defined(_WIN32) || defined(MINERAL_PORTABLE_FFT)
    const pocketfft::shape_t shape{side, side};
    const pocketfft::stride_t strides{side * sizeof(std::complex<float>), sizeof(std::complex<float>)};
    const pocketfft::shape_t axes{0, 1};
    std::vector<std::complex<float>> buffer = std::vector<std::complex<float>>(area);
public:
    void apply(Complex &data, bool forward) {
        for (int i = 0; i < area; ++i) buffer[i] = {data.real[i], data.imag[i]};
        pocketfft::c2c(shape, strides, strides, axes, forward, buffer.data(), buffer.data(), 1.0f);
        for (int i = 0; i < area; ++i) {
            data.real[i] = buffer[i].real();
            data.imag[i] = buffer[i].imag();
        }
    }
#else
    FFTSetup setup = vDSP_create_fftsetup(exponent, kFFTRadix2);
public:
    Fourier() {
        if (!setup) throw std::runtime_error("Could not initialize FFT");
    }
    ~Fourier() { vDSP_destroy_fftsetup(setup); }
    void apply(Complex &data, bool forward) const {
        const auto split = data.split();
        vDSP_fft2d_zip(setup, &split, 1, 0, exponent, exponent,
                      forward ? kFFTDirection_Forward : kFFTDirection_Inverse);
    }
#endif
};

struct BoxSums {
    static constexpr int stride = side + 1;
    std::vector<int64_t> square = std::vector<int64_t>(stride * stride);
    std::vector<int32_t> sum = std::vector<int32_t>(stride * stride);
    std::vector<int32_t> valid = std::vector<int32_t>(stride * stride);

    void build(const Image &image) {
        for (int y = 1; y <= side; ++y) {
            int row_sum = 0, row_valid = 0;
            int64_t row_square = 0;
            for (int x = 1; x <= side; ++x) {
                const int p = image.pixels[(y-1) * side + x-1];
                row_sum += p;
                row_square += p * p;
                row_valid += p != 0;
                const int here = y * stride + x, up = here - stride;
                sum[here] = sum[up] + row_sum;
                square[here] = square[up] + row_square;
                valid[here] = valid[up] + row_valid;
            }
        }
    }

    template <class T>
    static T total(const std::vector<T> &values, int x, int y, int w, int h) {
        const int from = y * stride + x, to = from + h * stride;
        return values[to+w] - values[to] - values[from+w] + values[from];
    }
};

struct Candidate {
    double score = -2, lon = 0, lat = 0, altitude = 0;
    double rank = -2;
};

const std::array<int,5> levels{128,80,56,40,32};
const std::array<std::vector<double>,5> hypotheses{{
    {40,47,55,63}, {73,80,94}, {108,120,139}, {160,184}, {200}
}};

template<class T>
void trace_array(const std::filesystem::path &folder, const char *name, const std::vector<T> &values) {
    std::ofstream file(folder/name, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(T));
    if (!file) throw std::runtime_error(std::string("Could not write trace ") + name);
}

struct RetrievalTrace {
    const std::filesystem::path &folder;
    const Candidate &seed;
};

using PanelMask = std::array<bool, 40>;

PanelMask nearby(double lon, double lat) {
    const int home = panel(lon, lat), column = home % 20;
    std::vector<std::pair<double,int>> neighbours;
    for (int row = 0; row < 2; ++row) {
        for (int offset = -1; offset <= 1; ++offset) {
            const int other = (column+offset+20)%20;
            const int id = row*20+other;
            if (id == home) continue;
            const double dx = std::max(0.0, std::abs(wrapped(lon - (other*18+9))) - 9)
                              * std::cos(lat*pi/180);
            const double dy = std::max(0.0, std::abs(lat - (row*10-5)) - 5);
            neighbours.emplace_back(dx*dx+dy*dy,id);
        }
    }
    std::sort(neighbours.begin(), neighbours.end());
    PanelMask mask{};
    mask[home] = true;
    for (int i = 0; i < 3; ++i) mask[neighbours[i].second] = true;
    return mask;
}


class Matcher {
    Fourier fft;
    Complex target, correlation;
    BoxSums boxes;
    Image tile{side, side};
    double reference_ms = 0, matching_ms = 0;

    struct Template {
        Complex spectrum;
        int width;
        double altitude;
        double denominator_scale;
        std::vector<Candidate> peaks;
        std::array<Candidate,40> panels;
    };

    Template prepare(const Image &image, int ppd, double altitude, const RetrievalTrace *trace) {
        const int n = std::max(8, static_cast<int>(std::lround(altitude * 1000 * camera_width * ppd / metres_per_degree)));
        auto values = resize(image, n, n);
        if (trace) trace_array(trace->folder, "scaled.f32", values);
        values = detail(values, n);
        if (trace) trace_array(trace->folder, "detail.f32", values);
        double mean = 0, energy = 0;
        for (float value : values) mean += value;
        mean /= values.size();
        Template data{Complex{}, n, altitude, 0, {}, {}};
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                const double d = values[y * n + x] - mean;
                data.spectrum.real[y * side + x] = d;
                energy += d*d;
            }
        }
        if (energy < values.size() * 9) return data;
        data.denominator_scale = 1 / (area * std::sqrt(energy));
        fft.apply(data.spectrum, true);
        return data;
    }

    void target_spectrum() {
        for (int i = 0; i < area; ++i) target.real[i] = tile.pixels[i];
        std::fill(target.imag.begin(), target.imag.end(), 0);
        fft.apply(target, true);
        boxes.build(tile);
    }

    void correlate(Template &data) {
#if defined(_WIN32) || defined(MINERAL_PORTABLE_FFT)
        // Complex conjugate of the query times the target, matching vDSP_zvmul.
        for (int i = 0; i < area; ++i) {
            const float qr = data.spectrum.real[i], qi = data.spectrum.imag[i];
            const float tr = target.real[i], ti = target.imag[i];
            correlation.real[i] = qr * tr + qi * ti;
            correlation.imag[i] = qr * ti - qi * tr;
        }
#else
        const auto q = data.spectrum.split(), t = target.split(), c = correlation.split();
        vDSP_zvmul(&q, 1, &t, 1, &c, 1, area, -1);
#endif
        fft.apply(correlation, false);
    }

    static bool in_search(const PanelMask &includes, double left, double right, double low, double high) {
        for (int p = 0; p < 40; ++p) {
            if (!includes[p]) continue;
            if ((p < 20 && low >= 0) || (p >= 20 && high < 0)) continue;
            double distance = wrapped((left + right) / 2 - (18 * (p % 20) + 9));
            if (std::abs(distance) <= 9 + (right - left) / 2) return true;
        }
        return false;
    }

    void scan_tile(const Template &query, const std::vector<float> &numerator, double sign, int ppd, int x, int y, int max_x, int max_y, int offset,
                   const PanelMask &includes, std::vector<Candidate> &candidates, std::array<Candidate,40> &panels,
                   float *response) {
        Candidate first;
        const int n = query.width;
        const int count = n*n, minimum = std::ceil(.90*count);
        const double half = n / 2.0;
        for (int j = offset; j < max_y+offset; ++j) {
            const double lat = 10 - (y+j+half) / ppd;
            for (int i = offset; i < max_x+offset; ++i) {
                const double raw = numerator[j*side+i] * (sign * query.denominator_scale);
                if ((!response && raw <= 0) || BoxSums::total(boxes.valid, i, j, n, n) < minimum) continue;
                const double sum = BoxSums::total(boxes.sum, i, j, n, n);
                const double norm = BoxSums::total(boxes.square, i, j, n, n) - sum*sum/count;
                if (norm < 9*count || (!response && raw*raw < .09*norm)) continue;
                const double score = raw / std::sqrt(norm);
                if (!response && score <= .3) continue;
                const double lon = longitude((x+i+half)/ppd);
                const int p = panel(lon, lat);
                if (!includes[p]) continue;
                if (response) {
                    response[(j-offset)*max_x+i-offset] = score;
                    if (score <= .3) continue;
                }
                const Candidate point{score, lon, lat, query.altitude, score};
                if (score > panels[p].score) panels[p] = point;
                if (score > first.score) first = point;
            }
        }
        if (first.score >= .3) candidates.push_back(first);
    }

    void level(const Image &image, const Bank &bank, int ppd, const std::vector<double> &altitudes,
               const PanelMask &includes, std::vector<Candidate> &candidates, std::array<Candidate,40> &panels,
               const RetrievalTrace *trace = nullptr) {
        std::vector<Template> queries;
        int max_width = 0;
        for (double altitude : altitudes) {
            auto data = prepare(image, ppd, altitude, trace && trace->seed.altitude == altitude ? trace : nullptr);
            if (data.denominator_scale == 0) continue;
            max_width = std::max(max_width, data.width);
            queries.push_back(std::move(data));
        }
        if (queries.empty()) return;
        // The inverse transform returns two real-valued correlations in the
        // real and negated imaginary channels when two queries share a spectrum.
        for (size_t i = 1; i < queries.size(); i += 2) {
            auto &first = queries[i-1].spectrum, &second = queries[i].spectrum;
            for (int j = 0; j < area; ++j) {
                first.real[j] -= second.imag[j];
                first.imag[j] += second.real[j];
            }
            std::vector<float>().swap(second.real);
            std::vector<float>().swap(second.imag);
        }
        const int step = side - max_width + 1;
        const int halo = max_width / 2;
        for (int y = 0; y < bank.height; y += step) {
            const int max_y = std::min(step, bank.height-y);
            for (int x = 0; x < bank.width; x += step) {
                const int max_x = std::min(step, bank.width-x);
                if (trace) {
                    const auto &seed = trace->seed;
                    const auto seed_x = seed.lon*ppd + 1e-8, seed_y = (10-seed.lat)*ppd + 1e-8;
                    if (seed_x < x || seed_x >= x+max_x || seed_y < y || seed_y >= y+max_y) continue;
                }
                if (!in_search(includes, double(x)/ppd, double(x+max_x)/ppd,
                               10.0-double(y+max_y)/ppd, 10.0-double(y)/ppd)) continue;
                const auto read_started = Clock::now();
                bank.read(tile, x-halo, y-halo);
                reference_ms += elapsed(read_started);
                const auto match_started = Clock::now();
                target_spectrum();
                std::vector<float> response;
                if (trace) response.resize(max_x*max_y, std::numeric_limits<float>::quiet_NaN());
                for (size_t i = 0; i < queries.size(); i += 2) {
                    auto &first = queries[i];
                    correlate(first);
                    scan_tile(first, correlation.real, 1, ppd, x-halo, y-halo, max_x, max_y,
                              halo-first.width/2, includes, first.peaks, first.panels,
                              trace && trace->seed.altitude == first.altitude ? response.data() : nullptr);
                    if (i + 1 < queries.size()) {
                        auto &second = queries[i+1];
                        scan_tile(second, correlation.imag, -1, ppd, x-halo, y-halo, max_x, max_y,
                                  halo-second.width/2, includes, second.peaks, second.panels,
                                  trace && trace->seed.altitude == second.altitude ? response.data() : nullptr);
                    }
                }
                if (trace) {
                    trace_array(trace->folder, "tile.u8", tile.pixels);
                    trace_array(trace->folder, "response.f32", response);
                    std::ofstream meta(trace->folder/"retrieval.json");
                    meta << "{\"ppd\":" << ppd << ",\"width\":" << max_x << ",\"height\":" << max_y
                         << ",\"tile_side\":" << side << ",\"x\":" << x << ",\"y\":" << y << ",\"halo\":" << halo
                         << ",\"seed\":[" << std::setprecision(16) << trace->seed.lon << ',' << trace->seed.lat
                         << ',' << trace->seed.altitude << ',' << trace->seed.score << "]}\n";
                    if (!meta) throw std::runtime_error("Could not write retrieval trace metadata");
                    return;
                }
                matching_ms += elapsed(match_started);
            }
        }
        for (auto &trial : queries) {
            std::vector<double> background;
            for (const auto &p : trial.panels) if (p.score > .3) background.push_back(p.score);
            std::sort(background.begin(), background.end());
            const double cutoff = background.empty() ? .30 : background[(background.size()-1)*4/5];
            auto ranking = [cutoff](Candidate p) {
                p.rank = 1.24*p.score - cutoff;
                return p;
            };
            for (auto p : trial.peaks) candidates.push_back(ranking(p));
            for (size_t p = 0; p < panels.size(); ++p) {
                if (trial.panels[p].score < .3) continue;
                auto local = ranking(trial.panels[p]);
                if (local.rank > panels[p].rank) panels[p] = local;
                candidates.push_back(local);
            }
        }
    }

public:
    struct Retrieval {
        std::vector<Candidate> candidates;
        std::array<Candidate,40> panels;
        double reference_ms = 0, matching_ms = 0;
    };

    void trace_retrieval(const Image &image, const std::string &prefix, const PanelMask &includes,
                         const RetrievalTrace &trace) {
        for (size_t i = 0; i < levels.size(); ++i) {
            const auto &altitudes = hypotheses[i];
            if (std::find(altitudes.begin(), altitudes.end(), trace.seed.altitude) == altitudes.end()) continue;
            const int ppd = levels[i];
            Bank bank(prefix + (ppd == base ? "" : "_" + std::to_string(ppd)) + ".detail.p4", ppd, true);
            Retrieval unused;
            level(image, bank, ppd, altitudes, includes, unused.candidates, unused.panels, &trace);
            return;
        }
    }

    Retrieval search(const Image &image, const std::string &prefix, const PanelMask &includes) {
        Retrieval found;
        std::vector<Candidate> peaks;
        reference_ms = matching_ms = 0;
        for (size_t i = 0; i < levels.size(); ++i) {
            const int ppd = levels[i];
            Bank bank(prefix + (ppd == base ? "" : "_" + std::to_string(ppd))
                      + ".detail.p4", ppd, true);
            level(image, bank, ppd, hypotheses[i], includes, peaks, found.panels);
        }
        for (const auto &p : found.panels) if (p.score >= .3) peaks.push_back(p);
        std::sort(peaks.begin(), peaks.end(), [](const Candidate &a, const Candidate &b) { return a.rank > b.rank; });
        for (const auto &p : peaks) {
            bool duplicated = false;
            for (const auto &accepted : found.candidates)
                duplicated |= std::hypot(wrapped(p.lon - accepted.lon), p.lat - accepted.lat) < .12;
            if (!duplicated) found.candidates.push_back(p);
            if (found.candidates.size() == 70) break;
        }
        found.reference_ms = reference_ms;
        found.matching_ms = matching_ms;
        return found;
    }
};

#include "refine.hpp"

void json_candidates(const Matcher::Retrieval &result) {
    std::cout << "\"reference_ms\":" << result.reference_ms << ",\"matching_ms\":" << result.matching_ms
              << ",\"candidates\":[";
    bool first = true;
    for (const auto &p : result.candidates) {
        if (!first) std::cout << ',';
        std::cout << '[' << p.score << ',' << p.lon << ',' << p.lat << ',' << p.altitude << ']';
        first = false;
    }
    std::cout << "],\"panel_scores\":[";
    first = true;
    for (const auto &p : result.panels) {
        if (!first) std::cout << ',';
        std::cout << p.rank;
        first = false;
    }
    std::cout << ']';
}

void run(Matcher &matcher, const std::string &prefix, const std::string &path, int size,
         const std::optional<std::pair<double,double>> &prior, const std::string &trace_path = "") {
    const auto start = Clock::now();
    const auto baseline = rss();
    const auto image = load_png(path, size);
    const double load = elapsed(start);
    const auto loaded = rss();
    PanelMask includes;
    includes.fill(true);
    if (prior) includes = nearby(prior->first, prior->second);
    auto result = matcher.search(image, prefix, includes);
    const auto matched = rss();
    auto before_pose = Clock::now();
    auto fix = verify(image, prefix, result.candidates);
    double pose_ms = elapsed(before_pose), local_ms = 0;
    const auto localized = rss();
    const bool fallback = prior && !fix.accepted;
    double reference_ms = result.reference_ms, match_ms = result.matching_ms;
    if (fallback) {
        local_ms = elapsed(start) - load;
        includes.fill(true);
        result = matcher.search(image, prefix, includes);
        reference_ms += result.reference_ms;
        match_ms += result.matching_ms;
        before_pose = Clock::now();
        fix = verify(image, prefix, result.candidates);
        pose_ms += elapsed(before_pose);
    }
    result.reference_ms = reference_ms;
    result.matching_ms = match_ms;
    std::cout << std::setprecision(10) << "{\"load_ms\":" << load << ",\"total_ms\":" << elapsed(start)
              << ",\"pose_ms\":" << pose_ms << ",\"start_rss_bytes\":" << baseline
              << ",\"load_rss_bytes\":" << loaded << ",\"match_rss_bytes\":" << matched
              << ",\"pose_rss_bytes\":" << localized << ",\"peak_bytes\":" << peak()
              << ",\"local_failure\":" << (fallback ? "true" : "false")
              << ",\"local_failure_ms\":" << local_ms << ",\"method\":\""
              << (fallback ? "reacquisition" : prior ? "local" : "global") << "\",\"searched\":[";
    bool first = true;
    for (int i = 0; i < 40; ++i) {
        if (!includes[i]) continue;
        if (!first) std::cout << ',';
        std::cout << i;
        first = false;
    }
    std::cout << "],";
    json_candidates(result);
    json_fix(fix);
    std::cout << "}\n" << std::flush;
    if (!trace_path.empty()) {
        const auto folder = std::filesystem::u8path(trace_path);
        trace_array(folder, "binned.u8", image.pixels);
        if (!result.candidates.empty()) {
            const auto &seed = fix.accepted ? fix.seed : result.candidates.front();
            matcher.trace_retrieval(image, prefix, includes, {folder, seed});
            const Bank bank(prefix + ".bin", base);
            refine(image, bank, seed, &folder);
        }
    }
}

void request(Matcher &matcher, const std::string &prefix, const std::string &line, int size,
             const std::string &trace_path = "") {
    const auto tab = line.find('\t');
    std::optional<std::pair<double,double>> prior;
    if (tab != std::string::npos) {
        std::istringstream fields(line.substr(tab+1));
        double lon, lat;
        if (!(fields >> lon >> lat) || !std::isfinite(lon) || !std::isfinite(lat) || std::abs(lat) > 10)
            throw std::runtime_error("Expected prior longitude and latitude within atlas");
        prior = {lon,lat};
    }
    run(matcher, prefix, line.substr(0,tab), size, prior, trace_path);
}
int navigate(const std::string &prefix, const std::string &resolution, const std::string &file,
             const std::string &trace_path) {
    try {
        const int size = std::stoi(resolution);
        if (size != 512 && size != 1024 && size != 2048) throw std::runtime_error("Unsupported processing size");
#ifdef _WIN32
        const ComApartment apartment;
#endif
        Matcher matcher;
        if (file == "-") {
            if (!trace_path.empty()) throw std::runtime_error("Trace requires a single PNG input");
            std::string path;
            while (std::getline(std::cin, path)) if (!path.empty()) request(matcher, prefix, path, size);
        } else {
            request(matcher, prefix, file, size, trace_path);
        }
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
#endif
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: dense ATLAS_PREFIX SIZE PNG|- [TRACE_DIRECTORY]\n";
        return 2;
    }
#ifdef _WIN32
    return navigate(std::filesystem::path(argv[1]).u8string(), std::filesystem::path(argv[2]).u8string(),
                    std::filesystem::path(argv[3]).u8string(),
                    argc == 5 ? std::filesystem::path(argv[4]).u8string() : "");
#else
    return navigate(argv[1], argv[2], argv[3], argc == 5 ? argv[4] : "");
#endif
}
