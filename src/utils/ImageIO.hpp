#pragma once

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <cctype>

namespace fa::utils {

inline int readJpegExifOrientation(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return 1;

    auto rd16be = [&]() -> int {
        unsigned char b[2];
        if (!in.read(reinterpret_cast<char*>(b), 2)) return -1;
        return (b[0] << 8) | b[1];
    };

    if (rd16be() != 0xFFD8) return 1;

    while (in) {
        int marker = rd16be();
        if (marker < 0) break;
        if ((marker & 0xFF00) != 0xFF00) break;
        if (marker == 0xFFDA || marker == 0xFFD9) break;

        int segLen = rd16be();
        if (segLen < 2) break;
        const int payload = segLen - 2;
        if (payload <= 0) continue;

        if (marker == 0xFFE1 && payload >= 14) {
            std::vector<char> buf(static_cast<size_t>(payload));
            if (!in.read(buf.data(), payload)) break;
            if (std::string(buf.data(), 4) != "Exif") continue;

            const unsigned char* exif = reinterpret_cast<unsigned char*>(buf.data() + 6);
            const int exifSize = payload - 6;
            if (exifSize < 8) continue;

            const bool be = (exif[0] == 'M' && exif[1] == 'M');
            if (!be && !(exif[0] == 'I' && exif[1] == 'I')) continue;

            auto u16 = [&](int off) -> int {
                if (off + 2 > exifSize) return -1;
                return be ? (exif[off] << 8) | exif[off + 1]
                          : (exif[off + 1] << 8) | exif[off];
            };
            auto u32 = [&](int off) -> uint32_t {
                if (off + 4 > exifSize) return 0;
                return be
                    ? (uint32_t(exif[off]) << 24) | (uint32_t(exif[off + 1]) << 16) |
                      (uint32_t(exif[off + 2]) << 8) | exif[off + 3]
                    : (uint32_t(exif[off + 3]) << 24) | (uint32_t(exif[off + 2]) << 16) |
                      (uint32_t(exif[off + 1]) << 8) | exif[off];
            };

            const uint32_t ifd0 = u32(4);
            if (static_cast<int>(ifd0) + 2 > exifSize) continue;
            const int entries = u16(static_cast<int>(ifd0));
            for (int i = 0; i < entries; ++i) {
                const int e = static_cast<int>(ifd0) + 2 + i * 12;
                if (e + 12 > exifSize) break;
                if (u16(e) == 0x0112) {
                    const int type = u16(e + 2);
                    int orient = (type == 3) ? u16(e + 8) : static_cast<int>(u32(e + 8));
                    if (orient >= 1 && orient <= 8) return orient;
                    return 1;
                }
            }
        } else {
            in.seekg(payload, std::ios::cur);
        }
    }
    return 1;
}

inline cv::Mat applyExifOrientationCopy(const cv::Mat& src, int orientation) {
    if (src.empty() || orientation <= 1) return src.clone();

    cv::Mat tmp, out;
    switch (orientation) {
        case 2:
            cv::flip(src, out, 1);
            break;
        case 3:
            cv::rotate(src, out, cv::ROTATE_180);
            break;
        case 4:
            cv::flip(src, out, 0);
            break;
        case 5:
            cv::transpose(src, tmp);
            cv::flip(tmp, out, 0);
            break;
        case 6:
            cv::rotate(src, out, cv::ROTATE_90_CLOCKWISE);
            break;
        case 7:
            cv::transpose(src, tmp);
            cv::flip(tmp, out, 1);
            break;
        case 8:
            cv::rotate(src, out, cv::ROTATE_90_COUNTERCLOCKWISE);
            break;
        default:
            out = src.clone();
            break;
    }
    return out.empty() ? src.clone() : out;
}

inline cv::Mat loadImageBgrRaw(const std::filesystem::path& path) {
    return cv::imread(path.string(), cv::IMREAD_COLOR);
}

inline cv::Mat loadImageBgr(const std::filesystem::path& path) {
    cv::Mat img = loadImageBgrRaw(path);
    if (img.empty()) return img;

    std::string low = path.extension().string();
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (low == ".jpg" || low == ".jpeg") {
        const int orient = readJpegExifOrientation(path);
        if (orient > 1) {
            cv::Mat fixed = applyExifOrientationCopy(img, orient);
            std::cout << "[IO] EXIF orientation=" << orient
                      << " " << img.cols << "x" << img.rows
                      << " -> " << fixed.cols << "x" << fixed.rows << '\n';
            return fixed;
        }
    }
    return img;
}

inline double limitMaxSide(cv::Mat& img, int maxSide) {
    const int m = std::max(img.cols, img.rows);
    if (m <= maxSide || maxSide <= 0) return 1.0;
    const double scale = static_cast<double>(maxSide) / static_cast<double>(m);
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    img = resized;
    return scale;
}

}
