#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <array>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cmath>

namespace fa::preprocessing {

struct NormalizationParams {
    double     scale       = 1.0 / 255.0;
    cv::Scalar mean        = cv::Scalar(0, 0, 0);
    cv::Scalar std         = cv::Scalar(1, 1, 1);
    bool       swapRedBlue = true;
};

inline cv::Mat safeCrop(const cv::Mat& image, cv::Rect rect) {
    rect &= cv::Rect(0, 0, image.cols, image.rows);
    if (rect.width <= 0 || rect.height <= 0) {
        throw std::invalid_argument("safeCrop: face rectangle is outside image bounds");
    }
    return image(rect).clone();
}

inline cv::Mat estimateSimilarity2D(const std::vector<cv::Point2f>& src,
                                     const std::vector<cv::Point2f>& dst) {
    const size_t n = src.size();
    if (n < 2 || dst.size() != n) {
        return {};
    }

    cv::Point2f meanS(0.f, 0.f), meanD(0.f, 0.f);
    for (size_t i = 0; i < n; ++i) {
        meanS += src[i];
        meanD += dst[i];
    }
    meanS *= (1.f / static_cast<float>(n));
    meanD *= (1.f / static_cast<float>(n));

    double varS = 0.0;
    double cov00 = 0.0, cov01 = 0.0, cov10 = 0.0, cov11 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double sx = src[i].x - meanS.x;
        const double sy = src[i].y - meanS.y;
        const double dx = dst[i].x - meanD.x;
        const double dy = dst[i].y - meanD.y;
        varS  += sx * sx + sy * sy;
        cov00 += sx * dx;
        cov01 += sx * dy;
        cov10 += sy * dx;
        cov11 += sy * dy;
    }
    if (varS < 1e-12) return {};

    cv::Matx22d cov(cov00, cov01, cov10, cov11);
    cv::Matx22d U, Vt;
    cv::Vec2d w;
    cv::SVD::compute(cv::Mat(cov), w, U, Vt, cv::SVD::FULL_UV);

    cv::Matx22d R = cv::Matx22d(Vt.t()) * cv::Matx22d(U.t());

    if (R(0, 0) * R(1, 1) - R(0, 1) * R(1, 0) < 0) {
        Vt(1, 0) = -Vt(1, 0);
        Vt(1, 1) = -Vt(1, 1);
        R = cv::Matx22d(Vt.t()) * cv::Matx22d(U.t());
    }

    const double scale = (w[0] + w[1]) / varS;
    const double a = scale * R(0, 0);
    const double b = scale * R(0, 1);
    const double c = scale * R(1, 0);
    const double d = scale * R(1, 1);
    const double tx = meanD.x - (a * meanS.x + b * meanS.y);
    const double ty = meanD.y - (c * meanS.x + d * meanS.y);

    cv::Mat M = (cv::Mat_<double>(2, 3) << a, b, tx, c, d, ty);
    return M;
}

inline cv::Mat cropResizeFace(const cv::Mat& image,
                               cv::Rect rect,
                               cv::Size outputSize,
                               double marginX = 0.30,
                               double marginY = 0.35) {
    if (rect.width <= 0 || rect.height <= 0) {
        rect = cv::Rect(0, 0, image.cols, image.rows);
    }
    const int mx = static_cast<int>(rect.width  * marginX);
    const int my = static_cast<int>(rect.height * marginY);
    rect.x -= mx;
    rect.y -= my;
    rect.width  += 2 * mx;
    rect.height += 2 * my;
    rect &= cv::Rect(0, 0, image.cols, image.rows);
    if (rect.width <= 0 || rect.height <= 0) {
        rect = cv::Rect(0, 0, image.cols, image.rows);
    }
    cv::Mat out;
    cv::resize(image(rect), out, outputSize, 0, 0, cv::INTER_LINEAR);
    return out;
}

inline cv::Rect landmarksBoundingRect(const std::array<cv::Point2f, 5>& landmarks,
                                       int imgW, int imgH) {
    float minX = landmarks[0].x, maxX = landmarks[0].x;
    float minY = landmarks[0].y, maxY = landmarks[0].y;
    for (const auto& p : landmarks) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    const float w = maxX - minX;
    const float h = maxY - minY;
    minX -= 0.35f * w;
    maxX += 0.35f * w;
    minY -= 0.55f * h;
    maxY += 0.45f * h;
    cv::Rect r(static_cast<int>(std::floor(minX)),
               static_cast<int>(std::floor(minY)),
               static_cast<int>(std::ceil(maxX - minX)),
               static_cast<int>(std::ceil(maxY - minY)));
    r &= cv::Rect(0, 0, imgW, imgH);
    return r;
}

inline cv::Mat alignFace(const cv::Mat& image,
                          const std::array<cv::Point2f, 5>& landmarks,
                          cv::Size outputSize,
                          const cv::Rect& faceRect = {}) {
    auto bboxFallback = [&]() -> cv::Mat {
        cv::Rect r = faceRect;
        if (r.width <= 0 || r.height <= 0) {
            r = landmarksBoundingRect(landmarks, image.cols, image.rows);
        }
        if (r.width <= 0 || r.height <= 0) {
            r = cv::Rect(0, 0, image.cols, image.rows);
        }
        return cropResizeFace(image, r, outputSize, 0.25, 0.30);
    };

    static const std::array<cv::Point2f, 5> kReference112 = {
        cv::Point2f(38.2946f, 51.6963f),
        cv::Point2f(73.5318f, 51.5014f),
        cv::Point2f(56.0252f, 71.7366f),
        cv::Point2f(41.5493f, 92.3655f),
        cv::Point2f(70.7299f, 92.2041f),
    };

    const float scaleX = static_cast<float>(outputSize.width)  / 112.0f;
    const float scaleY = static_cast<float>(outputSize.height) / 112.0f;
    std::vector<cv::Point2f> dst;
    dst.reserve(5);
    for (const auto& p : kReference112) {
        dst.emplace_back(p.x * scaleX, p.y * scaleY);
    }
    const std::vector<cv::Point2f> src(landmarks.begin(), landmarks.end());

    const float dx = landmarks[1].x - landmarks[0].x;
    const float dy = landmarks[1].y - landmarks[0].y;
    const float eyeDist = std::sqrt(dx * dx + dy * dy);
    if (eyeDist < 8.f) {
        return bboxFallback();
    }

    cv::Mat transform = estimateSimilarity2D(src, dst);
    if (transform.empty()) {
        const std::vector<cv::Point2f> src2 = {src[0], src[1]};
        const std::vector<cv::Point2f> dst2 = {dst[0], dst[1]};
        transform = estimateSimilarity2D(src2, dst2);
    }
    if (transform.empty()) {
        return bboxFallback();
    }

    cv::Mat aligned;
    cv::warpAffine(image, aligned, transform, outputSize,
                   cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    if (aligned.empty()) {
        return bboxFallback();
    }
    return aligned;
}

inline std::vector<float> toChwTensor(const cv::Mat& face,
                                       cv::Size targetSize,
                                       bool forceGrayscale,
                                       const NormalizationParams& norm) {
    cv::Mat working = face.clone();

    if (forceGrayscale && working.channels() != 1) {
        cv::cvtColor(working, working, cv::COLOR_BGR2GRAY);
    } else if (!forceGrayscale && working.channels() == 1) {
        cv::cvtColor(working, working, cv::COLOR_GRAY2BGR);
    } else if (!forceGrayscale && norm.swapRedBlue && working.channels() == 3) {
        cv::cvtColor(working, working, cv::COLOR_BGR2RGB);
    }

    cv::resize(working, working, targetSize, 0, 0, cv::INTER_LINEAR);

    const int channels = forceGrayscale ? 1 : 3;
    working.convertTo(working, channels == 1 ? CV_32FC1 : CV_32FC3, 1.0);

    if (norm.mean != cv::Scalar(0, 0, 0)) {
        working -= norm.mean;
    }
    working *= norm.scale;

    if (norm.std != cv::Scalar(1, 1, 1)) {
        cv::Mat stdMat(working.size(), working.type(), norm.std);
        cv::divide(working, stdMat, working);
    }

    std::vector<float> tensor(static_cast<size_t>(channels) * targetSize.height * targetSize.width);
    if (channels == 1) {
        std::memcpy(tensor.data(), working.ptr<float>(0), tensor.size() * sizeof(float));
    } else {
        std::vector<cv::Mat> planes(3);
        cv::split(working, planes);
        const size_t planeSize = static_cast<size_t>(targetSize.width) * targetSize.height;
        for (int c = 0; c < 3; ++c) {
            std::memcpy(tensor.data() + c * planeSize, planes[c].ptr<float>(0),
                        planeSize * sizeof(float));
        }
    }
    return tensor;
}

inline size_t argmax(const float* data, size_t count) {
    size_t bestIdx = 0;
    float bestVal = data[0];
    for (size_t i = 1; i < count; ++i) {
        if (data[i] > bestVal) {
            bestVal = data[i];
            bestIdx = i;
        }
    }
    return bestIdx;
}

inline void softmaxInplace(std::vector<float>& logits) {
    const float maxLogit = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (float& v : logits) {
        v = static_cast<float>(std::exp(v - maxLogit));
        sum += v;
    }
    for (float& v : logits) {
        v = static_cast<float>(v / sum);
    }
}

}
