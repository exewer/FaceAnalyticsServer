#pragma once

#include "IFaceDetector.hpp"

#include <opencv2/objdetect.hpp>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace fa::detection {

class YuNetFaceDetector : public IFaceDetector {
public:
    explicit YuNetFaceDetector(const std::filesystem::path& modelPath,
                                float scoreThreshold = 0.75f,
                                float nmsThreshold = 0.3f,
                                int topK = 5000,
                                int minFaceSizePx = 40,
                                float dedupIouThreshold = 0.4f)
        : minFaceSizePx_(minFaceSizePx)
        , dedupIouThreshold_(dedupIouThreshold)
    {
        if (!std::filesystem::exists(modelPath)) {
            throw std::runtime_error("YuNet model not found: " + modelPath.string());
        }
        detector_ = cv::FaceDetectorYN::create(modelPath.string(), "", cv::Size(320, 320),
            scoreThreshold, nmsThreshold, topK);

        std::cout << "[YuNet] Loaded " << modelPath.filename().string()
                  << " (score=" << scoreThreshold
                  << ", minFace=" << minFaceSizePx << "px)\n";
    }

    std::vector<fa::FaceBox> detect(const cv::Mat& image) override {
        if (image.empty()) {
            throw std::invalid_argument("YuNetFaceDetector::detect: empty image");
        }

        detector_->setInputSize(image.size());

        cv::Mat facesMat;
        detector_->detect(image, facesMat);

        std::vector<fa::FaceBox> candidates;
        candidates.reserve(static_cast<size_t>(facesMat.rows));

        for (int i = 0; i < facesMat.rows; ++i) {
            const int x = static_cast<int>(facesMat.at<float>(i, 0));
            const int y = static_cast<int>(facesMat.at<float>(i, 1));
            const int w = static_cast<int>(facesMat.at<float>(i, 2));
            const int h = static_cast<int>(facesMat.at<float>(i, 3));
            const float score = facesMat.at<float>(i, 14);

            cv::Rect rect(x, y, w, h);
            rect &= cv::Rect(0, 0, image.cols, image.rows);
            if (rect.width <= 0 || rect.height <= 0) continue;
            if (std::max(rect.width, rect.height) < minFaceSizePx_) continue;

            fa::FaceBox box{rect, score};
            for (int p = 0; p < 5; ++p) {
                box.landmarks[static_cast<size_t>(p)] = cv::Point2f(
                    facesMat.at<float>(i, 4 + p * 2),
                    facesMat.at<float>(i, 5 + p * 2));
            }
            box.hasLandmarks = true;
            candidates.push_back(box);
        }
        return suppressOverlapping(std::move(candidates));
    }

private:
    std::vector<fa::FaceBox> suppressOverlapping(std::vector<fa::FaceBox> boxes) const {
        std::sort(boxes.begin(), boxes.end(),
                  [](const fa::FaceBox& a, const fa::FaceBox& b) {
                      return a.confidence > b.confidence;
                  });

        std::vector<fa::FaceBox> kept;
        kept.reserve(boxes.size());
        for (const auto& candidate : boxes) {
            const bool overlaps = std::any_of(
                kept.begin(), kept.end(), [&](const fa::FaceBox& existing) {
                    return intersectionOverUnion(candidate.rect, existing.rect) > dedupIouThreshold_;
                });
            if (!overlaps) kept.push_back(candidate);
        }
        return kept;
    }

    static float intersectionOverUnion(const cv::Rect& a, const cv::Rect& b) {
        const cv::Rect inter = a & b;
        const float interArea = static_cast<float>(inter.area());
        if (interArea <= 0.0f) return 0.0f;
        const float unionArea = static_cast<float>(a.area() + b.area()) - interArea;
        return unionArea > 0.0f ? interArea / unionArea : 0.0f;
    }

    cv::Ptr<cv::FaceDetectorYN> detector_;
    int minFaceSizePx_;
    float dedupIouThreshold_;
};

}
