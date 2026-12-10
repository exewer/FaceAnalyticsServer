#pragma once

#include "OnnxModelBase.hpp"
#include "../utils/ImagePreprocessing.hpp"
#include "../core/Types.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <opencv2/imgproc.hpp>

namespace fa::inference {

class EmotionPredictor : public OnnxModelBase {
public:
    EmotionPredictor(Ort::Env& env, const std::filesystem::path& modelPath)
        : OnnxModelBase(env, modelPath) {}

    fa::ClassificationResult predict(const cv::Mat& image,
                                      const std::array<cv::Point2f, 5>& landmarks,
                                      const cv::Rect& faceRect) {
        cv::Mat face = fa::preprocessing::alignFace(
            image, landmarks, cv::Size(64, 64), faceRect);

        cv::Mat gray;
        if (face.channels() == 3)
            cv::cvtColor(face, gray, cv::COLOR_BGR2GRAY);
        else
            gray = face;

        cv::Mat f32;
        gray.convertTo(f32, CV_32FC1);

        std::vector<float> tensor(static_cast<size_t>(64 * 64));
        std::memcpy(tensor.data(), f32.ptr<float>(0), tensor.size() * sizeof(float));
        std::vector<int64_t> dims = {1, 1, 64, 64};

        auto logits = runSingleInputSingleOutput(std::move(tensor), dims);
        if (logits.size() < kNumClasses) {
            throw std::runtime_error("EmotionPredictor(FER+): unexpected output size");
        }

        for (size_t i = 0; i < kNumClasses; ++i) {
            logits[i] += kLogitBias[i];
        }

        fa::preprocessing::softmaxInplace(logits);
        size_t idx = fa::preprocessing::argmax(logits.data(), kNumClasses);
        idx = correctCommonConfusions(idx, logits);

        return {kClassNames[idx], logits[idx]};
    }

private:
    static constexpr size_t kNumClasses = 8;
    static constexpr size_t kNeutral  = 0;
    static constexpr size_t kHappy    = 1;
    static constexpr size_t kSurprise = 2;
    static constexpr size_t kSad      = 3;
    static constexpr size_t kAngry    = 4;
    static constexpr size_t kDisgust  = 5;
    static constexpr size_t kFear     = 6;
    static constexpr size_t kContempt = 7;

    static inline const std::array<std::string, kNumClasses> kClassNames = {
        "Neutral", "Happy", "Surprise", "Sad",
        "Angry", "Disgust", "Fear", "Contempt"
    };

    static constexpr std::array<float, kNumClasses> kLogitBias = {
        -0.40f,  // Neutral
         0.00f,  // Happy
         0.00f,  // Surprise
         0.30f,  // Sad
         0.20f,  // Angry
         0.90f,  // Disgust
         0.60f,  // Fear
         3.20f,  // Contempt
    };

    static size_t correctCommonConfusions(size_t idx, const std::vector<float>& p) {
        if (idx == kSurprise && p[kFear] >= 0.12f
            && p[kFear] >= p[kSurprise] * 0.42f) {
            return kFear;
        }

        if (idx == kAngry && p[kDisgust] >= 0.10f
            && p[kDisgust] >= p[kAngry] * 0.40f) {
            return kDisgust;
        }

        if (idx == kSad && p[kDisgust] >= 0.12f
            && p[kDisgust] >= p[kSad] * 0.45f) {
            return kDisgust;
        }

        if (idx == kNeutral) {
            size_t alt = kSad;
            if (p[kDisgust] > p[alt]) alt = kDisgust;
            if (p[kFear] > p[alt]) alt = kFear;
            if (p[kContempt] > p[alt]) alt = kContempt;
            if (p[alt] >= 0.14f && p[alt] >= p[kNeutral] * 0.48f) {
                return alt;
            }
        }

        if (idx == kHappy && p[kSurprise] >= 0.14f
            && p[kSurprise] >= p[kHappy] * 0.45f) {
            return kSurprise;
        }

        if (idx == kHappy && p[kDisgust] >= 0.12f
            && p[kDisgust] >= p[kHappy] * 0.40f) {
            return kDisgust;
        }

        return idx;
    }
};

}
