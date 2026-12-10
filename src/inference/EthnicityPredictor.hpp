#pragma once

#include "OnnxModelBase.hpp"
#include "../utils/ImagePreprocessing.hpp"
#include "../core/Types.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace fa::inference {

struct FairFaceResult {
    fa::ClassificationResult ethnicity;
    fa::ClassificationResult gender;
    int         ageYears = 0;
    std::string ageLabel;
};

class EthnicityPredictor : public OnnxModelBase {
public:
    EthnicityPredictor(Ort::Env& env, const std::filesystem::path& modelPath)
        : OnnxModelBase(env, modelPath) {}

    FairFaceResult predictAll(const cv::Mat& image,
                               const std::array<cv::Point2f, 5>& landmarks,
                               const cv::Rect& faceRect) {
        const cv::Size targetSize = expectedInputSize(cv::Size(224, 224));
        const cv::Mat face = fa::preprocessing::alignFace(
            image, landmarks, targetSize, faceRect);

        fa::preprocessing::NormalizationParams norm;
        norm.scale       = 1.0 / 255.0;
        norm.mean        = cv::Scalar(0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0);
        norm.std         = cv::Scalar(0.229, 0.224, 0.225);
        norm.swapRedBlue = true;

        auto tensor = fa::preprocessing::toChwTensor(face, targetSize, false, norm);
        std::vector<int64_t> dims = {1, 3, targetSize.height, targetSize.width};

        auto outputs = runSingleInputMultiOutput(std::move(tensor), dims);
        if (outputs.size() < 3) {
            throw std::runtime_error("EthnicityPredictor: expected 3 outputs");
        }

        const int raceIdx   = clampIdx(static_cast<int>(std::lround(outputs[0][0])), 0, 6);
        const int genderIdx = clampIdx(static_cast<int>(std::lround(outputs[1][0])), 0, 1);
        const int ageIdx    = clampIdx(static_cast<int>(std::lround(outputs[2][0])), 0, 8);

        FairFaceResult r;
        r.ethnicity = {kRaceNames[static_cast<size_t>(raceIdx)], 1.0f};
        r.gender.label      = (genderIdx == 0) ? "Male" : "Female";
        r.gender.confidence = 1.0f;
        r.ageYears = kAgeBinMid[static_cast<size_t>(ageIdx)];
        r.ageLabel = kAgeBinLabel[static_cast<size_t>(ageIdx)];
        return r;
    }

    fa::ClassificationResult predict(const cv::Mat& image,
                                      const std::array<cv::Point2f, 5>& landmarks,
                                      const cv::Rect& faceRect) {
        return predictAll(image, landmarks, faceRect).ethnicity;
    }

private:
    static int clampIdx(int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }

    static inline const std::array<std::string, 7> kRaceNames = {
        "White", "Black", "Latino_Hispanic", "East Asian",
        "Southeast Asian", "Indian", "Middle Eastern"
    };
    static inline const std::array<int, 9> kAgeBinMid = {
        1, 6, 15, 25, 35, 45, 55, 65, 75
    };
    static inline const std::array<std::string, 9> kAgeBinLabel = {
        "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"
    };
};

}
