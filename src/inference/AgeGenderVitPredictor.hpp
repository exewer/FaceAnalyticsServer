#pragma once

#include "OnnxModelBase.hpp"
#include "../utils/ImagePreprocessing.hpp"
#include "../core/Types.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <opencv2/imgproc.hpp>

namespace fa::inference {

class AgeGenderVitPredictor : public OnnxModelBase {
public:
    AgeGenderVitPredictor(Ort::Env& env, const std::filesystem::path& modelPath)
        : OnnxModelBase(env, modelPath) {}
    std::pair<fa::ClassificationResult, int> predict(
        const cv::Mat& image,
        const cv::Rect& faceRect,
        const std::array<cv::Point2f, 5>& landmarks)
    {
        const cv::Size target(224, 224);

        cv::Mat face;
        try {
            face = fa::preprocessing::alignFace(image, landmarks, target);
        } catch (const std::exception&) {
            face = tightFaceCrop(image, faceRect);
        }

        fa::preprocessing::NormalizationParams norm;
        norm.scale       = 1.0 / 255.0;
        norm.mean        = cv::Scalar(0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0);
        norm.std         = cv::Scalar(0.229, 0.224, 0.225);
        norm.swapRedBlue = true;

        auto tensor = fa::preprocessing::toChwTensor(face, target, false, norm);
        std::vector<int64_t> dims = {1, 3, 224, 224};

        auto output = runSingleInputSingleOutput(std::move(tensor), dims);
        if (output.empty()) {
            throw std::runtime_error("AgeGender: empty model output");
        }

        int age = static_cast<int>(std::lround(output[0]));
        if (age < 0) age = 0;
        if (age > 100) age = 100;

        fa::ClassificationResult gender;
        if (output.size() >= 2) {
            const float gScore = output[1];
            if (gScore >= 0.5f) {
                gender.label = "Female";
                gender.confidence = (std::min)(1.0f, gScore);
            } else {
                gender.label = "Male";
                gender.confidence = (std::min)(1.0f, 1.0f - gScore);
            }
        } else {
            gender.label = "";
            gender.confidence = 0.0f;
        }

        return {gender, age};
    }

private:
    static cv::Mat tightFaceCrop(const cv::Mat& image, const cv::Rect& faceRect) {
        cv::Rect expanded = faceRect;
        const int mx = static_cast<int>(faceRect.width  * 0.12);
        const int my = static_cast<int>(faceRect.height * 0.15);
        expanded.x -= mx;
        expanded.y -= my;
        expanded.width  += 2 * mx;
        expanded.height += 2 * my;
        expanded &= cv::Rect(0, 0, image.cols, image.rows);
        if (expanded.width <= 0 || expanded.height <= 0) {
            throw std::runtime_error("AgeGender: empty face rect");
        }
        return image(expanded).clone();
    }
};

}
