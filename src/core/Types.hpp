#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <string>

namespace fa {

struct FaceBox {
    cv::Rect rect;
    float    confidence = 0.0f;
    std::array<cv::Point2f, 5> landmarks{};
    bool hasLandmarks = false;
};

struct ClassificationResult {
    std::string label;
    float       confidence = 0.0f;
};

struct PersonAnalysis {
    FaceBox               box;
    std::string           nickname;
    std::string           sourceFile;
    ClassificationResult  gender;
    int                   age = 0;
    std::string           ageLabel;
    ClassificationResult  ethnicity;
    ClassificationResult  emotion;
};

struct ObjectDetection {
    cv::Rect    box;
    float       confidence = 0.0f;
    int         classId = -1;
    std::string className;
    bool        isPerson = false;
};

}
