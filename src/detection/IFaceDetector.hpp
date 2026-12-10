#pragma once

#include "../core/Types.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace fa::detection {

class IFaceDetector {
public:
    virtual ~IFaceDetector() = default;
    virtual std::vector<fa::FaceBox> detect(const cv::Mat& image) = 0;
};

}
