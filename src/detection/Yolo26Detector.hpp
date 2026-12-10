#pragma once

#include "../core/Types.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>

namespace fa::detection {

class Yolo26Detector {
public:
    Yolo26Detector(const std::filesystem::path& modelPath, float confThreshold = 0.25f, float iouThreshold = 0.45f, int inputSize = 640)
        : confThreshold_(confThreshold), iouThreshold_(iouThreshold), inputSize_(inputSize)
    {
        if (!std::filesystem::exists(modelPath)) {
            throw std::runtime_error("YOLO model not found: " + modelPath.string());
        }
        net_ = cv::dnn::readNetFromONNX(modelPath.string());
        if (net_.empty()) {
            throw std::runtime_error("Failed to load YOLO ONNX: " + modelPath.string());
        }
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[YOLO] Loaded " << modelPath.filename().string()
                  << " (conf=" << confThreshold_ << " iou=" << iouThreshold_
                  << " size=" << inputSize_ << ")\n";
    }

    std::vector<fa::ObjectDetection> detect(const cv::Mat& image) {
        if (image.empty()) return {};

        std::lock_guard<std::mutex> lock(mutex_);

        cv::Mat blob;
        const Letterbox lb = makeLetterboxBlob(image, blob, inputSize_);

        net_.setInput(blob);
        std::vector<cv::Mat> outputs;
        net_.forward(outputs, net_.getUnconnectedOutLayersNames());
        if (outputs.empty()) return {};

        return postprocess(outputs[0], image.cols, image.rows, lb);
    }

    static const std::vector<std::string>& cocoNames() { return kCoco80; }

private:
    struct Letterbox {
        float scale = 1.f;
        int   xOffset = 0;
        int   yOffset = 0;
    };

    static Letterbox makeLetterboxBlob(const cv::Mat& image, cv::Mat& blob, int inputSize) {
        const float scale = std::min(static_cast<float>(inputSize) / image.cols,
                                     static_cast<float>(inputSize) / image.rows);
        const int newW = static_cast<int>(std::round(image.cols * scale));
        const int newH = static_cast<int>(std::round(image.rows * scale));
        const int xOff = (inputSize - newW) / 2;
        const int yOff = (inputSize - newH) / 2;

        cv::Mat canvas(inputSize, inputSize, CV_8UC3, cv::Scalar(114, 114, 114));
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
        resized.copyTo(canvas(cv::Rect(xOff, yOff, newW, newH)));

        cv::dnn::blobFromImage(canvas, blob, 1.0 / 255.0, cv::Size(inputSize, inputSize), cv::Scalar(), true, false);
        return {scale, xOff, yOff};
    }

    std::vector<fa::ObjectDetection> postprocess(const cv::Mat& out,
                                                   int origW, int origH,
                                                   const Letterbox& lb) {
        cv::Mat pred = out;
        if (pred.dims == 3) {
            pred = pred.reshape(1, {pred.size[1], pred.size[2]});
        } else if (pred.dims == 2) {
        } else {
            std::cerr << "[YOLO] Unexpected output dims=" << pred.dims << '\n';
            return {};
        }

        const int rows = pred.rows;
        const int cols = pred.cols;

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> classIds;

        if (cols == 6 || (rows == 6 && cols > 6)) {
            cv::Mat m = pred;
            if (rows == 6 && cols > 6) {
                m = pred.t();
            }
            for (int i = 0; i < m.rows; ++i) {
                const float* p = m.ptr<float>(i);
                const float sc = p[4];
                if (sc < confThreshold_) continue;
                const int cls = static_cast<int>(p[5]);
                if (cls < 0 || cls >= static_cast<int>(kCoco80.size())) continue;

                float x1 = (p[0] - lb.xOffset) / lb.scale;
                float y1 = (p[1] - lb.yOffset) / lb.scale;
                float x2 = (p[2] - lb.xOffset) / lb.scale;
                float y2 = (p[3] - lb.yOffset) / lb.scale;
                x1 = std::clamp(x1, 0.f, static_cast<float>(origW));
                y1 = std::clamp(y1, 0.f, static_cast<float>(origH));
                x2 = std::clamp(x2, 0.f, static_cast<float>(origW));
                y2 = std::clamp(y2, 0.f, static_cast<float>(origH));
                const int w = static_cast<int>(std::round(x2 - x1));
                const int h = static_cast<int>(std::round(y2 - y1));
                if (w <= 1 || h <= 1) continue;

                boxes.emplace_back(static_cast<int>(std::round(x1)),
                                   static_cast<int>(std::round(y1)), w, h);
                scores.push_back(sc);
                classIds.push_back(cls);
            }
            return nmsPack(boxes, scores, classIds);
        }

        int numAttrs = rows;
        int numPreds = cols;
        bool transposed = false;
        if (rows < cols && rows <= 84 + 16) {
            transposed = false;
        } else if (cols <= 84 + 16) {
            numAttrs = cols;
            numPreds = rows;
            transposed = true;
        }

        const int numClasses = numAttrs - 4;
        if (numClasses < 1) {
            std::cerr << "[YOLO] Cannot parse output shape " << rows << "x" << cols << '\n';
            return {};
        }

        auto at = [&](int attr, int pi) -> float {
            if (!transposed) return pred.at<float>(attr, pi);
            return pred.at<float>(pi, attr);
        };

        for (int i = 0; i < numPreds; ++i) {
            int bestCls = 0;
            float bestSc = at(4, i);
            for (int c = 1; c < numClasses; ++c) {
                const float s = at(4 + c, i);
                if (s > bestSc) {
                    bestSc = s;
                    bestCls = c;
                }
            }
            if (bestSc < confThreshold_) continue;
            if (bestCls < 0 || bestCls >= static_cast<int>(kCoco80.size())) continue;

            const float cx = at(0, i);
            const float cy = at(1, i);
            const float bw = at(2, i);
            const float bh = at(3, i);

            float x1 = (cx - bw * 0.5f - lb.xOffset) / lb.scale;
            float y1 = (cy - bh * 0.5f - lb.yOffset) / lb.scale;
            float x2 = (cx + bw * 0.5f - lb.xOffset) / lb.scale;
            float y2 = (cy + bh * 0.5f - lb.yOffset) / lb.scale;
            x1 = std::clamp(x1, 0.f, static_cast<float>(origW));
            y1 = std::clamp(y1, 0.f, static_cast<float>(origH));
            x2 = std::clamp(x2, 0.f, static_cast<float>(origW));
            y2 = std::clamp(y2, 0.f, static_cast<float>(origH));
            const int w = static_cast<int>(std::round(x2 - x1));
            const int h = static_cast<int>(std::round(y2 - y1));
            if (w <= 1 || h <= 1) continue;

            boxes.emplace_back(static_cast<int>(std::round(x1)),
                               static_cast<int>(std::round(y1)), w, h);
            scores.push_back(bestSc);
            classIds.push_back(bestCls);
        }

        return nmsPack(boxes, scores, classIds);
    }

    std::vector<fa::ObjectDetection> nmsPack(const std::vector<cv::Rect>& boxes,
                                               const std::vector<float>& scores,
                                               const std::vector<int>& classIds) {
        std::vector<fa::ObjectDetection> result;
        if (boxes.empty()) return result;

        std::vector<int> uniqueCls = classIds;
        std::sort(uniqueCls.begin(), uniqueCls.end());
        uniqueCls.erase(std::unique(uniqueCls.begin(), uniqueCls.end()), uniqueCls.end());

        for (int cls : uniqueCls) {
            std::vector<cv::Rect> cb;
            std::vector<float> cs;
            std::vector<int> idx;
            for (size_t i = 0; i < boxes.size(); ++i) {
                if (classIds[i] != cls) continue;
                cb.push_back(boxes[i]);
                cs.push_back(scores[i]);
                idx.push_back(static_cast<int>(i));
            }
            if (cb.empty()) continue;

            std::vector<int> keep;
            cv::dnn::NMSBoxes(cb, cs, confThreshold_, iouThreshold_, keep);
            for (int k : keep) {
                fa::ObjectDetection d;
                d.box = cb[static_cast<size_t>(k)];
                d.confidence = cs[static_cast<size_t>(k)];
                d.classId = cls;
                d.className = (cls >= 0 && cls < static_cast<int>(kCoco80.size()))
                                  ? kCoco80[static_cast<size_t>(cls)]
                                  : ("class_" + std::to_string(cls));
                d.isPerson = (cls == 0);
                result.push_back(std::move(d));
            }
        }
        return result;
    }

    static inline const std::vector<std::string> kCoco80 = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
        "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };

    cv::dnn::Net net_;
    float confThreshold_;
    float iouThreshold_;
    int   inputSize_;
    std::mutex mutex_;
};

}
