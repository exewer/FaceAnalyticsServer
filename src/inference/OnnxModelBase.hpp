#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fa::inference {

class OnnxModelBase {
public:
    /// @param numThreads
    OnnxModelBase(Ort::Env& env,
                  const std::filesystem::path& modelPath,
                  int numThreads = 1) {
        if (!std::filesystem::exists(modelPath)) {
            throw std::runtime_error("ONNX model not found: " + modelPath.string());
        }

        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(numThreads);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        session_ = std::make_unique<Ort::Session>(env, modelPath.wstring().c_str(), options);
#else
        session_ = std::make_unique<Ort::Session>(env, modelPath.string().c_str(), options);
#endif

        Ort::AllocatorWithDefaultOptions allocator;

        const size_t inCnt = session_->GetInputCount();
        inputNames_.reserve(inCnt);
        inputShapes_.reserve(inCnt);

        std::cout << "[ONNX] " << modelPath.filename().string() << " [CPU]: ";
        for (size_t i = 0; i < inCnt; ++i) {
            auto nameAlloc = session_->GetInputNameAllocated(i, allocator);
            inputNames_.emplace_back(nameAlloc.get());
            auto shape = session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
            inputShapes_.push_back(shape);

            if (i == 0) {
                std::cout << "in \"" << inputNames_.back() << "\" [";
                for (size_t d = 0; d < shape.size(); ++d)
                    std::cout << shape[d] << (d + 1 < shape.size() ? "," : "");
                std::cout << "]";
            }
        }

        const size_t outCnt = session_->GetOutputCount();
        outputNames_.reserve(outCnt);
        std::cout << ", outs: ";
        for (size_t i = 0; i < outCnt; ++i) {
            auto nameAlloc = session_->GetOutputNameAllocated(i, allocator);
            outputNames_.emplace_back(nameAlloc.get());
            auto typeInfo = session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
            const auto et = typeInfo.GetElementType();
            std::cout << "\"" << outputNames_.back() << "\"";
            if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) std::cout << "(f32)";
            else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) std::cout << "(i64)";
            else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) std::cout << "(i32)";
            if (i + 1 < outCnt) std::cout << ", ";
        }
        std::cout << '\n';

        if (!inputShapes_.empty()) {
            inputShape_ = inputShapes_.front();
        }
    }

    virtual ~OnnxModelBase() = default;
    OnnxModelBase(const OnnxModelBase&) = delete;
    OnnxModelBase& operator=(const OnnxModelBase&) = delete;

    [[nodiscard]] cv::Size expectedInputSize(cv::Size fallback) const {
        if (inputShape_.size() >= 4) {
            const int h = static_cast<int>(inputShape_[2]);
            const int w = static_cast<int>(inputShape_[3]);
            if (h > 0 && w > 0) return {w, h};
        }
        return fallback;
    }

protected:
    std::vector<Ort::Value> run(std::vector<Ort::Value>&& inputs) const {
        std::vector<const char*> inNames;
        inNames.reserve(inputNames_.size());
        for (const auto& n : inputNames_) inNames.push_back(n.c_str());

        std::vector<const char*> outNames;
        outNames.reserve(outputNames_.size());
        for (const auto& n : outputNames_) outNames.push_back(n.c_str());

        std::lock_guard<std::mutex> lock(runMutex_);
        return session_->Run(Ort::RunOptions{nullptr},
                             inNames.data(), inputs.data(), inputs.size(),
                             outNames.data(), outNames.size());
    }

    std::vector<float> runSingleInputSingleOutput(std::vector<float> tensor,
                                                    const std::vector<int64_t>& dims) const {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            mem, tensor.data(), tensor.size(), dims.data(), dims.size());

        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(inputTensor));
        auto outputs = run(std::move(inputs));
        if (outputs.empty()) return {};
        return tensorToFloatVector(outputs[0]);
    }

    std::vector<std::vector<float>> runSingleInputMultiOutput(
        std::vector<float> tensor,
        const std::vector<int64_t>& dims) const
    {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            mem, tensor.data(), tensor.size(), dims.data(), dims.size());

        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(inputTensor));
        auto outputs = run(std::move(inputs));
        std::vector<std::vector<float>> result;
        result.reserve(outputs.size());
        for (auto& out : outputs) {
            result.push_back(tensorToFloatVector(out));
        }
        return result;
    }

    static std::vector<float> tensorToFloatVector(Ort::Value& value) {
        const auto info = value.GetTensorTypeAndShapeInfo();
        const size_t n = info.GetElementCount();
        const auto et = info.GetElementType();

        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const float* data = value.GetTensorData<float>();
            return std::vector<float>(data, data + n);
        }
        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
            const int64_t* data = value.GetTensorData<int64_t>();
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i)
                out[i] = static_cast<float>(data[i]);
            return out;
        }
        if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) {
            const int32_t* data = value.GetTensorData<int32_t>();
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i)
                out[i] = static_cast<float>(data[i]);
            return out;
        }
        throw std::runtime_error("OnnxModelBase: unsupported output element type");
    }

    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> inputNames_;
    std::vector<std::string> outputNames_;
    std::vector<std::vector<int64_t>> inputShapes_;
    std::vector<int64_t> inputShape_;
    mutable std::mutex runMutex_;
};

}
