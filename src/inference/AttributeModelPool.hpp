#pragma once

#include "AgeGenderVitPredictor.hpp"
#include "EmotionPredictor.hpp"
#include "EthnicityPredictor.hpp"

#include <onnxruntime_cxx_api.h>

#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace fa::inference {

class AttributeModelPool {
public:
    AttributeModelPool(Ort::Env& env,
                       const std::filesystem::path& agePath,
                       const std::filesystem::path& fairfacePath,
                       const std::filesystem::path& emotionPath,
                       int replicas)
        : replicas_(std::max(1, replicas))
    {
        age_.reserve(static_cast<size_t>(replicas_));
        eth_.reserve(static_cast<size_t>(replicas_));
        emo_.reserve(static_cast<size_t>(replicas_));

        for (int i = 0; i < replicas_; ++i) {
            age_.push_back(std::make_unique<AgeGenderVitPredictor>(env, agePath));
            eth_.push_back(std::make_unique<EthnicityPredictor>(env, fairfacePath));
            emo_.push_back(std::make_unique<EmotionPredictor>(env, emotionPath));
            free_.push(i);
        }
        std::cout << "[Pool] attribute model replicas: " << replicas_
                  << " (max parallel faces = " << replicas_ << ")\n";
    }

    AttributeModelPool(const AttributeModelPool&) = delete;
    AttributeModelPool& operator=(const AttributeModelPool&) = delete;

    [[nodiscard]] int replicas() const { return replicas_; }

    class Lease {
    public:
        Lease(AttributeModelPool* pool, int idx) : pool_(pool), idx_(idx) {}
        ~Lease() {
            if (pool_ && idx_ >= 0) pool_->release(idx_);
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : pool_(o.pool_), idx_(o.idx_) {
            o.pool_ = nullptr;
            o.idx_ = -1;
        }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                if (pool_ && idx_ >= 0) pool_->release(idx_);
                pool_ = o.pool_;
                idx_ = o.idx_;
                o.pool_ = nullptr;
                o.idx_ = -1;
            }
            return *this;
        }

        AgeGenderVitPredictor& age() { return *pool_->age_[static_cast<size_t>(idx_)]; }
        EthnicityPredictor&    eth() { return *pool_->eth_[static_cast<size_t>(idx_)]; }
        EmotionPredictor&      emo() { return *pool_->emo_[static_cast<size_t>(idx_)]; }

    private:
        AttributeModelPool* pool_ = nullptr;
        int idx_ = -1;
    };

    Lease acquire() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return !free_.empty(); });
        const int idx = free_.front();
        free_.pop();
        return Lease(this, idx);
    }

private:
    void release(int idx) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            free_.push(idx);
        }
        cv_.notify_one();
    }

    int replicas_;
    std::vector<std::unique_ptr<AgeGenderVitPredictor>> age_;
    std::vector<std::unique_ptr<EthnicityPredictor>>    eth_;
    std::vector<std::unique_ptr<EmotionPredictor>>      emo_;
    std::queue<int> free_;
    std::mutex mutex_;
    std::condition_variable cv_;
};

}
