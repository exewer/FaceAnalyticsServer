#pragma once

#include <filesystem>
#include <chrono>
#include <thread>
#include <vector>
#include <set>
#include <string>
#include <atomic>
#include <cctype>

namespace fa::utils {

namespace fs = std::filesystem;

class FolderWatcher {
public:
    explicit FolderWatcher(fs::path inputDir, fs::path processedDir, std::chrono::milliseconds pollInterval = std::chrono::seconds(1)) 
    : inputDir_(std::move(inputDir)), processedDir_(std::move(processedDir)), pollInterval_(pollInterval) {
        fs::create_directories(inputDir_);
        fs::create_directories(processedDir_);
    }

    fs::path waitForNextImage(const std::atomic<bool>& keepRunning,
                               std::chrono::milliseconds settleDelay = std::chrono::milliseconds(300)) {
        while (keepRunning.load()) {
            for (const auto& entry : fs::directory_iterator(inputDir_)) {
                if (!entry.is_regular_file()) continue;
                if (!isSupportedImage(entry.path())) continue;

                const fs::path path = entry.path();
                if (handedOut_.count(path.string()) > 0) continue;

                std::this_thread::sleep_for(settleDelay);
                handedOut_.insert(path.string());
                return path;
            }
            std::this_thread::sleep_for(pollInterval_);
        }
        return {};
    }

    void markProcessed(const fs::path& sourceFile) {
        const fs::path target = processedDir_ / sourceFile.filename();
        std::error_code ec;
        fs::rename(sourceFile, target, ec);
        if (ec) {
            fs::copy_file(sourceFile, target, fs::copy_options::overwrite_existing, ec);
            fs::remove(sourceFile, ec);
        }
        handedOut_.erase(sourceFile.string());
    }

private:
    static bool isSupportedImage(const fs::path& path) {
        static const std::set<std::string> kExtensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"
        };
        auto ext = path.extension().string();
        for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return kExtensions.count(ext) > 0;
    }

    fs::path inputDir_;
    fs::path processedDir_;
    std::chrono::milliseconds pollInterval_;
    std::set<std::string> handedOut_;
};

}
