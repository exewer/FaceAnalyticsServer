// ============================================================================
// main.cpp — Face Analytics Server
// Stage I NIR: folder watcher (file) + HTTP server (phone over Wi-Fi)
// ----------------------------------------------------------------------------

// IMPORTANT (Windows): include winsock2 BEFORE any header that may pull winsock.h
// (otherwise MSVC: sockaddr redefinition / winsock vs winsock2 conflict with cpp-httplib)
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

#include "core/Types.hpp"
#include "core/AppConfig.hpp"
#include "detection/YuNetFaceDetector.hpp"
#include "detection/Yolo26Detector.hpp"
#include "inference/EthnicityPredictor.hpp"
#include "inference/EmotionPredictor.hpp"
#include "inference/AgeGenderVitPredictor.hpp"
#include "storage/SqliteRepository.hpp"
#include "utils/FolderWatcher.hpp"
#include "app/PhotoAnalyticsPipeline.hpp"
#include "net/HttpServer.hpp"

#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>
#include <memory>

namespace fs = std::filesystem;

namespace {

std::atomic<bool> g_keepRunning{true};

void handleSigint(int) {
    g_keepRunning.store(false);
    std::cout << "\n[Server] Stop signal received...\n";
}

void setupUtf8Console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

fs::path exeDir() {
#ifdef _WIN32
    char buf[MAX_PATH]{};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path();
#else
    std::error_code ec;
    auto p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) return p.parent_path();
    return fs::current_path();
#endif
}

fs::path findProjectRoot(const fs::path& start) {
    fs::path cur = start;
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(cur / "models") || fs::exists(cur / "config.json")) {
            return fs::weakly_canonical(cur);
        }
        if (!cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    return fs::weakly_canonical(start);
}

void processExistingImages(fa::app::PhotoAnalyticsPipeline& pipeline,
                            fa::utils::FolderWatcher& watcher,
                            const fs::path& inputDir) {
    if (!fs::exists(inputDir)) return;
    std::vector<fs::path> pending;
    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file()) pending.push_back(entry.path());
    }
    for (const auto& path : pending) {
        if (!g_keepRunning.load()) break;
        std::cout << "[STARTUP] " << path.filename().string() << '\n';
        pipeline.processImage(path);
        watcher.markProcessed(path);
    }
}

}  // namespace

int main() {
    setupUtf8Console();
    std::signal(SIGINT, handleSigint);

    const fs::path projectRoot = findProjectRoot(exeDir());
    fa::AppConfig config(projectRoot);

    fs::create_directories(config.inputDir);
    fs::create_directories(config.processedDir);
    fs::create_directories(config.outputDir);
    fs::create_directories(config.uploadDir);
    fs::create_directories(config.webDir);

    std::cout << "==============================================\n"
              << " Face Analytics Server (OpenCV + ONNX Runtime)\n"
              << " Stage I: file folder + HTTP | face prep=bbox-crop (no align warp)\n"
              << "==============================================\n"
              << "[PATH] Project : " << config.root << '\n'
              << "[PATH] Models  : " << config.modelsDir << '\n'
              << "[PATH] Input   : " << config.inputDir << '\n'
              << "[PATH] Web UI  : " << config.webDir << '\n';

    config.printSummary();

    try {
        if (!fs::exists(config.modelsDir)) {
            std::cerr << "[FATAL] models/ directory not found: " << config.modelsDir << '\n';
            return 1;
        }
        if (!config.verifyModels()) {
            std::cerr << "[FATAL] One or more required models are missing. "
                      << "Put them into models/ and restart.\n";
            return 1;
        }

        std::cout << "[INIT] Loading models...\n";
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "FaceAnalyticsServer");

        fa::detection::YuNetFaceDetector faceDetector(
            config.faceDetectorModel(),
            config.yunetScoreThreshold,
            config.yunetNmsThreshold,
            config.yunetTopK,
            config.minFaceSizePx,
            config.dedupIouThreshold);

        // Пул копий age/FairFace/emotion — несколько лиц параллельно без общего mutex
        fa::inference::AttributeModelPool attrPool(
            env,
            config.ageGenderModel(),
            config.ethnicityModel(),
            config.emotionModel(),
            config.attributeReplicas);

        fa::storage::SqliteRepository repository(config.databasePath);

        // YOLO26 — общая детекция объектов (опционально)
        std::unique_ptr<fa::detection::Yolo26Detector> yolo;
        if (config.yoloEnabled && fs::exists(config.yoloModel())) {
            yolo = std::make_unique<fa::detection::Yolo26Detector>(
                config.yoloModel(),
                config.yoloConfThreshold,
                config.yoloIouThreshold,
                config.yoloInputSize);
        } else if (config.yoloEnabled) {
            std::cout << "[YOLO] model missing (" << config.yoloFile
                      << ") — object detection disabled. See docs/YOLO26.md\n";
        }

        fa::app::PhotoAnalyticsPipeline pipeline(
            faceDetector, attrPool, repository, config, yolo.get());

        fa::utils::FolderWatcher watcher(config.inputDir, config.processedDir);
        processExistingImages(pipeline, watcher, config.inputDir);

        // ---- Stage I: HTTP server for mobile client ----
        std::unique_ptr<fa::net::HttpServer> http;
        if (config.httpEnabled) {
            http = std::make_unique<fa::net::HttpServer>(
                pipeline,
                config.webDir,
                config.uploadDir,
                config.httpBind,
                config.httpPort);
            http->start();
        } else {
            std::cout << "[HTTP] Disabled in config\n";
        }

        std::cout << "[READY] Waiting for photos...\n"
                  << "        - put files into input_images/\n";
        if (config.httpEnabled) {
            std::cout << "        - or open http://<this-PC-LAN-IP>:" << config.httpPort
                      << "/ on the phone\n";
        }
        std::cout << "        Ctrl+C to stop.\n";

        while (g_keepRunning.load()) {
            const fs::path nextImage = watcher.waitForNextImage(g_keepRunning);
            if (nextImage.empty()) break;
            std::cout << "[NEW] " << nextImage.filename().string() << '\n';
            pipeline.processImage(nextImage);
            watcher.markProcessed(nextImage);
        }

        if (http) http->stop();
    }
    catch (const Ort::Exception& ex) {
        std::cerr << "[FATAL ONNX] " << ex.what() << '\n';
        return 1;
    }
    catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << '\n';
        return 1;
    }

    std::cout << "[Server] Stopped.\n";
    return 0;
}
