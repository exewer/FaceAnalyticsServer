#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

namespace fa {

struct AppConfig {
    std::filesystem::path root;
    std::filesystem::path modelsDir;
    std::filesystem::path inputDir;
    std::filesystem::path processedDir;
    std::filesystem::path outputDir;
    std::filesystem::path databasePath;
    std::filesystem::path webDir;
    std::filesystem::path uploadDir;

    // detector (YuNet)
    float yunetScoreThreshold = 0.75f;
    float yunetNmsThreshold   = 0.30f;
    int   yunetTopK           = 5000;
    int   minFaceSizePx       = 40;
    float dedupIouThreshold   = 0.40f;

    // confidence
    float minGenderConfidence    = 0.50f;
    float minEmotionConfidence   = 0.35f;
    float minEthnicityConfidence = 0.0f;
    bool  skipLowConfidence      = false;

    // output
    int jpegQuality = 90;

    // HTTP
    bool        httpEnabled = true;
    std::string httpBind = "0.0.0.0";
    int         httpPort = 8080;

    // model filenames
    std::string yunetFile     = "face_detection_yunet_2026may.onnx";
    std::string fairfaceFile  = "fairface.onnx";
    std::string emotionFile   = "emotion-ferplus-8.onnx";
    std::string ageGenderFile = "age_efficientnet_b2.onnx";

    // YOLO26 general object detection
    bool        yoloEnabled       = true;
    std::string yoloFile          = "yolo26n.onnx";
    float       yoloConfThreshold = 0.25f;
    float       yoloIouThreshold  = 0.45f;
    int         yoloInputSize     = 640;

    // parallel attribute inference
    int  attributeReplicas = 4;
    bool sequentialAttrs   = false;

    explicit AppConfig(const std::filesystem::path& projectRoot)
        : root(projectRoot)
        , modelsDir(root / "models")
        , inputDir(root / "input_images")
        , processedDir(root / "processed_images")
        , outputDir(root / "output_images")
        , databasePath(root / "FaceAnalytics.sqlite3")
        , webDir(root / "web")
        , uploadDir(root / "uploads")
    {
        const auto cfgPath = root / "config.json";
        if (std::filesystem::exists(cfgPath)) {
            loadFromJson(cfgPath);
        } else {
            std::cout << "[Config] config.json not found — using defaults\n";
        }
    }

    [[nodiscard]] std::filesystem::path faceDetectorModel() const {
        return modelsDir / yunetFile;
    }
    [[nodiscard]] std::filesystem::path ethnicityModel() const {
        return modelsDir / fairfaceFile;
    }
    [[nodiscard]] std::filesystem::path emotionModel() const {
        return modelsDir / emotionFile;
    }
    [[nodiscard]] std::filesystem::path ageGenderModel() const {
        return modelsDir / ageGenderFile;
    }
    [[nodiscard]] std::filesystem::path yoloModel() const {
        return modelsDir / yoloFile;
    }

    [[nodiscard]] bool verifyModels() const {
        struct Item { const char* role; std::filesystem::path path; bool required; };
        const Item items[] = {
            {"YuNet face detector", faceDetectorModel(), true},
            {"FairFace ethnicity",  ethnicityModel(),    true},
            {"FER+ emotion",        emotionModel(),      true},
            {"Age EfficientNet",    ageGenderModel(),    true},
            {"YOLO26 objects",      yoloModel(),         false},
        };
        bool ok = true;
        std::cout << "[Config] Checking models in " << modelsDir << '\n';
        for (const auto& item : items) {
            if (std::filesystem::exists(item.path)) {
                std::cout << "  [OK] " << item.role << " — " << item.path.filename().string() << '\n';
            } else if (item.required) {
                std::cerr << "  [MISSING] " << item.role << " — expected: " << item.path << '\n';
                ok = false;
            } else {
                std::cout << "  [SKIP] " << item.role << " — not found (object detection off)\n";
            }
        }
        return ok;
    }

    void printSummary() const {
        std::cout << "[Config] detector: score=" << yunetScoreThreshold
                  << " minFace=" << minFaceSizePx << "px"
                  << " nms=" << yunetNmsThreshold << '\n'
                  << "[Config] confidence: gender>=" << minGenderConfidence
                  << " emotion>=" << minEmotionConfidence
                  << " skip_low=" << (skipLowConfidence ? "true" : "false") << '\n'
                  << "[Config] jpeg_quality=" << jpegQuality << '\n'
                  << "[Config] device: CPU\n"
                  << "[Config] HTTP: " << (httpEnabled ? "on" : "off")
                  << " " << httpBind << ":" << httpPort << "\n"
                  << "[Config] YOLO26: " << (yoloEnabled ? "on" : "off")
                  << " model=" << yoloFile
                  << " conf=" << yoloConfThreshold
                  << " iou=" << yoloIouThreshold << "\n"
                  << "[Config] attrs: replicas=" << attributeReplicas
                  << " sequential=" << (sequentialAttrs ? "true" : "false") << "\n";
    }

private:
    void loadFromJson(const std::filesystem::path& path) {
        std::ifstream in(path);
        if (!in) {
            std::cerr << "[Config] Cannot read " << path << " — defaults kept\n";
            return;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string text = ss.str();

        auto getNumber = [&](const char* key, double& out) {
            const std::string pattern = std::string("\"") + key + "\"";
            const auto pos = text.find(pattern);
            if (pos == std::string::npos) return;
            const auto colon = text.find(':', pos + pattern.size());
            if (colon == std::string::npos) return;
            try { out = std::stod(text.substr(colon + 1)); } catch (...) {}
        };
        auto getBool = [&](const char* key, bool& out) {
            const std::string pattern = std::string("\"") + key + "\"";
            const auto pos = text.find(pattern);
            if (pos == std::string::npos) return;
            const auto colon = text.find(':', pos + pattern.size());
            if (colon == std::string::npos) return;
            const auto slice = text.substr(colon + 1, 16);
            if (slice.find("true") != std::string::npos)  out = true;
            if (slice.find("false") != std::string::npos) out = false;
        };
        auto getString = [&](const char* key, std::string& out) {
            const std::string pattern = std::string("\"") + key + "\"";
            const auto pos = text.find(pattern);
            if (pos == std::string::npos) return;
            const auto colon = text.find(':', pos + pattern.size());
            if (colon == std::string::npos) return;
            const auto q1 = text.find('"', colon + 1);
            if (q1 == std::string::npos) return;
            const auto q2 = text.find('"', q1 + 1);
            if (q2 == std::string::npos) return;
            out = text.substr(q1 + 1, q2 - q1 - 1);
        };

        double v = 0.0;
        getNumber("yunet_score_threshold", v);   yunetScoreThreshold = static_cast<float>(v);
        getNumber("yunet_nms_threshold", v);     yunetNmsThreshold   = static_cast<float>(v);
        getNumber("yunet_top_k", v);             yunetTopK           = static_cast<int>(v);
        getNumber("min_face_size_px", v);        minFaceSizePx       = static_cast<int>(v);
        getNumber("dedup_iou_threshold", v);     dedupIouThreshold   = static_cast<float>(v);

        getNumber("min_gender_confidence", v);    minGenderConfidence    = static_cast<float>(v);
        getNumber("min_emotion_confidence", v);   minEmotionConfidence   = static_cast<float>(v);
        getNumber("min_ethnicity_confidence", v); minEthnicityConfidence = static_cast<float>(v);
        getBool  ("skip_low_confidence", skipLowConfidence);

        getBool  ("http_enabled", httpEnabled);
        getString("http_bind", httpBind);
        getNumber("http_port", v); httpPort = static_cast<int>(v);

        getNumber("jpeg_quality", v);
        jpegQuality = static_cast<int>(std::clamp(v, 1.0, 100.0));

        getString("model_yunet", yunetFile);
        getString("model_fairface", fairfaceFile);
        getString("model_emotion", emotionFile);
        getString("model_age_gender", ageGenderFile);

        getBool  ("yolo_enabled", yoloEnabled);
        getString("model_yolo", yoloFile);
        getNumber("yolo_conf_threshold", v); yoloConfThreshold = static_cast<float>(v);
        getNumber("yolo_iou_threshold", v);  yoloIouThreshold  = static_cast<float>(v);
        getNumber("yolo_input_size", v);     yoloInputSize     = static_cast<int>(v);

        getNumber("attribute_replicas", v);
        attributeReplicas = static_cast<int>(std::clamp(v, 1.0, 16.0));
        getBool("sequential_attrs", sequentialAttrs);

        std::cout << "[Config] Loaded " << path.filename().string() << '\n';
    }
};

}
