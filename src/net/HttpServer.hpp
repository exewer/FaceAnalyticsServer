#pragma once

#define CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_LIMIT (16 * 1024 * 1024)

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "../../third_party/httplib/httplib.h"

#include "../app/PhotoAnalyticsPipeline.hpp"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fa::net {

class HttpServer {
public:
    HttpServer(fa::app::PhotoAnalyticsPipeline& pipeline,
               std::filesystem::path webRoot,
               std::filesystem::path uploadDir,
               std::string bindHost,
               int port)
        : pipeline_(pipeline)
        , webRoot_(std::move(webRoot))
        , uploadDir_(std::move(uploadDir))
        , bindHost_(std::move(bindHost))
        , port_(port)
    {
        std::filesystem::create_directories(uploadDir_);
        setupRoutes();
    }

    void start() {
        if (running_.exchange(true)) return;
        worker_ = std::thread([this] {
            std::cout << "[HTTP] Listening on http://" << bindHost_ << ":" << port_ << '\n'
                      << "[HTTP] Open on phone (same Wi-Fi): http://<PC-IP>:" << port_ << "/\n";
            const bool ok = svr_.listen(bindHost_.c_str(), port_);
            if (!ok && running_.load()) {
                std::cerr << "[HTTP] Failed to bind " << bindHost_ << ":" << port_ << '\n';
            }
            running_ = false;
        });
    }

    void stop() {
        if (!running_.load()) {
            if (worker_.joinable()) worker_.join();
            return;
        }
        running_ = false;
        svr_.stop();
        if (worker_.joinable()) worker_.join();
        std::cout << "[HTTP] Stopped\n";
    }

    ~HttpServer() { stop(); }

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

private:
    void setupRoutes() {
        svr_.set_default_headers({
            {"Access-Control-Allow-Origin", "*"},
            {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
            {"Access-Control-Allow-Headers", "Content-Type"}
        });

        svr_.Options(".*", [](const httplib::Request&, httplib::Response& res) {
            res.status = 204;
        });

        svr_.Get("/api/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"status":"ok","service":"FaceAnalyticsServer"})",
                            "application/json; charset=utf-8");
        });

        svr_.Get("/", [this](const httplib::Request&, httplib::Response& res) {
            const auto indexPath = webRoot_ / "index.html";
            std::ifstream in(indexPath, std::ios::binary);
            if (!in) {
                res.status = 404;
                res.set_content("web/index.html not found. Put UI files in project web/ folder.",
                                "text/plain; charset=utf-8");
                return;
            }
            std::ostringstream ss;
            ss << in.rdbuf();
            res.set_content(ss.str(), "text/html; charset=utf-8");
        });

        svr_.Get(R"(/web/(.*))", [this](const httplib::Request& req, httplib::Response& res) {
            std::string rel = req.matches[1];
            if (rel.find("..") != std::string::npos) {
                res.status = 400;
                return;
            }
            const auto path = webRoot_ / rel;
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                res.status = 404;
                return;
            }
            std::ostringstream ss;
            ss << in.rdbuf();
            res.set_content(ss.str(), contentTypeFor(path));
        });

        svr_.Post("/api/analyze", [this](const httplib::Request& req, httplib::Response& res) {
            handleAnalyze(req, res);
        });

        svr_.set_payload_max_length(32 * 1024 * 1024);
    }

    void handleAnalyze(const httplib::Request& req, httplib::Response& res) {
        if (!req.has_file("file")) {
            res.status = 400;
            res.set_content(R"({"ok":false,"error":"multipart field 'file' is required"})",
                            "application/json; charset=utf-8");
            return;
        }

        const auto file = req.get_file_value("file");
        if (file.content.empty()) {
            res.status = 400;
            res.set_content(R"({"ok":false,"error":"empty file"})",
                            "application/json; charset=utf-8");
            return;
        }

        std::string originalName = file.filename;
        if (originalName.empty()) originalName = "upload.jpg";
        for (char& c : originalName) {
            if (c == '/' || c == '\\' || c == ':' || c == '\0') c = '_';
        }

        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::filesystem::path savePath =
            uploadDir_ / (std::to_string(stamp) + "_" + originalName);

        {
            std::ofstream out(savePath, std::ios::binary);
            if (!out) {
                res.status = 500;
                res.set_content(R"({"ok":false,"error":"cannot save upload"})",
                                "application/json; charset=utf-8");
                return;
            }
            out.write(file.content.data(), static_cast<std::streamsize>(file.content.size()));
        }

        std::cout << "[HTTP] Upload: " << savePath.filename().string()
                  << " (" << file.content.size() << " bytes)\n";

        try {
            const fa::app::ProcessResult result = pipeline_.processImage(savePath);
            const std::string json = fa::app::PhotoAnalyticsPipeline::toJson(result);
            res.status = result.ok ? 200 : 422;
            res.set_content(json, "application/json; charset=utf-8");
        } catch (const std::exception& ex) {
            std::cerr << "[HTTP] Analyze failed: " << ex.what() << '\n';
            res.status = 500;
            std::string body = std::string(R"({"ok":false,"error":")") + ex.what() + "\"}";
            res.set_content(body, "application/json; charset=utf-8");
        }
    }

    static const char* contentTypeFor(const std::filesystem::path& path) {
        const auto ext = path.extension().string();
        if (ext == ".html") return "text/html; charset=utf-8";
        if (ext == ".css")  return "text/css; charset=utf-8";
        if (ext == ".js")   return "application/javascript; charset=utf-8";
        if (ext == ".png")  return "image/png";
        if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
        return "application/octet-stream";
    }

    fa::app::PhotoAnalyticsPipeline& pipeline_;
    std::filesystem::path webRoot_;
    std::filesystem::path uploadDir_;
    std::string bindHost_;
    int port_;
    httplib::Server svr_;
    std::atomic<bool> running_{false};
    std::thread worker_;
};

}
