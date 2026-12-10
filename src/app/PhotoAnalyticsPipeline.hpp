#pragma once

#include "../core/Types.hpp"
#include "../core/AppConfig.hpp"
#include "../detection/IFaceDetector.hpp"
#include "../detection/Yolo26Detector.hpp"
#include "../inference/EthnicityPredictor.hpp"
#include "../inference/EmotionPredictor.hpp"
#include "../inference/AgeGenderVitPredictor.hpp"
#include "../inference/AttributeModelPool.hpp"
#include "../storage/SqliteRepository.hpp"
#include "../utils/NicknameGenerator.hpp"
#include "../utils/ImageIO.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <mutex>
#include <sstream>
#include <future>
#include <chrono>
#include <optional>

namespace fa::app {

struct ProcessResult {
    bool        ok = false;
    std::string error;
    std::string sourceFile;
    std::string annotatedPath;
    size_t      facesDetected = 0;
    size_t      facesSaved = 0;
    size_t      objectsDetected = 0;
    std::vector<fa::PersonAnalysis> people;
    std::vector<fa::ObjectDetection> objects;
};

class PhotoAnalyticsPipeline {
public:
    PhotoAnalyticsPipeline(fa::detection::IFaceDetector& detector,
                            fa::inference::AttributeModelPool& pool,
                            fa::storage::SqliteRepository& repository,
                            const fa::AppConfig& config,
                            fa::detection::Yolo26Detector* yolo = nullptr)
        : detector_(detector)
        , yolo_(yolo)
        , pool_(pool)
        , repository_(repository)
        , outputDir_(config.outputDir)
        , minGenderConf_(config.minGenderConfidence)
        , minEmotionConf_(config.minEmotionConfidence)
        , minEthnicityConf_(config.minEthnicityConfidence)
        , skipLowConfidence_(config.skipLowConfidence)
        , jpegQuality_(config.jpegQuality)
        , sequentialAttrs_(config.sequentialAttrs)
    {
        std::filesystem::create_directories(outputDir_);
    }

    ProcessResult processImage(const std::filesystem::path& imagePath) {
        std::lock_guard<std::mutex> lock(mutex_);
        return processImageUnlocked(imagePath);
    }

    static std::string toJson(const ProcessResult& r) {
        std::ostringstream os;
        os << "{";
        os << "\"ok\":" << (r.ok ? "true" : "false") << ",";
        os << "\"error\":\"" << escapeJson(r.error) << "\",";
        os << "\"source_file\":\"" << escapeJson(r.sourceFile) << "\",";
        os << "\"annotated\":\"" << escapeJson(r.annotatedPath) << "\",";
        os << "\"faces_detected\":" << r.facesDetected << ",";
        os << "\"faces_saved\":" << r.facesSaved << ",";
        os << "\"objects_detected\":" << r.objectsDetected << ",";
        os << "\"people\":[";
        for (size_t i = 0; i < r.people.size(); ++i) {
            const auto& p = r.people[i];
            if (i) os << ',';
            os << "{"
               << "\"nickname\":\"" << escapeJson(p.nickname) << "\","
               << "\"gender\":\"" << escapeJson(p.gender.label) << "\","
               << "\"gender_confidence\":" << p.gender.confidence << ","
               << "\"age\":" << p.age << ","
               << "\"ethnicity\":\"" << escapeJson(p.ethnicity.label) << "\","
               << "\"ethnicity_confidence\":" << p.ethnicity.confidence << ","
               << "\"emotion\":\"" << escapeJson(p.emotion.label) << "\","
               << "\"emotion_confidence\":" << p.emotion.confidence
               << "}";
        }
        os << "],\"objects\":[";
        for (size_t i = 0; i < r.objects.size(); ++i) {
            const auto& o = r.objects[i];
            if (i) os << ',';
            os << "{"
               << "\"class\":\"" << escapeJson(o.className) << "\","
               << "\"class_id\":" << o.classId << ","
               << "\"confidence\":" << o.confidence << ","
               << "\"is_person\":" << (o.isPerson ? "true" : "false") << ","
               << "\"box\":[" << o.box.x << "," << o.box.y << ","
               << o.box.width << "," << o.box.height << "]"
               << "}";
        }
        os << "]}";
        return os.str();
    }

private:
    ProcessResult processImageUnlocked(const std::filesystem::path& imagePath) {
        ProcessResult result;
        result.sourceFile = imagePath.filename().string();

        cv::Mat raw = fa::utils::loadImageBgrRaw(imagePath);
        if (raw.empty()) {
            result.error = "Cannot read image";
            std::cerr << "[Error] Cannot read: " << imagePath << '\n';
            return result;
        }

        const int exifOrient = fa::utils::readJpegExifOrientation(imagePath);
        std::vector<cv::Mat> candidates;
        candidates.push_back(raw.clone());
        if (exifOrient > 1) {
            candidates.push_back(fa::utils::applyExifOrientationCopy(raw, exifOrient));
        }
        {
            cv::Mat r90, r180, r270;
            cv::rotate(raw, r90, cv::ROTATE_90_CLOCKWISE);
            cv::rotate(raw, r180, cv::ROTATE_180);
            cv::rotate(raw, r270, cv::ROTATE_90_COUNTERCLOCKWISE);
            candidates.push_back(std::move(r90));
            candidates.push_back(std::move(r180));
            candidates.push_back(std::move(r270));
        }

        cv::Mat image;
        std::vector<fa::FaceBox> faces;

        static constexpr int kMaxDetectSide = 1280;

        auto detectScaled = [&](const cv::Mat& full) {
            cv::Mat detectImg = full;
            double detScale = 1.0;
            cv::Mat buf;
            if (std::max(full.cols, full.rows) > kMaxDetectSide) {
                buf = full.clone();
                detScale = fa::utils::limitMaxSide(buf, kMaxDetectSide);
                detectImg = buf;
            }
            auto boxes = detector_.detect(detectImg);
            if (detScale != 1.0 && detScale > 0.0) {
                const double inv = 1.0 / detScale;
                for (auto& box : boxes) {
                    box.rect.x = static_cast<int>(std::lround(box.rect.x * inv));
                    box.rect.y = static_cast<int>(std::lround(box.rect.y * inv));
                    box.rect.width = static_cast<int>(std::lround(box.rect.width * inv));
                    box.rect.height = static_cast<int>(std::lround(box.rect.height * inv));
                    box.rect &= cv::Rect(0, 0, full.cols, full.rows);
                    for (auto& pt : box.landmarks) {
                        pt.x = static_cast<float>(pt.x * inv);
                        pt.y = static_cast<float>(pt.y * inv);
                    }
                }
            }
            return boxes;
        };

        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            auto boxes = detectScaled(candidates[ci]);
            std::cout << "[AI] try#" << ci
                      << " " << candidates[ci].cols << "x" << candidates[ci].rows
                      << " -> faces: " << boxes.size() << '\n';
            if (!boxes.empty()) {
                image = candidates[ci];
                faces = std::move(boxes);
                break;
            }
        }
        if (image.empty()) {
            image = raw;
        }

        result.facesDetected = faces.size();
        std::cout << "[AI] " << result.sourceFile << " -> faces: " << faces.size()
                  << " (exif=" << exifOrient << ")\n";

        std::future<std::vector<fa::ObjectDetection>> futYolo;
        if (yolo_) {
            futYolo = std::async(std::launch::async, [this, &image]() {
                return yolo_->detect(image);
            });
        }

        const int64_t photoId = repository_.savePhoto(result.sourceFile, "");

        if (futYolo.valid()) {
            try {
                result.objects = futYolo.get();
                result.objectsDetected = result.objects.size();
                repository_.saveObjects(
                    photoId,
                    result.objects,
                    image,
                    jpegQuality_);
                size_t nPerson = 0, nOther = 0;
                for (const auto& o : result.objects) {
                    if (o.isPerson) ++nPerson; else ++nOther;
                    std::cout << "  [obj] " << o.className
                              << " " << static_cast<int>(o.confidence * 100) << "%"
                              << " box=[" << o.box.x << "," << o.box.y
                              << " " << o.box.width << "x" << o.box.height << "]\n";
                }
                std::cout << "[YOLO] objects: " << result.objects.size()
                          << " (person=" << nPerson << " other=" << nOther << ")\n";
                if (result.objects.empty()) {
                    std::cout << "[YOLO] no detections (try lower yolo_conf_threshold in config.json)\n";
                }
            } catch (const std::exception& ex) {
                std::cerr << "[YOLO] detect/save failed: " << ex.what() << '\n';
            }
        } else if (!yolo_) {
            std::cout << "[YOLO] disabled — put yolo26n.onnx into models/ (see docs/YOLO26.md)\n";
        }

        for (auto& box : faces) {
            box.rect = expandRect(box.rect, image.cols, image.rows, 0.25, 0.30);
        }
        result.facesDetected = faces.size();

        cv::Mat annotated = image.clone();

        for (const auto& o : result.objects) {
            const cv::Scalar color = o.isPerson ? cv::Scalar(255, 128, 0)
                                               : cv::Scalar(0, 165, 255);
            cv::rectangle(annotated, o.box, color, 2);
            const std::string lab = o.className + " "
                + std::to_string(static_cast<int>(o.confidence * 100)) + "%";
            cv::putText(annotated, lab, {o.box.x, std::max(12, o.box.y - 4)},
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
        }

        const auto t0 = std::chrono::steady_clock::now();

        struct FaceJob {
            fa::FaceBox box;
            std::future<std::optional<fa::PersonAnalysis>> fut;
        };
        std::vector<FaceJob> jobs;
        jobs.reserve(faces.size());

        for (const auto& box : faces) {
            FaceJob job;
            job.box = box;
            job.fut = std::async(std::launch::async,
                [this, &image, box, src = result.sourceFile]()
                    -> std::optional<fa::PersonAnalysis>
                {
                    try {
                        return analyzeFaceParallel(image, box, src);
                    } catch (const std::exception& ex) {
                        std::cerr << "[Warn] Face analysis failed @("
                                  << box.rect.x << "," << box.rect.y << " "
                                  << box.rect.width << "x" << box.rect.height
                                  << "): " << ex.what() << '\n';
                        return std::nullopt;
                    }
                });
            jobs.push_back(std::move(job));
        }

        for (auto& job : jobs) {
            auto opt = job.fut.get();
            if (!opt) continue;

            fa::PersonAnalysis person = std::move(*opt);
            try {
                const auto faceJpeg = encodeFaceCrop(image, person.box.rect);
                repository_.savePerson(photoId, person, faceJpeg);
                drawAnnotation(annotated, person);
                logToConsole(person);
                result.people.push_back(std::move(person));
                ++result.facesSaved;
            } catch (const std::exception& ex) {
                std::cerr << "[Warn] Save failed: " << ex.what() << '\n';
            }
        }

        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "[AI] parallel attrs: " << result.facesSaved << "/" << faces.size()
                  << " faces in " << ms << " ms [v4-model-pool]\n";

        std::filesystem::path outName = imagePath.stem();
        outName += ".jpg";
        const auto outPath = outputDir_ / outName;
        if (!cv::imwrite(outPath.string(), annotated)) {
            std::cerr << "[Error] Cannot save: " << outPath << '\n';
            result.error = "Cannot save annotated image";
        } else {
            result.annotatedPath = outPath.filename().string();
            std::cout << "[AI] Saved: " << result.annotatedPath << '\n';
        }

        result.ok = true;
        return result;
    }

    static cv::Rect expandRect(cv::Rect r, int imgW, int imgH,
                                double mxRatio, double myRatio) {
        const int mx = static_cast<int>(r.width  * mxRatio);
        const int my = static_cast<int>(r.height * myRatio);
        r.x -= mx;
        r.y -= my;
        r.width  += 2 * mx;
        r.height += 2 * my;
        r &= cv::Rect(0, 0, imgW, imgH);
        return r;
    }

    fa::PersonAnalysis analyzeFaceParallel(const cv::Mat& image,
                                            const fa::FaceBox& box,
                                            const std::string& sourceFile) {
        fa::PersonAnalysis person;
        person.box = box;
        person.nickname = nicknameGenerator_.generate(3);
        person.sourceFile = sourceFile;

        auto lease = pool_.acquire();

        fa::ClassificationResult gender;
        int ageReg = 0;
        fa::inference::FairFaceResult ff;
        fa::ClassificationResult emotion;

        if (sequentialAttrs_) {
            auto ag = lease.age().predict(image, box.rect, box.landmarks);
            gender = ag.first;
            ageReg = ag.second;
            ff = lease.eth().predictAll(image, box.landmarks, box.rect);
            emotion = lease.emo().predict(image, box.landmarks, box.rect);
        } else {
            auto futAge = std::async(std::launch::async, [&]() {
                return lease.age().predict(image, box.rect, box.landmarks);
            });
            auto futFf = std::async(std::launch::async, [&]() {
                return lease.eth().predictAll(image, box.landmarks, box.rect);
            });
            auto futEm = std::async(std::launch::async, [&]() {
                return lease.emo().predict(image, box.landmarks, box.rect);
            });
            auto ag = futAge.get();
            gender = ag.first;
            ageReg = ag.second;
            ff = futFf.get();
            emotion = futEm.get();
        }

        person.emotion = emotion;
        person.ethnicity = ff.ethnicity;
        person.age      = fuseAge(ageReg, ff.ageYears);
        person.ageLabel = std::to_string(person.age);

        if (!gender.label.empty()) {
            person.gender = gender;
        } else {
            person.gender = ff.gender;
        }
        return person;
    }

    static int fuseAge(int ageRegression, int fairFaceMid) {
        if (fairFaceMid <= 0) {
            return ageRegression;
        }
        const int delta = std::abs(ageRegression - fairFaceMid);
        if (delta <= 12) {
            return ageRegression;
        }
        const int blended = static_cast<int>(std::lround(
            0.70 * fairFaceMid + 0.30 * ageRegression));
        if (blended < 0) return 0;
        if (blended > 100) return 100;
        return blended;
    }

    bool passesConfidence(const fa::PersonAnalysis& p) const {
        if (p.gender.confidence    < minGenderConf_)    return false;
        if (p.emotion.confidence   < minEmotionConf_)   return false;
        if (p.ethnicity.confidence < minEthnicityConf_) return false;
        return true;
    }

    std::vector<unsigned char> encodeFaceCrop(const cv::Mat& image, cv::Rect rect) const {
        static constexpr double kMarginX = 0.35;
        static constexpr double kMarginY = 0.40;
        const int mx = static_cast<int>(rect.width  * kMarginX);
        const int my = static_cast<int>(rect.height * kMarginY);
        rect.x -= mx;
        rect.y -= my;
        rect.width  += 2 * mx;
        rect.height += 2 * my;
        rect &= cv::Rect(0, 0, image.cols, image.rows);
        if (rect.width <= 0 || rect.height <= 0) {
            rect = cv::Rect(0, 0, image.cols, image.rows);
        }

        const cv::Mat crop = image(rect).clone();
        std::vector<unsigned char> buf;
        const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, jpegQuality_};
        if (!cv::imencode(".jpg", crop, buf, params)) {
            throw std::runtime_error("Failed to encode face JPEG");
        }
        return buf;
    }

    static void drawAnnotation(cv::Mat& image, const fa::PersonAnalysis& person) {
        const cv::Rect& r = person.box.rect;
        cv::rectangle(image, r, cv::Scalar(0, 255, 0), 2);

        const std::string line1 = "[" + person.nickname + "] " + person.gender.label
                                   + ", " + person.ageLabel;
        const std::string line2 = person.ethnicity.label + " | " + person.emotion.label;

        const double fontScale = (std::min)(0.55, (std::max)(0.35, r.width / 280.0));
        const int thickness = 1;
        int baseline = 0;
        const cv::Size s1 = cv::getTextSize(line1, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
        const cv::Size s2 = cv::getTextSize(line2, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);

        const int pad = 3;
        const int boxW = (std::max)(s1.width, s2.width) + pad * 2;
        const int boxH = s1.height + s2.height + pad * 3 + 4;

        int top = r.y - boxH - 2;
        if (top < 0) top = r.y + r.height + 2;
        int left = r.x;
        if (left + boxW > image.cols) left = (std::max)(0, image.cols - boxW);
        if (left < 0) left = 0;

        const cv::Rect bg(left, top, boxW, boxH);
        cv::rectangle(image, bg, cv::Scalar(0, 0, 0), cv::FILLED);
        cv::rectangle(image, bg, cv::Scalar(0, 255, 0), 1);

        cv::putText(image, line1, {left + pad, top + pad + s1.height},
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 255, 255), thickness, cv::LINE_AA);
        cv::putText(image, line2, {left + pad, top + pad + s1.height + 4 + s2.height},
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 255, 255), thickness, cv::LINE_AA);
    }

    static void logToConsole(const fa::PersonAnalysis& p) {
        std::cout << "  [" << p.nickname << "] " << p.gender.label
                  << ", " << p.ageLabel << " y"
                  << " | " << p.ethnicity.label
                  << " | " << p.emotion.label
                  << " (" << static_cast<int>(p.emotion.confidence * 100) << "%)"
                  << "  <- " << p.sourceFile << '\n';
    }

    static std::string escapeJson(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            switch (c) {
                case '\\': out += "\\\\"; break;
                case '"':  out += "\\\""; break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:   out += c;      break;
            }
        }
        return out;
    }

    fa::detection::IFaceDetector& detector_;
    fa::detection::Yolo26Detector* yolo_;
    fa::inference::AttributeModelPool& pool_;
    fa::storage::SqliteRepository& repository_;
    fa::utils::NicknameGenerator nicknameGenerator_;
    std::filesystem::path outputDir_;
    std::mutex mutex_;

    float minGenderConf_;
    float minEmotionConf_;
    float minEthnicityConf_;
    bool  skipLowConfidence_;
    int   jpegQuality_;
    bool  sequentialAttrs_;
};

}
