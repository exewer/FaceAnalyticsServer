#pragma once

#include "../core/Types.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <sqlite3.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fa::storage {

class SqliteRepository {
public:
    explicit SqliteRepository(const std::filesystem::path& dbPath) {
        if (sqlite3_open(dbPath.string().c_str(), &db_) != SQLITE_OK) {
            throw std::runtime_error(std::string("Cannot open SQLite: ") + sqlite3_errmsg(db_));
        }
        sqlite3_exec(db_, "PRAGMA foreign_keys = ON;", nullptr, nullptr, nullptr);
        createSchema();
        std::cout << "[DB] " << dbPath.string() << " (Photos + People + Objects)\n";
    }

    ~SqliteRepository() {
        if (db_) {
            sqlite3_close(db_);
            db_ = nullptr;
        }
    }

    SqliteRepository(const SqliteRepository&) = delete;
    SqliteRepository& operator=(const SqliteRepository&) = delete;

    int64_t savePhoto(const std::string& sourceFile, const std::string& annotatedPath) {
        std::lock_guard<std::mutex> lock(mutex_);

        static constexpr const char* kSql =
            "INSERT INTO Photos (SourceFile, AnnotatedPath, CreatedAt) "
            "VALUES (?, ?, datetime('now'));";

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, kSql, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("SQLite prepare Photos: ") + sqlite3_errmsg(db_));
        }
        sqlite3_bind_text(stmt, 1, sourceFile.c_str(), -1, SQLITE_TRANSIENT);
        if (annotatedPath.empty()) {
            sqlite3_bind_null(stmt, 2);
        } else {
            sqlite3_bind_text(stmt, 2, annotatedPath.c_str(), -1, SQLITE_TRANSIENT);
        }

        const int rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (rc != SQLITE_DONE) {
            throw std::runtime_error(std::string("SQLite insert Photos: ") + sqlite3_errmsg(db_));
        }
        return static_cast<int64_t>(sqlite3_last_insert_rowid(db_));
    }

    void savePerson(int64_t photoId,
                    const fa::PersonAnalysis& p,
                    const std::vector<unsigned char>& faceJpeg) {
        std::lock_guard<std::mutex> lock(mutex_);

        static constexpr const char* kSql =
            "INSERT INTO People "
            "(PhotoID, Nickname, Gender, GenderConfidence, Age, Ethnicity, EthnicityConfidence, "
            " Emotion, EmotionConfidence, FaceImage, CreatedAt) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'));";

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, kSql, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("SQLite prepare People: ") + sqlite3_errmsg(db_));
        }

        sqlite3_bind_int64 (stmt, 1, photoId);
        sqlite3_bind_text  (stmt, 2, p.nickname.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_text  (stmt, 3, p.gender.label.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 4, p.gender.confidence);
        sqlite3_bind_int   (stmt, 5, p.age);
        sqlite3_bind_text  (stmt, 6, p.ethnicity.label.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 7, p.ethnicity.confidence);
        sqlite3_bind_text  (stmt, 8, p.emotion.label.c_str(), -1, SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 9, p.emotion.confidence);

        if (faceJpeg.empty()) {
            sqlite3_bind_null(stmt, 10);
        } else {
            sqlite3_bind_blob(stmt, 10, faceJpeg.data(),
                              static_cast<int>(faceJpeg.size()), SQLITE_TRANSIENT);
        }

        const int rc = sqlite3_step(stmt);
        sqlite3_finalize(stmt);
        if (rc != SQLITE_DONE) {
            throw std::runtime_error(std::string("SQLite insert People: ") + sqlite3_errmsg(db_));
        }
    }

    void saveObjects(int64_t photoId,
                     const std::vector<fa::ObjectDetection>& objects,
                     const cv::Mat& image,
                     int jpegQuality = 90) {
        if (objects.empty()) return;
        std::lock_guard<std::mutex> lock(mutex_);

        static constexpr const char* kSql =
            "INSERT INTO Objects "
            "(PhotoID, ClassId, ClassName, Confidence, X, Y, W, H, IsPerson, ObjectImage, CreatedAt) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'));";

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_, kSql, -1, &stmt, nullptr) != SQLITE_OK) {
            throw std::runtime_error(std::string("SQLite prepare Objects: ") + sqlite3_errmsg(db_));
        }

        const std::vector<int> jpegParams = {cv::IMWRITE_JPEG_QUALITY, jpegQuality};
        int saved = 0;

        for (const auto& o : objects) {
            sqlite3_reset(stmt);
            sqlite3_clear_bindings(stmt);
            sqlite3_bind_int64 (stmt, 1, photoId);
            sqlite3_bind_int   (stmt, 2, o.classId);
            sqlite3_bind_text  (stmt, 3, o.className.c_str(), -1, SQLITE_TRANSIENT);
            sqlite3_bind_double(stmt, 4, o.confidence);
            sqlite3_bind_int   (stmt, 5, o.box.x);
            sqlite3_bind_int   (stmt, 6, o.box.y);
            sqlite3_bind_int   (stmt, 7, o.box.width);
            sqlite3_bind_int   (stmt, 8, o.box.height);
            sqlite3_bind_int   (stmt, 9, o.isPerson ? 1 : 0);

            std::vector<unsigned char> cropJpeg;
            if (!image.empty() && o.box.width > 0 && o.box.height > 0) {
                const cv::Rect safe = o.box & cv::Rect(0, 0, image.cols, image.rows);
                if (safe.width > 0 && safe.height > 0) {
                    const cv::Mat crop = image(safe).clone();
                    if (!cv::imencode(".jpg", crop, cropJpeg, jpegParams)) {
                        cropJpeg.clear();
                    }
                }
            }
            if (cropJpeg.empty()) {
                sqlite3_bind_null(stmt, 10);
            } else {
                sqlite3_bind_blob(stmt, 10, cropJpeg.data(),
                                  static_cast<int>(cropJpeg.size()), SQLITE_TRANSIENT);
            }

            if (sqlite3_step(stmt) != SQLITE_DONE) {
                sqlite3_finalize(stmt);
                throw std::runtime_error(std::string("SQLite insert Objects: ") + sqlite3_errmsg(db_));
            }
            ++saved;
        }
        sqlite3_finalize(stmt);
        std::cout << "[DB] Objects saved: " << saved
                  << " (with crops) for PhotoID=" << photoId << '\n';
    }

private:
    void createSchema() {
        migrateLegacyIfNeeded();

        static constexpr const char* kPhotos =
            "CREATE TABLE IF NOT EXISTS Photos ("
            "  ID INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  SourceFile TEXT NOT NULL,"
            "  AnnotatedPath TEXT,"
            "  CreatedAt TEXT NOT NULL"
            ");";

        static constexpr const char* kPeople =
            "CREATE TABLE IF NOT EXISTS People ("
            "  ID INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  PhotoID INTEGER NOT NULL,"
            "  Nickname TEXT NOT NULL,"
            "  Gender TEXT NOT NULL,"
            "  GenderConfidence REAL NOT NULL,"
            "  Age INTEGER NOT NULL,"
            "  Ethnicity TEXT NOT NULL,"
            "  EthnicityConfidence REAL NOT NULL,"
            "  Emotion TEXT NOT NULL,"
            "  EmotionConfidence REAL NOT NULL,"
            "  FaceImage BLOB,"
            "  CreatedAt TEXT NOT NULL,"
            "  FOREIGN KEY (PhotoID) REFERENCES Photos(ID) ON DELETE CASCADE"
            ");";

        static constexpr const char* kObjects =
            "CREATE TABLE IF NOT EXISTS Objects ("
            "  ID INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  PhotoID INTEGER NOT NULL,"
            "  ClassId INTEGER NOT NULL,"
            "  ClassName TEXT NOT NULL,"
            "  Confidence REAL NOT NULL,"
            "  X INTEGER NOT NULL,"
            "  Y INTEGER NOT NULL,"
            "  W INTEGER NOT NULL,"
            "  H INTEGER NOT NULL,"
            "  IsPerson INTEGER NOT NULL DEFAULT 0,"
            "  ObjectImage BLOB,"
            "  CreatedAt TEXT NOT NULL,"
            "  FOREIGN KEY (PhotoID) REFERENCES Photos(ID) ON DELETE CASCADE"
            ");";

        char* err = nullptr;
        if (sqlite3_exec(db_, kPhotos, nullptr, nullptr, &err) != SQLITE_OK) {
            const std::string msg = err ? err : "unknown";
            sqlite3_free(err);
            throw std::runtime_error("Failed to create Photos: " + msg);
        }
        if (sqlite3_exec(db_, kPeople, nullptr, nullptr, &err) != SQLITE_OK) {
            const std::string msg = err ? err : "unknown";
            sqlite3_free(err);
            throw std::runtime_error("Failed to create People: " + msg);
        }
        if (sqlite3_exec(db_, kObjects, nullptr, nullptr, &err) != SQLITE_OK) {
            const std::string msg = err ? err : "unknown";
            sqlite3_free(err);
            throw std::runtime_error("Failed to create Objects: " + msg);
        }
    }

    void migrateLegacyIfNeeded() {
        bool hasPeople = false;
        bool hasPhotoId = false;

        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db_,
                "SELECT name FROM sqlite_master WHERE type='table' AND name='People';",
                -1, &stmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(stmt) == SQLITE_ROW) hasPeople = true;
            sqlite3_finalize(stmt);
        }
        if (!hasPeople) return;

        if (sqlite3_prepare_v2(db_, "PRAGMA table_info(People);", -1, &stmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(stmt) == SQLITE_ROW) {
                const char* name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
                if (name && std::string(name) == "PhotoID") hasPhotoId = true;
            }
            sqlite3_finalize(stmt);
        }

        if (hasPeople && !hasPhotoId) {
            std::cout << "[DB] Migrating: legacy People -> Photos+People\n";
            sqlite3_exec(db_, "DROP TABLE IF EXISTS People;", nullptr, nullptr, nullptr);
            sqlite3_exec(db_, "DROP TABLE IF EXISTS Photos;", nullptr, nullptr, nullptr);
        }
    }

    sqlite3* db_ = nullptr;
    std::mutex mutex_;
};

}
