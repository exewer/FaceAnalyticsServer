#pragma once

#include <random>
#include <string>
#include <array>

namespace fa::utils {

class NicknameGenerator {
public:
    NicknameGenerator() : rng_(std::random_device{}()) {}
    std::string generate(int length = 3) {
        static const std::array<char, 26> alphabet = {
            'a','b','c','d','e','f','g','h','i','j','k','l','m',
            'n','o','p','q','r','s','t','u','v','w','x','y','z'
        };

        std::uniform_int_distribution<size_t> dist(0, alphabet.size() - 1);
        std::string nickname;
        nickname.reserve(static_cast<size_t>(length));
        for (int i = 0; i < length; ++i) {
            nickname += alphabet[dist(rng_)];
        }
        return nickname;
    }

private:
    std::mt19937 rng_;
};

}
