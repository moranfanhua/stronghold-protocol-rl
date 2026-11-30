#pragma once
// Zero-extra-dependency localhost HTTP JSON client for MaaCore StrongholdProtocolTaskPlugin.
// Uses ws2_32 on Windows (already linked by MaaCore) and POSIX sockets on Unix.
// Safe by design: short timeout + returns std::nullopt on any error so MAA falls back cleanly to native rules.

#include <meojson/json.hpp>

#include <chrono>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace asst::stronghold
{

struct ParsedUrl
{
    std::string host = "127.0.0.1";
    int port = 8765;
    std::string base_path;
};

inline std::optional<ParsedUrl> parse_http_url(std::string_view url)
{
    if (url.empty()) {
        return std::nullopt;
    }
    constexpr std::string_view prefix = "http://";
    if (url.starts_with(prefix)) {
        url.remove_prefix(prefix.size());
    }
    ParsedUrl out;
    const auto slash = url.find('/');
    std::string_view hostport = slash == std::string_view::npos ? url : url.substr(0, slash);
    if (slash != std::string_view::npos) {
        out.base_path = std::string(url.substr(slash));
        while (!out.base_path.empty() && out.base_path.back() == '/') {
            out.base_path.pop_back();
        }
    }
    const auto colon = hostport.rfind(':');
    if (colon != std::string_view::npos) {
        out.host = std::string(hostport.substr(0, colon));
        try {
            out.port = std::stoi(std::string(hostport.substr(colon + 1)));
        }
        catch (...) {
            return std::nullopt;
        }
    }
    else {
        out.host = std::string(hostport);
        out.port = 80;
    }
    if (out.host.empty() || out.port <= 0 || out.port > 65535) {
        return std::nullopt;
    }
    return out;
}

class StrongholdPolicyClient
{
public:
    enum class Mode
    {
        Native, // Disabled: use MAA native heuristics only
        Record, // Shadow record: run MAA native heuristics and post transitions to Python
        Rpc,    // Active policy: ask Python server for actions, fallback to native on timeout/error
    };

    void configure(std::string url, Mode mode, std::string worker_id = "maa-0", int timeout_ms = 1500)
    {
        m_mode = mode;
        m_worker_id = std::move(worker_id);
        m_timeout_ms = timeout_ms;
        m_parsed = parse_http_url(url);
        if (!m_parsed) {
            m_mode = Mode::Native;
        }
    }

    // Convenience: configure from environment variables so no GUI change is needed:
    //   MAA_STRONGHOLD_POLICY_URL=http://127.0.0.1:8765
    //   MAA_STRONGHOLD_POLICY_MODE=record | rpc | native
    //   MAA_STRONGHOLD_WORKER_ID=maa-0
    void configure_from_env()
    {
        const std::string url_env = read_env_var("MAA_STRONGHOLD_POLICY_URL");
        if (url_env.empty()) {
            m_mode = Mode::Native;
            m_parsed.reset();
            return;
        }
        Mode mode = Mode::Record;
        if (const std::string mode_env = read_env_var("MAA_STRONGHOLD_POLICY_MODE"); !mode_env.empty()) {
            if (mode_env == "rpc") {
                mode = Mode::Rpc;
            }
            else if (mode_env == "native" || mode_env == "off") {
                mode = Mode::Native;
            }
        }
        std::string worker = read_env_var("MAA_STRONGHOLD_WORKER_ID");
        if (worker.empty()) {
            worker = "maa-0";
        }
        configure(url_env, mode, std::move(worker));
    }

    bool enabled() const noexcept { return m_mode != Mode::Native && m_parsed.has_value(); }
    bool is_rpc() const noexcept { return m_mode == Mode::Rpc && m_parsed.has_value(); }
    bool is_record() const noexcept { return m_mode == Mode::Record && m_parsed.has_value(); }
    const std::string& worker_id() const noexcept { return m_worker_id; }

    std::optional<json::value> post_json(std::string_view endpoint, const json::value& payload) const
    {
        if (!enabled()) {
            return std::nullopt;
        }
        ensure_winsock();

        const auto& cfg = *m_parsed;
        const std::string body = payload.dumps();
        const std::string full_path = cfg.base_path + std::string(endpoint);

        std::ostringstream req;
        req << "POST " << full_path << " HTTP/1.1\r\n"
            << "Host: " << cfg.host << ":" << cfg.port << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << body;
        const std::string raw_req = req.str();

        addrinfo hints {};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        const std::string port_str = std::to_string(cfg.port);
        if (::getaddrinfo(cfg.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
            return std::nullopt;
        }

#ifdef _WIN32
        SOCKET sock = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (sock == INVALID_SOCKET) {
            ::freeaddrinfo(res);
            return std::nullopt;
        }
        DWORD tv = static_cast<DWORD>(m_timeout_ms);
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
        auto close_sock = [&]() { ::closesocket(sock); };
#else
        int sock = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (sock < 0) {
            ::freeaddrinfo(res);
            return std::nullopt;
        }
        timeval tv {};
        tv.tv_sec = m_timeout_ms / 1000;
        tv.tv_usec = (m_timeout_ms % 1000) * 1000;
        ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        auto close_sock = [&]() { ::close(sock); };
#endif

        if (::connect(sock, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
            close_sock();
            ::freeaddrinfo(res);
            return std::nullopt;
        }
        ::freeaddrinfo(res);

        size_t sent = 0;
        while (sent < raw_req.size()) {
            const auto n = ::send(sock, raw_req.data() + sent, static_cast<int>(raw_req.size() - sent), 0);
            if (n <= 0) {
                close_sock();
                return std::nullopt;
            }
            sent += static_cast<size_t>(n);
        }

        std::string response;
        char buf[4096];
        for (;;) {
            const auto n = ::recv(sock, buf, sizeof(buf), 0);
            if (n <= 0) {
                break;
            }
            response.append(buf, static_cast<size_t>(n));
        }
        close_sock();

        const auto header_end = response.find("\r\n\r\n");
        if (header_end == std::string::npos) {
            return std::nullopt;
        }
        const std::string_view status_line(response.data(), response.find("\r\n"));
        if (status_line.find("200") == std::string_view::npos) {
            return std::nullopt;
        }
        const std::string_view resp_body = std::string_view(response).substr(header_end + 4);
        return json::parse(resp_body);
    }

private:
    static std::string read_env_var(const char* name)
    {
#ifdef _WIN32
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, name) != 0 || !buf) {
            return {};
        }
        std::string val(buf);
        std::free(buf);
        return val;
#else
        const char* val = std::getenv(name);
        return val ? std::string(val) : std::string();
#endif
    }

    static void ensure_winsock()
    {
#ifdef _WIN32
        static const bool initialized = []() {
            WSADATA wsa {};
            return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
        }();
        (void)initialized;
#endif
    }

    Mode m_mode = Mode::Native;
    std::string m_worker_id = "maa-0";
    int m_timeout_ms = 1500;
    std::optional<ParsedUrl> m_parsed;
};

} // namespace asst::stronghold
