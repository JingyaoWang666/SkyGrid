#pragma once
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#endif

namespace sky::net {
#ifdef _WIN32
using SocketHandle = SOCKET;
inline constexpr SocketHandle InvalidSocket = INVALID_SOCKET;
#else
using SocketHandle = int;
inline constexpr SocketHandle InvalidSocket = -1;
#endif

class Socket {
    SocketHandle handle_ = InvalidSocket;
public:
    explicit Socket(SocketHandle handle = InvalidSocket) : handle_(handle) {}
    ~Socket();
    Socket(Socket&& other) noexcept;
    Socket& operator=(Socket&& other) noexcept;
    explicit operator bool() const { return handle_ != InvalidSocket; }
    SocketHandle get() const { return handle_; }
    void close();
};

enum class ConnectResult { Pending, Connected, Failed };

Socket listen(unsigned& port);
Socket accept(const Socket& listener, bool& failed);
bool parseAddress(const std::string& input, unsigned defaultPort, sockaddr_in& endpoint);
Socket connect(const sockaddr_in& endpoint, ConnectResult& result);
ConnectResult connectionResult(const Socket& socket);
std::vector<std::string> localAddresses(unsigned port);

// Each TCP message is one ASCII line. Partial reads and writes stay queued.
class Channel {
    Socket socket_;
    std::string input_, output_;
public:
    void open(Socket socket);
    void close();
    explicit operator bool() const { return static_cast<bool>(socket_); }
    const Socket& socket() const { return socket_; }
    bool queue(const std::string& message);
    bool receive(std::vector<std::string>& messages);
    bool flush();
};
}
