#include "online_transport.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <utility>

#ifdef _WIN32
#include <iphlpapi.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <unistd.h>
#endif

namespace sky::net {
namespace {
#ifdef _WIN32
using SocketLength = int;

bool socketsReady() {
    struct Runtime {
        WSADATA data{};
        bool ready = WSAStartup(MAKEWORD(2, 2), &data) == 0;
        ~Runtime() { if (ready) WSACleanup(); }
    };
    static const Runtime runtime;
    return runtime.ready;
}
int lastError() { return WSAGetLastError(); }
bool wouldBlock(int error) { return error == WSAEWOULDBLOCK || error == WSAEINTR; }
bool connecting(int error) { return wouldBlock(error) || error == WSAEINPROGRESS; }
bool nonblocking(SocketHandle socket) {
    u_long enabled = 1;
    return ioctlsocket(socket, FIONBIO, &enabled) == 0;
}
#else
using SocketLength = socklen_t;

bool socketsReady() { return true; }
int lastError() { return errno; }
bool wouldBlock(int error) { return error == EAGAIN || error == EWOULDBLOCK || error == EINTR; }
bool connecting(int error) { return wouldBlock(error) || error == EINPROGRESS; }
bool nonblocking(SocketHandle socket) {
    const int flags = fcntl(socket, F_GETFL, 0);
    return flags != -1 && fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0;
}
#endif

bool setOption(const Socket& socket, int level, int option) {
    const int on = 1;
    return setsockopt(socket.get(), level, option, reinterpret_cast<const char*>(&on), sizeof(on)) == 0;
}

bool configurePeer(const Socket& socket) {
#ifdef SO_NOSIGPIPE
    if (!setOption(socket, SOL_SOCKET, SO_NOSIGPIPE)) return false;
#endif
    return nonblocking(socket.get()) && setOption(socket, IPPROTO_TCP, TCP_NODELAY);
}

constexpr std::size_t FrameLimit = 64 * 1024;
constexpr std::size_t QueueLimit = 4 * FrameLimit;
#ifdef MSG_NOSIGNAL
constexpr int SendFlags = MSG_NOSIGNAL;
#else
constexpr int SendFlags = 0;
#endif

void addAddress(std::vector<std::string>& result, const in_addr& address, unsigned port) {
    const auto ip = ntohl(address.s_addr);
    if (ip == 0 || (ip >> 24) == 127) return;
    char text[INET_ADDRSTRLEN]{};
    if (!inet_ntop(AF_INET, &address, text, sizeof(text))) return;
    const std::string endpoint = std::string(text) + ":" + std::to_string(port);
    if (std::find(result.begin(), result.end(), endpoint) == result.end()) result.push_back(endpoint);
}
}

Socket::~Socket() { close(); }
Socket::Socket(Socket&& other) noexcept : handle_(std::exchange(other.handle_, InvalidSocket)) {}
Socket& Socket::operator=(Socket&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = std::exchange(other.handle_, InvalidSocket);
    }
    return *this;
}
void Socket::close() {
    if (!*this) return;
#ifdef _WIN32
    closesocket(handle_);
#else
    ::close(handle_);
#endif
    handle_ = InvalidSocket;
}

Socket listen(unsigned& port) {
    if (!socketsReady()) return Socket{};
    Socket socket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (!socket || !nonblocking(socket.get())) return Socket{};
#ifdef _WIN32
    if (!setOption(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE)) return Socket{};
#else
    if (!setOption(socket, SOL_SOCKET, SO_REUSEADDR)) return Socket{};
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(static_cast<unsigned short>(port));
    if (::bind(socket.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
        ::listen(socket.get(), 2) != 0) return Socket{};
    SocketLength length = sizeof(address);
    if (getsockname(socket.get(), reinterpret_cast<sockaddr*>(&address), &length) != 0) return Socket{};
    port = ntohs(address.sin_port);
    return socket;
}

Socket accept(const Socket& listener, bool& failed) {
    Socket socket(::accept(listener.get(), nullptr, nullptr));
    failed = socket ? !configurePeer(socket) : !wouldBlock(lastError());
    if (failed) return Socket{};
    return socket;
}

bool parseAddress(const std::string& input, unsigned defaultPort, sockaddr_in& endpoint) {
    if (!socketsReady()) return false;
    const auto colon = input.find(':');
    const auto ip = input.substr(0, colon);
    unsigned port = defaultPort;
    if (colon != std::string::npos) {
        const char* end = input.data() + input.size();
        const auto parsed = std::from_chars(input.data() + colon + 1, end, port);
        if (parsed.ec != std::errc{} || parsed.ptr != end || port < 1 || port > 65535) return false;
    }
    endpoint = {};
    endpoint.sin_family = AF_INET;
    endpoint.sin_port = htons(static_cast<unsigned short>(port));
    return inet_pton(AF_INET, ip.c_str(), &endpoint.sin_addr) == 1;
}

Socket connect(const sockaddr_in& endpoint, ConnectResult& result) {
    result = ConnectResult::Failed;
    Socket socket(::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (!socket || !configurePeer(socket)) return Socket{};
    if (::connect(socket.get(), reinterpret_cast<const sockaddr*>(&endpoint), sizeof(endpoint)) == 0)
        result = ConnectResult::Connected;
    else if (connecting(lastError()))
        result = ConnectResult::Pending;
    else
        return Socket{};
    return socket;
}

ConnectResult connectionResult(const Socket& socket) {
#ifdef _WIN32
    fd_set writes, errors;
    FD_ZERO(&writes);
    FD_ZERO(&errors);
    FD_SET(socket.get(), &writes);
    FD_SET(socket.get(), &errors);
    timeval timeout{};
    const int ready = select(0, nullptr, &writes, &errors, &timeout);
#else
    pollfd check{socket.get(), POLLOUT, 0};
    const int ready = ::poll(&check, 1, 0);
#endif
    if (ready == 0 || (ready < 0 && wouldBlock(lastError()))) return ConnectResult::Pending;
    if (ready < 0) return ConnectResult::Failed;
    int error = 0;
    SocketLength length = sizeof(error);
    const int status = getsockopt(socket.get(), SOL_SOCKET, SO_ERROR,
                                  reinterpret_cast<char*>(&error), &length);
    return status == 0 && error == 0 ? ConnectResult::Connected : ConnectResult::Failed;
}

std::vector<std::string> localAddresses(unsigned port) {
    std::vector<std::string> result;
#ifdef _WIN32
    ULONG length = 15 * 1024;
    // Use storage with sufficient alignment for the adapter structures.
    std::vector<IP_ADAPTER_ADDRESSES> storage;
    ULONG status = ERROR_BUFFER_OVERFLOW;
    for (int attempt = 0; attempt < 2 && status == ERROR_BUFFER_OVERFLOW; ++attempt) {
        storage.resize((length + sizeof(IP_ADAPTER_ADDRESSES) - 1) / sizeof(IP_ADAPTER_ADDRESSES));
        status = GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST |
                                      GAA_FLAG_SKIP_DNS_SERVER, nullptr, storage.data(), &length);
    }
    if (status == NO_ERROR) {
        for (auto* adapter = storage.data(); adapter; adapter = adapter->Next) {
            if (adapter->OperStatus != IfOperStatusUp) continue;
            for (auto* ip = adapter->FirstUnicastAddress; ip; ip = ip->Next) {
                const auto* address = ip->Address.lpSockaddr;
                if (address && address->sa_family == AF_INET)
                    addAddress(result, reinterpret_cast<const sockaddr_in*>(address)->sin_addr, port);
            }
        }
    }
#else
    ifaddrs* interfaces = nullptr;
    if (getifaddrs(&interfaces) == 0) {
        for (auto* item = interfaces; item; item = item->ifa_next) {
            if (item->ifa_addr && item->ifa_addr->sa_family == AF_INET && (item->ifa_flags & IFF_UP))
                addAddress(result, reinterpret_cast<const sockaddr_in*>(item->ifa_addr)->sin_addr, port);
        }
        freeifaddrs(interfaces);
    }
#endif
    result.push_back("127.0.0.1:" + std::to_string(port));
    return result;
}

void Channel::open(Socket socket) {
    close();
    socket_ = std::move(socket);
}
void Channel::close() {
    socket_.close();
    input_.clear();
    output_.clear();
}
bool Channel::queue(const std::string& message) {
    if (message.size() > FrameLimit || output_.size() + message.size() + 1 > QueueLimit) return false;
    output_ += message;
    output_ += '\n';
    return true;
}
bool Channel::receive(std::vector<std::string>& messages) {
    std::array<char, 16 * 1024> buffer;
    const auto count = recv(socket_.get(), buffer.data(), static_cast<int>(buffer.size()), 0);
    if (count <= 0) return count < 0 && wouldBlock(lastError());
    input_.append(buffer.data(), static_cast<std::size_t>(count));
    std::size_t start = 0;
    for (auto end = input_.find('\n'); end != std::string::npos; end = input_.find('\n', start)) {
        if (end - start > FrameLimit) return false;
        messages.emplace_back(input_, start, end - start);
        start = end + 1;
    }
    input_.erase(0, start);
    return input_.size() <= FrameLimit;
}
bool Channel::flush() {
    if (output_.empty()) return true;
    const auto count = send(socket_.get(), output_.data(), static_cast<int>(output_.size()), SendFlags);
    if (count <= 0) return count < 0 && wouldBlock(lastError());
    output_.erase(0, static_cast<std::size_t>(count));
    return true;
}
}
