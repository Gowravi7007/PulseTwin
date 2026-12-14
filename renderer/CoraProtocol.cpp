#include "CoraProtocol.h"

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  typedef SOCKET sock_t;
  #define CORA_BADSOCK INVALID_SOCKET
  static void closeSock(sock_t s) { closesocket(s); }
#else
  #include <sys/types.h>
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <arpa/inet.h>
  #include <fcntl.h>
  #include <unistd.h>
  typedef int sock_t;
  #define CORA_BADSOCK (-1)
  static void closeSock(sock_t s) { close(s); }
#endif

#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cctype>

static sock_t        g_sock       = CORA_BADSOCK;
static bool          g_listening  = true;
static bool          g_ever       = false;
static bool          g_beat       = false;
static unsigned      g_lastRxMs   = 0;
static unsigned long g_good = 0, g_bad = 0;
static HeartState    g_state;

// ---------------------------------------------------------------- names
const char* coraModeName(CoraMode m) {
    switch (m) { case MODE_LIVE: return "LIVE"; case MODE_REPLAY: return "REPLAY"; default: return "SIM"; }
}
const char* coraProvName(CoraProvenance p) {
    switch (p) {
    case PROV_MEASURED:  return "MEASURED";
    case PROV_ENTERED:   return "ENTERED";
    case PROV_ESTIMATED: return "ESTIMATED";
    case PROV_SIMULATED: return "SIMULATED";
    default:             return "UNAVAILABLE";
    }
}
const char* coraCondName(CoraCondition c) {
    switch (c) {
    case COND_NORMAL: return "normal"; case COND_TACHY: return "tachy";
    case COND_BRADY: return "brady";   case COND_IRREGULAR: return "irregular";
    default: return "none";
    }
}

// ---------------------------------------------------------------- tiny JSON reader
// Flat object, fixed keys. Finds  "key" <ws> : <ws>  and returns a pointer to the value.
static const char* findValue(const char* json, const char* key) {
    size_t kl = strlen(key);
    const char* p = json;
    while ((p = strchr(p, '"')) != NULL) {
        if (strncmp(p + 1, key, kl) == 0 && p[1 + kl] == '"') {
            const char* q = p + 2 + kl;
            while (isspace((unsigned char)*q)) ++q;
            if (*q == ':') {
                ++q;
                while (isspace((unsigned char)*q)) ++q;
                return q;
            }
        }
        // skip over this quoted token so we never match inside a string value
        ++p;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) ++p; ++p; }
        if (*p) ++p;
    }
    return NULL;
}
static bool readNumber(const char* json, const char* key, double& out) {
    const char* v = findValue(json, key);
    if (!v) return false;
    char* end = NULL;
    double d = strtod(v, &end);
    if (end == v || !std::isfinite(d)) return false;
    out = d; return true;
}
static bool readBool(const char* json, const char* key, bool& out) {
    const char* v = findValue(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { out = true;  return true; }
    if (strncmp(v, "false", 5) == 0) { out = false; return true; }
    return false;
}
static bool readString(const char* json, const char* key, char* buf, size_t n) {
    const char* v = findValue(json, key);
    if (!v || *v != '"') return false;
    ++v; size_t i = 0;
    while (*v && *v != '"' && i + 1 < n) buf[i++] = *v++;
    if (*v != '"') return false;
    buf[i] = '\0';
    for (size_t k = 0; k < i; ++k) buf[k] = (char)tolower((unsigned char)buf[k]);
    return true;
}

// Strict on the two labels that carry truth (mode, provenance); lenient elsewhere.
// A message with a missing/unknown mode or provenance is REJECTED, never defaulted to "live".
bool coraParseJson(const char* json, HeartState& o) {
    if (!json) return false;
    HeartState s; memset(&s, 0, sizeof(s));
    char buf[32];

    if (!readString(json, "mode", buf, sizeof(buf))) return false;
    if      (!strcmp(buf, "live"))   s.mode = MODE_LIVE;
    else if (!strcmp(buf, "replay")) s.mode = MODE_REPLAY;
    else if (!strcmp(buf, "sim"))    s.mode = MODE_SIM;
    else return false;

    if (!readString(json, "provenance", buf, sizeof(buf))) return false;
    if      (!strcmp(buf, "measured"))    s.provenance = PROV_MEASURED;
    else if (!strcmp(buf, "entered"))     s.provenance = PROV_ENTERED;
    else if (!strcmp(buf, "estimated"))   s.provenance = PROV_ESTIMATED;
    else if (!strcmp(buf, "simulated"))   s.provenance = PROV_SIMULATED;
    else if (!strcmp(buf, "unavailable")) s.provenance = PROV_UNAVAILABLE;
    else return false;

    s.condition = COND_NONE;
    if (readString(json, "condition", buf, sizeof(buf))) {
        if      (!strcmp(buf, "normal"))    s.condition = COND_NORMAL;
        else if (!strcmp(buf, "tachy"))     s.condition = COND_TACHY;
        else if (!strcmp(buf, "brady"))     s.condition = COND_BRADY;
        else if (!strcmp(buf, "irregular")) s.condition = COND_IRREGULAR;
    }

    double d;
    if (readNumber(json, "t", d)) s.t = d;
    // HR: only trusted if present, plausible, and the sender didn't mark it UNAVAILABLE.
    if (readNumber(json, "hr", d) && d >= 20.0 && d <= 250.0 && s.provenance != PROV_UNAVAILABLE) {
        s.hr = (float)d; s.hrValid = true;
    }
    if (readNumber(json, "rr_irregularity", d) && d >= 0.0 && d <= 1.0) { s.rrIrregularity = (float)d; s.rrValid = true; }
    if (readNumber(json, "quality", d)          && d >= 0.0 && d <= 1.0) { s.quality = (float)d;        s.qualityValid = true; }
    bool b; if (readBool(json, "r_peak", b)) s.rPeak = b;

    o = s;
    return true;
}

bool coraInconsistent(const HeartState& s) {
    if (s.mode == MODE_LIVE && (s.provenance == PROV_SIMULATED)) return true;   // "live" but simulated
    if (s.mode == MODE_SIM  && s.provenance == PROV_MEASURED)    return true;   // "sim" but measured
    return false;
}

// ---------------------------------------------------------------- socket
bool coraInit(int port, bool anyInterface) {
    if (g_sock != CORA_BADSOCK) return true;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
    sock_t s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s == CORA_BADSOCK) return false;

    int reuse = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, sizeof(reuse));

#ifdef _WIN32
    u_long nb = 1;
    if (ioctlsocket(s, FIONBIO, &nb) != 0) { closeSock(s); return false; }
#else
    int fl = fcntl(s, F_GETFL, 0);
    if (fl < 0 || fcntl(s, F_SETFL, fl | O_NONBLOCK) < 0) { closeSock(s); return false; }
#endif

    sockaddr_in a; memset(&a, 0, sizeof(a));
    a.sin_family      = AF_INET;
    a.sin_port        = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(anyInterface ? INADDR_ANY : INADDR_LOOPBACK);
    if (bind(s, (sockaddr*)&a, sizeof(a)) != 0) { closeSock(s); return false; }

    g_sock = s;
    return true;
}

void coraShutdown() {
    if (g_sock != CORA_BADSOCK) { closeSock(g_sock); g_sock = CORA_BADSOCK; }
#ifdef _WIN32
    WSACleanup();
#endif
}

bool coraSocketOpen() { return g_sock != CORA_BADSOCK; }

void coraPoll(unsigned nowMs) {
    if (g_sock == CORA_BADSOCK) return;
    char buf[2048];
    for (int i = 0; i < 64; ++i) {                 // bounded: never starve the render loop
        int n = (int)recvfrom(g_sock, buf, sizeof(buf) - 1, 0, NULL, NULL);
        if (n <= 0) break;                         // EWOULDBLOCK / nothing pending
        buf[n] = '\0';
        if (!g_listening) continue;                // drained, deliberately ignored
        HeartState s;
        if (coraParseJson(buf, s)) {
            g_state = s; g_ever = true; g_lastRxMs = nowMs; ++g_good;
            if (s.rPeak) g_beat = true;
        } else {
            ++g_bad;                               // malformed packets do NOT refresh the watchdog
        }
    }
}

void coraSetListening(bool on) {
    g_listening = on;
    if (!on) { g_ever = false; g_beat = false; }   // back to a clean local-demo state
}
bool coraIsListening() { return g_listening; }

CoraLink coraLink(unsigned nowMs) {
    if (!g_ever) return LINK_LOCAL_DEMO;
    return (nowMs - g_lastRxMs > CORA_TIMEOUT_MS) ? LINK_NO_DATA : LINK_STREAM;
}
const HeartState& coraState()     { return g_state; }
bool     coraEverReceived()       { return g_ever; }
unsigned coraMsSinceLastPacket(unsigned nowMs) { return g_ever ? nowMs - g_lastRxMs : 0; }
bool     coraConsumeBeat()        { bool b = g_beat; g_beat = false; return b; }
unsigned long coraGoodCount()     { return g_good; }
unsigned long coraBadCount()      { return g_bad; }
