#ifndef CORA_PROTOCOL_H
#define CORA_PROTOCOL_H
// Cora shared protocol: JSON heart-state over UDP -> HeartState, with a
// truthfulness watchdog. No socket headers leak from here (Winsock/GLUT safe).

enum CoraMode       { MODE_LIVE, MODE_REPLAY, MODE_SIM };
enum CoraCondition  { COND_NONE, COND_NORMAL, COND_TACHY, COND_BRADY, COND_IRREGULAR };
enum CoraProvenance { PROV_MEASURED, PROV_ENTERED, PROV_ESTIMATED, PROV_SIMULATED, PROV_UNAVAILABLE };

// Where the animation is currently getting its data from.
enum CoraLink {
    LINK_LOCAL_DEMO,   // no packet ever received (or network ignored): keyboard demo, labelled SIMULATED
    LINK_STREAM,       // packets arriving within the timeout
    LINK_NO_DATA       // had a stream, then it stopped -> explicit disconnected state
};

struct HeartState {
    double         t;          // sender timestamp (display/logging only; never used for the watchdog)
    CoraMode       mode;
    CoraCondition  condition;
    CoraProvenance provenance;
    float hr;                  // bpm, valid only if hrValid
    float rrIrregularity;      // 0..1, valid only if rrValid
    float quality;             // 0..1, valid only if qualityValid
    bool  rPeak;
    bool  hrValid, rrValid, qualityValid;
};

const int CORA_DEFAULT_PORT       = 9000;
const unsigned CORA_TIMEOUT_MS    = 2000;   // no valid packet this long => NO DATA

// anyInterface=false binds 127.0.0.1 only (safer default); true binds all interfaces.
bool  coraInit(int port, bool anyInterface);
void  coraShutdown();

// Drain pending datagrams (non-blocking). Call once per frame/timer tick.
void  coraPoll(unsigned nowMs);

// When false, packets are drained and discarded and the link stays LOCAL_DEMO.
void  coraSetListening(bool on);
bool  coraIsListening();

CoraLink          coraLink(unsigned nowMs);
const HeartState& coraState();              // last valid message (meaningful only if coraEverReceived())
bool              coraEverReceived();
unsigned          coraMsSinceLastPacket(unsigned nowMs);
bool              coraConsumeBeat();        // true once per r_peak:true message
unsigned long     coraGoodCount();
unsigned long     coraBadCount();
bool              coraSocketOpen();

// Truthfulness helper: true when the message itself is self-contradictory
// (e.g. mode=live but provenance=SIMULATED). HUD shows a warning, data is not hidden.
bool  coraInconsistent(const HeartState& s);

const char* coraModeName(CoraMode m);
const char* coraProvName(CoraProvenance p);
const char* coraCondName(CoraCondition c);

// Exposed for testing.
bool  coraParseJson(const char* json, HeartState& out);

#endif
