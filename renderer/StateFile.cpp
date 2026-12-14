#include "StateFile.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace {

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type;
    bool b;
    double num;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;
    Json() : type(NUL), b(false), num(0) {}
    const Json* get(const char* k) const {
        if (type != OBJ) return nullptr;
        std::map<std::string, Json>::const_iterator it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    explicit Parser(const char* s) : p(s) {}
    bool parse(Json& out) { skip(); return value(out); }
private:
    const char* p;
    void skip() { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p; }
    bool value(Json& out) {
        skip();
        if (*p == '{') return object(out);
        if (*p == '[') return array(out);
        if (*p == '"') { out.type = Json::STR; return string(out.str); }
        if (!strncmp(p, "true", 4))  { out.type = Json::BOOL; out.b = true;  p += 4; return true; }
        if (!strncmp(p, "false", 5)) { out.type = Json::BOOL; out.b = false; p += 5; return true; }
        if (!strncmp(p, "null", 4))  { out.type = Json::NUL; p += 4; return true; }
        return number(out);
    }
    bool object(Json& out) {
        out.type = Json::OBJ;
        ++p;
        skip();
        if (*p == '}') { ++p; return true; }
        while (*p) {
            skip();
            std::string key;
            if (!string(key)) return false;
            skip();
            if (*p != ':') return false;
            ++p;
            Json child;
            if (!value(child)) return false;
            out.obj[key] = child;
            skip();
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    bool array(Json& out) {
        out.type = Json::ARR;
        ++p;
        skip();
        if (*p == ']') { ++p; return true; }
        while (*p) {
            Json child;
            if (!value(child)) return false;
            out.arr.push_back(child);
            skip();
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    bool string(std::string& s) {
        skip();
        if (*p != '"') return false;
        ++p;
        s.clear();
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                ++p;
                if (*p == 'n') s.push_back('\n');
                else if (*p == 't') s.push_back('\t');
                else s.push_back(*p);
                ++p;
            } else {
                s.push_back(*p++);
            }
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }
    bool number(Json& out) {
        char* end = nullptr;
        out.num = std::strtod(p, &end);
        if (end == p) return false;
        out.type = Json::NUM;
        p = end;
        return true;
    }
};

std::string runtimeDir() {
    const char* cands[] = { "runtime", "..\\runtime", "..\\..\\runtime" };
    for (int i = 0; i < 3; ++i) {
        std::string probe = std::string(cands[i]) + "\\state.json";
        FILE* f = std::fopen(probe.c_str(), "rb");
        if (f) { std::fclose(f); return cands[i]; }
        probe = std::string(cands[i]) + "\\.";
        // directory exists if we can open a command we may have written, or user_height
        std::string marker = std::string(cands[i]) + "\\user_height.txt";
        f = std::fopen(marker.c_str(), "rb");
        if (f) { std::fclose(f); return cands[i]; }
    }
    return "runtime";
}

void copyStr(char* dst, int n, const char* src) {
    if (!src) src = "";
    std::snprintf(dst, static_cast<size_t>(n), "%s", src);
}

float numOr(const Json* j, float fallback) {
    if (!j || j->type != Json::NUM) return fallback;
    return static_cast<float>(j->num);
}

void strOr(char* dst, int n, const Json* j, const char* fallback) {
    if (j && j->type == Json::STR) copyStr(dst, n, j->str.c_str());
    else copyStr(dst, n, fallback);
}

void fillDemoEcg(PulseState& s, const char* rhythm) {
    s.ecgN = 200;
    for (int i = 0; i < s.ecgN; ++i) {
        float t = static_cast<float>(i) / 50.0f; // 4 seconds across the strip
        float y = 0.0f;
        if (!std::strcmp(rhythm, "asystole")) {
            y = 0.01f * std::sin(t * 3.0f);
        } else if (!std::strcmp(rhythm, "vf")) {
            y = 0.55f * std::sin(t * 31.0f) * std::sin(t * 7.3f) + 0.25f * std::sin(t * 18.0f);
        } else if (!std::strcmp(rhythm, "vt")) {
            float u = std::fmod(t, 0.34f) / 0.34f;
            y = std::exp(-18.0f * (u - 0.25f) * (u - 0.25f)) - 0.35f * std::exp(-40.0f * (u - 0.18f) * (u - 0.18f));
        } else {
            float u = std::fmod(t, 0.83f) / 0.83f;
            y = 0.12f * std::exp(-80.0f * (u - 0.18f) * (u - 0.18f))
              + 1.0f  * std::exp(-400.0f * (u - 0.32f) * (u - 0.32f))
              - 0.2f  * std::exp(-500.0f * (u - 0.34f) * (u - 0.34f))
              + 0.28f * std::exp(-40.0f * (u - 0.55f) * (u - 0.55f));
        }
        s.ecg[i] = y;
    }
}

PulseState makeBuiltin() {
    PulseState s;
    std::memset(&s, 0, sizeof(s));
    s.fromFile = false;
    s.demo = true;
    copyStr(s.mode, sizeof(s.mode), "idle");
    s.heightCm = 170.0f;
    s.shoulder = 0.25f; s.hip = 0.19f; s.torso = 0.30f; s.arm = 0.34f; s.leg = 0.47f;
    copyStr(s.bodySource, sizeof(s.bodySource), "demo");
    copyStr(s.rhythm, sizeof(s.rhythm), "normal");
    s.animBpm = 72.0f;
    s.pNormal = 1.0f; s.pVt = 0.0f; s.pVf = 0.0f; s.confidence = 0.0f;
    copyStr(s.rhythmSource, sizeof(s.rhythmSource), "demo-rule");
    copyStr(s.rlAction, sizeof(s.rlAction), "monitor");
    copyStr(s.rlSource, sizeof(s.rlSource), "none");
    s.cprBpm = -1.0f;
    copyStr(s.cprCue, sizeof(s.cprCue), "");
    copyStr(s.cprSource, sizeof(s.cprSource), "none");
    s.whtr = s.whtrLo = s.whtrHi = -1.0f;
    copyStr(s.whtrBand, sizeof(s.whtrBand), "");
    copyStr(s.whtrNote, sizeof(s.whtrNote), "");
    copyStr(s.whtrSource, sizeof(s.whtrSource), "none");
    copyStr(s.status, sizeof(s.status), "Renderer sample. No state.json yet.");
    s.lying = false;
    s.showHands = false;
    fillDemoEcg(s, s.rhythm);
    return s;
}

PulseState g_state = makeBuiltin();
float g_sinceRead = 1.0f;
std::string g_dir = "runtime";
int g_cmdSeq = 0;

void applyJson(const Json& root) {
    PulseState s = g_state;
    s.fromFile = true;
    const Json* demo = root.get("demo");
    s.demo = (demo && demo->type == Json::BOOL) ? demo->b : true;
    strOr(s.mode, sizeof(s.mode), root.get("mode"), "idle");
    s.heightCm = numOr(root.get("height_cm"), s.heightCm);
    s.shoulder = numOr(root.get("shoulder"), s.shoulder);
    s.hip      = numOr(root.get("hip"), s.hip);
    s.torso    = numOr(root.get("torso"), s.torso);
    s.arm      = numOr(root.get("arm"), s.arm);
    s.leg      = numOr(root.get("leg"), s.leg);
    strOr(s.bodySource, sizeof(s.bodySource), root.get("body_source"), "demo");
    strOr(s.rhythm, sizeof(s.rhythm), root.get("rhythm"), "normal");
    s.animBpm = numOr(root.get("anim_bpm"), 72.0f);
    s.pNormal = numOr(root.get("p_normal"), 0.0f);
    s.pVt     = numOr(root.get("p_vt"), 0.0f);
    s.pVf     = numOr(root.get("p_vf"), 0.0f);
    s.confidence = numOr(root.get("confidence"), 0.0f);
    strOr(s.rhythmSource, sizeof(s.rhythmSource), root.get("rhythm_source"), "demo-rule");
    strOr(s.rlAction, sizeof(s.rlAction), root.get("rl_action"), "monitor");
    strOr(s.rlSource, sizeof(s.rlSource), root.get("rl_source"), "none");
    s.cprBpm = numOr(root.get("cpr_bpm"), -1.0f);
    strOr(s.cprCue, sizeof(s.cprCue), root.get("cpr_cue"), "");
    strOr(s.cprSource, sizeof(s.cprSource), root.get("cpr_source"), "none");
    s.whtr   = numOr(root.get("whtr"), -1.0f);
    s.whtrLo = numOr(root.get("whtr_lo"), -1.0f);
    s.whtrHi = numOr(root.get("whtr_hi"), -1.0f);
    strOr(s.whtrBand, sizeof(s.whtrBand), root.get("whtr_band"), "");
    strOr(s.whtrNote, sizeof(s.whtrNote), root.get("whtr_note"), "");
    strOr(s.whtrSource, sizeof(s.whtrSource), root.get("whtr_source"), "none");
    strOr(s.status, sizeof(s.status), root.get("status"), "");
    const Json* lying = root.get("lying");
    s.lying = lying && lying->type == Json::BOOL && lying->b;
    const Json* hands = root.get("show_hands");
    s.showHands = hands && hands->type == Json::BOOL && hands->b;
    const Json* ecg = root.get("ecg");
    if (ecg && ecg->type == Json::ARR && !ecg->arr.empty()) {
        int n = static_cast<int>(ecg->arr.size());
        if (n > 256) n = 256;
        s.ecgN = 0;
        for (int i = 0; i < n; ++i) {
            if (ecg->arr[i].type != Json::NUM) continue;
            s.ecg[s.ecgN++] = static_cast<float>(ecg->arr[i].num);
        }
    } else {
        fillDemoEcg(s, s.rhythm);
    }
    g_state = s;
}

bool readFile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    if (text.empty()) return false;
    Parser parser(text.c_str());
    Json root;
    if (!parser.parse(root) || root.type != Json::OBJ) return false;
    applyJson(root);
    return true;
}

} // namespace

const PulseState& pulseState() { return g_state; }

void pulsePoll(float dtSeconds) {
    g_sinceRead += dtSeconds;
    if (g_sinceRead < 0.05f) return;
    g_sinceRead = 0.0f;
    g_dir = runtimeDir();
    readFile(g_dir + "\\state.json");
}

void applyLocalFallbackCommand(const char* cmd) {
    if (g_state.fromFile) return;
    if (!std::strcmp(cmd, "rhythm_normal")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "normal");
        g_state.animBpm = 72.0f;
        g_state.pNormal = 1.0f; g_state.pVt = 0.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "normal");
    } else if (!std::strcmp(cmd, "rhythm_vt")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vt");
        g_state.animBpm = 180.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 1.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "vt");
    } else if (!std::strcmp(cmd, "rhythm_vf")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vf");
        g_state.animBpm = 0.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 0.0f; g_state.pVf = 1.0f;
        fillDemoEcg(g_state, "vf");
    } else if (!std::strcmp(cmd, "rhythm_asystole")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "asystole");
        g_state.animBpm = 0.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 0.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "asystole");
    } else if (!std::strcmp(cmd, "arrest")) {
        copyStr(g_state.mode, sizeof(g_state.mode), "arrest");
        g_state.lying = true;
        g_state.showHands = true;
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vf");
        g_state.animBpm = 0.0f;
        fillDemoEcg(g_state, "vf");
    } else if (!std::strcmp(cmd, "cpr")) {
        copyStr(g_state.mode, sizeof(g_state.mode), "cpr");
        g_state.lying = true;
        g_state.showHands = true;
        g_state.cprBpm = 110.0f;
        copyStr(g_state.cprCue, sizeof(g_state.cprCue), "good (demo)");
        copyStr(g_state.cprSource, sizeof(g_state.cprSource), "demo");
    } else if (!std::strcmp(cmd, "reset")) {
        g_state = makeBuiltin();
    }
}

void pulseSendCommand(const char* cmd) {
    if (!cmd || !*cmd) return;
    applyLocalFallbackCommand(cmd);
    g_dir = runtimeDir();
#ifdef _WIN32
    _mkdir(g_dir.c_str());
#else
    mkdir(g_dir.c_str(), 0755);
#endif
    std::string dir = g_dir;
    std::string tmp = dir + "\\command.json.tmp";
    std::string dst = dir + "\\command.json";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        // runtime/ may not exist when the exe is launched from the project root
        std::string alt = "runtime\\command.json.tmp";
        f = std::fopen(alt.c_str(), "wb");
        if (!f) return;
        tmp = alt;
        dst = "runtime\\command.json";
    }
    std::fprintf(f, "{\"cmd\":\"%s\",\"seq\":%d}\n", cmd, ++g_cmdSeq);
    std::fclose(f);
    std::remove(dst.c_str());
    std::rename(tmp.c_str(), dst.c_str());
}
