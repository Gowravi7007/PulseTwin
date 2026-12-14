#include "PulseApp.h"
#include "StateFile.h"
#include "HeartGeometry.h"
#include "BloodFlow.h"
#include "CameraLighting.h"

#include <cstring>
#include <cmath>

static int g_appliedRhythm = -1;

static int rhythmId(const char* r) {
    if (!std::strcmp(r, "vt")) return RHYTHM_VT;
    if (!std::strcmp(r, "vf")) return RHYTHM_VF;
    if (!std::strcmp(r, "asystole")) return RHYTHM_ASYSTOLE;
    return RHYTHM_NORMAL;
}

void pulseAnimate(float dt, bool paused, float& cardiacPhase, float& heartRate) {
    if (dt < 0.0f) dt = 0.0f;
    if (dt > 0.1f) dt = 0.016f;
    pulsePoll(dt);
    const PulseState& s = pulseState();
    int id = rhythmId(s.rhythm);
    heartRhythm = id;
    heartQuiverTime += dt;

    if (id != g_appliedRhythm) {
        g_appliedRhythm = id;
        if (id == RHYTHM_ASYSTOLE) cardiacPhase = 0.15f;
    }

    const bool freeze = paused || id == RHYTHM_ASYSTOLE;
    if (!freeze && id != RHYTHM_VF) {
        float hr = s.animBpm;
        if (id == RHYTHM_VT) hr = 180.0f;
        if (hr < 30.0f) hr = 72.0f;
        if (hr > 200.0f) hr = 200.0f;
        heartRate = hr;
        cardiacPhase += dt * (hr / 60.0f);
        while (cardiacPhase >= 1.0f) cardiacPhase -= 1.0f;
        while (cardiacPhase < 0.0f) cardiacPhase += 1.0f;
        updateBloodFlow(dt, cardiacPhase);
    } else if (!freeze && id == RHYTHM_VF) {
        heartRate = 0.0f;
        updateBloodFlow(dt * 0.2f, cardiacPhase);
    }
}

bool pulseKey(unsigned char key) {
    switch (key) {
    case 'a': case 'A':
        pulseSendCommand("arrest");
        return true;
    case 'c': case 'C':
        pulseSendCommand("cpr");
        return true;
    case 'r': case 'R':
        pulseSendCommand("reset");
        return true;
    case '1': pulseSendCommand("rhythm_normal"); return true;
    case '2': pulseSendCommand("rhythm_vt"); return true;
    case '3': pulseSendCommand("rhythm_vf"); return true;
    case '4': pulseSendCommand("rhythm_asystole"); return true;
    case '[':
        cameraZoom(0.6f);
        return true;
    case ']':
        cameraZoom(-0.6f);
        return true;
    default:
        return false;
    }
}
