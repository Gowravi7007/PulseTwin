#ifndef PULSE_STATE_FILE_H
#define PULSE_STATE_FILE_H

// Shared state written by Python (runtime/state.json) and read ~20 times a second.

struct PulseState {
    bool  fromFile;
    bool  demo;
    char  mode[24];
    float heightCm;
    float shoulder, hip, torso, arm, leg;
    char  bodySource[24];
    char  rhythm[16];
    float animBpm;
    float pNormal, pVt, pVf;
    float confidence;
    char  rhythmSource[48];
    char  rlAction[16];
    char  rlSource[72];
    float cprBpm;
    char  cprCue[80];
    char  cprSource[24];
    float whtr, whtrLo, whtrHi;
    char  whtrBand[40];
    char  whtrNote[180];
    char  whtrSource[24];
    char  status[220];
    float ecg[256];
    int   ecgN;
    bool  lying;
    bool  showHands;
};

const PulseState& pulseState();

// Non-blocking. Call from the frame timer; reads at most once every 50 ms.
void pulsePoll(float dtSeconds);

// Atomically replace runtime/command.json. The Python process polls it.
void pulseSendCommand(const char* cmd);

#endif
