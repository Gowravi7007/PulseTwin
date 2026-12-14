#ifndef PULSE_APP_H
#define PULSE_APP_H

// Heart-only rhythm animation, CPR/arrest commands, and spec keys.

// Advances the heart from state.json. Call once per frame.
void pulseAnimate(float dt, bool paused, float& cardiacPhase, float& heartRate);

// Key handler. Returns true when the key belongs to PulseTwin.
bool pulseKey(unsigned char key);

#endif
