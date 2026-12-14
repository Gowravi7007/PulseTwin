#ifndef BLOOD_FLOW_H
#define BLOOD_FLOW_H

#include <GL/freeglut.h>

void initBloodFlow();
void updateBloodFlow(float dt, float cardiacPhase);
void drawBloodParticles(int viewMode, float splitDist);
void resetBloodFlow();

#endif // BLOOD_FLOW_H
