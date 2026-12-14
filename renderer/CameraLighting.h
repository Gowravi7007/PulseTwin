#ifndef CAMERA_LIGHTING_H
#define CAMERA_LIGHTING_H

#include <GL/freeglut.h>

extern float camYaw;
extern float camPitch;
extern float camDist;
extern float camPanX;
extern float camPanY;

void initLighting();
void applyCamera();
void resetCamera();
void cameraZoom(float delta);
void cameraRotate(float dYaw, float dPitch);

void cameraMouseButton(int button, int state, int x, int y);
void cameraMouseMotion(int x, int y);
void cameraMouseWheel(int wheel, int direction, int x, int y);

#endif // CAMERA_LIGHTING_H
