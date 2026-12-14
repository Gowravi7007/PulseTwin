#include "CameraLighting.h"
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef GL_MULTISAMPLE
#define GL_MULTISAMPLE 0x809D
#endif

static const float DEFAULT_CAM_YAW   = 10.0f;
static const float DEFAULT_CAM_PITCH = 8.0f;
static const float DEFAULT_CAM_DIST  = 11.0f;
static const float DEFAULT_CAM_PAN_X = 0.0f;
static const float DEFAULT_CAM_PAN_Y = 0.15f;

float camYaw   = DEFAULT_CAM_YAW;
float camPitch = DEFAULT_CAM_PITCH;
float camDist  = DEFAULT_CAM_DIST;
float camPanX  = DEFAULT_CAM_PAN_X;
float camPanY  = DEFAULT_CAM_PAN_Y;

static int  lastMouseX     = 0;
static int  lastMouseY     = 0;
static bool mouseLeftDown  = false;
static bool mouseRightDown = false;

// Studio lighting tuned to match anatomical reference highlights & depth
static const GLfloat light0_pos[] = {  3.2f,  5.0f,  6.5f, 1.0f };
static const GLfloat light1_pos[] = { -4.2f,  2.2f,  4.5f, 1.0f };
static const GLfloat light2_pos[] = {  0.0f, -2.5f, -5.0f, 1.0f };

void initLighting() {
    GLfloat light0_diffuse[]  = { 1.00f, 0.96f, 0.93f, 1.0f };
    GLfloat light0_specular[] = { 0.85f, 0.78f, 0.75f, 1.0f };
    GLfloat light0_ambient[]  = { 0.14f, 0.10f, 0.10f, 1.0f };
    glLightfv(GL_LIGHT0, GL_POSITION, light0_pos);
    glLightfv(GL_LIGHT0, GL_DIFFUSE,  light0_diffuse);
    glLightfv(GL_LIGHT0, GL_SPECULAR, light0_specular);
    glLightfv(GL_LIGHT0, GL_AMBIENT,  light0_ambient);

    GLfloat light1_diffuse[]  = { 0.62f, 0.54f, 0.52f, 1.0f };
    GLfloat light1_specular[] = { 0.20f, 0.18f, 0.18f, 1.0f };
    GLfloat light1_ambient[]  = { 0.08f, 0.06f, 0.06f, 1.0f };
    glLightfv(GL_LIGHT1, GL_POSITION, light1_pos);
    glLightfv(GL_LIGHT1, GL_DIFFUSE,  light1_diffuse);
    glLightfv(GL_LIGHT1, GL_SPECULAR, light1_specular);
    glLightfv(GL_LIGHT1, GL_AMBIENT,  light1_ambient);

    GLfloat light2_diffuse[]  = { 0.25f, 0.30f, 0.45f, 1.0f };
    GLfloat light2_specular[] = { 0.00f, 0.00f, 0.00f, 1.0f };
    GLfloat light2_ambient[]  = { 0.00f, 0.00f, 0.00f, 1.0f };
    glLightfv(GL_LIGHT2, GL_POSITION, light2_pos);
    glLightfv(GL_LIGHT2, GL_DIFFUSE,  light2_diffuse);
    glLightfv(GL_LIGHT2, GL_SPECULAR, light2_specular);
    glLightfv(GL_LIGHT2, GL_AMBIENT,  light2_ambient);

    GLfloat globalAmbient[] = { 0.24f, 0.19f, 0.19f, 1.0f };
    glLightModelfv(GL_LIGHT_MODEL_AMBIENT, globalAmbient);
    glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE);

    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_LIGHT1);
    glEnable(GL_LIGHT2);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_NORMALIZE);
    glShadeModel(GL_SMOOTH);

    glEnable(GL_COLOR_MATERIAL);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);

    GLfloat matSpecular[] = { 0.38f, 0.32f, 0.32f, 1.0f };
    glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, matSpecular);
    glMaterialf(GL_FRONT_AND_BACK, GL_SHININESS, 32.0f);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_MULTISAMPLE);

    // Clean dark studio background matching image_28f392.jpg
    glClearColor(0.02f, 0.02f, 0.03f, 1.0f);
}

void applyCamera() {
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    float yawRad   = camYaw   * static_cast<float>(M_PI) / 180.0f;
    float pitchRad = camPitch * static_cast<float>(M_PI) / 180.0f;

    float eyeX = camPanX + camDist * std::cos(pitchRad) * std::sin(yawRad);
    float eyeY = camPanY + camDist * std::sin(pitchRad);
    float eyeZ = 0.0f    + camDist * std::cos(pitchRad) * std::cos(yawRad);

    gluLookAt(eyeX,    eyeY,    eyeZ,
              camPanX, camPanY, 0.0f,
              0.0f,    1.0f,    0.0f);

    glLightfv(GL_LIGHT0, GL_POSITION, light0_pos);
    glLightfv(GL_LIGHT1, GL_POSITION, light1_pos);
    glLightfv(GL_LIGHT2, GL_POSITION, light2_pos);
}

void resetCamera() {
    camYaw   = DEFAULT_CAM_YAW;
    camPitch = DEFAULT_CAM_PITCH;
    camDist  = DEFAULT_CAM_DIST;
    camPanX  = DEFAULT_CAM_PAN_X;
    camPanY  = DEFAULT_CAM_PAN_Y;
    glutPostRedisplay();
}

void cameraZoom(float delta) {
    camDist -= delta;
    camDist = std::max(3.5f, std::min(30.0f, camDist));
    glutPostRedisplay();
}

void cameraRotate(float dYaw, float dPitch) {
    camYaw   += dYaw;
    camPitch  = std::max(-85.0f, std::min(85.0f, camPitch + dPitch));
    glutPostRedisplay();
}

void cameraMouseButton(int button, int state, int x, int y) {
    if (button == GLUT_LEFT_BUTTON) {
        mouseLeftDown = (state == GLUT_DOWN);
    } else if (button == GLUT_RIGHT_BUTTON) {
        mouseRightDown = (state == GLUT_DOWN);
    }

    if (state == GLUT_DOWN) {
        if (button == 3) cameraZoom(0.5f);
        else if (button == 4) cameraZoom(-0.5f);
    }

    lastMouseX = x;
    lastMouseY = y;
}

void cameraMouseMotion(int x, int y) {
    int dx = x - lastMouseX;
    int dy = y - lastMouseY;

    if (mouseLeftDown) {
        cameraRotate(static_cast<float>(dx) * 0.35f, static_cast<float>(dy) * 0.35f);
    } else if (mouseRightDown) {
        camPanX -= static_cast<float>(dx) * 0.015f;
        camPanY += static_cast<float>(dy) * 0.015f;
        glutPostRedisplay();
    }

    lastMouseX = x;
    lastMouseY = y;
}

void cameraMouseWheel(int wheel, int direction, int x, int y) {
    (void)wheel; (void)x; (void)y;
    cameraZoom(static_cast<float>(direction) * 0.5f);
}
