#define NOMINMAX
#include <GL/freeglut.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <algorithm>

#include "CameraLighting.h"
#include "HeartGeometry.h"
#include "BloodFlow.h"
#include "CoraProtocol.h"
#include "StateFile.h"
#include "EcgStrip.h"
#include "PulseHud.h"
#include "PulseApp.h"

int   viewMode     = VIEW_DUAL;
float splitDist    = 1.6f;
float clipZ        = 0.14f;
float cardiacPhase = 0.0f;
float heartRate    = 72.0f;
bool  paused       = false;
int   windowWidth  = 1280;
int   windowHeight = 720;
float lastTime     = 0.0f;
unsigned nowMs     = 0;      // GLUT elapsed ms, refreshed every timer tick
int   udpPort      = CORA_DEFAULT_PORT;
bool  udpAnyIface  = false;
bool  showLabels   = true;     // L: part labels with leader lines

static void drawText2D(float x, float y, const char* text, void* font,
                       float r = 0.92f, float g = 0.92f, float b = 0.92f) {
    if (!text || *text == '\0') return;

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluOrtho2D(0.0, static_cast<GLdouble>(windowWidth), 0.0, static_cast<GLdouble>(windowHeight));

    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    glDisable(GL_LIGHTING);
    glDisable(GL_DEPTH_TEST);

    glColor3f(r, g, b);
    glRasterPos2f(x, y);
    for (const char* c = text; *c != '\0'; ++c) {
        glutBitmapCharacter(font, *c);
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);

    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();

    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

// Filled rectangle in window pixels (same state handling as drawText2D).
static void drawRect2D(float x, float y, float w, float h, float r, float g, float b) {
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity();
    gluOrtho2D(0.0, static_cast<GLdouble>(windowWidth), 0.0, static_cast<GLdouble>(windowHeight));
    glMatrixMode(GL_MODELVIEW);  glPushMatrix(); glLoadIdentity();
    glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST);
    glColor3f(r, g, b);
    glBegin(GL_QUADS);
        glVertex2f(x, y); glVertex2f(x + w, y); glVertex2f(x + w, y + h); glVertex2f(x, y + h);
    glEnd();
    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING);
    glMatrixMode(GL_MODELVIEW);  glPopMatrix();
    glMatrixMode(GL_PROJECTION); glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

// Thin line + dot in window pixels (leader line from a label to its anatomical anchor).
static void drawLeader2D(float x0, float y0, float x1, float y1, float r, float g, float b) {
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity();
    gluOrtho2D(0.0, static_cast<GLdouble>(windowWidth), 0.0, static_cast<GLdouble>(windowHeight));
    glMatrixMode(GL_MODELVIEW);  glPushMatrix(); glLoadIdentity();
    glDisable(GL_LIGHTING); glDisable(GL_DEPTH_TEST);
    glColor3f(r, g, b); glLineWidth(1.2f);
    glBegin(GL_LINES); glVertex2f(x0, y0); glVertex2f(x1, y1); glEnd();
    glPointSize(5.0f);
    glBegin(GL_POINTS); glVertex2f(x0, y0); glEnd();
    glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHTING);
    glMatrixMode(GL_MODELVIEW);  glPopMatrix();
    glMatrixMode(GL_PROJECTION); glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

static GLdouble gMV[16], gPJ[16];
static GLint    gVP[4];

// Offset of the labelled (intact) heart in the current view.
static float labelHeartOffset() {
    if (viewMode == VIEW_DUAL)  return -2.55f;
    if (viewMode == VIEW_SPLIT) return -std::max(0.8f, splitDist);
    return 0.0f;
}

static void drawLabels() {
    glGetDoublev(GL_MODELVIEW_MATRIX, gMV);       // kept for click picking
    glGetDoublev(GL_PROJECTION_MATRIX, gPJ);
    glGetIntegerv(GL_VIEWPORT, gVP);
    if (!showLabels) return;

    float off = labelHeartOffset();
    GLdouble cx, cy, cz;
    gluProject(off, 0.6, 0.0, gMV, gPJ, gVP, &cx, &cy, &cz);     // heart centre on screen

    for (int i = 0; i < heartLabelCount(); ++i) {
        float w[3]; heartLabelWorld(i, off, w);
        GLdouble sx, sy, sz;
        if (gluProject(w[0], w[1], w[2], gMV, gPJ, gVP, &sx, &sy, &sz) != GL_TRUE) continue;
        const HeartLabel& L = heartLabelAt(i);
        bool lit = (heartFocus == 0) || (heartLabelFocus(i) == heartFocus);
        float k = lit ? 1.0f : 0.40f;
        float tw = static_cast<float>(glutBitmapLength(GLUT_BITMAP_HELVETICA_12, reinterpret_cast<const unsigned char*>(L.name)));
        bool right = (sx >= cx);
        float tx = right ? static_cast<float>(sx) + 46.0f : static_cast<float>(sx) - 46.0f - tw;
        float lx = right ? tx - 4.0f : tx + tw + 4.0f;
        drawLeader2D(static_cast<float>(sx), static_cast<float>(sy), lx, static_cast<float>(sy) + 4.0f, L.r * k, L.g * k, L.b * k);
        drawText2D(tx, static_cast<float>(sy), L.name, GLUT_BITMAP_HELVETICA_12, L.r * k, L.g * k, L.b * k);
    }
}

// Click a label (or its anchor point) to focus that chamber; click it again to clear.
static int pressX = 0, pressY = 0;
static void pickPart(int mx, int my) {
    float off = labelHeartOffset();
    float best = 45.0f; int bestFocus = -1;
    for (int i = 0; i < heartLabelCount(); ++i) {
        float w[3]; heartLabelWorld(i, off, w);
        GLdouble sx, sy, sz;
        if (gluProject(w[0], w[1], w[2], gMV, gPJ, gVP, &sx, &sy, &sz) != GL_TRUE) continue;
        float dx = static_cast<float>(sx) - mx, dy = static_cast<float>(sy) - (windowHeight - my);
        float d = std::sqrt(dx * dx + dy * dy);
        if (d < best) { best = d; bestFocus = heartLabelFocus(i); }
    }
    if (bestFocus > 0) heartFocus = (heartFocus == bestFocus) ? 0 : bestFocus;
}
void appMouse(int button, int state, int x, int y) {
    if (button == GLUT_LEFT_BUTTON && state == GLUT_DOWN) { pressX = x; pressY = y; }
    if (button == GLUT_LEFT_BUTTON && state == GLUT_UP && std::abs(x - pressX) < 4 && std::abs(y - pressY) < 4) pickPart(x, y);
    cameraMouseButton(button, state, x, y);
}

static void drawFocusPanel() {
    const char *title, *l1, *l2;
    if (!heartFocusInfo(heartFocus, &title, &l1, &l2)) return;
    drawRect2D(8.0f, 148.0f, 560.0f, 70.0f, 0.06f, 0.05f, 0.09f);
    drawText2D(16.0f, 200.0f, title, GLUT_BITMAP_HELVETICA_18, 1.0f, 0.85f, 0.55f);
    drawText2D(16.0f, 180.0f, l1, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.95f, 0.95f);
    drawText2D(16.0f, 164.0f, l2, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.95f, 0.95f);
    drawText2D(16.0f, 152.0f, "General education only. Press 0 to show all parts.", GLUT_BITMAP_HELVETICA_10, 0.65f, 0.7f, 0.8f);
}

void display() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    const PulseState& pst = pulseState();
    {
        float sd = camDist, sy = camPanY;
        camDist += 5.5f * heartExplode; camPanY += 0.45f * heartExplode;
        applyCamera();
        camDist = sd; camPanY = sy;
    }
    drawHeart(viewMode, cardiacPhase, splitDist, clipZ);
    drawBloodParticles(viewMode, splitDist);
    drawLabels();
    drawFocusPanel();
    drawEcgStrip(windowWidth, windowHeight, pst.ecg, pst.ecgN, pst.rhythm);
    drawPulseHud(windowWidth, windowHeight, pst);
    drawDisclaimerBar(windowWidth, windowHeight, pst.demo);
    glutSwapBuffers();
}

void reshape(int w, int h) {
    if (h <= 0) h = 1;
    windowWidth  = w;
    windowHeight = h;

    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, static_cast<GLdouble>(w) / static_cast<GLdouble>(h), 0.1, 100.0);
    glMatrixMode(GL_MODELVIEW);
}

void timer(int value) {
    (void)value;
    float currentTime = glutGet(GLUT_ELAPSED_TIME) * 0.001f;
    if (lastTime <= 0.0f) lastTime = currentTime;

    float dt = currentTime - lastTime;
    lastTime = currentTime;
    if (dt < 0.0f) dt = 0.0f;
    if (dt > 0.1f) dt = 0.016f;

    // smooth expand / collapse
    float explodeTarget = (viewMode == VIEW_EXPLODED) ? 1.0f : 0.0f;
    heartExplode += (explodeTarget - heartExplode) * std::min(1.0f, dt * 5.0f);
    if (std::fabs(explodeTarget - heartExplode) < 0.002f) heartExplode = explodeTarget;

    nowMs = static_cast<unsigned>(glutGet(GLUT_ELAPSED_TIME));
    coraPoll(nowMs);                       // kept so the older UDP study view still updates

    pulseAnimate(dt, paused, cardiacPhase, heartRate);
    glutPostRedisplay();
    glutTimerFunc(16, timer, 0);
}

void keyboard(unsigned char key, int x, int y) {
    (void)x; (void)y;
    if (pulseKey(key)) {
        glutPostRedisplay();
        return;
    }
    switch (key) {
    case 'e':
    case 'E':
        viewMode = VIEW_EXTERNAL;
        break;
    case 'v':
    case 'V':
        viewMode = (viewMode + 1) % 5;
        break;
    case 'b':
    case 'B':
        viewMode = VIEW_SPLIT;
        break;
    case 'd':
    case 'D':
        viewMode = VIEW_DUAL;
        heartFocus = 0;
        resetCamera();
        break;
    case 'x':
    case 'X':
        viewMode = (viewMode == VIEW_EXPLODED) ? VIEW_DUAL : VIEW_EXPLODED;
        break;
    case 'l':
    case 'L':
        showLabels = !showLabels;
        break;
    case '0':
        heartFocus = 0;
        break;
    case ' ':
        paused = !paused;
        break;
    case '+':
    case '=':
        if (coraLink(nowMs) == LINK_LOCAL_DEMO)
        heartRate = std::min(180.0f, heartRate + 5.0f);
        break;
    case '-':
    case '_':
        if (coraLink(nowMs) == LINK_LOCAL_DEMO)
        heartRate = std::max(30.0f, heartRate - 5.0f);
        break;
    case 'n':
    case 'N':
        coraSetListening(!coraIsListening());
        break;
    case 27:
        exit(0);
        break;
    default:
        break;
    }
    glutPostRedisplay();
}

void specialKeys(int key, int x, int y) {
    (void)x; (void)y;
    switch (key) {
    case GLUT_KEY_LEFT:  cameraRotate(-4.0f, 0.0f); break;
    case GLUT_KEY_RIGHT: cameraRotate( 4.0f, 0.0f); break;
    case GLUT_KEY_UP:    cameraRotate(0.0f, -4.0f); break;
    case GLUT_KEY_DOWN:  cameraRotate(0.0f,  4.0f); break;
    case GLUT_KEY_F1: heartFocus = 1; break;
    case GLUT_KEY_F2: heartFocus = 2; break;
    case GLUT_KEY_F3: heartFocus = 3; break;
    case GLUT_KEY_F4: heartFocus = 4; break;
    case GLUT_KEY_F5: heartFocus = 5; break;
    default: break;
    }
}

int main(int argc, char** argv) {
    glutInit(&argc, argv);
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) udpPort = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--any")) udpAnyIface = true;     // accept packets from other machines
    }
    if (udpPort <= 0 || udpPort > 65535) udpPort = CORA_DEFAULT_PORT;
    coraInit(udpPort, udpAnyIface);        // failure is non-fatal: app stays in labelled local demo
    atexit(coraShutdown);

    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGBA | GLUT_DEPTH | GLUT_STENCIL | GLUT_MULTISAMPLE);
    glutInitWindowSize(windowWidth, windowHeight);
    glutCreateWindow("PulseTwin - educational simulation");

    initLighting();
    initHeartGeometry();
    initBloodFlow();
    pulsePoll(1.0f);

    glutDisplayFunc(display);
    glutReshapeFunc(reshape);
    glutKeyboardFunc(keyboard);
    glutSpecialFunc(specialKeys);
    glutMouseFunc(appMouse);
    glutMotionFunc(cameraMouseMotion);
    glutMouseWheelFunc(cameraMouseWheel);

    glutTimerFunc(16, timer, 0);
    reshape(windowWidth, windowHeight);
    glutMainLoop();
    return 0;
}
