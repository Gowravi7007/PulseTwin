#include "PulseHud.h"
#include <GL/freeglut.h>
#include <cstdio>
#include <cstring>

static void textAt(float x, float y, const char* text, void* font, float r, float g, float b) {
    if (!text || !*text) return;
    glColor3f(r, g, b);
    glRasterPos2f(x, y);
    for (const char* c = text; *c; ++c) glutBitmapCharacter(font, *c);
}

static void begin2d(int w, int h) {
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluOrtho2D(0.0, w, 0.0, h);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    glDisable(GL_LIGHTING);
    glDisable(GL_DEPTH_TEST);
}

static void end2d() {
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}

static void banner(int w, int h, float y, float bh, float r, float g, float b, const char* text) {
    (void)h;
    glColor3f(r, g, b);
    glBegin(GL_QUADS);
    glVertex2f(0, y); glVertex2f(static_cast<float>(w), y);
    glVertex2f(static_cast<float>(w), y + bh); glVertex2f(0, y + bh);
    glEnd();
    int tw = glutBitmapLength(GLUT_BITMAP_HELVETICA_18, reinterpret_cast<const unsigned char*>(text));
    textAt((w - tw) * 0.5f, y + 6.0f, text, GLUT_BITMAP_HELVETICA_18, 1, 1, 1);
}

void drawDisclaimerBar(int windowWidth, int windowHeight, bool demo) {
    begin2d(windowWidth, windowHeight);
    float y = static_cast<float>(windowHeight) - 26.0f;
    banner(windowWidth, windowHeight, y, 26.0f, 0.45f, 0.22f, 0.05f,
           "Educational simulation, not a medical device");
    if (demo) {
        banner(windowWidth, windowHeight, y - 24.0f, 24.0f, 0.35f, 0.12f, 0.45f, "DEMO DATA");
    }
    end2d();
}

void drawPulseHud(int windowWidth, int windowHeight, const PulseState& s) {
    begin2d(windowWidth, windowHeight);
    float top = static_cast<float>(windowHeight) - (s.demo ? 78.0f : 54.0f);
    char buf[240];
    textAt(14, top, "PulseTwin (Heart-Only)", GLUT_BITMAP_HELVETICA_18, 1, 1, 1);
    std::snprintf(buf, sizeof(buf), "Mode %s", s.mode);
    textAt(14, top - 18, buf, GLUT_BITMAP_HELVETICA_12, 0.85f, 0.88f, 0.9f);

    std::snprintf(buf, sizeof(buf), "Rhythm %s   P(N) %.2f  P(VT) %.2f  P(VF) %.2f  conf %.2f  [%s]",
                  s.rhythm, s.pNormal, s.pVt, s.pVf, s.confidence, s.rhythmSource);
    textAt(14, top - 36, buf, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.9f, 0.7f);

    std::snprintf(buf, sizeof(buf), "Response %s   [%s]   animation %.0f bpm",
                  s.rlAction, s.rlSource, s.animBpm);
    textAt(14, top - 54, buf, GLUT_BITMAP_HELVETICA_12, 0.8f, 0.95f, 0.85f);

    if (s.cprBpm >= 0.0f || s.cprCue[0]) {
        std::snprintf(buf, sizeof(buf), "CPR %.0f /min (rate only, not depth)  %s  [%s]",
                      s.cprBpm < 0 ? 0.0f : s.cprBpm, s.cprCue, s.cprSource);
        textAt(14, top - 72, buf, GLUT_BITMAP_HELVETICA_12, 0.7f, 0.85f, 1.0f);
    }

    if (s.status[0]) {
        textAt(14, 128, s.status, GLUT_BITMAP_HELVETICA_12, 0.85f, 0.85f, 0.7f);
    }

    float rx = static_cast<float>(windowWidth) - 430.0f;
    textAt(rx, top, "1-4 Normal/VT/VF/Asystole   C CPR coach", GLUT_BITMAP_HELVETICA_12, 0.9f, 0.9f, 0.9f);
    textAt(rx, top - 16, "A arrest   R reset   Esc quit", GLUT_BITMAP_HELVETICA_12, 0.9f, 0.9f, 0.9f);
    textAt(rx, top - 32, "V heart view   X explode   L labels   F1-F5 focus", GLUT_BITMAP_HELVETICA_12, 0.75f, 0.8f, 0.85f);
    textAt(rx, top - 48, "Arrows/Drag orbit   wheel or [ ] zoom", GLUT_BITMAP_HELVETICA_12, 0.75f, 0.8f, 0.85f);
    end2d();
}
