#include "EcgStrip.h"
#include <GL/freeglut.h>
#include <cstring>
#include <cmath>

void drawEcgStrip(int windowWidth, int windowHeight, const float* samples, int n, const char* rhythm) {
    if (!samples || n < 2) return;
    const float x0 = 16.0f;
    const float y0 = 18.0f;
    const float w = static_cast<float>(windowWidth) - 32.0f;
    const float h = 96.0f;

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    gluOrtho2D(0.0, windowWidth, 0.0, windowHeight);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    glDisable(GL_LIGHTING);
    glDisable(GL_DEPTH_TEST);

    glColor3f(0.04f, 0.06f, 0.05f);
    glBegin(GL_QUADS);
    glVertex2f(x0, y0); glVertex2f(x0 + w, y0); glVertex2f(x0 + w, y0 + h); glVertex2f(x0, y0 + h);
    glEnd();

    glColor3f(0.10f, 0.22f, 0.16f);
    glBegin(GL_LINES);
    for (int i = 1; i < 4; ++i) {
        float y = y0 + h * (static_cast<float>(i) / 4.0f);
        glVertex2f(x0 + 4.0f, y); glVertex2f(x0 + w - 4.0f, y);
    }
    glEnd();

    float r = 0.30f, g = 0.95f, b = 0.45f;
    if (rhythm && !std::strcmp(rhythm, "vt")) { r = 0.98f; g = 0.82f; b = 0.20f; }
    else if (rhythm && !std::strcmp(rhythm, "vf")) { r = 1.0f; g = 0.30f; b = 0.22f; }
    else if (rhythm && !std::strcmp(rhythm, "asystole")) { r = 0.75f; g = 0.78f; b = 0.82f; }
    glColor3f(r, g, b);
    glLineWidth(1.6f);

    float ymin = samples[0], ymax = samples[0];
    for (int i = 1; i < n; ++i) {
        ymin = std::min(ymin, samples[i]);
        ymax = std::max(ymax, samples[i]);
    }
    float span = ymax - ymin;
    if (span < 1e-3f) span = 1.0f;

    glBegin(GL_LINE_STRIP);
    for (int i = 0; i < n; ++i) {
        float x = x0 + 8.0f + (w - 16.0f) * (static_cast<float>(i) / static_cast<float>(n - 1));
        float yn = (samples[i] - ymin) / span;
        glVertex2f(x, y0 + 10.0f + yn * (h - 20.0f));
    }
    glEnd();

    glColor3f(0.70f, 0.80f, 0.75f);
    glRasterPos2f(x0 + 8.0f, y0 + h - 14.0f);
    const char* label = "ECG strip (display only)";
    for (const char* c = label; *c; ++c) glutBitmapCharacter(GLUT_BITMAP_HELVETICA_12, *c);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);
    glMatrixMode(GL_MODELVIEW);
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);
}
