#include "HeartGeometry.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct Pt3 {
    float x, y, z;
};

static GLUquadric* s_quadric = nullptr;

// ---------------------------------------------------------------- expansion / focus
float heartExplode = 0.0f;
int   heartFocus   = 0;
int   heartRhythm  = RHYTHM_NORMAL;
float heartQuiverTime = 0.0f;
static float s_tint = 1.0f;     // colour multiplier: dims parts that are not in focus

static void tintColor3f(float r, float g, float b) {
    glColor3f(std::min(1.0f, r * s_tint), std::min(1.0f, g * s_tint), std::min(1.0f, b * s_tint));
}

enum { PART_RA = 1, PART_LA, PART_RV, PART_LV, PART_AORTA, PART_APEX, PART_PTRUNK, PART_VENAE, PART_PVEINS };

static int focusOfPart(int p) {
    switch (p) {
    case PART_RA: case PART_VENAE:   return 1;
    case PART_LA: case PART_PVEINS:  return 2;
    case PART_RV: case PART_PTRUNK:  return 3;
    case PART_LV: case PART_APEX:    return 4;
    default:                         return 5;
    }
}
// Direction each part slides when fully expanded (heart-local units).
static void explodeVec(int p, float v[3]) {
    static const float T[10][3] = {
        { 0, 0, 0 },
        {  1.00f,  0.80f,  0.35f },   // PART_RA
        { -1.00f,  0.80f,  0.35f },   // PART_LA
        {  1.00f, -0.55f,  0.45f },   // PART_RV
        { -1.00f, -0.55f,  0.45f },   // PART_LV
        { -0.25f,  1.00f, -0.30f },   // PART_AORTA
        { -1.00f, -1.15f,  0.45f },   // PART_APEX
        {  0.30f,  0.95f,  0.45f },   // PART_PTRUNK
        {  1.00f,  0.80f,  0.35f },   // PART_VENAE   (travels with the right atrium)
        { -1.00f,  0.80f,  0.35f }    // PART_PVEINS  (travels with the left atrium)
    };
    for (int i = 0; i < 3; ++i) v[i] = T[p][i];
}
static void partBegin(int p) {
    glPushMatrix();
    float v[3]; explodeVec(p, v);
    glTranslatef(v[0] * heartExplode, v[1] * heartExplode, v[2] * heartExplode);
    if (heartFocus == 0)                   s_tint = 1.0f;
    else if (focusOfPart(p) == heartFocus) s_tint = 1.25f;
    else                                   s_tint = 0.34f;
}
static void partEnd() {
    glPopMatrix();
    s_tint = 1.0f;
}

// NOTE: this model keeps your original orientation (right-side chambers drawn on the +x side).
static const HeartLabel LABELS[] = {
    { "Aortic arch",         PART_AORTA,  0.25f,  2.75f, -0.10f, 1.00f, 0.45f, 0.40f },
    { "Aortic branches",     PART_AORTA, -0.04f,  3.38f,  0.02f, 1.00f, 0.45f, 0.40f },
    { "Pulmonary trunk",     PART_PTRUNK, 0.10f,  1.80f,  0.55f, 0.45f, 0.70f, 1.00f },
    { "Superior vena cava",  PART_VENAE,  0.96f,  2.60f, -0.20f, 0.45f, 0.70f, 1.00f },
    { "Inferior vena cava",  PART_VENAE,  0.84f, -1.00f, -0.28f, 0.45f, 0.70f, 1.00f },
    { "Pulmonary veins",     PART_PVEINS,-1.35f,  1.30f, -0.30f, 1.00f, 0.55f, 0.50f },
    { "Right atrium",        PART_RA,     0.72f,  0.94f,  0.62f, 0.95f, 0.95f, 0.95f },
    { "Left atrium",         PART_LA,    -0.68f,  0.70f,  0.55f, 0.95f, 0.95f, 0.95f },
    { "Right ventricle",     PART_RV,     0.50f, -0.35f,  0.86f, 0.95f, 0.95f, 0.95f },
    { "Left ventricle",      PART_LV,    -0.48f, -0.42f,  0.86f, 0.95f, 0.95f, 0.95f },
    { "Apex",                PART_APEX,  -0.18f, -1.62f,  0.55f, 0.95f, 0.95f, 0.95f }
};
int heartLabelCount() { return static_cast<int>(sizeof(LABELS) / sizeof(LABELS[0])); }
const HeartLabel& heartLabelAt(int i) { return LABELS[i]; }
int heartLabelFocus(int i) { return focusOfPart(LABELS[i].part); }
void heartLabelWorld(int i, float heartOffsetX, float out[3]) {
    const HeartLabel& L = LABELS[i];
    float v[3]; explodeVec(L.part, v);
    float x = L.x + v[0] * heartExplode, y = L.y + v[1] * heartExplode, z = L.z + v[2] * heartExplode;
    const float a = 8.0f * static_cast<float>(M_PI) / 180.0f;     // same 8 degree tilt as drawHeartModel
    out[0] = heartOffsetX + x * std::cos(a) - y * std::sin(a);
    out[1] = x * std::sin(a) + y * std::cos(a);
    out[2] = z;
}
bool heartFocusInfo(int focus, const char** title, const char** l1, const char** l2) {
    switch (focus) {
    case 1: *title = "RIGHT ATRIUM";     *l1 = "Receives oxygen-poor blood from the body through the vena cavae.";           *l2 = "Passes it through the tricuspid valve into the right ventricle."; return true;
    case 2: *title = "LEFT ATRIUM";      *l1 = "Receives oxygen-rich blood from the lungs through the pulmonary veins.";    *l2 = "Passes it through the mitral valve into the left ventricle."; return true;
    case 3: *title = "RIGHT VENTRICLE";  *l1 = "Pumps oxygen-poor blood to the lungs through the pulmonary trunk.";          *l2 = "Thinner wall than the left side: the lung circuit has lower pressure."; return true;
    case 4: *title = "LEFT VENTRICLE";   *l1 = "Pumps oxygen-rich blood to the whole body through the aortic valve.";        *l2 = "Has the thickest wall of the heart."; return true;
    case 5: *title = "AORTA";            *l1 = "The body's largest artery. Carries oxygen-rich blood from the left ventricle."; *l2 = "The arch gives off three branches that supply the head and arms."; return true;
    default: return false;
    }
}

static Pt3 evalCatmullRom(const Pt3* pts, int n, float t) {
    if (n <= 1) return pts[0];
    if (t <= 0.0f) return pts[0];
    if (t >= 1.0f) return pts[n - 1];

    int segs = n - 1;
    float st = t * static_cast<float>(segs);
    int s = static_cast<int>(st);
    if (s >= segs) s = segs - 1;
    float u = st - static_cast<float>(s);

    const Pt3& p0 = pts[(s > 0) ? s - 1 : 0];
    const Pt3& p1 = pts[s];
    const Pt3& p2 = pts[s + 1];
    const Pt3& p3 = pts[(s + 2 < n) ? s + 2 : n - 1];

    float u2 = u * u;
    float u3 = u2 * u;

    Pt3 out;
    out.x = 0.5f * ((2.0f * p1.x) + (-p0.x + p2.x) * u +
                    (2.0f * p0.x - 5.0f * p1.x + 4.0f * p2.x - p3.x) * u2 +
                    (-p0.x + 3.0f * p1.x - 3.0f * p2.x + p3.x) * u3);
    out.y = 0.5f * ((2.0f * p1.y) + (-p0.y + p2.y) * u +
                    (2.0f * p0.y - 5.0f * p1.y + 4.0f * p2.y - p3.y) * u2 +
                    (-p0.y + 3.0f * p1.y - 3.0f * p2.y + p3.y) * u3);
    out.z = 0.5f * ((2.0f * p1.z) + (-p0.z + p2.z) * u +
                    (2.0f * p0.z - 5.0f * p1.z + 4.0f * p2.z - p3.z) * u2 +
                    (-p0.z + 3.0f * p1.z - 3.0f * p2.z + p3.z) * u3);
    return out;
}

// Builds a smooth tubular sweep along a Catmull-Rom spline with optional thick hollow cut-wall rim
static void drawSplineVessel(const Pt3* ctrlPts, int numCtrl,
                             float rStart, float rEnd,
                             int pathSteps = 32, int radialSlices = 24,
                             bool hollowCut = false, float wallThick = 0.055f,
                             float capR = 0.90f, float capG = 0.80f, float capB = 0.70f) {
    std::vector<Pt3> spine(pathSteps + 1);
    for (int i = 0; i <= pathSteps; ++i) {
        spine[i] = evalCatmullRom(ctrlPts, numCtrl, static_cast<float>(i) / pathSteps);
    }

    std::vector<std::vector<Pt3>> outerRing(pathSteps + 1, std::vector<Pt3>(radialSlices + 1));
    std::vector<std::vector<Pt3>> innerRing(pathSteps + 1, std::vector<Pt3>(radialSlices + 1));
    std::vector<float> radii(pathSteps + 1);

    Pt3 prevT = { 0.0f, 1.0f, 0.0f };
    Pt3 prevN = { 1.0f, 0.0f, 0.0f };

    for (int i = 0; i <= pathSteps; ++i) {
        float frac = static_cast<float>(i) / pathSteps;
        radii[i] = rStart + (rEnd - rStart) * frac;

        Pt3 pPrev = spine[(i > 0) ? i - 1 : 0];
        Pt3 pNext = spine[(i < pathSteps) ? i + 1 : pathSteps];
        float tx = pNext.x - pPrev.x;
        float ty = pNext.y - pPrev.y;
        float tz = pNext.z - pPrev.z;
        float tLen = std::sqrt(tx * tx + ty * ty + tz * tz);
        if (tLen < 1e-6f) {
            tx = prevT.x; ty = prevT.y; tz = prevT.z;
        } else {
            tx /= tLen; ty /= tLen; tz /= tLen;
        }
        Pt3 T = { tx, ty, tz };

        float dotTN = T.x * prevN.x + T.y * prevN.y + T.z * prevN.z;
        float nx = prevN.x - dotTN * T.x;
        float ny = prevN.y - dotTN * T.y;
        float nz = prevN.z - dotTN * T.z;
        float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nLen < 1e-5f) {
            nx = (std::abs(T.y) < 0.9f) ? 0.0f : 1.0f;
            ny = (std::abs(T.y) < 0.9f) ? 1.0f : 0.0f;
            nz = 0.0f;
            dotTN = T.x * nx + T.y * ny + T.z * nz;
            nx -= dotTN * T.x; ny -= dotTN * T.y; nz -= dotTN * T.z;
            nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
        }
        Pt3 N = { nx / nLen, ny / nLen, nz / nLen };
        Pt3 B = {
            T.y * N.z - T.z * N.y,
            T.z * N.x - T.x * N.z,
            T.x * N.y - T.y * N.x
        };

        prevT = T;
        prevN = N;

        float rOut = radii[i];
        float rIn  = std::max(0.015f, rOut - wallThick);

        for (int j = 0; j <= radialSlices; ++j) {
            float ang = 2.0f * static_cast<float>(M_PI) * static_cast<float>(j) / radialSlices;
            float ca = std::cos(ang);
            float sa = std::sin(ang);

            float dx = ca * N.x + sa * B.x;
            float dy = ca * N.y + sa * B.y;
            float dz = ca * N.z + sa * B.z;

            outerRing[i][j] = { spine[i].x + rOut * dx, spine[i].y + rOut * dy, spine[i].z + rOut * dz };
            innerRing[i][j] = { spine[i].x + rIn  * dx, spine[i].y + rIn  * dy, spine[i].z + rIn  * dz };
        }
    }

    for (int i = 0; i < pathSteps; ++i) {
        glBegin(GL_QUAD_STRIP);
        for (int j = 0; j <= radialSlices; ++j) {
            const Pt3& p0 = outerRing[i][j];
            const Pt3& p1 = outerRing[i + 1][j];
            const Pt3& c0 = spine[i];
            const Pt3& c1 = spine[i + 1];

            float nx0 = p0.x - c0.x, ny0 = p0.y - c0.y, nz0 = p0.z - c0.z;
            float l0 = std::sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
            if (l0 > 1e-5f) glNormal3f(nx0 / l0, ny0 / l0, nz0 / l0);
            glVertex3f(p0.x, p0.y, p0.z);

            float nx1 = p1.x - c1.x, ny1 = p1.y - c1.y, nz1 = p1.z - c1.z;
            float l1 = std::sqrt(nx1 * nx1 + ny1 * ny1 + nz1 * nz1);
            if (l1 > 1e-5f) glNormal3f(nx1 / l1, ny1 / l1, nz1 / l1);
            glVertex3f(p1.x, p1.y, p1.z);
        }
        glEnd();
    }

    if (hollowCut) {
        // Dark interior vessel lumen
        glPushAttrib(GL_CURRENT_BIT);
        tintColor3f(0.16f, 0.04f, 0.05f);
        for (int i = 0; i < pathSteps; ++i) {
            glBegin(GL_QUAD_STRIP);
            for (int j = 0; j <= radialSlices; ++j) {
                const Pt3& p0 = innerRing[i][j];
                const Pt3& p1 = innerRing[i + 1][j];
                const Pt3& c0 = spine[i];
                const Pt3& c1 = spine[i + 1];

                float nx0 = c0.x - p0.x, ny0 = c0.y - p0.y, nz0 = c0.z - p0.z;
                float l0 = std::sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
                if (l0 > 1e-5f) glNormal3f(nx0 / l0, ny0 / l0, nz0 / l0);
                glVertex3f(p0.x, p0.y, p0.z);

                float nx1 = c1.x - p1.x, ny1 = c1.y - p1.y, nz1 = c1.z - p1.z;
                float l1 = std::sqrt(nx1 * nx1 + ny1 * ny1 + nz1 * nz1);
                if (l1 > 1e-5f) glNormal3f(nx1 / l1, ny1 / l1, nz1 / l1);
                glVertex3f(p1.x, p1.y, p1.z);
            }
            glEnd();
        }

        // Open cut-end wall ring (like the cut vessels in image_28f392.jpg)
        tintColor3f(capR, capG, capB);
        glBegin(GL_QUAD_STRIP);
        for (int j = 0; j <= radialSlices; ++j) {
            const Pt3& o = outerRing[pathSteps][j];
            const Pt3& in = innerRing[pathSteps][j];
            glNormal3f(0.0f, 1.0f, 0.0f);
            glVertex3f(o.x, o.y, o.z);
            glVertex3f(in.x, in.y, in.z);
        }
        glEnd();
        glPopAttrib();
    } else {
        glPushMatrix();
        glTranslatef(spine[pathSteps].x, spine[pathSteps].y, spine[pathSteps].z);
        glutSolidSphere(radii[pathSteps] * 0.99f, radialSlices, 12);
        glPopMatrix();
    }
}

// Sculpted organic anatomical chamber with trabecular / muscular lobule ridges
static void drawSculptedTissue(float rx, float ry, float rz,
                               int stacks, int slices,
                               float taperApex, float ridgeAmp, float freqU, float freqV) {
    for (int i = 0; i < stacks; ++i) {
        float v0 = static_cast<float>(i) / stacks;
        float v1 = static_cast<float>(i + 1) / stacks;
        float lat0 = static_cast<float>(M_PI) * (-0.5f + v0);
        float lat1 = static_cast<float>(M_PI) * (-0.5f + v1);

        float z0 = std::sin(lat0), zr0 = std::cos(lat0);
        float z1 = std::sin(lat1), zr1 = std::cos(lat1);

        float tScale0 = (z0 < 0.0f) ? (1.0f - taperApex * (-z0)) : 1.0f;
        float tScale1 = (z1 < 0.0f) ? (1.0f - taperApex * (-z1)) : 1.0f;

        glBegin(GL_QUAD_STRIP);
        for (int j = 0; j <= slices; ++j) {
            float u = static_cast<float>(j) / slices;
            float lng = 2.0f * static_cast<float>(M_PI) * u;
            float cx = std::cos(lng);
            float sx = std::sin(lng);

            float wave0 = 0.65f * std::sin(u * freqU * 2.0f * static_cast<float>(M_PI))
                                * std::cos(v0 * freqV * static_cast<float>(M_PI))
                        + 0.35f * std::cos((u * 13.0f + v0 * 9.0f) * static_cast<float>(M_PI));
            float wave1 = 0.65f * std::sin(u * freqU * 2.0f * static_cast<float>(M_PI))
                                * std::cos(v1 * freqV * static_cast<float>(M_PI))
                        + 0.35f * std::cos((u * 13.0f + v1 * 9.0f) * static_cast<float>(M_PI));

            float b0 = 1.0f + ridgeAmp * wave0;
            float b1 = 1.0f + ridgeAmp * wave1;

            float x0 = rx * tScale0 * b0 * cx * zr0;
            float y0 = ry * b0 * sx * zr0;
            float zc0 = rz * tScale0 * b0 * z0;

            float x1 = rx * tScale1 * b1 * cx * zr1;
            float y1 = ry * b1 * sx * zr1;
            float zc1 = rz * tScale1 * b1 * z1;

            float nx0 = cx * zr0 / (rx * tScale0 * b0);
            float ny0 = sx * zr0 / (ry * b0);
            float nz0 = z0 / (rz * tScale0 * b0);
            float l0 = std::sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0);
            if (l0 > 1e-5f) glNormal3f(nx0 / l0, ny0 / l0, nz0 / l0);
            glVertex3f(x0, y0, zc0);

            float nx1 = cx * zr1 / (rx * tScale1 * b1);
            float ny1 = sx * zr1 / (ry * b1);
            float nz1 = z1 / (rz * tScale1 * b1);
            float l1 = std::sqrt(nx1 * nx1 + ny1 * ny1 + nz1 * nz1);
            if (l1 > 1e-5f) glNormal3f(nx1 / l1, ny1 / l1, nz1 / l1);
            glVertex3f(x1, y1, zc1);
        }
        glEnd();
    }
}

// Draws a thick, meaty cross-section wall collar around the cutaway face (matching image_28f392.jpg)
static void drawCutawayWallCollar(float cx, float cy, float cz,
                                   float rx, float ry, float wallThick,
                                   float cutZ, int segments = 40) {
    (void)cz;
    glPushAttrib(GL_CURRENT_BIT);
    tintColor3f(0.84f, 0.46f, 0.43f); // Salmon-pink cut myocardium cross-section

    float rInX = std::max(0.08f, rx - wallThick);
    float rInY = std::max(0.08f, ry - wallThick);

    glBegin(GL_QUAD_STRIP);
    for (int i = 0; i <= segments; ++i) {
        float ang = 2.0f * static_cast<float>(M_PI) * static_cast<float>(i) / segments;
        float ca = std::cos(ang);
        float sa = std::sin(ang);

        glNormal3f(0.0f, 0.0f, 1.0f);
        glVertex3f(cx + rx * ca,   cy + ry * sa,   cutZ);
        glVertex3f(cx + rInX * ca, cy + rInY * sa, cutZ);
    }
    glEnd();
    glPopAttrib();
}

void initHeartGeometry() {
    if (!s_quadric) {
        s_quadric = gluNewQuadric();
        gluQuadricNormals(s_quadric, GLU_SMOOTH);
    }
}

float computePulseScale(float cardiacPhase, bool isAtrium) {
    if (heartRhythm == RHYTHM_ASYSTOLE) return 1.0f;
    if (heartRhythm == RHYTHM_VF) {
        float q = heartQuiverTime * (isAtrium ? 62.0f : 78.0f);
        return 1.0f + 0.05f * std::sin(q) + 0.03f * std::sin(q * 1.7f);
    }
    float pulse = 0.0f;
    if (isAtrium) {
        if (cardiacPhase < 0.18f) {
            float u = cardiacPhase / 0.18f;
            pulse = -0.06f * std::sin(u * static_cast<float>(M_PI));
        } else {
            float u = (cardiacPhase - 0.18f) / 0.82f;
            pulse = 0.03f * std::sin(u * static_cast<float>(M_PI));
        }
    } else {
        if (cardiacPhase >= 0.15f && cardiacPhase < 0.48f) {
            float u = (cardiacPhase - 0.15f) / 0.33f;
            pulse = -0.09f * std::sin(u * static_cast<float>(M_PI));
        } else {
            float u = (cardiacPhase >= 0.48f) ? (cardiacPhase - 0.48f) / 0.52f : (cardiacPhase + 0.52f) / 0.52f;
            pulse = 0.04f * std::sin(u * static_cast<float>(M_PI));
        }
    }
    return 1.0f + pulse;
}

static void drawGreatVessels(float pulseVent, bool cutaway) {
    partBegin(PART_VENAE);
    // Superior Vena Cava (Deoxygenated Blue, upper right/back)
    tintColor3f(0.16f, 0.34f, 0.70f);
    const Pt3 svcPts[] = {
        {  0.96f,  2.75f, -0.22f },
        {  0.90f,  1.85f, -0.15f },
        {  0.80f,  1.05f, -0.05f }
    };
    drawSplineVessel(svcPts, 3, 0.25f * pulseVent, 0.27f * pulseVent, 24, 22, cutaway, 0.045f, 0.78f, 0.68f, 0.62f);

    // Inferior Vena Cava
    const Pt3 ivcPts[] = {
        {  0.84f, -1.25f, -0.28f },
        {  0.82f, -0.20f, -0.18f },
        {  0.76f,  0.55f, -0.05f }
    };
    drawSplineVessel(ivcPts, 3, 0.24f * pulseVent, 0.24f * pulseVent, 18, 20, cutaway, 0.045f, 0.78f, 0.68f, 0.62f);
    partEnd();

    partBegin(PART_PTRUNK);
    // Pulmonary Trunk & Left/Right Pulmonary Arteries (Blue, arching across anterior base)
    tintColor3f(0.20f, 0.42f, 0.78f);
    const Pt3 ptPts[] = {
        {  0.42f,  0.28f,  0.56f },
        {  0.30f,  1.35f,  0.68f },
        {  0.02f,  1.95f,  0.48f },
        { -0.78f,  1.82f,  0.18f }
    };
    drawSplineVessel(ptPts, 4, 0.28f * pulseVent, 0.24f * pulseVent, 28, 22, cutaway, 0.05f, 0.80f, 0.72f, 0.65f);
    partEnd();

    partBegin(PART_PVEINS);
    // Pulmonary Veins (Left & Right, Oxygenated Red)
    tintColor3f(0.74f, 0.15f, 0.13f);
    const Pt3 pvLU[] = {
        { -1.52f,  1.22f, -0.35f },
        { -1.12f,  1.12f, -0.18f },
        { -0.74f,  1.02f, -0.05f }
    };
    drawSplineVessel(pvLU, 3, 0.13f, 0.14f, 16, 16, cutaway, 0.025f, 0.88f, 0.76f, 0.68f);

    const Pt3 pvLL[] = {
        { -1.46f,  0.72f, -0.35f },
        { -1.10f,  0.78f, -0.18f },
        { -0.74f,  0.84f, -0.05f }
    };
    drawSplineVessel(pvLL, 3, 0.13f, 0.14f, 16, 16, cutaway, 0.025f, 0.88f, 0.76f, 0.68f);
    partEnd();

    partBegin(PART_AORTA);
    // Aorta with Prominent Arch & 3 Superior Branches (Oxygenated Red, matching reference)
    tintColor3f(0.80f, 0.15f, 0.13f);
    const Pt3 aortaPts[] = {
        { -0.22f,  0.48f,  0.22f },
        { -0.25f,  1.95f,  0.25f },
        { -0.05f,  2.68f,  0.05f },
        {  0.52f,  2.65f, -0.28f },
        {  0.72f,  1.55f, -0.52f },
        {  0.62f, -1.20f, -0.55f }
    };
    drawSplineVessel(aortaPts, 6, 0.33f * pulseVent, 0.26f * pulseVent, 44, 26, cutaway, 0.055f, 0.90f, 0.78f, 0.68f);

    // Three branches on top of aortic arch
    const Pt3 br1[] = { {  0.16f, 2.60f, -0.06f }, {  0.26f, 3.35f, -0.06f } };
    const Pt3 br2[] = { { -0.04f, 2.64f,  0.02f }, { -0.04f, 3.38f,  0.02f } };
    const Pt3 br3[] = { { -0.23f, 2.52f,  0.08f }, { -0.35f, 3.22f,  0.08f } };
    drawSplineVessel(br1, 2, 0.11f, 0.095f, 12, 16, cutaway, 0.022f, 0.90f, 0.78f, 0.68f);
    drawSplineVessel(br2, 2, 0.10f, 0.085f, 12, 16, cutaway, 0.022f, 0.90f, 0.78f, 0.68f);
    drawSplineVessel(br3, 2, 0.10f, 0.085f, 12, 16, cutaway, 0.022f, 0.90f, 0.78f, 0.68f);
    partEnd();
}

static void drawEpicardialFatAndCoronaries(float pulseVent) {
    // Pale cream/yellow epicardial fat pads & sulcus bands (prominent in image_28f65c.png)
    tintColor3f(0.90f, 0.81f, 0.63f);
    const Pt3 fatAV[] = {
        { -0.85f,  0.34f,  0.55f },
        { -0.15f,  0.22f,  0.78f },
        {  0.68f,  0.28f,  0.62f }
    };
    drawSplineVessel(fatAV, 3, 0.13f * pulseVent, 0.10f * pulseVent, 22, 14);

    const Pt3 fatSulcus[] = {
        { -0.06f,  0.35f,  0.84f },
        { -0.18f, -0.45f,  0.88f },
        { -0.34f, -1.35f,  0.55f }
    };
    drawSplineVessel(fatSulcus, 3, 0.10f * pulseVent, 0.05f * pulseVent, 20, 12);

    // Left Anterior Descending (LAD) Coronary Artery + branches (red)
    tintColor3f(0.72f, 0.10f, 0.10f);
    const Pt3 ladPts[] = {
        { -0.15f,  1.20f,  0.70f },
        { -0.04f,  0.40f,  0.96f },
        { -0.18f, -0.55f,  0.85f },
        { -0.34f, -1.42f,  0.52f }
    };
    drawSplineVessel(ladPts, 4, 0.042f * pulseVent, 0.016f * pulseVent, 24, 10);

    const Pt3 brA[] = { { -0.06f,  0.15f,  0.93f }, { -0.48f, -0.32f,  0.76f }, { -0.82f, -0.78f,  0.48f } };
    const Pt3 brB[] = { { -0.14f, -0.30f,  0.89f }, { -0.52f, -0.78f,  0.68f } };
    drawSplineVessel(brA, 3, 0.026f * pulseVent, 0.010f * pulseVent, 16, 10);
    drawSplineVessel(brB, 2, 0.022f * pulseVent, 0.010f * pulseVent, 12, 10);

    // Great Cardiac Vein (deoxygenated blue)
    tintColor3f(0.16f, 0.32f, 0.66f);
    const Pt3 gcvPts[] = {
        { -0.24f, -1.30f,  0.56f },
        { -0.12f, -0.28f,  0.92f },
        {  0.12f,  0.62f,  0.88f },
        {  0.66f,  0.82f,  0.52f }
    };
    drawSplineVessel(gcvPts, 4, 0.036f * pulseVent, 0.022f * pulseVent, 22, 10);
}

static void drawCutawayInteriorDetail(float pulseVent, float cardiacPhase, float cutZ) {
    const float pulseAtr = computePulseScale(cardiacPhase, true);  // was undeclared in this scope
    float avOpen = (cardiacPhase < 0.15f || cardiacPhase >= 0.45f) ? 1.0f : 0.15f;

    // Deep dark myocardium chamber cavities
    tintColor3f(0.22f, 0.04f, 0.05f);
    glPushMatrix();
    glTranslatef(0.52f, -0.35f, 0.02f);
    drawSculptedTissue(0.56f * pulseVent, 0.96f * pulseVent, 0.48f * pulseVent, 20, 24, 0.35f, 0.15f, 10.0f, 10.0f);
    glPopMatrix();

    glPushMatrix();
    glTranslatef(-0.48f, -0.35f, -0.02f);
    drawSculptedTissue(0.58f * pulseVent, 1.02f * pulseVent, 0.52f * pulseVent, 20, 24, 0.42f, 0.16f, 11.0f, 10.0f);
    glPopMatrix();

    // Thick interventricular septum dividing left and right ventricles
    tintColor3f(0.72f, 0.26f, 0.24f);
    glPushMatrix();
    glTranslatef(0.02f, -0.35f, 0.04f);
    drawSculptedTissue(0.22f * pulseVent, 1.02f * pulseVent, 0.62f * pulseVent, 18, 20, 0.35f, 0.07f, 6.0f, 8.0f);
    glPopMatrix();

    // Papillary muscles & chordae tendineae inside ventricles
    tintColor3f(0.66f, 0.20f, 0.18f);
    const Pt3 papL[] = { { -0.44f, -1.08f, 0.08f }, { -0.50f, -0.32f, 0.10f } };
    const Pt3 papR[] = { {  0.48f, -0.96f, 0.10f }, {  0.54f, -0.28f, 0.12f } };
    drawSplineVessel(papL, 2, 0.12f * pulseVent, 0.07f * pulseVent, 10, 12);
    drawSplineVessel(papR, 2, 0.11f * pulseVent, 0.06f * pulseVent, 10, 12);

    // Pale cream/ivory atrioventricular valve leaflets (tricuspid & mitral)
    tintColor3f(0.92f, 0.84f, 0.74f);
    glPushMatrix();
    glTranslatef(0.55f, 0.38f, 0.12f);
    glRotatef(14.0f + avOpen * 22.0f, 0.0f, 0.0f, 1.0f);
    drawSculptedTissue(0.44f * (1.0f - 0.25f * avOpen), 0.07f, 0.34f, 12, 16, 0.0f, 0.0f, 0.0f, 0.0f);
    glPopMatrix();

    glPushMatrix();
    glTranslatef(-0.52f, 0.38f, 0.10f);
    glRotatef(-14.0f - avOpen * 22.0f, 0.0f, 0.0f, 1.0f);
    drawSculptedTissue(0.46f * (1.0f - 0.25f * avOpen), 0.07f, 0.36f, 12, 16, 0.0f, 0.0f, 0.0f, 0.0f);
    glPopMatrix();

    // Solid cut-section myocardium collars around ventricles & atria
    drawCutawayWallCollar( 0.50f, -0.35f, 0.0f, 0.76f * pulseVent, 1.15f * pulseVent, 0.20f, cutZ, 36);
    drawCutawayWallCollar(-0.48f, -0.42f, 0.0f, 0.84f * pulseVent, 1.28f * pulseVent, 0.26f, cutZ, 36);
    drawCutawayWallCollar( 0.72f,  0.94f, 0.0f, 0.68f * pulseAtr,  0.68f * pulseAtr,  0.14f, cutZ, 32);
    drawCutawayWallCollar(-0.68f,  0.94f, 0.0f, 0.64f * pulseAtr,  0.64f * pulseAtr,  0.14f, cutZ, 32);
}

void drawHeartModel(bool cutaway, float splitOffsetX, float cardiacPhase, float clipZ) {
    float pulseAtr  = computePulseScale(cardiacPhase, true);
    float pulseVent = computePulseScale(cardiacPhase, false);

    glPushMatrix();
    glTranslatef(splitOffsetX, 0.0f, 0.0f);
    glRotatef(8.0f, 0.0f, 0.0f, 1.0f);
    if (heartRhythm == RHYTHM_VF) {
        glTranslatef(0.03f * std::sin(heartQuiverTime * 43.0f),
                     0.025f * std::sin(heartQuiverTime * 57.0f),
                     0.02f * std::sin(heartQuiverTime * 51.0f));
    }

    if (cutaway) {
        drawCutawayInteriorDetail(pulseVent, cardiacPhase, clipZ);

        GLdouble clipPlane[4] = { 0.0, 0.0, -1.0, static_cast<GLdouble>(clipZ) };
        glEnable(GL_CLIP_PLANE0);
        glClipPlane(GL_CLIP_PLANE0, clipPlane);
    }

    // Right Atrium (pectinate / auricle ridges)
    partBegin(PART_RA);
    glPushMatrix();
    glTranslatef(0.72f, 0.94f, 0.08f);
    tintColor3f(0.66f, 0.22f, 0.20f);
    drawSculptedTissue(0.68f * pulseAtr, 0.68f * pulseAtr, 0.64f * pulseAtr, 24, 28, 0.12f, 0.07f, 14.0f, 12.0f);
    glPopMatrix();
    partEnd();

    // Left Atrium
    partBegin(PART_LA);
    glPushMatrix();
    glTranslatef(-0.68f, 0.94f, -0.06f);
    tintColor3f(0.70f, 0.20f, 0.19f);
    drawSculptedTissue(0.64f * pulseAtr, 0.64f * pulseAtr, 0.60f * pulseAtr, 24, 28, 0.12f, 0.06f, 12.0f, 10.0f);
    glPopMatrix();
    partEnd();

    // Right Ventricle
    partBegin(PART_RV);
    glPushMatrix();
    glTranslatef(0.50f, -0.35f, 0.18f);
    glRotatef(-14.0f, 0.0f, 0.0f, 1.0f);
    tintColor3f(0.72f, 0.24f, 0.21f);
    drawSculptedTissue(0.76f * pulseVent, 1.15f * pulseVent, 0.72f * pulseVent, 28, 32, 0.35f, 0.045f, 9.0f, 12.0f);
    glPopMatrix();
    partEnd();

    // Left Ventricle
    partBegin(PART_LV);
    glPushMatrix();
    glTranslatef(-0.48f, -0.42f, 0.12f);
    glRotatef(18.0f, 0.0f, 0.0f, 1.0f);
    tintColor3f(0.76f, 0.22f, 0.19f);
    drawSculptedTissue(0.84f * pulseVent, 1.28f * pulseVent, 0.78f * pulseVent, 28, 32, 0.42f, 0.04f, 9.0f, 12.0f);
    glPopMatrix();
    partEnd();

    // Cardiac Apex
    partBegin(PART_APEX);
    glPushMatrix();
    glTranslatef(-0.18f, -1.62f, 0.14f);
    glRotatef(26.0f, 0.0f, 0.0f, 1.0f);
    tintColor3f(0.74f, 0.21f, 0.19f);
    drawSculptedTissue(0.46f * pulseVent, 0.54f * pulseVent, 0.44f * pulseVent, 18, 22, 0.45f, 0.035f, 7.0f, 8.0f);
    glPopMatrix();
    partEnd();

    drawGreatVessels(pulseVent, cutaway);

    // Fat and coronary vessels sit on the surface, so hide them while the chambers are drawn apart.
    if (!cutaway && heartExplode < 0.02f) {
        s_tint = (heartFocus == 0) ? 1.0f : 0.28f;
        drawEpicardialFatAndCoronaries(pulseVent);
        s_tint = 1.0f;
    }

    if (cutaway) {
        glDisable(GL_CLIP_PLANE0);
    }

    glPopMatrix();
}

void drawHeart(int viewMode, float cardiacPhase, float splitDist, float clipZ) {
    if (viewMode == VIEW_DUAL) {
        drawHeartModel(false, -2.55f, cardiacPhase, clipZ);
        drawHeartModel(true,   2.55f, cardiacPhase, clipZ);
    } else if (viewMode == VIEW_EXTERNAL || viewMode == VIEW_EXPLODED) {
        drawHeartModel(false, 0.0f, cardiacPhase, clipZ);
    } else if (viewMode == VIEW_CUTAWAY) {
        drawHeartModel(true,  0.0f, cardiacPhase, clipZ);
    } else if (viewMode == VIEW_SPLIT) {
        float offset = std::max(0.8f, splitDist);
        drawHeartModel(false, -offset, cardiacPhase, clipZ);
        drawHeartModel(true,   offset, cardiacPhase, clipZ);
    }
}
