#include "BloodFlow.h"
#include "HeartGeometry.h"
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>

struct Vec3 {
    float x, y, z;
};

struct BloodParticle {
    float t;
    int   pathIndex;
    float speed;
};

static const Vec3 g_pathDeoxy[] = {
    {  0.96f,  2.85f, -0.22f },
    {  0.86f,  1.45f, -0.06f },
    {  0.72f,  0.62f,  0.22f },
    {  0.54f, -0.45f,  0.46f },
    {  0.34f,  1.25f,  0.66f },
    { -0.22f,  1.95f,  0.50f },
    { -0.85f,  1.82f,  0.16f }
};
static const int g_numDeoxy = sizeof(g_pathDeoxy) / sizeof(g_pathDeoxy[0]);

static const Vec3 g_pathOxy[] = {
    { -1.48f,  1.15f, -0.32f },
    { -0.72f,  0.95f, -0.05f },
    { -0.54f, -0.35f,  0.22f },
    { -0.22f,  1.65f,  0.25f },
    {  0.18f,  2.65f, -0.12f },
    {  0.68f,  1.50f, -0.50f },
    {  0.62f, -1.20f, -0.55f }
};
static const int g_numOxy = sizeof(g_pathOxy) / sizeof(g_pathOxy[0]);

static const Vec3* g_paths[2]    = { g_pathDeoxy, g_pathOxy };
static const int   g_pathLens[2] = { g_numDeoxy,  g_numOxy };

static const int PARTICLES_PER_PATH = 16;
static std::vector<BloodParticle> g_particles;

static Vec3 catmullRom(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    Vec3 r;
    r.x = 0.5f * ((2.0f * p1.x) + (-p0.x + p2.x) * t +
                  (2.0f * p0.x - 5.0f * p1.x + 4.0f * p2.x - p3.x) * t2 +
                  (-p0.x + 3.0f * p1.x - 3.0f * p2.x + p3.x) * t3);
    r.y = 0.5f * ((2.0f * p1.y) + (-p0.y + p2.y) * t +
                  (2.0f * p0.y - 5.0f * p1.y + 4.0f * p2.y - p3.y) * t2 +
                  (-p0.y + 3.0f * p1.y - 3.0f * p2.y + p3.y) * t3);
    r.z = 0.5f * ((2.0f * p1.z) + (-p0.z + p2.z) * t +
                  (2.0f * p0.z - 5.0f * p1.z + 4.0f * p2.z - p3.z) * t2 +
                  (-p0.z + 3.0f * p1.z - 3.0f * p2.z + p3.z) * t3);
    return r;
}

static Vec3 evalPath(const Vec3* pts, int n, float t) {
    if (n <= 1) return pts[0];
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    int segs = n - 1;
    float st = t * segs;
    int s = static_cast<int>(st);
    if (s >= segs) s = segs - 1;
    float lt = st - s;
    int i0 = (s > 0) ? s - 1 : 0;
    int i1 = s;
    int i2 = s + 1;
    int i3 = (s + 2 < n) ? s + 2 : n - 1;
    return catmullRom(pts[i0], pts[i1], pts[i2], pts[i3], lt);
}

static void drawFlowGuideAndArrows(int pathIndex, float offsetX) {
    const Vec3* pts = g_paths[pathIndex];
    int n = g_pathLens[pathIndex];

    glPushAttrib(GL_LIGHTING_BIT | GL_LINE_BIT);
    glDisable(GL_LIGHTING);

    if (pathIndex == 0) glColor3f(0.16f, 0.56f, 1.00f);
    else                glColor3f(1.00f, 0.22f, 0.18f);

    glLineWidth(2.2f);
    glBegin(GL_LINE_STRIP);
    const int samples = 80;
    for (int i = 0; i <= samples; ++i) {
        float t = static_cast<float>(i) / samples;
        Vec3 p = evalPath(pts, n, t);
        glVertex3f(p.x + offsetX, p.y, p.z);
    }
    glEnd();

    const float arrowTs[] = { 0.18f, 0.48f, 0.78f };
    for (float at : arrowTs) {
        Vec3 p1 = evalPath(pts, n, at);
        Vec3 p2 = evalPath(pts, n, std::min(1.0f, at + 0.03f));
        float dx = p2.x - p1.x, dy = p2.y - p1.y, dz = p2.z - p1.z;
        float len = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (len < 1e-4f) continue;
        dx /= len; dy /= len; dz /= len;

        float wx = -dy * 0.11f;
        float wy =  dx * 0.11f;
        float wz =  0.08f;

        glBegin(GL_LINES);
            glVertex3f(p2.x + offsetX, p2.y, p2.z);
            glVertex3f(p2.x - dx * 0.16f + wx + offsetX, p2.y - dy * 0.16f + wy, p2.z - dz * 0.16f + wz);

            glVertex3f(p2.x + offsetX, p2.y, p2.z);
            glVertex3f(p2.x - dx * 0.16f - wx + offsetX, p2.y - dy * 0.16f - wy, p2.z - dz * 0.16f - wz);
        glEnd();
    }

    glPopAttrib();
}

void initBloodFlow() {
    g_particles.clear();
    for (int path = 0; path < 2; ++path) {
        for (int i = 0; i < PARTICLES_PER_PATH; ++i) {
            BloodParticle p;
            p.pathIndex = path;
            p.t = static_cast<float>(i) / PARTICLES_PER_PATH;
            p.speed = 0.85f + 0.30f * (static_cast<float>(rand()) / RAND_MAX);
            g_particles.push_back(p);
        }
    }
}

void updateBloodFlow(float dt, float cardiacPhase) {
    if (heartRhythm == RHYTHM_ASYSTOLE) return;
    float speedMult = 0.7f;
    if (heartRhythm == RHYTHM_VF) speedMult = 0.15f;
    if (cardiacPhase < 0.15f)       speedMult = 1.35f;
    else if (cardiacPhase < 0.45f)  speedMult = 1.90f;

    const float baseSpeed = 0.18f;
    for (auto& p : g_particles) {
        p.t += dt * baseSpeed * p.speed * speedMult;
        while (p.t >= 1.0f) p.t -= 1.0f;
        while (p.t <  0.0f) p.t += 1.0f;
    }
}

static void renderFlowForHeart(float offsetX) {
    drawFlowGuideAndArrows(0, offsetX);
    drawFlowGuideAndArrows(1, offsetX);

    glPushAttrib(GL_LIGHTING_BIT | GL_CURRENT_BIT);
    for (const auto& p : g_particles) {
        Vec3 pos = evalPath(g_paths[p.pathIndex], g_pathLens[p.pathIndex], p.t);
        if (p.pathIndex == 0) glColor3f(0.20f, 0.58f, 1.00f);
        else                glColor3f(1.00f, 0.18f, 0.15f);

        glPushMatrix();
        float jx = 0.0f, jy = 0.0f;
        if (heartRhythm == RHYTHM_VF) {
            jx = 0.04f * std::sin(heartQuiverTime * 50.0f + p.t * 20.0f);
            jy = 0.04f * std::cos(heartQuiverTime * 63.0f + p.pathIndex * 2.0f);
        }
        glTranslatef(pos.x + offsetX + jx, pos.y + jy, pos.z);
        glutSolidSphere(0.055f, 10, 10);
        glPopMatrix();
    }
    glPopAttrib();
}

void drawBloodParticles(int viewMode, float splitDist) {
    if (g_particles.empty()) return;

    if (viewMode == VIEW_DUAL) {
        renderFlowForHeart(-2.55f);
        renderFlowForHeart( 2.55f);
    } else if (viewMode == VIEW_EXTERNAL || viewMode == VIEW_CUTAWAY) {
        renderFlowForHeart(0.0f);
    } else if (viewMode == VIEW_SPLIT) {
        float offset = std::max(0.8f, splitDist);
        renderFlowForHeart(-offset);
        renderFlowForHeart( offset);
    }
}

void resetBloodFlow() {
    initBloodFlow();
}
