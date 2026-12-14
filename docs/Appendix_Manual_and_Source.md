# PulseTwin — Appendix: User Manual & Source Code

## Appendix A: User Manual

**Disclaimer:** PulseTwin is an educational simulation, **not** a medical device. All webcam frames are processed strictly in memory (no images or video are written to disk).

### A.1 System Requirements
* **Operating System:** Windows 11 (64-bit, Build 26300 / 26H2)
* **Processor:** 12th Gen Intel(R) Core(TM) i5-1235U (12 logical processors)
* **Memory:** 8 GB RAM (7.69 GB usable)
* **Graphics:** Intel(R) Iris(R) Xe Graphics (OpenGL 2.1+ / FreeGLUT compatible)
* **Camera (Optional):** Standard USB/built-in RGB webcam (not required in `--demo` mode)
* **Software:** Python 3.12 (64-bit) with packages from `requirements.txt`, plus MinGW-w64 / MSYS2 GCC (C++17) and FreeGLUT

### A.2 Installation & Setup
1. **Python 3.12 Environment:**
   `at
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   `
2. **C++17 Renderer (if not already built):**
   * `run.bat` automatically compiles `bin\Debug\PulseTwin.exe` using `g++ -std=c++17` and FreeGLUT if the executable is missing.
   * Alternatively, open `HeartSimulator.cbp` in Code::Blocks and build the `Debug` or `Release` target.
3. **Optional — Retrain ECG ML & Evaluate RL Policy:**
   `at
   python ml\train_ecg.py
   python rl\evaluate.py
   `

### A.3 Launching PulseTwin
* **Standard mode (with webcam):**
  `at
  run.bat
  `
* **Offline / No-Camera Demo mode:**
  `at
  run.bat --demo --height 170
  `
* **Heart-only vs. Avatar CLI flags (`PulseTwin.exe`):**
  * `PulseTwin.exe --heart-only` (default: 3D four-chamber heart without body)
  * `PulseTwin.exe --avatar` (starts with full 3D anatomical avatar)

### A.4 Keyboard & Mouse Controls
| Key / Input | Action |
| :--- | :--- |
| `S` | **Body Scan:** 3-second MediaPipe Pose average (scales avatar proportions; height in cm is typed and stored in `runtime/user_height.txt`) |
| `W` | **Waist-to-Height Screen:** Adults-only opt-in (requires typing `YES`); computes front/side ellipse circumference at 62% shoulder-to-hip level |
| `A` | **Cardiac Arrest Simulation:** Replays held-out PhysioNet ECG through Random Forest + displays RL action recommendation |
| `C` | **CPR Rate Coach:** Side-view wrist oscillation tracker for pillow/manikin (`faster` / `good` / `slower` around 100–120 compressions/min; stops if horizontal person detected) |
| `R` | **Reset:** Returns to baseline normal rhythm |
| `1` – `4` | **Simulated Rhythm:** `1` Normal, `2` VT (180 bpm), `3` VF (quivering), `4` Asystole (flatline) |
| `H` | **Toggle Scene:** Switch between Heart-Only Study mode and Full Avatar mode |
| `V` | **Cutaway View:** Toggle external/cutaway heart view (in Avatar mode) or cycle heart views (in Heart-Only mode) |
| `X` / `L` | **Explode / Labels:** Separate chambers/vessels (`X`) and toggle anatomical labels (`L`) in Heart-Only mode |
| `F1` – `F5` / `0` | **Chamber Focus:** Focus on Right Atrium (`F1`), Left Atrium (`F2`), Right Ventricle (`F3`), Left Ventricle (`F4`), Aorta (`F5`), or All (`0`) |
| Arrow keys / Mouse drag | Orbit 3D camera |
| Mouse wheel / `[` `]` | Zoom camera in / out |
| `Esc` | Quit PulseTwin |

---

## Appendix B: Source Code Listing


### B.1 C++17 / OpenGL Renderer (renderer/)

#### `renderer/Avatar.cpp`
```cpp
#include "Avatar.h"
#include "HeartGeometry.h"
#include "BloodFlow.h"

#include <GL/freeglut.h>
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static GLUquadric* g_quad = nullptr;

void initAvatar() {
    if (!g_quad) {
        g_quad = gluNewQuadric();
        gluQuadricNormals(g_quad, GLU_SMOOTH);
    }
}

static void limb(float x0, float y0, float z0, float x1, float y1, float z1, float radius) {
    float dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-4f) return;
    float ddx = dx / len, ddy = dy / len, ddz = dz / len;
    // gluCylinder extends along +Z. Rotate +Z onto (ddx, ddy, ddz).
    float rx = ddy, ry = -ddx, rz = 0.0f;
    float clen = std::sqrt(rx * rx + ry * ry);
    float angle = std::acos(std::max(-1.0f, std::min(1.0f, ddz))) * 180.0f / static_cast<float>(M_PI);
    glPushMatrix();
    glTranslatef(x0, y0, z0);
    if (clen > 1e-4f) glRotatef(angle, rx, ry, rz);
    else if (ddz < 0.0f) glRotatef(180.0f, 1.0f, 0.0f, 0.0f);
    glutSolidSphere(radius, 12, 10);
    gluCylinder(g_quad, radius, radius * 0.92f, len, 12, 1);
    glTranslatef(0.0f, 0.0f, len);
    glutSolidSphere(radius * 0.92f, 12, 10);
    glPopMatrix();
}

static void skin(float r, float g, float b) { glColor3f(r, g, b); }

void drawAvatar(const PulseState& state, float handPhase, float cardiacPhase, bool cutawayHeart) {
    initAvatar();
    float shoulderF = state.shoulder > 0.05f ? state.shoulder : 0.25f;
    float hipF      = state.hip > 0.05f ? state.hip : 0.19f;
    float torsoF    = state.torso > 0.05f ? state.torso : 0.30f;
    float armF      = state.arm > 0.05f ? state.arm : 0.34f;
    float legF      = state.leg > 0.05f ? state.leg : 0.47f;

    const float H = 4.0f;
    const float yFoot = -0.5f * H;
    const float leg = legF * H;
    const float torso = torsoF * H;
    const float arm = armF * H;
    const float shoW = shoulderF * H;
    const float hipW = hipF * H;
    const float yHip = yFoot + leg;
    const float ySho = yHip + torso;
    const float yHead = ySho + 0.10f * H;
    const float chestY = ySho - 0.38f * torso;
    const float chestZ = 0.10f * H;

    glPushMatrix();
    if (state.lying) glRotatef(-90.0f, 1.0f, 0.0f, 0.0f);

    skin(0.86f, 0.72f, 0.63f);

    // Legs
    float thigh = leg * 0.48f;
    float hx = hipW * 0.45f;
    limb(-hx, yHip, 0.0f, -hx, yHip - thigh, 0.02f, 0.11f * H * (hipF / 0.19f) * 0.55f);
    limb( hx, yHip, 0.0f,  hx, yHip - thigh, 0.02f, 0.11f * H * (hipF / 0.19f) * 0.55f);
    float kneeY = yHip - thigh;
    float ankleR = 0.075f * H;
    limb(-hx, kneeY, 0.02f, -hx, yFoot + 0.04f, 0.04f, ankleR);
    limb( hx, kneeY, 0.02f,  hx, yFoot + 0.04f, 0.04f, ankleR);
    // Feet
    limb(-hx, yFoot + 0.04f, 0.04f, -hx, yFoot + 0.02f, 0.18f, 0.05f * H);
    limb( hx, yFoot + 0.04f, 0.04f,  hx, yFoot + 0.02f, 0.18f, 0.05f * H);

    // Arms (resting at the sides unless the rescuer gloves are drawn)
    float sx = shoW * 0.5f;
    float upper = arm * 0.48f;
    float fore = arm - upper;
    float armR = 0.055f * H * (shoulderF / 0.25f);
    limb(-sx, ySho, 0.0f, -sx - 0.04f, ySho - upper, 0.06f, armR);
    limb( sx, ySho, 0.0f,  sx + 0.04f, ySho - upper, 0.06f, armR);
    float elbY = ySho - upper;
    limb(-sx - 0.04f, elbY, 0.06f, -sx - 0.02f, elbY - fore, 0.08f, armR * 0.85f);
    limb( sx + 0.04f, elbY, 0.06f,  sx + 0.02f, elbY - fore, 0.08f, armR * 0.85f);

    // Neck and head
    limb(0.0f, ySho, 0.0f, 0.0f, yHead - 0.06f * H, 0.0f, 0.045f * H);
    glPushMatrix();
    glTranslatef(0.0f, yHead, 0.02f);
    glutSolidSphere(0.085f * H, 18, 14);
    glPopMatrix();

    // Pelvis
    glPushMatrix();
    glTranslatef(0.0f, yHip + 0.04f * H, 0.0f);
    glScalef(hipW * 0.55f, 0.10f * H, 0.12f * H);
    glutSolidSphere(1.0f, 16, 12);
    glPopMatrix();

    // Opaque abdomen (below the translucent chest)
    skin(0.84f, 0.70f, 0.61f);
    glPushMatrix();
    glTranslatef(0.0f, yHip + torso * 0.28f, 0.02f);
    glScalef(hipW * 0.48f, torso * 0.28f, 0.13f * H);
    glutSolidSphere(1.0f, 16, 12);
    glPopMatrix();

    // Shoulders
    glPushMatrix();
    glTranslatef(0.0f, ySho, 0.0f);
    glScalef(shoW * 0.55f, 0.07f * H, 0.10f * H);
    skin(0.86f, 0.72f, 0.63f);
    glutSolidSphere(1.0f, 16, 12);
    glPopMatrix();

    // Four-chamber heart and vessels, scaled into the chest.
    // The heart mesh is about 5 units tall; bring it down to a fraction of torso length.
    glPushMatrix();
    glTranslatef(-0.02f, chestY, 0.02f);
    float heartScale = (0.55f * torso) / 5.0f;
    glScalef(heartScale, heartScale, heartScale);
    int hv = cutawayHeart ? VIEW_CUTAWAY : VIEW_EXTERNAL;
    drawHeart(hv, cardiacPhase, 0.0f, 0.14f);
    drawBloodParticles(hv, 0.0f);
    glPopMatrix();

    // Translucent chest shell so the chambers stay visible.
    glPushMatrix();
    glTranslatef(0.0f, chestY, chestZ * 0.15f);
    glEnable(GL_BLEND);
    glDepthMask(GL_FALSE);
    glColor4f(0.90f, 0.62f, 0.58f, 0.28f);
    glScalef(shoW * 0.42f, torso * 0.34f, 0.16f * H);
    glutSolidSphere(1.0f, 22, 16);
    glDepthMask(GL_TRUE);
    glPopMatrix();

    // Rescuer gloves on the lower half of the breastbone (xiphoid side).
    if (state.showHands || state.lying) {
        float sternumTop = ySho - 0.08f * torso;
        float sternumBot = chestY - 0.22f * torso;
        float lowerHalf = 0.5f * (sternumTop + sternumBot) - 0.08f * torso;
        // Visual pump only. This distance is not a measured compression depth.
        float press = 0.0f;
        if (state.cprBpm > 10.0f) {
            press = 0.045f * (0.5f + 0.5f * std::sin(handPhase * 2.0f * static_cast<float>(M_PI)));
        }
        glColor3f(0.20f, 0.42f, 0.78f);
        glPushMatrix();
        glTranslatef(-0.06f * H, lowerHalf, 0.16f * H - press);
        glScalef(0.09f * H, 0.045f * H, 0.06f * H);
        glutSolidSphere(1.0f, 14, 12);
        glPopMatrix();
        glPushMatrix();
        glTranslatef(0.07f * H, lowerHalf + 0.01f * H, 0.15f * H - press);
        glScalef(0.09f * H, 0.045f * H, 0.06f * H);
        glutSolidSphere(1.0f, 14, 12);
        glPopMatrix();
    }

    glPopMatrix();
}

```

#### `renderer/Avatar.h`
```cpp
#ifndef PULSE_AVATAR_H
#define PULSE_AVATAR_H

#include "StateFile.h"

void initAvatar();
void drawAvatar(const PulseState& state, float handPhase, float cardiacPhase, bool cutawayHeart = false);
void avatarNoteHandPhase(float phase);

#endif

```

#### `renderer/BloodFlow.cpp`
```cpp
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

```

#### `renderer/BloodFlow.h`
```cpp
#ifndef BLOOD_FLOW_H
#define BLOOD_FLOW_H

#include <GL/freeglut.h>

void initBloodFlow();
void updateBloodFlow(float dt, float cardiacPhase);
void drawBloodParticles(int viewMode, float splitDist);
void resetBloodFlow();

#endif // BLOOD_FLOW_H

```

#### `renderer/CameraLighting.cpp`
```cpp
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

```

#### `renderer/CameraLighting.h`
```cpp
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

```

#### `renderer/CoraProtocol.cpp`
```cpp
#include "CoraProtocol.h"

#ifdef _WIN32
  #include <winsock2.h>
  #include <ws2tcpip.h>
  typedef SOCKET sock_t;
  #define CORA_BADSOCK INVALID_SOCKET
  static void closeSock(sock_t s) { closesocket(s); }
#else
  #include <sys/types.h>
  #include <sys/socket.h>
  #include <netinet/in.h>
  #include <arpa/inet.h>
  #include <fcntl.h>
  #include <unistd.h>
  typedef int sock_t;
  #define CORA_BADSOCK (-1)
  static void closeSock(sock_t s) { close(s); }
#endif

#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cctype>

static sock_t        g_sock       = CORA_BADSOCK;
static bool          g_listening  = true;
static bool          g_ever       = false;
static bool          g_beat       = false;
static unsigned      g_lastRxMs   = 0;
static unsigned long g_good = 0, g_bad = 0;
static HeartState    g_state;

// ---------------------------------------------------------------- names
const char* coraModeName(CoraMode m) {
    switch (m) { case MODE_LIVE: return "LIVE"; case MODE_REPLAY: return "REPLAY"; default: return "SIM"; }
}
const char* coraProvName(CoraProvenance p) {
    switch (p) {
    case PROV_MEASURED:  return "MEASURED";
    case PROV_ENTERED:   return "ENTERED";
    case PROV_ESTIMATED: return "ESTIMATED";
    case PROV_SIMULATED: return "SIMULATED";
    default:             return "UNAVAILABLE";
    }
}
const char* coraCondName(CoraCondition c) {
    switch (c) {
    case COND_NORMAL: return "normal"; case COND_TACHY: return "tachy";
    case COND_BRADY: return "brady";   case COND_IRREGULAR: return "irregular";
    default: return "none";
    }
}

// ---------------------------------------------------------------- tiny JSON reader
// Flat object, fixed keys. Finds  "key" <ws> : <ws>  and returns a pointer to the value.
static const char* findValue(const char* json, const char* key) {
    size_t kl = strlen(key);
    const char* p = json;
    while ((p = strchr(p, '"')) != NULL) {
        if (strncmp(p + 1, key, kl) == 0 && p[1 + kl] == '"') {
            const char* q = p + 2 + kl;
            while (isspace((unsigned char)*q)) ++q;
            if (*q == ':') {
                ++q;
                while (isspace((unsigned char)*q)) ++q;
                return q;
            }
        }
        // skip over this quoted token so we never match inside a string value
        ++p;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) ++p; ++p; }
        if (*p) ++p;
    }
    return NULL;
}
static bool readNumber(const char* json, const char* key, double& out) {
    const char* v = findValue(json, key);
    if (!v) return false;
    char* end = NULL;
    double d = strtod(v, &end);
    if (end == v || !std::isfinite(d)) return false;
    out = d; return true;
}
static bool readBool(const char* json, const char* key, bool& out) {
    const char* v = findValue(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { out = true;  return true; }
    if (strncmp(v, "false", 5) == 0) { out = false; return true; }
    return false;
}
static bool readString(const char* json, const char* key, char* buf, size_t n) {
    const char* v = findValue(json, key);
    if (!v || *v != '"') return false;
    ++v; size_t i = 0;
    while (*v && *v != '"' && i + 1 < n) buf[i++] = *v++;
    if (*v != '"') return false;
    buf[i] = '\0';
    for (size_t k = 0; k < i; ++k) buf[k] = (char)tolower((unsigned char)buf[k]);
    return true;
}

// Strict on the two labels that carry truth (mode, provenance); lenient elsewhere.
// A message with a missing/unknown mode or provenance is REJECTED, never defaulted to "live".
bool coraParseJson(const char* json, HeartState& o) {
    if (!json) return false;
    HeartState s; memset(&s, 0, sizeof(s));
    char buf[32];

    if (!readString(json, "mode", buf, sizeof(buf))) return false;
    if      (!strcmp(buf, "live"))   s.mode = MODE_LIVE;
    else if (!strcmp(buf, "replay")) s.mode = MODE_REPLAY;
    else if (!strcmp(buf, "sim"))    s.mode = MODE_SIM;
    else return false;

    if (!readString(json, "provenance", buf, sizeof(buf))) return false;
    if      (!strcmp(buf, "measured"))    s.provenance = PROV_MEASURED;
    else if (!strcmp(buf, "entered"))     s.provenance = PROV_ENTERED;
    else if (!strcmp(buf, "estimated"))   s.provenance = PROV_ESTIMATED;
    else if (!strcmp(buf, "simulated"))   s.provenance = PROV_SIMULATED;
    else if (!strcmp(buf, "unavailable")) s.provenance = PROV_UNAVAILABLE;
    else return false;

    s.condition = COND_NONE;
    if (readString(json, "condition", buf, sizeof(buf))) {
        if      (!strcmp(buf, "normal"))    s.condition = COND_NORMAL;
        else if (!strcmp(buf, "tachy"))     s.condition = COND_TACHY;
        else if (!strcmp(buf, "brady"))     s.condition = COND_BRADY;
        else if (!strcmp(buf, "irregular")) s.condition = COND_IRREGULAR;
    }

    double d;
    if (readNumber(json, "t", d)) s.t = d;
    // HR: only trusted if present, plausible, and the sender didn't mark it UNAVAILABLE.
    if (readNumber(json, "hr", d) && d >= 20.0 && d <= 250.0 && s.provenance != PROV_UNAVAILABLE) {
        s.hr = (float)d; s.hrValid = true;
    }
    if (readNumber(json, "rr_irregularity", d) && d >= 0.0 && d <= 1.0) { s.rrIrregularity = (float)d; s.rrValid = true; }
    if (readNumber(json, "quality", d)          && d >= 0.0 && d <= 1.0) { s.quality = (float)d;        s.qualityValid = true; }
    bool b; if (readBool(json, "r_peak", b)) s.rPeak = b;

    o = s;
    return true;
}

bool coraInconsistent(const HeartState& s) {
    if (s.mode == MODE_LIVE && (s.provenance == PROV_SIMULATED)) return true;   // "live" but simulated
    if (s.mode == MODE_SIM  && s.provenance == PROV_MEASURED)    return true;   // "sim" but measured
    return false;
}

// ---------------------------------------------------------------- socket
bool coraInit(int port, bool anyInterface) {
    if (g_sock != CORA_BADSOCK) return true;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
    sock_t s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s == CORA_BADSOCK) return false;

    int reuse = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, sizeof(reuse));

#ifdef _WIN32
    u_long nb = 1;
    if (ioctlsocket(s, FIONBIO, &nb) != 0) { closeSock(s); return false; }
#else
    int fl = fcntl(s, F_GETFL, 0);
    if (fl < 0 || fcntl(s, F_SETFL, fl | O_NONBLOCK) < 0) { closeSock(s); return false; }
#endif

    sockaddr_in a; memset(&a, 0, sizeof(a));
    a.sin_family      = AF_INET;
    a.sin_port        = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(anyInterface ? INADDR_ANY : INADDR_LOOPBACK);
    if (bind(s, (sockaddr*)&a, sizeof(a)) != 0) { closeSock(s); return false; }

    g_sock = s;
    return true;
}

void coraShutdown() {
    if (g_sock != CORA_BADSOCK) { closeSock(g_sock); g_sock = CORA_BADSOCK; }
#ifdef _WIN32
    WSACleanup();
#endif
}

bool coraSocketOpen() { return g_sock != CORA_BADSOCK; }

void coraPoll(unsigned nowMs) {
    if (g_sock == CORA_BADSOCK) return;
    char buf[2048];
    for (int i = 0; i < 64; ++i) {                 // bounded: never starve the render loop
        int n = (int)recvfrom(g_sock, buf, sizeof(buf) - 1, 0, NULL, NULL);
        if (n <= 0) break;                         // EWOULDBLOCK / nothing pending
        buf[n] = '\0';
        if (!g_listening) continue;                // drained, deliberately ignored
        HeartState s;
        if (coraParseJson(buf, s)) {
            g_state = s; g_ever = true; g_lastRxMs = nowMs; ++g_good;
            if (s.rPeak) g_beat = true;
        } else {
            ++g_bad;                               // malformed packets do NOT refresh the watchdog
        }
    }
}

void coraSetListening(bool on) {
    g_listening = on;
    if (!on) { g_ever = false; g_beat = false; }   // back to a clean local-demo state
}
bool coraIsListening() { return g_listening; }

CoraLink coraLink(unsigned nowMs) {
    if (!g_ever) return LINK_LOCAL_DEMO;
    return (nowMs - g_lastRxMs > CORA_TIMEOUT_MS) ? LINK_NO_DATA : LINK_STREAM;
}
const HeartState& coraState()     { return g_state; }
bool     coraEverReceived()       { return g_ever; }
unsigned coraMsSinceLastPacket(unsigned nowMs) { return g_ever ? nowMs - g_lastRxMs : 0; }
bool     coraConsumeBeat()        { bool b = g_beat; g_beat = false; return b; }
unsigned long coraGoodCount()     { return g_good; }
unsigned long coraBadCount()      { return g_bad; }

```

#### `renderer/CoraProtocol.h`
```cpp
#ifndef CORA_PROTOCOL_H
#define CORA_PROTOCOL_H
// Cora shared protocol: JSON heart-state over UDP -> HeartState, with a
// truthfulness watchdog. No socket headers leak from here (Winsock/GLUT safe).

enum CoraMode       { MODE_LIVE, MODE_REPLAY, MODE_SIM };
enum CoraCondition  { COND_NONE, COND_NORMAL, COND_TACHY, COND_BRADY, COND_IRREGULAR };
enum CoraProvenance { PROV_MEASURED, PROV_ENTERED, PROV_ESTIMATED, PROV_SIMULATED, PROV_UNAVAILABLE };

// Where the animation is currently getting its data from.
enum CoraLink {
    LINK_LOCAL_DEMO,   // no packet ever received (or network ignored): keyboard demo, labelled SIMULATED
    LINK_STREAM,       // packets arriving within the timeout
    LINK_NO_DATA       // had a stream, then it stopped -> explicit disconnected state
};

struct HeartState {
    double         t;          // sender timestamp (display/logging only; never used for the watchdog)
    CoraMode       mode;
    CoraCondition  condition;
    CoraProvenance provenance;
    float hr;                  // bpm, valid only if hrValid
    float rrIrregularity;      // 0..1, valid only if rrValid
    float quality;             // 0..1, valid only if qualityValid
    bool  rPeak;
    bool  hrValid, rrValid, qualityValid;
};

const int CORA_DEFAULT_PORT       = 9000;
const unsigned CORA_TIMEOUT_MS    = 2000;   // no valid packet this long => NO DATA

// anyInterface=false binds 127.0.0.1 only (safer default); true binds all interfaces.
bool  coraInit(int port, bool anyInterface);
void  coraShutdown();

// Drain pending datagrams (non-blocking). Call once per frame/timer tick.
void  coraPoll(unsigned nowMs);

// When false, packets are drained and discarded and the link stays LOCAL_DEMO.
void  coraSetListening(bool on);
bool  coraIsListening();

CoraLink          coraLink(unsigned nowMs);
const HeartState& coraState();              // last valid message (meaningful only if coraEverReceived())
bool              coraEverReceived();
unsigned          coraMsSinceLastPacket(unsigned nowMs);
bool              coraConsumeBeat();        // true once per r_peak:true message
unsigned long     coraGoodCount();
unsigned long     coraBadCount();
bool              coraSocketOpen();

// Truthfulness helper: true when the message itself is self-contradictory
// (e.g. mode=live but provenance=SIMULATED). HUD shows a warning, data is not hidden.
bool  coraInconsistent(const HeartState& s);

const char* coraModeName(CoraMode m);
const char* coraProvName(CoraProvenance p);
const char* coraCondName(CoraCondition c);

// Exposed for testing.
bool  coraParseJson(const char* json, HeartState& out);

#endif

```

#### `renderer/EcgStrip.cpp`
```cpp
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

```

#### `renderer/EcgStrip.h`
```cpp
#ifndef PULSE_ECG_STRIP_H
#define PULSE_ECG_STRIP_H

void drawEcgStrip(int windowWidth, int windowHeight, const float* samples, int n, const char* rhythm);

#endif

```

#### `renderer/HeartGeometry.cpp`
```cpp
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

```

#### `renderer/HeartGeometry.h`
```cpp
#ifndef HEART_GEOMETRY_H
#define HEART_GEOMETRY_H

#include <GL/freeglut.h>

enum ViewMode {
    VIEW_DUAL     = 0, // Side-by-side External + Cutaway
    VIEW_EXTERNAL = 1, // [E] External intact heart view (ref 2)
    VIEW_CUTAWAY  = 2, // [C] Internal cutaway view (ref 1)
    VIEW_SPLIT    = 3, // [B] Split / separated view
    VIEW_EXPLODED = 4  // [X] Expanded view: every chamber and great vessel separated and labelled
};

// ---- Expansion / labelling / focus (driven from main.cpp) ----
extern float heartExplode;   // 0 = assembled ... 1 = fully expanded (animated by main.cpp)
extern int   heartFocus;     // 0 = all, 1 right atrium, 2 left atrium, 3 right ventricle, 4 left ventricle, 5 aorta

enum HeartRhythm { RHYTHM_NORMAL = 0, RHYTHM_VT = 1, RHYTHM_VF = 2, RHYTHM_ASYSTOLE = 3 };
extern int   heartRhythm;
extern float heartQuiverTime;

struct HeartLabel {
    const char* name;
    int   part;              // internal part id (moves with the expansion)
    float x, y, z;           // anchor on the part, heart-local coordinates
    float r, g, b;           // label colour
};
int                heartLabelCount();
const HeartLabel&  heartLabelAt(int i);
int                heartLabelFocus(int i);                       // which focus group (1..5) this label belongs to
void               heartLabelWorld(int i, float heartOffsetX, float out[3]);  // current world position (follows expansion)
bool               heartFocusInfo(int focus, const char** title, const char** line1, const char** line2);

void initHeartGeometry();
float computePulseScale(float cardiacPhase, bool isAtrium);
void drawHeartModel(bool cutaway, float splitOffsetX, float cardiacPhase, float clipZ = 0.14f);
void drawHeart(int viewMode, float cardiacPhase, float splitDist, float clipZ);

#endif // HEART_GEOMETRY_H

```

#### `renderer/main.cpp`
```cpp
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
#include "Avatar.h"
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

static void drawStatusBanner(const char* text, float r, float g, float b) {
    const float h = 24.0f;
    drawRect2D(0.0f, static_cast<float>(windowHeight) - h, static_cast<float>(windowWidth), h, r, g, b);
    int tw = glutBitmapLength(GLUT_BITMAP_HELVETICA_18, reinterpret_cast<const unsigned char*>(text));
    drawText2D((windowWidth - tw) * 0.5f, static_cast<float>(windowHeight) - 18.0f, text,
               GLUT_BITMAP_HELVETICA_18, 1.0f, 1.0f, 1.0f);
}

static void drawHUD() {
    const CoraLink link = coraLink(nowMs);
    const HeartState& st = coraState();
    char buf[160];

    // ---- 1. Top banner: ALWAYS says what kind of data this is. Never "LIVE" unless mode == live.
    if (link == LINK_NO_DATA) {
        snprintf(buf, sizeof(buf), "NO DATA - STREAM LOST (last packet %.1f s ago)", coraMsSinceLastPacket(nowMs) / 1000.0f);
        drawStatusBanner(buf, 0.70f, 0.10f, 0.10f);
    } else if (link == LINK_LOCAL_DEMO) {
        drawStatusBanner(coraIsListening() ? "LOCAL DEMO (keyboard) - SIMULATED - waiting for Cora stream"
                                           : "LOCAL DEMO (keyboard) - SIMULATED - network ignored",
                         0.38f, 0.22f, 0.58f);
    } else if (st.mode == MODE_LIVE) {
        drawStatusBanner("LIVE STREAM", 0.10f, 0.50f, 0.20f);
    } else if (st.mode == MODE_REPLAY) {
        drawStatusBanner("REPLAY - NOT LIVE DATA", 0.78f, 0.50f, 0.05f);
    } else {
        drawStatusBanner("SIMULATED DATA - NOT LIVE", 0.38f, 0.22f, 0.58f);
    }

    float topY = static_cast<float>(windowHeight) - 50.0f;

    drawText2D(14.0f, topY, "3D HUMAN HEART - PUMPING SIMULATION", GLUT_BITMAP_HELVETICA_18, 1.0f, 1.0f, 1.0f);

    const char* subLabel = "EXTERNAL + CUTAWAY HEART MODEL";
    if (viewMode == VIEW_EXTERNAL) subLabel = "EXTERNAL HEART MODEL";
    else if (viewMode == VIEW_CUTAWAY) subLabel = "INTERNAL CUTAWAY HEART MODEL";
    else if (viewMode == VIEW_SPLIT) subLabel = "SPLIT HEART VIEW";
    else if (viewMode == VIEW_EXPLODED) subLabel = "EXPANDED VIEW: EACH CHAMBER AND THE AORTA SEPARATED";

    drawText2D(14.0f, topY - 22.0f, subLabel, GLUT_BITMAP_HELVETICA_12, 0.85f, 0.85f, 0.85f);
    drawText2D(14.0f, topY - 38.0f, "Generic educational model - not patient anatomy. Not a diagnosis.",
               GLUT_BITMAP_HELVETICA_12, 0.72f, 0.78f, 0.85f);

    float rightX = static_cast<float>(windowWidth) - 300.0f;
    drawText2D(rightX, topY,          "E: External | V: Cutaway | B: Split", GLUT_BITMAP_HELVETICA_12, 0.92f, 0.92f, 0.92f);
    drawText2D(rightX, topY - 18.0f, "SPACE: Pause | +/-: Rate (local demo only)", GLUT_BITMAP_HELVETICA_12, 0.92f, 0.92f, 0.92f);
    drawText2D(rightX, topY - 36.0f, "Arrows: Rotate | [ ]: Zoom | H: Avatar", GLUT_BITMAP_HELVETICA_12, 0.92f, 0.92f, 0.92f);
    drawText2D(rightX - 20.0f, topY - 54.0f, "X: Expand | L: Labels | F1-F5 or click: Focus", GLUT_BITMAP_HELVETICA_12, 0.92f, 0.92f, 0.92f);

    // ---- 2. Data panel (right). Every number carries its provenance; absent => UNAVAILABLE / "--".
    float y = topY - 70.0f;
    const float L = 16.0f;
    const float dr = 0.92f, dg = 0.92f, db = 0.92f;

    if (link == LINK_STREAM) {
        if (st.hrValid) snprintf(buf, sizeof(buf), "Heart rate: %.0f bpm [%s]", st.hr, coraProvName(st.provenance));
        else            snprintf(buf, sizeof(buf), "Heart rate: UNAVAILABLE [%s]", coraProvName(st.provenance));
        drawText2D(rightX, y, buf, GLUT_BITMAP_HELVETICA_12, dr, dg, db); y -= L;

        if (st.qualityValid) {
            snprintf(buf, sizeof(buf), "Signal quality: %.2f%s", st.quality, st.quality < 0.5f ? "  (LOW)" : "");
            drawText2D(rightX, y, buf, GLUT_BITMAP_HELVETICA_12, st.quality < 0.5f ? 1.0f : dr, st.quality < 0.5f ? 0.7f : dg, st.quality < 0.5f ? 0.2f : db);
        } else drawText2D(rightX, y, "Signal quality: UNAVAILABLE", GLUT_BITMAP_HELVETICA_12, dr, dg, db);
        y -= L;

        if (st.rrValid) snprintf(buf, sizeof(buf), "RR irregularity: %.2f [%s]", st.rrIrregularity, coraProvName(st.provenance));
        else            snprintf(buf, sizeof(buf), "RR irregularity: UNAVAILABLE");
        drawText2D(rightX, y, buf, GLUT_BITMAP_HELVETICA_12, dr, dg, db); y -= L;

        snprintf(buf, sizeof(buf), "Pattern label: %s (educational, not a diagnosis)", coraCondName(st.condition));
        drawText2D(rightX - 60.0f, y, buf, GLUT_BITMAP_HELVETICA_12, dr, dg, db); y -= L;

        snprintf(buf, sizeof(buf), "Source mode: %s", coraModeName(st.mode));
        drawText2D(rightX, y, buf, GLUT_BITMAP_HELVETICA_12, dr, dg, db); y -= L;

        if (coraInconsistent(st)) {
            drawText2D(rightX - 60.0f, y, "WARNING: mode/provenance conflict in stream - do not trust",
                       GLUT_BITMAP_HELVETICA_12, 1.0f, 0.35f, 0.20f);
            y -= L;
        }
    } else if (link == LINK_NO_DATA) {
        drawText2D(rightX, y, "Heart rate: --  (no data)",       GLUT_BITMAP_HELVETICA_12, 1.0f, 0.45f, 0.40f); y -= L;
        drawText2D(rightX, y, "Signal quality: --",              GLUT_BITMAP_HELVETICA_12, 1.0f, 0.45f, 0.40f); y -= L;
        drawText2D(rightX, y, "Animation frozen until data resumes", GLUT_BITMAP_HELVETICA_12, 1.0f, 0.45f, 0.40f); y -= L;
    } else {
        snprintf(buf, sizeof(buf), "Heart rate: %.0f bpm [SIMULATED]", heartRate);
        drawText2D(rightX, y, buf, GLUT_BITMAP_HELVETICA_12, dr, dg, db); y -= L;
    }
    // Never measured by this viewer; always labelled.
    drawText2D(rightX, y, "Ejection fraction: UNAVAILABLE",  GLUT_BITMAP_HELVETICA_12, 0.70f, 0.70f, 0.70f); y -= L;
    drawText2D(rightX, y, "Chamber pressures: UNAVAILABLE",  GLUT_BITMAP_HELVETICA_12, 0.70f, 0.70f, 0.70f); y -= L;

    // ---- 3. Bottom-left legend + status (original items preserved).
    const char* stText = paused ? "PAUSED" : (link == LINK_NO_DATA ? "FROZEN (NO DATA)" : "PUMPING");
    char stBuf[64];
    snprintf(stBuf, sizeof(stBuf), "STATUS: %s", stText);
    snprintf(buf, sizeof(buf), "UDP :%d  ok=%lu bad=%lu%s", udpPort, coraGoodCount(), coraBadCount(),
             coraSocketOpen() ? "" : "  (socket unavailable)");

    drawText2D(14.0f, 76.0f, "RED: Oxygenated Blood",   GLUT_BITMAP_HELVETICA_12, 1.00f, 0.28f, 0.24f);
    drawText2D(14.0f, 60.0f, "BLUE: Deoxygenated Blood", GLUT_BITMAP_HELVETICA_12, 0.28f, 0.62f, 1.00f);
    drawText2D(14.0f, 36.0f, buf,   GLUT_BITMAP_HELVETICA_12, 0.65f, 0.70f, 0.75f);
    drawText2D(14.0f, 20.0f, stBuf, GLUT_BITMAP_HELVETICA_12, 0.92f, 0.92f, 0.92f);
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
    drawRect2D(8.0f, 96.0f, 560.0f, 70.0f, 0.06f, 0.05f, 0.09f);
    drawText2D(16.0f, 148.0f, title, GLUT_BITMAP_HELVETICA_18, 1.0f, 0.85f, 0.55f);
    drawText2D(16.0f, 128.0f, l1, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.95f, 0.95f);
    drawText2D(16.0f, 112.0f, l2, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.95f, 0.95f);
    drawText2D(16.0f, 100.0f, "General education only. Press 0 to show all parts.", GLUT_BITMAP_HELVETICA_10, 0.65f, 0.7f, 0.8f);
}

void display() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    const PulseState& pst = pulseState();
    const bool avatar = pulseAvatarScene();
    {
        float sd = camDist, sy = camPanY;
        if (!avatar) {
            camDist += 5.5f * heartExplode; camPanY += 0.45f * heartExplode;
        }
        applyCamera();
        camDist = sd; camPanY = sy;
    }
    if (avatar) {
        drawAvatar(pst, pulseHandPhase(), cardiacPhase, pulseAvatarCutaway());
        drawEcgStrip(windowWidth, windowHeight, pst.ecg, pst.ecgN, pst.rhythm);
        drawPulseHud(windowWidth, windowHeight, pst);
    } else {
        drawHeart(viewMode, cardiacPhase, splitDist, clipZ);
        drawBloodParticles(viewMode, splitDist);
        drawLabels();
        drawHUD();
        drawFocusPanel();
    }
    drawDisclaimerBar(windowWidth, windowHeight, avatar && pst.demo);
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
    const CoraLink link = coraLink(nowMs);

    if (pulseAvatarScene()) {
        pulseAnimate(dt, paused, cardiacPhase, heartRate);
        glutPostRedisplay();
        glutTimerFunc(16, timer, 0);
        return;
    }

    // Animation rate source:
    //   LOCAL_DEMO -> keyboard heartRate (labelled SIMULATED)
    //   STREAM     -> hr from packet if valid, otherwise hold previous rate (HUD says UNAVAILABLE)
    //   NO_DATA    -> frozen, never "pretend" the heart is still beating
    float animHR = heartRate;
    if (link == LINK_STREAM && coraState().hrValid)
        animHR = std::min(180.0f, std::max(30.0f, coraState().hr));   // clamp motion only; HUD shows raw value

    bool beat = coraConsumeBeat();
    if (link == LINK_STREAM && beat) cardiacPhase = 0.0f;             // sync systole onset to R-peak

    if (!paused && link != LINK_NO_DATA) {
        cardiacPhase += dt * (animHR / 60.0f);
        while (cardiacPhase >= 1.0f) cardiacPhase -= 1.0f;
        while (cardiacPhase <  0.0f) cardiacPhase += 1.0f;
        updateBloodFlow(dt, cardiacPhase);
    }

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
        if (pulseAvatarScene()) pulseToggleScene();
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
        if (pulseAvatarScene()) pulseToggleScene();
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
        else if (!strcmp(argv[i], "--heart-only")) pulseSetAvatarScene(false);
        else if (!strcmp(argv[i], "--avatar")) pulseSetAvatarScene(true);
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
    initAvatar();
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

```

#### `renderer/PulseApp.cpp`
```cpp
#include "PulseApp.h"
#include "StateFile.h"
#include "HeartGeometry.h"
#include "BloodFlow.h"
#include "CameraLighting.h"

#include <cstring>
#include <cmath>

static bool  g_avatar = false;
static bool  g_avatarCutaway = false;
static float g_handPhase = 0.0f;
static int   g_appliedRhythm = -1;

bool pulseAvatarScene() { return g_avatar; }
void pulseSetAvatarScene(bool enabled) { g_avatar = enabled; }
bool pulseAvatarCutaway() { return g_avatarCutaway; }
void pulseToggleScene() { g_avatar = !g_avatar; }
float pulseHandPhase() { return g_handPhase; }

static int rhythmId(const char* r) {
    if (!std::strcmp(r, "vt")) return RHYTHM_VT;
    if (!std::strcmp(r, "vf")) return RHYTHM_VF;
    if (!std::strcmp(r, "asystole")) return RHYTHM_ASYSTOLE;
    return RHYTHM_NORMAL;
}

void pulseAnimate(float dt, bool paused, float& cardiacPhase, float& heartRate) {
    if (dt < 0.0f) dt = 0.0f;
    if (dt > 0.1f) dt = 0.016f;
    pulsePoll(dt);
    const PulseState& s = pulseState();
    int id = rhythmId(s.rhythm);
    heartRhythm = id;
    heartQuiverTime += dt;

    if (id != g_appliedRhythm) {
        g_appliedRhythm = id;
        if (id == RHYTHM_ASYSTOLE) cardiacPhase = 0.15f;
    }

    const bool freeze = paused || id == RHYTHM_ASYSTOLE;
    if (!freeze && id != RHYTHM_VF) {
        float hr = s.animBpm;
        if (id == RHYTHM_VT) hr = 180.0f;
        if (hr < 30.0f) hr = 72.0f;
        if (hr > 200.0f) hr = 200.0f;
        heartRate = hr;
        cardiacPhase += dt * (hr / 60.0f);
        while (cardiacPhase >= 1.0f) cardiacPhase -= 1.0f;
        while (cardiacPhase < 0.0f) cardiacPhase += 1.0f;
        updateBloodFlow(dt, cardiacPhase);
    } else if (!freeze && id == RHYTHM_VF) {
        heartRate = 0.0f;
        updateBloodFlow(dt * 0.2f, cardiacPhase);
    }

    if (s.cprBpm > 10.0f) g_handPhase += dt * (s.cprBpm / 60.0f);
}

void pulseCameraArrest() {
    camYaw = 88.0f;
    camPitch = 18.0f;
    camDist = 13.5f;
    camPanX = 0.0f;
    camPanY = 0.2f;
}

void pulseCameraStand() {
    resetCamera();
    camDist = 12.0f;
    camPanY = 0.15f;
}

bool pulseKey(unsigned char key) {
    switch (key) {
    case 's': case 'S': pulseSendCommand("scan"); return true;
    case 'w': case 'W': pulseSendCommand("waist"); return true;
    case 'a': case 'A':
        pulseSendCommand("arrest");
        if (g_avatar) pulseCameraArrest();
        return true;
    case 'c': case 'C':
        pulseSendCommand("cpr");
        if (g_avatar) pulseCameraArrest();
        return true;
    case 'r': case 'R':
        pulseSendCommand("reset");
        if (g_avatar) pulseCameraStand();
        return true;
    case '1': pulseSendCommand("rhythm_normal"); return true;
    case '2': pulseSendCommand("rhythm_vt"); return true;
    case '3': pulseSendCommand("rhythm_vf"); return true;
    case '4': pulseSendCommand("rhythm_asystole"); return true;
    case 'v': case 'V':
        if (g_avatar) {
            g_avatarCutaway = !g_avatarCutaway;
            return true;
        }
        return false;
    case 'h': case 'H':
        pulseToggleScene();
        return true;
    case '[':
        cameraZoom(0.6f);
        return true;
    case ']':
        cameraZoom(-0.6f);
        return true;
    default:
        return false;
    }
}

```

#### `renderer/PulseApp.h`
```cpp
#ifndef PULSE_APP_H
#define PULSE_APP_H

// Avatar scene, rhythm animation, and the spec keys. The heart-study view stays available.

bool pulseAvatarScene();
void pulseSetAvatarScene(bool enabled);
bool pulseAvatarCutaway();
void pulseToggleScene();
float pulseHandPhase();

// Advances the heart from state.json. Call once per frame instead of the UDP path
// while the avatar scene is showing.
void pulseAnimate(float dt, bool paused, float& cardiacPhase, float& heartRate);

// Key handler. Returns true when the key belongs to PulseTwin (do not also zoom / cut away).
bool pulseKey(unsigned char key);

// Side view used when the avatar lies down. Standing view after reset.
void pulseCameraArrest();
void pulseCameraStand();

#endif

```

#### `renderer/PulseHud.cpp`
```cpp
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
    textAt(14, top, "PulseTwin", GLUT_BITMAP_HELVETICA_18, 1, 1, 1);
    std::snprintf(buf, sizeof(buf), "Mode %s   height %.0f cm (typed)", s.mode, s.heightCm);
    textAt(14, top - 18, buf, GLUT_BITMAP_HELVETICA_12, 0.85f, 0.88f, 0.9f);

    std::snprintf(buf, sizeof(buf), "Body %s  shoulder %.2f  hip %.2f  torso %.2f  arm %.2f  leg %.2f",
                  s.bodySource, s.shoulder, s.hip, s.torso, s.arm, s.leg);
    textAt(14, top - 36, buf, GLUT_BITMAP_HELVETICA_12, 0.9f, 0.9f, 0.9f);

    std::snprintf(buf, sizeof(buf), "Rhythm %s   P(N) %.2f  P(VT) %.2f  P(VF) %.2f  conf %.2f  [%s]",
                  s.rhythm, s.pNormal, s.pVt, s.pVf, s.confidence, s.rhythmSource);
    textAt(14, top - 54, buf, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.9f, 0.7f);

    std::snprintf(buf, sizeof(buf), "Response %s   [%s]   animation %.0f bpm",
                  s.rlAction, s.rlSource, s.animBpm);
    textAt(14, top - 72, buf, GLUT_BITMAP_HELVETICA_12, 0.8f, 0.95f, 0.85f);

    if (s.cprBpm >= 0.0f || s.cprCue[0]) {
        std::snprintf(buf, sizeof(buf), "CPR %.0f /min (rate only, not depth)  %s  [%s]",
                      s.cprBpm < 0 ? 0.0f : s.cprBpm, s.cprCue, s.cprSource);
        textAt(14, top - 90, buf, GLUT_BITMAP_HELVETICA_12, 0.7f, 0.85f, 1.0f);
    }
    if (s.whtr >= 0.0f) {
        std::snprintf(buf, sizeof(buf), "Waist/height %.2f  range %.2f-%.2f  %s  [%s]",
                      s.whtr, s.whtrLo, s.whtrHi, s.whtrBand, s.whtrSource);
        textAt(14, top - 108, buf, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.85f, 0.55f);
        textAt(14, top - 124, s.whtrNote, GLUT_BITMAP_HELVETICA_12, 0.95f, 0.75f, 0.45f);
        textAt(14, top - 140, "Body-shape screen only. Not a prediction of cardiac arrest.",
               GLUT_BITMAP_HELVETICA_12, 0.75f, 0.75f, 0.75f);
    }

    if (s.status[0]) {
        textAt(14, 128, s.status, GLUT_BITMAP_HELVETICA_12, 0.85f, 0.85f, 0.7f);
    }

    float rx = static_cast<float>(windowWidth) - 430.0f;
    textAt(rx, top, "S scan   W waist (adult)   A arrest", GLUT_BITMAP_HELVETICA_12, 0.9f, 0.9f, 0.9f);
    textAt(rx, top - 16, "C CPR coach   R reset   Esc quit", GLUT_BITMAP_HELVETICA_12, 0.9f, 0.9f, 0.9f);
    textAt(rx, top - 32, "1-4 rhythm   V heart view   H heart study", GLUT_BITMAP_HELVETICA_12, 0.75f, 0.8f, 0.85f);
    textAt(rx, top - 48, "Arrows orbit   wheel or [ ] zoom", GLUT_BITMAP_HELVETICA_12, 0.75f, 0.8f, 0.85f);
    if (s.lying) {
        textAt(rx, top - 70, "Arrest pose: manikin view", GLUT_BITMAP_HELVETICA_12, 0.95f, 0.55f, 0.45f);
        textAt(rx, top - 86, "Blue gloves = lower sternum", GLUT_BITMAP_HELVETICA_12, 0.6f, 0.75f, 1.0f);
    }
    end2d();
}

```

#### `renderer/PulseHud.h`
```cpp
#ifndef PULSE_HUD_H
#define PULSE_HUD_H

#include "StateFile.h"

void drawPulseHud(int windowWidth, int windowHeight, const PulseState& state);
void drawDisclaimerBar(int windowWidth, int windowHeight, bool demo);

#endif

```

#### `renderer/StateFile.cpp`
```cpp
#include "StateFile.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

namespace {

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type;
    bool b;
    double num;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;
    Json() : type(NUL), b(false), num(0) {}
    const Json* get(const char* k) const {
        if (type != OBJ) return nullptr;
        std::map<std::string, Json>::const_iterator it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class Parser {
public:
    explicit Parser(const char* s) : p(s) {}
    bool parse(Json& out) { skip(); return value(out); }
private:
    const char* p;
    void skip() { while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p; }
    bool value(Json& out) {
        skip();
        if (*p == '{') return object(out);
        if (*p == '[') return array(out);
        if (*p == '"') { out.type = Json::STR; return string(out.str); }
        if (!strncmp(p, "true", 4))  { out.type = Json::BOOL; out.b = true;  p += 4; return true; }
        if (!strncmp(p, "false", 5)) { out.type = Json::BOOL; out.b = false; p += 5; return true; }
        if (!strncmp(p, "null", 4))  { out.type = Json::NUL; p += 4; return true; }
        return number(out);
    }
    bool object(Json& out) {
        out.type = Json::OBJ;
        ++p;
        skip();
        if (*p == '}') { ++p; return true; }
        while (*p) {
            skip();
            std::string key;
            if (!string(key)) return false;
            skip();
            if (*p != ':') return false;
            ++p;
            Json child;
            if (!value(child)) return false;
            out.obj[key] = child;
            skip();
            if (*p == ',') { ++p; continue; }
            if (*p == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    bool array(Json& out) {
        out.type = Json::ARR;
        ++p;
        skip();
        if (*p == ']') { ++p; return true; }
        while (*p) {
            Json child;
            if (!value(child)) return false;
            out.arr.push_back(child);
            skip();
            if (*p == ',') { ++p; continue; }
            if (*p == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    bool string(std::string& s) {
        skip();
        if (*p != '"') return false;
        ++p;
        s.clear();
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                ++p;
                if (*p == 'n') s.push_back('\n');
                else if (*p == 't') s.push_back('\t');
                else s.push_back(*p);
                ++p;
            } else {
                s.push_back(*p++);
            }
        }
        if (*p != '"') return false;
        ++p;
        return true;
    }
    bool number(Json& out) {
        char* end = nullptr;
        out.num = std::strtod(p, &end);
        if (end == p) return false;
        out.type = Json::NUM;
        p = end;
        return true;
    }
};

std::string runtimeDir() {
    const char* cands[] = { "runtime", "..\\runtime", "..\\..\\runtime" };
    for (int i = 0; i < 3; ++i) {
        std::string probe = std::string(cands[i]) + "\\state.json";
        FILE* f = std::fopen(probe.c_str(), "rb");
        if (f) { std::fclose(f); return cands[i]; }
        probe = std::string(cands[i]) + "\\.";
        // directory exists if we can open a command we may have written, or user_height
        std::string marker = std::string(cands[i]) + "\\user_height.txt";
        f = std::fopen(marker.c_str(), "rb");
        if (f) { std::fclose(f); return cands[i]; }
    }
    return "runtime";
}

void copyStr(char* dst, int n, const char* src) {
    if (!src) src = "";
    std::snprintf(dst, static_cast<size_t>(n), "%s", src);
}

float numOr(const Json* j, float fallback) {
    if (!j || j->type != Json::NUM) return fallback;
    return static_cast<float>(j->num);
}

void strOr(char* dst, int n, const Json* j, const char* fallback) {
    if (j && j->type == Json::STR) copyStr(dst, n, j->str.c_str());
    else copyStr(dst, n, fallback);
}

void fillDemoEcg(PulseState& s, const char* rhythm) {
    s.ecgN = 200;
    for (int i = 0; i < s.ecgN; ++i) {
        float t = static_cast<float>(i) / 50.0f; // 4 seconds across the strip
        float y = 0.0f;
        if (!std::strcmp(rhythm, "asystole")) {
            y = 0.01f * std::sin(t * 3.0f);
        } else if (!std::strcmp(rhythm, "vf")) {
            y = 0.55f * std::sin(t * 31.0f) * std::sin(t * 7.3f) + 0.25f * std::sin(t * 18.0f);
        } else if (!std::strcmp(rhythm, "vt")) {
            float u = std::fmod(t, 0.34f) / 0.34f;
            y = std::exp(-18.0f * (u - 0.25f) * (u - 0.25f)) - 0.35f * std::exp(-40.0f * (u - 0.18f) * (u - 0.18f));
        } else {
            float u = std::fmod(t, 0.83f) / 0.83f;
            y = 0.12f * std::exp(-80.0f * (u - 0.18f) * (u - 0.18f))
              + 1.0f  * std::exp(-400.0f * (u - 0.32f) * (u - 0.32f))
              - 0.2f  * std::exp(-500.0f * (u - 0.34f) * (u - 0.34f))
              + 0.28f * std::exp(-40.0f * (u - 0.55f) * (u - 0.55f));
        }
        s.ecg[i] = y;
    }
}

PulseState makeBuiltin() {
    PulseState s;
    std::memset(&s, 0, sizeof(s));
    s.fromFile = false;
    s.demo = true;
    copyStr(s.mode, sizeof(s.mode), "idle");
    s.heightCm = 170.0f;
    s.shoulder = 0.25f; s.hip = 0.19f; s.torso = 0.30f; s.arm = 0.34f; s.leg = 0.47f;
    copyStr(s.bodySource, sizeof(s.bodySource), "demo");
    copyStr(s.rhythm, sizeof(s.rhythm), "normal");
    s.animBpm = 72.0f;
    s.pNormal = 1.0f; s.pVt = 0.0f; s.pVf = 0.0f; s.confidence = 0.0f;
    copyStr(s.rhythmSource, sizeof(s.rhythmSource), "demo-rule");
    copyStr(s.rlAction, sizeof(s.rlAction), "monitor");
    copyStr(s.rlSource, sizeof(s.rlSource), "none");
    s.cprBpm = -1.0f;
    copyStr(s.cprCue, sizeof(s.cprCue), "");
    copyStr(s.cprSource, sizeof(s.cprSource), "none");
    s.whtr = s.whtrLo = s.whtrHi = -1.0f;
    copyStr(s.whtrBand, sizeof(s.whtrBand), "");
    copyStr(s.whtrNote, sizeof(s.whtrNote), "");
    copyStr(s.whtrSource, sizeof(s.whtrSource), "none");
    copyStr(s.status, sizeof(s.status), "Renderer sample. No state.json yet.");
    s.lying = false;
    s.showHands = false;
    fillDemoEcg(s, s.rhythm);
    return s;
}

PulseState g_state = makeBuiltin();
float g_sinceRead = 1.0f;
std::string g_dir = "runtime";
int g_cmdSeq = 0;

void applyJson(const Json& root) {
    PulseState s = g_state;
    s.fromFile = true;
    const Json* demo = root.get("demo");
    s.demo = (demo && demo->type == Json::BOOL) ? demo->b : true;
    strOr(s.mode, sizeof(s.mode), root.get("mode"), "idle");
    s.heightCm = numOr(root.get("height_cm"), s.heightCm);
    s.shoulder = numOr(root.get("shoulder"), s.shoulder);
    s.hip      = numOr(root.get("hip"), s.hip);
    s.torso    = numOr(root.get("torso"), s.torso);
    s.arm      = numOr(root.get("arm"), s.arm);
    s.leg      = numOr(root.get("leg"), s.leg);
    strOr(s.bodySource, sizeof(s.bodySource), root.get("body_source"), "demo");
    strOr(s.rhythm, sizeof(s.rhythm), root.get("rhythm"), "normal");
    s.animBpm = numOr(root.get("anim_bpm"), 72.0f);
    s.pNormal = numOr(root.get("p_normal"), 0.0f);
    s.pVt     = numOr(root.get("p_vt"), 0.0f);
    s.pVf     = numOr(root.get("p_vf"), 0.0f);
    s.confidence = numOr(root.get("confidence"), 0.0f);
    strOr(s.rhythmSource, sizeof(s.rhythmSource), root.get("rhythm_source"), "demo-rule");
    strOr(s.rlAction, sizeof(s.rlAction), root.get("rl_action"), "monitor");
    strOr(s.rlSource, sizeof(s.rlSource), root.get("rl_source"), "none");
    s.cprBpm = numOr(root.get("cpr_bpm"), -1.0f);
    strOr(s.cprCue, sizeof(s.cprCue), root.get("cpr_cue"), "");
    strOr(s.cprSource, sizeof(s.cprSource), root.get("cpr_source"), "none");
    s.whtr   = numOr(root.get("whtr"), -1.0f);
    s.whtrLo = numOr(root.get("whtr_lo"), -1.0f);
    s.whtrHi = numOr(root.get("whtr_hi"), -1.0f);
    strOr(s.whtrBand, sizeof(s.whtrBand), root.get("whtr_band"), "");
    strOr(s.whtrNote, sizeof(s.whtrNote), root.get("whtr_note"), "");
    strOr(s.whtrSource, sizeof(s.whtrSource), root.get("whtr_source"), "none");
    strOr(s.status, sizeof(s.status), root.get("status"), "");
    const Json* lying = root.get("lying");
    s.lying = lying && lying->type == Json::BOOL && lying->b;
    const Json* hands = root.get("show_hands");
    s.showHands = hands && hands->type == Json::BOOL && hands->b;
    const Json* ecg = root.get("ecg");
    if (ecg && ecg->type == Json::ARR && !ecg->arr.empty()) {
        int n = static_cast<int>(ecg->arr.size());
        if (n > 256) n = 256;
        s.ecgN = 0;
        for (int i = 0; i < n; ++i) {
            if (ecg->arr[i].type != Json::NUM) continue;
            s.ecg[s.ecgN++] = static_cast<float>(ecg->arr[i].num);
        }
    } else {
        fillDemoEcg(s, s.rhythm);
    }
    g_state = s;
}

bool readFile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string text;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    if (text.empty()) return false;
    Parser parser(text.c_str());
    Json root;
    if (!parser.parse(root) || root.type != Json::OBJ) return false;
    applyJson(root);
    return true;
}

} // namespace

const PulseState& pulseState() { return g_state; }

void pulsePoll(float dtSeconds) {
    g_sinceRead += dtSeconds;
    if (g_sinceRead < 0.05f) return;
    g_sinceRead = 0.0f;
    g_dir = runtimeDir();
    readFile(g_dir + "\\state.json");
}

void applyLocalFallbackCommand(const char* cmd) {
    if (g_state.fromFile) return;
    if (!std::strcmp(cmd, "rhythm_normal")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "normal");
        g_state.animBpm = 72.0f;
        g_state.pNormal = 1.0f; g_state.pVt = 0.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "normal");
    } else if (!std::strcmp(cmd, "rhythm_vt")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vt");
        g_state.animBpm = 180.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 1.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "vt");
    } else if (!std::strcmp(cmd, "rhythm_vf")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vf");
        g_state.animBpm = 0.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 0.0f; g_state.pVf = 1.0f;
        fillDemoEcg(g_state, "vf");
    } else if (!std::strcmp(cmd, "rhythm_asystole")) {
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "asystole");
        g_state.animBpm = 0.0f;
        g_state.pNormal = 0.0f; g_state.pVt = 0.0f; g_state.pVf = 0.0f;
        fillDemoEcg(g_state, "asystole");
    } else if (!std::strcmp(cmd, "arrest")) {
        copyStr(g_state.mode, sizeof(g_state.mode), "arrest");
        g_state.lying = true;
        g_state.showHands = true;
        copyStr(g_state.rhythm, sizeof(g_state.rhythm), "vf");
        g_state.animBpm = 0.0f;
        fillDemoEcg(g_state, "vf");
    } else if (!std::strcmp(cmd, "cpr")) {
        copyStr(g_state.mode, sizeof(g_state.mode), "cpr");
        g_state.lying = true;
        g_state.showHands = true;
        g_state.cprBpm = 110.0f;
        copyStr(g_state.cprCue, sizeof(g_state.cprCue), "good (demo)");
        copyStr(g_state.cprSource, sizeof(g_state.cprSource), "demo");
    } else if (!std::strcmp(cmd, "reset")) {
        g_state = makeBuiltin();
    }
}

void pulseSendCommand(const char* cmd) {
    if (!cmd || !*cmd) return;
    applyLocalFallbackCommand(cmd);
    g_dir = runtimeDir();
#ifdef _WIN32
    _mkdir(g_dir.c_str());
#else
    mkdir(g_dir.c_str(), 0755);
#endif
    std::string dir = g_dir;
    std::string tmp = dir + "\\command.json.tmp";
    std::string dst = dir + "\\command.json";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        // runtime/ may not exist when the exe is launched from the project root
        std::string alt = "runtime\\command.json.tmp";
        f = std::fopen(alt.c_str(), "wb");
        if (!f) return;
        tmp = alt;
        dst = "runtime\\command.json";
    }
    std::fprintf(f, "{\"cmd\":\"%s\",\"seq\":%d}\n", cmd, ++g_cmdSeq);
    std::fclose(f);
    std::remove(dst.c_str());
    std::rename(tmp.c_str(), dst.c_str());
}

```

#### `renderer/StateFile.h`
```cpp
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

```


### B.2 Python Application Controller (app/)

#### `app/main.py`
```python
"""PulseTwin integrated Python controller.

Reads commands from runtime/command.json, runs Vision/ML/RL modules,
launches the C++ OpenGL renderer, and writes runtime/state.json at ~20 Hz.
"""

import argparse
import os
import pickle
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.state_io import COMMAND_PATH, STATE_PATH, default_state, read_command, write_state
from ml import asystole, features, replay, signals
from ml.train_ecg import MODEL_PATH
from rl import q_learning
from vision import body_scan, cpr_coach, waist_screen

RENDERER_EXE = os.path.join(ROOT, "bin", "Debug", "PulseTwin.exe")
RENDERER_REL = os.path.join(ROOT, "bin", "Release", "PulseTwin.exe")


class PulseController:
    """Stateful orchestrator bridging Vision, ECG ML, RL, and the C++ renderer."""

    def __init__(self, height_cm=170.0, demo=False, state_path=None, command_path=None):
        self.demo_mode = bool(demo)
        self.state_path = state_path or STATE_PATH
        self.command_path = command_path or COMMAND_PATH
        self.state = default_state(height_cm, demo=True)
        self.last_cmd_seq = self._initial_seq()

        self.ecg_bundle = self._load_ecg_bundle()
        self.test_replay = None
        if not self.demo_mode and self.ecg_bundle is not None:
            try:
                self.test_replay = replay.TestReplay(self.ecg_bundle)
            except Exception:
                self.test_replay = None

        self.q_bundle = q_learning.load_q_bundle()
        self.cpr_session = None
        self.arrest_step = 0
        self.last_replay_t = 0.0
        self._refresh_demo_flag()

    def _initial_seq(self):
        cmd = read_command(self.command_path)
        return int(cmd.get("seq", 0)) if isinstance(cmd, dict) else 0

    def _load_ecg_bundle(self):
        if not os.path.isfile(MODEL_PATH):
            return None
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def _refresh_demo_flag(self):
        body_demo = self.state["body_source"] == "demo"
        rhythm_demo = str(self.state["rhythm_source"]).startswith("demo")
        cpr_demo = self.state["mode"] == "cpr" and self.state["cpr_source"] == "demo"
        waist_demo = self.state["whtr"] >= 0 and self.state["whtr_source"] == "demo"
        self.state["demo"] = bool(self.demo_mode or body_demo or rhythm_demo or cpr_demo or waist_demo)

    def _apply_rl(self):
        cpr_on = 1 if self.state["mode"] == "cpr" else 0
        act, src = q_learning.recommend_action(
            self.q_bundle,
            self.state["rhythm"],
            self.state["confidence"],
            self.arrest_step,
            cpr_on,
        )
        self.state["rl_action"] = act
        self.state["rl_source"] = src

    def _set_synthetic_rhythm(self, rhythm, seed=0):
        w = signals.synthetic(rhythm, seconds=4, fs=features.FS, seed=seed)
        if rhythm == "asystole" or asystole.is_asystole(w):
            self.state["rhythm"] = "asystole"
            self.state["p_normal"] = 0.0
            self.state["p_vt"] = 0.0
            self.state["p_vf"] = 0.0
            self.state["confidence"] = 1.0
            self.state["rhythm_source"] = "demo-asystole-rule"
            self.state["anim_bpm"] = 0.0
        elif self.ecg_bundle is not None:
            feat = features.window_features(features.bandpass(w, fs=features.FS)).reshape(1, -1)
            proba = self.ecg_bundle["model"].predict_proba(feat)[0]
            by = {lab: float(p) for lab, p in zip(self.ecg_bundle["labels"], proba)}
            self.state["rhythm"] = rhythm
            self.state["p_normal"] = by.get("Normal", 0.0)
            self.state["p_vt"] = by.get("VT", 0.0)
            self.state["p_vf"] = by.get("VF", 0.0)
            self.state["confidence"] = max(by.values()) if by else 0.0
            self.state["rhythm_source"] = "demo-synth+forest"
            self.state["anim_bpm"] = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        else:
            self.state["rhythm"] = rhythm
            self.state["p_normal"] = 1.0 if rhythm == "normal" else 0.0
            self.state["p_vt"] = 1.0 if rhythm == "vt" else 0.0
            self.state["p_vf"] = 1.0 if rhythm == "vf" else 0.0
            self.state["confidence"] = 1.0
            self.state["rhythm_source"] = "demo-rule"
            self.state["anim_bpm"] = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        self.state["ecg"] = signals.display_samples(w, 200)
        self._apply_rl()
        self._refresh_demo_flag()

    def _advance_replay_window(self):
        if self.test_replay is None:
            self._set_synthetic_rhythm("vf", seed=self.arrest_step)
            return
        res = self.test_replay.next_window()
        self.state["rhythm"] = res["rhythm"]
        self.state["p_normal"] = res["p_normal"]
        self.state["p_vt"] = res["p_vt"]
        self.state["p_vf"] = res["p_vf"]
        self.state["confidence"] = res["confidence"]
        self.state["rhythm_source"] = f"test-replay:{res['rhythm_source']}"
        self.state["anim_bpm"] = res["anim_bpm"]
        self.state["ecg"] = signals.display_samples(res["window"], 200)
        self._apply_rl()
        self._refresh_demo_flag()

    def _stop_cpr(self):
        if self.cpr_session is not None:
            self.cpr_session.close()
            self.cpr_session = None

    def handle_command(self, cmd_name, input_fn=input, show_windows=True):
        if cmd_name == "scan":
            self._stop_cpr()
            self.state["mode"] = "scan"
            self.state["lying"] = False
            self.state["show_hands"] = False
            ratios, src, acc, rej, msg = body_scan.run_body_scan(
                demo=self.demo_mode, show_window=show_windows
            )
            for k in ("shoulder", "hip", "torso", "arm", "leg"):
                self.state[k] = float(ratios[k])
            self.state["body_source"] = src
            self.state["status"] = f"{msg} (good={acc}, rejected={rej})"

        elif cmd_name == "waist":
            self._stop_cpr()
            self.state["mode"] = "waist"
            self.state["lying"] = False
            self.state["show_hands"] = False
            res = waist_screen.run_waist_screen(
                self.state["height_cm"],
                demo=self.demo_mode,
                show_window=show_windows,
                input_fn=input_fn,
            )
            if res is None:
                self.state["status"] = "Waist-to-height screen skipped (adults only; type YES to opt in)."
            else:
                self.state["whtr"] = float(res["whtr"])
                self.state["whtr_lo"] = float(res["whtr_lo"])
                self.state["whtr_hi"] = float(res["whtr_hi"])
                self.state["whtr_band"] = res["whtr_band"]
                self.state["whtr_note"] = res["whtr_note"]
                self.state["whtr_source"] = res["whtr_source"]
                self.state["status"] = "Waist-to-height screen complete (not a medical diagnosis)."

        elif cmd_name == "arrest":
            self._stop_cpr()
            self.state["mode"] = "arrest"
            self.state["lying"] = True
            self.state["show_hands"] = True
            self.arrest_step = 0
            self.last_replay_t = time.monotonic()
            self._advance_replay_window()
            self.state["status"] = "Simulated arrest pose (lower sternum hand placement). Press C for CPR coach."

        elif cmd_name == "cpr":
            self._stop_cpr()
            self.state["mode"] = "cpr"
            self.state["lying"] = True
            self.state["show_hands"] = True
            self.cpr_session = cpr_coach.CprSession(demo=self.demo_mode, show_window=show_windows)
            self.cpr_session.start()
            self.state["cpr_source"] = self.cpr_session.source
            self.state["status"] = "CPR coach active (pillow/manikin side view only, rate not depth)."

        elif cmd_name == "reset":
            self._stop_cpr()
            self.state["mode"] = "idle"
            self.state["lying"] = False
            self.state["show_hands"] = False
            self.state["cpr_bpm"] = -1.0
            self.state["cpr_cue"] = ""
            self.state["cpr_source"] = "none"
            self._set_synthetic_rhythm("normal")
            self.state["status"] = "Reset to standing baseline."

        elif cmd_name == "rhythm_normal":
            self._set_synthetic_rhythm("normal")
            self.state["status"] = "Simulated Normal sinus rhythm."
        elif cmd_name == "rhythm_vt":
            self._set_synthetic_rhythm("vt")
            self.state["status"] = "Simulated Ventricular Tachycardia (pulseless)."
        elif cmd_name == "rhythm_vf":
            self._set_synthetic_rhythm("vf")
            self.state["status"] = "Simulated Ventricular Fibrillation."
        elif cmd_name == "rhythm_asystole":
            self._set_synthetic_rhythm("asystole")
            self.state["status"] = "Simulated Asystole (flatline rule)."

        self._refresh_demo_flag()
        write_state(self.state, self.state_path)

    def tick(self, input_fn=input, show_windows=True):
        cmd = read_command(self.command_path)
        if isinstance(cmd, dict):
            seq = int(cmd.get("seq", 0))
            if seq != self.last_cmd_seq:
                self.last_cmd_seq = seq
                self.handle_command(cmd.get("cmd", ""), input_fn=input_fn, show_windows=show_windows)

        now = time.monotonic()
        if self.state["mode"] == "arrest" and self.test_replay is not None and (now - self.last_replay_t) >= 4.0:
            self.last_replay_t = now
            self.arrest_step += 1
            self._advance_replay_window()

        if self.cpr_session is not None:
            bpm, cue, src, blocked, quit_req = self.cpr_session.step()
            self.state["cpr_bpm"] = float(bpm)
            self.state["cpr_cue"] = cue
            self.state["cpr_source"] = src
            if blocked:
                self.state["status"] = cue
            if quit_req:
                self._stop_cpr()
                self.state["mode"] = "arrest"

        self._refresh_demo_flag()
        write_state(self.state, self.state_path)


def _find_renderer():
    for p in (RENDERER_EXE, RENDERER_REL):
        if os.path.isfile(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="PulseTwin integrated educational simulation.")
    parser.add_argument("--demo", action="store_true", help="Run in DEMO DATA mode without camera or PhysioNet.")
    parser.add_argument("--height", type=float, default=None, help="Typed height in cm (skips console prompt).")
    parser.add_argument("--no-renderer", action="store_true", help="Run Python controller only without launching C++ exe.")
    args = parser.parse_args()

    if args.height is not None:
        h = body_scan.parse_height_cm(args.height)
        if h is None:
            print("Invalid --height (must be 50-250 cm).")
            return 1
        body_scan.save_height(h)
    else:
        h = body_scan.prompt_height_cm()

    ctrl = PulseController(height_cm=h, demo=args.demo)
    write_state(ctrl.state, ctrl.state_path)

    proc = None
    if not args.no_renderer:
        exe = _find_renderer()
        if exe is None:
            print("Renderer executable not found in bin/Debug or bin/Release.")
            return 1
        proc = subprocess.Popen([exe], cwd=ROOT)

    print("PulseTwin running. Keys in renderer: S scan, W waist, A arrest, C CPR, R reset, Esc quit.")
    try:
        while True:
            if proc is not None and proc.poll() is not None:
                break
            ctrl.tick()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl._stop_cpr()
        if proc is not None and proc.poll() is None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())

```

#### `app/state_io.py`
```python
"""Atomic state.json writer. The C++ renderer reads this file about 20 times a second."""

import json
import os

RUNTIME = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runtime")
STATE_PATH = os.path.join(RUNTIME, "state.json")
COMMAND_PATH = os.path.join(RUNTIME, "command.json")


def default_state(height_cm, demo=True):
    ecg = _sample_ecg("normal")
    return {
        "demo": demo,
        "mode": "idle",
        "height_cm": float(height_cm),
        "shoulder": 0.25,
        "hip": 0.19,
        "torso": 0.30,
        "arm": 0.34,
        "leg": 0.47,
        "body_source": "demo",
        "rhythm": "normal",
        "anim_bpm": 72.0,
        "p_normal": 1.0,
        "p_vt": 0.0,
        "p_vf": 0.0,
        "confidence": 0.0,
        "rhythm_source": "demo-rule",
        "rl_action": "monitor",
        "rl_source": "none",
        "cpr_bpm": -1.0,
        "cpr_cue": "",
        "cpr_source": "none",
        "whtr": -1.0,
        "whtr_lo": -1.0,
        "whtr_hi": -1.0,
        "whtr_band": "",
        "whtr_note": "",
        "whtr_source": "none",
        "status": "Educational simulation. Height was typed, not estimated.",
        "ecg": ecg,
        "lying": False,
        "show_hands": False,
    }


def write_state(state, path=None):
    import time
    path = path or STATE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.005)


def read_command(path=None):
    path = path or COMMAND_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _sample_ecg(rhythm, n=200):
    import math
    out = []
    for i in range(n):
        t = i / 50.0
        if rhythm == "asystole":
            y = 0.01 * math.sin(t * 3.0)
        elif rhythm == "vf":
            y = 0.55 * math.sin(t * 31.0) * math.sin(t * 7.3) + 0.25 * math.sin(t * 18.0)
        elif rhythm == "vt":
            u = (t % 0.34) / 0.34
            y = math.exp(-18.0 * (u - 0.25) ** 2) - 0.35 * math.exp(-40.0 * (u - 0.18) ** 2)
        else:
            u = (t % 0.83) / 0.83
            y = (0.12 * math.exp(-80 * (u - 0.18) ** 2)
                 + math.exp(-400 * (u - 0.32) ** 2)
                 - 0.2 * math.exp(-500 * (u - 0.34) ** 2)
                 + 0.28 * math.exp(-40 * (u - 0.55) ** 2))
        out.append(round(y, 4))
    return out

```


### B.3 Computer Vision & CPR Coach (vision/)

#### `vision/body_scan.py`
```python
"""Stage 2: 3-second full-body MediaPipe Pose scan and typed height storage.

Never estimates height from the camera and never writes images or video to disk.
"""

import os
import time

from vision.proportions import DEFAULTS, average_ratios, ratios_from_landmarks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEIGHT_PATH = os.path.join(ROOT, "runtime", "user_height.txt")

MIN_HEIGHT_CM = 50.0
MAX_HEIGHT_CM = 250.0


def parse_height_cm(text):
    try:
        val = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    if MIN_HEIGHT_CM <= val <= MAX_HEIGHT_CM:
        return val
    return None


def read_saved_height(path=None):
    path = path or HEIGHT_PATH
    try:
        with open(path, "r", encoding="utf-8") as f:
            return parse_height_cm(f.read())
    except OSError:
        return None


def save_height(height_cm, path=None):
    path = path or HEIGHT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{float(height_cm):.1f}\n")
    os.replace(tmp, path)


def prompt_height_cm(path=None, input_fn=input, default_cm=170.0):
    """Ask the user to type or confirm height in cm. Never guessed from image."""
    path = path or HEIGHT_PATH
    saved = read_saved_height(path)
    if saved is not None:
        try:
            ans = input_fn(
                f"Saved height is {saved:.1f} cm. Press Enter to confirm or type new height (cm): "
            ).strip()
        except EOFError:
            ans = ""
        if ans == "":
            return saved
        parsed = parse_height_cm(ans)
        if parsed is not None:
            save_height(parsed, path)
            return parsed
        print(f"Invalid height; keeping {saved:.1f} cm.")
        return saved

    while True:
        try:
            ans = input_fn("Enter your height in cm (typed only, never guessed from camera): ")
        except EOFError:
            save_height(default_cm, path)
            return float(default_cm)
        parsed = parse_height_cm(ans)
        if parsed is not None:
            save_height(parsed, path)
            return parsed
        print(f"Please enter a number between {MIN_HEIGHT_CM:.0f} and {MAX_HEIGHT_CM:.0f} cm.")


def run_body_scan(
    duration_sec=3.0,
    min_frames=10,
    max_wait_sec=12.0,
    camera_index=0,
    demo=False,
    show_window=True,
    on_progress=None,
):
    """Average full-body proportions over 3 seconds of good MediaPipe Pose frames.

    Returns (ratios_dict, source, accepted_count, rejected_count, message).
    """
    if demo:
        return dict(DEFAULTS), "demo", 0, 0, "DEMO DATA sample body proportions"

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(camera_index)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return dict(DEFAULTS), "demo", 0, 0, "Camera unavailable; using DEMO DATA proportions"

    samples = []
    rejected = 0
    window_start = None
    overall_start = time.monotonic()
    cancelled = False

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as pose:
            while True:
                now = time.monotonic()
                if window_start is not None and (now - window_start) >= duration_sec:
                    break
                if window_start is None and (now - overall_start) >= max_wait_sec:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    rejected += 1
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                lm = res.pose_landmarks.landmark if res.pose_landmarks else None
                ratios = ratios_from_landmarks(lm)

                if ratios is not None:
                    if window_start is None:
                        window_start = time.monotonic()
                    samples.append(ratios)
                    status_txt = f"GOOD FRAME ({len(samples)}) - hold still"
                    color = (40, 220, 80)
                else:
                    rejected += 1
                    status_txt = "BAD FRAME - step back so full body is visible"
                    color = (40, 80, 240)

                elapsed = (time.monotonic() - window_start) if window_start is not None else 0.0
                if on_progress is not None:
                    on_progress(elapsed, duration_sec, len(samples), rejected)

                if show_window:
                    vis_frame = frame.copy()
                    if res.pose_landmarks:
                        mp_draw.draw_landmarks(vis_frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    cv2.putText(vis_frame, status_txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    cv2.putText(
                        vis_frame,
                        f"Scan {min(elapsed, duration_sec):.1f}/{duration_sec:.1f}s  good={len(samples)}  rej={rejected}",
                        (16, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (240, 240, 240),
                        2,
                    )
                    cv2.putText(
                        vis_frame,
                        "Educational simulation, not a medical device. Q/Esc cancel.",
                        (16, vis_frame.shape[0] - 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (200, 220, 255),
                        1,
                    )
                    cv2.imshow("PulseTwin - Body Scan (no frames saved)", vis_frame)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (27, ord("q"), ord("Q")):
                        cancelled = True
                        break
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    if cancelled:
        return dict(DEFAULTS), "demo", len(samples), rejected, "Scan cancelled; keeping DEMO DATA proportions"

    avg = average_ratios(samples)
    if avg is not None and len(samples) >= min_frames:
        return avg, "camera", len(samples), rejected, f"Body scan complete ({len(samples)} frames averaged)"
    return dict(DEFAULTS), "demo", len(samples), rejected, "Insufficient good frames; using DEMO DATA proportions"

```

#### `vision/cpr_coach.py`
```python
"""Stage 4: Side-view CPR rate coach for pillow or manikin practice only.

Tracks wrist vertical oscillation speed (compressions/min), never claims to measure
compression depth, stops if a real horizontal person is detected, and never saves images.
"""

from collections import deque
import math
import time

from vision import proportions

TARGET_LO = 100.0
TARGET_HI = 120.0

PERSON_STOP_MSG = "STOP: real person detected â€” use a pillow or manikin only"


def is_lying_person(lm, min_vis=0.6):
    """Return True if nose, both shoulders, both hips, and both ankles are visible and horizontal."""
    if lm is None or len(lm) < 29:
        return False
    check = (
        proportions.NOSE,
        proportions.L_SHOULDER, proportions.R_SHOULDER,
        proportions.L_HIP, proportions.R_HIP,
        proportions.L_ANKLE, proportions.R_ANKLE,
    )
    for idx in check:
        if proportions._xy(lm, idx)[2] < min_vis:
            return False
    ls = proportions._xy(lm, proportions.L_SHOULDER)
    rs = proportions._xy(lm, proportions.R_SHOULDER)
    lh = proportions._xy(lm, proportions.L_HIP)
    rh = proportions._xy(lm, proportions.R_HIP)
    mid_sho = (0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1]))
    mid_hip = (0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1]))
    dx = abs(mid_sho[0] - mid_hip[0])
    dy = abs(mid_sho[1] - mid_hip[1])
    return dx > 0.12 and dy < 0.45 * dx


def extract_wrist_y(lm, min_vis=0.45):
    """Return vertical normalized Y of the most visible wrist (or average if both visible)."""
    if lm is None or len(lm) <= proportions.R_WRIST:
        return None
    lw = proportions._xy(lm, proportions.L_WRIST)
    rw = proportions._xy(lm, proportions.R_WRIST)
    vis = []
    if lw[2] >= min_vis:
        vis.append(lw[1])
    if rw[2] >= min_vis:
        vis.append(rw[1])
    if not vis:
        return None
    return sum(vis) / len(vis)


def cue_for_rate(bpm):
    if bpm is None or bpm <= 0.0:
        return "start compressions (target 100-120 /min, rate only)"
    if bpm < TARGET_LO:
        return "faster (target 100-120 /min, rate only)"
    if bpm <= TARGET_HI:
        return "good (100-120 /min, rate only - depth not measured)"
    return "slower (target 100-120 /min, rate only)"


class CprRateTracker:
    """Detect downward compression peaks from normalized wrist Y over time."""

    def __init__(self, window_sec=6.0, min_amp=0.012, min_interval_sec=0.25):
        self.window_sec = float(window_sec)
        self.min_amp = float(min_amp)
        self.min_interval_sec = float(min_interval_sec)
        self._samples = deque()  # (t, y)
        self._peaks = deque()    # timestamps of downward compressions (local max of +y)
        self._state = "seeking_down"
        self._ext_y = None
        self._ext_t = None

    def reset(self):
        self._samples.clear()
        self._peaks.clear()
        self._state = "seeking_down"
        self._ext_y = None
        self._ext_t = None

    def update(self, t_sec, wrist_y):
        t = float(t_sec)
        # Drop stale peaks if user paused compressions.
        while self._peaks and (t - self._peaks[0]) > self.window_sec:
            self._peaks.popleft()
        if wrist_y is None:
            return self.bpm(t), cue_for_rate(self.bpm(t))

        y = float(wrist_y)
        self._samples.append((t, y))
        while self._samples and (t - self._samples[0][0]) > 0.25:
            self._samples.popleft()
        ys = sum(v for _, v in self._samples) / len(self._samples)

        if self._ext_y is None:
            self._ext_y = ys
            self._ext_t = t
            return 0.0, cue_for_rate(0.0)

        if self._state == "seeking_down":
            if ys >= self._ext_y:
                self._ext_y = ys
                self._ext_t = t
            elif (self._ext_y - ys) >= self.min_amp:
                if not self._peaks or (self._ext_t - self._peaks[-1]) >= self.min_interval_sec:
                    self._peaks.append(self._ext_t)
                self._state = "seeking_up"
                self._ext_y = ys
                self._ext_t = t
        else:
            if ys <= self._ext_y:
                self._ext_y = ys
                self._ext_t = t
            elif (ys - self._ext_y) >= self.min_amp:
                self._state = "seeking_down"
                self._ext_y = ys
                self._ext_t = t

        rate = self.bpm(t)
        return rate, cue_for_rate(rate)

    def bpm(self, now_sec=None):
        if len(self._peaks) < 2:
            return 0.0
        if now_sec is not None and (now_sec - self._peaks[-1]) > 2.2:
            return 0.0
        intervals = [self._peaks[i] - self._peaks[i - 1] for i in range(1, len(self._peaks))]
        valid = [dt for dt in intervals if 0.25 <= dt <= 2.0]
        if not valid:
            return 0.0
        mean_dt = sum(valid) / len(valid)
        return 60.0 / mean_dt


class CprSession:
    """Live or DEMO DATA CPR coaching session polled incrementally."""

    def __init__(self, camera_index=0, demo=False, show_window=True):
        self.camera_index = camera_index
        self.demo = demo
        self.show_window = show_window
        self.tracker = CprRateTracker()
        self.cap = None
        self.pose = None
        self.mp_pose = None
        self.mp_draw = None
        self.source = "demo" if demo else "camera"
        self.start_t = time.monotonic()

    def start(self):
        self.start_t = time.monotonic()
        self.tracker.reset()
        if self.demo:
            self.source = "demo"
            return
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(self.camera_index)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            self.demo = True
            self.source = "demo"
            return
        self.cap = cap
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.source = "camera"

    def step(self):
        """Process one frame and return (bpm, cue, source, blocked_person, quit_requested)."""
        t = time.monotonic() - self.start_t
        if self.demo:
            # Sample compression rate (~108 /min) tagged DEMO DATA; rate only, never depth.
            bpm = 108.0 + 4.0 * math.sin(t * 0.4)
            return bpm, cue_for_rate(bpm), "demo", False, False

        import cv2

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self.tracker.bpm(t), cue_for_rate(self.tracker.bpm(t)), self.source, False, False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        lm = res.pose_landmarks.landmark if res.pose_landmarks else None

        blocked = is_lying_person(lm)
        if blocked:
            self.tracker.reset()
            bpm, cue = 0.0, PERSON_STOP_MSG
        else:
            wy = extract_wrist_y(lm)
            bpm, cue = self.tracker.update(t, wy)

        quit_req = False
        if self.show_window:
            vis = frame.copy()
            if res.pose_landmarks:
                self.mp_draw.draw_landmarks(vis, res.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            col = (40, 60, 240) if blocked else (40, 220, 80)
            cv2.putText(vis, f"CPR: {bpm:.0f} /min  {cue}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2)
            cv2.putText(
                vis,
                "Pillow or manikin only (side view). Rate only, not depth.",
                (16, vis.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 220, 255),
                1,
            )
            cv2.imshow("PulseTwin - CPR Coach (no frames saved)", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                quit_req = True

        return bpm, cue, self.source, blocked, quit_req

    def close(self):
        if self.pose is not None:
            self.pose.close()
            self.pose = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.show_window and not self.demo:
            import cv2
            cv2.destroyAllWindows()

```

#### `vision/proportions.py`
```python
"""Body ratios from pose landmarks. Height in centimetres is never computed here."""

import math

# MediaPipe Pose indices.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

REQUIRED = (NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
            L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)

DEFAULTS = {
    "shoulder": 0.25,
    "hip": 0.19,
    "torso": 0.30,
    "arm": 0.34,
    "leg": 0.47,
}


def _xy(lm, index):
    p = lm[index]
    return float(p.x), float(p.y), float(getattr(p, "visibility", 1.0))


def frame_ok(lm, min_vis=0.6):
    if lm is None or len(lm) < 29:
        return False
    for i in REQUIRED:
        x, y, vis = _xy(lm, i)
        if vis < min_vis:
            return False
        if not (0.01 <= x <= 0.99 and 0.01 <= y <= 0.99):
            return False
    return True


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def ratios_from_landmarks(lm):
    """Ratios of segment lengths. The scale is the nose-to-ankle span, not a height guess.

    The returned numbers are fractions of that span. The typed height is applied later
    only as a label and as the waist denominator.
    """
    if not frame_ok(lm):
        return None
    ls, rs = _xy(lm, L_SHOULDER), _xy(lm, R_SHOULDER)
    lh, rh = _xy(lm, L_HIP), _xy(lm, R_HIP)
    le, re = _xy(lm, L_ELBOW), _xy(lm, R_ELBOW)
    lw, rw = _xy(lm, L_WRIST), _xy(lm, R_WRIST)
    lk, rk = _xy(lm, L_KNEE), _xy(lm, R_KNEE)
    la, ra = _xy(lm, L_ANKLE), _xy(lm, R_ANKLE)
    nose = _xy(lm, NOSE)
    mid_sho = ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
    mid_hip = ((lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5)
    mid_ank = ((la[0] + ra[0]) * 0.5, (la[1] + ra[1]) * 0.5)
    span = _dist(nose, mid_ank)
    if span < 1e-4:
        return None
    shoulder = _dist(ls, rs) / span
    hip = _dist(lh, rh) / span
    torso = _dist(mid_sho, mid_hip) / span
    arm = 0.5 * ((_dist(ls, le) + _dist(le, lw)) + (_dist(rs, re) + _dist(re, rw))) / span
    leg = 0.5 * ((_dist(lh, lk) + _dist(lk, la)) + (_dist(rh, rk) + _dist(rk, ra))) / span
    # Reject impossible bodies rather than averaging them in.
    if not (0.08 < shoulder < 0.6 and 0.08 < hip < 0.6 and 0.12 < torso < 0.7
            and 0.15 < arm < 0.8 and 0.2 < leg < 0.95):
        return None
    return {"shoulder": shoulder, "hip": hip, "torso": torso, "arm": arm, "leg": leg}


def average_ratios(samples):
    if not samples:
        return None
    keys = ("shoulder", "hip", "torso", "arm", "leg")
    return {k: sum(s[k] for s in samples) / len(samples) for k in keys}

```

#### `vision/waist_math.py`
```python
"""Waist-to-height maths. No camera code, so the tests do not need OpenCV."""

import math

LIMITS = (0.4, 0.5, 0.6)
# Pixel scale uses an estimated head-top above the nose. This bias, plus perspective,
# is carried as a fixed relative uncertainty. It is not a measured error.
SCALE_UNCERTAINTY = 0.08
HEIGHT_CM_SLOP = 1.0


def ellipse_circumference(width, depth):
    """Ramanujan approximation. width and depth are full diameters, same units."""
    a = float(width) / 2.0
    b = float(depth) / 2.0
    if a <= 0 or b <= 0:
        return float("nan")
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def band(ratio):
    if ratio < 0.4:
        return "outside these bands"
    if ratio < 0.5:
        return "healthy"
    if ratio < 0.6:
        return "increased"
    return "high"


def crosses_limit(lo, hi):
    if lo > hi:
        lo, hi = hi, lo
    for limit in LIMITS:
        if lo < limit < hi or (lo < limit <= hi and not (lo >= limit)):
            # Interior or upper edge of a band boundary sits inside the range.
            if lo < limit <= hi or lo <= limit < hi:
                return True
    # Different bands even if a boundary value was missed by rounding.
    return band(lo) != band(hi)


def ratio_interval(circ_lo, circ_hi, height_cm):
    """Map a circumference interval through typed height, scale bias, and Â±1 cm."""
    h = float(height_cm)
    if h <= 1:
        return float("nan"), float("nan")
    lo = min(circ_lo, circ_hi) * (1.0 - SCALE_UNCERTAINTY) / (h + HEIGHT_CM_SLOP)
    hi = max(circ_lo, circ_hi) * (1.0 + SCALE_UNCERTAINTY) / (h - HEIGHT_CM_SLOP)
    return lo, hi


def summarise(circumferences, height_cm, tape_cm=None):
    """circumferences is a list of ellipse estimates in centimetres.

    Repeat scans supply the list. A tape measurement, if the user typed one,
    is included by expanding the range to cover |estimate - tape|.
    """
    vals = [float(c) for c in circumferences if c == c and c > 0]
    if not vals or height_cm is None:
        return None
    vals.sort()
    mid = vals[len(vals) // 2]
    # Frame / repeat spread. A single estimate still has the scale uncertainty.
    if len(vals) >= 4:
        lo_c = vals[max(0, int(0.1 * (len(vals) - 1)))]
        hi_c = vals[min(len(vals) - 1, int(0.9 * (len(vals) - 1)))]
    elif len(vals) >= 2:
        lo_c, hi_c = vals[0], vals[-1]
    else:
        lo_c = hi_c = mid
    if tape_cm is not None and tape_cm > 0:
        gap = abs(mid - float(tape_cm))
        lo_c = min(lo_c, mid - gap, float(tape_cm))
        hi_c = max(hi_c, mid + gap, float(tape_cm))
        mid = float(tape_cm)  # the tape is the centre only when the user supplied one
        # Spec: show the estimate and the error range. Keep the camera estimate as the
        # reported ratio, and let the tape widen the range. Do not replace the estimate.
        mid = vals[len(vals) // 2]
    lo, hi = ratio_interval(lo_c, hi_c, height_cm)
    point = mid / float(height_cm)
    name = band(point)
    note = ""
    if crosses_limit(lo, hi):
        note = "Uncertain: use a tape"
    elif tape_cm is None and len(vals) < 2:
        note = "Range is from scale uncertainty. A repeat scan or a tape narrows the claim."
    else:
        note = "Range from repeat scans and the fixed scale uncertainty."
        if tape_cm is not None:
            note = "Range includes the typed tape check and repeat scans."
    return {
        "whtr": point,
        "whtr_lo": lo,
        "whtr_hi": hi,
        "whtr_band": name,
        "whtr_note": note,
        "circumference_cm": mid,
    }


def waist_row_fraction():
    """Fraction from shoulder midpoint down to hip midpoint.

    0 is the shoulder line, 1 is the hip line. 0.62 sits between those,
    used as the stand-in for a level between the lowest rib and the iliac crest.
    """
    return 0.62


def contiguous_width(row_mask, center_col):
    """Width of the silhouette run that contains center_col, in pixels.

    row_mask is a 1D boolean sequence. Arms away from the torso are a different run
    and are ignored when the body centre falls in the torso run.
    """
    if row_mask is None or len(row_mask) == 0:
        return None
    runs = []
    start = None
    for i, on in enumerate(row_mask):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(row_mask) - 1))
    if not runs:
        return None
    chosen = None
    for a, b in runs:
        if a <= center_col <= b:
            chosen = (a, b)
            break
    if chosen is None:
        chosen = min(runs, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - center_col))
    return float(chosen[1] - chosen[0])

```

#### `vision/waist_screen.py`
```python
"""Stage 3: Adult-only opt-in waist-to-height screen from front and side silhouettes.

Uses MediaPipe Pose segmentation + landmarks and typed height in cm.
Never estimates height from the camera, never claims cholesterol or arrest prediction,
and never saves images or video to disk.
"""

import statistics
import time

from vision import proportions, waist_math


def confirm_adult(input_fn=input):
    """Adults-only opt-in gate. User must type YES verbatim."""
    print("\n--- Waist-to-Height Screen (Adults Only, Opt-In) ---")
    print("Educational body-shape screen only. Does NOT measure cholesterol or predict cardiac arrest.")
    try:
        ans = input_fn("Confirm you are an adult (18+) and wish to run this screen [type YES]: ")
    except EOFError:
        return False
    return ans.strip() == "YES"


def prompt_tape_cm(input_fn=input):
    """Optional user-entered tape circumference in cm."""
    try:
        ans = input_fn("Optional tape-measure waist circumference in cm (Enter to skip): ").strip()
    except EOFError:
        return None
    if not ans:
        return None
    try:
        val = float(ans)
    except ValueError:
        return None
    if 30.0 <= val <= 220.0:
        return val
    return None


def measure_silhouette_width_cm(lm, seg_mask, height_cm, img_h, img_w):
    """Extract horizontal torso width in cm at the approximated waist level.

    Returns width in cm or None if landmarks/mask are unusable.
    """
    if not proportions.frame_ok(lm) or seg_mask is None:
        return None
    ls = proportions._xy(lm, proportions.L_SHOULDER)
    rs = proportions._xy(lm, proportions.R_SHOULDER)
    lh = proportions._xy(lm, proportions.L_HIP)
    rh = proportions._xy(lm, proportions.R_HIP)
    la = proportions._xy(lm, proportions.L_ANKLE)
    ra = proportions._xy(lm, proportions.R_ANKLE)
    nose = proportions._xy(lm, proportions.NOSE)

    mid_sho_x = 0.5 * (ls[0] + rs[0])
    mid_sho_y = 0.5 * (ls[1] + rs[1])
    mid_hip_x = 0.5 * (lh[0] + rh[0])
    mid_hip_y = 0.5 * (lh[1] + rh[1])
    mid_ank_y = 0.5 * (la[1] + ra[1])

    nose_to_ankle_px = (mid_ank_y - nose[1]) * img_h
    if nose_to_ankle_px < 40.0:
        return None
    # Head top sits roughly 8% of nose-ankle span above the nose; carried as Â±8% uncertainty.
    body_px = nose_to_ankle_px * 1.08
    cm_per_px = float(height_cm) / body_px

    waist_y_norm = mid_sho_y + waist_math.waist_row_fraction() * (mid_hip_y - mid_sho_y)
    waist_row = int(round(waist_y_norm * img_h))
    center_col = int(round(0.5 * (mid_sho_x + mid_hip_x) * img_w))
    if not (2 <= waist_row < img_h - 2 and 0 <= center_col < img_w):
        return None

    widths = []
    for dr in (-2, -1, 0, 1, 2):
        row_mask = seg_mask[waist_row + dr] > 0.5
        w_px = waist_math.contiguous_width(row_mask, center_col)
        if w_px is not None and w_px > 4.0:
            widths.append(w_px)
    if not widths:
        return None
    return statistics.median(widths) * cm_per_px


def _capture_view_width_cm(cap, pose, mp_pose, mp_draw, height_cm, label, hold_sec=2.0, max_wait_sec=15.0, show_window=True):
    import cv2

    samples = []
    hold_start = None
    start = time.monotonic()
    while True:
        now = time.monotonic()
        if hold_start is not None and (now - hold_start) >= hold_sec:
            break
        if hold_start is None and (now - start) >= max_wait_sec:
            break

        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        lm = res.pose_landmarks.landmark if res.pose_landmarks else None
        width_cm = measure_silhouette_width_cm(lm, res.segmentation_mask, height_cm, h, w)

        if width_cm is not None:
            if hold_start is None:
                hold_start = time.monotonic()
            samples.append(width_cm)
            txt = f"{label}: {width_cm:.1f} cm ({len(samples)} frames)"
            col = (40, 220, 80)
        else:
            txt = f"{label}: stand full body in view"
            col = (40, 80, 240)

        if show_window:
            vis = frame.copy()
            if res.pose_landmarks:
                mp_draw.draw_landmarks(vis, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            cv2.putText(vis, txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            cv2.putText(
                vis,
                "Educational body-shape screen only. Q/Esc cancel.",
                (16, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 220, 255),
                1,
            )
            cv2.imshow("PulseTwin - Waist Screen (no frames saved)", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                return None

    if len(samples) < 5:
        return None
    return statistics.median(samples)


def demo_waist_result(height_cm, tape_cm=None):
    """Deterministic DEMO DATA waist-to-height sample (no camera needed)."""
    h = float(height_cm)
    # Sample front width & side depth scaled cleanly from height so demo shows realistic bands.
    c1 = waist_math.ellipse_circumference(0.29 * h, 0.21 * h)
    c2 = waist_math.ellipse_circumference(0.30 * h, 0.215 * h)
    res = waist_math.summarise([c1, c2], h, tape_cm=tape_cm)
    res["whtr_source"] = "demo"
    res["demo"] = True
    return res


def run_waist_screen(
    height_cm,
    camera_index=0,
    demo=False,
    show_window=True,
    input_fn=input,
    ask_adult=True,
    tape_cm=None,
    ask_tape=True,
):
    """Run the adult-only opt-in front+side waist-to-height screen.

    Returns a dict with whtr fields and source, or None if adult opt-in was declined.
    """
    if ask_adult and not confirm_adult(input_fn=input_fn):
        return None

    if ask_tape and tape_cm is None:
        tape_cm = prompt_tape_cm(input_fn=input_fn)

    if demo:
        return demo_waist_result(height_cm, tape_cm=tape_cm)

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(camera_index)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return demo_waist_result(height_cm, tape_cm=tape_cm)

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    circumferences = []

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=True,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        ) as pose:
            for scan_idx in range(2):
                print(f"Scan {scan_idx + 1}/2: Face the camera (FRONT view) for 2 seconds...")
                front_cm = _capture_view_width_cm(
                    cap, pose, mp_pose, mp_draw, height_cm,
                    f"Scan {scan_idx + 1} FRONT", show_window=show_window
                )
                if front_cm is None:
                    break
                print(f"Scan {scan_idx + 1}/2: Turn 90 degrees (SIDE view) for 2 seconds...")
                side_cm = _capture_view_width_cm(
                    cap, pose, mp_pose, mp_draw, height_cm,
                    f"Scan {scan_idx + 1} SIDE", show_window=show_window
                )
                if side_cm is None:
                    break
                circ = waist_math.ellipse_circumference(front_cm, side_cm)
                if circ == circ and circ > 0:
                    circumferences.append(circ)
                if scan_idx == 0:
                    try:
                        again = input_fn("Run a second front+side repeat scan to gauge error range? [Y/n]: ").strip().lower()
                    except EOFError:
                        again = "n"
                    if again == "n":
                        break
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    if not circumferences:
        return demo_waist_result(height_cm, tape_cm=tape_cm)

    res = waist_math.summarise(circumferences, height_cm, tape_cm=tape_cm)
    res["whtr_source"] = "camera"
    res["demo"] = False
    return res

```


### B.4 ECG Machine Learning Pipeline (ml/)

#### `ml/annotations.py`
```python
"""Rhythm labels from PhysioNet aux notes and VF bracket symbols.

Unknown labels (including VFL, ventricular flutter) are dropped, never forced.
"""

# Exact rhythm names we accept. Ventricular flutter (VFL) is intentionally absent.
RHYTHM_MAP = {
    "N": "Normal",
    "NSR": "Normal",
    "SBR": "Normal",
    "VT": "VT",
    "VF": "VF",
    "VFIB": "VF",
}


def clean_aux(aux):
    if aux is None:
        return ""
    text = str(aux).replace("\x00", "").strip()
    if not text.startswith("("):
        return ""
    token = text[1:].split()[0].strip()
    return token


def map_rhythm(aux):
    return RHYTHM_MAP.get(clean_aux(aux))


def rhythm_changes(samples, aux_notes, symbols=None):
    """List of (sample_index, label) for annotations that name a known rhythm or boundary."""
    changes = []
    if symbols is None:
        symbols = [""] * len(samples)
    for sample, aux, sym in zip(samples, aux_notes, symbols):
        label = map_rhythm(aux)
        if label is not None:
            changes.append((int(sample), label))
            continue
        token = clean_aux(aux)
        if token:
            changes.append((int(sample), None))
            continue
        if sym == "[":
            changes.append((int(sample), "VF"))
        elif sym == "]":
            changes.append((int(sample), None))
        elif sym == "~":
            # Signal-quality marker affects only the window containing it, not subsequent rhythm state.
            changes.append((int(sample), "NOISE_MARKER"))
    return changes


def label_window(changes, start, end):
    """Label of a pure window, or None if unlabelled or spanning a rhythm/noise boundary."""
    if not changes:
        return None
    s_i, e_i = int(start), int(end)
    mid = (s_i + e_i) // 2
    current = None
    for sample, label in changes:
        if label == "NOISE_MARKER":
            if s_i <= sample <= e_i:
                return None
            continue
        if s_i < sample < e_i:
            # Drop windows that cross a rhythm change boundary.
            return None
        if sample <= mid:
            current = label
    return current


def split_records(record_ids, test_fraction, seed):
    """Hold out whole records. No record id appears on both sides."""
    ids = sorted(set(record_ids))
    if len(ids) < 2:
        return list(ids), []
    import random
    rng = random.Random(seed)
    order = list(ids)
    rng.shuffle(order)
    n_test = max(1, int(round(len(order) * test_fraction)))
    n_test = min(n_test, len(order) - 1)
    test = sorted(order[:n_test])
    train = sorted(order[n_test:])
    return train, test

```

#### `ml/asystole.py`
```python
"""Rule-based flatline check. Asystole is not a class the forest is trained on."""

import numpy as np

from ml.features import bandpass

# Thresholds are for a signal in millivolts after a 0.5â€“40 Hz bandpass.
# They mark a simulated or recorded flatline. They are not a trained detector.
PTP_MAX_MV = 0.05
STD_MAX_MV = 0.015


def is_asystole(window, fs=250):
    x = bandpass(np.asarray(window, dtype=float), fs=fs)
    if len(x) < 8:
        return False
    return bool(np.ptp(x) < PTP_MAX_MV and np.std(x) < STD_MAX_MV)

```

#### `ml/features.py`
```python
"""Window features for the rhythm forest. Sampling rate is 250 Hz."""

import numpy as np
from scipy.signal import butter, filtfilt, welch, find_peaks

FS = 250
WINDOW_SEC = 4
WINDOW = FS * WINDOW_SEC


def bandpass(x, fs=FS, low=0.5, high=40.0, order=2):
    x = np.asarray(x, dtype=float)
    if len(x) < fs:
        return x.copy()
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x)


def window_features(x, fs=FS):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    std = float(np.std(x)) + 1e-8
    ptp = float(np.ptp(x))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x)))) / 2.0)
    spec_f, spec_p = welch(x, fs=fs, nperseg=min(256, len(x)))
    power = spec_p.sum() + 1e-12

    def band(lo, hi):
        m = (spec_f >= lo) & (spec_f < hi)
        return float(spec_p[m].sum() / power)

    peak_hz = float(spec_f[int(np.argmax(spec_p))]) if len(spec_f) else 0.0
    # Shannon entropy of the normalised spectrum.
    p = spec_p / power
    p = p[p > 0]
    entropy = float(-(p * np.log(p)).sum())
    peaks, _ = find_peaks(x, distance=int(0.25 * fs), prominence=std * 0.4)
    if len(peaks) >= 2:
        rr = np.diff(peaks) / fs
        rr_mean = float(rr.mean())
        rr_std = float(rr.std())
    else:
        rr_mean, rr_std = 0.0, 0.0
    qrs_sharp = float(np.percentile(np.abs(np.diff(x)), 98)) / std if len(x) > 1 else 0.0
    skew = float(np.mean((x / std) ** 3))
    kurt = float(np.mean((x / std) ** 4))
    crest = ptp / std
    spec_centroid = float((spec_f * spec_p).sum() / power) if len(spec_f) else 0.0
    pos_p = spec_p[spec_p > 0]
    spec_flatness = float(np.exp(np.mean(np.log(pos_p))) / (np.mean(pos_p) + 1e-12)) if len(pos_p) else 0.0
    # Autocorrelation periodicity in the 0.20s - 1.25s lag range (48 - 300 bpm).
    xn = x / std
    ac = np.correlate(xn, xn, mode="full")[len(xn) - 1:] / float(len(xn))
    lo_lag, hi_lag = int(0.20 * fs), min(len(ac) - 1, int(1.25 * fs))
    ac_peak = float(np.max(ac[lo_lag:hi_lag + 1])) if hi_lag > lo_lag else 0.0
    return np.array([
        band(0.5, 1.5), spec_flatness,
        zcr, peak_hz, spec_centroid, entropy,
        band(0.5, 3.0), band(3.0, 6.0), band(6.0, 12.0),
        band(12.0, 25.0), band(25.0, 40.0),
        rr_mean, rr_std, float(len(peaks)),
        qrs_sharp, skew, kurt, crest, ac_peak,
    ], dtype=float)

```

#### `ml/replay.py`
```python
"""Stream windows from held-out test records. Training records are never opened."""

import os
import pickle

import numpy as np

from ml.asystole import is_asystole
from ml.features import FS, WINDOW, bandpass, window_features
from ml.train_ecg import MODEL_PATH, _load_record, _resample

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model(path=MODEL_PATH):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


class TestReplay:
    def __init__(self, bundle):
        self.bundle = bundle
        self.records = list(bundle["test_records"])
        self.model = bundle["model"]
        self.labels = list(bundle["labels"])
        self._windows = []
        self._i = 0
        self._prepare()

    def _prepare(self):
        train = set(self.bundle.get("train_records", []))
        for gid in self.records:
            if gid in train:
                raise RuntimeError(f"refusing to replay training record {gid}")
            name, rec = gid.split("/", 1)
            path = os.path.join(ROOT, "data", name, rec)
            sig, fs, sample, aux, _ = _load_record(path)
            sig250 = bandpass(_resample(sig, fs, FS), fs=FS)
            for start in range(0, len(sig250) - WINDOW + 1, WINDOW):
                self._windows.append(sig250[start:start + WINDOW])
        if not self._windows:
            raise RuntimeError("no test windows on disk")

    def next_window(self):
        w = self._windows[self._i % len(self._windows)]
        self._i += 1
        if is_asystole(w):
            return {
                "rhythm": "asystole",
                "p_normal": 0.0, "p_vt": 0.0, "p_vf": 0.0,
                "confidence": 1.0,
                "rhythm_source": "asystole-rule",
                "anim_bpm": 0.0,
                "window": w,
            }
        feat = window_features(w).reshape(1, -1)
        proba = self.model.predict_proba(feat)[0]
        by = {lab: float(p) for lab, p in zip(self.labels, proba)}
        # Forest classes are Normal / VT / VF only.
        order = [("normal", by.get("Normal", 0.0)), ("vt", by.get("VT", 0.0)), ("vf", by.get("VF", 0.0))]
        rhythm, conf = max(order, key=lambda it: it[1])
        anim = {"normal": 72.0, "vt": 180.0, "vf": 0.0}[rhythm]
        return {
            "rhythm": rhythm,
            "p_normal": by.get("Normal", 0.0),
            "p_vt": by.get("VT", 0.0),
            "p_vf": by.get("VF", 0.0),
            "confidence": conf,
            "rhythm_source": "random-forest",
            "anim_bpm": anim,
            "window": w,
        }

```

#### `ml/signals.py`
```python
"""Synthetic strips used only in DEMO DATA mode. Not a substitute for PhysioNet."""

import numpy as np

from ml.features import FS


def synthetic(rhythm, seconds=4, fs=FS, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    t = np.arange(n) / fs
    if rhythm == "asystole":
        return 0.005 * rng.normal(size=n)
    if rhythm == "vf":
        return (0.6 * np.sin(2 * np.pi * 5.5 * t) * np.sin(2 * np.pi * 0.7 * t)
                + 0.25 * rng.normal(size=n))
    if rhythm == "vt":
        y = np.zeros(n)
        period = int(0.32 * fs)
        beat = np.exp(-0.5 * ((np.arange(period) - 0.35 * period) / (0.06 * period)) ** 2)
        for i in range(0, n, period):
            m = min(period, n - i)
            y[i:i + m] += beat[:m]
        return y
    y = np.zeros(n)
    period = int(0.83 * fs)
    u = np.linspace(0, 1, period)
    beat = (0.12 * np.exp(-80 * (u - 0.18) ** 2)
            + np.exp(-400 * (u - 0.32) ** 2)
            - 0.2 * np.exp(-500 * (u - 0.34) ** 2)
            + 0.28 * np.exp(-40 * (u - 0.55) ** 2))
    for i in range(0, n, period):
        m = min(period, n - i)
        y[i:i + m] += beat[:m]
    return y


def display_samples(window, n=200):
    window = np.asarray(window, dtype=float)
    if len(window) == n:
        return [round(float(v), 4) for v in window]
    idx = np.linspace(0, len(window) - 1, n).astype(int)
    return [round(float(window[i]), 4) for i in idx]

```

#### `ml/train_ecg.py`
```python
"""Train a random forest on PhysioNet mitdb, vfdb, and cudb.

Classes are Normal, VT, and VF from expert rhythm annotations.
Windows are 4 seconds at 250 Hz. Records are split before windowing.
Asystole is not a training class.

If the download fails, this script writes no metrics and exits non-zero.
It does not invent a confusion matrix.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.annotations import label_window, rhythm_changes, split_records
from ml.features import FS, WINDOW, bandpass, window_features

DATA = os.path.join(ROOT, "data")
MODEL_PATH = os.path.join(ROOT, "ml", "rhythm_forest.pkl")
REPORT_PATH = os.path.join(ROOT, "docs", "results", "ecg_report.json")
LABELS = ["Normal", "VT", "VF"]
DATABASES = ("mitdb", "vfdb", "cudb")


def _retry(fn, attempts=4, delay=2.0):
    import time
    last_exc = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if i + 1 < attempts:
                time.sleep(delay * (i + 1))
    raise last_exc


def _download(name, limit, offline=False):
    import wfdb
    dest = os.path.join(DATA, name)
    os.makedirs(dest, exist_ok=True)
    if offline:
        records = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(dest)
            if f.endswith(".hea")
        )
        if limit:
            records = records[:limit]
        return dest, records
    records = _retry(lambda: wfdb.get_record_list(name))
    if limit:
        records = records[:limit]
    missing = [
        r for r in records
        if not (os.path.isfile(os.path.join(dest, f"{r}.hea"))
                and os.path.isfile(os.path.join(dest, f"{r}.dat"))
                and os.path.isfile(os.path.join(dest, f"{r}.atr")))
    ]
    for i in range(0, len(missing), 8):
        batch = missing[i:i + 8]
        _retry(lambda b=batch: wfdb.dl_database(name, dl_dir=dest, records=b))
    return dest, records


def _load_record(path_no_ext):
    import wfdb
    rec = wfdb.rdrecord(path_no_ext)
    ann = wfdb.rdann(path_no_ext, "atr")
    sig = rec.p_signal[:, 0]
    fs = float(rec.fs)
    return sig, fs, ann.sample, ann.aux_note, ann.symbol


def _resample(sig, fs, target=FS):
    from scipy.signal import resample_poly
    if abs(fs - target) < 1e-6:
        return sig
    # Rational approximation good enough for 360 -> 250 and 250 -> 250.
    from fractions import Fraction
    frac = Fraction(target / fs).limit_denominator(1000)
    return resample_poly(sig, frac.numerator, frac.denominator)


def windows_for_record(record_id, sig, fs, ann_sample, aux, symbols=None):
    sig250 = _resample(sig, fs, FS)
    scale = FS / float(fs)
    samples = [int(round(s * scale)) for s in ann_sample]
    changes = rhythm_changes(samples, aux, symbols=symbols)
    filtered = bandpass(sig250, fs=FS)
    xs, ys = [], []
    n = len(filtered)
    start = 0
    while start + WINDOW <= n:
        label = label_window(changes, start, start + WINDOW)
        if label in LABELS:
            xs.append(window_features(filtered[start:start + WINDOW], fs=FS))
            ys.append(label)
        start += WINDOW
    return xs, ys


def collect(limit, offline=False):
    grouped = {k: [] for k in DATABASES}
    X, y, groups = [], [], []
    for name in DATABASES:
        dest, records = _download(name, limit, offline=offline)
        for rec in records:
            path = os.path.join(dest, rec)
            try:
                sig, fs, sample, aux, symbols = _load_record(path)
                xs, ys = windows_for_record(f"{name}/{rec}", sig, fs, sample, aux, symbols=symbols)
            except Exception as exc:
                print(f"skip {name}/{rec}: {exc}")
                continue
            if not xs:
                continue
            gid = f"{name}/{rec}"
            X.extend(xs)
            y.extend(ys)
            groups.extend([gid] * len(xs))
            grouped[name].append(rec)
            print(f"{gid}: {len(xs)} windows")
    return np.vstack(X) if X else np.zeros((0, 1)), np.array(y), np.array(groups), grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-records", type=int, default=0,
                        help="Download only the first N records of each database. 0 means all.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--offline", action="store_true",
                        help="Use already-downloaded records in data/ without contacting PhysioNet.")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    try:
        X, y, groups, used = collect(args.limit_records, offline=args.offline)
    except Exception as exc:
        report = {"trained": False, "reason": f"download or read failed: {exc}"}
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1
    if len(y) < 30 or len(set(y)) < 3:
        report = {
            "trained": False,
            "reason": "Not enough labelled windows in all three classes. No metrics were computed.",
            "windows": int(len(y)),
            "class_counts": {k: int((y == k).sum()) for k in LABELS} if len(y) else {},
        }
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1

    record_ids = sorted(set(groups.tolist()))
    train_ids, test_ids = split_records(record_ids, 0.25, args.seed)
    # If a class vanished from one side, try a few seeds and keep the first complete split.
    for extra in range(1, 20):
        tr = np.isin(groups, train_ids)
        te = np.isin(groups, test_ids)
        if len(set(y[tr])) == 3 and len(set(y[te])) == 3:
            break
        train_ids, test_ids = split_records(record_ids, 0.25, args.seed + extra)
    else:
        report = {"trained": False, "reason": "Could not split records so every class is on both sides."}
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(report["reason"])
        return 1

    tr = np.isin(groups, train_ids)
    te = np.isin(groups, test_ids)
    clf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=2, class_weight="balanced",
        random_state=args.seed, n_jobs=-1,
    )
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    proba = clf.predict_proba(X[te])
    cm = confusion_matrix(y[te], pred, labels=LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y[te], pred, labels=LABELS, zero_division=0
    )
    accuracy = float(np.mean(pred == y[te])) if len(y[te]) else 0.0
    macro_f1 = float(np.mean(f1))
    report = {
        "trained": True,
        "databases": list(DATABASES),
        "records_used": used,
        "limit_records": args.limit_records,
        "seed": args.seed,
        "fs_hz": FS,
        "window_seconds": WINDOW / FS,
        "bandpass_hz": [0.5, 40],
        "split": "by record id",
        "train_records": train_ids,
        "test_records": test_ids,
        "labels": LABELS,
        "confusion_matrix": cm.tolist(),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "note": "Asystole is not in this model. Test records were not used for training.",
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": clf,
            "labels": list(clf.classes_),
            "test_records": test_ids,
            "train_records": train_ids,
            "feature_count": int(X.shape[1]),
        }, f)
    print(json.dumps({k: report[k] for k in ("confusion_matrix", "precision", "recall", "f1", "support")}, indent=2))
    _plot(cm)
    return 0


def _plot(cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Annotation")
    ax.set_title("Held-out records only")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "results", "ecg_confusion.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())

```


### B.5 Tabular Q-Learning RL Policy (rl/)

#### `rl/config.yaml`
```yaml
# Illustrative numbers for a classroom virtual patient.
# These are not clinical survival rates and must not be quoted as such.
illustrative: true
note: "Invented for the simulation. Not a medical prediction."

# Chance that a shock restores a pulse this step, if the TRUE rhythm is shockable.
shock_success:
  vt: 0.55
  vf: 0.45
  asystole: 0.0
  normal: 0.0

base_survival: 0.50
decay_per_step: 0.035          # delay lowers the chance of surviving the episode
cpr_decay_scale: 0.40          # CPR slows that decay; it does not guarantee survival
wrong_shock_extra_decay: 0.10
reward_survive: 1.0
reward_wrong_shock: -1.0
reward_per_step: -0.02
reward_cpr_pulseless: 0.04     # small shaping so CPR is visible in a short episode
step_seconds: 15
episode_steps: 40
# True rhythm at the start of an arrest episode. Normal is not an arrest rhythm.
# Simulated VT is pulseless, so it is shockable, same as VF.
true_rhythm_probs:
  vt: 0.40
  vf: 0.40
  asystole: 0.20
observation_accuracy_high: 0.85
observation_accuracy_low: 0.55
high_confidence_probability: 0.5
n_episodes: 1000
seeds: [1, 2, 3, 4, 5]
episode_master_seed: 12345
alpha: 0.12
gamma: 0.95
epsilon_start: 1.0
epsilon_end: 0.05
train_episodes: 2500

```

#### `rl/env.py`
```python
"""Simplified arrest episode. Shock is legal only for a predicted VT or VF."""

import numpy as np

RHYTHMS = ("normal", "vt", "vf", "asystole")
ACTIONS = ("monitor", "cpr", "shock")
SHOCKABLE_PRED = ("vt", "vf")


def load_config(path=None):
    import os
    import yaml
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def legal_actions(pred_rhythm):
    if pred_rhythm in SHOCKABLE_PRED:
        return (0, 1, 2)
    return (0, 1)  # never shock a predicted asystole or normal


class ArrestEpisode:
    def __init__(self, config, episode_seed):
        self.cfg = config
        self.seed = int(episode_seed)
        self.rng = np.random.default_rng(self.seed)
        names = list(config["true_rhythm_probs"].keys())
        p = np.array([config["true_rhythm_probs"][n] for n in names], dtype=float)
        p = p / p.sum()
        self.true = names[int(self.rng.choice(len(names), p=p))]
        self.step_i = 0
        self.cpr_on = 0
        self.done = False
        self.survived = False
        self.decayed = 1.0
        self.shocks = 0
        self.wrong_shocks = 0

    def _obs_rng(self):
        return np.random.default_rng(self.seed * 10007 + self.step_i * 17 + 3)

    def observe(self):
        rng = self._obs_rng()
        high = rng.random() < float(self.cfg["high_confidence_probability"])
        acc = self.cfg["observation_accuracy_high" if high else "observation_accuracy_low"]
        if rng.random() < acc:
            pred = self.true
        else:
            others = [r for r in ("vt", "vf", "asystole") if r != self.true]
            pred = others[int(rng.integers(0, len(others)))]
        conf = 0.9 if high else 0.4
        return pred, conf, high

    def state_index(self, pred, high, with_confidence):
        r = {"normal": 0, "vt": 1, "vf": 2, "asystole": 3}[pred]
        # 0-2 min, 2-5, 5-8, 8+ at 15 s steps -> 8, 20, 32, else
        tbin = 0 if self.step_i < 8 else 1 if self.step_i < 20 else 2 if self.step_i < 32 else 3
        conf_bit = 1 if (with_confidence and high) else 0
        return ((r * 2 + conf_bit) * 4 + tbin) * 2 + self.cpr_on

    def step(self, action):
        if self.done:
            raise RuntimeError("episode already finished")
        pred, conf, high = self.observe()
        legal = legal_actions(pred)
        if action not in legal:
            action = 1 if 1 in legal else legal[0]
        reward = float(self.cfg["reward_per_step"])
        shock_rng = np.random.default_rng(self.seed * 10009 + self.step_i * 13 + 9)
        if action == 1:
            self.cpr_on = 1
            if self.true in ("vt", "vf", "asystole"):
                reward += float(self.cfg["reward_cpr_pulseless"])
        elif action == 0:
            self.cpr_on = 0
        elif action == 2:
            self.cpr_on = 1  # resume CPR after a shock attempt
            self.shocks += 1
            rate = float(self.cfg["shock_success"].get(self.true, 0.0))
            if self.true not in ("vt", "vf"):
                self.wrong_shocks += 1
                reward += float(self.cfg["reward_wrong_shock"])
                self.decayed *= (1.0 - float(self.cfg["wrong_shock_extra_decay"]))
            elif shock_rng.random() < rate:
                self.survived = True
                self.done = True
                reward += float(self.cfg["reward_survive"])
                return pred, conf, reward, True
        decay = float(self.cfg["decay_per_step"])
        if self.cpr_on:
            decay *= float(self.cfg["cpr_decay_scale"])
        self.decayed *= (1.0 - decay)
        self.step_i += 1
        if self.step_i >= int(self.cfg["episode_steps"]):
            self.done = True
            end_rng = np.random.default_rng(self.seed * 10011 + 99)
            p = float(self.cfg["base_survival"]) * self.decayed
            p = max(0.0, min(1.0, p))
            if end_rng.random() < p:
                self.survived = True
                reward += float(self.cfg["reward_survive"])
        return pred, conf, reward, self.done


N_STATES = 4 * 2 * 4 * 2  # rhythm, confidence bit, time bin, cpr flag
N_ACTIONS = 3

```

#### `rl/evaluate.py`
```python
"""Paired RL evaluation: fixed rules vs RL (no confidence) vs RL (with confidence)."""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from rl.env import ArrestEpisode, load_config
from rl.q_learning import (
    Q_PATH,
    fixed_rule_action,
    save_q_bundle,
    select_greedy_action,
    train_q_table,
)

REPORT_PATH = os.path.join(ROOT, "docs", "results", "rl_report.json")
PLOT_PATH = os.path.join(ROOT, "docs", "results", "rl_comparison.png")


def run_paired_episodes(config, policy_fn, n_episodes=None, master_seed=None):
    n_ep = int(n_episodes if n_episodes is not None else config["n_episodes"])
    base = int(master_seed if master_seed is not None else config["episode_master_seed"])
    survived = 0
    total_reward = 0.0
    total_shocks = 0
    total_wrong_shocks = 0

    for ep in range(n_ep):
        env = ArrestEpisode(config, base + ep)
        ep_reward = 0.0
        while not env.done:
            pred, conf, high = env.observe()
            action = policy_fn(env, pred, conf, high)
            _, _, r, _ = env.step(action)
            ep_reward += r
        if env.survived:
            survived += 1
        total_reward += ep_reward
        total_shocks += env.shocks
        total_wrong_shocks += env.wrong_shocks

    return {
        "survival_rate": survived / float(n_ep),
        "mean_reward": total_reward / float(n_ep),
        "shocks_per_1000": total_shocks * (1000.0 / float(n_ep)),
        "wrong_shocks_per_1000": total_wrong_shocks * (1000.0 / float(n_ep)),
    }


def evaluate_all(config=None):
    cfg = config or load_config()
    seeds = [int(s) for s in cfg["seeds"]]
    n_ep = int(cfg["n_episodes"])

    fixed_res = run_paired_episodes(cfg, lambda env, pred, conf, high: fixed_rule_action(pred))
    no_conf_runs = []
    with_conf_runs = []
    saved_pair = None

    for seed in seeds:
        q_no = train_q_table(cfg, with_confidence=False, train_seed=seed)
        q_yes = train_q_table(cfg, with_confidence=True, train_seed=seed)
        if saved_pair is None:
            saved_pair = (q_no, q_yes)

        r_no = run_paired_episodes(
            cfg,
            lambda env, pred, conf, high, q=q_no: select_greedy_action(
                q, env.state_index(pred, high, False), pred
            ),
        )
        r_yes = run_paired_episodes(
            cfg,
            lambda env, pred, conf, high, q=q_yes: select_greedy_action(
                q, env.state_index(pred, high, True), pred
            ),
        )
        no_conf_runs.append(r_no)
        with_conf_runs.append(r_yes)

    def summarise_runs(runs):
        keys = ("survival_rate", "mean_reward", "shocks_per_1000", "wrong_shocks_per_1000")
        out = {}
        for k in keys:
            vals = [r[k] for r in runs]
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "per_seed": vals,
            }
        return out

    report = {
        "illustrative": bool(cfg.get("illustrative", True)),
        "note": cfg.get("note", "Invented for the simulation. Not a medical prediction."),
        "n_episodes": n_ep,
        "seeds": seeds,
        "episode_master_seed": int(cfg["episode_master_seed"]),
        "fixed_rules": fixed_res,
        "rl_no_confidence": summarise_runs(no_conf_runs),
        "rl_with_confidence": summarise_runs(with_conf_runs),
    }

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_q_bundle(saved_pair[0], saved_pair[1], path=Q_PATH)
    _plot(report)
    return report


def _plot(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Fixed Rules", "RL (no conf)", "RL (with conf)"]
    surv_mean = [
        report["fixed_rules"]["survival_rate"] * 100.0,
        report["rl_no_confidence"]["survival_rate"]["mean"] * 100.0,
        report["rl_with_confidence"]["survival_rate"]["mean"] * 100.0,
    ]
    surv_std = [
        0.0,
        report["rl_no_confidence"]["survival_rate"]["std"] * 100.0,
        report["rl_with_confidence"]["survival_rate"]["std"] * 100.0,
    ]

    rew_mean = [
        report["fixed_rules"]["mean_reward"],
        report["rl_no_confidence"]["mean_reward"]["mean"],
        report["rl_with_confidence"]["mean_reward"]["mean"],
    ]
    rew_std = [
        0.0,
        report["rl_no_confidence"]["mean_reward"]["std"],
        report["rl_with_confidence"]["mean_reward"]["std"],
    ]

    ws_mean = [
        report["fixed_rules"]["wrong_shocks_per_1000"],
        report["rl_no_confidence"]["wrong_shocks_per_1000"]["mean"],
        report["rl_with_confidence"]["wrong_shocks_per_1000"]["mean"],
    ]
    ws_std = [
        0.0,
        report["rl_no_confidence"]["wrong_shocks_per_1000"]["std"],
        report["rl_with_confidence"]["wrong_shocks_per_1000"]["std"],
    ]

    colors = ["#6c7a89", "#d9822b", "#2b7de9"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    panels = [
        (axes[0], surv_mean, surv_std, "Survival Rate (%)", (0, 100)),
        (axes[1], rew_mean, rew_std, "Mean Episode Return", None),
        (axes[2], ws_mean, ws_std, "Wrong Shocks / 1000 Eps", None),
    ]
    for ax, means, stds, ylabel, ylim in panels:
        bars = ax.bar(names, means, yerr=stds, capsize=5, color=colors, edgecolor="#222222", alpha=0.9)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if ylim:
            ax.set_ylim(*ylim)
        for bar, m, s in zip(bars, means, stds):
            y_pos = m + s + (0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0])) if m >= 0 else m - s - (0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
            va = "bottom" if m >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2.0, y_pos,
                    f"{m:.2f}", ha="center", va=va, fontsize=9)
        lo_y, hi_y = ax.get_ylim()
        pad = 0.14 * (hi_y - lo_y)
        ax.set_ylim(lo_y - (pad if lo_y < 0 else 0), hi_y + pad)
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle(
        f"Paired Arrest Policy Comparison ({report['n_episodes']} identical episodes, {len(report['seeds'])} training seeds)\n"
        "Illustrative virtual-patient probabilities (rl/config.yaml) â€” not clinical survival rates",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    rep = evaluate_all()
    print(json.dumps(rep, indent=2))

```

#### `rl/q_learning.py`
```python
"""Stage 6: Tabular Q-learning for simplified arrest response selection."""

import os
import pickle

import numpy as np

from rl.env import ACTIONS, N_ACTIONS, N_STATES, ArrestEpisode, legal_actions, load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q_PATH = os.path.join(ROOT, "rl", "q_tables.pkl")


def fixed_rule_action(pred_rhythm):
    """Baseline rule: shock any predicted VT/VF; CPR for predicted asystole; monitor normal."""
    if pred_rhythm in ("vt", "vf"):
        return 2
    if pred_rhythm == "asystole":
        return 1
    return 0


def state_index_from_values(pred_rhythm, conf, step_i, cpr_on, with_confidence=True, conf_thresh=0.65):
    r = {"normal": 0, "vt": 1, "vf": 2, "asystole": 3}.get(str(pred_rhythm).lower(), 3)
    tbin = 0 if step_i < 8 else 1 if step_i < 20 else 2 if step_i < 32 else 3
    conf_bit = 1 if (with_confidence and float(conf) >= conf_thresh) else 0
    return ((r * 2 + conf_bit) * 4 + tbin) * 2 + (1 if cpr_on else 0)


def select_greedy_action(q_table, state_idx, pred_rhythm):
    legal = legal_actions(pred_rhythm)
    vals = q_table[state_idx, list(legal)]
    best_pos = int(np.argmax(vals))
    return legal[best_pos]


def train_q_table(config, with_confidence=True, train_seed=1):
    """Train tabular Q-learning on ArrestEpisode using separate training episodes."""
    rng = np.random.default_rng(int(train_seed) * 997 + (11 if with_confidence else 29))
    q = np.zeros((N_STATES, N_ACTIONS), dtype=float)
    n_train = int(config["train_episodes"])
    alpha = float(config["alpha"])
    gamma = float(config["gamma"])
    eps_start = float(config["epsilon_start"])
    eps_end = float(config["epsilon_end"])

    for ep in range(n_train):
        frac = ep / max(1, n_train - 1)
        eps = eps_start + (eps_end - eps_start) * frac
        ep_seed = int(train_seed) * 100000 + ep + 1
        env = ArrestEpisode(config, ep_seed)

        while not env.done:
            pred, _, high = env.observe()
            s = env.state_index(pred, high, with_confidence)
            legal = legal_actions(pred)
            if rng.random() < eps:
                action = legal[int(rng.integers(0, len(legal)))]
            else:
                action = select_greedy_action(q, s, pred)

            _, _, reward, done = env.step(action)
            if done:
                target = reward
            else:
                n_pred, _, n_high = env.observe()
                s_next = env.state_index(n_pred, n_high, with_confidence)
                n_legal = legal_actions(n_pred)
                target = reward + gamma * float(np.max(q[s_next, list(n_legal)]))
            q[s, action] += alpha * (target - q[s, action])

    return q


def save_q_bundle(q_no_conf, q_with_conf, path=None):
    path = path or Q_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"q_no_conf": q_no_conf, "q_with_conf": q_with_conf}, f)


def load_q_bundle(path=None):
    path = path or Q_PATH
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def recommend_action(bundle, pred_rhythm, conf, step_i, cpr_on):
    """Recommend action name and source tag for live PulseTwin integration."""
    pred = str(pred_rhythm).lower()
    if bundle is not None and "q_with_conf" in bundle:
        s = state_index_from_values(pred, conf, step_i, cpr_on, with_confidence=True)
        act_id = select_greedy_action(bundle["q_with_conf"], s, pred)
        return ACTIONS[act_id], "rl-qtable (illustrative config.yaml)"
    act_id = fixed_rule_action(pred)
    return ACTIONS[act_id], "rule-fallback (no q_tables.pkl)"

```

