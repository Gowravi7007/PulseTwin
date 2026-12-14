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
