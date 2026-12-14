# Design decisions

Choices made without stopping for design questions. Later stages should follow these unless a decision is wrong.

1. **Keep the existing heart.** `HeartGeometry`, `BloodFlow`, `CameraLighting`, and `CoraProtocol` stay. The avatar embeds that heart. The old UDP heart sender remains in the tree but is not the PulseTwin data path.
2. **One live data path.** Python writes `runtime/state.json` atomically (`os.replace`). The renderer reads it about 20 times a second. The C++ JSON reader keeps the last good state if a read is partial.
3. **Keys in the spec win.** `S` scan, `W` waist, `A` arrest, `C` CPR coach, `R` reset, `Esc` quit. Zoom is the mouse wheel and `[` `]`. Heart view cycle is `V`. Chamber focus is F1–F5. Digit keys `1`–`4` select a simulated rhythm. `H` opens the older heart-only study view.
4. **Height is typed.** The console asks for centimetres. The value is stored in `runtime/user_height.txt` and confirmed on the next launch. Pixel distances are scaled with that number. Height is never inferred from the image.
5. **Default body ratios** until a scan succeeds: shoulder 0.25, hip 0.19, torso 0.30, arm 0.34, leg 0.47 of height. These are sample proportions, tagged DEMO DATA, not a measurement.
6. **Waist level** is 62% of the way from the shoulder midpoint to the hip midpoint (between the shoulder girdle and the iliac crest). That stands in for “between the lowest rib and the hip”. It is an approximation, not a palpated rib.
7. **Waist circumference** is Ramanujan’s ellipse approximation from front width and side depth. An extra ±8% is always folded into the error range for head-top scale and perspective. Optional tape entry and repeat scans widen or shift that range. If the range contains 0.4, 0.5, or 0.6, the UI says `Uncertain: use a tape`.
8. **Waist is adults only.** The user must type YES when asked. No ratio is shown otherwise.
9. **CPR** tracks wrist speed only. The on-screen hands are blue gloves on the lower half of the sternum so they read as a rescuer on a manikin. Motion on screen is a cue, not a depth measurement. If nose, both shoulders, both hips, and both ankles are all clearly visible and the torso is horizontal, the coach stops and asks for a pillow or manikin.
10. **Asystole is not a learned class.** A flatline rule runs before the forest. Training labels are only Normal, VT, and VF from rhythm annotations.
11. **Ventricular flutter is not mapped to VF.** Unknown rhythm labels are dropped, not forced into a class.
12. **Records are split by record id** before windowing. Replay opens only the saved test-record list.
13. **RL probabilities in `rl/config.yaml` are illustrative.** The report says so on the plot. Simulated VT is pulseless, so VT and VF are the only shockable rhythms. The policy cannot select shock when the *predicted* rhythm is asystole or normal. A shock can still be wrong if the prediction itself is wrong.
14. **Paired RL comparison.** Observation noise and shock outcomes are seeded from `(episode seed, step)` so three policies see the same 1000 episodes. Training seeds are separate. The plot shows the spread across those seeds.
15. **DEMO DATA** is a banner whenever body, waist, CPR rate, or rhythm is a sample rather than a camera or a held-out record. Each number is also tagged with its source. Demo numbers are not copied into the ML results file.
16. **No images on disk.** Vision code must not call `imwrite`, `VideoWriter`, or `imencode`.
17. **Python 3.12** with the versions in `requirements.txt`. MediaPipe 0.10.18 still provides `mp.solutions`, which this project uses.
18. **Renderer fallback.** If `state.json` is missing, the window still shows a sample avatar and a synthetic ECG, labelled DEMO DATA.
