// Board-specific ablation: one neutral head, the same head with offsets,
// and an independent driver correction from the visible eye. Never a release model.
#include "eye_template.hpp"
#include "normal_fit.hpp"
#include <iostream>

int main(int argc, char** argv) try {
    using namespace avatar;
    const string mode = argc == 2 ? argv[1] : "";
    if (mode != "base" && mode != "fit" && mode != "adjusted")
        throw std::runtime_error("Usage: normal-cage-demo base|fit|adjusted");
    auto hp = head_template::makeHeadPreset(head_template::HeadArchetype::AnimeStandard);
    hp.chinY = 1423.3;
    hp.headHeight = 218;
    hp.headHalfW = 73;
    hp.faceFrontZ = 110;
    hp.occiputBackZ = -74;
    hp.noseHeightFrac = .272;
    hp.noseProjection = 12;
    hp.chinRecessionMm = 16;
    hp.mouthHeightFrac = .138;
    hp.mouthHalfW = 12;
    hp.eyeHeightFrac = .387;
    hp.eyeCenterX = 34.2;
    hp.eyeHalfW = 19.7;
    hp.eyeUpperH = 10.5;
    hp.eyeLowerH = 9;
    hp.useLensEyeball = true;
    hp.eyeballRadius = 26;
    hp.eyeCantDeg = 16;
    hp.eyeTiltDeg = 6;
    hp.lashWingLenMm = 5;
    hp.browWidthMm = .86;
    hp.buildLegacyEyeBrows = false;
    hp.openNeckBottom = true;
    if (mode == "adjusted") {
        // Correct scale/placement in the driver. Do not replay a patch on a different cage.
        hp.earHeightFrac = .346;
        hp.eyeHeightFrac = .369;
        hp.eyeCenterX = 35.3;
        hp.eyeHalfW = 21;
        hp.eyeUpperH = 8.9;
        hp.eyeLowerH = 7.5;
        hp.eyeUpperFlatness = .22;
        hp.eyeInnerCornerSharpness = .67;
        hp.eyeOuterCornerSharpness = .65;
        hp.lashWingLenMm = 6.5;
        hp.lashWingPitchDeg = 25;
    }
    auto head = head_template::build(hp);
    auto ep = eye_template::fromHeadParams(hp, head.leftEyeCenter);
    ep.surfaceProject = eye_template::makeOrbitalSurfaceProjector(head.face, head.leftEyeCenter, head.rightEyeCenter);
    auto eyes = eye_template::build(ep);
    vector<normal_fit::Part> parts{normal_fit::face(head,hp), {eyes.eyeL}, {eyes.eyeR}, {eyes.browsLashes}};
    if (mode == "base") normal_fit::writeCage("build/head_cage.json",parts);
    if (mode == "fit") normal_fit::apply("build/normal_fit/head/patch.json",parts,{"Face"});
    writeGLB("build/cage_" + mode + ".glb", {head.face, eyes.eyeL, eyes.eyeR, eyes.browsLashes});
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
