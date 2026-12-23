// This driver runs only in the temporary workspace made by test_engine.py.
#include "subdiv.hpp"
#include <iostream>

#if defined(AVATAR_USE_SKINNING_CUDA) || defined(TEST_EXPORT)
#include "export_vrm.hpp"
#include "head_template.hpp"
#endif

#ifdef TEST_EXPORT
#include "hair_template.hpp"
#include "eye_template.hpp"
#include "normal_fit.hpp"

static int normalProbe(const std::string& mode) {
    using namespace avatar;
    head_template::HeadParams hp;
    hp.openNeckBottom = true;
    auto head = head_template::build(hp);
    Mesh coat{"Coat"};
    quadEllipsoid(coat,{0,900,0},{110,120,90},4);
    coat.setCrease(0, 1, 2);
    vector<normal_fit::Part> parts{normal_fit::face(head,hp), {coat,"cloth",2.0,{5}}, {head.eyeL}};
    if (mode == "cage") {
        normal_fit::writeCage("cage.json", parts);
        return 0;
    }
    if (mode == "cage-stale") std::rotate(coat.faces.begin(),coat.faces.begin()+1,coat.faces.end());
    auto before = normal_fit::detail::snapshot(parts);
    const auto uv = coat.uv;
    const auto groups = coat.group;
    const auto edges = coat.creases;
    try {
        normal_fit::apply("patch.json", parts, mode=="cage-select" ? std::set<string>{"Coat"} : std::set<string>{});
    } catch (const std::exception&) {
        if (before != normal_fit::detail::snapshot(parts)) return 3;
        throw;
    }
    if (coat.uv.size()!=uv.size() || coat.group!=groups || coat.creases!=edges) return 4;
    for (size_t i=0; i<uv.size(); ++i) if (mag2(uv[i]-coat.uv[i])) return 5;
    normal_fit::writeCage("after.json",parts);
    return 0;
}

static void exportReleaseExample(const char* preload) {
    using namespace avatar;
    using namespace avatar::vrm_export;
    VrmScene scene;
    head_template::HeadParams hp;
    auto head = head_template::build(hp);
#include "stage4.inc"
    if (preload) skeleton_template::applySpringBonesJson(scene.skeleton, preload);
    skeleton_template::applySpringBonesJson(scene.skeleton, "config/springbones.json");
    scene.skeleton.validateVrm1Invariants();
    auto spec = hair_template::HairSpec::fromHeadParams(hp);
    auto hair = hair_template::buildHairPreset(spec);
    auto fp = expressions_template::fromHeadParams(hp, head);
    scene.expressions = expressions_template::buildDefaultExpressions(head.face, fp);
    scene.exportExpressions = true;
    MeshPart face, locks;
    face.mesh = head.face;
    face.skin = skinning::skinFace(face.mesh, scene.skeleton);
    face.morphTargets = scene.expressions.faceMorphs;
    locks.mesh = hair.hairDynamic;
    locks.skin = skinning::skinHairWithSpringChains(locks.mesh, scene.skeleton);
    scene.parts = {face, locks};
    writeVRM("stage6.vrm", scene);
    loadVrmMetaJson(scene, "config/vrm_meta.json");
    writeVRM("model.vrm", scene);
}
#endif

#ifdef AVATAR_USE_SKINNING_CUDA
int bakeProbe();
#endif

int main(int argc, char** argv) try {
    using namespace avatar;
    Mesh body{"Body"};
    quadEllipsoid(body, {0, 150, 0}, {90, 150, 80}, 2);
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(TEST_EXPORT)
#ifdef AVATAR_USE_SKINNING_CUDA
    if (!bakeProbe()) return 2;
#endif
    using namespace avatar::vrm_export;
    VrmScene scene;
    const string mode = argc > 1 ? argv[1] : "pair";
#ifdef TEST_EXPORT
    if (mode.rfind("cage",0)==0) return normalProbe(mode);
    if (mode == "bare") {
        head_template::HeadParams hp;
        auto head = head_template::build(hp);
        auto ep = eye_template::fromHeadParams(hp, head.leftEyeCenter);
        ep.surfaceProject = eye_template::makeOrbitalSurfaceProjector(head.face, head.leftEyeCenter, head.rightEyeCenter);
        auto eyes = eye_template::build(ep);
        for (const auto* mesh : {&head.face, &eyes.eyeL, &eyes.eyeR, &eyes.browsLashes}) {
            MeshPart part;
            part.mesh = *mesh;
            scene.parts.push_back(part);
        }
        writePbrGLB("model.glb", scene);
        return 0;
    }
    if (mode == "release") {
        exportReleaseExample(argc > 2 ? argv[2] : nullptr);
        return 0;
    }
#endif
    if (mode == "stage4") {
        head_template::HeadPack head;
        head.leftEyeCenter = {35, 1520, 60};
        head.rightEyeCenter = {-35, 1520, 60};
        // Compile the actual Stage 4 instructions, not a copy of the setup.
#include "stage4.inc"
    } else if (mode != "unrigged" && mode != "pbr") {
        scene.skeleton = skeleton_template::makeDefaultSkeleton();
    }
    MeshPart part;
    part.mesh = body;
    if (!scene.skeleton.joints.empty()) {
        part.skin = skinning::skinRigid(body, scene.skeleton.findJoint("hips"), int(scene.skeleton.joints.size()));
    }
    scene.parts.push_back(part);
    if (mode == "pbr") {
        writePbrGLB("model.glb", scene);
    } else if (mode == "single") {
        writeVRM("single.vrm", scene);
        writePbrGLB("single.glb", scene);
    } else {
        writeVrmAndGlb("model.vrm", argc > 2 ? argv[2] : "model.glb", scene);
    }
#else
    (void)argc;
    (void)argv;
    const Parts parts{body};
    if (inspect(parts, "build/clearance.csv") != 0) return 2;
    writeGLB("build/clay.glb", parts);
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
