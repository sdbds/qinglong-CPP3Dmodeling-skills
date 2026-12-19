// CPU integration fixture: project the four synthetic views onto one quad.
#include "texture_bake.hpp"
#include "export_vrm.hpp"

void bake() {
    using namespace avatar;
    using namespace avatar::tex_bake;
    using namespace avatar::vrm_export;
    OrthoProjectionRig rig;
    rig.setWorldBounds(0, 200);
    if (rig.loadViewsDir("views") != 4) throw std::runtime_error("Missing view");

    Mesh surface{"Body"};
    surface.add({-50, 50, 0}, {0.1, 0.9, 0});
    surface.add({ 50, 50, 0}, {0.9, 0.9, 0});
    surface.add({ 50,150, 0}, {0.9, 0.1, 0});
    surface.add({-50,150, 0}, {0.1, 0.1, 0});
    surface.quad(0, 1, 2, 3);
    AtlasCanvas canvas;
    canvas.init(128, 128);
    if (!rasterizeMeshProjected(canvas, surface, 1, rig)) throw std::runtime_error("Empty atlas");
    dilateAtlasSeams(canvas, 16);
    exportCanvasPngs(canvas, "build/Body");
    auto image = loadPngRGBA("build/Body_BaseColor.png");
    image.rgba[3] = 123;
    savePngRGBA("build/alpha.png", image.width, image.height, image.rgba.data(), true);
    if (loadPngRGBA("build/alpha.png").rgba != image.rgba) throw std::runtime_error("RGBA round trip");

    VrmScene scene;
    scene.skeleton = skeleton_template::makeDefaultSkeleton();
    MaterialSpec mat;
    mat.baseColorTex = "Body_BaseColor";
    mat.shadeTex = "Body_Shade";
    mat.normalTex = "Body_Normal";
    mat.ormTex = "Body_ORM";
    mat.outlineMaskTex = "Body_OutlineMask";
    for (const auto& name : {mat.baseColorTex, mat.shadeTex, mat.normalTex, mat.ormTex, mat.outlineMaskTex})
        scene.textures.push_back({name, "build/" + name + ".png", {}});
    scene.materials.push_back(mat);
    MeshPart part;
    part.mesh = surface;
    part.materialName = mat.name;
    part.skin = skinning::skinRigid(surface, scene.skeleton.findJoint("hips"), int(scene.skeleton.joints.size()));
    scene.parts.push_back(part);
    writeVrmAndGlb("build/stage4_assembled.vrm", "build/stage4_assembled.glb", scene);
}
