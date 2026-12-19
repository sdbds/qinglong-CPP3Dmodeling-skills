#pragma once
#ifndef AVATAR_SKELETON_TEMPLATE_HPP
#define AVATAR_SKELETON_TEMPLATE_HPP
// Reusable 54-Bone VRM 1.0 Humanoid & SpringBone Skeleton Builder (C++17).
//
// Auto-parses `config/anatomy.json` and `config/springbones.json` via bundled
// `third_party/json.hpp`, enforces VRM 1.0 uniform-scale and ancestor-chain
// invariants, and provides helpers to snap eye/hand/hair/garment bones cleanly.

#include "subdiv.hpp"
#include "third_party/json.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace avatar::skeleton_template {

struct HumanoidBoneDefault {
    const char* name;
    const char* parent; // "" for hips (attached to glTF root node 0)
    double xMm;
    double yMm;
    double zMm;
};

// Canonical 54 VRM 1.0 Humanoid bones in strict parent-before-child order.
// Reference height: 1.68 m standing (T-pose, +Y up, +Z forward, +X character left).
inline constexpr std::array<HumanoidBoneDefault, 54> kDefaultHumanoid54{{
    // Trunk & Head (8)
    {"hips",       "",           0.0,  900.0,   0.0},
    {"spine",      "hips",       0.0, 1005.0,   0.0},
    {"chest",      "spine",      0.0, 1135.0,   0.0},
    {"upperChest", "chest",      0.0, 1265.0,   0.0},
    {"neck",       "upperChest", 0.0, 1375.0,   0.0},
    {"head",       "neck",       0.0, 1440.0,   5.0},
    {"leftEye",    "head",      31.5, 1522.0,  76.0},
    {"rightEye",   "head",     -31.5, 1522.0,  76.0},

    // Left Arm (4)
    {"leftShoulder", "upperChest",  48.0, 1345.0, -4.0},
    {"leftUpperArm", "leftShoulder", 136.0, 1345.0, -8.0},
    {"leftLowerArm", "leftUpperArm", 386.0, 1345.0, -8.0},
    {"leftHand",     "leftLowerArm", 616.0, 1345.0, -4.0},

    // Left Fingers (15)
    {"leftThumbMetacarpal",  "leftHand",             634.0, 1336.0,  16.0},
    {"leftThumbProximal",    "leftThumbMetacarpal",  662.0, 1330.0,  34.0},
    {"leftThumbDistal",      "leftThumbProximal",    686.0, 1326.0,  46.0},
    {"leftIndexProximal",    "leftHand",             688.0, 1345.0,  18.0},
    {"leftIndexIntermediate","leftIndexProximal",    718.0, 1345.0,  19.0},
    {"leftIndexDistal",      "leftIndexIntermediate",740.0, 1345.0,  19.0},
    {"leftMiddleProximal",   "leftHand",             692.0, 1346.0,   4.0},
    {"leftMiddleIntermediate","leftMiddleProximal",  725.0, 1346.0,   4.0},
    {"leftMiddleDistal",     "leftMiddleIntermediate",749.0,1346.0,   4.0},
    {"leftRingProximal",     "leftHand",             688.0, 1345.0, -10.0},
    {"leftRingIntermediate", "leftRingProximal",     719.0, 1345.0, -10.0},
    {"leftRingDistal",       "leftRingIntermediate", 741.0, 1345.0, -10.0},
    {"leftLittleProximal",   "leftHand",             682.0, 1343.0, -23.0},
    {"leftLittleIntermediate","leftLittleProximal",  705.0, 1343.0, -23.0},
    {"leftLittleDistal",     "leftLittleIntermediate",723.0,1343.0, -23.0},

    // Right Arm (4)
    {"rightShoulder", "upperChest",  -48.0, 1345.0, -4.0},
    {"rightUpperArm", "rightShoulder",-136.0, 1345.0, -8.0},
    {"rightLowerArm", "rightUpperArm",-386.0, 1345.0, -8.0},
    {"rightHand",     "rightLowerArm",-616.0, 1345.0, -4.0},

    // Right Fingers (15)
    {"rightThumbMetacarpal",  "rightHand",              -634.0, 1336.0,  16.0},
    {"rightThumbProximal",    "rightThumbMetacarpal",   -662.0, 1330.0,  34.0},
    {"rightThumbDistal",      "rightThumbProximal",     -686.0, 1326.0,  46.0},
    {"rightIndexProximal",    "rightHand",              -688.0, 1345.0,  18.0},
    {"rightIndexIntermediate","rightIndexProximal",     -718.0, 1345.0,  19.0},
    {"rightIndexDistal",      "rightIndexIntermediate", -740.0, 1345.0,  19.0},
    {"rightMiddleProximal",   "rightHand",              -692.0, 1346.0,   4.0},
    {"rightMiddleIntermediate","rightMiddleProximal",   -725.0, 1346.0,   4.0},
    {"rightMiddleDistal",     "rightMiddleIntermediate",-749.0, 1346.0,   4.0},
    {"rightRingProximal",     "rightHand",              -688.0, 1345.0, -10.0},
    {"rightRingIntermediate", "rightRingProximal",      -719.0, 1345.0, -10.0},
    {"rightRingDistal",       "rightRingIntermediate",  -741.0, 1345.0, -10.0},
    {"rightLittleProximal",   "rightHand",              -682.0, 1343.0, -23.0},
    {"rightLittleIntermediate","rightLittleProximal",   -705.0, 1343.0, -23.0},
    {"rightLittleDistal",     "rightLittleIntermediate",-723.0, 1343.0, -23.0},

    // Left Leg & Foot (4)
    {"leftUpperLeg", "hips",         86.0, 865.0,  0.0},
    {"leftLowerLeg", "leftUpperLeg", 86.0, 465.0, -4.0},
    {"leftFoot",     "leftLowerLeg", 86.0,  78.0,-18.0},
    {"leftToes",     "leftFoot",     86.0,  22.0, 96.0},

    // Right Leg & Foot (4)
    {"rightUpperLeg", "hips",         -86.0, 865.0,  0.0},
    {"rightLowerLeg", "rightUpperLeg",-86.0, 465.0, -4.0},
    {"rightFoot",     "rightLowerLeg",-86.0,  78.0,-18.0},
    {"rightToes",     "rightFoot",    -86.0,  22.0, 96.0},
}};

struct JointNode {
    string name;
    int    parentIndex = -1; // -1 means direct child of glTF root node (Node 0)
    V      worldPosMm{};     // Bind-pose world position in mm (+Y up, +Z forward)
    bool   isHumanoid = false;
    string humanoidName{};   // VRM 1.0 humanoid bone key if isHumanoid == true
};

enum class ColliderShape : int {
    Sphere  = 0,
    Capsule = 1,
    Plane   = 2, // Uses VRMC_springBone_extended_collider
};

struct SpringCollider {
    string        name;
    int           jointIndex = 0; // Joint index in SkeletonPack::joints
    ColliderShape shape = ColliderShape::Sphere;
    V             offsetM{0.0, 0.0, 0.0};
    V             tailM{0.0, 0.10, 0.0};   // For Capsule
    V             normal{0.0, 0.0, 1.0};   // For extended Plane
    double        radiusM = 0.08;
};

struct SpringColliderGroup {
    string      name;
    vector<int> colliderIndices;
};

struct SpringJointSpec {
    int    jointIndex   = -1;
    double hitRadiusM   = 0.015;
    double stiffness    = 1.1;
    double gravityPower = 0.25;
    V      gravityDir{0.0, -1.0, 0.0};
    double dragForce    = 0.45;
};

struct SpringChainSpec {
    string                  name;
    int                     centerJointIndex = -1; // -1 = omitted; otherwise strict ancestor (or joints[0])
    vector<SpringJointSpec> joints;                // Strict ancestor chain ending in tail dummy
    vector<int>             colliderGroupIndices;
};

struct SkeletonPack {
    double standingHeightM = 1.68;
    double headHeightM     = 0.220;
    double soleThicknessM  = 0.0;
    double bareFootSoleYM  = 0.0;
    double heelPitchDeg    = 0.0;

    vector<JointNode>              joints;
    std::unordered_map<string,int> nameToJoint;
    std::unordered_map<string,int> humanoidToJoint;

    vector<SpringCollider>         colliders;
    vector<SpringColliderGroup>    colliderGroups;
    vector<SpringChainSpec>        springs;
    bool                           usesExtendedCollider = false;

    int findJoint(const string& name) const {
        auto it = nameToJoint.find(name);
        if (it != nameToJoint.end()) return it->second;
        auto hit = humanoidToJoint.find(name);
        if (hit != humanoidToJoint.end()) return hit->second;
        return -1;
    }

    int addJoint(const string& name, const string& parentName, V worldPosMm,
                 bool isHumanoid = false, const string& humanoidKey = "") {
        if (name.empty()) {
            throw std::runtime_error("skeleton_template::addJoint: joint name must not be empty");
        }
        const string resolvedHumanoidKey = isHumanoid ? (humanoidKey.empty() ? name : humanoidKey) : string{};
        auto bindHumanoid = [&](int targetIdx) {
            if (!isHumanoid) return;
            if (!resolvedHumanoidKey.empty()) {
                auto prevIt = humanoidToJoint.find(resolvedHumanoidKey);
                if (prevIt != humanoidToJoint.end() && prevIt->second != targetIdx) {
                    const int oldIdx = prevIt->second;
                    if (oldIdx >= 0 && oldIdx < int(joints.size())) {
                        joints[size_t(oldIdx)].isHumanoid = false;
                        joints[size_t(oldIdx)].humanoidName.clear();
                    }
                }
            }
            if (joints[size_t(targetIdx)].isHumanoid &&
                !joints[size_t(targetIdx)].humanoidName.empty() &&
                joints[size_t(targetIdx)].humanoidName != resolvedHumanoidKey) {
                auto oldKeyIt = humanoidToJoint.find(joints[size_t(targetIdx)].humanoidName);
                if (oldKeyIt != humanoidToJoint.end() && oldKeyIt->second == targetIdx) {
                    humanoidToJoint.erase(oldKeyIt);
                }
            }
            joints[size_t(targetIdx)].isHumanoid = true;
            joints[size_t(targetIdx)].humanoidName = resolvedHumanoidKey;
            if (!resolvedHumanoidKey.empty()) {
                humanoidToJoint[resolvedHumanoidKey] = targetIdx;
            }
        };

        auto existIt = nameToJoint.find(name);
        const int existing = (existIt != nameToJoint.end()) ? existIt->second : -1;
        if (existing >= 0) {
            if (!parentName.empty()) {
                int reqParent = findJoint(parentName);
                if (reqParent < 0) {
                    throw std::runtime_error("skeleton_template::addJoint: unknown parent '" + parentName +
                                             "' for existing joint '" + name + "'");
                }
                if (joints[size_t(existing)].parentIndex != reqParent) {
                    throw std::runtime_error("skeleton_template::addJoint: parent conflict for existing joint '" +
                                             name + "' (requested parent '" + parentName + "')");
                }
            }
            joints[size_t(existing)].worldPosMm = worldPosMm;
            bindHumanoid(existing);
            return existing;
        }
        int pIdx = parentName.empty() ? -1 : findJoint(parentName);
        if (!parentName.empty() && pIdx < 0) {
            throw std::runtime_error("skeleton_template::addJoint: unknown parent '" + parentName + "' for '" + name + "'");
        }
        JointNode jn;
        jn.name = name;
        jn.parentIndex = pIdx;
        jn.worldPosMm = worldPosMm;
        jn.isHumanoid = false;
        int idx = int(joints.size());
        joints.push_back(jn);
        nameToJoint[name] = idx;
        bindHumanoid(idx);
        return idx;
    }

    bool isStrictAncestor(int ancIdx, int descIdx) const {
        const int nJ = int(joints.size());
        if (ancIdx < 0 || descIdx < 0 || ancIdx >= nJ || descIdx >= nJ || ancIdx == descIdx) return false;
        int cur = joints[size_t(descIdx)].parentIndex;
        int guard = 0;
        while (cur >= 0 && cur < nJ && guard++ < nJ + 2) {
            if (cur == ancIdx) return true;
            cur = joints[size_t(cur)].parentIndex;
        }
        return false;
    }

    int addCollider(const string& name, const string& jointName, ColliderShape shape,
                    V offsetM, double radiusM, V tailOrNormal = {0.0, 0.10, 0.0}) {
        int jIdx = findJoint(jointName);
        if (jIdx < 0) {
            throw std::runtime_error("skeleton_template::addCollider: unknown joint '" + jointName + "'");
        }
        SpringCollider c;
        c.name = name;
        c.jointIndex = jIdx;
        c.shape = shape;
        c.offsetM = offsetM;
        c.radiusM = (std::max)(0.001, radiusM);
        if (shape == ColliderShape::Capsule) {
            c.tailM = tailOrNormal;
        } else if (shape == ColliderShape::Plane) {
            V n = unit(tailOrNormal);
            c.normal = (mag2(n) > 1e-8) ? n : V{0.0, 0.0, 1.0};
            usesExtendedCollider = true;
        }
        int idx = int(colliders.size());
        colliders.push_back(c);
        return idx;
    }

    int addColliderGroup(const string& name, const vector<int>& colIndices) {
        SpringColliderGroup g;
        g.name = name;
        g.colliderIndices = colIndices;
        int idx = int(colliderGroups.size());
        colliderGroups.push_back(g);
        return idx;
    }

    // Build a valid VRM 1.0 ancestor-ordered spring chain ending with an unrotated tail dummy joint.
    int addSpringChain(const string& chainName, const string& parentBoneName,
                       const string& centerBoneName, const vector<V>& worldPtsMm,
                       const vector<int>& colliderGroupIdxList,
                       double stiffness = 1.1, double dragForce = 0.45,
                       double gravityPower = 0.25, double hitRadiusM = 0.015,
                       double tailDummyExtendMm = 18.0, V gravityDir = {0.0, -1.0, 0.0}) {
        if (worldPtsMm.size() < 2) {
            throw std::runtime_error("skeleton_template::addSpringChain '" + chainName + "' requires >= 2 world points");
        }
        int parentIdx = findJoint(parentBoneName);
        if (parentIdx < 0) {
            throw std::runtime_error("skeleton_template::addSpringChain: unknown parent '" + parentBoneName + "'");
        }
        V gDir = unit(gravityDir);
        if (mag2(gDir) < 1e-8) gDir = {0.0, -1.0, 0.0};

        SpringChainSpec chain;
        chain.name = chainName;
        chain.colliderGroupIndices = colliderGroupIdxList;

        const double safeStiff    = (std::isfinite(stiffness))    ? (std::max)(0.0, stiffness)    : 1.1;
        const double safeDrag     = (std::isfinite(dragForce))    ? std::clamp(dragForce, 0.0, 1.0) : 0.45;
        const double safeGravPow  = (std::isfinite(gravityPower)) ? (std::max)(0.0, gravityPower) : 0.25;
        const double safeHitRad   = (std::isfinite(hitRadiusM))   ? (std::max)(0.002, hitRadiusM) : 0.015;
        const double safeTailExt  = (std::isfinite(tailDummyExtendMm)) ? (std::max)(5.0, tailDummyExtendMm) : 18.0;

        string prevName = parentBoneName;
        for (size_t i = 0; i < worldPtsMm.size(); ++i) {
            string jName = chainName + "_" + (i + 1 < 10 ? "0" : "") + std::to_string(i + 1);
            int jIdx = addJoint(jName, prevName, worldPtsMm[i]);
            prevName = jName;
            SpringJointSpec sj;
            sj.jointIndex = jIdx;
            sj.hitRadiusM = safeHitRad;
            sj.stiffness = safeStiff;
            sj.dragForce = safeDrag;
            sj.gravityPower = safeGravPow;
            sj.gravityDir = gDir;
            chain.joints.push_back(sj);
        }
        // Append unrotated tail dummy node along tangent
        V lastPt = worldPtsMm.back();
        V prevPt = worldPtsMm[worldPtsMm.size() - 2];
        V tang = unit(lastPt - prevPt);
        if (mag2(tang) < 1e-8) tang = {0.0, -1.0, 0.0};
        V dummyPt = lastPt + tang * safeTailExt;
        int dummyIdx = addJoint(chainName + "_TipDummy", prevName, dummyPt);
        SpringJointSpec dummySpec;
        dummySpec.jointIndex = dummyIdx;
        dummySpec.hitRadiusM = (std::max)(0.002, safeHitRad * 0.85);
        dummySpec.stiffness = safeStiff;
        dummySpec.dragForce = safeDrag;
        dummySpec.gravityPower = safeGravPow;
        dummySpec.gravityDir = gDir;
        chain.joints.push_back(dummySpec);

        if (!centerBoneName.empty()) {
            int cIdx = findJoint(centerBoneName);
            if (cIdx >= 0 && (cIdx == chain.joints[0].jointIndex || isStrictAncestor(cIdx, chain.joints[0].jointIndex))) {
                chain.centerJointIndex = cIdx;
            }
        }
        int idx = int(springs.size());
        springs.push_back(std::move(chain));
        return idx;
    }

    void validateVrm1Invariants(bool requireEyeBones = true) const {
        const int nJ = int(joints.size());
        auto isFiniteV = [](V v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        };

        // 1. Validate non-empty unique joint names, finite positions, parentIndex bounds, and full hierarchy acyclicity
        std::unordered_set<string> seenJointNames;
        seenJointNames.reserve(joints.size());
        for (int i = 0; i < nJ; ++i) {
            const auto& j = joints[size_t(i)];
            if (j.name.empty()) {
                throw std::runtime_error("SkeletonPack joint at index " + std::to_string(i) + " has empty name");
            }
            if (!seenJointNames.insert(j.name).second) {
                throw std::runtime_error("SkeletonPack duplicate joint name: " + j.name);
            }
            if (!isFiniteV(j.worldPosMm)) {
                throw std::runtime_error("SkeletonPack non-finite world position on joint: " + j.name);
            }
            if (j.parentIndex < -1 || j.parentIndex >= nJ) {
                throw std::runtime_error("SkeletonPack out-of-range parentIndex on joint: " + j.name);
            }
            int cur = j.parentIndex;
            int steps = 0;
            while (cur >= 0) {
                if (cur >= nJ) {
                    throw std::runtime_error("SkeletonPack out-of-range ancestor parentIndex from joint: " + j.name);
                }
                if (cur == i || ++steps >= nJ) {
                    throw std::runtime_error("SkeletonPack parent cycle detected involving joint: " + j.name);
                }
                cur = joints[size_t(cur)].parentIndex;
            }
        }

        // 2. Validate ALL keys in humanoidToJoint (valid VRM 1.0 names, bounds, unique nodes), required 54 (or 52 eyeless) bones, hips root, and ancestor chains
        std::unordered_set<string> validHumanoidNames;
        validHumanoidNames.reserve(56);
        for (const auto& def : kDefaultHumanoid54) {
            validHumanoidNames.insert(def.name);
        }
        validHumanoidNames.insert("jaw");

        std::unordered_set<int> usedHumanoidNodes;
        usedHumanoidNodes.reserve(humanoidToJoint.size());
        for (const auto& kv : humanoidToJoint) {
            if (validHumanoidNames.find(kv.first) == validHumanoidNames.end()) {
                throw std::runtime_error("SkeletonPack invalid VRM 1.0 humanoid bone key: '" + kv.first + "'");
            }
            if (kv.second < 0 || kv.second >= nJ) {
                throw std::runtime_error("SkeletonPack humanoidToJoint '" + kv.first + "' has out-of-range joint index");
            }
            if (!usedHumanoidNodes.insert(kv.second).second) {
                throw std::runtime_error("SkeletonPack duplicate node for humanoid bone: '" + kv.first + "'");
            }
        }
        const size_t minHumanoidCount = requireEyeBones ? 54u : 52u;
        if (humanoidToJoint.size() < minHumanoidCount) {
            throw std::runtime_error("SkeletonPack missing humanoid bones (" +
                                     std::to_string(humanoidToJoint.size()) + "/" +
                                     std::to_string(minHumanoidCount) + ")");
        }
        auto isOptionalEye = [&](const char* boneName) -> bool {
            if (requireEyeBones) return false;
            return (string(boneName) == "leftEye" || string(boneName) == "rightEye");
        };
        for (const auto& def : kDefaultHumanoid54) {
            if (isOptionalEye(def.name)) continue;
            auto it = humanoidToJoint.find(def.name);
            if (it == humanoidToJoint.end() || it->second < 0 || it->second >= nJ) {
                throw std::runtime_error(string("SkeletonPack missing required humanoid bone: ") + def.name);
            }
        }
        const int hipsIdx = humanoidToJoint.at("hips");
        if (joints[size_t(hipsIdx)].parentIndex != -1) {
            throw std::runtime_error("SkeletonPack humanoid root 'hips' must have parentIndex == -1");
        }
        // Canonical VRM 1.0 humanoid parent-ancestor chain invariants
        for (const auto& def : kDefaultHumanoid54) {
            if (def.parent[0] == '\0') continue;
            auto descIt = humanoidToJoint.find(def.name);
            if (descIt == humanoidToJoint.end()) {
                if (isOptionalEye(def.name)) continue;
                throw std::runtime_error(string("SkeletonPack missing required humanoid bone: ") + def.name);
            }
            const int ancIdx  = humanoidToJoint.at(def.parent);
            const int descIdx = descIt->second;
            if (!isStrictAncestor(ancIdx, descIdx)) {
                throw std::runtime_error(string("SkeletonPack humanoid bone '") + def.name +
                                         "' must be a strict descendant of '" + def.parent + "'");
            }
        }
        auto jawIt = humanoidToJoint.find("jaw");
        if (jawIt != humanoidToJoint.end()) {
            const int headIdx = humanoidToJoint.at("head");
            if (!isStrictAncestor(headIdx, jawIt->second)) {
                throw std::runtime_error("SkeletonPack optional humanoid bone 'jaw' must be a strict descendant of 'head'");
            }
        }

        // 3. Validate SpringBone colliders & colliderGroups
        const int nCols = int(colliders.size());
        for (size_t ci = 0; ci < colliders.size(); ++ci) {
            const auto& c = colliders[ci];
            if (c.jointIndex < 0 || c.jointIndex >= nJ) {
                throw std::runtime_error("SpringCollider '" + c.name + "' has out-of-range jointIndex");
            }
            if (!isFiniteV(c.offsetM) || !isFiniteV(c.tailM)) {
                throw std::runtime_error("SpringCollider '" + c.name + "' has non-finite offset or tail");
            }
            if (!std::isfinite(c.radiusM) || c.radiusM < 0.0) {
                throw std::runtime_error("SpringCollider '" + c.name + "' has invalid radiusM");
            }
            if (c.shape == ColliderShape::Plane) {
                if (!usesExtendedCollider) {
                    throw std::runtime_error("SpringCollider '" + c.name + "' (Plane) requires usesExtendedCollider == true");
                }
                if (!isFiniteV(c.normal) || mag2(c.normal) <= 1e-8) {
                    throw std::runtime_error("SpringCollider '" + c.name + "' (Plane) requires non-zero finite normal");
                }
            }
        }
        const int nGrps = int(colliderGroups.size());
        for (const auto& g : colliderGroups) {
            for (int ci : g.colliderIndices) {
                if (ci < 0 || ci >= nCols) {
                    throw std::runtime_error("SpringColliderGroup '" + g.name + "' references out-of-range collider index");
                }
            }
        }

        // 4. Validate SpringBone chains (1:1 parity with VRMC_springBone-1.0 / vrm1.py)
        struct SpringJointRef {
            size_t chainIdx;
            size_t jointPos;
            int    jointIdx;
        };
        std::unordered_set<int> springOwnedAll;
        vector<SpringJointRef> allSpringJoints;
        for (size_t si = 0; si < springs.size(); ++si) {
            const auto& sp = springs[si];
            if (sp.joints.size() < 2) {
                throw std::runtime_error("Spring chain '" + sp.name + "' must have >= 2 joints (incl. tail dummy)");
            }
            std::unordered_set<int> seenInChain;
            for (size_t k = 0; k < sp.joints.size(); ++k) {
                const auto& sj = sp.joints[k];
                const int jIdx = sj.jointIndex;
                if (jIdx < 0 || jIdx >= nJ) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has invalid joint index at " + std::to_string(k));
                }
                if (!seenInChain.insert(jIdx).second) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' contains duplicate joint at index " + std::to_string(k));
                }
                if (!springOwnedAll.insert(jIdx).second) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' shares joint with another chain at index " + std::to_string(k));
                }
                allSpringJoints.push_back({si, k, jIdx});

                if (!std::isfinite(sj.stiffness) || sj.stiffness < 0.0) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has invalid stiffness at index " + std::to_string(k));
                }
                if (!std::isfinite(sj.dragForce) || sj.dragForce < 0.0 || sj.dragForce > 1.0) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has invalid dragForce at index " + std::to_string(k));
                }
                if (!std::isfinite(sj.hitRadiusM) || sj.hitRadiusM < 0.0) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has invalid hitRadiusM at index " + std::to_string(k));
                }
                if (!std::isfinite(sj.gravityPower) || sj.gravityPower < 0.0) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has invalid gravityPower at index " + std::to_string(k));
                }
                if (!isFiniteV(sj.gravityDir)) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has non-finite gravityDir at index " + std::to_string(k));
                }
                if (sj.gravityPower > 1e-6 && mag2(sj.gravityDir) <= 1e-8) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has zero-length gravityDir with gravityPower > 0 at index " + std::to_string(k));
                }
            }
            for (size_t k = 0; k + 1 < sp.joints.size(); ++k) {
                const int j0 = sp.joints[k].jointIndex;
                const int j1 = sp.joints[k + 1].jointIndex;
                if (!isStrictAncestor(j0, j1)) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' violates strict ancestor order at index " + std::to_string(k));
                }
                if (mag2(joints[size_t(j1)].worldPosMm - joints[size_t(j0)].worldPosMm) <= 1e-6) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' has zero-length segment (degenerate boneAxis) at index " + std::to_string(k));
                }
            }
            for (int gi : sp.colliderGroupIndices) {
                if (gi < 0 || gi >= nGrps) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' references out-of-range colliderGroup index");
                }
            }
            if (sp.centerJointIndex < -1 || sp.centerJointIndex >= nJ) {
                throw std::runtime_error("Spring chain '" + sp.name + "' has out-of-range centerJointIndex");
            }
        }
        // Second pass: validate centerJointIndex is j0 or strict ancestor AND not a joint or descendant of any spring chain
        for (size_t si = 0; si < springs.size(); ++si) {
            const auto& sp = springs[si];
            if (sp.centerJointIndex < 0) continue;
            const int cIdx = sp.centerJointIndex;
            const int j0 = sp.joints[0].jointIndex;
            if (cIdx != j0 && !isStrictAncestor(cIdx, j0)) {
                throw std::runtime_error("Spring chain '" + sp.name + "' center must be joints[0] or a strict ancestor");
            }
            for (const auto& ref : allSpringJoints) {
                if (ref.chainIdx == si && ref.jointPos == 0 && ref.jointIdx == cIdx) continue;
                if (cIdx == ref.jointIdx || isStrictAncestor(ref.jointIdx, cIdx)) {
                    throw std::runtime_error("Spring chain '" + sp.name + "' center cannot be a joint or descendant of any spring chain");
                }
            }
        }
    }
};

namespace detail {

inline string toLowerAscii(const string& str) {
    string out = str;
    for (char& ch : out) {
        ch = char(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

inline vector<string> tokenizeIdentifier(const string& raw) {
    vector<string> tokens;
    string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            tokens.push_back(cur);
            cur.clear();
        }
    };
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        if (std::isalpha(c)) {
            if (!cur.empty()) {
                const unsigned char prev = static_cast<unsigned char>(raw[i - 1]);
                if (std::isdigit(prev)) {
                    flush();
                } else if (std::isupper(c)) {
                    const bool prevLower = (std::islower(prev) != 0);
                    const bool nextLower = (i + 1 < n) && (std::islower(static_cast<unsigned char>(raw[i + 1])) != 0);
                    if (prevLower || (std::isupper(prev) && nextLower)) {
                        flush();
                    }
                }
            }
            cur.push_back(char(std::tolower(c)));
        } else if (std::isdigit(c)) {
            if (!cur.empty() && !std::isdigit(static_cast<unsigned char>(raw[i - 1]))) {
                flush();
            }
            cur.push_back(char(c));
        } else {
            flush();
        }
    }
    flush();
    return tokens;
}

inline double jsonDoubleOr(const nlohmann::json& obj, const char* key, double fallback) {
    if (!obj.is_object() || !obj.contains(key)) return fallback;
    const auto& v = obj[key];
    if (!v.is_number()) return fallback;
    const double d = v.get<double>();
    return std::isfinite(d) ? d : fallback;
}

inline string jsonStringOr(const nlohmann::json& obj, const char* key, const string& fallback = "") {
    if (!obj.is_object() || !obj.contains(key)) return fallback;
    const auto& v = obj[key];
    return v.is_string() ? v.get<string>() : fallback;
}

inline V readFiniteVec3(const nlohmann::json& arr, V fallback, bool* okOut = nullptr) {
    if (!arr.is_array() || arr.size() < 3) {
        if (okOut) *okOut = false;
        return fallback;
    }
    if (!arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) {
        if (okOut) *okOut = false;
        return fallback;
    }
    const V out{arr[0].get<double>(), arr[1].get<double>(), arr[2].get<double>()};
    if (!std::isfinite(out.x) || !std::isfinite(out.y) || !std::isfinite(out.z)) {
        if (okOut) *okOut = false;
        return fallback;
    }
    if (okOut) *okOut = true;
    return out;
}

inline bool hasAnyToken(const vector<string>& toks, const std::initializer_list<const char*>& needles) {
    for (const auto& t : toks) {
        for (const char* nd : needles) {
            if (t == nd) return true;
        }
    }
    return false;
}

#ifdef _WIN32
inline std::wstring utf8ToWideStrict(const string& p) {
    std::wstring w;
    w.reserve(p.size());
    const size_t n = p.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = static_cast<unsigned char>(p[i]);
        uint32_t cp = 0;
        size_t extra = 0;
        if (c0 < 0x80u) {
            cp = c0;
            extra = 0;
        } else if ((c0 & 0xE0u) == 0xC0u) {
            cp = c0 & 0x1Fu;
            extra = 1;
        } else if ((c0 & 0xF0u) == 0xE0u) {
            cp = c0 & 0x0Fu;
            extra = 2;
        } else if ((c0 & 0xF8u) == 0xF0u) {
            cp = c0 & 0x07u;
            extra = 3;
        } else {
            throw std::runtime_error("skeleton_template: invalid UTF-8 path: " + p);
        }
        if (i + extra >= n) {
            throw std::runtime_error("skeleton_template: truncated UTF-8 path: " + p);
        }
        for (size_t k = 1; k <= extra; ++k) {
            const unsigned char ck = static_cast<unsigned char>(p[i + k]);
            if ((ck & 0xC0u) != 0x80u) {
                throw std::runtime_error("skeleton_template: invalid UTF-8 continuation in path: " + p);
            }
            cp = (cp << 6) | (ck & 0x3Fu);
        }
        if ((extra == 1 && cp < 0x80u) ||
            (extra == 2 && cp < 0x800u) ||
            (extra == 3 && cp < 0x10000u) ||
            (cp >= 0xD800u && cp <= 0xDFFFu) ||
            cp > 0x10FFFFu) {
            throw std::runtime_error("skeleton_template: invalid UTF-8 codepoint in path: " + p);
        }
        if (cp <= 0xFFFFu) {
            w.push_back(static_cast<wchar_t>(cp));
        } else {
            cp -= 0x10000u;
            w.push_back(static_cast<wchar_t>(0xD800u + (cp >> 10)));
            w.push_back(static_cast<wchar_t>(0xDC00u + (cp & 0x3FFu)));
        }
        i += 1 + extra;
    }
    return w;
}

inline std::wstring applyWinLongPathPrefix(std::wstring w) {
    for (wchar_t& ch : w) {
        if (ch == L'/') ch = L'\\';
    }
    if (w.compare(0, 4, L"\\\\?\\") != 0 && w.compare(0, 4, L"\\\\.\\") != 0) {
        const bool isDriveAbs = (w.size() >= 3 &&
                                 ((w[0] >= L'A' && w[0] <= L'Z') || (w[0] >= L'a' && w[0] <= L'z')) &&
                                 w[1] == L':' && w[2] == L'\\');
        const bool isUncAbs = (w.size() >= 2 && w[0] == L'\\' && w[1] == L'\\');
        if (!isDriveAbs && !isUncAbs) {
            std::error_code ec;
            const std::filesystem::path absP = std::filesystem::absolute(std::filesystem::path(w), ec);
            if (!ec) {
                w = absP.lexically_normal().wstring();
                for (wchar_t& ch : w) {
                    if (ch == L'/') ch = L'\\';
                }
            }
        } else if (w.find(L"\\..") != std::wstring::npos || w.find(L"\\.") != std::wstring::npos) {
            w = std::filesystem::path(w).lexically_normal().wstring();
            for (wchar_t& ch : w) {
                if (ch == L'/') ch = L'\\';
            }
        }
        if (w.size() >= 220) {
            if (w.size() >= 2 && w[0] == L'\\' && w[1] == L'\\') {
                w = L"\\\\?\\UNC\\" + w.substr(2);
            } else if (w.size() >= 3 && w[1] == L':' && w[2] == L'\\') {
                w = L"\\\\?\\" + w;
            }
        }
    }
    return w;
}
#endif

inline std::filesystem::path toFsPath(const string& p) {
    if (p.empty()) {
        throw std::invalid_argument("skeleton_template: empty path");
    }
    if (p.find('\0') != string::npos) {
        throw std::invalid_argument("skeleton_template: path contains embedded NUL byte");
    }
#ifdef _WIN32
    return std::filesystem::path(applyWinLongPathPrefix(utf8ToWideStrict(p)));
#else
    return std::filesystem::path(p);
#endif
}

inline nlohmann::json readJsonObjectFile(const string& path, const char* callerName) {
    std::ifstream ifs(toFsPath(path), std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error(string(callerName) + ": cannot open " + path);
    }
    string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (ifs.bad()) {
        throw std::runtime_error(string(callerName) + ": failed reading " + path);
    }
    // Strip UTF-8 BOM (EF BB BF) if present
    if (content.size() >= 3 &&
        static_cast<unsigned char>(content[0]) == 0xEFu &&
        static_cast<unsigned char>(content[1]) == 0xBBu &&
        static_cast<unsigned char>(content[2]) == 0xBFu) {
        content.erase(0, 3);
    }
    nlohmann::json j;
    try {
        j = nlohmann::json::parse(content);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::runtime_error(string(callerName) + ": JSON parse error in '" + path + "': " + e.what());
    }
    if (!j.is_object()) {
        throw std::runtime_error(string(callerName) + ": root JSON must be an object in '" + path + "'");
    }
    return j;
}

} // namespace detail

inline SkeletonPack makeDefaultSkeleton(double standingHeightM = 1.68, double headHeightM = 0.220) {
    SkeletonPack skel;
    skel.standingHeightM = (standingHeightM > 0.2 && std::isfinite(standingHeightM)) ? standingHeightM : 1.68;
    const double rawHeadHeightM = (headHeightM > 0.01 && std::isfinite(headHeightM)) ? headHeightM : 0.220;
    const double s = skel.standingHeightM / 1.68;
    const double defaultHeadFrac = 0.220 / 1.68;
    const double headFrac = std::clamp(rawHeadHeightM / (std::max)(0.1, skel.standingHeightM), 0.08, 0.40);
    skel.headHeightM = headFrac * skel.standingHeightM;
    const bool adjustHead = std::abs(headFrac - defaultHeadFrac) > 1e-4;
    const double bodyScaleY = adjustHead ? (s * ((1.0 - headFrac) / (1.0 - defaultHeadFrac))) : s;

    for (const auto& d : kDefaultHumanoid54) {
        skel.addJoint(d.name, d.parent, V{d.xMm * s, d.yMm * bodyScaleY, d.zMm * s}, true, d.name);
    }

    if (adjustHead) {
        const double crownY = skel.standingHeightM * 1000.0;
        const double headHeightMm = headFrac * crownY;
        const double sh = (std::max)(0.1, skel.headHeightM / 0.220);
        const double tChibi = std::clamp((headFrac - defaultHeadFrac) / (0.28 - defaultHeadFrac), 0.0, 1.0);
        const double headDropK = 1.090909 + (0.85 - 1.090909) * tChibi;
        const double neckDropK = 1.386364 + (1.08 - 1.386364) * tChibi;
        const double eyeDropK  = 0.718182 + (0.48 - 0.718182) * tChibi;

        const int ucIdx   = skel.findJoint("upperChest");
        const int neckIdx = skel.findJoint("neck");
        const int headIdx = skel.findJoint("head");
        const int lEyeIdx = skel.findJoint("leftEye");
        const int rEyeIdx = skel.findJoint("rightEye");

        const double upperChestY = (ucIdx >= 0) ? skel.joints[size_t(ucIdx)].worldPosMm.y : (1265.0 * bodyScaleY);
        const double colHeadTopOffsetMm = (0.065 + 0.092) * sh * 1000.0;
        double headY = crownY - (std::max)(headDropK * headHeightMm, colHeadTopOffsetMm + 4.0 * s);
        headY = (std::max)(upperChestY + 24.0 * bodyScaleY, (std::min)(headY, crownY - colHeadTopOffsetMm));
        double neckY = crownY - neckDropK * headHeightMm;
        neckY = (std::max)(upperChestY + 12.0 * bodyScaleY, (std::min)(neckY, headY - 12.0 * bodyScaleY));
        double eyeY = crownY - eyeDropK * headHeightMm;
        eyeY = (std::max)(headY + 12.0 * sh, (std::min)(eyeY, crownY - 12.0 * sh));

        if (neckIdx >= 0) skel.joints[size_t(neckIdx)].worldPosMm.y = neckY;
        if (headIdx >= 0) skel.joints[size_t(headIdx)].worldPosMm.y = headY;
        if (lEyeIdx >= 0) skel.joints[size_t(lEyeIdx)].worldPosMm.y = eyeY;
        if (rEyeIdx >= 0) skel.joints[size_t(rEyeIdx)].worldPosMm.y = eyeY;
    }
    return skel;
}

inline void addDefaultBodyColliders(SkeletonPack& skel) {
    const double safeStandM = (skel.standingHeightM > 0.2 && std::isfinite(skel.standingHeightM)) ? skel.standingHeightM : 1.68;
    const double rawHeadM   = (skel.headHeightM > 0.01 && std::isfinite(skel.headHeightM)) ? skel.headHeightM : 0.220;
    const double clampedHeadM = std::clamp(rawHeadM / (std::max)(0.1, safeStandM), 0.08, 0.40) * safeStandM;
    const double s  = safeStandM / 1.68;
    const double sh = (std::max)(0.1, clampedHeadM / 0.220);
    auto dynamicTail = [&](const char* parentName, const char* childName, V fallbackM) -> V {
        const int pIdx = skel.findJoint(parentName);
        const int cIdx = skel.findJoint(childName);
        if (pIdx >= 0 && cIdx >= 0) {
            const V diffM = (skel.joints[size_t(cIdx)].worldPosMm - skel.joints[size_t(pIdx)].worldPosMm) * 0.001;
            if (std::isfinite(diffM.x) && std::isfinite(diffM.y) && std::isfinite(diffM.z) && mag2(diffM) > 1e-6) {
                return diffM * 0.90;
            }
        }
        return fallbackM;
    };

    const V neckTail = dynamicTail("neck", "head", {0.0, 0.065 * s, 0.0});
    const V chestTail = dynamicTail("chest", "upperChest", {0.0, 0.140 * s, 0.0});
    const V armLTail = dynamicTail("leftUpperArm", "leftLowerArm", {0.220 * s, 0.0, 0.0});
    const V armRTail = dynamicTail("rightUpperArm", "rightLowerArm", {-0.220 * s, 0.0, 0.0});
    const V legLTail = dynamicTail("leftUpperLeg", "leftLowerLeg", {0.0, -0.360 * s, 0.0});
    const V legRTail = dynamicTail("rightUpperLeg", "rightLowerLeg", {0.0, -0.360 * s, 0.0});

    int cHead  = skel.addCollider("Col_Head",     "head",          ColliderShape::Sphere,  {0.0, 0.065 * sh, -0.008 * sh}, 0.092 * sh);
    int cNeck  = skel.addCollider("Col_Neck",     "neck",          ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.042 * s, neckTail);
    int cChest = skel.addCollider("Col_Chest",    "chest",         ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.095 * s, chestTail);
    int cArmL  = skel.addCollider("Col_UpperArmL","leftUpperArm",  ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.044 * s, armLTail);
    int cArmR  = skel.addCollider("Col_UpperArmR","rightUpperArm", ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.044 * s, armRTail);
    int cHips  = skel.addCollider("Col_Hips",     "hips",          ColliderShape::Sphere,  {0.0, 0.0, 0.0},                0.105 * s);
    int cLegL  = skel.addCollider("Col_UpperLegL","leftUpperLeg",  ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.068 * s, legLTail);
    int cLegR  = skel.addCollider("Col_UpperLegR","rightUpperLeg", ColliderShape::Capsule, {0.0, 0.0, 0.0},                0.068 * s, legRTail);
    skel.addColliderGroup("HeadOnly", {cHead});
    skel.addColliderGroup("HeadBody", {cHead, cNeck, cChest, cArmL, cArmR});
    skel.addColliderGroup("PelvisLegs", {cHips, cLegL, cLegR});
}

inline void snapEyesFromHeadPack(SkeletonPack& skel, V leftEyeCenterMm, V rightEyeCenterMm) {
    int lIdx = skel.findJoint("leftEye");
    int rIdx = skel.findJoint("rightEye");
    if (lIdx >= 0) skel.joints[size_t(lIdx)].worldPosMm = leftEyeCenterMm;
    if (rIdx >= 0) skel.joints[size_t(rIdx)].worldPosMm = rightEyeCenterMm;
}

inline SkeletonPack loadFromAnatomyJson(const string& anatomyJsonPath) {
    const nlohmann::json j = detail::readJsonObjectFile(anatomyJsonPath, "skeleton_template::loadFromAnatomyJson");
    const double hM  = detail::jsonDoubleOr(j, "standing_height_m", 1.68);
    const double hhM = detail::jsonDoubleOr(j, "head_height_crown_to_chin_m", 0.220);
    SkeletonPack skel = makeDefaultSkeleton(hM, hhM);

    if (j.contains("grounding") && j["grounding"].is_object()) {
        const auto& g = j["grounding"];
        skel.soleThicknessM = detail::jsonDoubleOr(g, "sole_thickness_m", 0.0);
        skel.bareFootSoleYM = detail::jsonDoubleOr(g, "bare_foot_sole_y_m", skel.soleThicknessM);
        skel.heelPitchDeg   = detail::jsonDoubleOr(g, "heel_pitch_deg", 0.0);
    }
    if (j.contains("humanoid_joints_m") && j["humanoid_joints_m"].is_object()) {
        const auto& hj = j["humanoid_joints_m"];
        for (auto it = hj.begin(); it != hj.end(); ++it) {
            bool ok = false;
            const V posM = detail::readFiniteVec3(it.value(), V{}, &ok);
            if (!ok) continue;
            int idx = skel.findJoint(it.key());
            if (idx >= 0) {
                skel.joints[size_t(idx)].worldPosMm = posM * 1000.0;
            }
        }
    }
    return skel;
}

// Auto-parse `config/springbones.json` (canonical schema from references/config-schemas.md §4).
inline void applySpringBonesJson(SkeletonPack& skel, const string& springBonesJsonPath) {
    const nlohmann::json j = detail::readJsonObjectFile(springBonesJsonPath, "skeleton_template::applySpringBonesJson");

    const double s = (std::max)(0.1, skel.standingHeightM / 1.68);

    std::unordered_map<string, int> colNameToIdx;
    for (size_t i = 0; i < skel.colliders.size(); ++i) {
        if (!skel.colliders[i].name.empty()) colNameToIdx[skel.colliders[i].name] = int(i);
    }
    std::unordered_map<string, int> grpNameToIdx;
    for (size_t i = 0; i < skel.colliderGroups.size(); ++i) {
        if (!skel.colliderGroups[i].name.empty()) grpNameToIdx[skel.colliderGroups[i].name] = int(i);
    }

    if (j.contains("colliders") && j["colliders"].is_array()) {
        for (const auto& cj : j["colliders"]) {
            if (!cj.is_object()) continue;
            const string cname    = detail::jsonStringOr(cj, "name", "");
            const string nodeName = detail::jsonStringOr(cj, "node", "hips");
            const string rawShape = detail::jsonStringOr(cj, "shape", "sphere");
            const string shapeStr = detail::toLowerAscii(rawShape);
            ColliderShape sh = ColliderShape::Sphere;
            V tailOrNorm{0.0, 0.10, 0.0};
            if (shapeStr == "capsule") {
                sh = ColliderShape::Capsule;
                tailOrNorm = cj.contains("tail")
                                 ? detail::readFiniteVec3(cj["tail"], {0.0, 0.10, 0.0})
                                 : V{0.0, 0.10, 0.0};
            } else if (shapeStr == "plane") {
                sh = ColliderShape::Plane;
                tailOrNorm = cj.contains("normal")
                                 ? detail::readFiniteVec3(cj["normal"], {0.0, 0.0, 1.0})
                                 : V{0.0, 0.0, 1.0};
            } else if (shapeStr != "sphere" && !shapeStr.empty()) {
                throw std::runtime_error("skeleton_template::applySpringBonesJson: unknown collider shape '" + rawShape + "'");
            }
            const V off = cj.contains("offset")
                              ? detail::readFiniteVec3(cj["offset"], {0.0, 0.0, 0.0})
                              : V{0.0, 0.0, 0.0};
            const double rad = detail::jsonDoubleOr(cj, "radius", 0.08);
            const int jIdx = skel.findJoint(nodeName);
            if (jIdx < 0) {
                throw std::runtime_error("skeleton_template::applySpringBonesJson: unknown collider joint '" + nodeName + "'");
            }
            auto existingIt = (!cname.empty()) ? colNameToIdx.find(cname) : colNameToIdx.end();
            if (existingIt != colNameToIdx.end()) {
                SpringCollider& c = skel.colliders[size_t(existingIt->second)];
                c.name = cname;
                c.jointIndex = jIdx;
                c.shape = sh;
                c.offsetM = off;
                c.radiusM = (std::max)(0.001, rad);
                if (sh == ColliderShape::Capsule) {
                    c.tailM = tailOrNorm;
                } else if (sh == ColliderShape::Plane) {
                    const V n = unit(tailOrNorm);
                    c.normal = (mag2(n) > 1e-8) ? n : V{0.0, 0.0, 1.0};
                    skel.usesExtendedCollider = true;
                }
            } else {
                const int idx = skel.addCollider(cname, nodeName, sh, off, rad, tailOrNorm);
                if (!cname.empty()) colNameToIdx[cname] = idx;
            }
        }
    }

    if (j.contains("colliderGroups") && j["colliderGroups"].is_array()) {
        for (const auto& gj : j["colliderGroups"]) {
            if (!gj.is_object()) continue;
            const string gname = detail::jsonStringOr(gj, "name", "");
            vector<int> cList;
            if (gj.contains("colliders") && gj["colliders"].is_array()) {
                for (const auto& cn : gj["colliders"]) {
                    if (cn.is_string()) {
                        const string refName = cn.get<string>();
                        auto it = colNameToIdx.find(refName);
                        if (it == colNameToIdx.end()) {
                            throw std::runtime_error("skeleton_template::applySpringBonesJson: colliderGroup '" +
                                                     gname + "' references unknown collider '" + refName + "'");
                        }
                        cList.push_back(it->second);
                    } else if (cn.is_number_integer()) {
                        const int ci = cn.get<int>();
                        if (ci < 0 || ci >= int(skel.colliders.size())) {
                            throw std::runtime_error("skeleton_template::applySpringBonesJson: colliderGroup '" +
                                                     gname + "' references out-of-range collider index " + std::to_string(ci));
                        }
                        cList.push_back(ci);
                    }
                }
            }
            auto existingIt = (!gname.empty()) ? grpNameToIdx.find(gname) : grpNameToIdx.end();
            if (existingIt != grpNameToIdx.end()) {
                skel.colliderGroups[size_t(existingIt->second)].colliderIndices = std::move(cList);
            } else {
                const int gIdx = skel.addColliderGroup(gname, cList);
                if (!gname.empty()) grpNameToIdx[gname] = gIdx;
            }
        }
    }

    auto classifyChainIdentifier = [&](const string& raw) -> int {
        const auto toks = detail::tokenizeIdentifier(raw);
        if (toks.empty()) return 0;
        // 1. Check explicit body-anchored garment tokens FIRST -> non-hair (-1)
        //    (Excludes "dress"/"dresses" so "Head_Dress" routes to head, exempts "scarf"/"scarfs"/"scarves"
        //     when paired with "head" so "Head_Scarf" routes to head, and excludes "chain"/"chains".)
        if (detail::hasAnyToken(toks, {
                "skirt", "skirts", "cape", "capes", "cloak", "cloaks", "coat", "coats",
                "coattail", "coattails", "apron", "aprons", "sash", "sashes", "belt", "belts",
                "sleeve", "sleeves", "hem", "hems", "pleat", "pleats", "chest", "bust",
                "collar", "collars", "shawl", "shawls",
                "pouch", "pouches", "wing", "wings", "waist", "hip", "hips"})) {
            return -1;
        }
        if (detail::hasAnyToken(toks, {"scarf", "scarfs", "scarves"}) &&
            !detail::hasAnyToken(toks, {"head"})) {
            return -1;
        }
        // 2. Check explicit hair & head-accessory tokens -> hair/head (+1)
        if (detail::hasAnyToken(toks, {
                "hair", "head", "headdress", "headband", "headbands",
                "headscarf", "headscarfs", "headscarves",
                "hairpin", "hairpins", "hairclip", "hairclips",
                "bang", "bangs", "braid", "braids", "ahoge", "ahoges",
                "fringe", "fringes", "sidelock", "sidelocks", "hairlock", "hairlocks",
                "lock", "locks", "mane", "ponytail", "ponytails", "twintail", "twintails",
                "pigtail", "pigtails", "sidetail", "sidetails",
                "curl", "curls", "wisp", "wisps", "strand", "strands", "bun", "buns",
                "chignon", "tress", "tresses",
                "ear", "ears", "catear", "catears", "foxear", "foxears",
                "wolfear", "wolfears", "bunnyear", "bunnyears", "dogear", "dogears",
                "animalear", "animalears"})) {
            return 1;
        }
        // Compound hair tail check:
        // - twin/pony/pig + tail -> hair (+1)
        // - adjacent side + tail/tails (e.g. "Side_Tail_Ribbon", "SideTail_Ribbon") -> hair (+1) unconditionally
        // - non-adjacent side + tail -> hair (+1) ONLY when not paired with generic accessory/dress tokens
        if (detail::hasAnyToken(toks, {"tail", "tails"})) {
            if (detail::hasAnyToken(toks, {"twin", "pony", "pig"})) {
                return 1;
            }
            for (size_t i = 0; i + 1 < toks.size(); ++i) {
                if (toks[i] == "side" && (toks[i + 1] == "tail" || toks[i + 1] == "tails")) {
                    return 1;
                }
            }
            if (detail::hasAnyToken(toks, {"side"}) &&
                !detail::hasAnyToken(toks, {
                    "dress", "dresses", "ribbon", "ribbons", "bow", "bows",
                    "tie", "ties", "tassel", "tassels", "frill", "frills",
                    "lace", "laces", "strap", "straps", "cord", "cords",
                    "pendant", "pendants"})) {
                return 1;
            }
        }
        // 3. Check generic accessory/dress tokens -> non-hair (-1)
        if (detail::hasAnyToken(toks, {
                "dress", "dresses", "ribbon", "ribbons", "bow", "bows",
                "tie", "ties", "tassel", "tassels", "frill", "frills",
                "lace", "laces", "strap", "straps", "cord", "cords",
                "pendant", "pendants"})) {
            return -1;
        }
        return 0;
    };

    auto isHairChainName = [&](const string& chainName, const nlohmann::json& jArr) -> bool {
        int verdict = classifyChainIdentifier(chainName);
        if (verdict != 0) return verdict > 0;
        for (const auto& jItem : jArr) {
            if (!jItem.is_object()) continue;
            const string jName = detail::jsonStringOr(jItem, "node", "");
            if (jName.empty()) continue;
            verdict = classifyChainIdentifier(jName);
            if (verdict != 0) return verdict > 0;
        }
        return false;
    };

    auto isUpperBodyGarment = [&](const string& chainName, const nlohmann::json& jArr) -> bool {
        auto checkUpper = [](const string& raw) -> int {
            const auto toks = detail::tokenizeIdentifier(raw);
            if (toks.empty()) return 0;
            // 1. Explicit lower-body garment anchors -> hips (-1)
            if (detail::hasAnyToken(toks, {
                    "skirt", "skirts", "apron", "aprons", "belt", "belts",
                    "sash", "sashes", "dress", "dresses", "hem", "hems",
                    "pleat", "pleats", "waist", "hip", "hips"})) {
                return -1;
            }
            // 2. Explicit upper-body garment/accessory anchors -> upperChest (+1)
            //    (Evaluated BEFORE bare "tail"/"tails" so Scarf_Tail/Ribbon_Tail/Cape_Tail/CoatTail_L -> upperChest!)
            if (detail::hasAnyToken(toks, {
                    "cape", "capes", "cloak", "cloaks", "coat", "coats",
                    "coattail", "coattails", "collar", "collars",
                    "scarf", "scarfs", "scarves", "shawl", "shawls",
                    "sleeve", "sleeves", "chest", "bust", "wing", "wings",
                    "ribbon", "ribbons", "bow", "bows", "tie", "ties",
                    "pendant", "pendants"})) {
                return 1;
            }
            // 3. Bare "tail"/"tails" (e.g. Fox_Tail) -> hips (-1)
            if (detail::hasAnyToken(toks, {"tail", "tails"})) {
                return -1;
            }
            return 0;
        };
        int v = checkUpper(chainName);
        if (v != 0) return v > 0;
        for (const auto& jItem : jArr) {
            if (!jItem.is_object()) continue;
            const string jName = detail::jsonStringOr(jItem, "node", "");
            if (jName.empty()) continue;
            v = checkUpper(jName);
            if (v != 0) return v > 0;
        }
        return false;
    };

    if (j.contains("springs") && j["springs"].is_array()) {
        for (const auto& sj : j["springs"]) {
            if (!sj.is_object() || !sj.contains("joints") || !sj["joints"].is_array()) continue;
            const auto& jArr = sj["joints"];
            // P3-1: Count valid JSON object entries up front; skip malformed chains BEFORE creating or reparenting any joint.
            size_t validJointObjCount = 0;
            for (const auto& jItem : jArr) {
                if (jItem.is_object()) ++validJointObjCount;
            }
            if (validJointObjCount < 2) continue;

            SpringChainSpec sp;
            sp.name = detail::jsonStringOr(sj, "name", "");
            if (sp.name.empty()) {
                size_t idxNum = skel.springs.size();
                auto nameExists = [&](const string& cand) {
                    for (const auto& ex : skel.springs) {
                        if (ex.name == cand) return true;
                    }
                    return false;
                };
                string cand = "Spring_" + std::to_string(idxNum);
                while (nameExists(cand)) {
                    ++idxNum;
                    cand = "Spring_" + std::to_string(idxNum);
                }
                sp.name = cand;
            }
            int existingChainIdx = -1;
            std::unordered_set<int> otherSpringJoints;
            for (size_t si = 0; si < skel.springs.size(); ++si) {
                if (skel.springs[si].name == sp.name && existingChainIdx < 0) {
                    existingChainIdx = int(si);
                } else {
                    for (const auto& exJ : skel.springs[si].joints) {
                        otherSpringJoints.insert(exJ.jointIndex);
                    }
                }
            }
            const bool isReplacingChain = (existingChainIdx >= 0);

            const string centerName = detail::jsonStringOr(sj, "center", "");
            const string explicitParent = detail::jsonStringOr(sj, "parent", "");

            string defaultParent;
            if (!explicitParent.empty()) {
                defaultParent = explicitParent;
            } else if (isHairChainName(sp.name, jArr)) {
                if (skel.findJoint("head") >= 0) defaultParent = "head";
                else if (skel.findJoint("hips") >= 0) defaultParent = "hips";
                else defaultParent = "head";
            } else if (!centerName.empty() && skel.findJoint(centerName) >= 0) {
                defaultParent = centerName;
            } else if (isUpperBodyGarment(sp.name, jArr)) {
                if (skel.findJoint("upperChest") >= 0) defaultParent = "upperChest";
                else if (skel.findJoint("chest") >= 0) defaultParent = "chest";
                else if (skel.findJoint("hips") >= 0) defaultParent = "hips";
                else defaultParent = "upperChest";
            } else {
                // Non-hair fallback NEVER falls back to "head"
                defaultParent = "hips";
            }

            // The two unpositioned center guides in springbones.json follow the
            // default bangs and rear canopy, not the generic downward cloth offset.
            const bool front = sp.name == "Hair_Front_Center";
            const bool back = sp.name == "Hair_Back_Center";
            bool autoGuide = (front || back) && defaultParent == "head" && !isReplacingChain;
            if (autoGuide) {
                for (const auto& item : jArr) {
                    if (!item.is_object()) continue;
                    const string node = detail::jsonStringOr(item, "node", "");
                    if (node.empty() || skel.findJoint(node) >= 0 ||
                        item.contains("world_pos_m") || item.contains("offset_m")) {
                        autoGuide = false;
                        break;
                    }
                }
            }

            string prevName = defaultParent;
            for (size_t k = 0; k < jArr.size(); ++k) {
                const auto& jItem = jArr[k];
                if (!jItem.is_object()) continue;
                string jName = detail::jsonStringOr(jItem, "node", "");
                if (jName.empty()) {
                    jName = sp.name + "_" + (k + 1 < 10 ? "0" : "") + std::to_string(k + 1);
                }

                bool hasWorldPos = false;
                V worldPosM{};
                if (jItem.contains("world_pos_m")) {
                    worldPosM = detail::readFiniteVec3(jItem["world_pos_m"], V{}, &hasWorldPos);
                }
                bool hasOffset = false;
                V offsetM{};
                if (!hasWorldPos && jItem.contains("offset_m")) {
                    offsetM = detail::readFiniteVec3(jItem["offset_m"], V{}, &hasOffset);
                }

                int jIdx = skel.findJoint(jName);
                if (jIdx < 0) {
                    const int pIdx = skel.findJoint(prevName);
                    if (pIdx < 0) {
                        throw std::runtime_error("skeleton_template::applySpringBonesJson: unknown parent joint '" +
                                                 prevName + "' for spring joint '" + jName + "' in chain '" + sp.name + "'");
                    }
                    const V parentPos = skel.joints[size_t(pIdx)].worldPosMm;
                    V posMm = parentPos + V{0.0, -45.0 * s, -15.0 * s};
                    if (hasWorldPos) {
                        posMm = worldPosM * 1000.0;
                    } else if (hasOffset) {
                        posMm = parentPos + offsetM * 1000.0;
                    } else if (autoGuide) {
                        // Head-relative mm at a 220 mm head height. +Z is forward.
                        const V root = front ? V{0, 170, 100} : V{0, 160, -100};
                        const V tip  = front ? V{0,  90, 110} : V{0,-100, -140};
                        const double sh = (std::max)(0.1, skel.headHeightM / 0.220);
                        const V step = (tip - root) / double(validJointObjCount - 1);
                        posMm = parentPos + (sp.joints.empty() ? root : step) * sh;
                    }
                    jIdx = skel.addJoint(jName, prevName, posMm);
                } else {
                    // P1-3: When replacing an existing chain (more, fewer, or reordered joints),
                    // re-link non-humanoid joints belonging to this chain while guarding against cycles.
                    const int newParentIdx = skel.findJoint(prevName);
                    if (isReplacingChain && !skel.joints[size_t(jIdx)].isHumanoid &&
                        otherSpringJoints.count(jIdx) == 0 &&
                        newParentIdx >= 0 && newParentIdx != jIdx &&
                        !skel.isStrictAncestor(jIdx, newParentIdx)) {
                        skel.joints[size_t(jIdx)].parentIndex = newParentIdx;
                    }
                    // Update existing joint position cleanly when JSON provides updated coordinates
                    if (hasWorldPos) {
                        skel.joints[size_t(jIdx)].worldPosMm = worldPosM * 1000.0;
                    } else if (hasOffset) {
                        // P3-1: Compute offset_m relative to the joint's actual parentIndex (handles cases where
                        // parentIndex was not reassigned to newParentIdx, e.g. humanoid or other-chain joints).
                        const int actualParentIdx = skel.joints[size_t(jIdx)].parentIndex;
                        if (actualParentIdx >= 0 && actualParentIdx < int(skel.joints.size())) {
                            skel.joints[size_t(jIdx)].worldPosMm =
                                skel.joints[size_t(actualParentIdx)].worldPosMm + offsetM * 1000.0;
                        }
                    }
                }
                prevName = jName;
                SpringJointSpec spec;
                spec.jointIndex   = jIdx;
                spec.hitRadiusM   = (std::max)(0.002, detail::jsonDoubleOr(jItem, "hitRadius", 0.015));
                spec.stiffness    = (std::max)(0.0, detail::jsonDoubleOr(jItem, "stiffness", 1.1));
                spec.gravityPower = (std::max)(0.0, detail::jsonDoubleOr(jItem, "gravityPower", 0.25));
                const double rawDrag = detail::jsonDoubleOr(jItem, "dragForce", 0.45);
                spec.dragForce    = std::isfinite(rawDrag) ? std::clamp(rawDrag, 0.0, 1.0) : 0.45;
                const V rawGDir   = jItem.contains("gravityDir")
                                        ? detail::readFiniteVec3(jItem["gravityDir"], {0.0, -1.0, 0.0})
                                        : V{0.0, -1.0, 0.0};
                const V gDir = unit(rawGDir);
                spec.gravityDir = (mag2(gDir) > 1e-8) ? gDir : V{0.0, -1.0, 0.0};
                sp.joints.push_back(spec);
            }

            if (!centerName.empty()) {
                int cIdx = skel.findJoint(centerName);
                if (cIdx >= 0 && !sp.joints.empty() &&
                    (cIdx == sp.joints[0].jointIndex || skel.isStrictAncestor(cIdx, sp.joints[0].jointIndex))) {
                    sp.centerJointIndex = cIdx;
                }
            }
            if (sj.contains("colliderGroups") && sj["colliderGroups"].is_array()) {
                for (const auto& cg : sj["colliderGroups"]) {
                    if (cg.is_string()) {
                        const string refName = cg.get<string>();
                        auto it = grpNameToIdx.find(refName);
                        if (it == grpNameToIdx.end()) {
                            throw std::runtime_error("skeleton_template::applySpringBonesJson: spring chain '" +
                                                     sp.name + "' references unknown colliderGroup '" + refName + "'");
                        }
                        sp.colliderGroupIndices.push_back(it->second);
                    } else if (cg.is_number_integer()) {
                        const int gi = cg.get<int>();
                        if (gi < 0 || gi >= int(skel.colliderGroups.size())) {
                            throw std::runtime_error("skeleton_template::applySpringBonesJson: spring chain '" +
                                                     sp.name + "' references out-of-range colliderGroup index " + std::to_string(gi));
                        }
                        sp.colliderGroupIndices.push_back(gi);
                    }
                }
            }
            if (sp.joints.size() >= 2) {
                bool replaced = false;
                if (!sp.name.empty()) {
                    for (auto& existingSp : skel.springs) {
                        if (existingSp.name == sp.name) {
                            existingSp = std::move(sp);
                            replaced = true;
                            break;
                        }
                    }
                }
                if (!replaced) {
                    skel.springs.push_back(std::move(sp));
                }
            }
        }
    }
}

} // namespace avatar::skeleton_template

#endif // AVATAR_SKELETON_TEMPLATE_HPP
