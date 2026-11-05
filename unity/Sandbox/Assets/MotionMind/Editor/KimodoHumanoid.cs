using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

/// Kimodo (SOMA-77) FBX motions -> Humanoid clips that retarget onto any humanoid character.
/// Unity's auto-mapper confuses SOMA's "LeftLeg"(thigh)/"LeftShin"(knee), so the mapping is explicit.
public class KimodoHumanoid : AssetPostprocessor
{
    static readonly Dictionary<string, string> Map = new()
    {
        { "Hips", "Hips" }, { "Spine", "Spine1" }, { "Chest", "Spine2" }, { "UpperChest", "Chest" }, { "Neck", "Neck1" }, { "Head", "Head" },
        { "Jaw", "Jaw" },
        { "LeftShoulder", "LeftShoulder" }, { "LeftUpperArm", "LeftArm" }, { "LeftLowerArm", "LeftForeArm" }, { "LeftHand", "LeftHand" },
        { "RightShoulder", "RightShoulder" }, { "RightUpperArm", "RightArm" }, { "RightLowerArm", "RightForeArm" }, { "RightHand", "RightHand" },
        { "LeftUpperLeg", "LeftLeg" }, { "LeftLowerLeg", "LeftShin" }, { "LeftFoot", "LeftFoot" }, { "LeftToes", "LeftToeBase" },
        { "RightUpperLeg", "RightLeg" }, { "RightLowerLeg", "RightShin" }, { "RightFoot", "RightFoot" }, { "RightToes", "RightToeBase" },
    };

    bool IsKimodo => assetPath.Contains("/MotionMind/Kimodo/") && assetPath.ToLower().EndsWith(".fbx");

    void OnPreprocessModel()
    {
        if (!IsKimodo) return;
        var m = (ModelImporter)assetImporter;
        m.animationType = ModelImporterAnimationType.Human;
        m.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        var human = new List<HumanBone>();
        foreach (var kv in Map) human.Add(new HumanBone { humanName = HumanName(kv.Key), boneName = kv.Value, limit = new HumanLimit { useDefaultValues = true } });
        var d = m.humanDescription;
        d.human = human.ToArray();
        d.upperArmTwist = 0.5f; d.lowerArmTwist = 0.5f; d.upperLegTwist = 0.5f; d.lowerLegTwist = 0.5f;
        d.armStretch = 0.05f; d.legStretch = 0.05f; d.feetSpacing = 0; d.hasTranslationDoF = false;
        m.humanDescription = d;
    }

    void OnPreprocessAnimation()
    {
        if (!IsKimodo) return;
        var m = (ModelImporter)assetImporter;
        var clips = m.defaultClipAnimations;
        string n = System.IO.Path.GetFileNameWithoutExtension(assetPath).ToLower();
        bool loop = n is "walk" or "walk_fwd" or "run_fwd" or "idle" or "hang" or "shimmy" or "fall" or "push";
        foreach (var c in clips)
        {
            c.name = n; c.loopTime = loop; c.loopPose = loop;
            c.lockRootRotation = true; c.keepOriginalOrientation = true;
            c.lockRootHeightY = n is "walk" or "walk_fwd" or "run_fwd" or "idle" or "shimmy" or "push";  // jumps keep their vertical motion
            c.keepOriginalPositionY = true; c.heightFromFeet = false;
            c.lockRootPositionXZ = true;   // game code moves the body; clip only animates the limbs
            c.keepOriginalPositionXZ = false;
        }
        m.clipAnimations = clips;
    }

    // Unity's HumanTrait names use spaces ("Left Upper Leg")
    static string HumanName(string k)
    {
        foreach (var h in HumanTrait.BoneName) if (h.Replace(" ", "") == k) return h;
        return k;
    }
}
