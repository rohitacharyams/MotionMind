// MotionMind Humanoid Pack - Unity import helper.
// Put this file anywhere under an "Editor" folder in your project (e.g. Assets/MotionMind/Editor/).
// Any FBX inside a folder named "MotionMind" is then imported as a Humanoid animation automatically,
// with the correct bone mapping for the MotionMind skeleton - no manual rig setup needed.
// Clips then play on ANY humanoid character (Mixamo, Synty, Rocketbox, your own...) via Unity retargeting.
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

public class MotionMindImporter : AssetPostprocessor
{
    static readonly Dictionary<string, string> Map = new()
    {
        { "Hips", "Hips" }, { "Spine", "Spine1" }, { "Chest", "Spine2" }, { "UpperChest", "Chest" }, { "Neck", "Neck1" }, { "Head", "Head" },
        // Shoulders (clavicles) deliberately unmapped: otherwise Unity puts the arm swing into clavicle muscles and arms look frozen.
        { "LeftUpperArm", "LeftArm" }, { "LeftLowerArm", "LeftForeArm" }, { "LeftHand", "LeftHand" },
        { "RightUpperArm", "RightArm" }, { "RightLowerArm", "RightForeArm" }, { "RightHand", "RightHand" },
        { "LeftUpperLeg", "LeftLeg" }, { "LeftLowerLeg", "LeftShin" }, { "LeftFoot", "LeftFoot" }, { "LeftToes", "LeftToeBase" },
        { "RightUpperLeg", "RightLeg" }, { "RightLowerLeg", "RightShin" }, { "RightFoot", "RightFoot" }, { "RightToes", "RightToeBase" },
    };

    bool Mine => assetPath.Replace('\\', '/').Contains("/MotionMind") && assetPath.ToLower().EndsWith(".fbx");

    void OnPreprocessModel()
    {
        if (!Mine) return;
        var m = (ModelImporter)assetImporter;
        m.animationType = ModelImporterAnimationType.Human;
        m.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        var human = new List<HumanBone>();
        foreach (var kv in Map)
        {
            string unityName = kv.Key;
            foreach (var h in HumanTrait.BoneName) if (h.Replace(" ", "") == kv.Key) unityName = h;
            human.Add(new HumanBone { humanName = unityName, boneName = kv.Value, limit = new HumanLimit { useDefaultValues = true } });
        }
        var d = m.humanDescription;
        d.human = human.ToArray();
        d.upperArmTwist = 0.5f; d.lowerArmTwist = 0.5f; d.upperLegTwist = 0.5f; d.lowerLegTwist = 0.5f;
        d.armStretch = 0.05f; d.legStretch = 0.05f; d.feetSpacing = 0; d.hasTranslationDoF = false;
        m.humanDescription = d;
    }

    void OnPreprocessAnimation()
    {
        if (!Mine) return;
        var m = (ModelImporter)assetImporter;
        var clips = m.defaultClipAnimations;
        string n = System.IO.Path.GetFileNameWithoutExtension(assetPath).ToLower();
        bool loop = n.Contains("walk") || n.Contains("run") || n.Contains("idle") || n.Contains("shimmy") || n.Contains("hang") || n.Contains("dance")
                    || n.Contains("groove") || n.Contains("salsa") || n.Contains("drum") || n.Contains("guitar") || n.Contains("jumping_jacks") || n.Contains("high_knees");
        bool inPlace = assetPath.Contains("InPlace");
        foreach (var c in clips)
        {
            c.name = n; c.loopTime = loop; c.loopPose = loop;
            c.lockRootRotation = true; c.keepOriginalOrientation = true;
            c.lockRootHeightY = false; c.keepOriginalPositionY = true;
            c.lockRootPositionXZ = inPlace; c.keepOriginalPositionXZ = !inPlace;
        }
        m.clipAnimations = clips;
    }
}
