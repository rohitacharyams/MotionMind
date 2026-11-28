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
        { "LeftShoulder", "LeftShoulder" }, { "LeftUpperArm", "LeftArm" }, { "LeftLowerArm", "LeftForeArm" }, { "LeftHand", "LeftHand" },
        { "RightShoulder", "RightShoulder" }, { "RightUpperArm", "RightArm" }, { "RightLowerArm", "RightForeArm" }, { "RightHand", "RightHand" },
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
            // Wide muscle ranges so fast/extreme poses (kicks, cartwheels, deep squats) are not clamped by Unity's defaults.
            human.Add(new HumanBone { humanName = unityName, boneName = kv.Value, limit = WideLimit(unityName) });
        }
        var d = m.humanDescription;
        d.human = human.ToArray();
        d.upperArmTwist = 0.5f; d.lowerArmTwist = 0.5f; d.upperLegTwist = 0.5f; d.lowerLegTwist = 0.5f;
        d.armStretch = 0.05f; d.legStretch = 0.05f; d.feetSpacing = 0; d.hasTranslationDoF = false;
        m.humanDescription = d;
        m.animationCompression = ModelImporterAnimationCompression.Off;   // keep every generated key; reduction adds wobble
    }

    static HumanLimit WideLimit(string humanName)
    {
        int i = System.Array.IndexOf(HumanTrait.BoneName, humanName);
        if (i < 0) return new HumanLimit { useDefaultValues = true };
        var lim = new HumanLimit { useDefaultValues = false, axisLength = 0 };
        var mn = Vector3.zero; var mx = Vector3.zero;
        for (int dof = 0; dof < 3; dof++)
        {
            int muscle = HumanTrait.MuscleFromBone(i, dof);
            if (muscle < 0) continue;
            mn[dof] = HumanTrait.GetMuscleDefaultMin(muscle) * 1.5f;
            mx[dof] = HumanTrait.GetMuscleDefaultMax(muscle) * 1.5f;
        }
        lim.min = mn; lim.max = mx; lim.center = Vector3.zero;
        return lim;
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
