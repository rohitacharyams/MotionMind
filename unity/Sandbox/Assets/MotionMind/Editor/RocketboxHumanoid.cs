using UnityEditor;
using UnityEngine;

/// Rocketbox characters + mocap: import as Humanoid (needed for hand IK) and set clip loop / root-motion flags.
/// "motextr_xy" clips keep their forward travel as root motion, which is what stops foot sliding.
public class RocketboxHumanoid : AssetPostprocessor
{
    bool IsRocketbox => (assetPath.Contains("/Rocketbox/") || assetPath.Contains("/MotionMind/Mixamo/")) && assetPath.ToLower().EndsWith(".fbx");

    void OnPreprocessModel()
    {
        if (!IsRocketbox) return;
        var m = (ModelImporter)assetImporter;
        m.animationType = ModelImporterAnimationType.Human;
        m.importBlendShapes = true;
        m.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
        if (assetPath.Contains("/Animations/"))
        {
            // reuse the character's avatar definition is not required: Biped auto-maps the same way for every file
            m.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        }
    }

    void OnPreprocessAnimation()
    {
        if (!IsRocketbox || !(assetPath.Contains("/Animations/") || assetPath.Contains("/Mixamo/"))) return;
        var m = (ModelImporter)assetImporter;
        var clips = m.defaultClipAnimations;
        string n = System.IO.Path.GetFileName(assetPath).ToLower();
        bool loop = n.Contains("walk") || n.Contains("run_neutral") || n.Contains("idle") || n.Contains("gestic") || n.Contains("phone")
                    || n.Contains("drink") || n.Contains("dancing") || n.Contains("clap") || n.Contains("sit_chair_idle");
        foreach (var c in clips)
        {
            c.name = System.Text.RegularExpressions.Regex.Replace(n.Replace(".max.fbx", ""), @"^[fm]_|_0\d$", "");
            c.loopTime = loop;
            c.loopPose = loop;
            c.lockRootRotation = true;            // body turning is done by the motor, not baked drift
            c.keepOriginalOrientation = true;
            c.lockRootHeightY = true;              // grounded clips: no vertical root bob
            c.keepOriginalPositionY = false;
            c.heightFromFeet = true;
            c.lockRootPositionXZ = !assetPath.Contains("motextr_xy") && !assetPath.Contains("motextr_xyz");
        }
        m.clipAnimations = clips;
    }
}
