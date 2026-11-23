using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Animations;
using UnityEngine.Playables;

/// Diagnose why humanoid clips don't move the limbs: compare muscle values over time on the SOURCE avatar
/// (the clip's own FBX) and on the TARGET character.
///   Unity.exe -batchmode -projectPath unity/Sandbox -executeMethod ReelDiag.Run -quit
public static class ReelDiag
{
    public static void Run()
    {
        const string clipPath = "Assets/MotionMind/Kimodo/walk_fwd.fbx";
        var imp = (ModelImporter)AssetImporter.GetAtPath(clipPath);
        var hd = imp.humanDescription;
        Debug.Log($"[Diag] importer type={imp.animationType} avatarSetup={imp.avatarSetup} human={hd.human.Length} skeleton={hd.skeleton.Length}");
        foreach (var h in hd.human.Take(25)) Debug.Log($"[Diag]   {h.humanName} -> {h.boneName}");

        var src = AssetDatabase.LoadAssetAtPath<GameObject>(clipPath);
        var clip = AssetDatabase.LoadAllAssetsAtPath(clipPath).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview"));
        var srcAvatar = AssetDatabase.LoadAllAssetsAtPath(clipPath).OfType<Avatar>().FirstOrDefault();
        string av = srcAvatar ? (srcAvatar.isHuman + "/" + srcAvatar.isValid) : "none";
        Debug.Log($"[Diag] clip={clip.name} humanMotion={clip.humanMotion} srcAvatar={av}");
        // which skeleton transforms exist in the FBX
        var names = src.GetComponentsInChildren<Transform>().Select(t => t.name).ToList();
        Debug.Log($"[Diag] fbx transforms ({names.Count}): {string.Join(",", names.Take(30))}");

        // the clip's raw curves: how many bind to muscles vs transforms
        var bindings = AnimationUtility.GetCurveBindings(clip);
        int limb = bindings.Count(b => b.propertyName.Contains("Leg") || b.propertyName.Contains("Arm"));
        string sample = string.Join(" | ", bindings.Take(12).Select(b => b.path + ":" + b.propertyName));
        Debug.Log($"[Diag] curves={bindings.Length} limbCurves={limb} sample={sample}");

        Measure("SOURCE", (GameObject)Object.Instantiate(src), srcAvatar, clip);
        var hero = (GameObject)Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>("Assets/ThirdParty/Rocketbox/Avatars/Adults/Female_Adult_01/Export/Female_Adult_01.fbx"));
        Measure("TARGET", hero, hero.GetComponent<Animator>()?.avatar, clip);
    }

    static void Measure(string tag, GameObject go, Avatar av, AnimationClip clip)
    {
        var anim = go.GetComponent<Animator>() ?? go.AddComponent<Animator>();
        if (av) anim.avatar = av;
        Debug.Log($"[Diag] {tag}: cullingMode was {anim.cullingMode}, enabled={anim.enabled}");
        anim.cullingMode = AnimatorCullingMode.AlwaysAnimate;
        if (!anim.avatar || !anim.avatar.isHuman) { Debug.Log($"[Diag] {tag}: no human avatar"); return; }
        var g = PlayableGraph.Create(); g.SetTimeUpdateMode(DirectorUpdateMode.Manual);
        var o = AnimationPlayableOutput.Create(g, "o", anim); var cp = AnimationClipPlayable.Create(g, clip); o.SetSourcePlayable(cp);
        var hph = new HumanPoseHandler(anim.avatar, go.transform);
        var pose = new HumanPose();
        float[][] m = new float[2][];
        var leg = anim.GetBoneTransform(HumanBodyBones.LeftLowerLeg);
        Vector3[] p = new Vector3[2];
        for (int k = 0; k < 2; k++)
        {
            cp.SetTime(k == 0 ? 0.1 : 0.6); g.Evaluate();
            hph.GetHumanPose(ref pose); m[k] = (float[])pose.muscles.Clone();
            p[k] = leg ? leg.position : Vector3.zero;
        }
        float maxd = 0; int arg = 0;
        for (int i = 0; i < m[0].Length; i++) { float d = Mathf.Abs(m[0][i] - m[1][i]); if (d > maxd) { maxd = d; arg = i; } }
        Debug.Log($"[Diag] {tag}: max muscle change {maxd:0.000} ({HumanTrait.MuscleName[arg]}); leftLowerLeg moved {(p[1] - p[0]).magnitude:0.000} m");
        g.Destroy();
    }
}
