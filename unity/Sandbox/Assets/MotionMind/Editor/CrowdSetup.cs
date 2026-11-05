using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

/// Builds the crowd: one tiny looping animator per activity per gender, and collects the Rocketbox people.
public static class CrowdSetup
{
    const string Gen = "Assets/MotionMind/Generated/Crowd";
    const string Anims = "Assets/ThirdParty/Rocketbox/Animations";
    // index 0 = walking, 1.. = things people do in a square
    static readonly string[] Activities = { "walk_stroll", "idle_look_around", "gestic_talk_neutral", "gestic_listen_neutral",
                                            "cell_phone_textmessage", "drink_drinking", "idle_neutral", "dancing_cool", "claphands" };

    public static void Configure(Crowd crowd)
    {
        Directory.CreateDirectory(Gen);
        crowd.maleCtl = Activities.Select(a => Ctl("m", a)).ToArray();
        crowd.femaleCtl = Activities.Select(a => Ctl("f", a)).ToArray();
        crowd.walkSpeed = new[] { Speed("m", "walk_stroll"), Speed("f", "walk_stroll") };
        crowd.people = AssetDatabase.FindAssets("t:Model", new[] { "Assets/ThirdParty/Rocketbox/Avatars/Adults" })
            .Select(AssetDatabase.GUIDToAssetPath)
            .Where(p => p.EndsWith(".fbx") && !p.Contains("_facial") && !p.Contains("Female_Adult_01/"))   // _01 is the hero
            .Select(AssetDatabase.LoadAssetAtPath<GameObject>).Where(g => g).ToArray();
        Debug.Log($"[MotionMind] crowd: {crowd.people.Length} people, walk m={crowd.walkSpeed[0]:0.00} f={crowd.walkSpeed[1]:0.00} m/s, " +
                  $"activities m={crowd.maleCtl.Count(c => c)} f={crowd.femaleCtl.Count(c => c)}");
    }

    static AnimationClip Clip(string g, string act)
    {
        foreach (var guid in AssetDatabase.FindAssets("t:AnimationClip", new[] { Anims }))
        {
            var path = AssetDatabase.GUIDToAssetPath(guid);
            if (!Path.GetFileName(path).StartsWith(g + "_" + act)) continue;
            var c = AssetDatabase.LoadAllAssetsAtPath(path).OfType<AnimationClip>().FirstOrDefault(a => !a.name.StartsWith("__preview"));
            if (c) return c;
        }
        return null;
    }

    static float Speed(string g, string act) { var c = Clip(g, act); return c ? Mathf.Max(0.6f, c.averageSpeed.magnitude) : 1.2f; }

    static RuntimeAnimatorController Ctl(string g, string act)
    {
        var clip = Clip(g, act); if (!clip) return null;
        string p = $"{Gen}/{g}_{act}.controller";
        AssetDatabase.DeleteAsset(p);
        var c = AnimatorController.CreateAnimatorControllerAtPath(p);
        c.layers[0].stateMachine.AddState(act).motion = clip;
        return c;
    }
}
